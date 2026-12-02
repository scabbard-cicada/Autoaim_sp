#include "yolo_trt.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "yolo_trt_preprocess.hpp"

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define YOLO_TRT_USE_NEON_FP16 1
#else
#define YOLO_TRT_USE_NEON_FP16 0
#endif

namespace auto_aim
{
namespace
{
constexpr int kNumColors = 3;      // 0:Blue, 1:Red, 2:Gray
constexpr int kNumClasses = 8;     // 0:Sentry, 1:1, 2:2, 3:3, 4:4, 5:Outpost, 6:BaseS, 7:BaseB
constexpr int kNumKeypoints = 4;   // [TL, BL, BR, TR] in gqa model
constexpr int kKeypointDims = 3;   // (x, y, visibility_conf)
constexpr int kExpectedCols = kNumColors + kNumClasses + kNumKeypoints * kKeypointDims;  // 23

void check_cuda(cudaError_t err, const char * expr)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(
      fmt::format("[YOLOTRT] CUDA error on {}: {}", expr, cudaGetErrorString(err)));
  }
}

std::pair<ArmorName, ArmorType> map_gqa_class(int cls_id)
{
  switch (cls_id) {
    case 0:
      return {ArmorName::sentry, ArmorType::small};
    case 1:
      return {ArmorName::one, ArmorType::big};
    case 2:
      return {ArmorName::two, ArmorType::small};
    case 3:
      return {ArmorName::three, ArmorType::small};
    case 4:
      return {ArmorName::four, ArmorType::small};
    case 5:
      return {ArmorName::outpost, ArmorType::small};
    case 6:
      return {ArmorName::base, ArmorType::small};
    case 7:
      return {ArmorName::base, ArmorType::big};
    default:
      return {ArmorName::not_armor, ArmorType::small};
  }
}
}  // namespace

void YOLOTRT::TrtLogger::log(Severity severity, const char * msg) noexcept
{
  if (severity <= Severity::kERROR) {
    tools::logger()->error("[TensorRT] {}", msg);
  } else if (severity == Severity::kWARNING) {
    tools::logger()->warn("[TensorRT] {}", msg);
  }
}

YOLOTRT::YOLOTRT(const std::string & config_path, bool debug)
: debug_(debug), detector_(config_path, false)
{
  auto yaml = YAML::LoadFile(config_path);

  model_path_ = yaml["trt_model_path"].as<std::string>();
  min_confidence_ = yaml["trt_conf_threshold"] ? yaml["trt_conf_threshold"].as<double>()
                                               : yaml["min_confidence"].as<double>();
  nms_threshold_ = yaml["nms_threshold"] ? yaml["nms_threshold"].as<double>() : 0.4;
  keypoint_vis_threshold_ = yaml["keypoint_visibility_threshold"]
                              ? yaml["keypoint_visibility_threshold"].as<double>()
                              : 0.5;
  use_roi_ = yaml["use_roi"] ? yaml["use_roi"].as<bool>() : false;
  use_traditional_ = yaml["use_traditional"] ? yaml["use_traditional"].as<bool>() : true;
  enable_profile_ = yaml["trt_profile"] ? yaml["trt_profile"].as<bool>() : true;

  if (yaml["roi"]) {
    int x = yaml["roi"]["x"].as<int>();
    int y = yaml["roi"]["y"].as<int>();
    int width = yaml["roi"]["width"].as<int>();
    int height = yaml["roi"]["height"].as<int>();
    roi_ = cv::Rect(x, y, width, height);
    offset_ = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
  }

  std::ifstream file(model_path_, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    throw std::runtime_error("[YOLOTRT] Failed to open engine file: " + model_path_);
  }
  const auto size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> engine_data(static_cast<size_t>(size));
  if (!file.read(engine_data.data(), size)) {
    throw std::runtime_error("[YOLOTRT] Failed to read engine file: " + model_path_);
  }

  runtime_ = nvinfer1::createInferRuntime(logger_);
  if (!runtime_) {
    throw std::runtime_error("[YOLOTRT] createInferRuntime failed");
  }
  engine_ = runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size());
  if (!engine_) {
    throw std::runtime_error("[YOLOTRT] deserializeCudaEngine failed: " + model_path_);
  }
  context_ = engine_->createExecutionContext();
  if (!context_) {
    throw std::runtime_error("[YOLOTRT] createExecutionContext failed");
  }

  const int nb_io = engine_->getNbIOTensors();
  for (int i = 0; i < nb_io; ++i) {
    const char * name = engine_->getIOTensorName(i);
    auto mode = engine_->getTensorIOMode(name);
    if (mode == nvinfer1::TensorIOMode::kINPUT && input_name_.empty()) {
      input_name_ = name;
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && output_name_.empty()) {
      output_name_ = name;
    }
  }
  if (input_name_.empty() || output_name_.empty()) {
    throw std::runtime_error("[YOLOTRT] Could not resolve input/output tensors");
  }

  const auto input_type = engine_->getTensorDataType(input_name_.c_str());
  const auto output_type = engine_->getTensorDataType(output_name_.c_str());
  input_is_fp16_ = (input_type == nvinfer1::DataType::kHALF);
  output_is_fp16_ = (output_type == nvinfer1::DataType::kHALF);
  if (
    (input_type != nvinfer1::DataType::kFLOAT && !input_is_fp16_) ||
    (output_type != nvinfer1::DataType::kFLOAT && !output_is_fp16_)) {
    throw std::runtime_error("[YOLOTRT] Only FP16 or FP32 I/O tensors are supported");
  }

  const auto in_dims = engine_->getTensorShape(input_name_.c_str());
  const auto out_dims = engine_->getTensorShape(output_name_.c_str());
  if (in_dims.nbDims != 4 || out_dims.nbDims != 3) {
    throw std::runtime_error("[YOLOTRT] Unexpected tensor rank (expected 4D input, 3D output)");
  }

  input_h_ = static_cast<int>(in_dims.d[2]);
  input_w_ = static_cast<int>(in_dims.d[3]);
  output_candidates_ = static_cast<int>(out_dims.d[1]);
  output_columns_ = static_cast<int>(out_dims.d[2]);
  if (output_columns_ != kExpectedCols) {
    throw std::runtime_error(fmt::format(
      "[YOLOTRT] Unexpected output columns: {} (expected {} for armor_visibility.engine)",
      output_columns_, kExpectedCols));
  }

  input_elems_ = static_cast<size_t>(in_dims.d[0] * in_dims.d[1] * in_dims.d[2] * in_dims.d[3]);
  output_elems_ = static_cast<size_t>(out_dims.d[0] * out_dims.d[1] * out_dims.d[2]);

  const size_t in_bytes = input_elems_ * (input_is_fp16_ ? sizeof(uint16_t) : sizeof(float));
  const size_t out_bytes = output_elems_ * (output_is_fp16_ ? sizeof(uint16_t) : sizeof(float));

  check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
  check_cuda(cudaMalloc(&d_input_, in_bytes), "cudaMalloc(d_input_)");
  check_cuda(cudaMalloc(&d_output_, out_bytes), "cudaMalloc(d_output_)");
  check_cuda(cudaMallocHost(&h_output_, out_bytes), "cudaMallocHost(h_output_)");

  check_cuda(cudaEventCreate(&ev_start_), "cudaEventCreate(start)");
  check_cuda(cudaEventCreate(&ev_h2d_), "cudaEventCreate(h2d)");
  check_cuda(cudaEventCreate(&ev_pre_), "cudaEventCreate(pre)");
  check_cuda(cudaEventCreate(&ev_trt_), "cudaEventCreate(trt)");
  check_cuda(cudaEventCreate(&ev_d2h_), "cudaEventCreate(d2h)");

  context_->setTensorAddress(input_name_.c_str(), d_input_);
  context_->setTensorAddress(output_name_.c_str(), d_output_);

  if (output_is_fp16_ && !YOLO_TRT_USE_NEON_FP16) {
    out_f32_.create(1, static_cast<int>(output_elems_), CV_32F);
  }

  tools::logger()->info(
    "[YOLOTRT] Loaded {} | in={} ({}x{}, {}) | out={} ({}x{}, {}) | pre=CUDA | post={}",
    model_path_, input_name_, input_w_, input_h_, input_is_fp16_ ? "FP16" : "FP32", output_name_,
    output_candidates_, output_columns_, output_is_fp16_ ? "FP16" : "FP32",
    (output_is_fp16_ && YOLO_TRT_USE_NEON_FP16) ? "NEON-FP16" : "FP32");
}

YOLOTRT::~YOLOTRT()
{
  if (ev_start_) cudaEventDestroy(ev_start_);
  if (ev_h2d_) cudaEventDestroy(ev_h2d_);
  if (ev_pre_) cudaEventDestroy(ev_pre_);
  if (ev_trt_) cudaEventDestroy(ev_trt_);
  if (ev_d2h_) cudaEventDestroy(ev_d2h_);
  if (h_output_) cudaFreeHost(h_output_);
  if (d_src_) cudaFree(d_src_);
  if (d_input_) cudaFree(d_input_);
  if (d_output_) cudaFree(d_output_);
  if (stream_) cudaStreamDestroy(stream_);
  delete context_;
  delete engine_;
  delete runtime_;
}

std::list<Armor> YOLOTRT::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("[YOLOTRT] Empty img!, camera drop!");
    return {};
  }

  const auto t_total0 = std::chrono::steady_clock::now();

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) roi_.width = raw_img.cols;
    if (roi_.height == -1) roi_.height = raw_img.rows;
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  const int src_w = bgr_img.cols;
  const int src_h = bgr_img.rows;
  const int src_pitch = src_w * 3;
  const size_t src_bytes = static_cast<size_t>(src_pitch) * static_cast<size_t>(src_h);
  if (src_bytes > d_src_capacity_) {
    if (d_src_) cudaFree(d_src_);
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&d_src_), src_bytes), "cudaMalloc(d_src_)");
    d_src_capacity_ = src_bytes;
  }

  // 与 gqa preprocess.cu 一致的居中 Letterbox 参数
  const float scale = std::min(
    static_cast<float>(input_h_) / static_cast<float>(src_h),
    static_cast<float>(input_w_) / static_cast<float>(src_w));
  const int new_w = std::max(1, static_cast<int>(std::round(src_w * scale)));
  const int new_h = std::max(1, static_cast<int>(std::round(src_h * scale)));
  const int pad_x = (input_w_ - new_w) / 2;
  const int pad_y = (input_h_ - new_h) / 2;
  const float offset_x = static_cast<float>(pad_x);
  const float offset_y = static_cast<float>(pad_y);

  if (enable_profile_) check_cuda(cudaEventRecord(ev_start_, stream_), "cudaEventRecord(start)");

  // 1. 直接将原始 BGR8 图像异步拷到 GPU（零 CPU clone/resize/pad/transpose）
  if (bgr_img.isContinuous()) {
    check_cuda(
      cudaMemcpyAsync(d_src_, bgr_img.data, src_bytes, cudaMemcpyHostToDevice, stream_),
      "cudaMemcpyAsync(H2D src)");
  } else {
    check_cuda(
      cudaMemcpy2DAsync(
        d_src_, src_pitch, bgr_img.data, bgr_img.step, src_pitch, src_h, cudaMemcpyHostToDevice,
        stream_),
      "cudaMemcpy2DAsync(H2D roi)");
  }
  if (enable_profile_) check_cuda(cudaEventRecord(ev_h2d_, stream_), "cudaEventRecord(h2d)");

  // 2. CUDA 融合预处理核函数：双线性缩放 + 居中 letterbox + BGR->RGB + /255 + NCHW + FP16/FP32
  if (input_is_fp16_) {
    check_cuda(
      launch_bgr_letterbox_to_nchw_fp16(
        d_src_, src_w, src_h, src_pitch, d_input_, input_w_, input_h_, new_w, new_h, pad_x, pad_y,
        stream_),
      "launch_bgr_letterbox_to_nchw_fp16");
  } else {
    check_cuda(
      launch_bgr_letterbox_to_nchw_fp32(
        d_src_, src_w, src_h, src_pitch, static_cast<float *>(d_input_), input_w_, input_h_, new_w,
        new_h, pad_x, pad_y, stream_),
      "launch_bgr_letterbox_to_nchw_fp32");
  }
  if (enable_profile_) check_cuda(cudaEventRecord(ev_pre_, stream_), "cudaEventRecord(pre)");

  // 3. TensorRT GPU 推理
  if (!context_->enqueueV3(stream_)) {
    tools::logger()->warn("[YOLOTRT] enqueueV3 failed");
    return {};
  }
  if (enable_profile_) check_cuda(cudaEventRecord(ev_trt_, stream_), "cudaEventRecord(trt)");

  // 4. 输出拷回 pinned 内存
  const size_t out_bytes = output_elems_ * (output_is_fp16_ ? sizeof(uint16_t) : sizeof(float));
  check_cuda(
    cudaMemcpyAsync(h_output_, d_output_, out_bytes, cudaMemcpyDeviceToHost, stream_),
    "cudaMemcpyAsync(D2H)");
  if (enable_profile_) check_cuda(cudaEventRecord(ev_d2h_, stream_), "cudaEventRecord(d2h)");
  check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

  // 5. NEON FP16 向量化解码 + NMS + 可选传统精修
  const auto t_post0 = std::chrono::steady_clock::now();
  double trad_ms = 0.0;
  std::list<Armor> armors;
  if (output_is_fp16_) {
    armors = decode_fp16(h_output_, scale, offset_x, offset_y, raw_img, frame_count, trad_ms);
  } else {
    armors = decode_fp32(
      static_cast<const float *>(h_output_), scale, offset_x, offset_y, raw_img, frame_count,
      trad_ms);
  }
  const auto t_total1 = std::chrono::steady_clock::now();

  if (enable_profile_) {
    float h2d_ms = 0.0f, pre_ms = 0.0f, trt_ms = 0.0f, d2h_ms = 0.0f;
    cudaEventElapsedTime(&h2d_ms, ev_start_, ev_h2d_);
    cudaEventElapsedTime(&pre_ms, ev_h2d_, ev_pre_);
    cudaEventElapsedTime(&trt_ms, ev_pre_, ev_trt_);
    cudaEventElapsedTime(&d2h_ms, ev_trt_, ev_d2h_);

    const double post_total_ms =
      std::chrono::duration<double, std::milli>(t_total1 - t_post0).count();
    const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();

    prof_.count++;
    prof_.h2d_ms += h2d_ms;
    prof_.pre_ms += pre_ms;
    prof_.trt_ms += trt_ms;
    prof_.d2h_ms += d2h_ms;
    prof_.post_ms += std::max(0.0, post_total_ms - trad_ms);
    prof_.trad_ms += trad_ms;
    prof_.total_ms += total_ms;

    const double elapsed_s = std::chrono::duration<double>(t_total1 - prof_.last_log).count();
    if (elapsed_s >= 1.0 && prof_.count > 0) {
      const double inv = 1.0 / prof_.count;
      tools::logger()->info(
        "[YOLOTRT Profile] H2D: {:.2f} | Pre(CUDA): {:.2f} | TRT(GPU): {:.2f} | D2H: {:.2f} | "
        "Post: {:.2f} | Trad: {:.2f} | Total: {:.2f} ms",
        prof_.h2d_ms * inv, prof_.pre_ms * inv, prof_.trt_ms * inv, prof_.d2h_ms * inv,
        prof_.post_ms * inv, prof_.trad_ms * inv, prof_.total_ms * inv);
      prof_ = ProfileWindow{};
      prof_.last_log = t_total1;
    }
  }

  return armors;
}

std::list<Armor> YOLOTRT::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  double trad_ms = 0.0;
  return decode_fp32(
    reinterpret_cast<const float *>(output.data), static_cast<float>(scale), 0.0f, 0.0f, bgr_img,
    frame_count, trad_ms);
}

std::list<Armor> YOLOTRT::decode_fp16(
  const void * output_fp16, float scale, float offset_x, float offset_y, const cv::Mat & raw_img,
  int frame_count, double & trad_ms)
{
#if YOLO_TRT_USE_NEON_FP16
  // ARMv8.2-A NEON FP16 向量化快速过滤：直接扫描 pinned FP16 缓冲，零全量 FP16->FP32 转换
  const auto * data = static_cast<const float16_t *>(output_fp16);
  const float min_conf_f = static_cast<float>(min_confidence_);
  const float kp_vis_f = static_cast<float>(keypoint_vis_threshold_);
  const float inv_scale = 1.0f / scale;

  std::vector<int> color_ids, class_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_kpts;
  color_ids.reserve(32);
  class_ids.reserve(32);
  confidences.reserve(32);
  boxes.reserve(32);
  armors_kpts.reserve(32);

  for (int i = 0; i < output_candidates_; ++i) {
    const float16_t * row = data + static_cast<size_t>(i) * output_columns_;

    // 单条 NEON 指令求 8 个类别得分最大值
    const float16x8_t cls_vec = vld1q_f16(row + kNumColors);
    const float max_cls = static_cast<float>(vmaxvq_f16(cls_vec));
    if (max_cls < min_conf_f) continue;

    float16_t max_color_h = row[0];
    int max_color_id = 0;
    if (row[1] > max_color_h) {
      max_color_h = row[1];
      max_color_id = 1;
    }
    if (row[2] > max_color_h) {
      max_color_h = row[2];
      max_color_id = 2;
    }

    const float conf = static_cast<float>(max_color_h) * max_cls;
    if (conf < min_conf_f) continue;

    // 仅对通过置信度阈值的极少数候选框提取 argmax 与 4 关键点
    int max_cls_id = 0;
    float16_t best_cls_h = row[kNumColors];
    for (int c = 1; c < kNumClasses; ++c) {
      if (row[kNumColors + c] > best_cls_h) {
        best_cls_h = row[kNumColors + c];
        max_cls_id = c;
      }
    }

    const float16_t * kpts_ptr = row + kNumColors + kNumClasses;
    cv::Point2f raw_kpts[kNumKeypoints];
    bool visible = true;
    for (int k = 0; k < kNumKeypoints; ++k) {
      const float kp_conf = static_cast<float>(kpts_ptr[kKeypointDims * k + 2]);
      if (kp_conf < kp_vis_f) {
        visible = false;
        break;
      }
      raw_kpts[k].x = (static_cast<float>(kpts_ptr[kKeypointDims * k]) - offset_x) * inv_scale;
      raw_kpts[k].y = (static_cast<float>(kpts_ptr[kKeypointDims * k + 1]) - offset_y) * inv_scale;
    }
    if (!visible) continue;

    std::vector<cv::Point2f> sp_kpts = {raw_kpts[0], raw_kpts[3], raw_kpts[2], raw_kpts[1]};
    float min_x = sp_kpts[0].x, max_x = sp_kpts[0].x;
    float min_y = sp_kpts[0].y, max_y = sp_kpts[0].y;
    for (int k = 1; k < 4; ++k) {
      min_x = std::min(min_x, sp_kpts[k].x);
      max_x = std::max(max_x, sp_kpts[k].x);
      min_y = std::min(min_y, sp_kpts[k].y);
      max_y = std::max(max_y, sp_kpts[k].y);
    }

    color_ids.push_back(max_color_id);
    class_ids.push_back(max_cls_id);
    confidences.push_back(conf);
    boxes.emplace_back(
      static_cast<int>(min_x), static_cast<int>(min_y), static_cast<int>(max_x - min_x),
      static_cast<int>(max_y - min_y));
    armors_kpts.push_back(std::move(sp_kpts));
  }

  return finalize_candidates(
    color_ids, class_ids, confidences, boxes, armors_kpts, raw_img, frame_count, trad_ms);
#else
  cv::Mat raw_f16(1, static_cast<int>(output_elems_), CV_16S, const_cast<void *>(output_fp16));
  cv::convertFp16(raw_f16, out_f32_);
  return decode_fp32(
    reinterpret_cast<const float *>(out_f32_.data), scale, offset_x, offset_y, raw_img, frame_count,
    trad_ms);
#endif
}

std::list<Armor> YOLOTRT::decode_fp32(
  const float * output_data, float scale, float offset_x, float offset_y, const cv::Mat & raw_img,
  int frame_count, double & trad_ms)
{
  const float inv_scale = 1.0f / scale;
  std::vector<int> color_ids, class_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_kpts;
  color_ids.reserve(32);
  class_ids.reserve(32);
  confidences.reserve(32);
  boxes.reserve(32);
  armors_kpts.reserve(32);

  for (int i = 0; i < output_candidates_; ++i) {
    const float * row = output_data + static_cast<size_t>(i) * output_columns_;
    const float * color_ptr = row;
    const float * cls_ptr = row + kNumColors;

    const float * max_color_it = std::max_element(color_ptr, color_ptr + kNumColors);
    const float * max_cls_it = std::max_element(cls_ptr, cls_ptr + kNumClasses);
    const float conf = (*max_color_it) * (*max_cls_it);
    if (conf < min_confidence_) continue;

    const float * kpts_ptr = row + kNumColors + kNumClasses;
    cv::Point2f raw_kpts[kNumKeypoints];
    bool visible = true;
    for (int k = 0; k < kNumKeypoints; ++k) {
      const float kp_conf = kpts_ptr[kKeypointDims * k + 2];
      if (kp_conf < keypoint_vis_threshold_) {
        visible = false;
        break;
      }
      raw_kpts[k].x = (kpts_ptr[kKeypointDims * k] - offset_x) * inv_scale;
      raw_kpts[k].y = (kpts_ptr[kKeypointDims * k + 1] - offset_y) * inv_scale;
    }
    if (!visible) continue;

    // gqa 关键点顺序为 [TL, BL, BR, TR]；sp_vision_25 约定为 [TL, TR, BR, BL]
    std::vector<cv::Point2f> sp_kpts = {raw_kpts[0], raw_kpts[3], raw_kpts[2], raw_kpts[1]};

    float min_x = sp_kpts[0].x, max_x = sp_kpts[0].x;
    float min_y = sp_kpts[0].y, max_y = sp_kpts[0].y;
    for (int k = 1; k < 4; ++k) {
      min_x = std::min(min_x, sp_kpts[k].x);
      max_x = std::max(max_x, sp_kpts[k].x);
      min_y = std::min(min_y, sp_kpts[k].y);
      max_y = std::max(max_y, sp_kpts[k].y);
    }

    color_ids.push_back(static_cast<int>(max_color_it - color_ptr));
    class_ids.push_back(static_cast<int>(max_cls_it - cls_ptr));
    confidences.push_back(conf);
    boxes.emplace_back(
      static_cast<int>(min_x), static_cast<int>(min_y), static_cast<int>(max_x - min_x),
      static_cast<int>(max_y - min_y));
    armors_kpts.push_back(std::move(sp_kpts));
  }

  return finalize_candidates(
    color_ids, class_ids, confidences, boxes, armors_kpts, raw_img, frame_count, trad_ms);
}

std::list<Armor> YOLOTRT::finalize_candidates(
  const std::vector<int> & color_ids, const std::vector<int> & class_ids,
  const std::vector<float> & confidences, const std::vector<cv::Rect> & boxes,
  const std::vector<std::vector<cv::Point2f>> & armors_kpts,
  const cv::Mat & raw_img, int frame_count, double & trad_ms)
{
  std::vector<int> indices;
  cv::dnn::NMSBoxes(
    boxes, confidences, static_cast<float>(min_confidence_), static_cast<float>(nms_threshold_),
    indices);

  std::list<Armor> armors;
  for (const int idx : indices) {
    if (use_roi_) {
      armors.emplace_back(
        color_ids[idx], class_ids[idx], confidences[idx], boxes[idx], armors_kpts[idx], offset_);
    } else {
      armors.emplace_back(
        color_ids[idx], class_ids[idx], confidences[idx], boxes[idx], armors_kpts[idx]);
    }
    auto & armor = armors.back();
    auto [name, type] = map_gqa_class(class_ids[idx]);
    armor.name = name;
    armor.type = type;
  }

  const auto t_trad0 = std::chrono::steady_clock::now();
  for (auto it = armors.begin(); it != armors.end();) {
    if (it->name == ArmorName::not_armor) {
      it = armors.erase(it);
      continue;
    }
    if (use_traditional_) detector_.detect(*it, raw_img);
    it->center_norm = get_center_norm(raw_img, it->center);
    ++it;
  }
  const auto t_trad1 = std::chrono::steady_clock::now();
  trad_ms = std::chrono::duration<double, std::milli>(t_trad1 - t_trad0).count();

  if (debug_) draw_detections(raw_img, armors, frame_count);

  return armors;
}

cv::Point2f YOLOTRT::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  return {center.x / bgr_img.cols, center.y / bgr_img.rows};
}

void YOLOTRT::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }
  if (use_roi_) {
    cv::rectangle(detection, roi_, {0, 255, 0}, 2);
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection", detection);
}

}  // namespace auto_aim
