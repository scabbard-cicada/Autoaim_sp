#include "yolo_trt.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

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

  const size_t in_bytes = input_elems_ * (input_is_fp16_ ? sizeof(__half) : sizeof(float));
  const size_t out_bytes = output_elems_ * (output_is_fp16_ ? sizeof(__half) : sizeof(float));

  check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
  check_cuda(cudaMalloc(&d_input_, in_bytes), "cudaMalloc(d_input_)");
  check_cuda(cudaMalloc(&d_output_, out_bytes), "cudaMalloc(d_output_)");
  check_cuda(cudaMallocHost(&h_output_, out_bytes), "cudaMallocHost(h_output_)");

  if (input_is_fp16_) h_input_fp16_.resize(input_elems_);
  if (output_is_fp16_) h_output_fp32_.resize(output_elems_);

  tools::logger()->info(
    "[YOLOTRT] Loaded {} | in={} ({}x{}, {}) | out={} ({}x{}, {})", model_path_, input_name_,
    input_w_, input_h_, input_is_fp16_ ? "FP16" : "FP32", output_name_, output_candidates_,
    output_columns_, output_is_fp16_ ? "FP16" : "FP32");
}

YOLOTRT::~YOLOTRT()
{
  if (h_output_) cudaFreeHost(h_output_);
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

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) roi_.width = raw_img.cols;
    if (roi_.height == -1) roi_.height = raw_img.rows;
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  // 与 gqa preprocess.cu 一致的居中 Letterbox (padding=114, BGR->RGB, /255, NCHW)
  const float scale = std::min(
    static_cast<float>(input_h_) / static_cast<float>(bgr_img.rows),
    static_cast<float>(input_w_) / static_cast<float>(bgr_img.cols));
  const int new_w = std::max(1, static_cast<int>(std::round(bgr_img.cols * scale)));
  const int new_h = std::max(1, static_cast<int>(std::round(bgr_img.rows * scale)));
  const int pad_x = (input_w_ - new_w) / 2;
  const int pad_y = (input_h_ - new_h) / 2;
  const float offset_x = static_cast<float>(pad_x);
  const float offset_y = static_cast<float>(pad_y);

  cv::Mat resized, letterbox;
  cv::resize(bgr_img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  cv::copyMakeBorder(
    resized, letterbox, pad_y, input_h_ - new_h - pad_y, pad_x, input_w_ - new_w - pad_x,
    cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

  cv::dnn::blobFromImage(
    letterbox, blob_f32_, 1.0 / 255.0, cv::Size(), cv::Scalar(), /*swapRB=*/true, /*crop=*/false,
    CV_32F);

  if (input_is_fp16_) {
    const float * src = reinterpret_cast<const float *>(blob_f32_.data);
    for (size_t i = 0; i < input_elems_; ++i) {
      h_input_fp16_[i] = __float2half(src[i]);
    }
    check_cuda(
      cudaMemcpyAsync(
        d_input_, h_input_fp16_.data(), input_elems_ * sizeof(__half), cudaMemcpyHostToDevice,
        stream_),
      "cudaMemcpyAsync(H2D fp16)");
  } else {
    check_cuda(
      cudaMemcpyAsync(
        d_input_, blob_f32_.data, input_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream_),
      "cudaMemcpyAsync(H2D fp32)");
  }

  context_->setTensorAddress(input_name_.c_str(), d_input_);
  context_->setTensorAddress(output_name_.c_str(), d_output_);
  if (!context_->enqueueV3(stream_)) {
    tools::logger()->warn("[YOLOTRT] enqueueV3 failed");
    return {};
  }

  const size_t out_bytes = output_elems_ * (output_is_fp16_ ? sizeof(__half) : sizeof(float));
  check_cuda(
    cudaMemcpyAsync(h_output_, d_output_, out_bytes, cudaMemcpyDeviceToHost, stream_),
    "cudaMemcpyAsync(D2H)");
  check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

  const float * output_data = nullptr;
  if (output_is_fp16_) {
    const auto * half_out = static_cast<const __half *>(h_output_);
    for (size_t i = 0; i < output_elems_; ++i) {
      h_output_fp32_[i] = __half2float(half_out[i]);
    }
    output_data = h_output_fp32_.data();
  } else {
    output_data = static_cast<const float *>(h_output_);
  }

  return decode(output_data, scale, offset_x, offset_y, raw_img, frame_count);
}

std::list<Armor> YOLOTRT::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return decode(
    reinterpret_cast<const float *>(output.data), static_cast<float>(scale), 0.0f, 0.0f, bgr_img,
    frame_count);
}

std::list<Armor> YOLOTRT::decode(
  const float * output_data, float scale, float offset_x, float offset_y, const cv::Mat & raw_img,
  int frame_count)
{
  std::vector<int> color_ids, class_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_kpts;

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
      raw_kpts[k].x = (kpts_ptr[kKeypointDims * k] - offset_x) / scale;
      raw_kpts[k].y = (kpts_ptr[kKeypointDims * k + 1] - offset_y) / scale;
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

  for (auto it = armors.begin(); it != armors.end();) {
    if (it->name == ArmorName::not_armor) {
      it = armors.erase(it);
      continue;
    }
    if (use_traditional_) detector_.detect(*it, raw_img);
    it->center_norm = get_center_norm(raw_img, it->center);
    ++it;
  }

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
