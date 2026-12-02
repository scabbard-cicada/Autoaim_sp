#ifndef AUTO_AIM__YOLO_TRT_HPP
#define AUTO_AIM__YOLO_TRT_HPP

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdint>
#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

class YOLOTRT : public YOLOBase
{
public:
  YOLOTRT(const std::string & config_path, bool debug);
  ~YOLOTRT() override;

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  class TrtLogger : public nvinfer1::ILogger
  {
  public:
    void log(Severity severity, const char * msg) noexcept override;
  };

  struct ProfileWindow
  {
    int count = 0;
    double h2d_ms = 0.0;
    double pre_ms = 0.0;
    double trt_ms = 0.0;
    double d2h_ms = 0.0;
    double post_ms = 0.0;
    double trad_ms = 0.0;
    double total_ms = 0.0;
    std::chrono::steady_clock::time_point last_log = std::chrono::steady_clock::now();
  };

  std::string model_path_;
  bool debug_, use_roi_, use_traditional_, enable_profile_;
  double min_confidence_, nms_threshold_, keypoint_vis_threshold_;

  cv::Rect roi_;
  cv::Point2f offset_;
  Detector detector_;

  TrtLogger logger_;
  nvinfer1::IRuntime * runtime_ = nullptr;
  nvinfer1::ICudaEngine * engine_ = nullptr;
  nvinfer1::IExecutionContext * context_ = nullptr;
  cudaStream_t stream_ = nullptr;

  cudaEvent_t ev_start_ = nullptr;
  cudaEvent_t ev_h2d_ = nullptr;
  cudaEvent_t ev_pre_ = nullptr;
  cudaEvent_t ev_trt_ = nullptr;
  cudaEvent_t ev_d2h_ = nullptr;

  std::string input_name_;
  std::string output_name_;
  int input_h_ = 384;
  int input_w_ = 640;
  int output_candidates_ = 5040;
  int output_columns_ = 23;
  size_t input_elems_ = 0;
  size_t output_elems_ = 0;
  bool input_is_fp16_ = false;
  bool output_is_fp16_ = false;

  uint8_t * d_src_ = nullptr;
  size_t d_src_capacity_ = 0;
  void * d_input_ = nullptr;
  void * d_output_ = nullptr;
  void * h_output_ = nullptr;
  cv::Mat out_f32_;

  ProfileWindow prof_;

  std::list<Armor> decode_fp32(
    const float * output_data, float scale, float offset_x, float offset_y,
    const cv::Mat & raw_img, int frame_count, double & trad_ms);

  std::list<Armor> decode_fp16(
    const void * output_fp16, float scale, float offset_x, float offset_y,
    const cv::Mat & raw_img, int frame_count, double & trad_ms);

  std::list<Armor> finalize_candidates(
    const std::vector<int> & color_ids, const std::vector<int> & class_ids,
    const std::vector<float> & confidences, const std::vector<cv::Rect> & boxes,
    const std::vector<std::vector<cv::Point2f>> & armors_kpts,
    const cv::Mat & raw_img, int frame_count, double & trad_ms);

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_TRT_HPP
