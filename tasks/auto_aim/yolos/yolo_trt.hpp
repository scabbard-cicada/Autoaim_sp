#ifndef AUTO_AIM__YOLO_TRT_HPP
#define AUTO_AIM__YOLO_TRT_HPP

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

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

  std::string model_path_;
  bool debug_, use_roi_, use_traditional_;
  double min_confidence_, nms_threshold_, keypoint_vis_threshold_;

  cv::Rect roi_;
  cv::Point2f offset_;
  Detector detector_;

  TrtLogger logger_;
  nvinfer1::IRuntime * runtime_ = nullptr;
  nvinfer1::ICudaEngine * engine_ = nullptr;
  nvinfer1::IExecutionContext * context_ = nullptr;
  cudaStream_t stream_ = nullptr;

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

  void * d_input_ = nullptr;
  void * d_output_ = nullptr;
  void * h_output_ = nullptr;
  std::vector<__half> h_input_fp16_;
  std::vector<float> h_output_fp32_;
  cv::Mat blob_f32_;

  std::list<Armor> decode(
    const float * output_data, float scale, float offset_x, float offset_y,
    const cv::Mat & raw_img, int frame_count);

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_TRT_HPP
