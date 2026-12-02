#include "yolo.hpp"

#include <yaml-cpp/yaml.h>

#ifdef USE_TENSORRT
#include "yolos/yolo_trt.hpp"
#endif

namespace auto_aim
{
YOLO::YOLO(const std::string & config_path, bool debug)
{
#ifdef USE_TENSORRT
  yolo_ = std::make_unique<YOLOTRT>(config_path, debug);
#else
  (void)config_path;
  (void)debug;
  throw std::runtime_error("TensorRT is required for auto_aim::YOLO (USE_TENSORRT not enabled)!");
#endif
}

std::list<Armor> YOLO::detect(const cv::Mat & img, int frame_count)
{
  return yolo_->detect(img, frame_count);
}

std::list<Armor> YOLO::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return yolo_->postprocess(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim