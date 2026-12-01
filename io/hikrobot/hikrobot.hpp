#ifndef IO__HIKROBOT_HPP
#define IO__HIKROBOT_HPP

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "MvCameraControl.h"
#include "io/camera.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
struct HikRobotConfig
{
  double exposure_ms = 2.5;
  double gain = 16.0;
  std::string vid_pid;
  std::string user_defined_name;  // 空或 "auto" 时默认打开第一台设备
  std::string pixel_format;       // ""(保持默认) / "BGR8" / "RGB8" / "BayerRG8" 等
  int width = 0;                  // >0 时设置硬件 ROI Width
  int height = 0;                 // >0 时设置硬件 ROI Height
  int offset_x = 0;               // 设置硬件 ROI 时的 OffsetX
  int offset_y = 0;               // 设置硬件 ROI 时的 OffsetY
  double gamma = -1.0;            // >0 时启用 GammaEnable 并写入 Gamma
  double frame_rate = 150.0;      // >0 时启用帧率限制并写入 AcquisitionFrameRate
  bool rotate_180 = false;        // 相机倒装时旋转 180°
};

class HikRobot : public CameraBase
{
public:
  explicit HikRobot(const HikRobotConfig & config);
  HikRobot(double exposure_ms, double gain, const std::string & vid_pid);
  ~HikRobot() override;
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override;

  static HikRobotConfig parse_config(const YAML::Node & yaml);
  static bool decode_frame(
    const uint8_t * data, int width, int height, MvGvspPixelType pixel_type, bool rotate_180,
    cv::Mat & out_bgr);

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  HikRobotConfig config_;
  double exposure_us_;
  double gain_;

  std::thread daemon_thread_;
  std::atomic<bool> daemon_quit_;

  void * handle_;
  std::thread capture_thread_;
  std::atomic<bool> capturing_;
  std::atomic<bool> capture_quit_;
  tools::ThreadSafeQueue<CameraData> queue_;

  int vid_, pid_;

  void capture_start();
  void capture_stop();

  void set_float_value(const std::string & name, double value);
  void set_enum_value(const std::string & name, unsigned int value);
  void set_int_value(const std::string & name, int64_t value);
  void set_bool_value(const std::string & name, bool value);

  void set_vid_pid(const std::string & vid_pid);
  void reset_usb() const;
};

}  // namespace io

#endif  // IO__HIKROBOT_HPP