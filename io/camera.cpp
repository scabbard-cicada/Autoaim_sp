#include "camera.hpp"

#include <stdexcept>

#include "hikrobot/hikrobot.hpp"
#include "tools/yaml.hpp"

namespace io
{
Camera::Camera(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto camera_name = tools::read<std::string>(yaml, "camera_name");

  if (camera_name == "hikrobot") {
    auto config = HikRobot::parse_config(yaml);
    camera_ = std::make_unique<HikRobot>(config);
  } else {
    throw std::runtime_error("Unknown camera_name: " + camera_name + " (only hikrobot supported)");
  }
}

void Camera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  camera_->read(img, timestamp);
}

}  // namespace io