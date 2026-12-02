#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "io/hikrobot/hikrobot.hpp"
#include "tools/yaml.hpp"

namespace
{
int g_failures = 0;

void check(bool cond, const std::string & msg)
{
  if (!cond) {
    std::cerr << "[FAIL] " << msg << std::endl;
    ++g_failures;
  } else {
    std::cout << "[PASS] " << msg << std::endl;
  }
}

void test_legacy_yaml_defaults()
{
  const YAML::Node yaml = YAML::Load(R"(
camera_name: "hikrobot"
exposure_ms: 2
gain: 16
vid_pid: "2bdf:0001"
)");
  auto cfg = io::HikRobot::parse_config(yaml);

  check(std::abs(cfg.exposure_ms - 2.0) < 1e-6, "legacy yaml: exposure_ms == 2.0");
  check(std::abs(cfg.gain - 16.0) < 1e-6, "legacy yaml: gain == 16.0");
  check(cfg.vid_pid == "2bdf:0001", "legacy yaml: vid_pid == 2bdf:0001");
  check(cfg.user_defined_name.empty(), "legacy yaml: user_defined_name defaults empty");
  check(cfg.pixel_format.empty(), "legacy yaml: pixel_format defaults empty");
  check(cfg.width == 0 && cfg.height == 0, "legacy yaml: ROI disabled by default");
  check(cfg.gamma < 0.0, "legacy yaml: gamma disabled by default");
  check(std::abs(cfg.frame_rate - 150.0) < 1e-6, "legacy yaml: frame_rate defaults 150.0");
}

void test_extended_yaml_parsing()
{
  const YAML::Node yaml = YAML::Load(R"(
camera_name: "hikrobot"
camera_user_name: "autoaim"
pixel_format: "BGR8"
camera_width: 1280
camera_height: 768
camera_offset_x: 80
camera_offset_y: 0
exposure_ms: 2.5
gain: 16.9
gamma: 0.5
frame_rate: 100.0
vid_pid: "2bdf:0001"
)");
  auto cfg = io::HikRobot::parse_config(yaml);

  check(cfg.user_defined_name == "autoaim", "extended yaml: camera_user_name == autoaim");
  check(cfg.pixel_format == "BGR8", "extended yaml: pixel_format == BGR8");
  check(cfg.width == 1280 && cfg.height == 768, "extended yaml: ROI 1280x768");
  check(cfg.offset_x == 80 && cfg.offset_y == 0, "extended yaml: offset (80, 0)");
  check(std::abs(cfg.exposure_ms - 2.5) < 1e-6, "extended yaml: exposure_ms == 2.5");
  check(std::abs(cfg.gain - 16.9) < 1e-6, "extended yaml: gain == 16.9");
  check(std::abs(cfg.gamma - 0.5) < 1e-6, "extended yaml: gamma == 0.5");
  check(std::abs(cfg.frame_rate - 100.0) < 1e-6, "extended yaml: frame_rate == 100.0");
}

void test_decode_bgr8()
{
  const std::vector<uint8_t> raw = {
    10, 20, 30,    40, 50, 60,     // row 0: (0,0), (0,1)
    70, 80, 90,    100, 110, 120,  // row 1: (1,0), (1,1)
  };

  cv::Mat out;
  bool ok = io::HikRobot::decode_frame(raw.data(), 2, 2, PixelType_Gvsp_BGR8_Packed, out);
  check(ok, "decode BGR8: succeeds");
  check(out.cols == 2 && out.rows == 2 && out.type() == CV_8UC3, "decode BGR8: shape 2x2 CV_8UC3");
  check(out.at<cv::Vec3b>(0, 0) == cv::Vec3b(10, 20, 30), "decode BGR8: top-left matches");
  check(out.at<cv::Vec3b>(1, 1) == cv::Vec3b(100, 110, 120), "decode BGR8: bottom-right matches");
}

void test_decode_rgb8_and_bayer_and_unsupported()
{
  const std::vector<uint8_t> rgb = {255, 128, 1};
  cv::Mat bgr;
  bool ok = io::HikRobot::decode_frame(rgb.data(), 1, 1, PixelType_Gvsp_RGB8_Packed, bgr);
  check(ok, "decode RGB8: succeeds");
  check(bgr.at<cv::Vec3b>(0, 0) == cv::Vec3b(1, 128, 255), "decode RGB8: swapped to BGR");

  const std::vector<uint8_t> bayer(16, 120);
  cv::Mat bayer_out;
  ok = io::HikRobot::decode_frame(bayer.data(), 4, 4, PixelType_Gvsp_BayerRG8, bayer_out);
  check(
    ok && bayer_out.cols == 4 && bayer_out.rows == 4 && bayer_out.type() == CV_8UC3,
    "decode BayerRG8: succeeds with 4x4 CV_8UC3");

  cv::Mat invalid_out;
  bool threw = false;
  try {
    ok = io::HikRobot::decode_frame(bayer.data(), 4, 4, PixelType_Gvsp_Mono8, invalid_out);
  } catch (...) {
    threw = true;
  }
  check(!threw && !ok, "decode unsupported format: returns false without throwing");
}
}  // namespace

int main()
{
  test_legacy_yaml_defaults();
  test_extended_yaml_parsing();
  test_decode_bgr8();
  test_decode_rgb8_and_bayer_and_unsupported();

  if (g_failures > 0) {
    std::cerr << "\nTotal failures: " << g_failures << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "\nAll hikrobot_compat_test checks PASSED." << std::endl;
  return EXIT_SUCCESS;
}
