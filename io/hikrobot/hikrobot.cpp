#include "hikrobot.hpp"

#include <libusb-1.0/libusb.h>

#include <cstring>
#include <unordered_map>

#include "tools/logger.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace io
{
namespace
{
std::string extract_device_user_name(const MV_CC_DEVICE_INFO * device_info)
{
  if (!device_info) return "";

  if (device_info->nTLayerType == MV_USB_DEVICE) {
    const auto * raw =
      reinterpret_cast<const char *>(device_info->SpecialInfo.stUsb3VInfo.chUserDefinedName);
    return std::string(raw, strnlen(raw, sizeof(device_info->SpecialInfo.stUsb3VInfo.chUserDefinedName)));
  }

  if (device_info->nTLayerType == MV_GIGE_DEVICE) {
    const auto * raw =
      reinterpret_cast<const char *>(device_info->SpecialInfo.stGigEInfo.chUserDefinedName);
    return std::string(raw, strnlen(raw, sizeof(device_info->SpecialInfo.stGigEInfo.chUserDefinedName)));
  }

  return "";
}

bool parse_pixel_format_enum(const std::string & name, MvGvspPixelType & out_pixel_type)
{
  static const std::unordered_map<std::string, MvGvspPixelType> format_map = {
    {"BGR8", PixelType_Gvsp_BGR8_Packed},
    {"BGR8_Packed", PixelType_Gvsp_BGR8_Packed},
    {"RGB8", PixelType_Gvsp_RGB8_Packed},
    {"RGB8_Packed", PixelType_Gvsp_RGB8_Packed},
    {"BayerRG8", PixelType_Gvsp_BayerRG8},
    {"BayerBG8", PixelType_Gvsp_BayerBG8},
    {"BayerGR8", PixelType_Gvsp_BayerGR8},
    {"BayerGB8", PixelType_Gvsp_BayerGB8},
  };

  auto it = format_map.find(name);
  if (it == format_map.end()) return false;
  out_pixel_type = it->second;
  return true;
}
}  // namespace

HikRobotConfig HikRobot::parse_config(const YAML::Node & yaml)
{
  HikRobotConfig cfg;
  cfg.exposure_ms = tools::read<double>(yaml, "exposure_ms");
  cfg.gain = tools::read<double>(yaml, "gain");
  if (yaml["vid_pid"]) cfg.vid_pid = yaml["vid_pid"].as<std::string>();
  if (yaml["camera_user_name"]) cfg.user_defined_name = yaml["camera_user_name"].as<std::string>();
  if (yaml["pixel_format"]) cfg.pixel_format = yaml["pixel_format"].as<std::string>();
  if (yaml["camera_width"]) cfg.width = yaml["camera_width"].as<int>();
  if (yaml["camera_height"]) cfg.height = yaml["camera_height"].as<int>();
  if (yaml["camera_offset_x"]) cfg.offset_x = yaml["camera_offset_x"].as<int>();
  if (yaml["camera_offset_y"]) cfg.offset_y = yaml["camera_offset_y"].as<int>();
  if (yaml["gamma"]) cfg.gamma = yaml["gamma"].as<double>();
  if (yaml["frame_rate"]) cfg.frame_rate = yaml["frame_rate"].as<double>();
  if (yaml["rotate_180"]) cfg.rotate_180 = yaml["rotate_180"].as<bool>();
  return cfg;
}

bool HikRobot::decode_frame(
  const uint8_t * data, int width, int height, MvGvspPixelType pixel_type, bool rotate_180,
  cv::Mat & out_bgr)
{
  if (!data || width <= 0 || height <= 0) {
    tools::logger()->warn("[HikRobot] Invalid frame buffer: {}x{}", width, height);
    return false;
  }

  if (pixel_type == PixelType_Gvsp_BGR8_Packed) {
    cv::Mat src(height, width, CV_8UC3, const_cast<uint8_t *>(data));
    src.copyTo(out_bgr);
  } else if (pixel_type == PixelType_Gvsp_RGB8_Packed) {
    cv::Mat src(height, width, CV_8UC3, const_cast<uint8_t *>(data));
    cv::cvtColor(src, out_bgr, cv::COLOR_RGB2BGR);
  } else {
    static const std::unordered_map<MvGvspPixelType, cv::ColorConversionCodes> type_map = {
      {PixelType_Gvsp_BayerGR8, cv::COLOR_BayerGR2RGB},
      {PixelType_Gvsp_BayerRG8, cv::COLOR_BayerRG2RGB},
      {PixelType_Gvsp_BayerGB8, cv::COLOR_BayerGB2RGB},
      {PixelType_Gvsp_BayerBG8, cv::COLOR_BayerBG2RGB}};
    auto it = type_map.find(pixel_type);
    if (it == type_map.end()) {
      tools::logger()->warn("[HikRobot] Unsupported pixel format: {:#x}", static_cast<unsigned>(pixel_type));
      return false;
    }
    cv::Mat src(height, width, CV_8UC1, const_cast<uint8_t *>(data));
    cv::cvtColor(src, out_bgr, it->second);
  }

  if (rotate_180) {
    cv::rotate(out_bgr, out_bgr, cv::ROTATE_180);
  }

  return true;
}

HikRobot::HikRobot(const HikRobotConfig & config)
: config_(config),
  exposure_us_(config.exposure_ms * 1e3),
  gain_(config.gain),
  daemon_quit_(false),
  handle_(nullptr),
  capturing_(false),
  capture_quit_(false),
  queue_(1),
  vid_(-1),
  pid_(-1)
{
  if (!config_.vid_pid.empty()) set_vid_pid(config_.vid_pid);
  if (libusb_init(NULL)) tools::logger()->warn("Unable to init libusb!");

  daemon_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's daemon thread started.");

    capture_start();

    while (!daemon_quit_) {
      std::this_thread::sleep_for(100ms);

      if (capturing_) continue;

      capture_stop();
      reset_usb();
      capture_start();
    }

    capture_stop();

    tools::logger()->info("HikRobot's daemon thread stopped.");
  }};
}

HikRobot::HikRobot(double exposure_ms, double gain, const std::string & vid_pid)
: HikRobot(HikRobotConfig{exposure_ms, gain, vid_pid})
{
}

HikRobot::~HikRobot()
{
  daemon_quit_ = true;
  if (daemon_thread_.joinable()) daemon_thread_.join();
  tools::logger()->info("HikRobot destructed.");
}

void HikRobot::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

void HikRobot::capture_start()
{
  capturing_ = false;
  capture_quit_ = false;

  unsigned int ret;

  MV_CC_DEVICE_INFO_LIST device_list;
  std::memset(&device_list, 0, sizeof(device_list));
  ret = MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &device_list);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_EnumDevices failed: {:#x}", ret);
    return;
  }

  if (device_list.nDeviceNum == 0) {
    tools::logger()->warn("Not found camera!");
    return;
  }

  int device_idx = -1;
  const bool match_by_name =
    !config_.user_defined_name.empty() && config_.user_defined_name != "auto";
  if (match_by_name) {
    for (unsigned int i = 0; i < device_list.nDeviceNum; ++i) {
      std::string dev_name = extract_device_user_name(device_list.pDeviceInfo[i]);
      if (dev_name == config_.user_defined_name) {
        device_idx = static_cast<int>(i);
        break;
      }
      tools::logger()->info(
        "[HikRobot] Found camera \"{}\", waiting for \"{}\"", dev_name, config_.user_defined_name);
    }
    if (device_idx < 0) {
      tools::logger()->warn("[HikRobot] Camera \"{}\" not found!", config_.user_defined_name);
      return;
    }
  } else {
    device_idx = 0;
  }

  ret = MV_CC_CreateHandle(&handle_, device_list.pDeviceInfo[device_idx]);
  if (ret != MV_OK) {
    handle_ = nullptr;
    tools::logger()->warn("MV_CC_CreateHandle failed: {:#x}", ret);
    return;
  }

  ret = MV_CC_OpenDevice(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_OpenDevice failed: {:#x}", ret);
    MV_CC_DestroyHandle(handle_);
    handle_ = nullptr;
    return;
  }

  if (!config_.pixel_format.empty()) {
    MvGvspPixelType target_format;
    if (parse_pixel_format_enum(config_.pixel_format, target_format)) {
      set_enum_value("PixelFormat", static_cast<unsigned int>(target_format));
    } else {
      tools::logger()->warn("[HikRobot] Unknown pixel_format config: \"{}\"", config_.pixel_format);
    }
  }

  if (config_.width > 0 && config_.height > 0) {
    // 先清零 Offset 再改宽高，最后写目标 Offset，避免超出传感器边界报错
    set_int_value("OffsetX", 0);
    set_int_value("OffsetY", 0);
    set_int_value("Width", config_.width);
    set_int_value("Height", config_.height);
    set_int_value("OffsetX", config_.offset_x);
    set_int_value("OffsetY", config_.offset_y);
  }

  if (config_.gamma > 0.0) {
    set_bool_value("GammaEnable", true);
    set_enum_value("GammaSelector", 1);
    set_float_value("Gamma", config_.gamma);
  }

  set_enum_value("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  set_enum_value("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  set_enum_value("GainAuto", MV_GAIN_MODE_OFF);
  set_float_value("ExposureTime", exposure_us_);
  set_float_value("Gain", gain_);

  set_enum_value("AcquisitionMode", MV_ACQ_MODE_CONTINUOUS);
  set_enum_value("TriggerMode", MV_TRIGGER_MODE_OFF);

  // 关闭 USB 带宽限流（GenICam 中 DeviceLinkThroughputLimitMode 是 Enum，不是 Bool）
  if (MV_CC_SetEnumValueByString(handle_, "DeviceLinkThroughputLimitMode", "Off") != MV_OK) {
    MVCC_INTVALUE_EX limit_val{};
    if (MV_CC_GetIntValueEx(handle_, "DeviceLinkThroughputLimit", &limit_val) == MV_OK) {
      set_int_value("DeviceLinkThroughputLimit", limit_val.nMax);
    }
  }

  // IMX273 传感器默认 12-bit ADC 读出上限为 165.52 fps；切到 8-bit/10-bit ADC 才能解锁 249.1 fps
  if (MV_CC_SetEnumValueByString(handle_, "ADCBitDepth", "Bits_8") == MV_OK) {
    tools::logger()->info("[HikRobot] ADCBitDepth set to Bits_8");
  } else if (MV_CC_SetEnumValueByString(handle_, "ADCBitDepth", "Bits_10") == MV_OK) {
    tools::logger()->info("[HikRobot] ADCBitDepth set to Bits_10");
  }

  if (config_.frame_rate > 0.0) {
    set_bool_value("AcquisitionFrameRateEnable", true);
    set_float_value("AcquisitionFrameRate", config_.frame_rate);
  } else {
    set_bool_value("AcquisitionFrameRateEnable", false);
  }

  // 增大 SDK 内部图像缓存节点数，防止高帧率下瞬时抖动丢帧
  MV_CC_SetImageNodeNum(handle_, 8);

  MVCC_FLOATVALUE resulting_fps{};
  if (MV_CC_GetFloatValue(handle_, "ResultingFrameRate", &resulting_fps) == MV_OK) {
    tools::logger()->info(
      "[HikRobot] Hardware ResultingFrameRate: {:.2f} fps (max={:.2f})", resulting_fps.fCurValue,
      resulting_fps.fMax);
  }

  ret = MV_CC_StartGrabbing(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_StartGrabbing failed: {:#x}", ret);
    MV_CC_CloseDevice(handle_);
    MV_CC_DestroyHandle(handle_);
    handle_ = nullptr;
    return;
  }

  capture_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's capture thread started.");

    capturing_ = true;

    MV_FRAME_OUT raw;

    while (!capture_quit_) {
      unsigned int ret;
      unsigned int nMsec = 100;

      ret = MV_CC_GetImageBuffer(handle_, &raw, nMsec);
      if (ret != MV_OK) {
        tools::logger()->warn("MV_CC_GetImageBuffer failed: {:#x}", ret);
        break;
      }

      auto timestamp = std::chrono::steady_clock::now();
      const auto & frame_info = raw.stFrameInfo;
      cv::Mat dst_image;
      const bool decoded = decode_frame(
        raw.pBufAddr, frame_info.nWidth, frame_info.nHeight, frame_info.enPixelType,
        config_.rotate_180, dst_image);

      ret = MV_CC_FreeImageBuffer(handle_, &raw);
      if (ret != MV_OK) {
        tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
        break;
      }

      if (decoded) {
        queue_.push({dst_image, timestamp});
      }
    }

    capturing_ = false;
    tools::logger()->info("HikRobot's capture thread stopped.");
  }};
}

void HikRobot::capture_stop()
{
  capture_quit_ = true;
  if (capture_thread_.joinable()) capture_thread_.join();

  if (!handle_) return;

  unsigned int ret;

  ret = MV_CC_StopGrabbing(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_StopGrabbing failed: {:#x}", ret);
  }

  ret = MV_CC_CloseDevice(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_CloseDevice failed: {:#x}", ret);
  }

  ret = MV_CC_DestroyHandle(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_DestroyHandle failed: {:#x}", ret);
  }

  handle_ = nullptr;
}

void HikRobot::set_float_value(const std::string & name, double value)
{
  unsigned int ret;

  ret = MV_CC_SetFloatValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetFloatValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_enum_value(const std::string & name, unsigned int value)
{
  unsigned int ret;

  ret = MV_CC_SetEnumValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetEnumValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_int_value(const std::string & name, int64_t value)
{
  unsigned int ret = MV_CC_SetIntValueEx(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetIntValueEx(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_bool_value(const std::string & name, bool value)
{
  unsigned int ret = MV_CC_SetBoolValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetBoolValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

void HikRobot::reset_usb() const
{
  if (vid_ == -1 || pid_ == -1) return;

  // https://github.com/ralight/usb-reset/blob/master/usb-reset.c
  auto handle = libusb_open_device_with_vid_pid(NULL, vid_, pid_);
  if (!handle) {
    tools::logger()->warn("Unable to open usb!");
    return;
  }

  if (libusb_reset_device(handle))
    tools::logger()->warn("Unable to reset usb!");
  else
    tools::logger()->info("Reset usb successfully :)");

  libusb_close(handle);
}

}  // namespace io