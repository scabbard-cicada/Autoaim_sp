#include "gimbal.hpp"

#include <algorithm>
#include <cmath>

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
GimbalConfig Gimbal::parse_config(const YAML::Node & yaml)
{
  GimbalConfig cfg;
  cfg.com_port = tools::read<std::string>(yaml, "com_port");
  if (yaml["serial_protocol"]) cfg.protocol = yaml["serial_protocol"].as<std::string>();
  const bool is_c1c2 = (cfg.protocol == "c1c2" || cfg.protocol == "C1C2");
  if (yaml["baud_rate"]) {
    cfg.baud_rate = yaml["baud_rate"].as<uint32_t>();
  } else if (is_c1c2) {
    cfg.baud_rate = 921600;
  }
  if (yaml["euler_order"]) cfg.euler_order = yaml["euler_order"].as<std::string>();
  if (yaml["enable_feedforward"]) cfg.enable_feedforward = yaml["enable_feedforward"].as<bool>();
  if (yaml["shoot_interval_ms"]) cfg.shoot_interval_ms = yaml["shoot_interval_ms"].as<uint16_t>();
  if (yaml["imu_time_offset_ms"]) cfg.imu_time_offset_ms = yaml["imu_time_offset_ms"].as<double>();
  if (yaml["wait_first_frame_ms"]) cfg.wait_first_frame_ms = yaml["wait_first_frame_ms"].as<int>();
  return cfg;
}

Gimbal::Gimbal(const std::string & config_path)
: Gimbal(parse_config(tools::load(config_path)))
{
}

Gimbal::Gimbal(const GimbalConfig & config) : config_(config)
{
  init();
}

void Gimbal::init()
{
  use_c1c2_ = (config_.protocol == "c1c2" || config_.protocol == "C1C2");
  if (config_.euler_order == "zxy" || config_.euler_order == "ZXY") {
    euler_order_ = c1c2::EulerOrder::ZXY;
  } else {
    euler_order_ = c1c2::EulerOrder::ZYX;
  }

  try {
    open_serial();
  } catch (const std::exception & e) {
    tools::logger()->error(
      "[Gimbal] Failed to open serial {} @ {}: {}", config_.com_port, config_.baud_rate, e.what());
    exit(1);
  }

  tools::logger()->info(
    "[Gimbal] Opened {} @ {} (protocol={}, euler={}, imu_offset={:.1f}ms)", config_.com_port,
    config_.baud_rate, use_c1c2_ ? "c1c2" : "sp",
    euler_order_ == c1c2::EulerOrder::ZYX ? "zyx" : "zxy", config_.imu_time_offset_ms);

  thread_ = std::thread(&Gimbal::read_thread, this);

  if (config_.wait_first_frame_ms > 0) {
    std::unique_lock<std::mutex> lock(q_mutex_);
    const bool got_first = q_cv_.wait_for(
      lock, std::chrono::milliseconds(config_.wait_first_frame_ms),
      [this] { return !q_buffer_.empty() || quit_.load(); });
    if (got_first && !q_buffer_.empty()) {
      tools::logger()->info("[Gimbal] First q received.");
    } else {
      tools::logger()->warn(
        "[Gimbal] Timed out ({} ms) waiting for first frame; continuing without initial q.",
        config_.wait_first_frame_ms);
    }
  }
}

void Gimbal::open_serial()
{
  serial_.setPort(config_.com_port);
  serial_.setBaudrate(config_.baud_rate);
  serial_.setBytesize(serial::eightbits);
  serial_.setParity(serial::parity_none);
  serial_.setStopbits(serial::stopbits_one);
  serial_.setFlowcontrol(serial::flowcontrol_none);
  auto timeout = serial::Timeout::simpleTimeout(50);
  serial_.setTimeout(timeout);
  serial_.open();
}

Gimbal::~Gimbal()
{
  quit_ = true;
  q_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  std::lock_guard<std::mutex> tx_lock(tx_mutex_);
  if (serial_.isOpen()) serial_.close();
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}

std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

void Gimbal::push_quat(const Eigen::Quaterniond & q, std::chrono::steady_clock::time_point t)
{
  {
    std::lock_guard<std::mutex> lock(q_mutex_);
    if (q_buffer_.size() >= kMaxQuatBufferSize) {
      q_buffer_.pop_front();
    }
    q_buffer_.emplace_back(q.normalized(), t);
  }
  q_cv_.notify_all();
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  std::unique_lock<std::mutex> lock(q_mutex_);

  if (q_buffer_.empty() || q_buffer_.back().second < t) {
    q_cv_.wait_for(lock, std::chrono::milliseconds(20), [this, t] {
      return quit_.load() || (!q_buffer_.empty() && q_buffer_.back().second >= t);
    });
  }

  if (q_buffer_.empty()) {
    return Eigen::Quaterniond::Identity();
  }

  if (t <= q_buffer_.front().second) {
    return q_buffer_.front().first;
  }

  if (t >= q_buffer_.back().second) {
    return q_buffer_.back().first;
  }

  auto it = std::lower_bound(
    q_buffer_.begin(), q_buffer_.end(), t,
    [](const TimedQuat & elem, const std::chrono::steady_clock::time_point & target) {
      return elem.second < target;
    });

  if (it == q_buffer_.begin()) return it->first;

  const auto prev = std::prev(it);
  const double t_ab = tools::delta_time(it->second, prev->second);
  if (t_ab <= 1e-9) return it->first;

  const double t_ac = tools::delta_time(t, prev->second);
  const double k = std::clamp(t_ac / t_ab, 0.0, 1.0);
  return prev->first.slerp(k, it->first).normalized();
}

void Gimbal::send(io::VisionToGimbal VisionToGimbal)
{
  if (use_c1c2_) {
    const bool control = (VisionToGimbal.mode != 0);
    const bool fire = (VisionToGimbal.mode == 2);
    send(
      control, fire, VisionToGimbal.yaw, VisionToGimbal.yaw_vel, VisionToGimbal.yaw_acc,
      VisionToGimbal.pitch, VisionToGimbal.pitch_vel, VisionToGimbal.pitch_acc);
    return;
  }

  std::lock_guard<std::mutex> tx_lock(tx_mutex_);
  tx_data_.mode = VisionToGimbal.mode;
  tx_data_.yaw = VisionToGimbal.yaw;
  tx_data_.yaw_vel = VisionToGimbal.yaw_vel;
  tx_data_.yaw_acc = VisionToGimbal.yaw_acc;
  tx_data_.pitch = VisionToGimbal.pitch;
  tx_data_.pitch_vel = VisionToGimbal.pitch_vel;
  tx_data_.pitch_acc = VisionToGimbal.pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc)
{
  if (use_c1c2_) {
    GimbalMode cur_mode;
    GimbalState cur_state;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cur_mode = mode_;
      cur_state = state_;
    }

    c1c2::C2SendPacket pkt{};
    const bool is_buff = (cur_mode == GimbalMode::SMALL_BUFF || cur_mode == GimbalMode::BIG_BUFF);
    const bool angles_finite = std::isfinite(yaw) && std::isfinite(pitch);
    const bool valid_control = control && angles_finite;
    if (control && !angles_finite) {
      tools::logger()->warn(
        "[Gimbal] Non-finite aim command rejected (yaw={}, pitch={}); holding current pose.", yaw,
        pitch);
    }

    pkt.buff_flag = is_buff ? 1 : 0;
    pkt.target_find = valid_control ? 1 : 0;
    pkt.shoot_flag = (!valid_control || !fire) ? 0 : (is_buff ? 1 : 2);
    pkt.shoot_interval = config_.shoot_interval_ms;
    pkt.target_num = 0;

    if (valid_control) {
      pkt.yaw = yaw;
      pkt.pitch = pitch;
      if (config_.enable_feedforward) {
        pkt.yaw_vel = std::isfinite(yaw_vel) ? yaw_vel : 0.0f;
        pkt.yaw_acc = std::isfinite(yaw_acc) ? yaw_acc : 0.0f;
        pkt.pitch_vel = std::isfinite(pitch_vel) ? pitch_vel : 0.0f;
        pkt.pitch_acc = std::isfinite(pitch_acc) ? pitch_acc : 0.0f;
      }
    } else {
      // 无目标或异常值时回填当前云台角，防止下位机误回零甩头
      pkt.yaw = std::isfinite(cur_state.yaw) ? cur_state.yaw : 0.0f;
      pkt.pitch = std::isfinite(cur_state.pitch) ? cur_state.pitch : 0.0f;
    }

    send_c2(pkt);
    return;
  }

  std::lock_guard<std::mutex> tx_lock(tx_mutex_);
  tx_data_.mode = control ? (fire ? 2 : 1) : 0;
  tx_data_.yaw = yaw;
  tx_data_.yaw_vel = yaw_vel;
  tx_data_.yaw_acc = yaw_acc;
  tx_data_.pitch = pitch;
  tx_data_.pitch_vel = pitch_vel;
  tx_data_.pitch_acc = pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send_c2(c1c2::C2SendPacket packet)
{
  const float yaw = packet.yaw;
  const float pitch = packet.pitch;
  if (!std::isfinite(yaw) || !std::isfinite(pitch)) {
    tools::logger()->warn(
      "[Gimbal] Refusing to send C2 packet with non-finite yaw/pitch (yaw={}, pitch={}).", yaw,
      pitch);
    return;
  }
  if (!std::isfinite(packet.yaw_vel)) packet.yaw_vel = 0.0f;
  if (!std::isfinite(packet.yaw_acc)) packet.yaw_acc = 0.0f;
  if (!std::isfinite(packet.pitch_vel)) packet.pitch_vel = 0.0f;
  if (!std::isfinite(packet.pitch_acc)) packet.pitch_acc = 0.0f;
  if (!std::isfinite(packet.vtm_x)) packet.vtm_x = 0.0f;
  if (!std::isfinite(packet.vtm_y)) packet.vtm_y = 0.0f;

  c1c2::finalize_c2_packet(packet);

  std::lock_guard<std::mutex> tx_lock(tx_mutex_);
  try {
    serial_.write(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write C2 packet: {}", e.what());
  }
}

bool Gimbal::read(uint8_t * buffer, size_t size)
{
  try {
    return serial_.read(buffer, size) == size;
  } catch (const std::exception & e) {
    return false;
  }
}

void Gimbal::update_mode_locked(uint8_t raw_mode)
{
  switch (raw_mode) {
    case 0:
      mode_ = GimbalMode::IDLE;
      break;
    case 1:
      mode_ = GimbalMode::AUTO_AIM;
      break;
    case 2:
      mode_ = GimbalMode::SMALL_BUFF;
      break;
    case 3:
      mode_ = GimbalMode::BIG_BUFF;
      break;
    default:
      mode_ = GimbalMode::IDLE;
      tools::logger()->warn("[Gimbal] Invalid mode: {}", raw_mode);
      break;
  }
}

void Gimbal::read_thread()
{
  tools::logger()->info("[Gimbal] read_thread started.");
  if (use_c1c2_) {
    read_loop_c1c2();
  } else {
    read_loop_sp();
  }
  tools::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::read_loop_sp()
{
  int error_count = 0;

  while (!quit_) {
    if (error_count > 5000) {
      error_count = 0;
      tools::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    if (!read(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_.head))) {
      error_count++;
      continue;
    }

    if (rx_data_.head[0] != 'S' || rx_data_.head[1] != 'P') continue;

    auto t = std::chrono::steady_clock::now();

    if (!read(
          reinterpret_cast<uint8_t *>(&rx_data_) + sizeof(rx_data_.head),
          sizeof(rx_data_) - sizeof(rx_data_.head))) {
      error_count++;
      continue;
    }

    if (!tools::check_crc16(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_))) {
      crc_error_count_.fetch_add(1);
      tools::logger()->debug("[Gimbal] CRC16 check failed.");
      continue;
    }

    error_count = 0;
    Eigen::Quaterniond q(rx_data_.q[0], rx_data_.q[1], rx_data_.q[2], rx_data_.q[3]);
    push_quat(q, t);
    rx_count_.fetch_add(1);

    std::lock_guard<std::mutex> lock(mutex_);
    state_.yaw = rx_data_.yaw;
    state_.yaw_vel = rx_data_.yaw_vel;
    state_.pitch = rx_data_.pitch;
    state_.pitch_vel = rx_data_.pitch_vel;
    state_.bullet_speed = rx_data_.bullet_speed;
    state_.bullet_count = rx_data_.bullet_count;
    update_mode_locked(rx_data_.mode);
  }
}

void Gimbal::read_loop_c1c2()
{
  uint8_t buf[512];
  int error_count = 0;

  while (!quit_) {
    if (error_count > 200) {
      error_count = 0;
      tools::logger()->warn("[Gimbal] Too many serial errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    size_t n = 0;
    try {
      const size_t avail = serial_.available();
      const size_t to_read = (avail > 0) ? std::min(avail, sizeof(buf)) : 1;
      n = serial_.read(buf, to_read);
    } catch (const std::exception & e) {
      error_count++;
      tools::logger()->debug("[Gimbal] Serial read error: {}", e.what());
      continue;
    }

    if (n == 0) {
      continue;  // 50ms 正常超时，继续检查 quit_
    }

    error_count = 0;
    const auto now = std::chrono::steady_clock::now();

    for (size_t i = 0; i < n; ++i) {
      c1c2::C1RecvPacket pkt;
      if (c1_parser_.feed_byte(buf[i], pkt)) {
        handle_c1_packet(pkt, now);
      }
    }
    crc_error_count_.store(c1_parser_.crc_error_count());
  }
}

void Gimbal::handle_c1_packet(
  const c1c2::C1RecvPacket & pkt, std::chrono::steady_clock::time_point timestamp)
{
  const float roll = pkt.roll;
  const float pitch = pkt.pitch;
  const float yaw = pkt.yaw;
  if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) {
    tools::logger()->warn(
      "[Gimbal] Dropping C1 packet with non-finite Euler angles (R={}, P={}, Y={}).", roll, pitch,
      yaw);
    return;
  }

  const Eigen::Quaterniond q = c1c2::euler_to_quaternion(roll, pitch, yaw, euler_order_);
  const auto offset = std::chrono::microseconds(
    static_cast<int64_t>(std::llround(config_.imu_time_offset_ms * 1000.0)));
  push_quat(q, timestamp - offset);
  rx_count_.fetch_add(1);

  std::lock_guard<std::mutex> lock(mutex_);
  state_.bullet_speed = pkt.bullet_speed;
  state_.roll = pkt.roll;
  state_.roll_vel = pkt.roll_vel;
  state_.pitch = pkt.pitch;
  state_.pitch_vel = pkt.pitch_vel;
  state_.pitch_cmd = pkt.pitch_cmd;
  state_.yaw = pkt.yaw;
  state_.yaw_vel = pkt.yaw_vel;
  state_.yaw_cmd = pkt.yaw_cmd;
  state_.enemy_color = c1c2::unpack_target_color(pkt.ctrl_flags);
  state_.is_match = c1c2::unpack_match_flag(pkt.ctrl_flags);
  state_.camera_id = pkt.camera_id;
  state_.mcu_timestamp = pkt.mcu_timestamp;
  update_mode_locked(c1c2::unpack_work_state(pkt.ctrl_flags));
}

void Gimbal::reconnect()
{
  int max_retry_count = 10;
  for (int i = 0; i < max_retry_count && !quit_; ++i) {
    tools::logger()->warn("[Gimbal] Reconnecting serial, attempt {}/{}...", i + 1, max_retry_count);
    try {
      std::lock_guard<std::mutex> tx_lock(tx_mutex_);
      if (serial_.isOpen()) serial_.close();
    } catch (...) {
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));

    try {
      std::lock_guard<std::mutex> tx_lock(tx_mutex_);
      open_serial();
      c1_parser_.reset();
      {
        std::lock_guard<std::mutex> q_lock(q_mutex_);
        q_buffer_.clear();
      }
      tools::logger()->info("[Gimbal] Reconnected serial successfully.");
      break;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Reconnect failed: {}", e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
}

}  // namespace io