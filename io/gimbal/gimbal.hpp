#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

#include "io/gimbal/protocol_c1c2.hpp"
#include "serial/serial.h"

namespace io
{
struct __attribute__((packed)) GimbalToVision
{
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 空闲, 1: 自瞄, 2: 小符, 3: 大符
  float q[4];    // wxyz顺序
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;  // 子弹累计发送次数
  uint16_t crc16;
};

static_assert(sizeof(GimbalToVision) <= 64);

struct __attribute__((packed)) VisionToGimbal
{
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 不控制, 1: 控制云台但不开火，2: 控制云台且开火
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  uint16_t crc16;
};

static_assert(sizeof(VisionToGimbal) <= 64);

enum class GimbalMode
{
  IDLE,        // 空闲
  AUTO_AIM,    // 自瞄
  SMALL_BUFF,  // 小符
  BIG_BUFF     // 大符
};

struct GimbalState
{
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_cmd = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_cmd = 0.0f;
  float roll = 0.0f;
  float roll_vel = 0.0f;
  float bullet_speed = 0.0f;
  uint16_t bullet_count = 0;
  uint8_t enemy_color = 0;     // C1 协议编码: 0=蓝, 1=红, 2=灰, 3=紫
  bool is_match = false;       // C1 ctrl_flags Bit7: 比赛录包标志
  uint8_t camera_id = 0;
  uint32_t mcu_timestamp = 0;  // C1 45B 协议 MCU TIM5 tick (1 tick = 100 us)
};

struct GimbalConfig
{
  std::string com_port;
  uint32_t baud_rate = 115200;      // sp 默认 115200；YAML 中 c1c2 未显式配置时自动默认 921600
  std::string protocol = "sp";      // "sp" (原有 'S','P'+CRC16) 或 "c1c2" (26Infantry 0xC1/0xC2+CRC8-0x07)
  std::string euler_order = "zyx";  // c1c2 欧拉角顺序: "zyx" (26Infantry/HW-Components) 或 "zxy"
  bool enable_feedforward = false;  // c1c2 下发时是否带入 vel/acc 前馈
  uint16_t shoot_interval_ms = 50;  // c1c2 自瞄默认发弹冷却间隔 (ms)
  double imu_time_offset_ms = 0.0;  // c1c2 串口接收时间补偿 (ms)，入队四元数时从本地时间减去
  int wait_first_frame_ms = 2000;   // 构造时等待首帧超时 (ms), <=0 不阻塞
};

class Gimbal
{
public:
  explicit Gimbal(const std::string & config_path);
  explicit Gimbal(const GimbalConfig & config);

  ~Gimbal();

  static GimbalConfig parse_config(const YAML::Node & yaml);

  GimbalMode mode() const;
  GimbalState state() const;
  std::string str(GimbalMode mode) const;
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);

  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc);

  void send(io::VisionToGimbal VisionToGimbal);
  void send_c2(c1c2::C2SendPacket packet);

  bool is_c1c2() const { return use_c1c2_; }
  uint64_t rx_count() const { return rx_count_.load(); }
  size_t crc_error_count() const { return crc_error_count_.load(); }

private:
  using TimedQuat = std::pair<Eigen::Quaterniond, std::chrono::steady_clock::time_point>;

  GimbalConfig config_;
  bool use_c1c2_ = false;
  c1c2::EulerOrder euler_order_ = c1c2::EulerOrder::ZYX;

  serial::Serial serial_;
  mutable std::mutex tx_mutex_;

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;

  GimbalToVision rx_data_{};
  VisionToGimbal tx_data_{};
  c1c2::C1StreamParser c1_parser_;

  GimbalMode mode_ = GimbalMode::IDLE;
  GimbalState state_{};

  std::deque<TimedQuat> q_buffer_;
  mutable std::mutex q_mutex_;
  std::condition_variable q_cv_;
  static constexpr size_t kMaxQuatBufferSize = 500;

  std::atomic<uint64_t> rx_count_{0};
  std::atomic<size_t> crc_error_count_{0};

  void init();
  void open_serial();
  void push_quat(const Eigen::Quaterniond & q, std::chrono::steady_clock::time_point t);
  bool read(uint8_t * buffer, size_t size);
  void read_thread();
  void read_loop_sp();
  void read_loop_c1c2();
  void handle_c1_packet(
    const c1c2::C1RecvPacket & pkt, std::chrono::steady_clock::time_point timestamp);
  void update_mode_locked(uint8_t raw_mode);
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP