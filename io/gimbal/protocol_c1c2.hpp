#ifndef IO__PROTOCOL_C1C2_HPP
#define IO__PROTOCOL_C1C2_HPP

#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "tools/crc.hpp"

namespace io
{
namespace c1c2
{
constexpr uint8_t kA0Header = 0xA0;
constexpr uint8_t kB0Header = 0xB0;
constexpr uint8_t kC1Header = 0xC1;
constexpr uint8_t kC2Header = 0xC2;

constexpr uint8_t kSyncFrameLength = 15;      // 0x0F (A0 / B0 对时帧)
constexpr uint8_t kC1FrameLength = 45;        // 0x2D (26Infantry / autoaim2026@debug 45B 协议)
constexpr uint8_t kC1LegacyFrameLength = 37;  // 0x25 (autoaim2026@main 旧版 37B 协议)
constexpr uint8_t kC2FrameLength = 41;        // 0x29 (PC -> MCU 41B 控制帧)

constexpr uint8_t kCtrlFlagsWorkStateMask = 0x03;
constexpr uint8_t kCtrlFlagsTargetColorShift = 2;
constexpr uint8_t kCtrlFlagsTargetColorMask = 0x03;
constexpr uint8_t kCtrlFlagsMatchFlagMask = 0x80;

// MCU -> PC (0xC1, 45 bytes), 逐字节对齐 26Infantry / autoaim2026@debug PROTOCOL.md
struct __attribute__((packed)) C1RecvPacket
{
  uint8_t header = kC1Header;
  uint8_t length = kC1FrameLength;
  uint8_t ctrl_flags = 0;  // Bit0~1: mode, Bit2~3: enemy_color(0=蓝,1=红,2=灰,3=紫), Bit7: is_match
  float bullet_speed = 0.0f;
  float roll = 0.0f;
  float roll_vel = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_cmd = 0.0f;
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_cmd = 0.0f;
  uint8_t camera_id = 0;
  uint32_t mcu_timestamp = 0;  // TIM5 tick, 1 tick = 100 us
  uint8_t crc8 = 0;
};

static_assert(sizeof(C1RecvPacket) == kC1FrameLength, "C1RecvPacket must be 45 bytes");

// MCU -> PC 旧版 37 字节 0xC1 兼容结构体（无 roll_vel 和 mcu_timestamp）
struct __attribute__((packed)) C1LegacyRecvPacket
{
  uint8_t header = kC1Header;
  uint8_t length = kC1LegacyFrameLength;
  uint8_t ctrl_flags = 0;
  float bullet_speed = 0.0f;
  float roll = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_cmd = 0.0f;
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_cmd = 0.0f;
  uint8_t camera_id = 0;
  uint8_t crc8 = 0;
};

static_assert(
  sizeof(C1LegacyRecvPacket) == kC1LegacyFrameLength, "C1LegacyRecvPacket must be 37 bytes");

// MCU -> PC 同步响应帧 (0xB0, 15 bytes)
struct __attribute__((packed)) B0SyncRespPacket
{
  uint8_t header = kB0Header;
  uint8_t length = kSyncFrameLength;
  uint32_t sequence = 0;
  uint32_t t2_mcu_tick = 0;
  uint32_t t3_mcu_tick = 0;
  uint8_t crc8 = 0;
};

static_assert(sizeof(B0SyncRespPacket) == kSyncFrameLength, "B0SyncRespPacket must be 15 bytes");

// PC -> MCU (0xC2, 41 bytes), 逐字节对齐 26Infantry / autoaim2026 send_handler.cpp
struct __attribute__((packed)) C2SendPacket
{
  uint8_t header = kC2Header;
  uint8_t length = kC2FrameLength;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_acc = 0.0f;
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_acc = 0.0f;
  uint8_t shoot_flag = 0;         // 0: 不发弹, 1: 单发(打符), 2: 连发(自瞄)
  uint16_t shoot_interval = 50;   // 发弹冷却时间 (ms), 26Infantry 下位机默认/限幅下限为 50ms
  uint8_t target_num = 0;         // 0: Sentry, 1~4: 1~4号, 5: Outpost, 6: Base
  uint8_t target_find = 0;        // 0: 未发现目标, 1: 已锁定目标
  uint8_t buff_flag = 0;          // 0: 装甲板, 1: 能量机关
  float vtm_x = 0.0f;             // 图传 UI X 坐标
  float vtm_y = 0.0f;             // 图传 UI Y 坐标
  uint8_t crc8 = 0;
};

static_assert(sizeof(C2SendPacket) == kC2FrameLength, "C2SendPacket must be 41 bytes");

enum class EulerOrder
{
  ZYX,  // 内旋 Z-Y-X: q = q_z(yaw) * q_y(pitch) * q_x(roll) (HW-Components AHRS / autoaim2026@debug)
  ZXY   // 旧版 autoaim2026@main: q = q_z(yaw) * q_x(roll) * q_y(pitch)
};

inline uint8_t unpack_work_state(uint8_t ctrl_flags)
{
  return ctrl_flags & kCtrlFlagsWorkStateMask;
}

// 返回 C1 协议原始颜色编码: 0=Blue, 1=Red, 2=Gray, 3=Purple
inline uint8_t unpack_target_color(uint8_t ctrl_flags)
{
  return static_cast<uint8_t>(
    (ctrl_flags >> kCtrlFlagsTargetColorShift) & kCtrlFlagsTargetColorMask);
}

inline bool unpack_match_flag(uint8_t ctrl_flags)
{
  return (ctrl_flags & kCtrlFlagsMatchFlagMask) != 0;
}

inline uint8_t pack_ctrl_flags(uint8_t work_state, uint8_t target_color, bool is_match)
{
  uint8_t flags = static_cast<uint8_t>(work_state & kCtrlFlagsWorkStateMask);
  flags |=
    static_cast<uint8_t>((target_color & kCtrlFlagsTargetColorMask) << kCtrlFlagsTargetColorShift);
  if (is_match) flags |= kCtrlFlagsMatchFlagMask;
  return flags;
}

inline Eigen::Quaterniond euler_to_quaternion(
  double roll, double pitch, double yaw, EulerOrder order = EulerOrder::ZYX)
{
  const Eigen::AngleAxisd q_yaw(yaw, Eigen::Vector3d::UnitZ());
  const Eigen::AngleAxisd q_pitch(pitch, Eigen::Vector3d::UnitY());
  const Eigen::AngleAxisd q_roll(roll, Eigen::Vector3d::UnitX());

  Eigen::Quaterniond q =
    (order == EulerOrder::ZYX) ? Eigen::Quaterniond(q_yaw * q_pitch * q_roll)
                               : Eigen::Quaterniond(q_yaw * q_roll * q_pitch);
  return q.normalized();
}

inline void finalize_c1_packet(C1RecvPacket & pkt)
{
  pkt.header = kC1Header;
  pkt.length = kC1FrameLength;
  pkt.crc8 = tools::get_crc8_07(reinterpret_cast<const uint8_t *>(&pkt), kC1FrameLength - 1);
}

inline void finalize_c1_legacy_packet(C1LegacyRecvPacket & pkt)
{
  pkt.header = kC1Header;
  pkt.length = kC1LegacyFrameLength;
  pkt.crc8 =
    tools::get_crc8_07(reinterpret_cast<const uint8_t *>(&pkt), kC1LegacyFrameLength - 1);
}

inline void finalize_b0_packet(B0SyncRespPacket & pkt)
{
  pkt.header = kB0Header;
  pkt.length = kSyncFrameLength;
  pkt.crc8 = tools::get_crc8_07(reinterpret_cast<const uint8_t *>(&pkt), kSyncFrameLength - 1);
}

inline void finalize_c2_packet(C2SendPacket & pkt)
{
  pkt.header = kC2Header;
  pkt.length = kC2FrameLength;
  pkt.crc8 = tools::get_crc8_07(reinterpret_cast<const uint8_t *>(&pkt), kC2FrameLength - 1);
}

inline C1RecvPacket promote_legacy_c1(const C1LegacyRecvPacket & legacy)
{
  C1RecvPacket out{};
  out.header = legacy.header;
  out.length = legacy.length;  // 保留 37 方便调用方区分来源版本
  out.ctrl_flags = legacy.ctrl_flags;
  out.bullet_speed = legacy.bullet_speed;
  out.roll = legacy.roll;
  out.roll_vel = 0.0f;
  out.pitch = legacy.pitch;
  out.pitch_vel = legacy.pitch_vel;
  out.pitch_cmd = legacy.pitch_cmd;
  out.yaw = legacy.yaw;
  out.yaw_vel = legacy.yaw_vel;
  out.yaw_cmd = legacy.yaw_cmd;
  out.camera_id = legacy.camera_id;
  out.mcu_timestamp = 0;
  out.crc8 = legacy.crc8;
  return out;
}

// 字节流状态机解析 0xC1 (自动兼容 45B 新版与 37B 旧版) 并平滑跳过 0xB0 (15B) 对时响应帧
// 支持前导噪点、粘包、分包及伪帧头自动恢复
class C1StreamParser
{
public:
  bool feed_byte(uint8_t byte, C1RecvPacket & out_packet)
  {
    switch (state_) {
      case State::WAIT_HEADER:
        if (byte == kC1Header || byte == kB0Header) {
          buffer_[0] = byte;
          pos_ = 1;
          state_ = State::WAIT_LENGTH;
        }
        return false;

      case State::WAIT_LENGTH:
        if (
          buffer_[0] == kC1Header &&
          (byte == kC1FrameLength || byte == kC1LegacyFrameLength)) {
          buffer_[1] = byte;
          expected_len_ = byte;
          pos_ = 2;
          state_ = State::WAIT_PAYLOAD_CRC;
        } else if (buffer_[0] == kB0Header && byte == kSyncFrameLength) {
          buffer_[1] = byte;
          expected_len_ = byte;
          pos_ = 2;
          state_ = State::WAIT_PAYLOAD_CRC;
        } else if (byte == kC1Header || byte == kB0Header) {
          // 连续出现合法帧头字节时，将其当作新帧头继续等长度
          buffer_[0] = byte;
          pos_ = 1;
          state_ = State::WAIT_LENGTH;
        } else {
          ++length_error_count_;
          reset_state();
        }
        return false;

      case State::WAIT_PAYLOAD_CRC:
        buffer_[pos_++] = byte;
        if (pos_ < expected_len_) return false;

        if (tools::check_crc8_07(buffer_.data(), expected_len_)) {
          const uint8_t hdr = buffer_[0];
          const size_t len = expected_len_;
          if (hdr == kC1Header) {
            if (len == kC1FrameLength) {
              std::memcpy(&out_packet, buffer_.data(), kC1FrameLength);
            } else {
              C1LegacyRecvPacket legacy{};
              std::memcpy(&legacy, buffer_.data(), kC1LegacyFrameLength);
              out_packet = promote_legacy_c1(legacy);
            }
            reset_state();
            return true;
          }
          // 合法 0xB0 同步帧：忽略但不计错误
          ++sync_frame_count_;
          reset_state();
          return false;
        }

        // CRC 失败：计数并在当前缓存尾部重扫可能的真实帧头，避免伪帧头吞掉紧随其后的真帧
        ++crc_error_count_;
        const size_t failed_len = expected_len_;
        std::array<uint8_t, kC1FrameLength> failed = buffer_;
        reset_state();
        bool found = false;
        for (size_t i = 1; i < failed_len; ++i) {
          C1RecvPacket candidate{};
          if (feed_byte(failed[i], candidate) && !found) {
            out_packet = candidate;
            found = true;
          }
        }
        return found;
    }
    return false;
  }

  void reset()
  {
    reset_state();
    crc_error_count_ = 0;
    length_error_count_ = 0;
    sync_frame_count_ = 0;
  }

  size_t crc_error_count() const { return crc_error_count_; }
  size_t length_error_count() const { return length_error_count_; }
  size_t sync_frame_count() const { return sync_frame_count_; }

private:
  enum class State
  {
    WAIT_HEADER,
    WAIT_LENGTH,
    WAIT_PAYLOAD_CRC
  };

  void reset_state()
  {
    state_ = State::WAIT_HEADER;
    pos_ = 0;
    expected_len_ = 0;
  }

  State state_ = State::WAIT_HEADER;
  std::array<uint8_t, kC1FrameLength> buffer_{};
  size_t pos_ = 0;
  size_t expected_len_ = 0;
  size_t crc_error_count_ = 0;
  size_t length_error_count_ = 0;
  size_t sync_frame_count_ = 0;
};

}  // namespace c1c2
}  // namespace io

#endif  // IO__PROTOCOL_C1C2_HPP
