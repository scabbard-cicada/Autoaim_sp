#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "io/gimbal/gimbal.hpp"
#include "io/gimbal/protocol_c1c2.hpp"
#include "tools/crc.hpp"
#include "tools/math_tools.hpp"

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

uint8_t crc8_07_bitwise_reference(const uint8_t * data, size_t len)
{
  uint8_t crc = 0x00;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      if (crc & 0x80) {
        crc = static_cast<uint8_t>((crc << 1) ^ 0x07);
      } else {
        crc = static_cast<uint8_t>(crc << 1);
      }
    }
  }
  return crc;
}

void test_packet_layout_and_offsets()
{
  using io::c1c2::B0SyncRespPacket;
  using io::c1c2::C1LegacyRecvPacket;
  using io::c1c2::C1RecvPacket;
  using io::c1c2::C2SendPacket;

  // 45B 新版 0xC1 (26Infantry / autoaim2026@debug)
  check(sizeof(C1RecvPacket) == 45, "C1RecvPacket size == 45 bytes");
  check(offsetof(C1RecvPacket, header) == 0, "C1(45B) offset header == 0");
  check(offsetof(C1RecvPacket, length) == 1, "C1(45B) offset length == 1");
  check(offsetof(C1RecvPacket, ctrl_flags) == 2, "C1(45B) offset ctrl_flags == 2");
  check(offsetof(C1RecvPacket, bullet_speed) == 3, "C1(45B) offset bullet_speed == 3");
  check(offsetof(C1RecvPacket, roll) == 7, "C1(45B) offset roll == 7");
  check(offsetof(C1RecvPacket, roll_vel) == 11, "C1(45B) offset roll_vel == 11");
  check(offsetof(C1RecvPacket, pitch) == 15, "C1(45B) offset pitch == 15");
  check(offsetof(C1RecvPacket, pitch_vel) == 19, "C1(45B) offset pitch_vel == 19");
  check(offsetof(C1RecvPacket, pitch_cmd) == 23, "C1(45B) offset pitch_cmd == 23");
  check(offsetof(C1RecvPacket, yaw) == 27, "C1(45B) offset yaw == 27");
  check(offsetof(C1RecvPacket, yaw_vel) == 31, "C1(45B) offset yaw_vel == 31");
  check(offsetof(C1RecvPacket, yaw_cmd) == 35, "C1(45B) offset yaw_cmd == 35");
  check(offsetof(C1RecvPacket, camera_id) == 39, "C1(45B) offset camera_id == 39");
  check(offsetof(C1RecvPacket, mcu_timestamp) == 40, "C1(45B) offset mcu_timestamp == 40");
  check(offsetof(C1RecvPacket, crc8) == 44, "C1(45B) offset crc8 == 44");

  // 37B 旧版 0xC1 兼容布局
  check(sizeof(C1LegacyRecvPacket) == 37, "C1LegacyRecvPacket size == 37 bytes");
  check(offsetof(C1LegacyRecvPacket, pitch) == 11, "C1(37B) offset pitch == 11");
  check(offsetof(C1LegacyRecvPacket, yaw) == 23, "C1(37B) offset yaw == 23");
  check(offsetof(C1LegacyRecvPacket, crc8) == 36, "C1(37B) offset crc8 == 36");

  // 15B 0xB0 对时响应帧布局
  check(sizeof(B0SyncRespPacket) == 15, "B0SyncRespPacket size == 15 bytes");
  check(offsetof(B0SyncRespPacket, sequence) == 2, "B0 offset sequence == 2");
  check(offsetof(B0SyncRespPacket, t2_mcu_tick) == 6, "B0 offset t2_mcu_tick == 6");
  check(offsetof(B0SyncRespPacket, t3_mcu_tick) == 10, "B0 offset t3_mcu_tick == 10");
  check(offsetof(B0SyncRespPacket, crc8) == 14, "B0 offset crc8 == 14");

  // 41B 0xC2 发送帧布局
  check(sizeof(C2SendPacket) == 41, "C2SendPacket size == 41 bytes");
  check(offsetof(C2SendPacket, header) == 0, "C2 offset header == 0");
  check(offsetof(C2SendPacket, length) == 1, "C2 offset length == 1");
  check(offsetof(C2SendPacket, pitch) == 2, "C2 offset pitch == 2");
  check(offsetof(C2SendPacket, pitch_vel) == 6, "C2 offset pitch_vel == 6");
  check(offsetof(C2SendPacket, pitch_acc) == 10, "C2 offset pitch_acc == 10");
  check(offsetof(C2SendPacket, yaw) == 14, "C2 offset yaw == 14");
  check(offsetof(C2SendPacket, yaw_vel) == 18, "C2 offset yaw_vel == 18");
  check(offsetof(C2SendPacket, yaw_acc) == 22, "C2 offset yaw_acc == 22");
  check(offsetof(C2SendPacket, shoot_flag) == 26, "C2 offset shoot_flag == 26");
  check(offsetof(C2SendPacket, shoot_interval) == 27, "C2 offset shoot_interval == 27");
  check(offsetof(C2SendPacket, target_num) == 29, "C2 offset target_num == 29");
  check(offsetof(C2SendPacket, target_find) == 30, "C2 offset target_find == 30");
  check(offsetof(C2SendPacket, buff_flag) == 31, "C2 offset buff_flag == 31");
  check(offsetof(C2SendPacket, vtm_x) == 32, "C2 offset vtm_x == 32");
  check(offsetof(C2SendPacket, vtm_y) == 36, "C2 offset vtm_y == 36");
  check(offsetof(C2SendPacket, crc8) == 40, "C2 offset crc8 == 40");

  C2SendPacket default_c2{};
  check(default_c2.shoot_interval == 50, "C2SendPacket default shoot_interval == 50 ms");
}

void test_crc8_07()
{
  bool all_single_match = true;
  for (int v = 0; v < 256; ++v) {
    uint8_t b = static_cast<uint8_t>(v);
    if (tools::get_crc8_07(&b, 1) != crc8_07_bitwise_reference(&b, 1)) {
      all_single_match = false;
      break;
    }
  }
  check(all_single_match, "CRC8-0x07 table matches bitwise poly=0x07 init=0x00 for all 256 bytes");

  const uint8_t vec[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  check(tools::get_crc8_07(vec, sizeof(vec)) == 0xF4, "CRC8-0x07('123456789') == 0xF4");

  io::c1c2::C1RecvPacket pkt{};
  pkt.ctrl_flags = io::c1c2::pack_ctrl_flags(1, 1, true);
  pkt.bullet_speed = 23.7f;
  pkt.roll = 0.05f;
  pkt.roll_vel = 0.12f;
  pkt.pitch = -0.15f;
  pkt.yaw = 0.42f;
  pkt.mcu_timestamp = 123456u;
  io::c1c2::finalize_c1_packet(pkt);

  const auto * raw = reinterpret_cast<const uint8_t *>(&pkt);
  check(
    pkt.crc8 == crc8_07_bitwise_reference(raw, sizeof(pkt) - 1),
    "C1(45B) packet CRC8 matches bitwise reference");
  check(tools::check_crc8_07(raw, sizeof(pkt)), "check_crc8_07 passes valid 45B C1 packet");

  auto corrupted = pkt;
  corrupted.mcu_timestamp = 123457u;
  check(
    !tools::check_crc8_07(reinterpret_cast<const uint8_t *>(&corrupted), sizeof(corrupted)),
    "check_crc8_07 rejects corrupted 45B C1 packet");
}

void test_ctrl_flags_and_parser()
{
  const uint8_t flags = io::c1c2::pack_ctrl_flags(2, 1, true);
  check(io::c1c2::unpack_work_state(flags) == 2, "ctrl_flags: work_state == 2 (SMALL_BUFF)");
  check(io::c1c2::unpack_target_color(flags) == 1, "ctrl_flags: target_color == 1 (RED)");
  check(io::c1c2::unpack_match_flag(flags), "ctrl_flags: is_match == true");

  const uint8_t flags_blue = io::c1c2::pack_ctrl_flags(1, 0, false);
  check(io::c1c2::unpack_work_state(flags_blue) == 1, "ctrl_flags: work_state == 1 (AUTO_AIM)");
  check(io::c1c2::unpack_target_color(flags_blue) == 0, "ctrl_flags: target_color == 0 (BLUE)");
  check(!io::c1c2::unpack_match_flag(flags_blue), "ctrl_flags: is_match == false");

  // 帧 1: 45B 新版 C1
  io::c1c2::C1RecvPacket p1{};
  p1.ctrl_flags = flags_blue;
  p1.bullet_speed = 23.7f;
  p1.roll = 0.02f;
  p1.roll_vel = 0.33f;
  p1.pitch = -0.25f;
  p1.yaw = 1.10f;
  p1.camera_id = 1;
  p1.mcu_timestamp = 987654u;
  io::c1c2::finalize_c1_packet(p1);

  // 中间插入合法 15B 0xB0 同步帧
  io::c1c2::B0SyncRespPacket b0{};
  b0.sequence = 7u;
  b0.t2_mcu_tick = 987660u;
  b0.t3_mcu_tick = 987662u;
  io::c1c2::finalize_b0_packet(b0);

  // 帧 2: 37B 旧版 C1 兼容测试
  io::c1c2::C1LegacyRecvPacket p_legacy{};
  p_legacy.ctrl_flags = flags;
  p_legacy.bullet_speed = 24.0f;
  p_legacy.roll = -0.04f;
  p_legacy.pitch = 0.18f;
  p_legacy.yaw = -0.75f;
  p_legacy.camera_id = 2;
  io::c1c2::finalize_c1_legacy_packet(p_legacy);

  // 帧 3: 粘包 45B 新版 C1
  io::c1c2::C1RecvPacket p3 = p1;
  p3.ctrl_flags = flags;
  p3.yaw = -0.50f;
  p3.mcu_timestamp = 987754u;
  io::c1c2::finalize_c1_packet(p3);

  // 构造恶劣字节流：垃圾 + 错长度 + 连续 0xC1 + 伪 0xC1 0x2D 夹真帧 p1 + 0xB0 + 37B p_legacy + 45B p3
  std::vector<uint8_t> stream = {0x00, 0xFF, 0xC1, 0x10, 0xC1, 0xC1, 0x2D, 0xAA, 0xBB};
  const auto * raw1 = reinterpret_cast<const uint8_t *>(&p1);
  const auto * raw_b0 = reinterpret_cast<const uint8_t *>(&b0);
  const auto * raw_leg = reinterpret_cast<const uint8_t *>(&p_legacy);
  const auto * raw3 = reinterpret_cast<const uint8_t *>(&p3);
  stream.insert(stream.end(), raw1, raw1 + sizeof(p1));
  stream.insert(stream.end(), raw_b0, raw_b0 + sizeof(b0));
  stream.insert(stream.end(), raw_leg, raw_leg + sizeof(p_legacy));
  stream.insert(stream.end(), raw3, raw3 + sizeof(p3));

  io::c1c2::C1StreamParser parser;
  std::vector<io::c1c2::C1RecvPacket> decoded;
  for (uint8_t b : stream) {
    io::c1c2::C1RecvPacket out;
    if (parser.feed_byte(b, out)) {
      decoded.push_back(out);
    }
  }

  check(
    decoded.size() == 3,
    "C1StreamParser recovered 45B + legacy 37B + sticky 45B frames across noise/fake-header/0xB0");
  if (decoded.size() == 3) {
    check(
      decoded[0].length == 45 && std::abs(decoded[0].yaw - 1.10f) < 1e-6f &&
        std::abs(decoded[0].roll_vel - 0.33f) < 1e-6f && decoded[0].mcu_timestamp == 987654u,
      "C1StreamParser frame 1 (45B) payload & mcu_timestamp intact");
    check(
      decoded[1].length == 37 && std::abs(decoded[1].yaw - (-0.75f)) < 1e-6f &&
        decoded[1].roll_vel == 0.0f && decoded[1].mcu_timestamp == 0u && decoded[1].camera_id == 2,
      "C1StreamParser frame 2 (legacy 37B) auto-promoted cleanly");
    check(
      decoded[2].length == 45 && std::abs(decoded[2].yaw - (-0.50f)) < 1e-6f &&
        decoded[2].mcu_timestamp == 987754u && io::c1c2::unpack_match_flag(decoded[2].ctrl_flags),
      "C1StreamParser frame 3 (45B sticky) payload intact");
  }
  check(parser.sync_frame_count() == 1, "C1StreamParser skipped 1 valid 0xB0 sync frame cleanly");
  check(parser.crc_error_count() == 1, "C1StreamParser counted exactly 1 fake-header CRC error");
  check(parser.length_error_count() == 1, "C1StreamParser counted exactly 1 bad-length error");
}

void test_euler_to_quaternion()
{
  // FLU 右手系正方向检验（默认顺序 ZYX）：
  auto q_yaw = io::c1c2::euler_to_quaternion(0.0, 0.0, 0.5);
  Eigen::Vector3d v_yaw = q_yaw * Eigen::Vector3d::UnitX();
  check(
    v_yaw.x() > 0.0 && v_yaw.y() > 0.4 && std::abs(v_yaw.z()) < 1e-9,
    "FLU +yaw rotates +X toward +Y (left)");

  auto q_pitch = io::c1c2::euler_to_quaternion(0.0, 0.5, 0.0);
  Eigen::Vector3d v_pitch = q_pitch * Eigen::Vector3d::UnitX();
  check(
    v_pitch.x() > 0.0 && std::abs(v_pitch.y()) < 1e-9 && v_pitch.z() < -0.4,
    "FLU +pitch rotates +X toward -Z (nose down)");

  auto q_roll = io::c1c2::euler_to_quaternion(0.5, 0.0, 0.0);
  Eigen::Vector3d v_roll = q_roll * Eigen::Vector3d::UnitY();
  check(
    std::abs(v_roll.x()) < 1e-9 && v_roll.y() > 0.0 && v_roll.z() > 0.4,
    "FLU +roll rotates +Y toward +Z (right tilt)");

  // 默认顺序必须为 ZYX，与 tools::eulers(..., 2, 1, 0) / HW-Components AHRS 完全往返一致
  const double r = 0.12, p = -0.25, y = 0.85;
  auto q_default = io::c1c2::euler_to_quaternion(r, p, y);
  auto q_zyx = io::c1c2::euler_to_quaternion(r, p, y, io::c1c2::EulerOrder::ZYX);
  check(q_default.angularDistance(q_zyx) < 1e-12, "euler_to_quaternion defaults to ZYX");

  Eigen::Vector3d ypr = tools::eulers(q_default, 2, 1, 0);
  check(
    std::abs(ypr[0] - y) < 1e-6 && std::abs(ypr[1] - p) < 1e-6 && std::abs(ypr[2] - r) < 1e-6,
    "Default ZYX quaternion round-trips with tools::eulers(2,1,0)");

  // roll == 0 时 ZXY 与 ZYX 等价
  auto q_zxy_zero_roll = io::c1c2::euler_to_quaternion(0.0, p, y, io::c1c2::EulerOrder::ZXY);
  auto q_zyx_zero_roll = io::c1c2::euler_to_quaternion(0.0, p, y, io::c1c2::EulerOrder::ZYX);
  check(q_zxy_zero_roll.angularDistance(q_zyx_zero_roll) < 1e-9, "ZXY == ZYX when roll == 0");
}

void test_gimbal_yaml_config()
{
  const YAML::Node legacy = YAML::Load("com_port: /dev/gimbal\n");
  auto cfg_legacy = io::Gimbal::parse_config(legacy);
  check(cfg_legacy.com_port == "/dev/gimbal", "legacy gimbal yaml: com_port");
  check(cfg_legacy.protocol == "sp", "legacy gimbal yaml: protocol defaults sp");
  check(cfg_legacy.baud_rate == 115200, "legacy gimbal yaml: baud_rate defaults 115200");
  check(cfg_legacy.euler_order == "zyx", "legacy gimbal yaml: euler_order defaults zyx");

  // c1c2 未显式配置 baud_rate 时默认 921600 (26Infantry)
  const YAML::Node c1c2_min = YAML::Load(R"(
com_port: /dev/ttyUSB0
serial_protocol: c1c2
)");
  auto cfg_min = io::Gimbal::parse_config(c1c2_min);
  check(cfg_min.protocol == "c1c2", "c1c2 minimal yaml: protocol == c1c2");
  check(cfg_min.baud_rate == 921600, "c1c2 minimal yaml: baud_rate defaults 921600");
  check(cfg_min.euler_order == "zyx", "c1c2 minimal yaml: euler_order defaults zyx");
  check(cfg_min.shoot_interval_ms == 50, "c1c2 minimal yaml: shoot_interval_ms defaults 50");
  check(std::abs(cfg_min.imu_time_offset_ms) < 1e-9, "c1c2 minimal yaml: imu_time_offset_ms defaults 0");

  const YAML::Node c1c2_full = YAML::Load(R"(
com_port: /dev/ttyUSB0
baud_rate: 115200
serial_protocol: c1c2
euler_order: zxy
enable_feedforward: true
shoot_interval_ms: 80
imu_time_offset_ms: 7.5
wait_first_frame_ms: 500
)");
  auto cfg = io::Gimbal::parse_config(c1c2_full);
  check(cfg.com_port == "/dev/ttyUSB0", "c1c2 full yaml: com_port");
  check(cfg.baud_rate == 115200, "c1c2 full yaml: explicit baud_rate override");
  check(cfg.euler_order == "zxy", "c1c2 full yaml: euler_order == zxy");
  check(cfg.enable_feedforward, "c1c2 full yaml: enable_feedforward == true");
  check(cfg.shoot_interval_ms == 80, "c1c2 full yaml: shoot_interval_ms == 80");
  check(std::abs(cfg.imu_time_offset_ms - 7.5) < 1e-9, "c1c2 full yaml: imu_time_offset_ms == 7.5");
  check(cfg.wait_first_frame_ms == 500, "c1c2 full yaml: wait_first_frame_ms == 500");
}
}  // namespace

int main()
{
  test_packet_layout_and_offsets();
  test_crc8_07();
  test_ctrl_flags_and_parser();
  test_euler_to_quaternion();
  test_gimbal_yaml_config();

  if (g_failures > 0) {
    std::cerr << "\nTotal failures: " << g_failures << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "\nAll protocol_c1c2_test checks PASSED." << std::endl;
  return EXIT_SUCCESS;
}
