#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

#include "io/gimbal/gimbal.hpp"
#include "io/gimbal/protocol_c1c2.hpp"
#include "tools/crc.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |        | 输出命令行参数说明}"
  "{port p         |        | 实机串口路径，如 /dev/ttyUSB0；留空则运行虚拟串口自动回环自测}"
  "{baud b         | 921600 | 波特率 (默认 921600, 对应 26Infantry)}"
  "{euler e        | zyx    | 欧拉角顺序: zyx (默认, 对应 26Infantry) 或 zxy}"
  "{offset o       | 0.0    | IMU 接收时间补偿 imu_time_offset_ms (ms)}"
  "{tx             | false  | 实机模式下是否周期发送安全空包 0xC2 (target_find=0)}";

namespace
{
const char * color_str(uint8_t c1_color)
{
  switch (c1_color) {
    case 0:
      return "BLUE(0)";
    case 1:
      return "RED(1)";
    case 2:
      return "GRAY(2)";
    case 3:
      return "PURPLE(3)";
    default:
      return "UNKNOWN";
  }
}

bool set_raw_pty(int fd)
{
  termios tio{};
  if (tcgetattr(fd, &tio) != 0) return false;
  cfmakeraw(&tio);
  return tcsetattr(fd, TCSANOW, &tio) == 0;
}

int run_pty_loopback_test(const std::string & euler_order)
{
  int master_fd = posix_openpt(O_RDWR | O_NOCTTY);
  if (master_fd < 0) {
    std::cerr << "[FAIL] posix_openpt failed" << std::endl;
    return EXIT_FAILURE;
  }
  if (grantpt(master_fd) != 0 || unlockpt(master_fd) != 0) {
    close(master_fd);
    std::cerr << "[FAIL] grantpt/unlockpt failed" << std::endl;
    return EXIT_FAILURE;
  }
  const char * slave_name_c = ptsname(master_fd);
  if (!slave_name_c) {
    close(master_fd);
    std::cerr << "[FAIL] ptsname failed" << std::endl;
    return EXIT_FAILURE;
  }
  const std::string slave_path(slave_name_c);
  set_raw_pty(master_fd);
  int flags = fcntl(master_fd, F_GETFL, 0);
  fcntl(master_fd, F_SETFL, flags | O_NONBLOCK);

  // 预先以非阻塞打开一次从端并设为 raw，防止首个字节被行规程吞掉
  int slave_init_fd = open(slave_path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (slave_init_fd >= 0) {
    set_raw_pty(slave_init_fd);
    close(slave_init_fd);
  }

  std::cout << "[INFO] PTY loopback slave: " << slave_path << std::endl;

  std::atomic<bool> stop_mcu{false};
  std::vector<io::c1c2::C2SendPacket> received_c2;
  std::mutex c2_mtx;

  const float kTestRoll = 0.08f;
  const float kTestRollVel = 0.15f;
  const float kTestPitch = -0.20f;
  const float kTestYaw = 0.60f;

  // 模拟 26Infantry 下位机：100Hz 发送 45B 0xC1（夹杂 15B 0xB0），同时校验上位机 41B 0xC2
  std::thread mock_mcu([&]() {
    std::vector<uint8_t> rx_accum;
    uint32_t mcu_tick = 10000u;
    uint32_t frame_idx = 0;
    while (!stop_mcu.load()) {
      io::c1c2::C1RecvPacket c1{};
      c1.ctrl_flags = io::c1c2::pack_ctrl_flags(1, 0, false);  // AUTO_AIM, BLUE(0)
      c1.bullet_speed = 23.7f;
      c1.roll = kTestRoll;
      c1.roll_vel = kTestRollVel;
      c1.pitch = kTestPitch;
      c1.pitch_vel = -0.1f;
      c1.pitch_cmd = kTestPitch;
      c1.yaw = kTestYaw;
      c1.yaw_vel = 0.2f;
      c1.yaw_cmd = kTestYaw;
      c1.camera_id = 0;
      c1.mcu_timestamp = mcu_tick;
      io::c1c2::finalize_c1_packet(c1);

      ssize_t written = write(master_fd, &c1, sizeof(c1));
      (void)written;

      // 每 5 帧插一帧合法 0xB0，确认上位机平滑忽略且零 CRC 错误
      if (++frame_idx % 5 == 0) {
        io::c1c2::B0SyncRespPacket b0{};
        b0.sequence = frame_idx;
        b0.t2_mcu_tick = mcu_tick + 1u;
        b0.t3_mcu_tick = mcu_tick + 2u;
        io::c1c2::finalize_b0_packet(b0);
        written = write(master_fd, &b0, sizeof(b0));
        (void)written;
      }

      mcu_tick += 100u;  // 10ms = 100 ticks (1 tick = 100 us)

      uint8_t tmp[256];
      ssize_t n = read(master_fd, tmp, sizeof(tmp));
      if (n > 0) {
        rx_accum.insert(rx_accum.end(), tmp, tmp + n);
        while (rx_accum.size() >= sizeof(io::c1c2::C2SendPacket)) {
          if (rx_accum[0] != io::c1c2::kC2Header) {
            rx_accum.erase(rx_accum.begin());
            continue;
          }
          if (rx_accum[1] != io::c1c2::kC2FrameLength) {
            rx_accum.erase(rx_accum.begin());
            continue;
          }
          if (tools::check_crc8_07(rx_accum.data(), io::c1c2::kC2FrameLength)) {
            io::c1c2::C2SendPacket pkt{};
            std::memcpy(&pkt, rx_accum.data(), sizeof(pkt));
            {
              std::lock_guard<std::mutex> lock(c2_mtx);
              received_c2.push_back(pkt);
            }
            rx_accum.erase(rx_accum.begin(), rx_accum.begin() + io::c1c2::kC2FrameLength);
          } else {
            rx_accum.erase(rx_accum.begin());
          }
        }
      }

      std::this_thread::sleep_for(10ms);
    }
  });

  int failures = 0;
  auto check = [&](bool cond, const std::string & msg) {
    if (!cond) {
      std::cerr << "[FAIL] " << msg << std::endl;
      ++failures;
    } else {
      std::cout << "[PASS] " << msg << std::endl;
    }
  };

  {
    io::GimbalConfig cfg;
    cfg.com_port = slave_path;
    cfg.baud_rate = 921600;
    cfg.protocol = "c1c2";
    cfg.euler_order = euler_order;
    cfg.enable_feedforward = false;
    cfg.shoot_interval_ms = 50;
    cfg.imu_time_offset_ms = 7.5;
    cfg.wait_first_frame_ms = 1000;

    io::Gimbal gimbal(cfg);
    std::this_thread::sleep_for(150ms);

    const auto mode = gimbal.mode();
    const auto st = gimbal.state();
    const auto q_now = gimbal.q(std::chrono::steady_clock::now() - 15ms);

    check(gimbal.rx_count() >= 5, "PTY RX received >= 5 45B C1 frames @ 921600");
    check(gimbal.crc_error_count() == 0, "PTY RX zero CRC errors (including 0xB0 sync frames)");
    check(mode == io::GimbalMode::AUTO_AIM, "PTY RX mode == AUTO_AIM");
    check(st.enemy_color == 0 && !st.is_match, "PTY RX enemy_color == BLUE(0)");
    check(std::abs(st.bullet_speed - 23.7f) < 1e-4f, "PTY RX bullet_speed == 23.7");
    check(
      std::abs(st.roll - kTestRoll) < 1e-5f && std::abs(st.roll_vel - kTestRollVel) < 1e-5f &&
        std::abs(st.pitch - kTestPitch) < 1e-5f && std::abs(st.yaw - kTestYaw) < 1e-5f,
      "PTY RX roll/roll_vel/pitch/yaw match");
    check(st.mcu_timestamp >= 10000u, "PTY RX mcu_timestamp decoded");

    const auto expected_order =
      (euler_order == "zxy") ? io::c1c2::EulerOrder::ZXY : io::c1c2::EulerOrder::ZYX;
    const auto q_ref =
      io::c1c2::euler_to_quaternion(kTestRoll, kTestPitch, kTestYaw, expected_order);
    check(q_now.angularDistance(q_ref) < 1e-4, "PTY interpolated quaternion matches ZYX pose");

    // 1) 丢目标发送：应回填当前云台角、target_find=0、shoot_flag=0、shoot_interval=50
    gimbal.send(false, false, 0.0f, 1.0f, 2.0f, 0.0f, 3.0f, 4.0f);
    // 2) 锁定开火发送：应发目标角、target_find=1、shoot_flag=2、shoot_interval=50、前馈为 0
    gimbal.send(true, true, 0.85f, 1.5f, 2.5f, -0.35f, -0.5f, -1.0f);
    // 3) 异常 NaN 指令通过 send()：应安全降级为保持当前角 (target_find=0, shoot_flag=0)
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    gimbal.send(true, true, nan_val, 0.0f, 0.0f, -0.1f, 0.0f, 0.0f);
    // 4) 异常 NaN 包直接调 send_c2()：应直接拦截拒发
    io::c1c2::C2SendPacket bad_pkt{};
    bad_pkt.yaw = nan_val;
    bad_pkt.pitch = 0.0f;
    gimbal.send_c2(bad_pkt);

    std::this_thread::sleep_for(120ms);
  }

  stop_mcu.store(true);
  mock_mcu.join();
  close(master_fd);

  check(
    received_c2.size() == 3,
    "Mock MCU decoded 3 valid 41B C2 packets and rejected direct NaN C2 packet");
  if (received_c2.size() == 3) {
    const auto & idle_pkt = received_c2[0];
    check(
      idle_pkt.target_find == 0 && idle_pkt.shoot_flag == 0 && idle_pkt.shoot_interval == 50 &&
        std::abs(idle_pkt.yaw - kTestYaw) < 1e-5f && std::abs(idle_pkt.pitch - kTestPitch) < 1e-5f,
      "C2 no-target packet holds current yaw/pitch with shoot_interval=50");

    const auto & aim_pkt = received_c2[1];
    check(
      aim_pkt.target_find == 1 && aim_pkt.shoot_flag == 2 && aim_pkt.shoot_interval == 50 &&
        std::abs(aim_pkt.yaw - 0.85f) < 1e-5f && std::abs(aim_pkt.pitch - (-0.35f)) < 1e-5f &&
        aim_pkt.yaw_vel == 0.0f && aim_pkt.yaw_acc == 0.0f && aim_pkt.pitch_vel == 0.0f &&
        aim_pkt.pitch_acc == 0.0f,
      "C2 auto-aim fire packet matches angles, shoot_flag=2, shoot_interval=50, zeroed feedforward");

    const auto & nan_safe_pkt = received_c2[2];
    check(
      nan_safe_pkt.target_find == 0 && nan_safe_pkt.shoot_flag == 0 &&
        std::abs(nan_safe_pkt.yaw - kTestYaw) < 1e-5f &&
        std::abs(nan_safe_pkt.pitch - kTestPitch) < 1e-5f,
      "C2 NaN command safely downgraded to hold current yaw/pitch");
  }

  if (failures > 0) {
    std::cerr << "\nPTY loopback failures: " << failures << std::endl;
    return EXIT_FAILURE;
  }
  std::cout << "\nAll gimbal_c1c2_test PTY loopback checks PASSED." << std::endl;
  return EXIT_SUCCESS;
}

int run_hardware_monitor(
  const std::string & port, uint32_t baud, const std::string & euler_order, double offset_ms,
  bool send_tx)
{
  tools::Exiter exiter;

  io::GimbalConfig cfg;
  cfg.com_port = port;
  cfg.baud_rate = baud;
  cfg.protocol = "c1c2";
  cfg.euler_order = euler_order;
  cfg.enable_feedforward = false;
  cfg.shoot_interval_ms = 50;
  cfg.imu_time_offset_ms = offset_ms;
  cfg.wait_first_frame_ms = 2000;

  io::Gimbal gimbal(cfg);

  tools::logger()->info(
    "Hardware monitor running on {} @ {} (euler={}, offset={:.1f}ms, tx={}). Press Ctrl+C to stop.",
    port, baud, euler_order, offset_ms, send_tx);
  tools::logger()->info("轴向核对标准: 左转 Yaw+, 低头 Pitch+, 右倾 Roll+");

  while (!exiter.exit()) {
    const auto st = gimbal.state();
    const auto mode = gimbal.mode();
    const auto q = gimbal.q(std::chrono::steady_clock::now());
    const auto q_ypr = tools::eulers(q, 2, 1, 0) * 57.3;

    if (send_tx) {
      // 安全空包：target_find=0, shoot_flag=0，不会让云台乱动
      gimbal.send(false, false, st.yaw, 0.0f, 0.0f, st.pitch, 0.0f, 0.0f);
    }

    tools::logger()->info(
      "rx={} crc_err={} | mode={} color={} v={:.1f} t_mcu={:.1f}ms | "
      "R={:+.2f}(v={:+.2f}) P={:+.2f} Y={:+.2f} deg | q_ypr=({:+.2f}, {:+.2f}, {:+.2f})",
      gimbal.rx_count(), gimbal.crc_error_count(), gimbal.str(mode), color_str(st.enemy_color),
      st.bullet_speed, st.mcu_timestamp * 0.1, st.roll * 57.3f, st.roll_vel, st.pitch * 57.3f,
      st.yaw * 57.3f, q_ypr[0], q_ypr[1], q_ypr[2]);

    std::this_thread::sleep_for(100ms);
  }

  return EXIT_SUCCESS;
}
}  // namespace

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return EXIT_SUCCESS;
  }

  const auto port = cli.get<std::string>("port");
  const auto baud = static_cast<uint32_t>(cli.get<int>("baud"));
  const auto euler = cli.get<std::string>("euler");
  const auto offset_ms = cli.get<double>("offset");
  const auto send_tx = cli.get<bool>("tx");

  if (port.empty()) {
    return run_pty_loopback_test(euler);
  }
  return run_hardware_monitor(port, baud, euler, offset_ms, send_tx);
}
