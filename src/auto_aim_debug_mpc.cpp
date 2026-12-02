#include <fmt/core.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <list>
#include <mutex>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/thread_safe_queue.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                          | 输出命令行参数说明 }"
  "{@config-path   | configs/standard4.yaml   | yaml配置文件路径 }"
  "{output o       | assets/auto_aim_debug.avi| 可视化视频保存路径 }"
  "{video-fps      | 30.0                     | 保存视频帧率 }"
  "{duration s     | 0.0                      | 运行秒数(<=0按Ctrl+C退出) }"
  "{no-send        | false                    | 只录可视化不向电控发控制角 }"
  "{plot-host      | 127.0.0.1                | PlotJuggler UDP目标IP }"
  "{plot-port      | 9870                     | PlotJuggler UDP目标端口 }";

struct DebugVisFrame
{
  cv::Mat img;
  std::list<auto_aim::Armor> armors;
  std::vector<std::vector<cv::Point2f>> ekf_armors;
  std::vector<cv::Point2f> aim_armor;
  std::string tracker_state;
  double det_hz = 0.0;
  double gimbal_yaw = 0.0;
  double gimbal_pitch = 0.0;
  double plan_yaw = 0.0;
  double plan_pitch = 0.0;
  double target_w = 0.0;
  bool control = false;
  bool fire = false;
  int frame_id = 0;
};

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }

  const auto config_path = cli.get<std::string>(0);
  const auto output_path = cli.get<std::string>("output");
  const double video_fps = std::max(1.0, cli.get<double>("video-fps"));
  const double duration_s = cli.get<double>("duration");
  const bool no_send = cli.get<bool>("no-send");
  const auto plot_host = cli.get<std::string>("plot-host");
  const auto plot_port = static_cast<uint16_t>(cli.get<int>("plot-port"));

  auto yaml = tools::load(config_path);
  const bool auto_fire = yaml["auto_fire"] ? yaml["auto_fire"].as<bool>() : true;

  if (auto parent = std::filesystem::path(output_path).parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  tools::Exiter exiter;
  tools::Plotter plotter(plot_host, plot_port);

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  auto_aim::YOLO yolo(config_path, false);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);

  std::mutex plan_mutex;
  auto_aim::Plan latest_plan{};
  Eigen::Vector4d latest_aim_xyza = Eigen::Vector4d::Zero();
  bool has_latest_aim = false;

  std::atomic<bool> quit{false};
  auto plan_thread = std::thread([&]() {
    auto t0 = std::chrono::steady_clock::now();
    uint16_t last_bullet_count = 0;

    while (!quit) {
      auto target = target_queue.front();
      auto gs = gimbal.state();
      auto plan = planner.plan(target, gs.bullet_speed);
      const bool fire_cmd = plan.fire && auto_fire;

      {
        std::lock_guard<std::mutex> lock(plan_mutex);
        latest_plan = plan;
        latest_plan.fire = fire_cmd;
        latest_aim_xyza = planner.debug_xyza;
        has_latest_aim = plan.control;
      }

      if (!no_send) {
        gimbal.send(
          plan.control, fire_cmd, plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel,
          plan.pitch_acc);
      }

      auto fired = gs.bullet_count > last_bullet_count;
      last_bullet_count = gs.bullet_count;

      nlohmann::json data;
      data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);

      data["gimbal_yaw"] = gs.yaw;
      data["gimbal_yaw_vel"] = gs.yaw_vel;
      data["gimbal_pitch"] = gs.pitch;
      data["gimbal_pitch_vel"] = gs.pitch_vel;

      data["target_yaw"] = plan.target_yaw;
      data["target_pitch"] = plan.target_pitch;

      data["plan_yaw"] = plan.yaw;
      data["plan_yaw_vel"] = plan.yaw_vel;
      data["plan_yaw_acc"] = plan.yaw_acc;

      data["plan_pitch"] = plan.pitch;
      data["plan_pitch_vel"] = plan.pitch_vel;
      data["plan_pitch_acc"] = plan.pitch_acc;

      data["fire"] = fire_cmd ? 1 : 0;
      data["fired"] = fired ? 1 : 0;

      if (target.has_value()) {
        data["target_z"] = target->ekf_x()[4];
        data["target_vz"] = target->ekf_x()[5];
        data["w"] = target->ekf_x()[7];
      } else {
        data["w"] = 0.0;
      }

      plotter.plot(data);
      std::this_thread::sleep_for(10ms);
    }
  });

  // 后台异步绘制检测框 + EKF重投影绿框 + MPC瞄准红框并编码写视频
  tools::ThreadSafeQueue<DebugVisFrame, true> vis_queue(4);
  std::atomic<bool> writer_quit{false};
  int saved_frames = 0;

  std::thread writer_thread([&]() {
    cv::VideoWriter writer;
    while (!writer_quit.load() || !vis_queue.empty()) {
      if (vis_queue.empty()) {
        std::this_thread::sleep_for(5ms);
        continue;
      }
      auto item = vis_queue.pop();
      if (item.img.empty()) continue;

      if (!writer.isOpened()) {
        writer.open(
          output_path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), video_fps, item.img.size());
        if (!writer.isOpened()) {
          tools::logger()->error("Failed to open video writer: {}", output_path);
          break;
        }
      }

      // 1. 检测框（青色/黄色）
      for (const auto & armor : item.armors) {
        tools::draw_points(item.img, armor.points, {255, 255, 0}, 2);
        auto label = fmt::format(
          "{} {} {:.2f}", auto_aim::COLORS[armor.color], auto_aim::ARMOR_NAMES[armor.name],
          armor.confidence);
        tools::draw_text(item.img, label, armor.points[0] - cv::Point2f(0, 8), {255, 255, 0}, 0.65, 2);
      }

      // 2. EKF 整车 4 装甲板重投影（绿色）
      for (const auto & pts : item.ekf_armors) {
        tools::draw_points(item.img, pts, {0, 255, 0}, 2);
      }

      // 3. MPC 弹道+延迟瞄准装甲板重投影（红色）
      if (!item.aim_armor.empty()) {
        tools::draw_points(item.img, item.aim_armor, {0, 0, 255}, 3);
      }

      tools::draw_text(
        item.img,
        fmt::format(
          "#{} | Det: {:.1f} Hz | State: {} | w: {:.2f} rad/s", item.frame_id, item.det_hz,
          item.tracker_state, item.target_w),
        {20, 36}, {0, 255, 255}, 0.75, 2);

      tools::draw_text(
        item.img,
        fmt::format(
          "Gimbal(deg): Y={:+.2f} P={:+.2f} | Plan(deg): Y={:+.2f} P={:+.2f} | Ctrl={} Fire={}",
          item.gimbal_yaw * 57.2958, item.gimbal_pitch * 57.2958, item.plan_yaw * 57.2958,
          item.plan_pitch * 57.2958, item.control ? 1 : 0, item.fire ? 1 : 0),
        {20, 72}, {0, 255, 0}, 0.7, 2);

      writer.write(item.img);
      saved_frames++;
    }
    if (writer.isOpened()) writer.release();
  });

  const auto start_time = std::chrono::steady_clock::now();
  auto report_time = start_time;
  auto last_vis_time = start_time;
  int frame_id = 0;
  int win_frames = 0;
  double last_det_hz = 0.0;

  tools::logger()->info(
    "Start auto_aim_debug_mpc (headless) | config={} | video={} | auto_fire={} | no_send={}",
    config_path, output_path, auto_fire, no_send);

  cv::Mat img;
  std::chrono::steady_clock::time_point t;

  while (!exiter.exit()) {
    camera.read(img, t);
    if (img.empty()) continue;

    auto gs = gimbal.state();

    if (gimbal.rx_count() > 0) {
      if (gs.enemy_color == 0) {
        tracker.set_enemy_color(auto_aim::Color::blue);
      } else if (gs.enemy_color == 1) {
        tracker.set_enemy_color(auto_aim::Color::red);
      }
    }

    // 先跑 GPU 推理再查 gimbal.q(t)，让 5.3ms 推理与 imu_time_offset_ms 并行掩盖等待
    auto armors = yolo.detect(img, frame_id);
    const auto raw_armors = armors;
    auto q = gimbal.q(t);
    solver.set_R_gimbal2world(q);

    auto targets = tracker.track(armors, t);
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    frame_id++;
    win_frames++;

    const auto now = std::chrono::steady_clock::now();
    if (tools::delta_time(now, last_vis_time) >= 1.0 / video_fps) {
      DebugVisFrame vis;
      vis.img = img.clone();
      vis.armors = raw_armors;
      vis.tracker_state = tracker.state();
      vis.det_hz = last_det_hz;
      vis.gimbal_yaw = gs.yaw;
      vis.gimbal_pitch = gs.pitch;
      vis.frame_id = frame_id;

      auto_aim::Plan plan_snap;
      Eigen::Vector4d aim_xyza_snap;
      bool has_aim_snap = false;
      {
        std::lock_guard<std::mutex> lock(plan_mutex);
        plan_snap = latest_plan;
        aim_xyza_snap = latest_aim_xyza;
        has_aim_snap = has_latest_aim;
      }
      vis.plan_yaw = plan_snap.yaw;
      vis.plan_pitch = plan_snap.pitch;
      vis.control = plan_snap.control;
      vis.fire = plan_snap.fire;

      if (!targets.empty()) {
        const auto & target = targets.front();
        vis.target_w = target.ekf_x()[7];
        for (const Eigen::Vector4d & xyza : target.armor_xyza_list()) {
          vis.ekf_armors.push_back(
            solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name));
        }
        if (has_aim_snap) {
          vis.aim_armor = solver.reproject_armor(
            aim_xyza_snap.head(3), aim_xyza_snap[3], target.armor_type, target.name);
        }
      }

      vis_queue.push(std::move(vis));
      last_vis_time = now;
    }

    const double report_dt = tools::delta_time(now, report_time);
    if (report_dt >= 1.0) {
      last_det_hz = win_frames / report_dt;
      auto_aim::Plan plan_snap;
      {
        std::lock_guard<std::mutex> lock(plan_mutex);
        plan_snap = latest_plan;
      }
      std::string armor_summary = "none";
      if (!raw_armors.empty()) {
        const auto & a = raw_armors.front();
        armor_summary = fmt::format(
          "{} {} ({:.2f})", auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name], a.confidence);
      }
      tools::logger()->info(
        "Det: {:5.1f} Hz | Mode: {} | Enemy: {} | Armors: {} [{}] | State: {:9s} | "
        "Gimbal(deg): Y={:+6.2f} P={:+6.2f} | Plan(deg): Y={:+6.2f} P={:+6.2f} | Ctrl={} Fire={}",
        last_det_hz, gimbal.str(gimbal.mode()), gs.enemy_color == 0 ? "blue" : "red",
        raw_armors.size(), armor_summary, tracker.state(), gs.yaw * 57.2958, gs.pitch * 57.2958,
        plan_snap.yaw * 57.2958, plan_snap.pitch * 57.2958, plan_snap.control ? 1 : 0,
        plan_snap.fire ? 1 : 0);
      win_frames = 0;
      report_time = now;
    }

    if (duration_s > 0.0 && tools::delta_time(now, start_time) >= duration_s) {
      break;
    }
  }

  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  if (!no_send) gimbal.send(false, false, 0, 0, 0, 0, 0, 0);

  writer_quit.store(true);
  if (writer_thread.joinable()) writer_thread.join();
  tools::logger()->info("Done. Saved {} debug video frames to {}", saved_frames, output_path);

  return 0;
}