#include <fmt/core.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <limits>
#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "io/camera.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/thread_safe_queue.hpp"

const std::string keys =
  "{help h usage ? |                              | 输出命令行参数说明 }"
  "{@config-path   | configs/standard4.yaml       | yaml配置文件路径   }"
  "{output o       | assets/camera_detect_vis.avi | 可视化视频保存路径 }"
  "{video-fps      | 30.0                         | 保存视频帧率       }"
  "{duration s     | 0.0                          | 运行秒数(<=0按Ctrl+C退出) }";

struct VisFrame
{
  cv::Mat img;
  std::list<auto_aim::Armor> armors;
  double cam_fps = 0.0;
  double infer_ms = 0.0;
  double det_hz = 0.0;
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

  if (auto parent = std::filesystem::path(output_path).parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  tools::Exiter exiter;
  io::Camera camera(config_path);
  auto_aim::YOLO yolo(config_path, false);

  tools::ThreadSafeQueue<VisFrame, true> vis_queue(4);
  std::atomic<bool> writer_quit{false};
  int saved_frames = 0;

  // 后台异步绘制并编码写视频，避免视频编码拖慢相机取流与检测频率统计
  std::thread writer_thread([&]() {
    cv::VideoWriter writer;
    while (!writer_quit.load() || !vis_queue.empty()) {
      if (vis_queue.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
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

      for (const auto & armor : item.armors) {
        const cv::Scalar color = armor.color == auto_aim::Color::red    ? cv::Scalar(0, 0, 255)
                                 : armor.color == auto_aim::Color::blue ? cv::Scalar(255, 0, 0)
                                                                        : cv::Scalar(180, 180, 180);
        tools::draw_points(item.img, armor.points, color, 2);
        auto label = fmt::format(
          "{} {} {} {:.2f}", auto_aim::COLORS[armor.color], auto_aim::ARMOR_NAMES[armor.name],
          auto_aim::ARMOR_TYPES[armor.type], armor.confidence);
        tools::draw_text(item.img, label, armor.points[0] - cv::Point2f(0, 8), {0, 255, 0}, 0.7, 2);
      }

      tools::draw_text(
        item.img,
        fmt::format(
          "#{} | Cam: {:.1f} Hz | Infer: {:.2f} ms | Det: {:.1f} Hz | Armors: {}", item.frame_id,
          item.cam_fps, item.infer_ms, item.det_hz, item.armors.size()),
        {20, 40}, {0, 255, 255}, 0.8, 2);

      writer.write(item.img);
      saved_frames++;
    }
    if (writer.isOpened()) writer.release();
  });

  const auto start_time = std::chrono::steady_clock::now();
  auto report_time = start_time;
  auto last_vis_time = start_time;
  auto last_cam_ts = std::chrono::steady_clock::time_point{};

  int frame_id = 0;
  int win_frames = 0;
  double win_cam_dt_sum = 0.0;
  int win_cam_dt_cnt = 0;
  double win_infer_ms_sum = 0.0;
  double win_infer_ms_min = std::numeric_limits<double>::max();
  double win_infer_ms_max = 0.0;
  double last_cam_fps = 0.0;
  double last_det_hz = 0.0;
  double last_infer_ms = 0.0;

  tools::logger()->info("Start camera + detector test | config={} | video={}", config_path, output_path);

  while (!exiter.exit()) {
    cv::Mat img;
    std::chrono::steady_clock::time_point cam_ts;
    camera.read(img, cam_ts);
    if (img.empty()) continue;

    if (last_cam_ts.time_since_epoch().count() != 0) {
      const double cam_dt = tools::delta_time(cam_ts, last_cam_ts);
      if (cam_dt > 1e-6) {
        win_cam_dt_sum += cam_dt;
        win_cam_dt_cnt++;
      }
    }
    last_cam_ts = cam_ts;

    const auto t0 = std::chrono::steady_clock::now();
    auto armors = yolo.detect(img, frame_id);
    const auto t1 = std::chrono::steady_clock::now();

    const double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    win_infer_ms_sum += infer_ms;
    win_infer_ms_min = std::min(win_infer_ms_min, infer_ms);
    win_infer_ms_max = std::max(win_infer_ms_max, infer_ms);
    frame_id++;
    win_frames++;

    if (tools::delta_time(t1, last_vis_time) >= 1.0 / video_fps) {
      vis_queue.push(
        VisFrame{img.clone(), armors, last_cam_fps, infer_ms, last_det_hz, frame_id});
      last_vis_time = t1;
    }

    const double report_dt = tools::delta_time(t1, report_time);
    if (report_dt >= 1.0) {
      last_cam_fps = win_cam_dt_cnt > 0 ? win_cam_dt_cnt / win_cam_dt_sum : 0.0;
      last_det_hz = win_frames / report_dt;
      last_infer_ms = win_frames > 0 ? win_infer_ms_sum / win_frames : 0.0;

      std::string det_summary = "none";
      if (!armors.empty()) {
        const auto & a = armors.front();
        det_summary = fmt::format(
          "{} {} {} ({:.2f})", auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name],
          auto_aim::ARMOR_TYPES[a.type], a.confidence);
      }

      tools::logger()->info(
        "Cam: {:6.1f} Hz | Infer: {:5.2f} ms (min {:.2f}, max {:.2f}) | DetOut: {:6.1f} Hz | "
        "Armors: {} [{}]",
        last_cam_fps, last_infer_ms, win_infer_ms_min, win_infer_ms_max, last_det_hz,
        armors.size(), det_summary);

      report_time = t1;
      win_frames = 0;
      win_cam_dt_sum = 0.0;
      win_cam_dt_cnt = 0;
      win_infer_ms_sum = 0.0;
      win_infer_ms_min = std::numeric_limits<double>::max();
      win_infer_ms_max = 0.0;
    }

    if (duration_s > 0.0 && tools::delta_time(t1, start_time) >= duration_s) {
      break;
    }
  }

  writer_quit.store(true);
  if (writer_thread.joinable()) writer_thread.join();

  tools::logger()->info("Done. Saved {} video frames to {}", saved_frames, output_path);
  return 0;
}