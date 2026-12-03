// YOLO26m object detection on a USB camera, streamed to Neat Insight.
//
// Run "camera"  : v4l2src NV12 1920x1080@30 -> latest frame
// capture thread: copy frame to EV74 memory, queue it, push it to the model Run
// Run "model"   : EV74 NV12->RGB, letterbox 640x640 (pad 114), /255, quantize
//                 MLA yolo26m_mod (tessellate/detessellate on MLA)
//                 EV74 dequantize + YOLO26 BoxDecode (conf 0.25, top 300, no NMS)
// main thread   : pair detections with the oldest queued frame, draw boxes into NV12
// Run "encoder" : Neat H.264 encoder -> RTP/UDP -> Neat Insight
//
// Usage: usb_insight [model.tar.gz]

#include <neat.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <deque>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace neat = simaai::neat;
namespace fs = std::filesystem;

namespace {

constexpr const char* kCameraDevice = "/dev/video96";
constexpr int kWidth = 1920;
constexpr int kHeight = 1080;
constexpr int kFps = 30;
constexpr const char* kInsightHost = "192.168.1.21";
constexpr int kInsightChannel = 0;
constexpr float kConf = 0.25f;
constexpr int kMaxDet = 300;
constexpr size_t kMaxInFlight = 4;  // frames inside the model Run before new ones are dropped
constexpr int kLine = 4;            // box line thickness in luma pixels (even)

const std::vector<std::string> kClasses = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

std::atomic<bool> g_stop{false};

void on_signal(int) {
  g_stop = true;
}

struct Yuv {
  uchar y, u, v;
};

// BT.601 limited-range RGB -> YUV.
Yuv to_yuv(int r, int g, int b) {
  return {static_cast<uchar>(16 + (66 * r + 129 * g + 25 * b + 128) / 256),
          static_cast<uchar>(128 + (-38 * r - 74 * g + 112 * b + 128) / 256),
          static_cast<uchar>(128 + (112 * r - 94 * g - 18 * b + 128) / 256)};
}

Yuv class_color(int class_id) {
  static const int kRgb[8][3] = {{0, 255, 0},   {255, 64, 64}, {64, 128, 255}, {255, 255, 0},
                                 {255, 0, 255}, {0, 255, 255}, {255, 128, 0},  {160, 255, 128}};
  const auto& c = kRgb[static_cast<size_t>(std::max(class_id, 0)) % 8];
  return to_yuv(c[0], c[1], c[2]);
}

int even(float v, int hi) {
  return std::clamp(static_cast<int>(v) & ~1, 0, hi);
}

// Draw boxes and "class score" labels directly into the NV12 planes of `frame`.
void annotate_nv12(const neat::Tensor& frame, const std::vector<neat::Box>& boxes) {
  const neat::Plane* yp = nullptr;
  const neat::Plane* uvp = nullptr;
  for (const auto& p : frame.planes) {
    if (p.role == neat::PlaneRole::Y)
      yp = &p;
    if (p.role == neat::PlaneRole::UV)
      uvp = &p;
  }
  if (!yp || !uvp)
    throw std::runtime_error("camera frame is not a two-plane NV12 tensor");

  neat::Mapping map = frame.map_write();
  auto* base = static_cast<uchar*>(map.data);
  cv::Mat y(kHeight, kWidth, CV_8UC1, base + yp->byte_offset, yp->strides_bytes[0]);
  cv::Mat uv(kHeight / 2, kWidth / 2, CV_8UC2, base + uvp->byte_offset, uvp->strides_bytes[0]);

  const double font_scale = 0.8;
  const int font_thick = 2;
  for (const auto& b : boxes) {
    const int x1 = even(b.x1, kWidth - 2), y1 = even(b.y1, kHeight - 2);
    const int x2 = even(b.x2, kWidth - 2), y2 = even(b.y2, kHeight - 2);
    if (x2 <= x1 || y2 <= y1)
      continue;
    const Yuv c = class_color(b.class_id);

    // Box outline: luma at full resolution, chroma at half resolution.
    cv::rectangle(y, {x1, y1}, {x2, y2}, cv::Scalar(c.y), kLine, cv::LINE_AA);
    cv::rectangle(uv, {x1 / 2, y1 / 2}, {x2 / 2, y2 / 2}, cv::Scalar(c.u, c.v), kLine / 2,
                  cv::LINE_8);

    // Label: filled background in the class colour, text on Y only (luma-only, black).
    const std::string name = (b.class_id >= 0 && b.class_id < static_cast<int>(kClasses.size()))
                                 ? kClasses[static_cast<size_t>(b.class_id)]
                                 : std::to_string(b.class_id);
    const std::string text = name + " " + cv::format("%.2f", b.score);
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font_scale, font_thick,
                                        &baseline);
    const int lw = (ts.width + 8 + 1) & ~1;
    const int lh = (ts.height + baseline + 8 + 1) & ~1;
    const int lx = std::min(x1, kWidth - lw);
    const int ly = (y1 - lh >= 0) ? y1 - lh : y1;  // above the box, or inside it at the top edge
    cv::rectangle(y, {lx, ly}, {lx + lw - 1, ly + lh - 1}, cv::Scalar(c.y), cv::FILLED,
                  cv::LINE_AA);
    cv::rectangle(uv, {lx / 2, ly / 2}, {(lx + lw) / 2 - 1, (ly + lh) / 2 - 1},
                  cv::Scalar(c.u, c.v), cv::FILLED, cv::LINE_8);
    cv::putText(y, text, {lx + 4, ly + lh - baseline - 4}, cv::FONT_HERSHEY_SIMPLEX, font_scale,
                cv::Scalar(16), font_thick, cv::LINE_AA);
  }
}

neat::Model::Options model_options() {
  neat::Model::Options o;
  o.preprocess.kind = neat::InputKind::Image;
  o.preprocess.enable = neat::AutoFlag::On;
  o.preprocess.input_max_width = kWidth;
  o.preprocess.input_max_height = kHeight;
  o.preprocess.input_max_depth = 3;
  o.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  o.preprocess.color_convert.output_format = neat::PreprocessColorFormat::RGB;
  o.preprocess.resize.enable = neat::AutoFlag::On;
  o.preprocess.resize.width = 640;
  o.preprocess.resize.height = 640;
  o.preprocess.resize.mode = neat::ResizeMode::Letterbox;
  o.preprocess.resize.pad_value = 114;
  o.preprocess.preset = neat::NormalizePreset::COCO_YOLO;  // /255
  o.advanced_execution.preprocess_target = "EV74";
  o.advanced_execution.postprocess_target = "EV74";
  o.decode_type = neat::BoxDecodeType::YoloV26;
  o.score_threshold = kConf;
  o.nms_iou_threshold = 0.0f;  // no NMS
  o.top_k = kMaxDet;
  return o;
}

std::string default_model_path() {
  // <project>/app_usb_insight/build/usb_insight -> <project>/build/yolo26m_mod/...
  const fs::path exe = fs::read_symlink("/proc/self/exe");
  return (exe.parent_path() / "../../build/yolo26m_mod/yolo26m_mod_mpk.tar.gz")
      .lexically_normal()
      .string();
}

neat::Tensor pull_frame(neat::Run& camera) {
  neat::Sample s;
  neat::PullError err;
  while (!g_stop) {
    const auto st = camera.pull("frame", 1000, s, &err);
    if (st == neat::PullStatus::Ok)
      return neat::tensors_from_sample(s, true).front();
    if (st == neat::PullStatus::Error)
      throw std::runtime_error("camera: " + err.message);
    if (st == neat::PullStatus::Closed)
      throw std::runtime_error("camera stream closed");
  }
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGHUP, on_signal);
  try {
    const std::string model_path = argc > 1 ? argv[1] : default_model_path();
    if (!fs::exists(model_path))
      throw std::runtime_error("model archive not found: " + model_path);

    // Run 1: camera.
    neat::Graph camera_graph("camera");
    camera_graph.add(neat::nodes::Custom(
        std::string("v4l2src device=") + kCameraDevice +
            " ! video/x-raw,format=NV12,width=" + std::to_string(kWidth) +
            ",height=" + std::to_string(kHeight) + ",framerate=" + std::to_string(kFps) + "/1",
        neat::InputRole::Source));
    camera_graph.add(neat::nodes::Output("frame", neat::OutputOptions::Latest()));
    neat::RunOptions camera_opt;
    camera_opt.preset = neat::RunPreset::Realtime;
    neat::Run camera = camera_graph.build(camera_opt);

    // The first frame seeds the model and encoder Runs.
    const neat::Tensor seed = pull_frame(camera).cvu();
    if (g_stop)
      return 0;

    // Run 2: model (preprocess + MLA + BoxDecode).
    neat::Model model(model_path, model_options());
    neat::Graph model_graph("model");
    model_graph.add(neat::nodes::Input("image"));
    model_graph.add(model);
    model_graph.add(neat::nodes::Output("detections", neat::OutputOptions::EveryFrame(8)));
    neat::RunOptions model_opt;
    model_opt.queue_depth = static_cast<int>(kMaxInFlight);
    model_opt.overflow_policy = neat::OverflowPolicy::Block;  // every pushed frame gets detections
    neat::Run detector = model_graph.build(neat::TensorList{seed}, model_opt);

    // Run 3: H.264 encode + UDP to Insight.
    auto vs = neat::nodes::groups::VideoSenderOptions::FromRaw({.fps = kFps});
    vs.host = kInsightHost;
    vs.channel = kInsightChannel;
    neat::Graph encoder_graph("encoder");
    encoder_graph.connect(neat::nodes::Input("annotated"), neat::nodes::groups::VideoSender(vs));
    neat::RunOptions encoder_opt;
    encoder_opt.preset = neat::RunPreset::Realtime;
    neat::Run encoder = encoder_graph.build(neat::TensorList{seed}, encoder_opt);

    std::cout << "model=" << model_path << "\ncamera=" << kCameraDevice << " NV12 " << kWidth
              << "x" << kHeight << "@" << kFps << "\ninsight=" << kInsightHost << ":"
              << vs.video_port() << " channel " << kInsightChannel << std::endl;

    // Capture thread: camera -> EV74 memory -> model, keeping the frame for annotation.
    std::mutex mu;
    std::deque<neat::Tensor> pending;
    std::atomic<long> dropped{0};
    std::thread capture([&] {
      try {
        while (!g_stop) {
          neat::Tensor frame = pull_frame(camera);
          if (g_stop)
            break;
          {
            std::lock_guard<std::mutex> lk(mu);
            if (pending.size() >= kMaxInFlight) {
              ++dropped;
              continue;
            }
          }
          neat::Tensor ev = frame.cvu();
          ev.read_only = false;
          {
            std::lock_guard<std::mutex> lk(mu);
            pending.push_back(ev);
          }
          if (!detector.push("image", neat::TensorList{ev}))
            throw std::runtime_error("model push failed: " + detector.last_error());
        }
      } catch (const std::exception& e) {
        std::cerr << "[capture] " << e.what() << std::endl;
        g_stop = true;
      }
    });

    // Main thread: detections -> annotate the matching frame -> encoder.
    long frames = 0;
    auto window_start = std::chrono::steady_clock::now();
    int rc = 0;
    try {
    while (!g_stop) {
      neat::Sample s;
      neat::PullError err;
      const auto st = detector.pull("detections", 1000, s, &err);
      if (st == neat::PullStatus::Timeout)
        continue;
      if (st != neat::PullStatus::Ok)
        throw std::runtime_error("model: " + err.message);

      neat::Tensor frame;
      {
        std::lock_guard<std::mutex> lk(mu);
        frame = pending.front();
        pending.pop_front();
      }
      const auto boxes =
          neat::decode_bbox_tensor(neat::tensors_from_sample(s, true).front(), kWidth, kHeight,
                                   kMaxDet, /*strict=*/false)
              .boxes;
      annotate_nv12(frame, boxes);
      if (!encoder.push("annotated", neat::TensorList{frame}))
        throw std::runtime_error("encoder push failed: " + encoder.last_error());

      ++frames;
      const auto now = std::chrono::steady_clock::now();
      const double secs = std::chrono::duration<double>(now - window_start).count();
      if (secs >= 5.0) {
        std::cout << cv::format("%.1f fps, %zu detections, %ld dropped", frames / secs,
                                boxes.size(), dropped.exchange(0))
                  << std::endl;
        frames = 0;
        window_start = now;
      }
    }
    } catch (const std::exception& e) {
      std::cerr << "[ERR] " << e.what() << std::endl;
      g_stop = true;
      rc = 1;
    }

    capture.join();
    camera.close();
    detector.close();
    encoder.close();
    std::cout << "stopped" << std::endl;
    return rc;
  } catch (const std::exception& e) {
    std::cerr << "[ERR] " << e.what() << std::endl;
    g_stop = true;
    return 1;
  }
}
