// YOLO26m object detection on a 120 fps USB camera, streamed to Neat Insight.
//
// Run "detector": UsbCameraInput MJPEG 640x480@120 -> SimaDecode (hardware) -> NV16
//                 EV74 NV16->RGB, letterbox 640x640 (pad 114), /255, quantize
//                 MLA yolo26m_mod
//                 EV74 dequantize + YOLO26 BoxDecode (conf 0.25, top 300, no NMS)
//                 each NV16 frame is paired with its own detections
// main thread   : NV16 -> NV12, draw boxes into the NV12 frame
// Run "encoder" : Neat H.264 encoder -> RTP/UDP -> Neat Insight
//
// Usage: mjpeg120_insight [model.tar.gz]

#include <neat.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace neat = simaai::neat;
namespace fs = std::filesystem;

namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr int kFps = 120;
constexpr const char* kInsightHost = "192.168.1.21";
constexpr int kInsightChannel = 0;
constexpr float kConf = 0.25f;
constexpr int kMaxDet = 300;
constexpr int kLine = 2;  // box line thickness in luma pixels (even)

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

// CPU NV12 frame for the encoder.
neat::Tensor make_nv12() {
  constexpr int64_t y_bytes = int64_t{kWidth} * kHeight;
  neat::Tensor t;
  t.storage = neat::make_cpu_owned_storage(y_bytes * 3 / 2);
  t.dtype = neat::TensorDType::UInt8;
  t.semantic.image = neat::ImageSpec{neat::ImageSpec::PixelFormat::NV12, ""};
  t.shape = {kHeight, kWidth};
  t.axis_semantics = {neat::TensorAxisSemantic::H, neat::TensorAxisSemantic::W};
  t.planes = {{neat::PlaneRole::Y, {kHeight, kWidth}, {kWidth, 1}, 0},
              {neat::PlaneRole::UV, {kHeight / 2, kWidth}, {kWidth, 1}, y_bytes}};
  t.read_only = false;
  return t;
}

// NV16 -> NV12: average each pair of chroma rows. The camera's JPEGs are full range and the
// H.264 stream is displayed as limited range, so the levels are rescaled as well.
void nv16_to_nv12(const neat::Tensor& nv16, cv::Mat& y, cv::Mat& uv) {
  const neat::Plane& yp = nv16.plane(neat::PlaneRole::Y);
  const neat::Plane& uvp = nv16.plane(neat::PlaneRole::UV);
  const neat::Mapping map = nv16.map_read();
  auto* base = static_cast<uchar*>(map.data);
  const cv::Mat src_y(kHeight, kWidth, CV_8UC1, base + yp.byte_offset, yp.strides_bytes[0]);
  const size_t uv_stride = uvp.strides_bytes[0];
  uchar* uv_base = base + uvp.byte_offset;
  const cv::Mat uv_even(kHeight / 2, kWidth / 2, CV_8UC2, uv_base, 2 * uv_stride);
  const cv::Mat uv_odd(kHeight / 2, kWidth / 2, CV_8UC2, uv_base + uv_stride, 2 * uv_stride);
  src_y.convertTo(y, CV_8U, 219.0 / 255.0, 16.0);
  cv::addWeighted(uv_even, 112.0 / 255.0, uv_odd, 112.0 / 255.0, 128.0 - 128.0 * 224.0 / 255.0, uv);
}

// Draw boxes and "class score" labels into the NV12 planes.
void annotate_nv12(cv::Mat& y, cv::Mat& uv, const std::vector<neat::Box>& boxes) {
  const double font_scale = 0.5;
  const int font_thick = 1;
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
  o.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV16;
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

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGHUP, on_signal);
  try {
    const std::string model_path = argc > 1 ? argv[1] : default_model_path();
    if (!fs::exists(model_path))
      throw std::runtime_error("model archive not found: " + model_path);

    const auto camera_ids = neat::usb_camera_ids();
    if (camera_ids.empty())
      throw std::runtime_error("no USB camera is connected");
    neat::UsbCameraInputOptions camera;
    camera.camera_name = camera_ids.front();
    camera.width = kWidth;
    camera.height = kHeight;
    camera.framerate_num = kFps;
    camera.queue_depth = 16;  // holds the frames that arrive during a 130 ms model stall
    const neat::UsbCameraInfo info = neat::usb_camera_info(camera);
    if (info.decoded_format != neat::FormatTag::NV16)
      throw std::runtime_error("the camera's JPEGs do not decode to NV16");

    neat::SimaDecodeOptions decode;
    decode.type = neat::SimaDecodeType::MJPEG;
    decode.out_format = info.decoded_format;
    decode.dec_width = kWidth;
    decode.dec_height = kHeight;
    decode.dec_fps = kFps;

    // Run 1: camera + decode + model, with each frame joined to its own detections.
    neat::Model model(model_path, model_options());
    neat::Graph source("source");
    source.add(neat::nodes::UsbCameraInput(camera, info));
    source.add(neat::nodes::SimaDecode(decode));
    neat::Graph frame_graph("frame");
    frame_graph.add(neat::nodes::Output("frame", neat::OutputOptions::EveryFrame(4)));
    neat::Graph model_graph("model");
    model_graph.connect(neat::nodes::Input("model"), model);
    neat::Graph detections_graph("detections");
    detections_graph.add(neat::nodes::Output("detections", neat::OutputOptions::EveryFrame(4)));

    auto branch = neat::graphs::Branch("decoded", {"frame", "model"});
    auto joined = neat::graphs::Combine({"frame", "detections"}, "result",
                                        neat::CombinePolicy::ByFrame);
    neat::Graph graph("detector");
    graph.connect(source, branch);
    graph.connect(branch, frame_graph);
    graph.connect(branch, model_graph);
    graph.connect(model_graph, detections_graph);
    graph.connect(frame_graph, joined);
    graph.connect(detections_graph, joined);

    neat::RunOptions detector_opt;
    detector_opt.preset = neat::RunPreset::Realtime;
    detector_opt.queue_depth = 3;
    detector_opt.overflow_policy = neat::OverflowPolicy::KeepLatest;
    detector_opt.output_memory = neat::OutputMemory::ZeroCopy;

    // Run 2: H.264 encode + UDP to Insight.
    auto vs = neat::nodes::groups::VideoSenderOptions::FromRaw({.fps = kFps});
    vs.host = kInsightHost;
    vs.channel = kInsightChannel;
    neat::Graph encoder_graph("encoder");
    encoder_graph.connect(neat::nodes::Input("annotated"), neat::nodes::groups::VideoSender(vs));
    neat::RunOptions encoder_opt;
    encoder_opt.preset = neat::RunPreset::Realtime;
    neat::Run encoder = encoder_graph.build(neat::TensorList{make_nv12()}, encoder_opt);
    neat::Run detector = graph.build(detector_opt);

    std::cout << "model=" << model_path << "\ncamera=" << camera.camera_name << " ("
              << info.device << ") MJPEG " << kWidth << "x" << kHeight << "@" << kFps
              << "\ninsight=" << kInsightHost << ":" << vs.video_port() << " channel "
              << kInsightChannel << std::endl;

    using Clock = std::chrono::steady_clock;
    long frames = 0;
    double apu_ms = 0;
    auto window_start = Clock::now();
    while (!g_stop) {
      neat::Sample s;
      neat::PullError err;
      const auto st = detector.pull("result", 1000, s, &err);
      if (st == neat::PullStatus::Timeout)
        continue;
      if (st != neat::PullStatus::Ok)
        throw std::runtime_error("detector: " + err.message);

      const auto t0 = Clock::now();
      const neat::Tensor frame = neat::tensors_from_sample(s.fields.at(0), true).front();
      const auto boxes =
          neat::decode_bbox_tensor(neat::tensors_from_sample(s.fields.at(1), true).front(), kWidth,
                                   kHeight, kMaxDet, /*strict=*/false)
              .boxes;
      neat::Tensor out = make_nv12();
      {
        const neat::Mapping map = out.map_write();
        auto* base = static_cast<uchar*>(map.data);
        cv::Mat y(kHeight, kWidth, CV_8UC1, base);
        cv::Mat uv(kHeight / 2, kWidth / 2, CV_8UC2, base + kWidth * kHeight);
        nv16_to_nv12(frame, y, uv);
        annotate_nv12(y, uv, boxes);
      }
      if (!encoder.push("annotated", neat::TensorList{out}))
        throw std::runtime_error("encoder push failed: " + encoder.last_error());
      const auto now = Clock::now();
      apu_ms += std::chrono::duration<double, std::milli>(now - t0).count();

      ++frames;
      const double secs = std::chrono::duration<double>(now - window_start).count();
      if (secs >= 5.0) {
        std::cout << cv::format("%.1f fps, %zu detections, %.2f ms APU per frame", frames / secs,
                                boxes.size(), apu_ms / frames)
                  << std::endl;
        frames = 0;
        apu_ms = 0;
        window_start = now;
      }
    }

    detector.close();
    encoder.close();
    std::cout << "stopped" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[ERR] " << e.what() << std::endl;
    return 1;
  }
}
