# usb_insight

YOLO26m object detection on the USB camera attached to the Modalix DevKit, with the annotated
video streamed to Neat Insight on the laptop.

```
camera Run    v4l2src /dev/video96, NV12 1920x1080 @ 30 fps   -> latest frame
capture thread copy frame to EV74 memory, queue it, push to the model Run (max 4 in flight)
model Run     EV74  NV12 -> RGB, letterbox 640x640 (pad 114), /255, quantize
              MLA   yolo26m_mod (tessellation / detessellation on the MLA)
              EV74  dequantize, YOLO26 BoxDecode (conf 0.25, top 300, no NMS)
main thread   pair detections with the oldest queued frame, draw boxes + labels into NV12
encoder Run   Neat H.264 encoder -> RTP/UDP -> Insight 192.168.1.21:9000 (channel 0)
```

BoxDecode returns boxes in camera-frame pixels. Annotation snaps box coordinates and line
thickness to even values, draws on Y with `LINE_AA` and on UV with `LINE_8`, and writes label
text on Y only.

## Prerequisites

- Neat SDK container `ghcr.io-sima-neat-sdk-v3.0.0.2`, paired with the DevKit at 192.168.1.20.
- Compiled model `../build/yolo26m_mod/yolo26m_mod_mpk.tar.gz` (STEP 7 of the top-level README).
- USB camera on the DevKit at `/dev/video96` (Logitech BRIO, see `../camera_capabilities.md`).
- Neat Insight running in the SDK container on the laptop (192.168.1.21).

## Build

In the SDK container (cross-compiles for ARM64):

```shell
./app_usb_insight/build.sh
```

## Run

From the SDK container, run it on the DevKit:

```shell
dk /workspace/app_usb_insight/build/usb_insight
```

An optional first argument overrides the model path. The app prints throughput every 5 s and
streams until interrupted. Stop it with Ctrl+C, or from another container shell:

```shell
dk shell "pkill -INT -x usb_insight"
```

Open the viewer on the laptop: `https://192.168.1.21:8081/static/viewer.html?src=0`
