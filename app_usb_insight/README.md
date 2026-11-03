# usb_insight

YOLO26m object detection on a USB camera attached to the Modalix DevKit, streamed to Neat Insight.

```
camera Run   v4l2src /dev/video0, NV12 1920x1080 @ 30 fps
model Run    EV74 preproc (NV12->RGB, letterbox 640x640 pad 114, normalize, quantize, tessellate)
             -> MLA -> EV74 BoxDecode (dequantize, detessellate, yolo26 decode, conf 0.25, top 300, no NMS)
APU          boxes + "class score" labels drawn into the NV12 frame
encoder Run  H.264 encode -> RTP/UDP -> 192.168.1.29:9000 (Insight channel 0)
```

A capture thread feeds the model Run while the main thread annotates and encodes, so the
three stages overlap. At most 4 frames are in flight in the model Run; beyond that the
capture thread drops the newest frame rather than letting latency build up.

## Prerequisites

- Neat SDK `v3.0.0.0` container, and a DevKit paired with it at platform `3.0.0`.
- Compiled model: `/workspace/build/yolo26m_mod/yolo26m_mod_mpk.tar.gz` (built by `run_modelsdk.py`).
- USB camera on the DevKit at `/dev/video0` (Logitech BRIO, see `../camera_capabilities.md`).
- Neat Insight running in the SDK container on 192.168.1.29.

## Build (inside the Neat SDK container)

```bash
./app_usb_insight/build.sh
```

The ARM64 binary is written to `app_usb_insight/build/usb_insight`.

## Run on the DevKit

From an interactive shell in the SDK container:

```bash
dk /workspace/app_usb_insight/build/usb_insight
```

Stop with Ctrl+C, or from another container shell:

```bash
dk shell "pkill -INT -x usb_insight"
```

The app prints the throughput every 300 frames, e.g. `frames=300 fps=30.0 boxes=1 dropped=0`.

## View

Open the Insight video viewer in a browser on 192.168.1.29:

```
https://192.168.1.29:8081/static/viewer.html?src=0
```
