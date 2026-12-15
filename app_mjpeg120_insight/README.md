# mjpeg120_insight

YOLO26m object detection at 120 fps on the USB camera attached to the Modalix DevKit, with the
annotated video streamed to Neat Insight on the laptop.

```
detector Run  UsbCameraInput  MJPEG 640x480 @ 120 fps
              SimaDecode      hardware JPEG decode -> NV16
              EV74            NV16 -> RGB, letterbox 640x640 (pad 114), /255, quantize
              MLA             yolo26m_mod
              EV74            dequantize, YOLO26 BoxDecode (conf 0.25, top 300, no NMS)
              each NV16 frame is paired with its own detections
main thread   NV16 -> NV12, draw boxes + labels into NV12
encoder Run   Neat H.264 encoder -> RTP/UDP -> Insight 192.168.1.21:9000 (channel 0)
```

BoxDecode returns boxes in 640x480 camera-frame pixels. The encoder only accepts NV12, so the
NV16 frame is converted on the APU before it is annotated.

## Prerequisites

- Neat SDK container `ghcr.io-sima-neat-sdk-v3.0.0.2`, paired with the DevKit at 192.168.1.20.
- **INT8** model at `../build/yolo26m_mod/yolo26m_mod_mpk.tar.gz`, from
  `python run_modelsdk.py -a -au -e`. A BF16 build only reaches 82 fps.
- One USB camera on the DevKit with an MJPEG 640x480 @ 120 fps mode and 4:2:2 JPEGs
  (Logitech BRIO, see `../camera_capabilities.md`). The app uses the first USB camera it finds.
- Neat Insight running in the SDK container on the laptop (192.168.1.21).

## Build

In the SDK container (cross-compiles for ARM64):

```shell
./app_mjpeg120_insight/build.sh
```

## Run

From the SDK container, run it on the DevKit:

```shell
dk /workspace/app_mjpeg120_insight/build/mjpeg120_insight
```

An optional first argument overrides the model path. The app prints throughput every 5 s and
streams until interrupted. Stop it with Ctrl+C, or from another container shell:

```shell
dk shell "pkill -INT -f build/mjpeg120_insight"
```

Open the viewer on the laptop: `https://192.168.1.21:8081/static/viewer.html?src=0`

## Measured performance

| | |
| --- | --- |
| Throughput | 120 fps, about 119 fps averaged over the stall below |
| INT8 model alone | 363 fps, 5.6 ms latency |
| APU time per frame | 1.9 ms (convert, draw, push to encoder) |

Known issue: model execution on the DevKit pauses for about 130 ms every 10.24 s, dropping about
8 frames. It also happens when the model runs alone, without the camera, encoder or annotation.
