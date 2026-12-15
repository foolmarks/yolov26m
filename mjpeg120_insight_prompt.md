# Agentic AI promt file: Yolov26m C++ NEAT Application With USB camera input and Insight Display

* Read and obey instructions in CLAUDE.md and AGENTS.md

* Application folder: ./app_mjpeg120_insight
    * Use this instead of the application folder given in AGENTS.md.
    * Do not modify ./app_usb_insight.

* Video input source: USB camera connected to synced devkit.

* External Ubuntu machine Running Neat Insight
    * IP address: 192.168.1.21
    * Use this laptop as the Neat Insight host and browser display machine.


## First step - do this before creating any code
* Interrogate the USB camera and create a markdown file named ./camera_capabilities.md that shows all video formats, resolutions and frame rates that the camera supports.
    * If camera_capabilities.md already exists, delete it first. 


## Task
* Create an object detection C++ NEAT application using asynchronous operation.
* Loop continuously, executing the following:
    * Capture frames from the USB webcam attached to the paired DevKit.
    * for each captured frame:
        * Run preprocessing
        * Run inference
        * Run annotation.
        * Compress the annotated image with H.264
        * UDP Stream the compressed image to Neat Insight running on the external Ubuntu laptop connected over Ethernet.
        * Display the annotated stream in the Neat Insight browser viewer on the external Ubuntu host machine.


### Neat graph
* Use asynchronous operation.
* Application throughput must be the same or higher than the USB camera frame rate.
* Minimize the Application latency whilst maintaining the target throughput rate.

#### USB camera input
* Use MJPEG format, 120 fps, 640x480 resolution.
* Capture with Neat's `UsbCameraInput` node, which outputs JPEG frames.
    * Tune the depth of the leaky queue to avoid lost frames.
* Decode the JPEG frames to NV16 with Neat's `SimaDecode` node (hardware decoder).

#### Image Preprocessing
* Execute on EV74 CVU:
    * Convert from the decoded NV16 frames to RGB.
    * Preprocessing.
    * Quantize.


#### Model inference
* Execute on MLA:
    * 640x640 model input in RGB format

#### Annotation
* Execute on APU:
    * Convert the decoded NV16 frame to NV12, because the Neat video encoder only accepts NV12.
    * Overlay the bounding boxes produced by post-processing onto the NV12 image.
    * Snap box coordinates and line thickness to even values.
    * Text: putText on Y alone gives luma-only (white/grey/black) text. 
    * Use LINE_AA on Y but LINE_8 on UV — anti-aliasing half-res chroma isn't worth it.


#### Encoding and output streaming
* H.264 encode the NV12 annoted images using the Neat video encoder.
* Stream compressed video via UDP to the host machine.

### Display
* Display through Neat Insight:
    * The browser viewer on the laptop must show the live annotated stream.
    * The application should keep streaming continuously until interrupted.


## Verification
* Build the application as an ARM64 target in the NEAT SDK container.
* Run the application on the connected target board using `dk` commands. Open Insight and display the output stream.



