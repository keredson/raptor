# T41 motion detector and subject framing

This worker runs NanoDet or YOLOv6n on the T41 NPU and writes detections and framing decisions as JSONL on file descriptor 3. The T120 setup uses the buffered 640×360 substream for continuous inference and draws boxes and labels on the 3840×2160 main stream. It requires the T41 NPU module, matching Venus headers and runtime, and the buffered RVD build. The worker can also use the IVS motion grid to select 320×320 detection crops from a buffered stream.

Build from this directory with the camera toolchain. `CROSS_COMPILE` is the compiler prefix, `VENUS_INCLUDE` and `VENUS_RUNTIME` point to the matching SDK headers and host-side runtime files, and `CAMERA_RUNTIME` is the runtime's absolute path on the camera. The toolchain sysroot must provide the Raptor IPC and common libraries.

```sh
"${CROSS_COMPILE}gcc" -std=gnu11 -O2 -c motion_detect_ipc.c -o motion_detect_ipc.o
"${CROSS_COMPILE}gcc" -std=gnu11 -O2 -c ../../rvd/rvd_crop.c -o rvd_crop.o
"${CROSS_COMPILE}g++" -std=c++17 -O2 -isystem "$VENUS_INCLUDE" \
    motion_detect.cpp motion_detect_ipc.o rvd_crop.o -L"$VENUS_RUNTIME" \
    -Wl,-rpath-link,"$VENUS_RUNTIME" \
    -Wl,--dynamic-linker="$CAMERA_RUNTIME/ld-uClibc-mipsn8.so.0" \
    -lrss_ipc -lrss_common -lvenus -laip -ldrivers -ldl -latomic -pthread \
    -o motion-detect
```

On the camera, `RAPTOR_CAPTURE_PERIOD_MS` sets the minimum time between crops. It defaults to 100 ms and accepts 100–1000 ms. A longer period reduces contention with the main video stream. The worker continues polling the motion grid every 100 ms when the camera is stationary.

Set `RAPTOR_CAPTURE_STREAM=1` to crop the buffered 640×360 substream. Detection and framing coordinates still use the 3840×2160 main stream. On T41, build RVD with `T41_ISP_HEADERS`, set `[osd] isp_osd = true` and `[motion] detection_osd = true` in Raptor's config, and set `RAPTOR_DETECTION_OSD=1` for the worker to draw boxes on the main video.

Set `RAPTOR_CAPTURE_STREAM=1 RAPTOR_FS1_TWO_TILES=1 RAPTOR_CAPTURE_PERIOD_MS=250` for continuous substream inference. The worker takes one 640×360 NV12 snapshot and downsizes two overlapping 360×360 crops to 320×320. Each JSONL row reports the merged boxes in 640×360 coordinates and timings for both passes. With `RAPTOR_DETECTION_OSD=1`, RVD displays detections at 50% confidence or higher with labels inside the boxes. Inference and overlays continue through movement and settling. When a frame capture fails temporarily, the worker keeps its model and raw queue loaded and records the missed capture.

On the buffered T120, start RVD with `RAPTOR_DETECTION_FS2=1` and the worker with `RAPTOR_CAPTURE_STREAM=2` to use hardware preprocessing. RVD starts a 576×320 NV12 FrameSource using the ISP scaler. AIP converts two overlapping 320×320 crops directly into the NPU input using the model's color order. The worker reports box coordinates in the capture geometry and maps them independently on both axes for the 4K overlay and steering.

Set `RAPTOR_LOG_FRAMING=1` to log prospective view shifts. `RAPTOR_MOTOR_CALIBRATION` points to the calibration JSON and adds motor targets to those decisions. To enable tracking movement, start a Thingino Motors daemon that supports guarded tracking requests and set `RAPTOR_ACTUATE_FRAMING=1`. The tracker waits for movement and settling before sending a new steering command. It uses detection confidence, motion, and the 20% edge trigger to aim for a 30% inset. It can make one follow-through pan of up to 20% of the frame width after losing a confirmed person at an edge. Set `RAPTOR_CENTER_TRACKS=0` to disable delayed centering.

```sh
LD_LIBRARY_PATH="$CAMERA_RUNTIME" LD_PRELOAD="$CAMERA_RUNTIME/libpthread.so.0" \
    RAPTOR_CAPTURE_STREAM=1 RAPTOR_FS1_TWO_TILES=1 RAPTOR_CAPTURE_PERIOD_MS=250 \
    RAPTOR_DETECTION_OSD=1 RAPTOR_LOG_FRAMING=1 RAPTOR_ACTUATE_FRAMING=1 \
    RAPTOR_CENTER_TRACKS=0 RAPTOR_MOTOR_CALIBRATION=./t120-motor-calibration.json \
    ./motion-detect /path/to/model.bin 120 3>detections.jsonl
```

The T120 test launcher, `run-t120-tracking.sh`, uses the boot-scoped directory `/tmp/t120-tracking-live` and the model and Venus libraries under `/opt/t120-fs1-boxes/runtime`. It expects the worker, the calibration as `calibration.json`, and the compatible libc runtime under that staging directory. It defaults to a 200 ms capture period (5 Hz). It restarts the worker and rotates detection JSONL between two 256 KiB files.

The default model family is NanoDet. To use the 320×320 INT8 YOLOv6n-base export with the same 13 labels, set `RAPTOR_MODEL_FAMILY=yolov6n` and pass its model file to the worker. With the test launcher, set `RAPTOR_MODEL_PATH` to that file.
