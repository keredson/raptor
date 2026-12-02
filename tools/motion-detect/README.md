# T41 motion detector and subject framing

This worker runs NanoDet or YOLOv6n on the T41 NPU. It reads every detection frame from the ISP-scaled **576×320 NV12 FS2** channel. AIP converts two overlapping 320×320 tiles from each frame directly into the NPU input. The worker maps box coordinates to the 3840×2160 main video for overlays and steering.

## T120 setup

Start RVD with `RAPTOR_DETECTION_FS2=1` in its environment. This requires one sensor, buffered FS0 and FS1, and an available FS2 channel. RVD creates FS2 for raw capture. The worker requires FS2 to run inference, and retries temporary frame-grab failures on that channel.

The test launcher expects `motion-detect`, `calibration.json`, and the compatible libc runtime directory under `/tmp/t120-tracking-live`. It also looks for the Venus libraries and the default NanoDet model at `/opt/t120-fs1-boxes/runtime`. Install the dynamic loader at the camera path selected at build time. The tested YOLOv6n setup uses the following command.

```sh
RAPTOR_MODEL_FAMILY=yolov6n \
    RAPTOR_MODEL_PATH=/path/to/yolov6n-base-320-int8-t41.bin \
    ./run-t120-tracking.sh
```

The worker defaults to a 200 ms capture period (5 Hz) and accepts `RAPTOR_CAPTURE_PERIOD_MS` values from 100 to 1000 ms. Processing time can reduce the achieved rate. The launcher enables overlays and motor tracking and restarts the worker when it exits. To run the worker directly, use `./motion-detect MODEL.bin SECONDS` with the runtime libraries on `LD_LIBRARY_PATH` and the matching `libpthread.so.0` preloaded. The default model family is NanoDet.

## Overlays and steering

For labeled boxes on the main stream, build RVD with `T41_ISP_HEADERS`. Set `enabled = true` and `isp_osd = true` in Raptor's `[osd]` section, and `detection_osd = true` in `[motion]`. Set `RAPTOR_DETECTION_OSD=1` when running the worker directly. The overlay displays detections at 50% confidence or higher. Inference and overlays continue through movement and settling.

Automatic pan/tilt requires a Thingino Motors daemon with guarded tracking requests. When running the worker directly, set `RAPTOR_ACTUATE_FRAMING=1` and point `RAPTOR_MOTOR_CALIBRATION` at the calibration JSON. The tracker waits for movement and settling before sending another command. It uses detection confidence, motion, and the 20% edge trigger to aim for a 30% inset. It can make one follow-through pan of up to 20% of the frame width after losing a confirmed person at an edge.

## Build

Build from this directory with the camera toolchain. Set `CROSS_COMPILE` to the compiler prefix, `RAPTOR_IPC_INCLUDE` and `RAPTOR_COMMON_INCLUDE` to the Raptor header directories, and `VENUS_INCLUDE` and `VENUS_RUNTIME` to the matching SDK headers and host-side runtime files. Set `CAMERA_RUNTIME` to the dynamic loader's directory on the camera. The toolchain sysroot must provide the Raptor IPC and common libraries.

```sh
"${CROSS_COMPILE}gcc" -std=gnu11 -O2 -I"$RAPTOR_IPC_INCLUDE" -I"$RAPTOR_COMMON_INCLUDE" \
    -c motion_detect_ipc.c -o motion_detect_ipc.o
"${CROSS_COMPILE}g++" -std=c++17 -O2 -I"$RAPTOR_COMMON_INCLUDE" -isystem "$VENUS_INCLUDE" \
    motion_detect.cpp motion_detect_ipc.o -L"$VENUS_RUNTIME" \
    -Wl,-rpath-link,"$VENUS_RUNTIME" \
    -Wl,--dynamic-linker="$CAMERA_RUNTIME/ld-uClibc-mipsn8.so.0" \
    -lrss_ipc -lrss_common -lvenus -laip -ldrivers -ldl -latomic -pthread \
    -o motion-detect
```
