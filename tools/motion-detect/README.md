# T41 FS2 YOLOv6n detector

The worker reads 576×320 NV12 from the ISP-scaled FS2 channel. The T41 AIP
converts two overlapping 320×320 tiles to the model's RGB0 input. The worker
runs both tiles on the NPU and merges detections at their overlap.

Enable `[motion] fs2_tracking = on` in RVD. Use the YOLOv6n 320×320 INT8
model compiled for T41 and the matching Venus and AIP runtime. The worker
targets one frame pair every 200 ms. To run a timed inference check, pass the
duration in seconds after the model path.

## Build

Set `CROSS_COMPILE` to the camera toolchain prefix and `RAPTOR_IPC_INCLUDE`
and `RAPTOR_COMMON_INCLUDE` to the corresponding header directories. Set
`VENUS_INCLUDE` and `VENUS_RUNTIME` to the matching SDK headers and host-side
runtime files. Set `CAMERA_RUNTIME` to the loader directory on the camera.
The target sysroot must provide the Raptor IPC and common libraries.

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

```sh
LD_LIBRARY_PATH="$CAMERA_RUNTIME" LD_PRELOAD="$CAMERA_RUNTIME/libpthread.so.0" \
    ./motion-detect model.bin 10
```

## 4K overlay

Set `[motion] fs2_tracking = boxes` and enable ISP OSD in RVD. Set
`RAPTOR_DETECTION_OSD=1` when launching the worker. RVD shows up to three
detections of at least 50% confidence on the main stream. Labels fit inside
the upper-left corner and the boxes expire when updates stop.

## Pan and tilt

Set `RAPTOR_ACTUATE_FRAMING=1` and point `RAPTOR_MOTOR_CALIBRATION` at the
camera's calibration JSON. The included example contains the T120's measured
logical motor step calibration. The motor daemon must support guarded
tracking requests.

Tracking biases people toward more headroom and starts correcting at the
20% edge margin. It aims for a 30% inset and can follow through once after a
confirmed person leaves at an edge. Detection and overlays continue during
moves. Steering waits until the view has settled.

The worker saves the pose before its first accepted move and returns after
15 seconds without a confirmed target. A manual re-aim cancels the saved
return. The default capture period is 200 ms. `RAPTOR_CAPTURE_PERIOD_MS`
accepts 100 to 1000 ms for testing.
