#!/bin/sh

set -eu
base=/tmp/t120-tracking-live
runtime=/opt/t120-fs1-boxes/runtime
worker=

stop_tracking() {
    if [ -n "$worker" ]; then
        kill "$worker" 2>/dev/null || true
        wait "$worker" 2>/dev/null || true
    fi
    exit 0
}
trap stop_tracking TERM INT

while :; do
    LD_LIBRARY_PATH="$base/runtime:$runtime" LD_PRELOAD="$base/runtime/libpthread.so.0" \
    RAPTOR_DETECTION_OSD=1 RAPTOR_ACTUATE_FRAMING=1 \
    RAPTOR_MOTOR_CALIBRATION="$base/calibration.json" \
        "$base/motion-detect" "${RAPTOR_MODEL_PATH:-$runtime/candidate.bin}" 3600 \
        >/dev/null 2>"$base/worker.stderr" &
    worker=$!
    status=0
    wait "$worker" || status=$?
    worker=
    printf '%s worker exit=%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$status" >"$base/last-exit"
    sleep 3
done
