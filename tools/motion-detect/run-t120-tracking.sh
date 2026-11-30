#!/bin/sh

set -eu
base=/tmp/t120-tracking-live
runtime=/opt/t120-fs1-boxes/runtime
events=$base/detections.jsonl
pipe=$base/events.fifo
worker=
reader=

stop_tracking() {
    if [ -n "$worker" ]; then
        kill "$worker" 2>/dev/null || true
        wait "$worker" 2>/dev/null || true
    fi
    if [ -n "$reader" ]; then
        kill "$reader" 2>/dev/null || true
    fi
    exit 0
}
trap stop_tracking TERM INT

[ -p "$pipe" ] || mkfifo "$pipe"
while :; do
    count=0
    if [ -f "$events" ]; then
        count=$(wc -c <"$events")
    fi
    awk -v file="$events" -v bytes="$count" '
        {
            if (bytes + length($0) + 1 > 262144) {
                close(file)
                system("mv -f " file " " file ".1")
                bytes = 0
            }
            print $0 >> file
            fflush(file)
            bytes += length($0) + 1
        }' <"$pipe" &
    reader=$!

    LD_LIBRARY_PATH="$base/runtime:$runtime" LD_PRELOAD="$base/runtime/libpthread.so.0" \
    RAPTOR_CAPTURE_STREAM="${RAPTOR_CAPTURE_STREAM:-1}" RAPTOR_FS1_TWO_TILES=1 \
    RAPTOR_CAPTURE_PERIOD_MS="${RAPTOR_CAPTURE_PERIOD_MS:-200}" \
    RAPTOR_DETECTION_OSD=1 RAPTOR_LOG_FRAMING=1 RAPTOR_ACTUATE_FRAMING=1 \
    RAPTOR_CENTER_TRACKS=0 \
    RAPTOR_MOTOR_CALIBRATION="$base/calibration.json" \
        "$base/motion-detect" "${RAPTOR_MODEL_PATH:-$runtime/candidate.bin}" 3600 \
        3>"$pipe" >/dev/null 2>"$base/worker.stderr" &
    worker=$!
    status=0
    wait "$worker" || status=$?
    worker=
    wait "$reader" || true
    reader=
    printf '%s worker exit=%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$status" >"$base/last-exit"
    sleep 3
done
