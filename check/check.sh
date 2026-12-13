#!/usr/bin/env bash
# Contract check for the ocrblaze image, run hardened (read-only root, no capabilities, non-root, memory and CPU
# limits). The server image holds no Python; check.py runs in a sidecar
# (CHECK_IMAGE, the Dockerfile's `check` stage: Python and Pillow) that shares the service container's network.
# Three runs:
#   1. --network none: check.py runs inside the service's network namespace. The service has no network at all, so
#      a passing run proves it needs none (no model download, no telemetry wait) and has no way to send anything out.
#      PDFs are switched on here (OCRBLAZE_PDF_MAX_BYTES): pages, refusals and hostile files, drawn in the sandboxed
#      child under these same limits (pids, no new privileges); its memory counts in the peak below.
#   2. bridge network, port published on 127.0.0.1 only: check.py runs through the published port, then the
#      container's socket table is checked for any connection that is not to the service port.
#   3. --network none, no token configured: fail closed (health not ready, every /ocr, /rotate and /crop refused).
#   4. only with LAYOUT_DIR (layout.onnx + table.onnx, README "Layout and tables"): the contract with the layout models
#      mounted (/ocr?layout=1 on a generated table), then the memory layout=1 adds: the same pages through two fresh
#      servers, as /ocr and as /ocr?layout=1; fails if the second's peak (VmHWM, and the cgroup's) is more than
#      LAYOUT_MAX_ADDED_MIB (100) over the first's.
# check.py covers /crop and /line beside /ocr in each run.
# Each run also fails if the container log holds any recognised text from the specimen.
#
#   docker build -t ocrblaze:local . && docker build --target check -t ocrblaze-check:local . && check/check.sh
#   (IMAGE=..., CHECK_IMAGE=..., PORT=... default 18869, DOCKER=<docker-compatible CLI>, RUNS="1 2 3 4", LAYOUT_DIR=...)
set -euo pipefail
cd "$(dirname "$0")"
DOCKER=${DOCKER:-docker}
RUNS=" ${RUNS:-1 2 3 4} "
IMAGE=${IMAGE:-ocrblaze:local}
CHECK_IMAGE=${CHECK_IMAGE:-ocrblaze-check:local}
PORT=${PORT:-18869}   # not 8868, which a local server may hold
NAME=ocr-check-$$
OCRBLAZE_SERVICE_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(32))')   # throwaway; never printed
export OCRBLAZE_SERVICE_TOKEN OCRBLAZE_CHECK_TOKEN=$OCRBLAZE_SERVICE_TOKEN
HARDEN=(--read-only --cap-drop ALL --security-opt no-new-privileges --user 10001:10001
        --memory 1g --memory-swap 1g --cpus 2 --pids-limit 128)
trap '"$DOCKER" rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

beside() {  # run a command in the check image, inside the service container's network namespace
  "$DOCKER" run --rm --network "container:$NAME" --read-only --cap-drop ALL --user 10001:10001 \
    -e OCRBLAZE_CHECK_TOKEN -v "$PWD:/check:ro" "$CHECK_IMAGE" "$@"
}

wait_up() {  # $1 = the status /health must answer once the engine is loaded
  beside python -I -B -c "
import sys, time, urllib.request as u, urllib.error as e
for _ in range(60):
    try: code = u.urlopen('http://127.0.0.1:8868/health', timeout=2).status
    except e.HTTPError as x: code = x.code
    except Exception: code = 0
    if code == $1: sys.exit(0)
    time.sleep(1)
sys.exit(1)" || { echo "service did not come up"; "$DOCKER" logs "$NAME"; return 1; }
}

no_text_in_log() {
  if "$DOCKER" logs "$NAME" 2>&1 | grep -qiE 'namuna|petrol|grand total|KRISHNA'; then
    echo "FAIL: recognised text in the container log"; return 1
  fi
  echo "ok   log holds no recognised text"
}

if [[ $RUNS == *" 1 "* ]]; then
echo "== 1. no network at all, check from inside the service's network namespace"
"$DOCKER" run -d --name "$NAME" "${HARDEN[@]}" --network none -e OCRBLAZE_SERVICE_TOKEN \
  -e OCRBLAZE_PDF_MAX_BYTES=4194304 "$IMAGE" >/dev/null
wait_up 200
beside env OCRBLAZE_CHECK_INSIDE=1 OCRBLAZE_CHECK_PDF=1 python -I -B /check/check.py http://127.0.0.1:8868
no_text_in_log
echo "--- container log (request id, method, path, rotation, status, size, times only):"
"$DOCKER" logs "$NAME" 2>&1 | tail -n 40
"$DOCKER" stats --no-stream --format 'memory after the run: {{.MemUsage}}' "$NAME"
# The run reads full-size pages, alone and four at once (check.py). The Python reference peaked at about 541 MiB
# here; ocrblaze at 127-153 MiB (README.md, "Numbers").
# x86_64 runs the whole detector by default (OCRBLAZE_DET_TILE=0, README.md "Limits"), ~250 MiB more.
[ "$("$DOCKER" image inspect -f '{{.Architecture}}' "$IMAGE")" = amd64 ] && max=500 || max=300
max=${MAX_PEAK_MIB:-$max}
peak=$(( $("$DOCKER" exec "$NAME" /opt/ocrblaze/ocrblaze --memory-peak) / 1048576 ))
if [ "$peak" -gt "$max" ]; then
  echo "FAIL memory peak (cgroup) $peak MiB, over $max"; exit 1
fi
echo "ok   memory peak (cgroup) $peak MiB, at most $max"
"$DOCKER" rm -f "$NAME" >/dev/null
fi

if [[ $RUNS == *" 2 "* ]]; then
echo "== 2. published port (127.0.0.1:$PORT), check from this machine"
"$DOCKER" run -d --name "$NAME" "${HARDEN[@]}" -p "127.0.0.1:$PORT:8868" -e OCRBLAZE_SERVICE_TOKEN "$IMAGE" >/dev/null
wait_up 200
"$DOCKER" run --rm --network host -e OCRBLAZE_CHECK_TOKEN -v "$PWD:/check:ro" "$CHECK_IMAGE" \
  python -I -B /check/check.py "http://127.0.0.1:$PORT"
# Every socket in the service's network namespace must be the service port (listening or an accepted connection);
# anything else is the service connecting out.
beside python -I -B -c "
import sys
bad = []
for f in ('tcp', 'tcp6', 'udp', 'udp6'):
    for row in open('/proc/net/' + f).read().splitlines()[1:]:
        local, remote = row.split()[1:3]
        if int(local.rsplit(':', 1)[1], 16) != 8868:
            bad.append(f + ' ' + local + ' -> ' + remote)
print('ok   no socket other than :8868' if not bad else 'FAIL outbound sockets: %s' % bad)
sys.exit(1 if bad else 0)"
no_text_in_log
"$DOCKER" rm -f "$NAME" >/dev/null
fi

if [[ $RUNS == *" 3 "* ]]; then
echo "== 3. no token configured: fail closed"
"$DOCKER" run -d --name "$NAME" "${HARDEN[@]}" --network none "$IMAGE" >/dev/null
wait_up 503
beside python -I -B /check/check.py http://127.0.0.1:8868 --no-token
fi

if [[ $RUNS == *" 4 "* ]]; then
if [ -z "${LAYOUT_DIR:-}" ]; then
  echo "== 4. skipped: no LAYOUT_DIR (the layout models)"
else
echo "== 4. layout models mounted: contract, then the memory /ocr?layout=1 adds"
LAYOUT=(-v "$(cd "$LAYOUT_DIR" && pwd):/opt/ocrblaze/layout:ro" -e OCRBLAZE_LAYOUT_DIR=/opt/ocrblaze/layout)
"$DOCKER" run -d --name "$NAME" "${HARDEN[@]}" --network none -e OCRBLAZE_SERVICE_TOKEN "${LAYOUT[@]}" \
  -e OCRBLAZE_PDF_MAX_BYTES=4194304 "$IMAGE" >/dev/null
wait_up 200
beside env OCRBLAZE_CHECK_INSIDE=1 OCRBLAZE_CHECK_PDF=1 OCRBLAZE_CHECK_LAYOUT=1 python -I -B /check/check.py http://127.0.0.1:8868
no_text_in_log
"$DOCKER" rm -f "$NAME" >/dev/null
peaks=()
for query in "" "layout=1"; do
  "$DOCKER" run -d --name "$NAME" "${HARDEN[@]}" --network none -e OCRBLAZE_SERVICE_TOKEN "${LAYOUT[@]}" "$IMAGE" >/dev/null
  wait_up 200
  beside python -I -B /check/check.py http://127.0.0.1:8868 --read "$query"
  rss=$(( $("$DOCKER" exec "$NAME" /opt/ocrblaze/ocrblaze --rss-peak) / 1048576 ))
  cg=$(( $("$DOCKER" exec "$NAME" /opt/ocrblaze/ocrblaze --memory-peak) / 1048576 ))
  echo "     /ocr?$query: peak resident (VmHWM) $rss MiB, cgroup peak $cg MiB"
  peaks+=("$rss" "$cg")
  "$DOCKER" rm -f "$NAME" >/dev/null
done
max=${LAYOUT_MAX_ADDED_MIB:-100}
for k in 0 1; do
  what=$([ $k = 0 ] && echo "peak resident (VmHWM)" || echo "cgroup peak")
  added=$(( peaks[k + 2] - peaks[k] ))
  if [ "$added" -gt "$max" ]; then
    echo "FAIL layout=1 adds $added MiB to the $what, over $max"; exit 1
  fi
  echo "ok   layout=1 adds $added MiB to the $what, at most $max"
done
fi
fi

echo "== passed: runs$RUNS"
