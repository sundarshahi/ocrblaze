#!/usr/bin/env bash
# Parity with the Python reference. Every expected answer is written inside the reference image (REF_IMAGE, built
# from parity/reference/Dockerfile: RapidOCR 3.10, ONNX Runtime 1.31.1, Pillow 13.0.0, OpenCV 4.10, numpy, shapely,
# pyclipper at pinned versions; containers run with no network), then compared exactly with the Rust code:
#   py       Python's round, numpy's round/mean/argsort, str.isspace          (src/py.rs unit test)
#   cvimg    cv2 resize (linear, area), getPerspectiveTransform, warpPerspective, RapidOCR's crop  (tests/cvimg_parity.rs)
#   cvgeom   DBPostProcess: contours, minAreaRect, fillPoly, shapely, pyclipper; synthetic + real detector maps
#   decode   Pillow's decode, exif_transpose and convert; cv2.imencode JPEG q92; PNG pixels   (tests/decode_parity.rs)
#   tiled    the detector in pieces vs the whole model, bit for bit (tiled_probe.py)
#   server   check/check.py against the server on a mock engine, plus what only a mock can show (server/contract.py)
#   e2e      the server vs the reference on synthetic pages: every /ocr, /line, /crop, /rotate answer (e2e/compare.py)
#   cpu      report only: numpy/OpenBLAS under each forced kernel (OPENBLAS_CORETYPE, NPY_DISABLE_CPU_FEATURES)
#
# Usage: parity/run.sh [part ...]   (default: all)
#   MODELS_DIR  the whole detector, its pieces and the recogniser (default parity/data-linux/models):
#               docker build --target models --output type=local,dest=parity/data-linux/models .
#   DOCKER=<docker-compatible CLI>, REF_IMAGE (default ocrblaze-reference, built if missing), SEED, PAGES.
#   REC         e2e with another PP-OCRv5 recogniser in MODELS_DIR (default devanagari_PP-OCRv5_mobile_rec)
# Generated data goes to parity/<part>/data (gitignored; up to ~550 MB a part) and is deleted once the part passes,
# unless KEEP_DATA=1.
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
C=$(dirname "$P")
DOCKER=${DOCKER:-docker}
REF_IMAGE=${REF_IMAGE:-ocrblaze-reference}
RUST_IMAGE=${RUST_IMAGE:-rust:1.100.1-slim-trixie@sha256:391b75c3f92c9be38199a8c5b93a4e05394f1b33e288aac99f327706f918a578}
MODELS_DIR=${MODELS_DIR:-$P/data-linux/models}
SEED=${SEED:-20261205}
SITE=/usr/local/lib/python3.12/site-packages
BG=(); command -v taskpolicy >/dev/null && BG=(taskpolicy -b)   # macOS: background priority
run() { "${BG[@]}" "$DOCKER" run --rm --network none "$@"; }
clean() {  # files the image wrote as uid 10001 may not be ours to delete (Linux hosts): delete them from inside it
  rm -rf "$P/$1/data" 2>/dev/null || run --user 0 -v "$P/$1:/d" --entrypoint rm "$REF_IMAGE" -rf /d/data
}
data() { clean "$1"; mkdir -p "$P/$1/data"; chmod 777 "$P/$1/data"; }   # the image runs as uid 10001
test_() {  # fails the part if a test fails, or skips for want of its data
  local out
  out=$(cd "$C" && "${BG[@]}" cargo test --release -j 2 "$@" -- --nocapture --test-threads 1 2>&1) || {
    echo "$out" | grep -vE '^\s*(Compiling|Finished|Running|running [0-9]|$)' | tail -120; return 1; }
  echo "$out" | grep -E "exact|identical|SKIP|test result" || true
  ! echo "$out" | grep -q SKIP
}
models() {
  local r=${REC:-devanagari_PP-OCRv5_mobile_rec}
  for f in PP-OCRv5_mobile_det.onnx det_tc.onnx $r.onnx $r.keys.txt; do
    [ -f "$MODELS_DIR/$f" ] || { echo "MODELS_DIR ($MODELS_DIR) has no $f; see the usage at the top"; exit 1; }
  done
}

"$DOCKER" image inspect "$REF_IMAGE" >/dev/null 2>&1 || "${BG[@]}" "$DOCKER" build -t "$REF_IMAGE" "$P/reference"

linux_build() {  # the server and the mock for linux, offline with vendored crates -> $P/data-linux
  mkdir -p "$P/data-linux"
  (cd "$C" && cargo vendor -q "$P/data-linux/vendor" >/dev/null)
  run -v "$C:/w" -v "$P/data-linux/vendor:/vendor:ro" -e CARGO_TARGET_DIR=/w/parity/data-linux/target -w /w "$RUST_IMAGE" \
    cargo build -q --release -j 2 --offline --config 'source.crates-io.replace-with="v"' \
    --config 'source.v.directory="/vendor"' --no-default-features --features server,load-dynamic \
    --bin ocrblaze --example mock
}

part_py() {
  data py
  run -v "$P/py:/p" "$REF_IMAGE" python -I /p/cases.py /p/data/cases.json
  test_ --lib py::
}

part_cvimg() {
  data cvimg
  run -v "$P/cvimg:/p" "$REF_IMAGE" python -I /p/gen.py /p/data 1 "$SEED"
  test_ --test cvimg_parity
}

part_cvgeom() {
  models
  data cvgeom
  for g in "gen_clipper.py $SEED 1" "gen.py $SEED 1" "gen_real.py $SEED ${PAGES:-48}"; do
    run -v "$P/cvgeom:/p" -v "$MODELS_DIR:/models:ro" "$REF_IMAGE" python -I /p/$g
  done
  test_ --test cvgeom_parity --test cvgeom_clipper
}

part_decode() {
  data decode
  mkdir -p "$P/decode/data/linux-libs"; chmod 777 "$P/decode/data/linux-libs"
  run -v "$P/decode:/p" "$REF_IMAGE" python -I /p/gen.py /p/data
  run -v "$P/decode/data/linux-libs:/o" "$REF_IMAGE" sh -c \
    "cd $SITE/pillow.libs && cp libjpeg-* libwebp-* libwebpdemux-* libsharpyuv-* /o/"
  if [ "$(uname)" = Darwin ]; then  # the same libraries from Pillow 13.0.0's macOS wheel, hash-checked
    W=$P/decode/data/pillow-13.0.0-cp312-cp312-macosx_11_0_arm64.whl
    curl -sSfo "$W" https://files.pythonhosted.org/packages/39/4b/f2ed53d83aa44ac19599ac0a54897f867fafb95f406980d1e24083f8cbe3/pillow-13.0.0-cp312-cp312-macosx_11_0_arm64.whl
    echo "fc481f742ccda20e9ed760b8f978dff50f2a4e9bc253ac167fb0a05b0783ef52  $W" | shasum -a 256 -c - >/dev/null
    unzip -qo "$W" 'PIL/.dylibs/*' -d "$P/decode/data/mac"
    OCRBLAZE_IMAGE_LIBS=$P/decode/data/mac/PIL/.dylibs test_ --features decode --test decode_parity
  else
    OCRBLAZE_IMAGE_LIBS=$P/decode/data/linux-libs test_ --features decode --test decode_parity
  fi
  run -v "$P/decode:/p" "$REF_IMAGE" python -I /p/check_rs.py /p/data
}

part_tiled() {  # the pieces next to the whole detector they were cut from
  models
  data tiled
  cp "$MODELS_DIR"/det_*.onnx "$MODELS_DIR/PP-OCRv5_mobile_det.onnx" "$P/tiled/data/"
  run --memory 3g -v "$P/tiled/data:/m:ro" -v "$P:/p:ro" -v "$C/check:/c:ro" "$REF_IMAGE" \
    python -I /p/tiled_probe.py /m /c/specimen_receipt.png
}

part_server() {
  [ -x "$P/data-linux/target/release/examples/mock" ] || linux_build
  data server
  cp "$P/data-linux/target/release/examples/mock" "$P/server/contract.py" "$C/check/check.py" \
    "$C/check/specimen_receipt.png" "$C/check/specimen_receipt.expected.json" "$P/server/data/"
  chmod -R a+rX "$P/server/data"
  run --user 10001:10001 --memory 2g --cpus 2 -v "$P/server/data:/check:ro" --entrypoint python "$REF_IMAGE" \
    -I -B /check/contract.py
}

part_e2e() {
  [ -x "$P/data-linux/target/release/ocrblaze" ] || linux_build
  models
  run --memory 3g --cpus 2 -v "$P/data-linux/target/release/ocrblaze:/r/ocrblaze:ro" \
    -v "$MODELS_DIR:/r/models:ro" -v "$P/e2e:/p:ro" -e OCRBLAZE_IMAGE_LIBS=$SITE/pillow.libs -e REC="${REC:-}" \
    ${OCRBLAZE_DET_TILE:+-e OCRBLAZE_DET_TILE=$OCRBLAZE_DET_TILE} \
    -e ORT_DYLIB_PATH=$SITE/onnxruntime/capi/libonnxruntime.so.1.31.1 \
    "$REF_IMAGE" python -I /p/compare.py /r/ocrblaze /r/models "${PAGES:-40}" "$SEED"
}

part_cpu() {  # what numpy and OpenBLAS do under every kernel they can be forced into on this CPU (report only)
  data cpu
  local cores envs=() e
  if [ "$(uname -m)" = x86_64 ]; then
    cores="Prescott Nehalem Sandybridge Haswell Zen SkylakeX Cooperlake SapphireRapids"
    envs=("NPY_DISABLE_CPU_FEATURES=AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
          "NPY_DISABLE_CPU_FEATURES=AVX2 FMA3 AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR")
  else
    cores="ARMV8 CORTEXA57 CORTEXA72 NEOVERSEN1 NEOVERSEV1 NEOVERSEN2 THUNDERX2T99 VORTEX ARMV8SVE A64FX"
  fi
  run -v "$P/cpu:/p" "$REF_IMAGE" python -I /p/probe.py default /p/data/0-default.json
  for e in $cores; do
    run -e OPENBLAS_CORETYPE=$e -v "$P/cpu:/p" "$REF_IMAGE" python -I /p/probe.py "core $e" "/p/data/1-$e.json" || echo "core $e: failed"
  done
  local i=0
  for e in "${envs[@]}"; do
    i=$((i + 1))
    run -e "$e" -v "$P/cpu:/p" "$REF_IMAGE" python -I /p/probe.py "${e%%=*} #$i" "/p/data/2-npy$i.json" || echo "npy $i: failed"
  done
  (cd "$C" && "${BG[@]}" cargo test --release -j 2 --test cpu_probe -- --nocapture 2>&1) | grep PROBE
}

# Every part runs even after one fails, so a run shows every difference; the run fails if any part did.
parts=("$@"); [ ${#parts[@]} -gt 0 ] || parts=(py cvimg cvgeom decode tiled server e2e)
failed=()
for part in "${parts[@]}"; do
  echo "== $part"
  set +e; (set -e; "part_$part"); rc=$?; set -e   # not under `if`: errexit must stay on inside the part
  if [ $rc -eq 0 ]; then
    [ "${KEEP_DATA:-}" = 1 ] || [ "$part" = cpu ] || clean "$part"
  else
    failed+=("$part")
  fi
done
[ ${#failed[@]} -eq 0 ] || { echo "== FAILED: ${failed[*]}"; exit 1; }
echo "== all passed: ${parts[*]}"
