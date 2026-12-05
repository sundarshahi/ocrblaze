#!/usr/bin/env bash
# Prepare the model files for a GitHub release: checks each against the SHA-256 pinned in build/fetch_models.py and
# build/split_det.py, writes SHA256SUMS beside them, and PRINTS the upload command. It uploads nothing itself.
#
#   docker build --target models --output type=local,dest=models .   # the whole detector, its pieces, rec, keys
#   build/release-models.sh models v0.1.0
set -euo pipefail
DIR=${1:?usage: build/release-models.sh MODELS_DIR TAG}
TAG=${2:?usage: build/release-models.sh MODELS_DIR TAG}
HERE=$(cd "$(dirname "$0")" && pwd)
# Every "name.onnx|keys.txt": "sha256" pair pinned in the two build scripts.
pins=$(grep -hoE '"[A-Za-z0-9_.-]+\.(onnx|txt)": "[0-9a-f]{64}"' "$HERE/fetch_models.py" "$HERE/split_det.py" \
  | sed -E 's/"([^"]+)": "([0-9a-f]+)"/\2  \1/')
# fetch_models.py names the recogniser through REC + ...; add those two by hand.
rec=devanagari_PP-OCRv5_mobile_rec
pins+=$'\n'$(grep -oE 'REC \+ "\.onnx": "[0-9a-f]{64}"' "$HERE/fetch_models.py" | sed -E "s/.*\"([0-9a-f]{64})\"/\1  $rec.onnx/")
pins+=$'\n'$(grep -oE 'DICT: "[0-9a-f]{64}"' "$HERE/fetch_models.py" | sed -E "s/.*\"([0-9a-f]{64})\"/\1  $rec.keys.txt/")
n=14  # the whole detector, its 11 pieces, the recogniser and its keys
[ "$(echo "$pins" | wc -l)" -eq $n ] || { echo "expected $n pinned files, found:"; echo "$pins"; exit 1; }
(cd "$DIR" && echo "$pins" | sort -k2 > SHA256SUMS && shasum -a 256 -c SHA256SUMS)
echo
echo "All $n files match their pins. To publish (not run here):"
echo "  gh release create $TAG --repo sundarshahi/ocrblaze --draft --title $TAG --notes-file CHANGELOG.md"
echo "  gh release upload $TAG --repo sundarshahi/ocrblaze $(cd "$DIR" && echo "$pins" | awk '{print "'"$DIR"'/"$2}' | tr '\n' ' ')$DIR/SHA256SUMS"
