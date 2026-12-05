#!/usr/bin/env bash
# Re-pin build/requirements-convert.txt (the models stage's converter) from build/convert.in:
# pip resolves each set for cp312 on linux/arm64 and linux/amd64 (metadata only, nothing is installed) and
# build/lock.py writes every resolved wheel's SHA-256. Review the diff: a new name in the output is a new
# dependency.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
resolve() {  # in.file arch [pip option] -> report
  python3 -m pip install --dry-run --ignore-installed --quiet --report "$tmp/$1.$2.json" ${3:-} \
    --platform "manylinux_2_28_$2" --platform "manylinux_2_27_$2" --platform "manylinux_2_24_$2" \
    --platform "manylinux_2_17_$2" --platform "manylinux2014_$2" \
    --python-version 3.12 --implementation cp --abi cp312 --only-binary=:all: --target "$tmp/t" -r "$1"
}
for arch in aarch64 x86_64; do resolve convert.in "$arch"; done
keep_header() { sed -n '/^#/p' "$1"; }
{ keep_header requirements-convert.txt; python3 -I lock.py "$tmp"/convert.in.*.json; } > "$tmp/cv" && mv "$tmp/cv" requirements-convert.txt
echo "re-pinned; review: git diff -- requirements-convert.txt"
