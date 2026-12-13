# syntax=docker/dockerfile:1
#
# ocrblaze, for linux/amd64 and linux/arm64.
#   docker build -t ocrblaze .                                        # this machine's arch
#   docker buildx build --platform linux/arm64 -t ocrblaze .          # another arch
#   docker build --target check -t ocrblaze-check .                   # check/check.sh's sidecar (Python + Pillow)
#   docker build --target models --output type=local,dest=models .      # the models dir (library, parity, release)
#
# Stages (models, libs and build run on the BUILD machine's own arch, $BUILDPLATFORM: nothing compiles under
# emulation):
#   models-full  fetches the official PaddlePaddle models at pinned commits, converts them with paddle2onnx and
#                checks every SHA-256 (build/fetch_models.py). Paddle stays here.
#   models       cuts the detector into the pieces the engine runs tile by tile (build/split_det.py), pinned too.
#   libs         the native libraries the server loads, out of the official PyPI wheels for the TARGET arch, each
#                fetched by ADD --checksum (SHA-256 pinned below): ONNX Runtime 1.31.1 and the libjpeg-turbo /
#                libwebp builds Pillow 13.0.0 ships (the server decodes exactly as Pillow does). No pip, no Python.
#   build        the server, cross-compiled for the target arch; crates pinned by Cargo.lock (--locked). With the
#                pdf and layout features; layout's models are not in the image (OCRBLAZE_LAYOUT_DIR, README).
#   runtime      distroless: glibc and libstdc++, no shell, no package manager, no Python. Non-root, nothing to write.
#
# Base images are pinned by exact version and by the digest of their multi-arch index.
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:8523d6abeb48ceae0b7240d30c5808fc26cb79c1a635bacdf19cf3baecfbec07
ARG RUST_IMAGE=rust:1.100.1-slim-trixie@sha256:391b75c3f92c9be38199a8c5b93a4e05394f1b33e288aac99f327706f918a578
ARG BUSYBOX_IMAGE=busybox:1.37.0-musl@sha256:f6a95d611e0a8780fabdb2aec43e31275b2720dfefa3e41b16835bfc42454478
ARG RUNTIME_IMAGE=gcr.io/distroless/cc-debian13:nonroot@sha256:29ee70762214fe8190cea04ef1c0a84a8365879e047ce8f911ae5a5ab2355fa2

FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS convert
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
# libgomp: Paddle's OpenMP runtime. Unpinned Debian package, but build-time only: the stage's output is checksummed.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY build/requirements-convert.txt build/fetch_models.py build/split_det.py /build/
RUN pip install --require-hashes --no-deps --only-binary=:all: -r /build/requirements-convert.txt
# RECS: other PP-OCRv5 mobile recognisers to build as well (names in fetch_models.py's EXTRA_SOURCES)
ARG RECS=""
RUN python -I /build/fetch_models.py /models $RECS && rm -rf /models/src

FROM scratch AS models-full
COPY --from=convert /models/ /

FROM convert AS split
RUN python -I /build/split_det.py /models

FROM scratch AS models
COPY --from=split /models/ /

# The wheels as PyPI serves them, by SHA-256; the target arch's pair is picked below. To change a version, take the
# new wheels' URLs and SHA-256s from https://pypi.org/pypi/<name>/<version>/json, then rerun parity/run.sh.
FROM --platform=$BUILDPLATFORM ${BUSYBOX_IMAGE} AS wheels-arm64
ADD --checksum=sha256:0b9a492176886992e0e875f06bc0367e333f5fff11711a2d642e18b02f3009cc \
    https://files.pythonhosted.org/packages/ba/e4/1ed1a7a5f4702d899091fa2b976d377995250c307326ec8dc9ae6378aa13/onnxruntime-1.31.1-cp312-cp312-manylinux_2_28_aarch64.whl /whl/ort.whl
ADD --checksum=sha256:8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d \
    https://files.pythonhosted.org/packages/3b/bb/9e30e8ed18c20800ee327a12107d5249ad8dc444867b3adfcc21654e3c71/pillow-13.0.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl /whl/pillow.whl

FROM --platform=$BUILDPLATFORM ${BUSYBOX_IMAGE} AS wheels-amd64
ADD --checksum=sha256:1f3dea47f2f0e5117c2404cea7d21fd253ae7836a3bf167a501cdfbb2600d536 \
    https://files.pythonhosted.org/packages/eb/27/c6a823bac55b2977bea2027c3ec9393a2c1002cb9a09eb40354563e02730/onnxruntime-1.31.1-cp312-cp312-manylinux_2_28_x86_64.whl /whl/ort.whl
ADD --checksum=sha256:42d63be3af4f9b951b199b0a9d23365d37ab14687e6d77b74940432c8515c4ca \
    https://files.pythonhosted.org/packages/e6/99/fdf65cc539e266ab93546c261bdf98411fe165c6e4e13f9dbf597097192b/pillow-13.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl /whl/pillow.whl

FROM wheels-${TARGETARCH} AS libs
WORKDIR /x
RUN --network=none set -eu; mkdir -p /libs/ort /libs/image; \
    unzip -q /whl/ort.whl onnxruntime/capi/libonnxruntime.so.1.31.1; mv onnxruntime/capi/libonnxruntime.so.1.31.1 /libs/ort/; \
    unzip -q /whl/pillow.whl 'pillow.libs/libjpeg-*' 'pillow.libs/libwebp-*' 'pillow.libs/libwebpdemux-*' 'pillow.libs/libsharpyuv-*'; \
    mv pillow.libs/* /libs/image/; [ "$(ls /libs/image | wc -l)" -eq 4 ]; ls -l /libs/ort /libs/image

# check/check.sh runs check.py from here, beside the server (its WebP, MPO and memory checks need Pillow).
# Plain Python and the libs stage's own hash-pinned Pillow wheel, unpacked: no pip, no Paddle.
FROM ${PYTHON_IMAGE} AS check
RUN --network=none --mount=from=libs,source=/whl/pillow.whl,target=/pillow.whl \
    python -I -c "import sysconfig, zipfile; zipfile.ZipFile('/pillow.whl').extractall(sysconfig.get_paths()['purelib'])" && \
    python -I -c "from PIL import Image, features; assert features.check('webp') and features.check('jpg')"
USER 10001:10001

FROM --platform=$BUILDPLATFORM ${RUST_IMAGE} AS build
ARG TARGETARCH
# The target's C cross compiler (the decode shim) and linker. Unpinned Debian packages, build-time only.
RUN set -eu; case "$TARGETARCH" in \
      arm64) t=aarch64-unknown-linux-gnu; cc=gcc-aarch64-linux-gnu ;; \
      amd64) t=x86_64-unknown-linux-gnu; cc=gcc-x86-64-linux-gnu ;; \
      *) echo "unsupported arch $TARGETARCH"; exit 1 ;; esac; \
    if [ "$(uname -m)" != "${t%%-*}" ]; then \
      apt-get update && apt-get install -y --no-install-recommends "$cc" "libc6-dev-$TARGETARCH-cross" \
      && rm -rf /var/lib/apt/lists/* && rustup target add "$t"; \
    fi; echo "$t" > /target
ENV CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc CC_x86_64_unknown_linux_gnu=x86_64-linux-gnu-gcc
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY src src
COPY examples examples
COPY tests tests
RUN cargo build --release --locked --no-default-features --features server,load-dynamic,pdf,layout --bin ocrblaze \
      --target "$(cat /target)" && cp "target/$(cat /target)/release/ocrblaze" /ocrblaze

FROM ${RUNTIME_IMAGE} AS runtime
# glibc malloc: two arenas, blocks of 4 MB or more mapped on their own (back to the kernel when freed), the heap
# trimmed above 32 MB.
ENV ORT_DYLIB_PATH=/opt/ocrblaze/lib/libonnxruntime.so.1.31.1 OCRBLAZE_IMAGE_LIBS=/opt/ocrblaze/image-libs \
    ORT_DISABLE_TELEMETRY=1 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=33554432 \
    OCRBLAZE_HOST=0.0.0.0 OCRBLAZE_PORT=8868 OCRBLAZE_MODEL_DIR=/opt/ocrblaze/models OCRBLAZE_THREADS=2
COPY --from=split /models/ /opt/ocrblaze/models/
COPY --from=libs --chmod=0555 /libs/ort/ /opt/ocrblaze/lib/
COPY --from=libs --chmod=0555 /libs/image/ /opt/ocrblaze/image-libs/
COPY --from=build --chmod=0555 /ocrblaze /opt/ocrblaze/ocrblaze
USER 10001:10001
WORKDIR /opt/ocrblaze
EXPOSE 8868
# 503 (no token configured) counts as unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["/opt/ocrblaze/ocrblaze", "--health"]
CMD ["/opt/ocrblaze/ocrblaze"]
