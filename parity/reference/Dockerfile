# syntax=docker/dockerfile:1
# The Python reference ocrblaze is measured against (parity/run.sh): RapidOCR 3.10, ONNX Runtime 1.31.1, Pillow
# 13.0.0, OpenCV 4.10, numpy, shapely, pyclipper, at the pinned versions in requirements.txt. Models are mounted.
#   docker build -t ocrblaze-reference parity/reference
# Offline (a builder with no network): put the wheels in parity/reference/wheels (pip download, see run.sh) and add
#   --build-arg PIP_NO_INDEX=1
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:8523d6abeb48ceae0b7240d30c5808fc26cb79c1a635bacdf19cf3baecfbec07
FROM ${PYTHON_IMAGE}
ARG PIP_NO_INDEX=
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
# requirements.txt always matches, so the build works with no wheels directory too
COPY requirements.txt wheels* /opt/reference/wheels/
RUN pip install --require-hashes --no-deps --only-binary=:all: --find-links /opt/reference/wheels \
      -r /opt/reference/wheels/requirements.txt && rm -rf /opt/reference/wheels
COPY reference.py /opt/reference/reference.py
USER 10001:10001
WORKDIR /opt/reference
