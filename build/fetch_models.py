"""Build-time only (the Dockerfile's `models` stage): fetch the official PaddlePaddle models, convert them to ONNX,
and check every byte against the pins below. Nothing here runs in the service image.

Usage: python -I fetch_models.py OUT_DIR

What it closes:
  - a swapped or tampered model: each source file is pinned by Hugging Face commit AND SHA-256, and the converted
    ONNX files and the recogniser dictionary are pinned too. They are the exact files every parity result was
    measured with, so a mismatch fails the build instead of shipping an
    engine nobody measured;
  - a model host we did not approve: only huggingface.co/PaddlePaddle (the official models), never RapidOCR's
    ModelScope copies;
  - an optimiser fetching code during the build: paddle2onnx's default polygraphy pass tries to pip-install
    onnx_graphsurgeon from a third-party index, so it runs with --optimize_tool None (same output bytes).
"""
import hashlib
import os
import subprocess
import sys
import urllib.request

import yaml

HF = "https://huggingface.co/PaddlePaddle/{repo}/resolve/{rev}/{name}"
SOURCES = {
    "PP-OCRv5_mobile_det": ("0d63e78e2b680928f6b1747d76a08db6e645efb7", {
        "inference.json": "05feef1acb00aa4cd7362b15f7f501fc4f99d7b1fa73c1c871e0c7b1504b0f5c",
        "inference.pdiparams": "afa1820cb16c1fd0dad589d0f8b389139061c1ef6d68019685fd07be997dda5b",
        "inference.yml": "98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699",
    }),
    "devanagari_PP-OCRv5_mobile_rec": ("99dcce6d196bd4aaf268c7a5c72c3cc9f3ea4932", {
        "inference.json": "20d3b121184ec6b7de1705015022f4b22117990f6e5728a5d21c314bac9c1444",
        "inference.pdiparams": "719be7d20bfe9530e2deae324c999e9911087496bce5e70846767c448d023a01",
        "inference.yml": "9bd172dd26440c8ce94d1cde5d5baea6aefdc7cf3c5c8492e0beedef656d4e54",
    }),
}
REC = "devanagari_PP-OCRv5_mobile_rec"
DICT = REC + ".keys.txt"  # the recogniser's character list, as RapidOCR reads it
OUTPUTS = {
    "PP-OCRv5_mobile_det.onnx": "6bdf743af375b13fbbeeb47a91a40063af5bfb7a7f197f6df8cb990dc827e5d6",
    REC + ".onnx": "6a2f05675422f42c3764fe3901a7c68f019bb6167c1111201af6cdf68578b268",
    DICT: "09c7440bfc5477e5c41052304b6b185aff8c4a5e8b2b4c23c1c706f6fe1ee9fc",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, want):
    got = sha256(path)
    if got != want:
        sys.exit(f"checksum mismatch for {os.path.basename(path)}: got {got}, want {want}")


def main(out):
    src_root = os.path.join(out, "src")
    for repo, (rev, files) in SOURCES.items():
        d = os.path.join(src_root, repo)
        os.makedirs(d, exist_ok=True)
        for name, want in files.items():
            path = os.path.join(d, name)
            with urllib.request.urlopen(HF.format(repo=repo, rev=rev, name=name), timeout=120) as r, \
                    open(path, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            check(path, want)
        subprocess.run(["paddle2onnx", "--model_dir", d, "--model_filename", "inference.json",
                        "--params_filename", "inference.pdiparams", "--save_file", os.path.join(out, repo + ".onnx"),
                        "--opset_version", "14", "--optimize_tool", "None"], check=True)

    with open(os.path.join(src_root, REC, "inference.yml"), encoding="utf-8") as f:
        chars = yaml.safe_load(f)["PostProcess"]["character_dict"]
    with open(os.path.join(out, DICT), "w", encoding="utf-8") as f:
        f.write("\n".join(chars) + "\n")

    for name, want in OUTPUTS.items():
        check(os.path.join(out, name), want)
    print("models ok:", ", ".join(sorted(OUTPUTS)))


if __name__ == "__main__":
    main(sys.argv[1])
