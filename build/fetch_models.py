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

# The other PP-OCRv5 mobile recognisers, built only when named on the command line (fetch_models.py OUT NAME...;
# the Dockerfile's RECS build arg). Same pins: source files by commit and SHA-256, outputs by SHA-256 (OUT_PINS).
EXTRA_SOURCES = {
    "PP-OCRv5_mobile_rec": ("682f20538d8c086cb2128e5cfac775e6c4904e85", {
        "inference.json": "24587345250c7332d0fc6f9a44e794d078cdaeb64c302fef906f325619de2569",
        "inference.pdiparams": "2460da90875937c94db97eba74ae3d9e5d4c4c57c42f1f41531c09a26bcc771a",
        "inference.yml": "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e",
    }),
    "en_PP-OCRv5_mobile_rec": ("267c36e24c331595590fe7bd72bde2436fd286f2", {
        "inference.json": "fd1b6ec722ea841a72d3ba43e527df1d1066d5d7808e0503ee3eec7265188753",
        "inference.pdiparams": "3ec8a97ed6cefe8568d3e2ee90bb193299b566a7661aa4fd52d224b96b59f66b",
        "inference.yml": "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067",
    }),
    "latin_PP-OCRv5_mobile_rec": ("ab2cd5cc5fa6309be2e5acdfe66eca2c2c127d57", {
        "inference.json": "820b2ee8e5072de5156c3d55124c2b03c82ef278d59f453f857c0789bacb4da1",
        "inference.pdiparams": "53cdc8b481a7394bb108f96d0fb3432b0a8f392e22c7d18f06dbb2d42b8b25f9",
        "inference.yml": "0bbe984570f597af3638e50bdf2e8276f3ab26a61966096538b3b0d1849f5c84",
    }),
    "eslav_PP-OCRv5_mobile_rec": ("7553801264d3379d8d2e854971989e5e26c22e03", {
        "inference.json": "3fb6e2e658f5139ff16e35260de8f0577f106a9505c902e1dfc1f4f1d03cc9cb",
        "inference.pdiparams": "f11057b05d8517868bca505271278973d706600d9dcc184cbcf5c4512091c32b",
        "inference.yml": "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a",
    }),
    "cyrillic_PP-OCRv5_mobile_rec": ("712d2d65556ccc1ea7b5d2bb232b018838b6a3ab", {
        "inference.json": "5d90f1bfca52d80c01de176c5238fae2459995a99ff1dbfe5319ab4ed1735df2",
        "inference.pdiparams": "434dc9fa2a99fa3653e08f8cf793ae56be7dd41c35c4980e6255147cc02bbc80",
        "inference.yml": "5c76cc91fa98410178a09f498db10050d0ec1634a660053d3005ab7be581f501",
    }),
    "korean_PP-OCRv5_mobile_rec": ("c02ecaf1f22bfd1c618cce154fd19185b47e663a", {
        "inference.json": "562404e3c590c50c93778d5f0a94df21b47b5ab8f3ea6d47c7f8a7930c3bc844",
        "inference.pdiparams": "cac3e5f12cf04aaa77f6a5bc704e4e736ef2908476551891d84b41b4e9090462",
        "inference.yml": "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
    }),
    "th_PP-OCRv5_mobile_rec": ("9e25080455925d3943f5db885fddc79db6a07ca3", {
        "inference.json": "b92a9442af5ac6da3c6ba30ce1672d00a2d7a0fbd8068ed543ac6dcb9d5c7764",
        "inference.pdiparams": "45ec91f2322b58b8d30ba27d18fcfdbb8bf388b918dd978162d2af91e0c66d4b",
        "inference.yml": "f6ba7fefc38ca1ff398ddafa75d67d16e0b3757c4e6c833adffee98a981766c9",
    }),
    "el_PP-OCRv5_mobile_rec": ("b15bcf2467a03a0c079baa4b0347da51e89aaaba", {
        "inference.json": "7fb97d32c52562deb0a0654e0839acbb54cacc0441a857cc1d66e12892337e41",
        "inference.pdiparams": "4d69bbb8ed9f84373631d121ab459f8583cd978df813b5fb9b139b7783b05fbd",
        "inference.yml": "17d85b2fe2d2f24cd4ab07bcbc33e0c126859b956ced36e281dc65e2d0c1f0bf",
    }),
    "arabic_PP-OCRv5_mobile_rec": ("33d91636a65dca87f5562cc48860332ae367ee1b", {
        "inference.json": "d43832804d89c0e18d59f8446a3babd0ef60c44bc335efddac3176caf71d50af",
        "inference.pdiparams": "4b4271fd1dd89a40b2056e1a42e58de7c0df2fdcf1a97ca9a8916d7ec45f9143",
        "inference.yml": "21368419e6c016c31db55d316d59e11c128e1913e6e6fe10287084710043d3a6",
    }),
    "ta_PP-OCRv5_mobile_rec": ("1bb164dad1d8eb23c7f7a382827e5305b37868d4", {
        "inference.json": "9f845b15eef3272a47201fa0e411f8e466392b7dcfd705ade2890bf434b70370",
        "inference.pdiparams": "7e7bb6c9cbcc401aeaceb0cdace485dbfcc15a410f299294e7c3123bbcbc68f0",
        "inference.yml": "88a28f5a1bb30cabe38a0985cb5e6619fa4f0c7c78e57a08274674228c5219a6",
    }),
    "te_PP-OCRv5_mobile_rec": ("151ab3b1c2f2a058f07a944416b92e9eaec6bf36", {
        "inference.json": "ad866e22872fbc0ee498b2c47d9537bd8f49f125353e43d82a4d173b595e6bfb",
        "inference.pdiparams": "45967d00d6b4af590221733bf0d93791babc1feb17b98da401dba53d3cf110c9",
        "inference.yml": "acebbe53f1831bf28ddfed75aedf58225d7aa5d09100c1d5a9140a2a53b137ce",
    }),
}
OUT_PINS = {
    "PP-OCRv5_mobile_rec.keys.txt": "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
    "PP-OCRv5_mobile_rec.onnx": "1205c2e14cc3ecaf7a57fe14736521ded32489603c40d98e36fe4212a70d8be5",
    "arabic_PP-OCRv5_mobile_rec.keys.txt": "7f92f7dbb9b75a4787a83bfb4f6d14a8ab515525130c9d40a9036f61cf6999e9",
    "arabic_PP-OCRv5_mobile_rec.onnx": "f31fc20d7437a026e389a264324f344a7ffc677beccb5947f133fe6bf4544d64",
    "cyrillic_PP-OCRv5_mobile_rec.keys.txt": "db40aa52ceb112055be80c694afdf655d5d2c4f7873704524cc16a447ca913ba",
    "cyrillic_PP-OCRv5_mobile_rec.onnx": "1b550fc3f208457d7545286c8a33ff1e75c8a006dd4e72f0167a8175c9946d61",
    "el_PP-OCRv5_mobile_rec.keys.txt": "31defc62c0c3ad3674a82da6192226a2ba98ef4ff014a7045cb88d59f9c3de31",
    "el_PP-OCRv5_mobile_rec.onnx": "dced5a236100c2142e181bf17a9b4f44ec896819ae6925932865b201b2e38229",
    "en_PP-OCRv5_mobile_rec.keys.txt": "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
    "en_PP-OCRv5_mobile_rec.onnx": "a3a00067ddacc6e785d3282f0c858ddd284591d2d79bc5aa6cd514e8f6e491bc",
    "eslav_PP-OCRv5_mobile_rec.keys.txt": "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb",
    "eslav_PP-OCRv5_mobile_rec.onnx": "984c0413f06b92fa30721ce7a106c54ad4ae2ec77aa1391d39ed07232a45a477",
    "korean_PP-OCRv5_mobile_rec.keys.txt": "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7",
    "korean_PP-OCRv5_mobile_rec.onnx": "96c89a0c425b0192ae1f350fa35286cbfe18c761d34cebd4356a1a0c6fad74d1",
    "latin_PP-OCRv5_mobile_rec.keys.txt": "ccbcc45730b3fbbd9050c5bc74db6a99067141ef1035e3d14889a84a6b9b1aff",
    "latin_PP-OCRv5_mobile_rec.onnx": "46449fd0606cd07d856744703211ea6826e4642d4c803d91167c53cde01d3b94",
    "ta_PP-OCRv5_mobile_rec.keys.txt": "85b541352ae18dc6ba6d47152d8bf8adff6b0266e605d2eef2990c1bf466117b",
    "ta_PP-OCRv5_mobile_rec.onnx": "7280ea858bb666b0a7aba1b29364d3760882486560f9fb693079620509efa762",
    "te_PP-OCRv5_mobile_rec.keys.txt": "42f83f5d3fdb50778e4fa5b66c58d99a59ab7792151c5e74f34b8ffd7b61c9d6",
    "te_PP-OCRv5_mobile_rec.onnx": "3d90fa48be5b67d964dffc8b76e5757872cc367d0a7b17df0295413eb7ae509b",
    "th_PP-OCRv5_mobile_rec.keys.txt": "57f5406f94bb6688fb7077f7be65f08bbd71cecf48c01ea26c522cb5c4836b7a",
    "th_PP-OCRv5_mobile_rec.onnx": "b3e19902d19c00d106d7c1183271e72a25e9a0c341d2812ccb61052667fbf9b4",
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


def main(out, extra):
    src_root = os.path.join(out, "src")
    unknown = [r for r in extra if r not in EXTRA_SOURCES]
    if unknown:
        sys.exit(f"no pins for {unknown}; known: {sorted(EXTRA_SOURCES)}")
    for repo, (rev, files) in [*SOURCES.items(), *((r, EXTRA_SOURCES[r]) for r in extra)]:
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

    outputs = dict(OUTPUTS)
    for rec in [REC, *extra]:
        with open(os.path.join(src_root, rec, "inference.yml"), encoding="utf-8") as f:
            chars = yaml.safe_load(f)["PostProcess"]["character_dict"]
        with open(os.path.join(out, rec + ".keys.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(chars) + "\n")
        if rec != REC:
            for name in (rec + ".onnx", rec + ".keys.txt"):
                outputs[name] = OUT_PINS.get(name)

    unpinned = [f"{n} {sha256(os.path.join(out, n))}" for n, w in outputs.items() if w is None]
    if unpinned:  # a recogniser added to EXTRA_SOURCES: print what to pin, and stop
        sys.exit("pin these in OUT_PINS:\n" + "\n".join(unpinned))
    for name, want in outputs.items():
        check(os.path.join(out, name), want)
    print("models ok:", ", ".join(sorted(outputs)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
