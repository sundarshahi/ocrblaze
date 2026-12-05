"""Build-time only (the Dockerfile's `models` stage, after fetch_models.py): cut the pinned detector into the pieces
the service runs tile by tile (src/tiled.rs), and check every piece against the pins below.

Usage: python -I split_det.py MODELS_DIR

Why pieces: the whole detector holds four 64 MiB feature maps at once on a 2000 px page; run in tiles the service
peaks at about a quarter of that, and the probability map is bit-identical (parity/tiled_probe.py).
  s1   x -> c2 (12ch @1/4), a8 (96ch @1/8)       local ops only: tiles with a 32 px halo
  s2   a8 -> c3 (18ch @1/8), out4, p5, p4        1/8 scale and below, whole page (small)
  t3   c3 -> conv 3                              1x1 conv, run on row bands for SE 3's page mean
  se3  pool 3 -> scale 3                         SE 3's tail
  u3   c3, out4, scale 3 -> x3                   row bands with a halo, stored whole (24ch @1/8)
  sex3 x3 -> scale x3                            SE x3, ONNX Runtime's own pool over the stored map
  ta   c2 -> conv A                              1x1 conv, run on row bands for SE A's page mean
  sea  pool A -> scale A                         SE A's tail
  tb   c2, c3, out4, scale 3, scale A -> conv B  tiles with a halo, stored whole (24ch @1/4)
  sebw conv B -> scale B                         SE B, ONNX Runtime's own pool over the stored map
  tc   conv B, scale B, p5, p4, x3, scale x3 -> prob   tiles with a halo
"""
import hashlib
import os
import sys

import onnx
from onnx import shape_inference
from onnx.utils import Extractor

DET = "PP-OCRv5_mobile_det.onnx"
N = {
    "x": "x", "c2": "p2o.pd_op.add.84.0", "a8": "p2o.pd_op.add.27.0",
    "p5": "p2o.pd_op.add.105.0", "p4": "p2o.pd_op.add.108.0",
    "conv_a": "p2o.pd_op.conv2d.32.0", "pool_a": "p2o.pd_op.pool2d.5.0", "hs_a": "p2o.pd_op.hardsigmoid.5.0",
    "conv_b": "p2o.pd_op.conv2d.44.0", "hs_b": "p2o.pd_op.hardsigmoid.9.0", "prob": "fetch_name_0",
    "c3": "p2o.pd_op.add.85.0", "out4": "p2o.pd_op.add.100.0", "conv_3": "p2o.pd_op.conv2d.29.0",
    "pool_3": "p2o.pd_op.pool2d.4.0", "hs_3": "p2o.pd_op.hardsigmoid.4.0", "x3": "p2o.pd_op.conv2d.41.0",
    "hs_x3": "p2o.pd_op.hardsigmoid.8.0",
}
PIECES = {
    "s1": (["x"], ["c2", "a8"]),
    "s2": (["a8"], ["c3", "out4", "p5", "p4"]),
    "t3": (["c3"], ["conv_3"]),
    "se3": (["pool_3"], ["hs_3"]),
    "u3": (["c3", "out4", "hs_3"], ["x3"]),
    "sex3": (["x3"], ["hs_x3"]),
    "ta": (["c2"], ["conv_a"]),
    "sea": (["pool_a"], ["hs_a"]),
    "tb": (["c2", "c3", "out4", "hs_3", "hs_a"], ["conv_b"]),
    "sebw": (["conv_b"], ["hs_b"]),
    "tc": (["conv_b", "hs_b", "p5", "p4", "x3", "hs_x3"], ["prob"]),
}
OUTPUTS = {  # onnx 1.17.0 (requirements-convert.txt) on the pinned detector
    "det_s1.onnx": "e8f9c8c32169d56a2e94ae977ba67dfa7bd67c1b82bf79ccc4e86e8d201ac5b8",
    "det_s2.onnx": "fdbc470c153aaba9998f0dd3c51aa508c4a79377f4fa6ffc905bf5d412233407",
    "det_t3.onnx": "86a52c93dd0de535f46cd83dddba695b876279a295d6aba725ca9234a982e0e2",
    "det_se3.onnx": "c6d613499129abacc0536da9b399c233f6e541a042c6880973367ebfdc4c0538",
    "det_u3.onnx": "048915dc43c145cab0e1fe3b34037cbdd7b9d09fca1b392b25c6493b31ab0115",
    "det_sex3.onnx": "4db6e3ab891872c193c45629de7607214dbb6bfcb0d011222723c6cdf0a3ff7f",
    "det_ta.onnx": "ddfd6eac2cbb8a6bbc17348efc5785da65ca3f8cc40bb51b8ccecd5d9fc3129c",
    "det_sea.onnx": "639c8447aae3e97f0bd6f418289d3bc2769ba787a96675812abfaf40859337b9",
    "det_tb.onnx": "29520bba8a4ce35bdfea7a67443e946c66b8aa2b3c141c8ca98ddb7819898311",
    "det_sebw.onnx": "12c3688d20864929e3391cb4d0295e86f4b44ab555c090074d704093239aa845",
    "det_tc.onnx": "ad12f7928dd8cba3aac60e5c81b523c84861e51b7cbf25ec7b660b7c42fd4699",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(out):
    m = shape_inference.infer_shapes(onnx.load(os.path.join(out, DET)))
    ex = Extractor(m)
    bad = []
    for piece, (ins, outs) in PIECES.items():
        sub = ex.extract_model([N[i] for i in ins], [N[o] for o in outs])
        # nothing else pulled in from the page
        assert sorted(i.name for i in sub.graph.input) == sorted(N[i] for i in ins), piece
        # float, any 4-D shape: tiles vary. Each tensor gets its own dim names: shared names would tell ONNX Runtime
        # that a 1/8 map and a 1/4 map have the same size (it then reuses buffers between them and fails).
        for k, v in enumerate(list(sub.graph.input) + list(sub.graph.output)):
            t = v.type.tensor_type
            t.elem_type = onnx.TensorProto.FLOAT
            t.shape.ClearField("dim")
            for d in "NCHW":
                t.shape.dim.add().dim_param = f"{d}{k}"
        del sub.graph.value_info[:]
        onnx.checker.check_model(sub)
        name = f"det_{piece}.onnx"
        onnx.save(sub, os.path.join(out, name))
        got = sha256(os.path.join(out, name))
        print(name, got)
        if OUTPUTS.get(name) != got:
            bad.append(name)
    if bad:
        sys.exit(f"checksum mismatch for {', '.join(bad)}")
    os.remove(os.path.join(out, DET))  # the service runs the pieces only
    print("detector pieces ok:", ", ".join(sorted(OUTPUTS)))


if __name__ == "__main__":
    main(sys.argv[1])
