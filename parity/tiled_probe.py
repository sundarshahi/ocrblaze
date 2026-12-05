"""Tiled detector vs the whole model, bit for bit, inside the reference image (ORT 1.31.1 linux).
SE A's mean: conv A (1x1) run on full-width bands of c2, summed the way MLAS's GlobalAveragePool does (4 lanes over
the flattened plane, lanes combined (l0+l1)+(l2+l3) on arm64, then the tail, then / size); SE 3's the same over conv 3
on bands of c3. SE B and SE x3: ORT's own GlobalAveragePool on the stored conv B and x3."""
import sys, platform, numpy as np, cv2, onnxruntime as ort
M = sys.argv[1]
def sess(p):
    so = ort.SessionOptions(); so.log_severity_level = 4; so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
    return ort.InferenceSession(f"{M}/{p}.onnx", so, providers=["CPUExecutionProvider"])
N = {"x": "x", "c2": "p2o.pd_op.add.84.0", "a8": "p2o.pd_op.add.27.0", "p5": "p2o.pd_op.add.105.0",
     "p4": "p2o.pd_op.add.108.0", "conv_a": "p2o.pd_op.conv2d.32.0", "pool_a": "p2o.pd_op.pool2d.5.0",
     "hs_a": "p2o.pd_op.hardsigmoid.5.0", "conv_b": "p2o.pd_op.conv2d.44.0", "hs_b": "p2o.pd_op.hardsigmoid.9.0",
     "c3": "p2o.pd_op.add.85.0", "out4": "p2o.pd_op.add.100.0", "conv_3": "p2o.pd_op.conv2d.29.0", "pool_3": "p2o.pd_op.pool2d.4.0",
     "hs_3": "p2o.pd_op.hardsigmoid.4.0", "x3": "p2o.pd_op.conv2d.41.0", "hs_x3": "p2o.pd_op.hardsigmoid.8.0"}
S = {p: sess(f"det_{p}") for p in ("s1", "s2", "t3", "se3", "u3", "sex3", "ta", "sea", "tb", "sebw", "tc")}
run = lambda p, f: S[p].run(None, {N[k]: np.ascontiguousarray(v) for k, v in f.items()})
ARM = platform.machine() in ("aarch64", "arm64")
MEAN = "lanes"  # x86 diagnosis (printed on x86): which order MLAS sums a channel in on this CPU
def mlas_mean(plane):  # plane: float32, flattened channel
    n = plane.size
    if MEAN != "lanes":  # one running float32 sum in row-major order (NCHWc pooling: channels in the vector lanes)
        r = np.float32(0)
        for v in plane:
            r = np.float32(r + v)
        return np.float32(r / np.float32(n)) if MEAN == "seq_div" else np.float32(r * np.float32(1 / n))
    q = n // 4 * 4
    l = np.cumsum(plane[:q].reshape(-1, 4), axis=0, dtype=np.float32)[-1] if q else np.zeros(4, np.float32)
    r = (l[0] + l[1]) + (l[2] + l[3]) if ARM else (l[0] + l[2]) + (l[1] + l[3])
    for v in plane[q:]:
        r = np.float32(r + v)
    return np.float32(r / np.float32(n))
def spans(n, core, halo):
    return [(s, min(n, s + core), max(0, s - halo), min(n, min(n, s + core) + halo)) for s in range(0, n, core)]
def tiled(x, core=384, c4=64):
    _, _, H, W = x.shape; h4, w4 = H // 4, W // 4
    c2 = np.zeros((1, 12, h4, w4), np.float32); a8 = np.zeros((1, 96, H // 8, W // 8), np.float32)
    for ys, ye, ty0, ty1 in spans(H, core, 32):
        for xs, xe, tx0, tx1 in spans(W, core, 32):
            o2, o8 = run("s1", {"x": x[:, :, ty0:ty1, tx0:tx1]})
            c2[:, :, ys//4:ye//4, xs//4:xe//4] = o2[:, :, (ys-ty0)//4:(ye-ty0)//4, (xs-tx0)//4:(xe-tx0)//4]
            a8[:, :, ys//8:ye//8, xs//8:xe//8] = o8[:, :, (ys-ty0)//8:(ye-ty0)//8, (xs-tx0)//8:(xe-tx0)//8]
    c3, out4, p5, p4 = run("s2", {"a8": a8})
    h8 = H // 8; b8 = core // 8
    conv_3 = np.concatenate([run("t3", {"c3": c3[:, :, y0:y0 + b8]})[0] for y0 in range(0, h8, b8)], axis=2)
    pool_3 = np.array([mlas_mean(conv_3[0, c].ravel()) for c in range(96)], np.float32).reshape(1, 96, 1, 1)
    hs_3 = run("se3", {"pool_3": pool_3})[0]
    x3 = np.zeros((1, 24, h8, W // 8), np.float32)
    for y0 in range(0, h8, b8):
        y1 = min(h8, y0 + b8); t0, t1 = max(0, y0 - 2), min(h8, y1 + 2)
        o = run("u3", {"c3": c3[:, :, t0:t1], "out4": out4[:, :, t0 // 2:t1 // 2], "hs_3": hs_3})[0]
        x3[:, :, y0:y1] = o[:, :, y0 - t0:y1 - t0]
    hs_x3 = run("sex3", {"x3": x3})[0]
    conv_a = np.concatenate([run("ta", {"c2": c2[:, :, y0:y0 + core // 4]})[0] for y0 in range(0, h4, core // 4)], axis=2)
    pool_a = np.array([mlas_mean(conv_a[0, c].ravel()) for c in range(96)], np.float32).reshape(1, 96, 1, 1)
    hs_a = run("sea", {"pool_a": pool_a})[0]
    conv_b = np.zeros((1, 24, h4, w4), np.float32)
    rows, cols = spans(h4, c4, 8), spans(w4, c4, 8)
    for ys, ye, ty0, ty1 in rows:
        for xs, xe, tx0, tx1 in cols:
            cb = run("tb", {"c2": c2[:, :, ty0:ty1, tx0:tx1], "c3": c3[:, :, ty0//2:-(-ty1//2), tx0//2:-(-tx1//2)],
                            "out4": out4[:, :, ty0//4:-(-ty1//4), tx0//4:-(-tx1//4)], "hs_3": hs_3, "hs_a": hs_a})[0]
            conv_b[:, :, ys:ye, xs:xe] = cb[:, :, ys-ty0:ye-ty0, xs-tx0:xe-tx0]
    hs_b = run("sebw", {"conv_b": conv_b})[0]
    prob = np.zeros((1, 1, H, W), np.float32)
    cut = lambda t, f, a, b, c, d: t[:, :, a//f:-(-b//f), c//f:-(-d//f)]
    for ys, ye, ty0, ty1 in rows:
        for xs, xe, tx0, tx1 in cols:
            pt = run("tc", {"conv_b": conv_b[:, :, ty0:ty1, tx0:tx1], "hs_b": hs_b, "p5": cut(p5, 8, ty0, ty1, tx0, tx1),
                            "p4": cut(p4, 4, ty0, ty1, tx0, tx1), "x3": cut(x3, 2, ty0, ty1, tx0, tx1), "hs_x3": hs_x3})[0]
            prob[:, :, ys*4:ye*4, xs*4:xe*4] = pt[:, :, (ys-ty0)*4:(ye-ty0)*4, (xs-tx0)*4:(xe-tx0)*4]
    return prob
whole = sess("PP-OCRv5_mobile_det")
for png in sys.argv[2:]:
    img = cv2.imread(png); h, w = img.shape[:2]
    ratio = 64 / min(h, w) if min(h, w) < 64 else 1.0
    rh, rw = int(round(int(h * ratio) / 32) * 32), int(round(int(w * ratio) / 32) * 32)
    r = cv2.resize(img, (rw, rh))
    x = ((r.astype("float32") * (1 / 255.0) - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])).transpose(2, 0, 1)[None].astype(np.float32)
    full = whole.run(None, {"x": x})[0]
    if not ARM:  # until x86 is exact: which part differs
        o2w, o8w = run("s1", {"x": x})
        for core in (384, 256):
            c2t = np.zeros_like(o2w); a8t = np.zeros_like(o8w); H, W = x.shape[2:]
            for ys, ye, ty0, ty1 in spans(H, core, 32):
                for xs, xe, tx0, tx1 in spans(W, core, 32):
                    o2, o8 = run("s1", {"x": x[:, :, ty0:ty1, tx0:tx1]})
                    c2t[:, :, ys//4:ye//4, xs//4:xe//4] = o2[:, :, (ys-ty0)//4:(ye-ty0)//4, (xs-tx0)//4:(xe-tx0)//4]
                    a8t[:, :, ys//8:ye//8, xs//8:xe//8] = o8[:, :, (ys-ty0)//8:(ye-ty0)//8, (xs-tx0)//8:(xe-tx0)//8]
            print(f"DIAG s1 tiles {core} vs one run: c2 same {np.array_equal(c2t, o2w)} (max {np.abs(c2t-o2w).max():.3g}), "
                  f"a8 same {np.array_equal(a8t, o8w)}", flush=True)
        for m in ("lanes", "seq_div", "seq_mul"):
            MEAN = m
            t = tiled(x, 384, 64)
            print(f"DIAG mean {m}: identical bits {np.array_equal(t.view(np.uint32), full.view(np.uint32))}, "
                  f"max diff {np.abs(t - full).max():.3g}", flush=True)
        MEAN = "lanes"
    for core, c4 in ((384, 64), (512, 128), (256, 32)):
        t = tiled(x, core, c4)
        print(png.rsplit("/", 1)[-1], f"{rw}x{rh} core {core}/{c4}: identical bits {np.array_equal(t.view(np.uint32), full.view(np.uint32))}, max diff {np.abs(t - full).max():.3g}, differing px {int((t != full).sum())}", flush=True)
