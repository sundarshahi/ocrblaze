"""Ground truth for src/clipper.rs: pyclipper 1.4.0 PyclipperOffset(JT_ROUND, ET_CLOSEDPOLYGON).Execute(delta).

Run inside the reference image (see run.sh); writes data/clipper.bin. Optional args: seed scale (case-count multiplier).
Record: category u32, input path i64s (x,y flattened), delta f64, path count u32, each output path i64s.
Categories: 1 detector-like quads from cv2.boxPoints, 2 random integer quads, 3 random 5..40-gons.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyclipper  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from binio import W  # noqa: E402


def mini_box(rect):  # RapidOCR get_mini_boxes ordering
    pts = sorted(list(cv2.boxPoints(rect)), key=lambda x: x[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    return np.array([pts[i1], pts[i2], pts[i3], pts[i4]])


def offset(path, delta):
    pc = pyclipper.PyclipperOffset()
    pc.AddPath(path, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return pc.Execute(delta)


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "clipper.bin")
    w = W(out)
    seed, scale = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (20261205, 1)
    rng = np.random.default_rng(seed)
    counts = {1: 0, 2: 0, 3: 0}

    def emit(cat, path, delta):
        res = offset(path, delta)
        w.u32(cat)
        w.i64s(np.array(path, dtype=np.int64).reshape(-1))
        w.f64(delta)
        w.u32(len(res))
        for r in res:
            w.i64s(np.array(r, dtype=np.int64).reshape(-1))
        counts[cat] += 1

    for _ in range(4000 * scale):
        cx, cy = rng.uniform(0, 4000, 2)
        bw = float(np.exp(rng.uniform(0, np.log(2000))))
        bh = float(rng.uniform(0.5, 6)) if rng.random() < 0.3 else float(np.exp(rng.uniform(0, np.log(2000))))
        r = rng.random()
        ang = float(rng.choice([0.0, 90.0, -90.0, 45.0])) if r < 0.3 else float(rng.uniform(-1, 1)) if r < 0.4 else float(rng.uniform(-90, 90))
        box = mini_box(((float(cx), float(cy)), (bw, bh), ang))
        path = [[int(x), int(y)] for x, y in box]
        poly = Polygon(box)
        if rng.random() < 0.7 and poly.length > 0:
            delta = poly.area * 1.5 / poly.length
        else:
            delta = float(rng.uniform(0.1, 50))
        emit(1, path, delta)

    for _ in range(2000 * scale):
        hi = int(rng.choice([8, 50, 3000]))
        pts = rng.integers(0, hi, (4, 2))
        r = rng.random()
        if r < 0.15:
            pts[2] = pts[1]
        elif r < 0.3:
            pts[1] = (pts[0] + pts[2]) // 2 if ((pts[0] + pts[2]) % 2 == 0).all() else pts[0] + (pts[2] - pts[0]) * 2
        elif r < 0.4:
            pts[3] = pts[0]
        r = rng.random()
        delta = 0.0 if r < 0.05 else float(rng.uniform(-20, 0)) if r < 0.35 else float(rng.uniform(0.05, 40))
        emit(2, pts.tolist(), delta)

    for _ in range(2000 * scale):
        n = int(rng.integers(5, 41))
        hi = int(rng.choice([12, 200, 2000]))
        pts = rng.integers(0, hi, (n, 2))
        if rng.random() < 0.5:  # star-shaped: simple but concave
            c = pts.mean(0)
            pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]), kind="stable")]
        r = rng.random()
        delta = float(rng.uniform(-30, 0)) if r < 0.3 else float(rng.uniform(0.1, 1.5)) if r < 0.45 else float(rng.uniform(0.1, 60))
        emit(3, pts.tolist(), delta)

    w.close()
    print("clipper cases", counts)


if __name__ == "__main__":
    main()
