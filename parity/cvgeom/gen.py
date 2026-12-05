"""Ground truth for src/lib.rs, run inside the reference image (see run.sh).

Writes data/units.bin (per-piece cases) and data/synth.bin (synthetic probability maps through the reference
DBPostProcess + TextDetector.sorted_boxes). Optional args: seed scale.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rapidocr.ch_ppocr_det.main import TextDetector  # noqa: E402
from rapidocr.ch_ppocr_det.utils import DBPostProcess  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from binio import W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
POST = DBPostProcess(thresh=0.3, box_thresh=0.6, max_candidates=1000, unclip_ratio=1.5, score_mode="fast",
                     use_dilation=False)


def production(pred, dest_w, dest_h):
    """TextDetector.__call__ after the session: postprocess, then sorted_boxes."""
    boxes, _ = POST(pred[None, None], (dest_h, dest_w))
    if len(boxes) < 1:
        return np.zeros((0, 4, 2), np.float32)
    return TextDetector.sorted_boxes(boxes)


def write_contours(w, cs):
    w.u32(len(cs))
    for c in cs:
        w.i32s(c.reshape(-1))


def rand_pts(rng):
    r = rng.random()
    n = int(rng.integers(1, 60))
    if r < 0.4:  # contour-like: points on a rotated rectangle's outline
        cx, cy = rng.uniform(0, 3000, 2)
        bw, bh = np.exp(rng.uniform(0, np.log(1500), 2))
        if rng.random() < 0.3:
            bh = rng.uniform(0, 4)
        ang = float(rng.choice([0, 90, 45, -45])) if rng.random() < 0.3 else float(rng.uniform(-90, 90))
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        t = rng.random((n, 1))
        k = rng.integers(0, 4, n)
        pts = box[k] * (1 - t) + box[(k + 1) % 4] * t
        return np.round(pts).astype(np.int32)
    if r < 0.5:  # collinear / duplicates
        p0 = rng.integers(0, 500, 2)
        d = rng.integers(-5, 6, 2)
        pts = p0 + d * rng.integers(0, 30, (n, 1))
        return pts.astype(np.int32)
    hi = int(rng.choice([4, 20, 300, 4000]))
    return rng.integers(0, hi, (n, 2)).astype(np.int32)


def units(rng, scale):
    w = W(os.path.join(OUT, "units.bin"))
    # 1: minAreaRect / boxPoints / get_mini_boxes on int points (also as int64, as unclip's output is)
    w.u32(4000 * scale)
    for _ in range(4000 * scale):
        pts = rand_pts(rng).reshape(-1, 1, 2)
        as64 = rng.random() < 0.3
        src = pts.astype(np.int64) if as64 else pts
        hull = cv2.convexHull(pts)
        rect = cv2.minAreaRect(src)
        bp = cv2.boxPoints(rect)
        mb, ss = POST.get_mini_boxes(src)
        w.i32s(pts.reshape(-1))
        w.i32s(hull.reshape(-1))
        w.f32s(np.array([*rect[0], *rect[1], rect[2]], np.float32))
        w.f32s(bp)
        w.f32s(mb)
        w.f64(ss)
    # 2: fillPoly of int quads (inside and crossing the borders)
    w.u32(3000 * scale)
    for _ in range(3000 * scale):
        mw, mh = (int(v) for v in rng.integers(1, 70, 2))
        n = 4 if rng.random() < 0.85 else int(rng.integers(1, 9))
        pts = np.stack([rng.integers(-8, mw + 8, n), rng.integers(-8, mh + 8, n)], 1).astype(np.int32)
        if rng.random() < 0.4:
            pts = np.clip(pts, 0, [mw - 1, mh - 1]).astype(np.int32)
        m = np.zeros((mh, mw), np.uint8)
        cv2.fillPoly(m, pts.reshape(1, -1, 2), 1)
        w.u32(mw), w.u32(mh), w.i32s(pts.reshape(-1)), w.u8s(m)
    # 3: box_score_fast on random maps and float quads
    w.u32(3000 * scale)
    for _ in range(3000 * scale):
        pw, ph = (int(v) for v in rng.integers(2, 80, 2))
        pred = rng.random((ph, pw), dtype=np.float32)
        rect = ((float(rng.uniform(-5, pw + 5)), float(rng.uniform(-5, ph + 5))),
                (float(rng.uniform(0, pw)), float(rng.uniform(0, ph))), float(rng.uniform(-90, 90)))
        box = np.array(cv2.boxPoints(rect), np.float32)
        s = POST.box_score_fast(pred, box)
        w.u32(pw), w.u32(ph), w.f32s(pred), w.f32s(box), w.f64(s)
    # 4: shapely area/length + unclip of get_mini_boxes outputs (float32 boxes)
    w.u32(4000 * scale)
    for _ in range(4000 * scale):
        rect = ((float(rng.uniform(-10, 3000)), float(rng.uniform(-10, 3000))),
                tuple(float(v) for v in np.exp(rng.uniform(np.log(3), np.log(1500), 2))),
                float(rng.choice([0, 90, -90])) if rng.random() < 0.3 else float(rng.uniform(-90, 90)))
        pts = sorted(list(cv2.boxPoints(rect)), key=lambda x: x[0])
        i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
        i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
        box = np.array([pts[i1], pts[i2], pts[i3], pts[i4]])
        poly = Polygon(box)
        w.f32s(box), w.f64(poly.area), w.f64(poly.length), w.i64s(POST.unclip(box).reshape(-1))
    # 5: findContours on small random bitmaps
    w.u32(4000 * scale)
    for _ in range(4000 * scale):
        bw_, bh_ = (int(v) for v in rng.integers(1, 40, 2))
        r = rng.random()
        if r < 0.5:
            bm = rng.random((bh_, bw_)) < rng.uniform(0.05, 0.95)
        else:  # blobby
            bm = cv2.GaussianBlur(rng.random((bh_, bw_)).astype(np.float32), (0, 0), float(rng.uniform(0.5, 3))) > 0.5
        cs, _ = cv2.findContours((bm * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        w.u32(bw_), w.u32(bh_), w.u8s(bm.astype(np.uint8))
        write_contours(w, cs)
    w.close()


def synth_map(rng, pw, ph):
    pred = (rng.random((ph, pw), dtype=np.float32) * np.float32(rng.uniform(0, 0.35))).astype(np.float32)
    for _ in range(int(rng.integers(0, 40 if pw * ph > 200000 else 12))):
        kind = rng.random()
        level = np.float32(rng.choice([rng.uniform(0.25, 1.0), rng.uniform(0.58, 0.62), rng.uniform(0.29, 0.31)]))
        layer = np.zeros((ph, pw), np.float32)
        cx, cy = rng.uniform(-10, pw + 10), rng.uniform(-10, ph + 10)
        if kind < 0.5:
            sw = float(np.exp(rng.uniform(np.log(2), np.log(max(3, pw)))))
            sh = float(np.exp(rng.uniform(np.log(1), np.log(max(2, ph / 3)))))
            ang = float(rng.uniform(-90, 90)) if rng.random() < 0.5 else float(rng.uniform(-3, 3))
            box = cv2.boxPoints(((cx, cy), (sw, sh), ang))
            cv2.fillPoly(layer, [np.round(box).astype(np.int32)], float(level))
            if rng.random() < 0.25:  # hole
                hb = cv2.boxPoints(((cx, cy), (sw * 0.4, sh * 0.4), ang))
                cv2.fillPoly(layer, [np.round(hb).astype(np.int32)], 0.0)
        elif kind < 0.8:
            ax = (int(rng.integers(1, max(2, pw // 4))), int(rng.integers(1, max(2, ph // 4))))
            cv2.ellipse(layer, (int(cx), int(cy)), ax, float(rng.uniform(0, 180)), 0, 360, float(level), -1)
        else:  # blob field
            b = cv2.GaussianBlur(rng.random((ph, pw)).astype(np.float32), (0, 0), float(rng.uniform(1, 6)))
            layer = np.where(b > np.float32(rng.uniform(0.5, 0.56)), level, np.float32(0)).astype(np.float32)
        noise = (rng.random((ph, pw), dtype=np.float32) - np.float32(0.5)) * np.float32(rng.uniform(0, 0.3))
        layer = np.where(layer > 0, layer + noise, 0).astype(np.float32)
        pred = np.maximum(pred, layer)
    if rng.random() < 0.05:  # speckle field: many tiny contours (exercises the 1000 cap)
        pred = np.where(rng.random((ph, pw)) < 0.3, np.float32(0.9), pred).astype(np.float32)
    return np.clip(pred, 0, 1).astype(np.float32)


def synth(rng, scale):
    w = W(os.path.join(OUT, "synth.bin"))
    sizes = [(2016, 1408), (1408, 2016), (1600, 1216), (960, 1280)]
    n = 2500 * scale
    w.u32(n + len(sizes))
    for i in range(n + len(sizes)):
        if i < len(sizes):
            pw, ph = sizes[i]
        else:
            pw, ph = (int(v) for v in rng.integers(4, 260, 2))
        pred = synth_map(rng, pw, ph)
        r = rng.random()
        if r < 0.3:
            dw, dh = pw, ph
        else:
            f = rng.uniform(0.3, 3.0)
            dw, dh = max(1, int(pw * f * rng.uniform(0.9, 1.1))), max(1, int(ph * f * rng.uniform(0.9, 1.1)))
        cs, _ = cv2.findContours(((pred > 0.3) * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = production(pred, dw, dh)
        w.u32(pw), w.u32(ph), w.u32(dw), w.u32(dh), w.f32s(pred)
        w.u32(len(cs))
        w.f32s(np.asarray(boxes, np.float32).reshape(-1))
    w.close()


def main():
    seed, scale = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (20261205, 1)
    rng = np.random.default_rng(seed)
    units(rng, scale)
    synth(rng, scale)
    print("gen done")


if __name__ == "__main__":
    main()
