# Generates cv2 ground truth for the cvimg parity tests. Runs inside the reference image:
#   docker run --rm --network none -v <dir>:/w ocrblaze-reference python -I /w/gen.py /w/data [scale] [seed]
# Every file is a little-endian stream; see tests/parity.rs for the readers.
import struct, sys, os, copy
import numpy as np, cv2
from rapidocr.utils.process_img import get_rotate_crop_image

out = sys.argv[1]
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 20261205)
N = lambda n: max(1, int(n * scale))


def img(w, h, c, kind=None):
    kind = kind if kind is not None else rng.integers(0, 4)
    shp = (h, w) if c == 1 else (h, w, c)
    if kind == 0:  # white noise: most sensitive to weight/rounding differences
        return rng.integers(0, 256, shp, dtype=np.uint8)
    if kind == 1:  # extremes only: stresses saturation and rounding ties
        return (rng.integers(0, 2, shp, dtype=np.uint8) * 255).astype(np.uint8)
    if kind == 2:  # smooth
        a = rng.integers(0, 256, shp, dtype=np.uint8)
        k = int(rng.integers(1, 6)) * 2 + 1
        return cv2.GaussianBlur(a, (k, k), 0)
    a = np.full(shp, 235, np.uint8)  # text-like page
    for _ in range(int(rng.integers(1, 12))):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.putText(a, "AB12 xy", (x, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.3, 2.5)),
                    int(rng.integers(0, 120)), int(rng.integers(1, 4)))
    noise = rng.integers(-12, 13, shp)
    return np.clip(a.astype(int) + noise, 0, 255).astype(np.uint8)


def wimg(f, a):
    h, w = a.shape[:2]
    c = 1 if a.ndim == 2 else a.shape[2]
    f.write(struct.pack("<3I", w, h, c))
    f.write(np.ascontiguousarray(a).tobytes())


def logu(lo, hi):
    return int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))


def resize_cases(area):
    cases = []
    for _ in range(N(2500)):  # random sizes, both directions
        cases.append((logu(1, 300), logu(1, 300), logu(1, 400), logu(1, 400)))
    for _ in range(N(400)):  # downscale only
        sw, sh = logu(2, 400), logu(2, 400)
        cases.append((sw, sh, int(rng.integers(1, sw + 1)), int(rng.integers(1, sh + 1))))
    for k in (2, 3, 4, 5, 7):  # exact integer factors
        for _ in range(N(60)):
            dw, dh = logu(1, 150), logu(1, 150)
            ky = k if rng.random() < 0.7 else int(rng.integers(2, 6))
            cases.append((dw * k, dh * ky, dw, dh))
    for _ in range(N(100)):  # exact 2x upscale, and same size
        sw, sh = logu(1, 150), logu(1, 150)
        cases.append((sw, sh, sw * 2, sh * 2))
        cases.append((sw, sh, sw, sh))
    for a in range(1, 4):  # tiny
        for b in range(1, 4):
            for d in (1, 2, 3, 5, 8, 16):
                cases.append((a, b, d, int(rng.integers(1, 9))))
                cases.append((d, int(rng.integers(1, 9)), a, b))
    for _ in range(N(60)):  # extreme aspect ratios
        cases.append((1, logu(50, 3000), logu(1, 20), logu(10, 400)))
        cases.append((logu(50, 3000), 1, logu(10, 400), logu(1, 20)))
    for sw, sh, lims in ((2000, 1400, (736, 2000)), (1654, 2339, (960, 1280))):  # page -> detector input
        for lim in lims:
            r = lim / max(sw, sh)
            cases.append((sw, sh, max(32, int(round(sw * r / 32)) * 32), max(32, int(round(sh * r / 32)) * 32)))
    for _ in range(N(100)):  # recogniser crops -> height 48
        h = logu(8, 120)
        w = int(min(3000 * h / 48, logu(8, 4000)))
        w = max(w, 1)
        cases.append((w, h, max(1, min(3200, int(np.ceil(48 * w / h)))), 48))
    return cases


def gen_resize(name, interp, chans):
    with open(f"{out}/{name}.bin", "wb") as f:
        for sw, sh, dw, dh in resize_cases(interp == cv2.INTER_AREA):
            for c in chans[:1] if sw * sh > 1e6 else chans:
                s = img(sw, sh, c)
                d = cv2.resize(s, (dw, dh), interpolation=interp)
                wimg(f, s)
                wimg(f, d)


def quad(w, h):
    k = rng.integers(0, 5)
    if k == 0:  # random quad in a window that may stick out of the image
        sz = logu(3, 300)
        return rng.uniform(-0.2, 1.0, 2) * [w, h] + rng.uniform(0, sz, (4, 2))
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    bw, bh = logu(2, max(3, w)), logu(2, max(3, min(h, 200)))
    if rng.random() < 0.3:
        bw, bh = bh, bw  # vertical text -> rot90 path
    ang = 0.0 if k == 1 else rng.normal(0, 0.15) if k == 2 else rng.uniform(-np.pi, np.pi)
    p = np.array([[-bw / 2, -bh / 2], [bw / 2, -bh / 2], [bw / 2, bh / 2], [-bw / 2, bh / 2]])
    if k == 4:  # skew / perspective
        p += rng.normal(0, 0.15 * min(bw, bh) + 0.5, (4, 2))
    c, s = np.cos(ang), np.sin(ang)
    p = p @ np.array([[c, s], [-s, c]]) + [cx, cy]
    if rng.random() < 0.3:
        p = np.round(p * 2) / 2  # det boxes are often (half-)integral
    return p


def gen_persp():
    with open(f"{out}/persp.bin", "wb") as f:
        def put(s, d):
            s, d = s.astype(np.float32), d.astype(np.float32)
            m = cv2.getPerspectiveTransform(s, d)
            f.write(s.tobytes() + d.tobytes() + m.astype("<f8").tobytes())
        for _ in range(N(4000)):
            s = quad(2000, 2000)
            w, h = int(rng.integers(1, 2000)), int(rng.integers(1, 200))
            put(s, np.array([[0, 0], [w, 0], [w, h], [0, h]]))
            put(rng.uniform(-1000, 3000, (4, 2)), rng.uniform(-1000, 3000, (4, 2)))
        for _ in range(N(500)):  # near-degenerate / degenerate
            s = rng.uniform(0, 500, (4, 2))
            s[3] = s[2] + rng.normal(0, 1e-3, 2) * (rng.random() < 0.5)
            put(s, rng.uniform(0, 500, (4, 2)))
            t = rng.uniform(0, 1)
            s[2] = s[0] * t + s[1] * (1 - t)  # collinear
            put(s, quad(500, 500))


def gen_warp():
    with open(f"{out}/warp.bin", "wb") as f:
        for i in range(N(2500)):
            sw, sh = logu(1, 400), logu(1, 400)
            c = 3 if rng.random() < 0.8 else 1
            s = img(sw, sh, c)
            dw, dh = logu(1, 300), logu(1, 120)
            src = quad(sw, sh).astype(np.float32)
            dst = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
            if rng.random() < 0.2:
                dst = (dst + rng.normal(0, 3, (4, 2))).astype(np.float32)
            m = cv2.getPerspectiveTransform(src, dst)
            if rng.random() < 0.1:
                m = m + rng.normal(0, 1e-4, (3, 3))
            d = cv2.warpPerspective(s, m, (dw, dh), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
            wimg(f, s)
            f.write(np.asarray(m, "<f8").tobytes())
            wimg(f, d)


def gen_crop():
    imgs = [img(w, h, 3, k) for (w, h, k) in
            [(2000, 1400, 3), (1400, 2000, 0), (960, 736, 2), (640, 480, 1), (37, 23, 0), (3, 2, 0), (1, 1, 0)]]
    with open(f"{out}/crop.bin", "wb") as f:
        f.write(struct.pack("<I", len(imgs)))
        for a in imgs:
            wimg(f, a)
        for i in range(N(3000)):
            k = i % len(imgs) if i < 50 else int(rng.choice([0, 0, 1, 2, 3, 4]))
            a = imgs[k]
            h, w = a.shape[:2]
            p = quad(w, h)
            if i % 7 == 0:  # side lengths near integers (int() truncation edge)
                L = float(rng.integers(1, 60)) + rng.choice([0, 1e-5, -1e-5, 1e-6, -1e-6])
                ang = rng.uniform(0, 2 * np.pi)
                c, s = np.cos(ang), np.sin(ang)
                hh = float(rng.integers(2, 40))
                o = rng.uniform(0, [w, h])
                p = o + np.array([[0, 0], [L * c, L * s], [L * c - hh * s, L * s + hh * c], [-hh * s, hh * c]])
            if i % 11 == 0:  # near-degenerate
                p[2] = p[1] + rng.normal(0, 0.3, 2)
            p = p.astype(np.float32)
            try:
                d = get_rotate_crop_image(a, copy.deepcopy(p))
            except cv2.error:
                continue
            f.write(struct.pack("<I", k) + p.tobytes())
            wimg(f, np.ascontiguousarray(d))


gen_persp()
gen_resize("resize_linear", cv2.INTER_LINEAR, (3, 1))
gen_resize("resize_area", cv2.INTER_AREA, (3, 1))
gen_warp()
gen_crop()
print("ok", {n: os.path.getsize(f"{out}/{n}") for n in sorted(os.listdir(out))})
