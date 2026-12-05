"""Real detector outputs: synthetic document pages (random words, no real data) through the reference detector,
built with the reference settings (parity/reference/reference.py). Writes data/real.bin in synth.bin's layout. Optional args: seed pages."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from rapidocr import RapidOCR  # noqa: E402

from binio import W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
M = "/models/"  # parity/run.sh mounts MODELS_DIR here
ALPHA = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:-/()#%"


def engine():
    return RapidOCR(params={
        "Global.use_cls": False, "Global.text_score": 0.0, "Global.max_side_len": 4000, "Global.min_side_len": 30,
        "Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.model_path": M + "PP-OCRv5_mobile_det.onnx", "Det.limit_side_len": 64, "Det.limit_type": "min",
        "Det.mean": [0.485, 0.456, 0.406], "Det.std": [0.229, 0.224, 0.225],
        "Det.box_thresh": 0.6, "Det.unclip_ratio": 1.5, "Det.thresh": 0.3, "Det.use_dilation": False,
        "Rec.model_path": M + "devanagari_PP-OCRv5_mobile_rec.onnx",
        "Rec.rec_keys_path": M + "devanagari_PP-OCRv5_mobile_rec.keys.txt",
    })


def word(rng):
    return "".join(rng.choice(list(ALPHA), int(rng.integers(1, 12))))


def page(rng, pw, ph):
    bg = int(rng.integers(180, 256))
    im = Image.new("L", (pw, ph), bg)
    d = ImageDraw.Draw(im)
    y = int(rng.integers(0, 40))
    while y < ph:
        size = int(rng.choice([9, 11, 13, 16, 20, 26, 34, 48, 64]))
        f = ImageFont.load_default(size=size)
        x = int(rng.integers(-20, max(1, pw // 3)))
        ink = int(rng.integers(0, max(1, bg - 60)))
        for _ in range(int(rng.integers(1, 14))):
            t = " ".join(word(rng) for _ in range(int(rng.integers(1, 4))))
            d.text((x, y), t, fill=ink, font=f, stroke_width=int(rng.random() < 0.15))
            x += int(d.textlength(t, font=f)) + int(rng.integers(size // 2, size * 4))
            if x > pw:
                break
        if rng.random() < 0.1:  # table rule
            d.line([(0, y + size + 4), (pw, y + size + 4)], fill=ink, width=int(rng.integers(1, 3)))
        y += int(size * rng.uniform(1.1, 2.5))
    if rng.random() < 0.15:  # inverted block
        x0, y0 = int(rng.integers(0, pw // 2)), int(rng.integers(0, ph // 2))
        d.rectangle([x0, y0, x0 + pw // 3, y0 + 60], fill=20)
        d.text((x0 + 8, y0 + 12), word(rng) + " " + word(rng), fill=235, font=ImageFont.load_default(size=28))
    if rng.random() < 0.5:
        im = im.rotate(float(rng.uniform(-6, 6)), resample=Image.BILINEAR, expand=rng.random() < 0.5, fillcolor=bg)
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.5))))
    a = np.asarray(im).astype(np.float32)
    a += rng.normal(0, rng.uniform(0, 12), a.shape).astype(np.float32)
    g = np.clip(a, 0, 255).astype(np.uint8)
    tint = rng.uniform(0.85, 1.0, 3)
    return np.clip(g[:, :, None] * tint[None, None, :], 0, 255).astype(np.uint8)  # BGR


class Capture:
    def __init__(self, post):
        self.post, self.last = post, None

    def __call__(self, preds, shape):
        self.last = (np.array(preds[0, 0], np.float32), shape)
        return self.post(preds, shape)


def main():
    seed, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (20261205, 48)
    rng = np.random.default_rng(seed)
    eng = engine()
    eng(np.full((64, 64, 3), 255, np.uint8))  # builds text_det lazily
    det = eng.text_det
    cap = Capture(det.postprocess_op)
    det.postprocess_op = cap
    sizes = [(1408, 2016), (2016, 1408), (1240, 1754)] + [None] * n
    w = W(os.path.join(OUT, "real.bin"))
    w.u32(len(sizes))
    total = 0
    for s in sizes:
        pw, ph = s if s else (int(rng.integers(120, 1300)), int(rng.integers(90, 1500)))
        img = page(rng, pw, ph)
        out = det(img)
        pred, (oh, ow) = cap.last
        boxes = np.zeros((0, 4, 2), np.float32) if out.boxes is None else np.asarray(out.boxes, np.float32)
        cs, _ = cv2.findContours(((pred > 0.3) * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        w.u32(pred.shape[1]), w.u32(pred.shape[0]), w.u32(ow), w.u32(oh), w.f32s(pred)
        w.u32(len(cs))
        w.f32s(boxes.reshape(-1))
        total += len(boxes)
    w.close()
    print("real pages", len(sizes), "boxes", total)


if __name__ == "__main__":
    main()
