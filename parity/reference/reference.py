"""The Python reference ocrblaze is measured against: RapidOCR 3.10 on ONNX Runtime 1.31.1 with the settings the
Rust engine reproduces, Pillow 13.0.0 decoding, OpenCV 4.10 resizing and encoding (versions: requirements.txt).

It answers the server's four page routes the way ocrblaze does, as Python values, so parity/e2e/compare.py
can put every HTTP answer of the Rust server next to it:
    ocr(body, ctype, rotate)            -> {"lines": [{"text", "box", "score"}], "width", "height", "model"}
    line(body, ctype, box)              -> {"text", "score", "model"}
    crops(body, ctype, boxes, redact)   -> [PNG bytes]
    rotate(body, ctype, degrees)        -> JPEG bytes
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

MODEL_ID = "pp-ocrv5-mobile-devanagari"
DET, REC = "PP-OCRv5_mobile_det", os.environ.get("REC") or "devanagari_PP-OCRv5_mobile_rec"
MAX_SIDE = 2000
MAX_PIXELS = 4_500_000
CROP_MAX_WIDTH, CROP_PAD_MIN, LINE_PAD = 640, 4, 0.25
ROTATED_JPEG_QUALITY = 92
TYPES = {"image/jpeg": ("JPEG", "MPO"), "image/png": ("PNG",), "image/webp": ("WEBP",)}
QUARTERS = {None: 0, 90: -1, 180: 2, 270: 1}  # degrees clockwise -> numpy.rot90's k


def engine(models, threads=2):
    from rapidocr import RapidOCR
    from rapidocr.inference_engine.onnxruntime.main import OrtInferSession

    # ONNX Runtime's memory pattern off (RapidOCR has no setting for it): the same readings, less memory.
    base = OrtInferSession._init_sess_opts

    def session_options(cfg):
        so = base(cfg)
        so.enable_mem_pattern = False
        return so

    OrtInferSession._init_sess_opts = staticmethod(session_options)
    return RapidOCR(params={
        "Global.use_cls": False, "Global.text_score": 0.0, "Global.max_side_len": 4000, "Global.min_side_len": 30,
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads, "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.model_path": os.path.join(models, DET + ".onnx"), "Det.limit_side_len": 64, "Det.limit_type": "min",
        "Det.mean": [0.485, 0.456, 0.406], "Det.std": [0.229, 0.224, 0.225],
        "Det.box_thresh": 0.6, "Det.unclip_ratio": 1.5, "Det.thresh": 0.3, "Det.use_dilation": False,
        "Rec.model_path": os.path.join(models, REC + ".onnx"),
        "Rec.rec_keys_path": os.path.join(models, REC + ".keys.txt"),
    })


class OcrError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status, self.code = status, code


def decode(body, ctype, quarter=0, max_side=MAX_SIDE):
    """Pillow decode with EXIF orientation applied, as BGR; the long side capped at max_side (INTER_AREA); turned.
    Refusals as the server answers them: 415 type_mismatch, 400 bad_dimensions, 400 bad_image."""
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(BytesIO(body)) as im:  # lazy: reads the header only
            if im.format not in TYPES[ctype]:
                raise OcrError(415, "type_mismatch")
            w, h = im.size
            if w < 16 or h < 16 or w * h > MAX_PIXELS:
                raise OcrError(400, "bad_dimensions")
            bgr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1]
    except OcrError:
        raise
    except Image.DecompressionBombError:
        raise OcrError(400, "bad_dimensions")
    except Exception:  # truncated or corrupt images
        raise OcrError(400, "bad_image")
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        f = max_side / max(h, w)
        bgr = cv2.resize(bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    if quarter:
        bgr = np.rot90(bgr, quarter)
    return np.ascontiguousarray(bgr)


def clip(img, box, pad):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


class Reference:
    def __init__(self, models, threads=2):
        self.engine = engine(models, threads)

    def ocr(self, body, ctype, rotate=None):
        img = decode(body, ctype, QUARTERS[rotate])
        r = self.engine(img)
        lines = [] if r.boxes is None else [
            {"text": t, "box": [[round(float(x), 1), round(float(y), 1)] for x, y in p], "score": round(float(s), 4)}
            for t, s, p in zip(r.txts, r.scores, r.boxes)]
        return {"lines": lines, "width": img.shape[1], "height": img.shape[0], "model": MODEL_ID}

    def line(self, body, ctype, box):
        from rapidocr.ch_ppocr_rec import TextRecInput

        img = decode(body, ctype)
        x0, y0, x1, y1 = clip(img, box, max(CROP_PAD_MIN, round((box[3] - box[1]) * LINE_PAD)))
        r = self.engine.text_rec(TextRecInput(img=img[y0:y1, x0:x1].copy()))
        text, score = (r.txts[0], round(float(r.scores[0]), 4)) if len(r.txts) else ("", 0.0)
        return {"text": text, "score": score, "model": MODEL_ID}

    def crops(self, body, ctype, boxes, redact):
        img = decode(body, ctype)
        out = []
        for box in boxes:
            x0, y0, x1, y1 = clip(img, box, max(CROP_PAD_MIN, (box[3] - box[1]) // 8))
            c = img[y0:y1, x0:x1].copy()
            for rx0, ry0, rx1, ry1 in redact:
                ax0, ay0, ax1, ay1 = max(rx0, x0) - x0, max(ry0, y0) - y0, min(rx1, x1) - x0, min(ry1, y1) - y0
                if ax1 > ax0 and ay1 > ay0:
                    c[ay0:ay1, ax0:ax1] = 0
            if c.shape[1] > CROP_MAX_WIDTH:
                f = CROP_MAX_WIDTH / c.shape[1]
                c = cv2.resize(c, (CROP_MAX_WIDTH, max(1, int(c.shape[0] * f))), interpolation=cv2.INTER_AREA)
            out.append(cv2.imencode(".png", c)[1].tobytes())
        return out

    def rotate(self, body, ctype, degrees):
        return cv2.imencode(".jpg", decode(body, ctype, QUARTERS[degrees]), [cv2.IMWRITE_JPEG_QUALITY, ROTATED_JPEG_QUALITY])[1].tobytes()
