# Reads the Rust encoders' output (out/rs/, written by tests/parity.rs) back with the reference image's cv2:
#   docker run --rm --network none -v <dir>:/w ocrblaze-reference python -I /w/check_rs.py /w/out
import os, sys
import numpy as np, cv2

out, bad = sys.argv[1], 0
for line in open(os.path.join(out, "enc.tsv")):
    name, w, h = line.split()
    a = np.fromfile(os.path.join(out, "enc", name + ".bgr"), np.uint8).reshape(int(h), int(w), 3)
    rs = {e: open(os.path.join(out, "rs", name + e), "rb").read() for e in (".png", ".jpg")}
    cv = {e: open(os.path.join(out, "enc", name + ".cv" + e), "rb").read() for e in (".png", ".jpg")}
    png = cv2.imdecode(np.frombuffer(rs[".png"], np.uint8), cv2.IMREAD_UNCHANGED)
    jpg = cv2.imdecode(np.frombuffer(rs[".jpg"], np.uint8), cv2.IMREAD_UNCHANGED)
    ok_png = png is not None and png.shape == a.shape and np.array_equal(png, a)
    ok_jpg = rs[".jpg"] == cv[".jpg"] and np.array_equal(jpg, cv2.imdecode(np.frombuffer(cv[".jpg"], np.uint8), cv2.IMREAD_UNCHANGED))
    bad += not (ok_png and ok_jpg)
    print(f"{name:>15}: png pixels {'same' if ok_png else 'DIFFER'} ({len(rs['.png'])} B vs cv2 {len(cv['.png'])} B), "
          f"jpeg {'same bytes' if ok_jpg else 'DIFFER'} ({len(rs['.jpg'])} B)")
sys.exit(1 if bad else 0)
