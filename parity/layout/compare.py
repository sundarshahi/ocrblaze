"""Layout parity: the server's /ocr?layout=1 against the Python reference, page by page, from the same OCR lines.

The reference is what ocrblaze's layout feature ports (src/layout.rs):
  regions  Docling Heron in ONNX at 512 x 512 as the measurement scripts ran it: Pillow's bilinear resize, sigmoid,
           the 300 best (query, class) pairs, kept from 0.5 (transformers' RTDetrImageProcessor post-processing)
  blocks   each line in the smallest region holding its centre, else a block of its own
  tables   rapid-table 3.0.2 itself: PPTableStructurer (SLANet_plus) and TableMatch on each table crop
The lines are the server's own, so only the layout steps are compared. Expected: the same number of regions on each
page, boxes within 1 px and scores within 1e-3; the same lines in each block; the same tables, cell by cell (row,
column, spans, box within 1 px, text) and the same HTML.

Usage: OCRBLAZE_CHECK_TOKEN=... python -I compare.py URL LAYOUT_DIR OUT_DIR PAGE.png...
  URL         a server with OCRBLAZE_LAYOUT_DIR=LAYOUT_DIR (and limits that take the pages whole)
  OCRBLAZE_THREADS  the server's thread count (default 2): ONNX Runtime splits its sums by thread, so another count
              moves scores and cell boxes in the last bits, enough to flip a near-tie cell match
  OUT_DIR     each page's answer (<page>.rust.json) and the reference's (<page>.ref.json), for parity/layout/score.py
Needs onnxruntime (the server's version), Pillow, numpy, opencv-python 4.10 (5.x resizes differently) and
rapid-table (3.0.2). Exit status 1 on any difference.
"""
import html as htmlmod
import json
import os
import pathlib
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image
from rapid_table import ModelType, RapidTable, RapidTableInput
from rapid_table.utils import format_ocr_results

LABELS = ['caption', 'footnote', 'formula', 'list_item', 'page_footer', 'page_header', 'picture', 'section_header',
          'table', 'text', 'title', 'document_index', 'code', 'checkbox_selected', 'checkbox_unselected', 'form',
          'key_value_region']
MAX_TABLES = int(os.environ.get("MAX_TABLES", "8"))


def rust(url, png):
    req = urllib.request.Request(url + "/ocr?layout=1", data=png.read_bytes(), method="POST")
    req.add_header("Content-Type", "image/png")
    req.add_header("Authorization", "Bearer " + os.environ["OCRBLAZE_CHECK_TOKEN"])
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def regions(heron, rgb):
    h, w = rgb.shape[:2]
    x = np.asarray(Image.fromarray(rgb).resize((512, 512), Image.BILINEAR), np.float32) / 255.0
    logits, boxes = heron.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})
    p = 1 / (1 + np.exp(-logits[0]))
    nq, nc = p.shape
    out = []
    for i in np.argsort(-p.ravel(), kind="stable")[:nq]:
        sc = float(p.ravel()[i])
        if sc < 0.5:
            break
        cx, cy, bw, bh = boxes[0][i // nc]
        out.append((LABELS[i % nc], sc, [float((cx - bw / 2) * w), float((cy - bh / 2) * h),
                                         float((cx + bw / 2) * w), float((cy + bh / 2) * h)]))
    return out


def extent(line):
    q = np.array(line["box"])
    return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], q[:, 0].mean(), q[:, 1].mean()


def blocks(lines, dets, h):
    held = [[] for _ in dets]
    out = [[lab, b, sc] for lab, sc, b in dets]
    loose = []
    for i, l in enumerate(lines):
        b, cx, cy = extent(l)
        hosts = [k for k, (_, _, r) in enumerate(dets) if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]]
        if hosts:
            held[min(hosts, key=lambda k: (dets[k][2][2] - dets[k][2][0]) * (dets[k][2][3] - dets[k][2][1]))].append(i)
        else:
            loose.append(["text", b, None, [i]])
    items = [o + [sorted(ls, key=lambda i: (round(extent(lines[i])[0][1] / h * 200), extent(lines[i])[0][0]))]
             for o, ls in zip(out, held)] + loose
    items.sort(key=lambda it: (it[1][1], it[1][0]))
    return items


def tables(table, bgr, lines, dets):
    H, W = bgr.shape[:2]
    out = []
    for lab, sc, b in dets:
        if lab != "table" or len(out) == MAX_TABLES:
            continue
        x1, y1 = max(0, int(b[0]) - 4), max(0, int(b[1]) - 4)
        x2, y2 = min(W, int(b[2]) + 4), min(H, int(b[3]) + 4)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        inside = []
        for l in lines:
            _, cx, cy = extent(l)
            if x1 - 2 <= cx <= x2 + 2 and y1 - 2 <= cy <= y2 + 2:
                inside.append((np.array(l["box"]) - [x1, y1], l["text"], l["score"]))
        if not inside:
            continue
        crop = bgr[y1:y2, x1:x2].copy()
        structs, cells = table.table_structure([crop])
        if len(cells[0]) == 0:
            continue
        logic = table.table_matcher.decode_logic_points(structs)[0]
        boxes = np.array([q for q, _, _ in inside], np.float32)
        dt, rec = format_ocr_results((boxes, tuple(t for _, t, _ in inside), tuple(s for _, _, s in inside)),
                                     *crop.shape[:2])
        html = table.table_matcher(structs, cells, [dt], [rec])[0]
        cb = [[float(c[0::2].min()) + x1, float(c[1::2].min()) + y1, float(c[0::2].max()) + x1,
               float(c[1::2].max()) + y1] for c in cells[0]]
        out.append({"det": b, "html": html, "logic": logic.tolist(), "cells": cb})
    out.sort(key=lambda t: (t["det"][1], t["det"][0]))
    return out


def fit(b, w, h):
    return [round(min(max(v, 0.0), w if k % 2 == 0 else h), 1) for k, v in enumerate(b)]


def near(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def main():
    url, layout, out = sys.argv[1].rstrip("/"), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    # ONNX Runtime's sums depend on how the work is split: run with the server's thread count
    threads = int(os.environ.get("OCRBLAZE_THREADS", "2"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    heron = ort.InferenceSession(str(layout / "layout.onnx"), so, providers=["CPUExecutionProvider"])
    table = RapidTable(RapidTableInput(model_type=ModelType.SLANETPLUS, model_dir_or_path=str(layout / "table.onnx"),
                                       use_ocr=False, engine_cfg={"intra_op_num_threads": threads}))
    out.mkdir(parents=True, exist_ok=True)
    tot = {"pages": 0, "regions": 0, "regions_ok": 0, "count_bad_pages": 0, "blocks_bad_pages": 0, "tables": 0,
           "tables_ok": 0, "table_count_bad_pages": 0, "max_box_px": 0.0, "max_score": 0.0, "max_cell_px": 0.0}
    bad = []
    for png in map(pathlib.Path, sys.argv[4:]):
        got = rust(url, png)
        rgb = np.asarray(Image.open(png).convert("RGB"))
        bgr = rgb[:, :, ::-1]
        H, W = rgb.shape[:2]
        lines = got["lines"]
        dets = regions(heron, rgb)
        ref_blocks = blocks(lines, dets, H)
        ref_tables = tables(table, bgr, lines, dets)
        (out / (png.stem + ".rust.json")).write_text(json.dumps(got))
        (out / (png.stem + ".ref.json")).write_text(json.dumps({"dets": dets, "tables": [t["html"] for t in ref_tables],
                                                                "shape": [H, W]}))
        tot["pages"] += 1
        why = []
        # regions: the server's blocks that have a score, matched to the reference's by class and box
        mine = [b for b in got["blocks"] if b["score"] is not None]
        tot["regions"] += len(dets)
        if len(mine) != len(dets):
            tot["count_bad_pages"] += 1
            why.append(f"regions {len(mine)} vs {len(dets)}")
        free = list(range(len(mine)))
        for lab, sc, b in dets:
            fb = fit(b, W, H)
            k = min(free, key=lambda k: max(abs(x - y) for x, y in zip(mine[k]["box"], fb)) + (mine[k]["type"] != lab) * 1e9,
                    default=None)
            if k is None:
                continue
            free.remove(k)
            d = max(abs(x - y) for x, y in zip(mine[k]["box"], fb))
            tot["max_box_px"] = max(tot["max_box_px"], d)
            tot["max_score"] = max(tot["max_score"], abs(mine[k]["score"] - sc))
            if mine[k]["type"] == lab and d <= 1.0 and abs(mine[k]["score"] - sc) <= 1e-3:
                tot["regions_ok"] += 1
            else:
                why.append(f"region {lab} {sc:.4f} {fb} vs {mine[k]['type']} {mine[k]['score']} {mine[k]['box']}")
        # blocks: the same lines grouped the same way, in the same order
        want = [(t, ls) for t, _, _, ls in ref_blocks]
        have = [(b["type"], b["lines"]) for b in got["blocks"]]
        if sorted(map(str, want)) != sorted(map(str, have)) or [ls for _, ls in want if ls] != [ls for _, ls in have if ls]:
            tot["blocks_bad_pages"] += 1
            why.append("blocks differ")
        # tables
        tot["tables"] += len(ref_tables)
        if len(got["tables"]) != len(ref_tables):
            tot["table_count_bad_pages"] += 1
            why.append(f"tables {len(got['tables'])} vs {len(ref_tables)}")
        for t, r in zip(got["tables"], ref_tables):
            ref_html = r["html"].replace("<html><body>", "").replace("</body></html>", "")
            logic = [[c["row"], c["row"] + c["rowspan"] - 1, c["col"], c["col"] + c["colspan"] - 1] for c in t["cells"]]
            dcell = max([max(abs(x - y) for x, y in zip(c["box"], fit(b, W, H))) for c, b in zip(t["cells"], r["cells"])
                         if c["box"] is not None] or [0.0])
            tot["max_cell_px"] = max(tot["max_cell_px"], dcell)
            same = htmlmod.unescape(t["html"]) == ref_html and logic == r["logic"][:len(logic)] and dcell <= 1.0
            tot["tables_ok"] += same
            if not same:
                why.append(f"table at {t['box']}: html {htmlmod.unescape(t['html']) == ref_html}, "
                           f"logic {logic == r['logic'][:len(logic)]}, cell px {dcell:.2f}")
        if why:
            bad.append((png.name, why))
            print(f"DIFF {png.name}: " + "; ".join(why[:6]), flush=True)
        else:
            print(f"ok   {png.name}: {len(dets)} regions, {len(ref_tables)} tables", flush=True)
    print(json.dumps(tot))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
