"""Scores compare.py's answers with ParseBench-2's own scorers (parse-bench 2.2.4): table_next on the table pages,
layout grounding on the layout pages, and how many prose pages got a table.

  python -I score.py render PB2_DIR SAMPLE_JSON PNG_DIR   # each sampled page at 144 dpi (pypdfium2), NNN.png in order
  python -I score.py score PB2_DIR SAMPLE_JSON OUT_DIR [ref]

SAMPLE_JSON is a list of [subset, document] under PB2_DIR (ParseBench-2's test cases, llamaindex/ParseBench-2).
OUT_DIR is compare.py's; `ref` scores the Python reference's answers there instead of the server's.
"""
import json
import pathlib
import statistics as st
import sys

import numpy as np

mode, PB2, SAMPLE = sys.argv[1], pathlib.Path(sys.argv[2]), json.load(open(sys.argv[3]))
SCALE = 2.0
TABLE_SUBS = {"tables", "complex_table_headers", "financial_tables", "insurance_filing_tables", "dense_tables"}

if mode == "render":
    import cv2
    import pypdfium2 as pdfium
    out = pathlib.Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    for i, (_, doc) in enumerate(SAMPLE):
        pdf = pdfium.PdfDocument(str(PB2 / doc))
        img = pdf[0].render(scale=SCALE).to_numpy()[:, :, :3]
        cv2.imwrite(str(out / f"{i:03d}.png"), img)
        pdf.close()
    sys.exit(0)

import pypdfium2 as pdfium
from parse_bench.evaluation.metrics.attribution.core import PredBlock
from parse_bench.evaluation.metrics.parse.layout_grounding import compute_layout_grounding_metrics
from parse_bench.evaluation.metrics.parse.next_metrics import _with_layout_key_aliases
from parse_bench.evaluation.metrics.parse.table_next import table_next_metrics
from parse_bench.test_cases.loader import load_test_case
from parse_bench.test_cases.schema import LayoutTestRule

OUT = pathlib.Path(sys.argv[4])
REF = len(sys.argv) > 5 and sys.argv[5] == "ref"


def page_blocks(i):
    """[(type, box in pixels, [line texts])] in reading order, and the page's (height, width)."""
    got = json.loads((OUT / f"{i:03d}.rust.json").read_text())
    lines, hw = got["lines"], (got["height"], got["width"])
    if not REF:
        return [(b["type"], b["box"], [lines[k]["text"] for k in b["lines"]]) for b in got["blocks"]], hw
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from compare import blocks  # the reference's rule, from the same lines

    ref = json.loads((OUT / f"{i:03d}.ref.json").read_text())
    return [(t, b, [lines[k]["text"] for k in ls]) for t, b, _, ls in blocks(lines, ref["dets"], hw[0])], hw


def tables_html(i):
    if REF:
        return json.loads((OUT / f"{i:03d}.ref.json").read_text())["tables"]
    return [t["html"] for t in json.loads((OUT / f"{i:03d}.rust.json").read_text())["tables"]]


tn, per, ground, prose = [], {}, [], []
for i, (sub, doc) in enumerate(SAMPLE):
    t = load_test_case(PB2 / doc)
    if sub in TABLE_SUBS:
        m = table_next_metrics(t.expected_markdown, "\n\n".join(tables_html(i)),
                               max_top_title_rows=t.max_top_title_rows,
                               allow_splitting_ambiguous_merged_tables=t.allow_splitting_ambiguous_merged_tables,
                               trm_unsupported=t.trm_unsupported, allow_merged_sub_rows=t.allow_merged_sub_rows)
        v = m[0].value if m else 0.0
        tn.append(v)
        per.setdefault(sub, []).append(v)
    elif sub == "layout":
        pdf = pdfium.PdfDocument(str(PB2 / doc))
        size = pdf[0].get_size()
        pdf.close()
        blocks, (H, W) = page_blocks(i)
        pred = []
        for k, (typ, b, texts) in enumerate(blocks):
            if not texts and not any(w in typ for w in ("image", "picture", "chart")):
                continue
            text = " ".join(texts)
            pred.append(PredBlock(bbox_xyxy=[b[0] / W, b[1] / H, b[2] / W, b[3] / H],
                                  block_type="table" if typ == "table" else "text", label=typ, text=text,
                                  normalized_text=text.lower(), tokens=text.split(), order_index=k,
                                  page_width=size[0], page_height=size[1]))
        rules = [_with_layout_key_aliases(r) for r in t.test_rules if isinstance(r, LayoutTestRule)]
        m = compute_layout_grounding_metrics(rules, lambda p: pred, {1: size})
        if m:
            ground.append(m[0].value)
    elif sub == "text":
        prose.append(any(typ == "table" for typ, _, _ in page_blocks(i)[0]))
print(json.dumps({"answers": "reference" if REF else "server", "table_next": round(st.mean(tn), 4), "table_pages": len(tn),
                  "by_subset": {k: round(st.mean(v), 3) for k, v in per.items()},
                  "grounding": round(st.mean(ground), 4), "layout_pages": len(ground),
                  "prose_pages_with_a_table": f"{sum(prose)}/{len(prose)}"}))
