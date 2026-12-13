# ocrblaze

PaddleOCR (PP-OCRv5 mobile) in Rust: text detection and recognition on ONNX Runtime. On the same models and settings
it gives **the same lines, boxes and scores as RapidOCR 3.10 in Python**, and that is tested exactly, not
approximately. There is no Python, OpenCV, numpy or Pillow at run time.

It comes as:
- a **library crate** (`Ocr::new(Config)`, `read`, `read_line`, and with the `layout` feature `read_layout`);
- **`ocrblaze`**, a small HTTP server (`/ocr`, `/line`, `/crop`, `/rotate`, `/health`);
- a **distroless Docker image** for linux/amd64 and linux/arm64, which runs non-root and needs no network.

Status: 0.6.0 (CHANGELOG.md). Licence: Apache-2.0 (LICENSE, NOTICE).

An independent project: not affiliated with or endorsed by PaddlePaddle or Baidu. It runs their published
PP-OCRv5 models (Apache-2.0), converted to ONNX.

## Numbers

| | Python (RapidOCR 3.10) | ocrblaze |
|---|---|---|
| Memory peak, contract check (`check/check.sh` run 1: full-size pages, alone and 4 at once; cgroup peak) | 541 MiB¹ | 127–153 MiB² (arm64, tiles); 420 MiB³ (x86_64, whole detector) |
| Memory after the check | | 63 MiB² |
| Time per page | | same as Python within noise¹ |
| Answers identical to the reference (40 generated pages: every `/ocr`, `/line`, `/crop`, `/rotate`) | n/a | 216 / 216 on each of arm64 and x86_64 |

¹ Measured on the Python HTTP service this server was ported from (RapidOCR 3.10, same models and settings), on
the same check. That service is not public, and `parity/reference` is a library rather than a server, so these two
figures cannot be reproduced from this repository.
² linux/arm64 in a 2-CPU VM, this repository's image, 2026-12-05 (`check/check.sh`, which fails the build above
300 MiB). The cgroup peak also counts 30–45 MiB of library and model files cached on a cold start, so it moves
between runs.
³ linux/amd64 on GitHub's ubuntu-24.04 runner, 2026-12-05, one CI run of `check/check.sh` (limit 500 MiB there).

The speed is the same because nearly all the time goes to the two ONNX models, which both run on the same ONNX
Runtime: of about 1 s for a 900×1300 receipt, the detector takes ~340 ms, the recogniser ~600 ms and everything
else ~45 ms, and two threads already run the models 1.66× faster than one. The gain is memory (the detector runs in tiles, `src/tiled.rs`) and a much smaller image with no Python.
The page time is the same as Python's, not better.

## Quick start: server (Docker)

```sh
docker build -t ocrblaze .                      # fetches and converts the models, pinned by SHA-256
TOKEN=$(openssl rand -hex 32)
docker run -d --name ocr --read-only --cap-drop ALL -p 127.0.0.1:8868:8868 \
  -e OCRBLAZE_SERVICE_TOKEN="$TOKEN" ocrblaze
curl -s localhost:8868/health                     # {"status": "ready"}
curl -s -H "Authorization: Bearer $TOKEN" -H "Content-Type: image/jpeg" --data-binary @page.jpg localhost:8868/ocr
```

Without a token of at least 32 characters the server **fails closed**: `/health` answers 503 and every other call
is refused.

| Route | Query | Answer |
|---|---|---|
| `GET /health` | | `{"status": "ready"}` (200), or 503 with no token configured |
| `POST /ocr` | `rotate=90\|180\|270` (optional, clockwise) or `orient=auto` (optional), `channel=red` (optional), `layout=1` (optional, below); `page=N` (from 1) for a PDF | `{"lines": [{"text", "box", "score"}], "width", "height", "model", "latency_ms"}`, plus `"rotate"` with `orient=auto`, `"page", "pages"` for a PDF and `"blocks", "tables"` with `layout=1` |
| `POST /line` | `box=x0,y0,x1,y1` | `{"text", "score", "model"}`: the recogniser alone on that box (padded by a quarter of its height) |
| `POST /crop` | `box=x0,y0,x1,y1` (repeat `box=` for several), `redact=x0,y0,x1,y1;...` (optional) | one box: a PNG; several: `{"crops": [base64 PNG, ...]}`. Padded by an eighth of the box height, at most 640 px wide; redacted areas black |
| `POST /rotate` | `rotate=90\|180\|270` | the page turned, as a JPEG (quality 92) |

The body is the image: `image/jpeg`, `image/png` or `image/webp`, at most 4 MiB and 4.5 megapixels. EXIF orientation
is applied and the long side is capped at 2000 px. Errors are JSON `{"error": "<code>"}`. For example: 401
`unauthorized`, 413 `too_large`, 415 `unsupported_type` / `type_mismatch`, 400 `bad_image` / `bad_dimensions` /
`bad_rotate` / `bad_geometry` / `bad_layout`, 503 `busy` / `not_configured`. Each request writes one JSON log line to stderr with no page text.

`channel=red` gives the text finder the page's red channel alone: print in yellow or red turns white, black print
stays. The lines it finds are read from the page as sent. It is for pages whose coloured background print gets found
as text (the yellow pattern of a Nepali citizenship certificate). Text printed in red, orange or pink is faint to the
finder and may be missed, so it is off unless a request asks for it, and every other answer is unchanged.

`orient=auto` reads a page that was sent turned. The text finder runs once; if most clear lines are taller than they
are wide, the page is a quarter turn. The four longest lines are then read as cut and turned 180°, and the
length-weighted gain in score says whether the page is upside down. A turned page is turned upright and read again; an
upright one is read from the same boxes, so its answer is the plain `/ocr` answer plus `"rotate": 0`. `"rotate"` is
the clockwise turn applied (`0`, `90`, `180`, `270`, the value `/rotate` takes), or `null` when the gain is within
0.05 either way and the page is read as sent; `width` and `height` are the upright page's. It cannot be combined
with `rotate=`. It needs no other model. On an upright page it reads the four longest lines once more, turned (on 66
upright test pages a median 21% more recogniser work, 42% at the 90th percentile; the detector is not run again); a
turned page is read a second time, upright.

**Layout and tables** (`layout` feature, which the image has; off until `OCRBLAZE_LAYOUT_DIR` names a directory
with `layout.onnx` and `table.onnx`, see Models below): `/ocr?layout=1` reads the page as `/ocr` does, with the same
`lines`, and adds
- `"blocks": [{"type", "box", "score", "lines"}]`: the page's regions in reading position (top, then left). `type` is
  one of Docling Heron's 17 classes (`text`, `title`, `section_header`, `table`, `picture`, `caption`, `list_item`,
  `page_header`, `page_footer`, `footnote`, `formula`, `code`, `document_index`, `form`, `key_value_region`,
  `checkbox_selected`, `checkbox_unselected`), `box` is `[x0, y0, x1, y1]` and `lines` the indexes into `lines` of
  the lines whose centre it holds. A line goes to the smallest region holding its centre; a line in none is a
  `text` block of its own with `"score": null`. Each line is in exactly one block.
- `"tables": [{"box", "rows", "cols", "cells": [{"row", "col", "rowspan", "colspan", "box", "text"}], "html",
  "markdown"}]`: each `table` region with lines in it, at most `OCRBLAZE_LAYOUT_MAX_TABLES` (the best scored),
  read by SLANet_plus and filled with the page's lines as rapid-table 3.0.2 does. `html` is the table as
  rapid-table writes it; `markdown` puts the first row as the header, and a spanned cell's text in its first slot.

It combines with `rotate=`, `channel=red` and a PDF's `page=`, not with `orient=auto` (400 `bad_layout`; turn the page first with `rotate=`). Without the directory it is 503 `not_configured`; any
`layout=` but a single `layout=1` is 400 `bad_layout`. Every answer without `layout=1` is byte for byte as before.
The models load on the first `layout=1` request and stay loaded; the page timeout covers the layout too. Cost on
linux/arm64, 30 ParseBench-2 pages: ~0.5 s more CPU a page at one thread (median; 0.2–0.5 s with no table, up to
1.1 s with 7), about 6% on top of the OCR, and 71–83 MiB more peak memory (VmHWM, 3 runs), the models included. It is not proven on phone photos,
receipts or Devanagari tables (Limits).

**PDF pages** (`pdf` feature, which the image has; off until `OCRBLAZE_PDF_MAX_BYTES` is set): `/ocr?page=N` with
`application/pdf` reads one page, drawn at 300 dpi with its long side capped at `OCRBLAZE_MAX_SIDE`. It is meant for
scanned pages; a PDF with a text layer is better read as text by the caller. The page is drawn by
[hayro](https://github.com/LaurenzV/hayro) in a child process that first caps its own memory, CPU time, files and
processes and, on Linux, keeps only read, write, memory and exit (seccomp: no open, no socket, no exec); the server
kills it at `OCRBLAZE_PDF_TIMEOUT_S`. The page is drawn before it waits for the engine, so a slow PDF never holds up
pictures. A PDF that loops, explodes or crashes the renderer costs that one page, never the server. Refusals are 400:
`bad_page` (missing page, page 0, past the end, repeated), `bad_pdf`, `encrypted_pdf`, `empty_page`, `pdf_too_slow`,
`too_many_pages` (more than `OCRBLAZE_PDF_MAX_PAGES`), `unreadable_pdf` (the child ran out of memory or CPU, or
crashed). A PDF without
`page=` is 415, as on the other routes.

Flags: `--help`, `--version`, `--health` (exit 0 if this machine's server answers 200; the image's HEALTHCHECK),
`--bench FILE...` (one JSON line per page: size, ms, CPU ms, cgroup and process memory peaks, lines; with
`OCRBLAZE_BENCH_CHANNEL=red` each page is read as `/ocr?channel=red` reads it, with `OCRBLAZE_BENCH_LAYOUT=1` as
`/ocr?layout=1`), `--memory-peak` (the container's cgroup peak), `--rss-peak` (the server's own peak, VmHWM).

### Settings (environment)

| Variable | Default | |
|---|---|---|
| `OCRBLAZE_SERVICE_TOKEN` | none | Bearer token, 32+ characters. Unset or short: fail closed |
| `OCRBLAZE_HOST` / `OCRBLAZE_PORT` | `127.0.0.1` / `8868` | the image sets `0.0.0.0` |
| `OCRBLAZE_MODEL_DIR` | `/opt/ocrblaze/models` | detector pieces, recogniser and its `.keys.txt` |
| `OCRBLAZE_RECOGNIZER` | `devanagari_PP-OCRv5_mobile_rec` | file name stem of the recogniser in the models dir |
| `OCRBLAZE_MODEL_ID` | `pp-ocrv5-mobile-devanagari` | the `model` field of every answer |
| `OCRBLAZE_IMAGE_LIBS` | `/opt/ocrblaze/image-libs` | dir with Pillow 13.0.0's libjpeg-turbo and libwebp builds |
| `OCRBLAZE_THREADS` | `2` | ONNX Runtime intra-op threads, in one pool all 12 model sessions share |
| `OCRBLAZE_DET_TILE` | `384` (arm64), `0` (x86_64) | detector tile size (px); smaller uses less memory, same answers. `0` runs the whole detector: ~250 MiB more, and the only exact choice on x86_64 |
| `OCRBLAZE_DET_MAX_SIDE` | `0` (off) | cap the detector's input side; changes the answers |
| `OCRBLAZE_MAX_SIDE` | `2000` | long side a page is scaled down to (INTER_AREA) |
| `OCRBLAZE_MAX_PIXELS` | `4500000` | larger pages: 400 `bad_dimensions`, refused before decoding |
| `OCRBLAZE_DECODE_MEMORY_MB` | `0` (no limit) | a picture whose decode would hold more (by the pixel: 3 bytes; CMYK JPEG 4; a progressive JPEG 2 more for each colour at full size; WebP lossless 7, with alpha 8, animated 16): 413 `too_large`, refused before decoding. Under a container memory cap, set it to the cap less ~60 MB, less `OCRBLAZE_MAX_BYTES` for each page that may wait (`OCRBLAZE_MAX_PENDING` − 1), so a big lossless WebP is refused instead of killing the server |
| `OCRBLAZE_MAX_BYTES` | `4194304` | larger bodies: 413 |
| `OCRBLAZE_PDF_MAX_BYTES` | `0` (PDFs refused, 415) | largest PDF `/ocr?page=N` takes; larger: 413 |
| `OCRBLAZE_PDF_TIMEOUT_S` | `5` | the PDF child is killed after this (400 `pdf_too_slow`); a scanned page draws in ~40 ms |
| `OCRBLAZE_PDF_MAX_PAGES` | `500` | a PDF of more pages is refused, whatever page is asked for (400 `too_many_pages`) |
| `OCRBLAZE_PDF_MEMORY_MB` | `512` | the PDF child's address-space limit |
| `OCRBLAZE_MAX_PENDING` / `OCRBLAZE_CROP_MAX_PENDING` | `4` / `4` | requests queued for the engine (the one being read included) / for crops; more: 503 `busy`. A page waiting for the engine holds only its upload, at most `OCRBLAZE_MAX_BYTES`; it is decoded when its turn comes. Under a tight memory cap, `2` (one read, one waiting) lets a picture that arrives during a long run of pages wait instead of being refused: two 39 MP JPEGs of 19 MB sent at once peaked at 197 MiB, one alone at 179 MiB (arm64, 256 MiB cap, `OCRBLAZE_THREADS=2`) |
| `OCRBLAZE_MAX_CONNECTIONS` | `16` | open connections; more: 503 `busy` |
| `OCRBLAZE_QUEUE_WAIT_S` | `15` | longest wait in the queue before 503 `busy` |
| `OCRBLAZE_PAGE_TIMEOUT_S` | `12` | longest the engine reads one page; past it, 400 `page_too_slow`. Keep it below `OCRBLAZE_QUEUE_WAIT_S`, so a page waiting behind one given up is still read. An A4 page of text takes ~7 s on 2 threads (arm64) |
| `OCRBLAZE_LAYOUT_DIR` | none (`layout=1`: 503) | directory with `layout.onnx` and `table.onnx`; the server will not start if either is missing |
| `OCRBLAZE_LAYOUT_MAX_TABLES` | `8` | most tables read on one page; each costs ~0.3–1 s of CPU |
| `OCRBLAZE_HEADER_TIMEOUT_S` / `OCRBLAZE_BODY_TIMEOUT_S` / `OCRBLAZE_IO_TIMEOUT_S` | `5` / `5` / `10` | slow clients are closed |
| `ORT_DYLIB_PATH` | | ONNX Runtime library (`load-dynamic` builds; the image sets it) |

## Quick start: library

```toml
[dependencies]
ocrblaze = "0.5"
```

```rust
use ocrblaze::{Config, Image, Ocr};

let mut ocr = Ocr::new(Config::new("models"))?;
let page = Image::new(width, height, rgb_bytes).expect("width * height * 3 bytes");
for line in ocr.read(&page)? {
    println!("{} {:.4} {:?}", line.text, line.score, line.bbox);
}
let (text, score) = ocr.read_line(&one_line_image)?;
let (lines, turn) = ocr.read_upright(&page)?; // turn: Some(0 | 90 | 180 | 270) or None, as `orient=auto`
```

`cargo run --release --example read -- models page.ppm` reads a binary PPM (`convert page.png page.ppm`).

With the `layout` feature, set `Config::layout_dir` and call `ocr.read_layout(&page)?`: the same lines as `read`,
and a `layout::Layout` with `blocks` and `tables` as the server's `layout=1` answers them (`Ocr::load_layout` loads
the two models ahead of the first page).

**Models.** The models directory needs the detector cut into 11 pieces (`det_s1`, `det_s2`, `det_t3`, `det_se3`,
`det_u3`, `det_sex3`, `det_ta`, `det_sea`, `det_tb`, `det_sebw`, `det_tc` `.onnx`) and a recogniser with its character list. Get them either from the release
assets (each file is checked against `SHA256SUMS`) or by building them yourself:

```sh
docker build --target models --output type=local,dest=models .
```

`build/fetch_models.py` downloads the official PaddlePaddle models from Hugging Face at pinned commits, checks their
SHA-256, and converts them with paddle2onnx. `build/split_det.py` cuts the detector, and every output is checked
against a pinned SHA-256 too.

The `layout` feature's two models are not in the image or the release assets; mount them and set
`OCRBLAZE_LAYOUT_DIR`. Both are Apache-2.0:
- `layout.onnx` (43 MB, SHA-256 `90a45db2…09cf`): Docling Heron (`docling-project/docling-layout-heron` on Hugging
  Face, an RT-DETR) exported to ONNX at a 512 × 512 input, then quantised to int8 (static, QDQ, calibrated on 50
  ParseBench-2 pages, `build/layout_calib.txt`).
- `table.onnx` (7.4 MB, SHA-256 `86c5eda6…a5e3`): PaddleOCR's SLANet_plus as RapidAI's rapid-table ships
  it in ONNX, its constants turned into initializers.

`build/layout_models.py OUT_DIR PB2_DIR` builds both, from pinned sources, and checks them against the pinned
SHA-256s. With the tool versions listed in the script, both rebuild byte for byte (macOS arm64, 2026-12-13);
`layout.onnx` comes from a float export and a calibration, so other torch or ONNX Runtime versions may give other
bytes, which `parity/layout` then has to accept.

**Features.**

| Feature | |
|---|---|
| `download-binaries` (default) | links ONNX Runtime 1.31.0 prebuilt by `ort` (downloaded at build time) |
| `load-dynamic` | loads ONNX Runtime at run time from `ORT_DYLIB_PATH`. The image uses 1.31.1 |
| `decode` | Pillow-exact JPEG/PNG/WebP decoding (`dlopen`s Pillow's libjpeg-turbo/libwebp builds) |
| `server` | the `ocrblaze` binary (`--no-default-features --features server,load-dynamic`) |
| `pdf` | PDF pages on `/ocr` (hayro 0.8, Rust 1.92+; the image builds with it) |
| `layout` | `Ocr::read_layout` and `/ocr?layout=1` (no new crates; the image builds with it) |

**Parity is proven only on ONNX Runtime 1.31.1** (`load-dynamic`, as in the image). `download-binaries` gives
1.31.0, which is expected to give the same answers but is not proven.

## How parity is proven

`parity/run.sh` runs the Python reference in its own image (`parity/reference`: RapidOCR 3.10, ONNX Runtime 1.31.1,
Pillow 13.0.0, OpenCV 4.10, numpy 2.3.5, shapely 2.2, pyclipper 1.4, all hash-pinned; containers run with no
network). It records what each step returns and compares the Rust code with it **exactly**: equal bytes, not a
tolerance.

| Part | What is compared | Result (2026-12-05, GitHub's linux/arm64 Neoverse N2 and linux/amd64 x86 runners, each) |
|---|---|---|
| `py` | Python's `round`, numpy's `round`/`mean`/`argsort`, `str.isspace` | 138,648 cases, plus `isspace` over all of Unicode: identical |
| `cvimg` | OpenCV resize (linear, area), perspective transform and warp, RapidOCR's crop | 29,420 cases: all exact |
| `cvgeom` | detector post-processing: contours, minAreaRect, fillPoly, Shapely, pyclipper; synthetic and real detector maps | 34,000 unit cases, 8,000 Clipper offsets, 2,504 synthetic and 51 real detector maps (2,119 boxes): all exact |
| `decode` | Pillow decode, EXIF transpose, RGB conversion; OpenCV JPEG q92 and PNG encoding | 274 files: identical pixels or the same refusal; JPEG same bytes, PNG same pixels |
| `tiled` | the detector in tiles against the whole model, bit for bit | arm64: specimen page, tiles of 384, 512 and 256: bit-identical (x86_64 runs the whole model, see Limits) |
| `server` | `check/check.py` and the HTTP contract against the server on a mock engine | parts 1 and 3: all pass; part 2 skipped (see below) |
| `e2e` | the server against the reference on generated pages: every `/ocr`, `/line`, `/crop`, `/rotate` answer | 40 pages, 216 / 216 answers identical |
| `cpu` | the reference forced into each numpy argsort and OpenBLAS sdot kernel the CPU can run (`OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`) | 22 settings across both runners, 60,000 norms and 3,000 argsorts each: all exact |
| `Recognisers` workflow | `e2e` with each other official PP-OCRv5 mobile recogniser | 11 recognisers, 1,421 / 1,421 answers identical |

```sh
docker build --target models --output type=local,dest=parity/data-linux/models .
parity/run.sh            # or: parity/run.sh e2e decode   (DOCKER=, MODELS_DIR=, PAGES=, SEED=)
```

**Layout parity** is checked differently, because its reference is a set of Python steps rather than one library:
`parity/layout/compare.py` sends each page to a running server with `layout=1` and runs the reference on the
server's own lines: Docling Heron in ONNX Runtime (Pillow's resize, transformers' RT-DETR post-processing),
the smallest-region rule, and rapid-table 3.0.2 itself on each table crop (OpenCV 4.10). It expects the same
regions on each page (boxes within 1 px, scores within 1e-3), the same lines in each block and the same tables (HTML
equal, cells within 1 px). On 254 pages of ParseBench-2 (160 table pages, 54 layout, 40 prose; macOS arm64, ONNX
Runtime 1.31.1, 2 threads): 6,066 / 6,066 regions (boxes equal, scores within 5e-5), every block equal, and
296 / 296 tables with the same HTML and cells. ONNX Runtime splits its sums by thread, so the reference must run with the
server's thread count: with another count, one near-tie cell match in 296 tables flipped. `parity/layout/score.py`
scores the answers with ParseBench's own metrics: table_next 0.424 on the table pages, layout grounding 0.858 on the
layout pages, and a table on 2 of the 40 prose pages, the same as the reference's own answers (0.424, 0.858, 2/40).

The server's HTTP behaviour (bytes on the wire, limits, timeouts, log lines) was first ported from a Python
service and compared with it byte for byte. That service is not public. `parity/server/contract.py` part 2 runs
that comparison only when `OCRBLAZE_REF_SERVER` points at it, and otherwise prints SKIP. Parts 1 and 3 always
run.

`check/check.sh` is the contract check for the image. It runs the image hardened (read-only, no capabilities,
non-root, 1 GiB) in three ways: with no network at all, on a published port with a check that nothing connects
out, and with no token (fail closed). It also fails if any recognised text reaches the log, or if the memory peak
passes 300 MiB (500 MiB on x86_64, which runs the whole detector). With PDFs switched on it reads JPEG and fax (G4)
scans inside PDFs (same lines as the same page sent as a picture), and checks that an image bomb and a self-drawing
form are refused within 25 s and the server still reads afterwards. With `LAYOUT_DIR` set to the two layout models,
run 4 checks `/ocr?layout=1` (its refusals, a generated price list read as a 5 × 4 table, rotated, red-channel and
PDF pages) and fails if layout adds more than 100 MiB to the server's peak (VmHWM) or the container's. CI runs it on
every pull request and every push to main (without run 4: the models are not in the repository).

## Limits

- **Detector:** PP-OCRv5 *mobile* only. The tiled detector (`build/split_det.py`) is cut from that exact model by
  tensor name; another detector needs a new split, and its own parity run.
- **Recognisers:** every official PP-OCRv5 mobile recogniser is proven side by side (the `Recognisers` workflow):
  devanagari, the multilingual `PP-OCRv5_mobile_rec`, en, latin, eslav, cyrillic, korean, th, el, arabic, ta, te.
  `build/fetch_models.py` builds any of them, pinned (`docker build --target models --build-arg RECS=...`).
- **Platforms:** linux/arm64 and linux/amd64 are both proven by the whole parity suite (the `Parity` workflow, on
  GitHub's Neoverse N2 and x86 runners; the Mac's Linux VM runs OpenBLAS's Neoverse N1 kernel, Graviton2's). The
  reference's own per-CPU choices are reproduced, and `parity/run.sh cpu` forces each one:
  - `np.argsort`: numpy's introsort, or x86-simd-sort on AVX-512 and AVX2 CPUs (`src/xss.rs`);
  - `np.linalg.norm` (a crop's size): OpenBLAS's sdot with FMA on arm64 kernels without SVE, two rounded
    products on SVE kernels (Neoverse N2/V1/V2) and on x86_64;
  - OpenCV and pyclipper: FMA contraction and the Carotene HAL on arm64, neither on x86_64.
  On x86_64 the detector runs whole by default (`OCRBLAZE_DET_TILE=0`, ~250 MiB more at a 2000 px page): ONNX
  Runtime sums the page means there in its blocked layout, which the tiles don't reproduce (with tiles, the map's
  last digits move and 3 of 216 parity answers differed). The library builds on macOS (`download-binaries`); the
  server is Unix only.
- **Other numpy/BLAS builds:** the reference is numpy 2.3.5 with its bundled OpenBLAS. Another numpy, or one
  linked to another BLAS, may order equal widths or size a crop differently in rare cases.
- **Decode:** the server decodes exactly as Pillow 13.0.0 does, by loading the libjpeg-turbo/libwebp builds that
  Pillow's wheel bundles (`OCRBLAZE_IMAGE_LIBS`). Other builds of those libraries may differ in the last bit.
- **Text direction:** the angle classifier is off (as in the reference). Upright pages, or use `?rotate=`.
- **Layout and tables** are proven equal to their Python reference, not good on every page. They were measured on
  ParseBench-2's born-digital PDF pages, drawn at 144 dpi. Not tested: real-world pages, i.e. phone photos,
  receipts, price lists, Devanagari tables. SLANet_plus reads one table crop at 488 px, so a very large table loses
  detail; tables past `OCRBLAZE_LAYOUT_MAX_TABLES` are not read (their region is still a block).
- **PDF pages** are drawn by hayro, not by the reference's pipeline, so parity covers what happens after the page
  is pixels. On 90 real scanned pages (UNLV) sent as a PDF and as a PNG, the reading was equally good (1.6% of
  characters wrong both ways). One page per request; the sandbox is Linux-only in full (elsewhere: limits only, no
  seccomp).

## Licence

Apache-2.0. The software this project reproduces, and its licences, are listed in NOTICE. Clipper is under the Boost
licence (notice in `src/cvgeom/clipper.rs`).
