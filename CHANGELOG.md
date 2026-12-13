# Changelog

## 0.6.0 (2026-12-13)

- `/ocr?orient=auto` reads a page that was sent turned, with no other model, and answers with `"rotate"`: the
  clockwise turn it applied (0, 90, 180 or 270, what `/rotate` takes), or `null` when it is not sure and read the page
  as sent. Mostly-tall lines mean a quarter turn; the four longest lines read turned 180° then say whether it is
  also upside down. The orientation classifiers we tried (Apache-2.0, run locally) were right on 28–62% of Devanagari
  pages; this was right on 264 of 264 (printed and handwritten Nepali and English, each sent at 0/90/180/270). An
  upright page answers exactly as plain `/ocr` (66 of 66 identical), from the same detector pass, at a median 21%
  more recogniser work. It cannot be combined with `rotate=`, and a repeated `orient=auto` is refused (400
  `bad_rotate`). `Ocr::read_upright` is the same in the library.
- Page layout and tables, opt in (`layout` feature, in the image; off until `OCRBLAZE_LAYOUT_DIR` holds
  `layout.onnx` and `table.onnx`). `/ocr?layout=1` and `Ocr::read_layout` add `blocks` (Docling Heron's regions,
  each line in exactly one) and `tables` (SLANet_plus: rows, columns, spanned cells with their boxes and text, HTML
  and Markdown) to the same lines. It works with `rotate=`, `channel=red` and PDF `page=`; with `orient=auto` it is 400 `bad_layout`. Without the models:
  503 `not_configured`; a repeated or other `layout=` value: 400 `bad_layout`. Answers without `layout=1` are
  unchanged byte for byte. The models load on the first such request and stay; at most
  `OCRBLAZE_LAYOUT_MAX_TABLES` (8) tables a page; the page timeout covers it.
- Parity with the Python reference on the server's own lines (`parity/layout/compare.py`), 254 ParseBench-2 pages
  (macOS arm64, ONNX Runtime 1.31.1, 2 threads): 6,066 / 6,066 regions (boxes equal, scores within 5e-5), every
  block equal, 296 / 296 tables with the same HTML and cells. Scored with ParseBench's own metrics
  (`parity/layout/score.py`): table_next 0.424 on 160 table pages, layout grounding 0.858 on 54 layout pages, a
  table found on 2 of 40 prose pages; the reference scores the same (0.424, 0.858, 2/40).
- Cost, linux/arm64 under Kiri, 30 ParseBench-2 pages (20 table, 6 layout, 4 prose), the models loaded by the first
  page: peak resident memory (VmHWM) 137–141 → 208–224 MiB, +71 to +83 MiB over 3 runs; cgroup peak +63 to +85 MiB.
  The check's generated pages: +75 MiB both ways. CPU at one thread, median +497 ms a page (OCR alone: 8.9 s),
  227–540 ms on pages with no table, up to 1,146 ms with 7 tables. linux/amd64 (emulated under Kiri, 6 of the pages,
  1 run; the whole detector, so a higher base): VmHWM 380 → 459 MiB (+79), cgroup peak 372 → 460 MiB (+88). Kept as
  is: dropping the sessions after each page would give the memory back but parse 50 MB of models on every request;
  ONNX Runtime's `session.disable_prepacking` saved ~19 MiB on Heron alone but nothing with both models loaded.
- `check/check.sh` run 4 (with `LAYOUT_DIR`): the `layout=1` contract, and a 100 MiB cap on what layout adds to the
  server's peak and the container's.
- `--rss-peak` prints the server's VmHWM; `--bench` lines carry `cpu_ms` and `hwm_mib`, and
  `OCRBLAZE_BENCH_LAYOUT=1` reads as `layout=1`.
- `build/layout_models.py` builds both models from pinned sources and checks them against the pinned SHA-256s.

## 0.5.3 (2026-12-12)

- One page can no longer keep every other caller waiting. The engine gives a page up `OCRBLAZE_PAGE_TIMEOUT_S`
  (12) after it starts reading it, with 400 `page_too_slow`. A 390 KB picture of 1,000 short words held the engine for
  18.3 s, and a receipt sent a second later was refused 503 `busy` at 15 s; now the picture is refused at 12.1 s and
  the receipt is read (200 at 12.2 s). Ordinary pages are untouched: an A4 scan takes 7.1 s, as before.
- A PDF page is drawn before it waits for the engine, under a lock of its own, so its child (up to
  `OCRBLAZE_PDF_TIMEOUT_S`) no longer holds the engine or the decoding of pictures. A 3.5 KB PDF of nested forms held
  both for the child's whole time limit. The page then waits with its pixels, at most `OCRBLAZE_MAX_SIDE` squared.
- `OCRBLAZE_PDF_TIMEOUT_S` defaults to 5 (was 20): a scanned page draws in ~40 ms.
- `OCRBLAZE_PDF_MAX_PAGES` (500): a PDF of more pages is refused (400 `too_many_pages`) before any page is drawn. A
  3.6 MB PDF can claim 30,000 pages, which a caller reading every page would queue for days.
- A picture whose short side rounds to no pixels once the long side is capped to `OCRBLAZE_MAX_SIDE` is refused
  with 400 `bad_dimensions`. A 16 × 281,250 PNG and a WebP of 131,104 × 32 panicked the decoder (500 `internal`),
  and `/rotate` answered 200 with an empty body.
- A PNG with a second `IHDR` is refused with 400 `bad_image`. One with an APNG frame box checked against its first
  header, then a smaller second header, panicked the decoder (500 `internal`).
- `/rotate` answers 400 `bad_image` when the JPEG encoder refuses the page, not 200 with an empty body.
- CI pins its GitHub Actions by commit and runs `cargo deny check advisories bans sources` (deny.toml). serde,
  serde_core and serde_json (test-only) move past three advisories and a yanked release.

## 0.5.2 (2026-12-10)

- A page that waits for the engine is no longer decoded while another page is read: it takes the engine first and
  holds only its upload (at most `OCRBLAZE_MAX_BYTES`) until then. Before, it was decoded as soon as it arrived, then
  dropped and decoded again when its turn came, so its pixels sat beside the running page. Two 39 MP JPEGs of 19 MB
  sent at once with `OCRBLAZE_MAX_PENDING=2` under a 256 MiB cap peaked at 231 MiB; now 174–197 MiB, against
  172–179 MiB for one alone. The second answer also comes sooner (2.9–3.1 s before, 2.3–2.7 s now), and so does the
  first, which no longer shares the CPU with that wasted decode. `/line` waits the same way.
- The wait for the engine and the wait to decode each end `OCRBLAZE_QUEUE_WAIT_S` after they start (503 `busy`). A
  picture that cannot be read (400, 413, 415) now waits its turn before being refused.
- Sizing: count `OCRBLAZE_MAX_BYTES` for each page that may wait against the memory cap (README,
  `OCRBLAZE_DECODE_MEMORY_MB`).

## 0.5.1 (2026-12-09)

Two pictures a server could be stalled or killed with. Both were found by attacking 0.5.0; neither leaks anything.

- A JPEG with more than 100 scans is refused (400 `bad_image`). libjpeg reads any number, each a pass over the whole
  picture for a few bytes of input: a 4 MB file with 200,000 of them held the decoder for 90 s, and every other page
  was answered `busy` meanwhile. A real progressive JPEG has about ten. This is the one picture Pillow reads and
  ocrblaze refuses.
- `OCRBLAZE_DECODE_MEMORY_MB` now counts what libjpeg holds for a JPEG in more than one scan (progressive, or a scan
  for each colour): every coefficient, 2 bytes a sample, beside the pixels. A 234 KB progressive 40 MP JPEG passed
  the budget at 3 bytes a pixel and took 9; under a 256 MB cap the server was killed. It now answers 413 `too_large`.

## 0.5.0 (2026-12-07)

Pictures decode in far less memory, with the same answers, and a server under a memory cap can refuse a picture it has
no room for instead of being killed.

- A picture whose long side is over `OCRBLAZE_MAX_SIDE` is shrunk as it is read: the INTER_AREA resize takes each
  turned row straight from the decoded pixels, so a 40 MP photo is held once, 3 bytes a pixel, with no turned or
  BGR copy. JPEG decodes straight to RGB, PNG inflates through a sliding window instead of the whole filtered stream,
  and grey/CMYK/RGBA pixels widen or narrow in place.
- A still WebP decodes straight to RGB with `WebPDecode`, the call `WebPAnimDecoder` makes for a first frame, without
  that decoder's two RGBA canvases; an animated WebP still goes through it.
- `OCRBLAZE_DECODE_MEMORY_MB` (default 0, no limit): a picture whose decode would hold more answers 413 `too_large`
  before it starts.
- Measured (arm64, cgroup peak, one fresh server per file, 40 MP): JPEG 300 → 155 MiB, PNG 383 → 167 MiB, WebP
  602 → 154 MiB; lossless WebP 612 → 307 MiB, WebP with alpha 602 → 336 MiB (libwebp's own ARGB buffer). Answers
  byte-identical on 65 pictures (every PNG kind, JPEG grey/RGB/CMYK, WebP lossy/lossless/alpha/animated, all eight
  EXIF orientations); decoding 15% faster.

## 0.4.0 (2026-12-06)

Scanned PDF pages, read directly, and the red channel for the text finder (0.3.0, never published on its own).

- `/ocr?page=N` with `application/pdf` reads page N (from 1) of a PDF and adds `page` and `pages` to the answer.
  Off unless `OCRBLAZE_PDF_MAX_BYTES` is set (default 0: PDFs refused with 415, as before).
- The page is drawn at 300 dpi (long side capped at `OCRBLAZE_MAX_SIDE`) by hayro 0.8, in a child process that caps
  its memory (`OCRBLAZE_PDF_MEMORY_MB`, 512), CPU time, files and processes and, on Linux, runs under a seccomp
  filter allowing only read, write, memory and exit. The server kills it at `OCRBLAZE_PDF_TIMEOUT_S` (20). A hostile
  or broken PDF costs that page (400 `bad_pdf`, `encrypted_pdf`, `empty_page`, `pdf_too_slow`, `unreadable_pdf`),
  never the server.
- New `pdf` cargo feature (Rust 1.92+); the image and CI build with it.
- Contract check: JPEG and fax G4 scans inside PDFs, page refusals, an image bomb and a self-drawing form.
- Measured on 90 real scanned pages (UNLV): read as PDF or as PNG, 1.6% of characters wrong both ways; drawing
  median 80 ms, at most 1.34 s; server peak 104 MiB.

## 0.3.0 (not published; shipped in 0.4.0)

- `/ocr?channel=red` (off unless asked for): the text finder sees the page's red channel alone, so background print
  in yellow or red is not found as text; the lines it finds are read from the page as sent. Text printed in red is
  faint to the finder and may be missed. `--bench` takes it as `OCRBLAZE_BENCH_CHANNEL=red`. Every answer without
  it is unchanged.
- Models unchanged: the v0.1.0 model release still applies.

## 0.2.0 (2026-12-05)

Exact on every CPU the reference runs on, not only on arm64.

- x86_64: `np.argsort` now follows numpy's x86-simd-sort path (AVX-512: 8 lanes, AVX2: 4 lanes, the std::sort
  fallback and all), chosen at run time from the CPU; no FMA contraction and no Carotene resize, as in the x86 wheels.
- arm64: the box-side length follows OpenBLAS `sdot` per kernel (FMA on kernels without SVE, such as Graviton2;
  plain on SVE kernels).
- x86_64 runs the whole detector by default (`OCRBLAZE_DET_TILE=0`, about 250 MiB more): ONNX Runtime pools in a
  different order on x86, so tiles there differ from the whole model in the last digits. arm64 keeps tiles of 384.
- Parity: a `cpu` part forcing the reference into each argsort and sdot kernel; a Recognisers workflow proving the
  11 other official PP-OCRv5 mobile recognisers (all pinned in `build/fetch_models.py`, built with `RECS=...`);
  every part runs even after one fails.
- The image keeps the whole detector beside its pieces (4.5 MB). The contract check allows 500 MiB on x86_64 (420 measured).
- Models unchanged: the v0.1.0 model release still applies.

## 0.1.0 (2026-12-05)

First public version.

- Library: `Ocr::new(Config)`, `Ocr::read` (every text line: text, box, score) and `Ocr::read_line` (the recogniser
  alone) on an RGB8 `Image`. PP-OCRv5 mobile detector run in tiles (11 pieces,
  384 px tiles by default), PP-OCRv5 mobile recogniser in groups of at most 2400 columns; one ONNX Runtime thread
  pool for all sessions.
- Features `download-binaries` (default, ONNX Runtime 1.31.0 linked) and `load-dynamic` (ONNX Runtime at run time,
  1.31.1 in the image); `decode` (Pillow-exact JPEG/PNG/WebP); `server`.
- `ocrblaze`: `/health`, `/ocr`, `/line`, `/crop`, `/rotate`; bearer token, fail closed without one;
  `--help`, `--version`, `--health`, `--bench`, `--memory-peak`.
- Distroless Docker image (linux/amd64, linux/arm64), non-root, models fetched and converted at pinned commits
  and SHA-256.
- Parity suite against the Python reference (RapidOCR 3.10 on ONNX Runtime 1.31.1), with exact comparison: see
  README.md, "How parity is proven".
