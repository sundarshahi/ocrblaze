//! Page layout and tables (the `layout` feature), as the Python reference does them:
//!   layout     Docling Heron (RT-DETR) at 512 x 512, int8: Pillow's antialiased bilinear resize, sigmoid scores, the
//!              300 best (query, class) pairs, kept from 0.5 (transformers' RTDetrImageProcessor post-processing)
//!   blocks     each OCR line goes to the smallest layout box holding its centre; a line in none is a block of its own;
//!              blocks top to bottom, then left to right
//!   tables     each table box, padded by 4 px, through SLANet_plus (rapid-table 3.0.2: its resize, normalisation,
//!              token decoding and cell boxes), and the OCR lines put into cells by rapid-table's TableMatch
use std::cmp::Ordering::Equal;
use std::path::Path;
use std::time::Instant;

use ort::{session::Session, value::TensorRef};

use crate::{cvimg, engine::Line, py, Img};

/// Heron's classes, in its output order.
pub const LABELS: [&str; 17] = [
    "caption",
    "footnote",
    "formula",
    "list_item",
    "page_footer",
    "page_header",
    "picture",
    "section_header",
    "table",
    "text",
    "title",
    "document_index",
    "code",
    "checkbox_selected",
    "checkbox_unselected",
    "form",
    "key_value_region",
];
const TABLE: usize = 8;
const SIDE: usize = 512; // Heron's input
const MIN_SCORE: f32 = 0.5;
const SLANET: usize = 488; // SLANet_plus's input
const MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const STD: [f64; 3] = [0.229, 0.224, 0.225];
const CROP_PAD: i64 = 4;
const LINE_PAD: f64 = 2.0;
const MIN_CROP: i64 = 8;

/// One layout region: Heron's class, its box (x0, y0, x1, y1) in the page's pixels, its score.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub label: usize,
    pub score: f32,
    pub bbox: [f32; 4],
}

/// A block of the page: a layout region and the lines in it, or one line outside every region (`score` None).
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub kind: &'static str,
    pub bbox: [f64; 4],
    pub score: Option<f64>,
    /// Indexes into the page's lines, top to bottom, then left to right.
    pub lines: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
    /// SLANet_plus's box for the cell, in the page's pixels; None when the model gave the cell none.
    pub bbox: Option<[f64; 4]>,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub bbox: [f64; 4],
    pub rows: usize,
    pub cols: usize,
    pub cells: Vec<Cell>,
    pub html: String,
    pub markdown: String,
}

/// What [`crate::Ocr::read_layout`] finds beside the lines.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub blocks: Vec<Block>,
    pub tables: Vec<Table>,
}

pub struct Models {
    heron: Session,
    slanet: Session,
    /// SLANet_plus's structure tokens, as rapid-table's TableLabelDecode builds them.
    tokens: Vec<String>,
}

impl Models {
    /// `dir/layout.onnx` (Heron) and `dir/table.onnx` (SLANet_plus, its tokens in the `character` metadata).
    pub fn load(open: impl Fn(&Path) -> ort::Result<Session>, dir: &Path) -> Result<Models, crate::Error> {
        let heron = open(&dir.join("layout.onnx"))?;
        let slanet = open(&dir.join("table.onnx"))?;
        let chars = slanet.metadata()?.custom("character").ok_or_else(|| {
            crate::Error::Io(std::io::Error::other("table.onnx has no `character` metadata (SLANet_plus tokens)"))
        })?;
        Ok(Models { heron, slanet, tokens: tokens(&chars) })
    }

    /// The layout regions, the 300 best by score.
    pub fn regions(&mut self, page: &Img) -> ort::Result<Vec<Region>> {
        let small = pil_bilinear(page, SIDE, SIDE);
        let plane = SIDE * SIDE;
        let mut t = vec![0f32; 3 * plane];
        for (i, px) in small.d.chunks_exact(3).enumerate() {
            for c in 0..3 {
                t[c * plane + i] = px[2 - c] as f32 / 255.0; // BGR page, RGB model
            }
        }
        let out = self.heron.run(ort::inputs![TensorRef::from_array_view(([1usize, 3, SIDE, SIDE], &t[..]))?])?;
        let (shape, logits) = out[0].try_extract_tensor::<f32>()?;
        let (_, boxes) = out[1].try_extract_tensor::<f32>()?;
        Ok(regions(logits, boxes, shape[1] as usize, shape[2] as usize, page.w, page.h))
    }

    /// SLANet_plus on one table crop: the structure tokens (between `<html><body><table>` and its end) and one box
    /// (4 corners, the crop's pixels) per cell start, all-zero boxes dropped as rapid-table drops them.
    pub fn structure(&mut self, crop: &Img) -> ort::Result<(Vec<String>, Vec<[f32; 8]>)> {
        let (h, w) = (crop.h, crop.w);
        let ratio = SLANET as f64 / h.max(w) as f64;
        let (rh, rw) = (((h as f64 * ratio) as usize).max(1), ((w as f64 * ratio) as usize).max(1));
        let r = cvimg::resize_linear(crop, rw, rh);
        let plane = SLANET * SLANET;
        let mut t = vec![0f32; 3 * plane];
        for y in 0..rh {
            for x in 0..rw {
                for c in 0..3 {
                    // float32 v * (1 / 255), then float64 - mean, / std, stored as float32
                    let v = (r.d[(y * rw + x) * 3 + c] as f32 * (1.0 / 255.0) as f32) as f64;
                    t[c * plane + y * SLANET + x] = ((v - MEAN[c]) / STD[c]) as f32;
                }
            }
        }
        let out = self.slanet.run(ort::inputs![TensorRef::from_array_view(([1usize, 3, SLANET, SLANET], &t[..]))?])?;
        let (_, bbox) = out[0].try_extract_tensor::<f32>()?;
        let (shape, probs) = out[1].try_extract_tensor::<f32>()?;
        Ok(decode(&self.tokens, probs, bbox, shape[1] as usize, shape[2] as usize, w, h))
    }

    /// Blocks and tables for `lines` on `page`; at most `max_tables` tables (the best scored) are read. None past `until`.
    pub fn read(
        &mut self,
        page: &Img,
        lines: &[Line],
        max_tables: usize,
        until: Option<Instant>,
    ) -> ort::Result<Option<Layout>> {
        let late = || until.is_some_and(|u| Instant::now() >= u);
        if late() {
            return Ok(None);
        }
        let regions = self.regions(page)?;
        let blocks = blocks(lines, &regions, page.h);
        let mut tables = vec![];
        for r in regions.iter().filter(|r| r.label == TABLE) {
            if tables.len() == max_tables {
                break;
            }
            let Some((x0, y0, crop_w, crop_h)) = crop_rect(r.bbox, page.w, page.h) else { continue };
            let inside = lines_in(lines, [x0, y0, x0 + crop_w, y0 + crop_h]);
            if inside.is_empty() {
                continue; // rapid-table reads no table without text
            }
            if late() {
                return Ok(None);
            }
            let crop = cut(page, x0, y0, crop_w, crop_h);
            let (tokens, cells) = self.structure(&crop)?;
            let texts: Vec<&str> = inside.iter().map(|&i| lines[i].text.as_str()).collect();
            let boxes = ocr_boxes(lines, &inside, x0, y0, crop_w, crop_h);
            if let Some(t) = table(&tokens, &cells, &boxes, &texts, x0, y0) {
                tables.push((r.bbox, t));
            }
        }
        // reading order, like the blocks
        tables.sort_by(|a, b| (a.0[1], a.0[0]).partial_cmp(&(b.0[1], b.0[0])).unwrap_or(Equal));
        let mut tables: Vec<Table> = tables.into_iter().map(|(b, t)| Table { bbox: b.map(f64::from), ..t }).collect();
        // answers: boxes clipped to the page and rounded to 0.1 px, scores to 0.0001, as the lines are
        let fit = |b: &mut [f64; 4]| {
            for (k, v) in b.iter_mut().enumerate() {
                *v = py::round(v.clamp(0.0, if k % 2 == 0 { page.w } else { page.h } as f64), 1);
            }
        };
        let mut blocks = blocks;
        for b in &mut blocks {
            fit(&mut b.bbox);
            b.score = b.score.map(|s| py::round(s, 4));
        }
        for t in &mut tables {
            fit(&mut t.bbox);
            t.cells.iter_mut().filter_map(|c| c.bbox.as_mut()).for_each(fit);
        }
        Ok(Some(Layout { blocks, tables }))
    }
}

/// TableLabelDecode's dictionary: the model's tokens, `<td></td>` added and `<td>` removed (merge_no_span_structure),
/// then "sos" first and "eos" last.
fn tokens(chars: &str) -> Vec<String> {
    let mut t: Vec<String> = chars.lines().map(String::from).collect();
    if !t.iter().any(|s| s == "<td></td>") {
        t.push("<td></td>".into());
    }
    if let Some(i) = t.iter().position(|s| s == "<td>") {
        t.remove(i);
    }
    t.insert(0, "sos".into());
    t.push("eos".into());
    t
}

/// Heron's post-processing: sigmoid of every (query, class) logit, the `queries` best in descending order, kept while
/// at least 0.5; boxes (cx, cy, w, h relative) scaled to the page, in float32 as numpy computes them.
pub fn regions(logits: &[f32], boxes: &[f32], queries: usize, classes: usize, w: usize, h: usize) -> Vec<Region> {
    let p: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let (w, h) = (w as f32, h as f32);
    order
        .into_iter()
        .take(queries)
        .take_while(|&i| p[i] >= MIN_SCORE)
        .map(|i| {
            let b = &boxes[i / classes * 4..][..4];
            let (cx, cy, bw, bh) = (b[0], b[1], b[2], b[3]);
            Region {
                label: i % classes,
                score: p[i],
                bbox: [(cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h],
            }
        })
        .collect()
}

/// A line's box as (x0, y0, x1, y1) and its centre (the mean of its corners).
fn extent(l: &Line) -> ([f64; 4], f64, f64) {
    let xs: Vec<f64> = l.bbox.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = l.bbox.iter().map(|p| p[1]).collect();
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ([min(&xs), min(&ys), max(&xs), max(&ys)], py::mean(&xs), py::mean(&ys))
}

/// Each line in the smallest region holding its centre (the first of equal ones), or a block of its own; blocks by
/// their top edge, then their left edge; lines in a block by their top edge to 1/200 of the page, then left edge.
pub fn blocks(lines: &[Line], regions: &[Region], page_h: usize) -> Vec<Block> {
    let area = |b: &[f32; 4]| (b[2] as f64 - b[0] as f64) * (b[3] as f64 - b[1] as f64);
    let mut held: Vec<Vec<usize>> = vec![vec![]; regions.len()];
    let mut out: Vec<Block> = regions
        .iter()
        .map(|r| Block {
            kind: LABELS[r.label],
            bbox: r.bbox.map(f64::from),
            score: Some(r.score as f64),
            lines: vec![],
        })
        .collect();
    for (i, l) in lines.iter().enumerate() {
        let (b, cx, cy) = extent(l);
        let host = regions
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                let rb = r.bbox.map(f64::from);
                rb[0] <= cx && cx <= rb[2] && rb[1] <= cy && cy <= rb[3]
            })
            .fold(None, |best: Option<(usize, f64)>, (k, r)| match best {
                Some((_, a)) if a <= area(&r.bbox) => best,
                _ => Some((k, area(&r.bbox))),
            });
        match host {
            Some((k, _)) => held[k].push(i),
            None => out.push(Block { kind: "text", bbox: b, score: None, lines: vec![i] }),
        }
    }
    for (block, mut ls) in out.iter_mut().zip(held) {
        let key = |&i: &usize| {
            let (b, _, _) = extent(&lines[i]);
            ((b[1] / page_h as f64 * 200.0).round_ties_even(), b[0])
        };
        ls.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(Equal));
        block.lines = ls;
    }
    out.sort_by(|a, b| (a.bbox[1], a.bbox[0]).partial_cmp(&(b.bbox[1], b.bbox[0])).unwrap_or(Equal));
    out
}

/// A table region padded by 4 px and clipped to the page, as (x0, y0, width, height); None under 8 px either way.
fn crop_rect(b: [f32; 4], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let t = |v: f32| v.trunc() as i64; // Python's int()
    let (x0, y0) = ((t(b[0]) - CROP_PAD).max(0), (t(b[1]) - CROP_PAD).max(0));
    let (x1, y1) = ((t(b[2]) + CROP_PAD).min(w as i64), (t(b[3]) + CROP_PAD).min(h as i64));
    if x1 - x0 < MIN_CROP || y1 - y0 < MIN_CROP {
        return None;
    }
    Some((x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize))
}

/// The lines whose centre is in `r` grown by 2 px, in page order.
fn lines_in(lines: &[Line], r: [usize; 4]) -> Vec<usize> {
    let r = r.map(|v| v as f64);
    (0..lines.len())
        .filter(|&i| {
            let (_, cx, cy) = extent(&lines[i]);
            r[0] - LINE_PAD <= cx && cx <= r[2] + LINE_PAD && r[1] - LINE_PAD <= cy && cy <= r[3] + LINE_PAD
        })
        .collect()
}

/// rapid-table's format_ocr_results: each line's box in the crop (float32), as (x0, y0, x1, y1) clipped to it.
fn ocr_boxes(lines: &[Line], inside: &[usize], x0: usize, y0: usize, w: usize, h: usize) -> Vec<[f64; 4]> {
    inside
        .iter()
        .map(|&i| {
            let p = lines[i].bbox.map(|[x, y]| [(x - x0 as f64) as f32, (y - y0 as f64) as f32]);
            let (mut a, mut b) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
            for q in p {
                for k in 0..2 {
                    a[k] = a[k].min(q[k]);
                    b[k] = b[k].max(q[k]);
                }
            }
            [a[0].max(0.0) as f64, a[1].max(0.0) as f64, (b[0] as f64).min(w as f64), (b[1] as f64).min(h as f64)]
        })
        .collect()
}

fn cut(p: &Img, x0: usize, y0: usize, w: usize, h: usize) -> Img {
    let mut out = Img::new(w, h, p.c);
    for y in 0..h {
        out.d[y * w * p.c..][..w * p.c].copy_from_slice(&p.d[((y0 + y) * p.w + x0) * p.c..][..w * p.c]);
    }
    out
}

/// TableLabelDecode.decode for one crop of `w` x `h`: tokens until "eos", and the box of each cell start, scaled to
/// the crop (rescale_cell_bboxes for SLANet_plus), all-zero ones dropped.
pub fn decode(
    tokens: &[String],
    probs: &[f32],
    bbox: &[f32],
    steps: usize,
    classes: usize,
    w: usize,
    h: usize,
) -> (Vec<String>, Vec<[f32; 8]>) {
    let (end, beg) = (tokens.iter().rposition(|t| t == "eos"), tokens.iter().rposition(|t| t == "sos"));
    let (mut out, mut cells) = (vec![], vec![]);
    for s in 0..steps {
        let row = &probs[s * classes..][..classes];
        let k = row.iter().enumerate().fold(0, |m, (k, &v)| if v > row[m] { k } else { m });
        if s > 0 && Some(k) == end {
            break;
        }
        if Some(k) == end || Some(k) == beg {
            continue;
        }
        let t = &tokens[k];
        if matches!(t.as_str(), "<td>" | "<td" | "<td></td>") {
            let mut b = [0f32; 8];
            for (j, v) in bbox[s * 8..][..8].iter().enumerate() {
                b[j] = (*v as f64 * if j % 2 == 0 { w as f64 } else { h as f64 }) as f32;
            }
            cells.push(b);
        }
        out.push(t.clone());
    }
    let ratio = (SLANET as f64 / h as f64).min(SLANET as f64 / w as f64);
    let (wr, hr) = ((SLANET as f64 / (w as f64 * ratio)) as f32, (SLANET as f64 / (h as f64 * ratio)) as f32);
    for b in &mut cells {
        for (j, v) in b.iter_mut().enumerate() {
            *v *= if j % 2 == 0 { wr } else { hr };
        }
    }
    cells.retain(|b| b.iter().any(|&v| v != 0.0));
    (out, cells)
}

/// The structure, the cells and the OCR lines (`boxes` in the crop, `texts`) as a table placed at (x0, y0) on the
/// page: rapid-table's TableMatch (filter_ocr_result, match_result, get_pred_html) and its logic points. None when
/// the model found no cell.
pub fn table(
    tokens: &[String],
    cells: &[[f32; 8]],
    boxes: &[[f64; 4]],
    texts: &[&str],
    x0: usize,
    y0: usize,
) -> Option<Table> {
    if cells.is_empty() {
        return None;
    }
    let cell_boxes: Vec<[f32; 4]> = cells
        .iter()
        .map(|c| {
            let (xs, ys) = ([c[0], c[2], c[4], c[6]], [c[1], c[3], c[5], c[7]]);
            let min = |v: [f32; 4]| v.into_iter().fold(f32::INFINITY, f32::min);
            let max = |v: [f32; 4]| v.into_iter().fold(f32::NEG_INFINITY, f32::max);
            [min(xs), min(ys), max(xs), max(ys)]
        })
        .collect();
    // filter_ocr_result: lines wholly above the highest cell are left out
    let top = cell_boxes.iter().flat_map(|b| [b[1], b[3]]).fold(f32::INFINITY, f32::min) as f64;
    let kept: Vec<usize> = (0..boxes.len()).filter(|&i| boxes[i][1].max(boxes[i][3]) >= top).collect();
    let matched = match_lines(&cell_boxes, &kept.iter().map(|&i| boxes[i]).collect::<Vec<_>>());
    let texts: Vec<&str> = kept.iter().map(|&i| texts[i]).collect();

    let logic = logic_points(tokens);
    // get_pred_html
    let (mut html, mut cell_texts) = (String::from("<table>"), vec![]);
    for tok in tokens {
        if !tok.contains("</td>") {
            if !matches!(tok.as_str(), "<thead>" | "</thead>" | "<tbody>" | "</tbody>") {
                html.push_str(tok);
            }
            continue;
        }
        if tok == "<td></td>" {
            html.push_str("<td>");
        }
        let (text, bold) = cell_text(matched.get(&cell_texts.len()).map(Vec::as_slice).unwrap_or(&[]), &texts);
        html.push_str(if bold { "<b>" } else { "" });
        html.push_str(&escape(&text));
        html.push_str(if bold { "</b>" } else { "" });
        html.push_str(if tok == "<td></td>" { "</td>" } else { tok });
        cell_texts.push(text);
    }
    html.push_str("</table>");

    let cells: Vec<Cell> = logic
        .iter()
        .zip(cell_texts)
        .enumerate()
        .map(|(k, (&(row, col, rowspan, colspan), text))| {
            let bbox = cell_boxes.get(k).map(|b| {
                [b[0] as f64 + x0 as f64, b[1] as f64 + y0 as f64, b[2] as f64 + x0 as f64, b[3] as f64 + y0 as f64]
            });
            Cell { row, col, rowspan, colspan, bbox, text }
        })
        .collect();
    let rows = cells.iter().map(|c| c.row + c.rowspan).max().unwrap_or(0);
    let cols = cells.iter().map(|c| c.col + c.colspan).max().unwrap_or(0);
    let markdown = markdown(&cells, rows, cols);
    Some(Table { bbox: [0.0; 4], rows, cols, cells, html, markdown })
}

/// decode_one_logic_points: (row, col, rowspan, colspan) of each cell, in token order.
fn logic_points(tokens: &[String]) -> Vec<(usize, usize, usize, usize)> {
    let (mut out, mut taken) = (vec![], std::collections::HashSet::new());
    let (mut row, mut col, mut i) = (0, 0, 0);
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "<tr>" {
            col = 0;
        } else if tok == "</tr>" {
            row += 1;
        } else if tok.starts_with("<td") {
            let (mut rowspan, mut colspan) = (1, 1);
            if tok != "<td></td>" {
                i += 1;
                while i < tokens.len() && !tokens[i].starts_with('>') {
                    let n = tokens[i].split('=').nth(1).and_then(|v| v.trim_matches(['"', '\'']).parse().ok());
                    if tokens[i].contains("colspan=") {
                        colspan = n.unwrap_or(1usize).max(1);
                    } else if tokens[i].contains("rowspan=") {
                        rowspan = n.unwrap_or(1usize).max(1);
                    }
                    i += 1;
                }
            }
            while taken.contains(&(row, col)) {
                col += 1;
            }
            out.push((row, col, rowspan, colspan));
            for r in row..row + rowspan {
                for c in col..col + colspan {
                    taken.insert((r, c));
                }
            }
            col += colspan;
        }
        i += 1;
    }
    out
}

/// match_result: each OCR line to the cell of highest IoU, then least distance (the first of equal ones); lines
/// touching no cell are left out. Cell index -> line indexes.
fn match_lines(cells: &[[f32; 4]], boxes: &[[f64; 4]]) -> std::collections::HashMap<usize, Vec<usize>> {
    let min_iou = 0.1f64.powf(8.0);
    let mut matched: std::collections::HashMap<usize, Vec<usize>> = Default::default();
    for (i, g) in boxes.iter().enumerate() {
        let best = cells.iter().enumerate().map(|(j, c)| (1.0 - iou(g, c), distance(g, c), j)).fold(
            None,
            |m: Option<(f64, f64, usize)>, d| match m {
                Some(m) if (m.0, m.1) <= (d.0, d.1) => Some(m),
                _ => Some(d),
            },
        );
        if let Some((d_iou, _, j)) = best {
            if d_iou < 1.0 - min_iou {
                matched.entry(j).or_default().push(i);
            }
        }
    }
    matched
}

fn distance(a: &[f64; 4], b: &[f32; 4]) -> f64 {
    let b = b.map(f64::from);
    let d = [(b[0] - a[0]).abs(), (b[1] - a[1]).abs(), (b[2] - a[2]).abs(), (b[3] - a[3]).abs()];
    d[0] + d[1] + d[2] + d[3] + (d[0] + d[1]).min(d[2] + d[3])
}

/// compute_iou with numpy's types: the cell's own sums in float32, anything that mixes in the line's float64.
fn iou(a: &[f64; 4], b: &[f32; 4]) -> f64 {
    #[derive(Clone, Copy)]
    enum N {
        F32(f32),
        F64(f64),
    }
    let v = |n: N| match n {
        N::F32(x) => x as f64,
        N::F64(x) => x,
    };
    let sub = |x: N, y: N| match (x, y) {
        (N::F32(x), N::F32(y)) => N::F32(x - y),
        _ => N::F64(v(x) - v(y)),
    };
    let mul = |x: N, y: N| match (x, y) {
        (N::F32(x), N::F32(y)) => N::F32(x * y),
        _ => N::F64(v(x) * v(y)),
    };
    // Python's max/min of two numbers: the first unless the second is strictly greater/smaller
    let max = |x: N, y: N| if v(y) > v(x) { y } else { x };
    let min = |x: N, y: N| if v(y) < v(x) { y } else { x };
    let (a, b) = (a.map(N::F64), b.map(N::F32));
    let s1 = mul(sub(a[2], a[0]), sub(a[3], a[1]));
    let s2 = mul(sub(b[2], b[0]), sub(b[3], b[1]));
    let sum = v(s1) + v(s2);
    let (left, right) = (max(a[1], b[1]), min(a[3], b[3]));
    let (top, bottom) = (max(a[0], b[0]), min(a[2], b[2]));
    if v(left) >= v(right) || v(top) >= v(bottom) {
        return 0.0;
    }
    let inter = v(mul(sub(right, left), sub(bottom, top)));
    inter / (sum - inter)
}

/// get_pred_html's text for one cell: (the text, whether rapid-table wraps it in <b>).
fn cell_text(idx: &[usize], texts: &[&str]) -> (String, bool) {
    let many = idx.len() > 1;
    let bold = many && texts[idx[0]] == "<b>";
    let mut out = String::new();
    for (k, &i) in idx.iter().enumerate() {
        let mut c: String = texts[i].to_string();
        if many {
            if c.is_empty() {
                continue;
            }
            if c.starts_with(' ') {
                c.remove(0);
            }
            if c.contains("<b>") {
                c = c.chars().skip(3).collect();
            }
            if c.contains("</b>") {
                let n = c.chars().count().saturating_sub(4);
                c = c.chars().take(n).collect();
            }
            if c.is_empty() {
                continue;
            }
            if k != idx.len() - 1 && !c.ends_with(' ') {
                c.push(' ');
            }
        }
        out.push_str(&c);
    }
    (out, bold)
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// A GitHub-style Markdown table: the first row as the header, a spanned cell's text in its first slot only.
pub fn markdown(cells: &[Cell], rows: usize, cols: usize) -> String {
    if rows == 0 || cols == 0 {
        return String::new();
    }
    let mut grid = vec![vec![String::new(); cols]; rows];
    for c in cells {
        grid[c.row][c.col] = c.text.split_whitespace().collect::<Vec<_>>().join(" ").replace('|', "\\|");
    }
    let line = |r: &[String]| format!("| {} |", r.join(" | "));
    let mut out = vec![line(&grid[0]), line(&vec!["---".to_string(); cols])];
    out.extend(grid[1..].iter().map(|r| line(r)));
    out.join("\n")
}

/// Pillow's Image.resize(size, BILINEAR) on 8-bit pixels (Resample.c): a triangle filter widened by the scale
/// (antialiased), coefficients in fixed point (22 bits), the horizontal pass, then the vertical one.
pub fn pil_bilinear(src: &Img, dw: usize, dh: usize) -> Img {
    const BITS: u32 = 22;
    // precompute_coeffs + normalize_coeffs_8bpc: per output pixel, (first input pixel, its weights)
    let coeffs = |n_in: usize, n_out: usize| -> Vec<(usize, Vec<i32>)> {
        let scale = n_in as f64 / n_out as f64;
        let fscale = scale.max(1.0);
        let (support, ss) = (fscale, 1.0 / fscale); // bilinear support 1.0
        (0..n_out)
            .map(|o| {
                let center = (o as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize; // (int): towards zero
                let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
                let w: Vec<f64> = (xmin..xmax)
                    .map(|x| {
                        let t = ((x as f64 - center + 0.5) * ss).abs();
                        if t < 1.0 {
                            1.0 - t
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let ww: f64 = w.iter().sum();
                let k = w
                    .iter()
                    .map(|&v| {
                        let v = if ww != 0.0 { v / ww } else { v };
                        let f = v * (1u32 << BITS) as f64;
                        (if v < 0.0 { -0.5 + f } else { 0.5 + f }) as i32
                    })
                    .collect();
                (xmin, k)
            })
            .collect()
    };
    let clip8 = |v: i32| -> u8 {
        if v >= (1 << BITS << 8) {
            255
        } else if v <= 0 {
            0
        } else {
            (v >> BITS) as u8
        }
    };
    let c = src.c;
    let mut tmp = src.clone();
    if dw != src.w {
        let k = coeffs(src.w, dw);
        tmp = Img::new(dw, src.h, c);
        for y in 0..src.h {
            let row = &src.d[y * src.w * c..][..src.w * c];
            for (x, (x0, w)) in k.iter().enumerate() {
                for ch in 0..c {
                    let mut ss: i32 = 1 << (BITS - 1);
                    for (i, &wi) in w.iter().enumerate() {
                        ss = ss.wrapping_add((row[(x0 + i) * c + ch] as i32).wrapping_mul(wi));
                    }
                    tmp.d[(y * dw + x) * c + ch] = clip8(ss);
                }
            }
        }
    }
    if dh == tmp.h {
        return tmp;
    }
    let k = coeffs(tmp.h, dh);
    let mut out = Img::new(tmp.w, dh, c);
    let stride = tmp.w * c;
    for (y, (y0, w)) in k.iter().enumerate() {
        for x in 0..stride {
            let mut ss: i32 = 1 << (BITS - 1);
            for (i, &wi) in w.iter().enumerate() {
                ss = ss.wrapping_add((tmp.d[(y0 + i) * stride + x] as i32).wrapping_mul(wi));
            }
            out.d[y * stride + x] = clip8(ss);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(x0: f64, y0: f64, x1: f64, y1: f64, text: &str) -> Line {
        Line { text: text.into(), bbox: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], score: 0.9 }
    }

    #[test]
    fn resize_is_pillows_bilinear() {
        #[rustfmt::skip]
        let src = [168, 229, 184, 171, 238, 171, 20, 206, 245, 153, 204, 5, 37, 53, 213, 206, 192, 173, 6, 120, 63, 96,
            236, 131, 118, 4, 87, 161, 124, 71, 42, 73, 237, 16, 194, 250, 10, 103, 206, 13, 143, 2, 38, 71, 133, 118,
            36, 98, 196, 35, 57, 146, 50, 179, 145, 104, 206, 53, 141, 33, 181, 39, 151, 11, 180, 138, 66, 0, 165, 98,
            123, 12, 144, 184, 24, 38, 129, 1, 202, 255, 85, 54, 228, 48, 127, 169, 1, 167, 109, 247, 16, 192, 78, 220,
            8, 60, 189, 181, 64, 72, 8, 185, 88, 111, 191];
        let img = Img { w: 7, h: 5, c: 3, d: src.to_vec() };
        // Image.fromarray(src).resize(size, Image.BILINEAR), Pillow 13.0.0
        let down = [119, 134, 130, 97, 121, 153, 68, 132, 132, 89, 100, 117, 130, 112, 79, 107, 144, 105];
        assert_eq!(pil_bilinear(&img, 3, 2).d, down);
        #[rustfmt::skip]
        let wide = [137, 232, 161, 148, 138, 135, 80, 171, 170, 105, 148, 104, 28, 113, 229, 122, 154, 187, 9, 130,
            37, 45, 132, 134, 106, 21, 110, 166, 74, 50, 122, 85, 157, 93, 130, 170, 77, 158, 83, 115, 104, 95, 77, 174,
            60, 124, 62, 212, 51, 162, 50, 187, 83, 45, 124, 159, 37, 128, 114, 142, 73, 161, 130];
        assert_eq!(pil_bilinear(&img, 7, 3).d, wide);
        let up = pil_bilinear(&img, 11, 9);
        assert_eq!(
            (up.w, up.h, &up.d[..12]),
            (11, 9, &[168, 229, 184, 169, 233, 178, 157, 235, 178, 61, 215, 225][..])
        );
        assert_eq!(&up.d[up.d.len() - 5..], [64, 188, 88, 111, 191]);
    }

    #[test]
    fn regions_are_the_best_pairs_from_half() {
        // 2 queries x 3 classes; sigmoid: 0.5, 0.881, 0.0067 / 0.953, 0.269, 0.525
        let logits = [0.0, 2.0, -5.0, 3.0, -1.0, 0.1];
        let boxes = [0.5, 0.5, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5];
        let r = regions(&logits, &boxes, 2, 3, 100, 200);
        assert_eq!(r.iter().map(|r| r.label).collect::<Vec<_>>(), [0, 1]); // query 1 class 0, query 0 class 1
        assert_eq!(r[1].bbox, [37.5, 50.0, 62.5, 150.0]);
        assert_eq!(r[0].bbox, [0.0, 0.0, 50.0, 100.0]);
        let r = regions(&logits, &boxes, 6, 3, 100, 200);
        assert_eq!(r.len(), 4); // 0.5 is kept, 0.269 is not
    }

    #[test]
    fn lines_go_to_the_smallest_region_holding_their_centre() {
        let region = |label, bbox| Region { label, score: 0.9, bbox };
        let regions = [region(9, [0.0, 0.0, 100.0, 100.0]), region(7, [10.0, 10.0, 50.0, 30.0])];
        let lines = [
            line(12.0, 15.0, 28.0, 25.0, "head"),     // in both: the smaller
            line(60.0, 80.0, 80.0, 90.0, "lower"),    // the big one, second row
            line(60.0, 40.0, 90.0, 50.0, "upper"),    // the big one, first row
            line(150.0, 5.0, 190.0, 15.0, "outside"), // none: a block of its own
        ];
        let b = blocks(&lines, &regions, 300);
        let got: Vec<(&str, Option<f64>, Vec<usize>)> = b.iter().map(|b| (b.kind, b.score, b.lines.clone())).collect();
        let s = Some(0.8999999761581421);
        assert_eq!(got, [("text", s, vec![2, 1]), ("text", None, vec![3]), ("section_header", s, vec![0])]);
        assert_eq!(b[1].bbox, [150.0, 5.0, 190.0, 15.0]);
    }

    #[test]
    fn a_region_with_no_number_is_ordered_not_a_panic() {
        let regions = [Region { label: 9, score: 0.9, bbox: [f32::NAN, f32::NAN, 100.0, 100.0] }];
        let lines = [line(150.0, 5.0, 190.0, 15.0, "a"), line(150.0, 40.0, 190.0, 50.0, "b")];
        assert_eq!(blocks(&lines, &regions, 300).len(), 3);
    }

    #[test]
    fn slanet_tokens_and_boxes() {
        let t = tokens("<tr>\n<td>\n</tr>");
        assert_eq!(t, ["sos", "<tr>", "</tr>", "<td></td>", "eos"]);
        // steps: sos (skipped), <tr>, <td></td>, <td></td> with an all-zero box (dropped), </tr>, eos, then ignored
        let seq = [0, 1, 3, 3, 2, 4, 1];
        let mut probs = vec![0f32; seq.len() * 5];
        seq.iter().enumerate().for_each(|(s, &k)| probs[s * 5 + k] = 1.0);
        let mut bbox = vec![0f32; seq.len() * 8];
        bbox[2 * 8..3 * 8].copy_from_slice(&[0.125, 0.25, 0.375, 0.25, 0.375, 0.5, 0.125, 0.5]);
        let (tok, cells) = decode(&t, &probs, &bbox, seq.len(), 5, 100, 50);
        assert_eq!(tok, ["<tr>", "<td></td>", "<td></td>", "</tr>"]);
        // x * 100, y * 50, then back from the padded square: y * 2 for a crop twice as wide as high
        assert_eq!(cells, [[12.5, 25.0, 37.5, 25.0, 37.5, 50.0, 12.5, 50.0]]);
    }

    #[test]
    fn table_cells_html_and_markdown() {
        let s = |v: &[&str]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        let tokens = s(&[
            "<thead>",
            "<tr>",
            "<td",
            " colspan=\"2\"",
            ">",
            "</td>",
            "</tr>",
            "</thead>",
            "<tbody>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</tbody>",
        ]);
        let rect = |x0: f32, y0: f32, x1: f32, y1: f32| [x0, y0, x1, y0, x1, y1, x0, y1];
        let cells = [rect(0.0, 10.0, 100.0, 30.0), rect(0.0, 30.0, 50.0, 50.0), rect(50.0, 30.0, 100.0, 50.0)];
        let boxes = [
            [5.0, 12.0, 90.0, 28.0],
            [5.0, 32.0, 40.0, 48.0],
            [55.0, 32.0, 70.0, 48.0],
            [72.0, 32.0, 95.0, 48.0],
            [5.0, 0.0, 90.0, 8.0],
        ];
        let texts = ["Title", "a<b", "b1", "b2", "above the table"];
        let t = table(&tokens, &cells, &boxes, &texts, 100, 200).unwrap();
        assert_eq!(
            t.html,
            "<table><tr><td colspan=\"2\">Title</td></tr><tr><td>a&lt;b</td><td>b1 b2</td></tr></table>"
        );
        let got: Vec<_> = t.cells.iter().map(|c| (c.row, c.col, c.rowspan, c.colspan, c.text.as_str())).collect();
        assert_eq!(got, [(0, 0, 1, 2, "Title"), (1, 0, 1, 1, "a<b"), (1, 1, 1, 1, "b1 b2")]);
        assert_eq!(t.cells[2].bbox, Some([150.0, 230.0, 200.0, 250.0]));
        assert_eq!((t.rows, t.cols), (2, 2));
        assert_eq!(t.markdown, "| Title |  |\n| --- | --- |\n| a<b | b1 b2 |");
        assert!(table(&tokens, &[], &boxes, &texts, 0, 0).is_none());
    }

    #[test]
    fn markdown_escapes_pipes() {
        let c = Cell { row: 0, col: 0, rowspan: 1, colspan: 1, bbox: None, text: "a|b\nc".into() };
        assert_eq!(markdown(&[c], 1, 1), "| a\\|b c |\n| --- |");
    }

    #[test]
    fn table_crops_are_padded_and_clipped() {
        assert_eq!(crop_rect([10.7, -3.2, 50.2, 40.9], 48, 100), Some((6, 0, 42, 44)));
        assert_eq!(crop_rect([10.0, 10.0, 11.0, 30.0], 48, 100), Some((6, 6, 9, 28)));
        assert_eq!(crop_rect([0.0, 0.0, 2.0, 30.0], 48, 100), None); // 6 px wide
    }
}
