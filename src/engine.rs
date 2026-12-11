//! RapidOCR 3.10's pipeline with the settings below, step for step (rapidocr/main.py, ch_ppocr_det, ch_ppocr_rec,
//! utils/process_img.py), so the readings, boxes and scores are the ones the Python reference gave:
//!   preprocess_img      min side 30, max side 4000 (resize_image_within_bounds)
//!   vertical padding    pages 30 px high or less, or over 8:1 wide, get black bars above and below
//!   detector            limit_type min 64 (or max OCRBLAZE_DET_MAX_SIDE), tiled (tiled.rs), DBPostProcess (cvgeom)
//!   crop                get_rotate_crop_image per box
//!   recogniser          crops in np.argsort order of width/height, batches of 6 padded to the batch's widest
//!   output              boxes back to the page (padding off, ratio), empty texts dropped
use std::borrow::Cow;
use std::time::Instant;

use ort::{session::Session, value::TensorRef};

use crate::{cvgeom, cvimg, py, tiled::Tiled, Img};

const MIN_SIDE: usize = 30; // Global.min_side_len
const MAX_SIDE: usize = 4000; // Global.max_side_len (the Python reference)
const PAD_MIN_HEIGHT: usize = 30; // Global.min_height
const PAD_RATIO: f64 = 8.0; // Global.width_height_ratio
const REC_H: usize = 48;
const REC_W: usize = 320;
const REC_BATCH: usize = 6;
const REC_COLS: usize = 2400; // columns per recogniser run: 6 lines up to 400 px wide, ~20 MiB of tensors

pub struct Line {
    pub text: String,
    pub bbox: [[f64; 2]; 4],
    pub score: f64,
}

pub struct Engine {
    pub det: Tiled,
    pub rec: Session,
    pub chars: Vec<String>,
    /// OCRBLAZE_DET_MAX_SIDE: 0 = limit_type min 64 (the Python reference's default), else limit_type max at this side
    pub det_max_side: usize,
}

/// int(round(v / 32) * 32): Python's round, ties to even.
fn to32(v: usize) -> usize {
    ((v as f64 / 32.0).round_ties_even() * 32.0) as usize
}

/// reduce_max_side / increase_min_side: (image, ratio_h, ratio_w).
fn bounds(img: &Img) -> (Cow<'_, Img>, f64, f64) {
    let (mut img, mut rh, mut rw) = (Cow::Borrowed(img), 1.0, 1.0);
    let (h, w) = (img.h, img.w);
    if h.max(w) > MAX_SIDE {
        let ratio = MAX_SIDE as f64 / if h > w { h as f64 } else { w as f64 };
        let (nh, nw) = (to32((h as f64 * ratio) as usize), to32((w as f64 * ratio) as usize));
        img = Cow::Owned(cvimg::resize_linear(&img, nw, nh));
        (rh, rw) = (h as f64 / nh as f64, w as f64 / nw as f64);
    }
    let (h, w) = (img.h, img.w);
    if h.min(w) < MIN_SIDE {
        let ratio = MIN_SIDE as f64 / if h < w { h as f64 } else { w as f64 };
        let (nh, nw) = (to32((h as f64 * ratio) as usize), to32((w as f64 * ratio) as usize));
        img = Cow::Owned(cvimg::resize_linear(&img, nw, nh));
        // RapidOCR keeps only this step's ratios
        (rh, rw) = (h as f64 / nh as f64, w as f64 / nw as f64);
    }
    (img, rh, rw)
}

/// apply_vertical_padding: (image, top).
fn pad(img: Cow<'_, Img>) -> (Cow<'_, Img>, usize) {
    let (h, w) = (img.h, img.w);
    if h > PAD_MIN_HEIGHT && w as f64 / h as f64 <= PAD_RATIO {
        return (img, 0);
    }
    let new_h = ((w as f64 / PAD_RATIO) as usize).max(PAD_MIN_HEIGHT) * 2;
    let top = new_h.abs_diff(h) / 2;
    let mut d = vec![0u8; w * (h + 2 * top) * 3];
    d[top * w * 3..(top + h) * w * 3].copy_from_slice(&img.d);
    (Cow::Owned(Img { w, h: h + 2 * top, c: 3, d }), top)
}

impl Engine {
    /// The page's lines: text, box in the page's pixels (rounded to 0.1 like the Python reference), score (rounded to 0.0001).
    /// `red`: the detector sees the page's red channel alone; the lines are still cut from the page as it is.
    pub fn read(&mut self, page: &Img, red: bool) -> ort::Result<Vec<Line>> {
        Ok(self.read_until(page, red, None)?.unwrap_or_default())
    }

    /// [`Engine::read`], given up past `until`: `None`. The clock is looked at after the detector and before each
    /// group of lines the recogniser reads (at most a few hundred milliseconds apart), so a page of a thousand lines
    /// ends near `until` rather than after them all.
    pub fn read_until(&mut self, page: &Img, red: bool, until: Option<Instant>) -> ort::Result<Option<Vec<Line>>> {
        let (img, ratio_h, ratio_w) = bounds(page);
        let (img, top) = pad(img);
        let boxes = if red {
            let mut finder = img.clone().into_owned();
            finder.red_only();
            self.detect(&finder)?
        } else {
            self.detect(&img)?
        };
        if boxes.is_empty() {
            return Ok(Some(vec![]));
        }
        let crops: Vec<Img> = boxes.iter().map(|b| cvimg::get_rotate_crop_image(&img, *b)).collect();
        let Some(texts) = self.recognise(&crops, until)? else { return Ok(None) };
        drop(crops);
        let (ow, oh) = (page.w as f32, page.h as f32);
        Ok(Some(
            boxes
                .iter()
                .zip(texts)
                .filter(|(_, (t, _))| !t.chars().all(py::isspace))
                .map(|(b, (text, score))| {
                    // map_boxes_to_original, in float32 like the numpy array: padding off, then the preprocess ratio
                    let bx = b.map(|[x, y]| {
                        let (x, y) = (x * ratio_w as f32, (y - top as f32) * ratio_h as f32);
                        [py::round(x.clamp(0.0, ow) as f64, 1), py::round(y.clamp(0.0, oh) as f64, 1)]
                    });
                    Line { text, bbox: bx, score: py::round(score, 4) }
                })
                .collect(),
        ))
    }

    /// The recogniser alone on one crop (the Python reference's /line): (text, score rounded to 0.0001).
    pub fn line(&mut self, crop: &Img) -> ort::Result<(String, f64)> {
        let (t, s) = self.recognise(std::slice::from_ref(crop), None)?.unwrap_or_default().remove(0);
        Ok((t, py::round(s, 4)))
    }

    /// TextDetector: DetPreProcess, the detector, DBPostProcess + filter_det_res + sorted_boxes.
    fn detect(&mut self, img: &Img) -> ort::Result<Vec<[[f32; 2]; 4]>> {
        let (h, w) = (img.h, img.w);
        let ratio = if self.det_max_side > 0 {
            let s = self.det_max_side as f64;
            if h.max(w) as f64 > s {
                s / if h > w { h as f64 } else { w as f64 }
            } else {
                1.0
            }
        } else if h.min(w) < 64 {
            64.0 / if h < w { h as f64 } else { w as f64 }
        } else {
            1.0
        };
        let (rh, rw) = (to32((h as f64 * ratio) as usize), to32((w as f64 * ratio) as usize));
        if rh == 0 || rw == 0 {
            return Ok(vec![]);
        }
        // resize_linear to the same size is a copy (cv2.resize too): the detector reads the page itself then
        let r = if (rw, rh) == (w, h) { Cow::Borrowed(img) } else { Cow::Owned(cvimg::resize_linear(img, rw, rh)) };
        let prob = self.det.prob(r)?;
        Ok(cvgeom::db_boxes(&prob, rw, rh, w, h))
    }

    /// TextRecognizer + CTCLabelDecode: (text, mean confidence rounded like numpy) per crop, in the crops' order.
    /// `None` once `until` has passed.
    fn recognise(&mut self, crops: &[Img], until: Option<Instant>) -> ort::Result<Option<Vec<(String, f64)>>> {
        let ratios: Vec<f64> = crops.iter().map(|c| c.w as f64 / c.h as f64).collect();
        let order = py::argsort(&ratios);
        let mut out = vec![(String::new(), 0.0); crops.len()];
        for batch in order.chunks(REC_BATCH) {
            let max_r = batch.iter().map(|&i| ratios[i]).fold(REC_W as f64 / REC_H as f64, f64::max);
            let bw = (REC_H as f64 * max_r) as usize;
            let plane = REC_H * bw;
            // RapidOCR's batch sets the padding (bw); the model never mixes lines, so the batch runs in groups of at most
            // REC_COLS columns: six ordinary lines at once (speed), wide ones fewer at a time (memory grows with columns)
            let per = (REC_COLS / bw).clamp(1, REC_BATCH);
            for sub in batch.chunks(per) {
                if until.is_some_and(|u| Instant::now() >= u) {
                    return Ok(None);
                }
                let mut t = vec![0f32; sub.len() * 3 * plane];
                for (bi, &i) in sub.iter().enumerate() {
                    let rw = ((REC_H as f64 * ratios[i]).ceil() as usize).min(bw);
                    let r = cvimg::resize_linear(&crops[i], rw, REC_H);
                    for y in 0..REC_H {
                        for x in 0..rw {
                            for c in 0..3 {
                                // resize_norm_img, all float32: v / 255, - 0.5, / 0.5
                                t[(bi * 3 + c) * plane + y * bw + x] =
                                    (r.d[(y * rw + x) * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
                            }
                        }
                    }
                }
                let input = TensorRef::from_array_view(([sub.len(), 3, REC_H, bw], &t[..]))?;
                let res = self.rec.run(ort::inputs![input])?;
                let (shape, p) = res[0].try_extract_tensor::<f32>()?;
                let (steps, classes) = (shape[1] as usize, shape[2] as usize);
                for (bi, &i) in sub.iter().enumerate() {
                    let (mut text, mut conf, mut prev) = (String::new(), vec![], usize::MAX);
                    for s in 0..steps {
                        let row = &p[(bi * steps + s) * classes..][..classes];
                        // argmax: the first of equal maxima, like numpy
                        let (k, v) =
                            row.iter().enumerate().fold((0, row[0]), |m, (k, &v)| if v > m.1 { (k, v) } else { m });
                        if k != 0 && k != prev {
                            text.push_str(&self.chars[k]);
                            conf.push(py::round(v as f64, 5));
                        }
                        prev = k;
                    }
                    if conf.is_empty() {
                        conf.push(0.0);
                    }
                    out[i] = (text, py::np_round(py::mean(&conf), 5));
                }
            }
        }
        Ok(Some(out))
    }
}
