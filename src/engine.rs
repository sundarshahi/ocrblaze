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
        Ok(self.read_upright(page, red, until, false)?.map(|(lines, _)| lines))
    }

    /// [`Engine::read_until`]; with `orient`, the page is first put upright. Some(the clockwise turn, 0/90/180/270, that
    /// made it upright) when [`Engine::flip_gain`] is sure; the lines and boxes are then the upright page's. None when it
    /// is not sure (or `orient` is off): the page is read as it is. An upright page is read exactly as without
    /// `orient`, from the same detector pass; a turned one is turned and read again in full.
    pub fn read_upright(
        &mut self,
        page: &Img,
        red: bool,
        until: Option<Instant>,
        orient: bool,
    ) -> ort::Result<Option<(Vec<Line>, Option<u16>)>> {
        let (img, ratio_h, ratio_w) = bounds(page);
        let (img, top) = pad(img);
        let boxes = if red {
            let mut finder = img.clone().into_owned();
            finder.red_only();
            self.detect(&finder)?
        } else {
            self.detect(&img)?
        };
        let picked = if orient { orient_lines(&boxes) } else { None };
        let mut turn = None;
        if let Some((true, picked)) = &picked {
            // a quarter turn: decide before reading, since a turned page is read again
            let Some(d) = self.flip_gain(&img, &boxes, picked, None, until)? else { return Ok(None) };
            turn = upright_from(true, d);
            if turn.is_some() {
                drop(img);
                return self.read_turned(page, red, until, turn);
            }
        }
        if boxes.is_empty() {
            return Ok(Some((vec![], turn)));
        }
        let crops: Vec<Img> = boxes.iter().map(|b| cvimg::get_rotate_crop_image(&img, *b)).collect();
        let Some(texts) = self.recognise(&crops, until)? else { return Ok(None) };
        drop(crops);
        if let Some((false, picked)) = &picked {
            // most pages: the lines as read come from this read, so only their 180° copies are read again
            let Some(d) = self.flip_gain(&img, &boxes, picked, Some(&texts), until)? else { return Ok(None) };
            turn = upright_from(false, d);
            if turn == Some(180) {
                drop(img);
                return self.read_turned(page, red, until, turn);
            }
        }
        let (ow, oh) = (page.w as f32, page.h as f32);
        let lines = boxes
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
            .collect();
        Ok(Some((lines, turn)))
    }

    /// The page turned clockwise by `turn` and read, with that turn.
    fn read_turned(
        &mut self,
        page: &Img,
        red: bool,
        until: Option<Instant>,
        turn: Option<u16>,
    ) -> ort::Result<Option<(Vec<Line>, Option<u16>)>> {
        // numpy.rot90's k for a clockwise turn, as /ocr?rotate= takes it
        let up = cvimg::turn(page.clone(), [0, -1, 2, 1][usize::from(turn.unwrap_or(0) / 90)]);
        Ok(self.read_until(&up, red, until)?.map(|lines| (lines, turn)))
    }

    /// How much better the picked lines read turned 180° than as cut: their length-weighted mean gain in score, None
    /// past `until`. Mostly-tall lines mean a quarter turn (the crop turns tall lines anticlockwise, as RapidOCR does),
    /// and the gain says whether the page is also upside down. `read`: the page's lines already read, in box order, so
    /// only the turned copies are read. No orientation model: the ready ones misread Devanagari (12-13 measurement:
    /// 28-62% right), this was right on 264 of 264 pages.
    fn flip_gain(
        &mut self,
        img: &Img,
        boxes: &[[[f32; 2]; 4]],
        picked: &[(usize, f64)],
        read: Option<&[(String, f64)]>,
        until: Option<Instant>,
    ) -> ort::Result<Option<f64>> {
        let cut: Vec<Img> = picked.iter().map(|&(i, _)| cvimg::get_rotate_crop_image(img, boxes[i])).collect();
        let mut crops: Vec<Img> = cut.iter().map(|c| cvimg::turn(c.clone(), 2)).collect();
        if read.is_none() {
            crops.extend(cut);
        }
        let Some(got) = self.recognise(&crops, until)? else { return Ok(None) };
        let (mut num, mut den) = (0.0, 0.0);
        for (k, &(i, len)) in picked.iter().enumerate() {
            let as_cut = read.map_or_else(|| got[picked.len() + k].1, |r| r[i].1);
            num += len * (got[k].1 - as_cut);
            den += len;
        }
        Ok(Some(num / den))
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

/// A line counts for orientation when its long side is at least this many times its short side.
const CLEAR: f32 = 1.5;
/// Lines read twice (as cut and turned 180°) to tell upright from upside down: the longest clear ones.
const ORIENT_LINES: usize = 4;
/// Length-weighted mean score gain from turning those lines 180° needed to call the page upside down, or loss to call
/// it upright; in between the answer is "unsure". The smallest gain seen on 264 test pages was 0.107.
const ORIENT_MARGIN: f64 = 0.05;

/// The lines to read twice for [`Engine::flip_gain`]: (whether the page is a quarter turn, [(box index, long
/// side)] longest first). None with no clear line. A quarter turn when the long sides of tall clear lines outweigh
/// those of wide ones.
fn orient_lines(boxes: &[[[f32; 2]; 4]]) -> Option<(bool, Vec<(usize, f64)>)> {
    let dist = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let clear: Vec<(usize, bool, f32)> = boxes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            // the crop's own width and height (get_rotate_crop_image)
            let w = dist(p[0], p[1]).max(dist(p[2], p[3]));
            let h = dist(p[0], p[3]).max(dist(p[1], p[2]));
            (w.max(h) >= CLEAR * w.min(h) && w.min(h) > 0.0).then_some((i, h > w, w.max(h)))
        })
        .collect();
    if clear.is_empty() {
        return None;
    }
    let tall: f32 = clear.iter().filter(|c| c.1).map(|c| c.2).sum();
    let wide: f32 = clear.iter().filter(|c| !c.1).map(|c| c.2).sum();
    let quarter = tall > wide;
    let mut group: Vec<(usize, f64)> =
        clear.into_iter().filter(|c| c.1 == quarter).map(|(i, _, len)| (i, f64::from(len))).collect();
    group.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    group.truncate(ORIENT_LINES);
    Some((quarter, group))
}

/// The clockwise turn that puts the page upright, from whether it is a quarter turn and the score gain `d` of reading
/// its lines turned 180°. A quarter-turned page's tall lines are cut turned anticlockwise, which is upright when the
/// page was turned clockwise (put right by 270°). None when `d` is too small to tell.
fn upright_from(quarter: bool, d: f64) -> Option<u16> {
    let flipped = if d > ORIENT_MARGIN {
        true
    } else if d < -ORIENT_MARGIN {
        false
    } else {
        return None;
    };
    Some(match (quarter, flipped) {
        (false, false) => 0,
        (false, true) => 180,
        (true, false) => 270,
        (true, true) => 90,
    })
}

#[cfg(test)]
mod orient_tests {
    use super::*;

    fn bx(x: f32, y: f32, w: f32, h: f32) -> [[f32; 2]; 4] {
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    }

    #[test]
    fn wide_lines_are_not_a_quarter_turn_and_the_longest_are_read() {
        let boxes = [bx(0., 0., 300., 30.), bx(0., 40., 40., 30.), bx(0., 80., 500., 30.), bx(0., 120., 30., 200.)];
        let (quarter, picked) = orient_lines(&boxes).unwrap();
        assert!(!quarter);
        assert_eq!(picked.iter().map(|p| p.0).collect::<Vec<_>>(), [2, 0]); // the 40x30 box is not clear; tall left out
    }

    #[test]
    fn mostly_tall_lines_are_a_quarter_turn() {
        let boxes = [bx(0., 0., 30., 400.), bx(40., 0., 30., 300.), bx(0., 500., 200., 30.)];
        let (quarter, picked) = orient_lines(&boxes).unwrap();
        assert!(quarter);
        assert_eq!(picked.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn at_most_four_lines_and_none_without_a_clear_one() {
        let boxes: Vec<_> = (0..9).map(|i| bx(0., 40. * i as f32, 100. + i as f32, 30.)).collect();
        assert_eq!(orient_lines(&boxes).unwrap().1.iter().map(|p| p.0).collect::<Vec<_>>(), [8, 7, 6, 5]);
        assert!(orient_lines(&[bx(0., 0., 40., 30.), bx(0., 0., 0., 0.)]).is_none());
    }

    #[test]
    fn the_turn_follows_the_flip_and_the_quarter() {
        assert_eq!(upright_from(false, -0.3), Some(0));
        assert_eq!(upright_from(false, 0.3), Some(180));
        assert_eq!(upright_from(true, -0.3), Some(270));
        assert_eq!(upright_from(true, 0.3), Some(90));
        assert_eq!(upright_from(false, 0.04), None);
        assert_eq!(upright_from(true, -0.05), None);
    }
}
