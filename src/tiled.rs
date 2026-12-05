//! The detector, run in pieces so no full-page activation ever exists (the whole model peaked at four 64 MiB
//! tensors at 1/4 scale at once). Pieces come from build/split_det.py:
//!   s1   page tile -> c2 (12ch @1/4), a8 (96ch @1/8)    local ops only; a 32 px halo makes it exact (24 is enough)
//!   s2   a8 -> c3 (18ch @1/8), out4, p5, p4             whole page, but small (1/8 and below)
//!   t3   c3 rows -> conv 3 rows (1x1 conv)              only to take conv 3's page mean (SE 3), summed here exactly
//!                                                       as ONNX Runtime's GlobalAveragePool does (Mean below)
//!   se3  that mean -> SE 3's scale
//!   u3   c3, out4, scale 3 rows -> x3 rows              kept whole (24ch @1/8, 4 MB); 2 rows of halo
//!   sex3 x3 -> SE x3's scale (ONNX Runtime's own pool on the stored map)
//!   ta   c2 rows -> conv A rows, sea -> SE A's scale    as t3 and se3, at 1/4
//!   tb   c2, c3, out4, scales 3 and A -> conv B tiles, kept whole (24ch @1/4, 17 MB)
//!   sebw conv B -> SE B's scale (ONNX Runtime's own pool on the stored map)
//!   tc   conv B, scale B, p5, p4, x3, scale x3 -> probability tile   (halo 8 at 1/4 covers the head's 3x3 convs)
//! The probability map is bit-identical to the whole model's on arm64 (parity: parity/tiled_probe.py). On x86_64,
//! ONNX Runtime runs the whole model's page means in its blocked (NCHWc) layout, in an order the pieces don't
//! reproduce (the last digits of the map move); there tile 0 runs the whole model instead (`Config::tile`).
use ort::{session::Session, value::TensorRef};

use crate::Img;

/// DetPreProcess.normalize: (img.astype(float32) * (1 / 255.0) - mean) / std. numpy keeps the scaling in float32
/// (a Python float meets a float32 array) and does the rest in float64 (mean and std are float64 arrays).
fn det_input(v: u8, c: usize) -> f32 {
    const MEAN: [f64; 3] = [0.485, 0.456, 0.406];
    const STD: [f64; 3] = [0.229, 0.224, 0.225];
    (((v as f32 * (1.0 / 255.0) as f32) as f64 - MEAN[c]) / STD[c]) as f32
}

/// One NCHW feature map (N = 1).
#[derive(Clone)]
struct Map {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

impl Map {
    fn zeros(c: usize, h: usize, w: usize) -> Map {
        Map { c, h, w, d: vec![0.0; c * h * w] }
    }
    /// rows y0..y1, cols x0..x1 (in this map's pixels)
    fn cut(&self, y0: usize, y1: usize, x0: usize, x1: usize) -> Map {
        let (h, w) = (y1 - y0, x1 - x0);
        let mut d = Vec::with_capacity(self.c * h * w);
        for c in 0..self.c {
            for y in y0..y1 {
                let s = (c * self.h + y) * self.w;
                d.extend_from_slice(&self.d[s + x0..s + x1]);
            }
        }
        Map { c: self.c, h, w, d }
    }
    /// copy `src` rows sy.., cols sx.. (size h x w) into self at (dy, dx)
    fn paste(&mut self, src: &Map, sy: usize, sx: usize, dy: usize, dx: usize, h: usize, w: usize) {
        for c in 0..self.c {
            for y in 0..h {
                let s = (c * src.h + sy + y) * src.w + sx;
                let d = (c * self.h + dy + y) * self.w + dx;
                self.d[d..d + w].copy_from_slice(&src.d[s..s + w]);
            }
        }
    }
}

/// (core start, core end, tile start, tile end) along one axis
fn spans(n: usize, core: usize, halo: usize) -> Vec<(usize, usize, usize, usize)> {
    (0..n)
        .step_by(core)
        .map(|s| {
            let e = (s + core).min(n);
            (s, e, s.saturating_sub(halo), (e + halo).min(n))
        })
        .collect()
}

/// One channel's mean the way MLAS's GlobalAveragePool takes it: four f32 lanes over the flattened plane, the lanes
/// added pairwise ((l0+l1)+(l2+l3) on arm64 NEON, (l0+l2)+(l1+l3) elsewhere), then the last n % 4 values one by one,
/// then / n. Fed in row-major order, band by band.
struct Mean {
    lanes: [f32; 4],
    tail: Vec<f32>,
    i: usize,
    n: usize,
}

impl Mean {
    fn new(n: usize) -> Mean {
        Mean { lanes: [0.0; 4], tail: vec![], i: 0, n }
    }
    fn push(&mut self, v: &[f32]) {
        for &x in v {
            if self.i < self.n / 4 * 4 {
                self.lanes[self.i % 4] += x;
            } else {
                self.tail.push(x);
            }
            self.i += 1;
        }
    }
    fn get(&self) -> f32 {
        let l = self.lanes;
        let mut r =
            if cfg!(target_arch = "aarch64") { (l[0] + l[1]) + (l[2] + l[3]) } else { (l[0] + l[2]) + (l[1] + l[3]) };
        for &x in &self.tail {
            r += x;
        }
        r / self.n as f32
    }
}

pub struct Tiled {
    s: Vec<Session>, // NAMES, or the whole detector alone when core is 0
    core: usize,     // s1 tile core at page scale, a multiple of 32; 0 = the whole model in one run
}

const HALO: usize = 32; // page pixels around an s1 tile
const TAIL: usize = 64; // 1/4-scale core of a tail tile (tb, tc): small tiles, same speed, a quarter of 512's tensors
const HALO4: usize = 8; // 1/4-scale pixels around a tail tile (a multiple of 8 keeps p5's 1/32 grid aligned)
const BAND: usize = 32; // rows per band run (conv A: 96ch x 32 rows x 500 = 6 MB); even, so 1/16 rows stay whole
const WHOLE: &str = "PP-OCRv5_mobile_det.onnx";
const NAMES: [&str; 11] = ["s1", "s2", "t3", "se3", "u3", "sex3", "ta", "sea", "tb", "sebw", "tc"];

impl Tiled {
    pub fn load(open: impl Fn(&str) -> ort::Result<Session>, core: usize) -> ort::Result<Tiled> {
        if core == 0 {
            return Ok(Tiled { s: vec![open(WHOLE)?], core: 0 });
        }
        let mut s = Vec::with_capacity(NAMES.len());
        for n in NAMES {
            s.push(open(&format!("det_{n}.onnx"))?);
        }
        Ok(Tiled { s, core: core.max(32) / 32 * 32 })
    }

    fn run(&mut self, piece: &str, inputs: &[(&'static str, &Map)], outputs: &[&str]) -> ort::Result<Vec<Map>> {
        let mut feed = Vec::with_capacity(inputs.len());
        for &(name, m) in inputs {
            let t = TensorRef::from_array_view(([1usize, m.c, m.h, m.w], &m.d[..]))?;
            feed.push((std::borrow::Cow::from(self::name(name)), ort::session::SessionInputValue::from(t)));
        }
        let out = self.s[NAMES.iter().position(|&n| n == piece).unwrap()].run(feed)?;
        outputs
            .iter()
            .map(|o| {
                let (shape, d) = out[name(o)].try_extract_tensor::<f32>()?;
                Ok(Map { c: shape[1] as usize, h: shape[2] as usize, w: shape[3] as usize, d: d.to_vec() })
            })
            .collect()
    }

    /// SE `se`'s scale from the page mean of piece `i`'s 96 channels over `m`, run on bands of full rows and summed in
    /// MLAS's order, so the 96-channel map behind the mean never exists whole.
    fn band_se(
        &mut self,
        i: &str,
        input: &'static str,
        m: &Map,
        out: &str,
        se: &str,
        pool: &'static str,
        hs: &str,
    ) -> ort::Result<Map> {
        let mut means: Vec<Mean> = (0..96).map(|_| Mean::new(m.h * m.w)).collect();
        for y0 in (0..m.h).step_by(BAND) {
            let a = self.run(i, &[(input, &m.cut(y0, (y0 + BAND).min(m.h), 0, m.w))], &[out])?.remove(0);
            let plane = a.h * a.w;
            for (c, mean) in means.iter_mut().enumerate() {
                mean.push(&a.d[c * plane..(c + 1) * plane]);
            }
        }
        let p = Map { c: 96, h: 1, w: 1, d: means.iter().map(Mean::get).collect() };
        Ok(self.run(se, &[(pool, &p)], &[hs])?.remove(0))
    }

    /// The probability map for the resized page `r` (sides multiples of 32), as the whole model would give it.
    pub fn prob(&mut self, r: std::borrow::Cow<'_, Img>) -> ort::Result<Vec<f32>> {
        let (rh, rw) = (r.h, r.w);
        if self.core == 0 {
            let mut x = Map::zeros(3, rh, rw);
            for (p, px) in r.d.chunks_exact(3).enumerate() {
                for c in 0..3 {
                    x.d[c * rh * rw + p] = det_input(px[c], c);
                }
            }
            drop(r);
            let t = TensorRef::from_array_view(([1usize, 3, rh, rw], &x.d[..]))?;
            let out = self.s[0].run(ort::inputs!["x" => t])?;
            return Ok(out[0].try_extract_tensor::<f32>()?.1.to_vec());
        }
        let (h4, w4) = (rh / 4, rw / 4);
        let mut c2 = Map::zeros(12, h4, w4);
        let mut a8 = Map::zeros(96, rh / 8, rw / 8);
        let (rows, cols) = (spans(rh, self.core, HALO), spans(rw, self.core, HALO));
        for &(ys, ye, ty0, ty1) in &rows {
            for &(xs, xe, tx0, tx1) in &cols {
                let (th, tw) = (ty1 - ty0, tx1 - tx0);
                let mut x = Map::zeros(3, th, tw);
                for y in 0..th {
                    for xx in 0..tw {
                        let p = ((ty0 + y) * rw + tx0 + xx) * 3;
                        for c in 0..3 {
                            x.d[(c * th + y) * tw + xx] = det_input(r.d[p + c], c);
                        }
                    }
                }
                let o = self.run("s1", &[("x", &x)], &["c2", "a8"])?;
                c2.paste(&o[0], (ys - ty0) / 4, (xs - tx0) / 4, ys / 4, xs / 4, (ye - ys) / 4, (xe - xs) / 4);
                a8.paste(&o[1], (ys - ty0) / 8, (xs - tx0) / 8, ys / 8, xs / 8, (ye - ys) / 8, (xe - xs) / 8);
            }
        }
        drop(r); // the page is in c2/a8 now (a resized copy is freed here)
        let mut low = self.run("s2", &[("a8", &a8)], &["c3", "out4", "p5", "p4"])?.into_iter();
        drop(a8);
        let (c3, out4, p5, p4) = (low.next().unwrap(), low.next().unwrap(), low.next().unwrap(), low.next().unwrap());

        // the 1/8 level: SE 3 from bands, then x3 (24ch, the 3x3 conv before SE x3) in bands with 2 rows of halo
        let (h8, w8) = (c3.h, c3.w);
        let hs_3 = self.band_se("t3", "c3", &c3, "conv_3", "se3", "pool_3", "hs_3")?;
        let mut x3 = Map::zeros(24, h8, w8);
        for y0 in (0..h8).step_by(BAND) {
            let (y1, t0) = ((y0 + BAND).min(h8), y0.saturating_sub(2));
            let t1 = (y1 + 2).min(h8);
            let o = self.run(
                "u3",
                &[("c3", &c3.cut(t0, t1, 0, w8)), ("out4", &out4.cut(t0 / 2, t1 / 2, 0, out4.w)), ("hs_3", &hs_3)],
                &["x3"],
            )?;
            x3.paste(&o[0], y0 - t0, 0, y0, 0, y1 - y0, w8);
        }
        let hs_x3 = self.run("sex3", &[("x3", &x3)], &["hs_x3"])?.remove(0);

        let c4 = TAIL;
        let (rows, cols) = (spans(h4, c4, HALO4), spans(w4, c4, HALO4));

        // SE A's mean of conv A (96ch @1/4, never stored): conv A on bands of full rows, summed in MLAS's order
        let hs_a = self.band_se("ta", "c2", &c2, "conv_a", "sea", "pool_a", "hs_a")?;

        // conv B (24ch @1/4, 17 MB) is kept: SE B pools it whole, and the last pass starts from it
        let mut conv_b = Map::zeros(24, h4, w4);
        for &(ys, ye, ty0, ty1) in &rows {
            for &(xs, xe, tx0, tx1) in &cols {
                let cut = |m: &Map, f: usize| m.cut(ty0 / f, ty1.div_ceil(f), tx0 / f, tx1.div_ceil(f));
                let (c, q3, o4) = (cut(&c2, 1), cut(&c3, 2), cut(&out4, 4));
                let o = self.run(
                    "tb",
                    &[("c2", &c), ("c3", &q3), ("out4", &o4), ("hs_3", &hs_3), ("hs_a", &hs_a)],
                    &["conv_b"],
                )?;
                conv_b.paste(&o[0], ys - ty0, xs - tx0, ys, xs, ye - ys, xe - xs);
            }
        }
        drop((c2, c3, out4, hs_3));
        let hs_b = self.run("sebw", &[("conv_b", &conv_b)], &["hs_b"])?.remove(0);

        drop(hs_a);
        let mut prob = Map::zeros(1, rh, rw);
        for &(ys, ye, ty0, ty1) in &rows {
            for &(xs, xe, tx0, tx1) in &cols {
                let cut = |m: &Map, f: usize| m.cut(ty0 / f, ty1.div_ceil(f), tx0 / f, tx1.div_ceil(f));
                let (b, q5, q4, q3) = (cut(&conv_b, 1), cut(&p5, 8), cut(&p4, 4), cut(&x3, 2));
                let feed = [("conv_b", &b), ("hs_b", &hs_b), ("p5", &q5), ("p4", &q4), ("x3", &q3), ("hs_x3", &hs_x3)];
                let o = self.run("tc", &feed, &["prob"])?;
                prob.paste(&o[0], (ys - ty0) * 4, (xs - tx0) * 4, ys * 4, xs * 4, (ye - ys) * 4, (xe - xs) * 4);
            }
        }
        Ok(prob.d)
    }
}

/// Short names (split_det.py's) -> the graph's tensor names.
fn name(short: &str) -> &'static str {
    match short {
        "x" => "x",
        "c2" => "p2o.pd_op.add.84.0",
        "a8" => "p2o.pd_op.add.27.0",
        "p5" => "p2o.pd_op.add.105.0",
        "p4" => "p2o.pd_op.add.108.0",
        "c3" => "p2o.pd_op.add.85.0",
        "out4" => "p2o.pd_op.add.100.0",
        "conv_3" => "p2o.pd_op.conv2d.29.0",
        "pool_3" => "p2o.pd_op.pool2d.4.0",
        "hs_3" => "p2o.pd_op.hardsigmoid.4.0",
        "x3" => "p2o.pd_op.conv2d.41.0",
        "hs_x3" => "p2o.pd_op.hardsigmoid.8.0",
        "conv_a" => "p2o.pd_op.conv2d.32.0",
        "pool_a" => "p2o.pd_op.pool2d.5.0",
        "hs_a" => "p2o.pd_op.hardsigmoid.5.0",
        "conv_b" => "p2o.pd_op.conv2d.44.0",
        "pool_b" => "p2o.pd_op.pool2d.9.0",
        "hs_b" => "p2o.pd_op.hardsigmoid.9.0",
        "prob" => "fetch_name_0",
        _ => unreachable!("unknown piece tensor {short}"),
    }
}
