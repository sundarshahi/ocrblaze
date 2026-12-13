//! Bit-exact ports of the OpenCV 4.10 (opencv-python-headless 4.10.0.84, Linux aarch64) image
//! operations the OCR pipeline uses. That wheel is built with the Carotene HAL, which takes over
//! some 8-bit resizes; those paths are ported too.
//! On x86_64 the same calls run without Carotene and without FMA contraction (see `gcc_fma`).

use crate::cvgeom::GccFma;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub d: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Img {
        Img { w, h, c, d: vec![0; w * h * c] }
    }

    /// A BGR page's red channel in all three: print in yellow or red turns white, black stays (`/ocr?channel=red`'s finder).
    pub fn red_only(&mut self) {
        for p in self.d.chunks_exact_mut(3) {
            p[0] = p[2];
            p[1] = p[2];
        }
    }
}

// The aarch64 wheel's GCC -O3 contracts `a*b + c` into FMA (-ffp-contract=fast); every `gcc_fma` below is
// such a spot (plain on x86_64, whose wheel targets a baseline without FMA). The parity data requires FMA everywhere it can tell; the resize coordinate setup and
// the warp block origin give identical output either way and follow the same GCC pattern.

/// cvRound: round half to even, saturating.
fn rne32(x: f32) -> i32 {
    x.round_ties_even() as i32
}
fn rne64(x: f64) -> i32 {
    x.round_ties_even() as i32
}
fn sat_u8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}
fn sat_i16(x: i32) -> i16 {
    x.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

// ================================ resize ================================

/// `cv2.resize(src, (dw, dh))` (INTER_LINEAR), uint8, any channel count.
pub fn resize_linear(src: &Img, dw: usize, dh: usize) -> Img {
    if (dw, dh) == (src.w, src.h) {
        return src.clone();
    }
    let (ix, iy) = (dw as f64 / src.w as f64, dh as f64 / src.h as f64);
    // Carotene is the ARM builds' HAL; x86_64 wheels run OpenCV's own code for every resize.
    if cfg!(target_arch = "aarch64") && src.c == 1 && carotene_linear_ok(src.w, src.h, dw, dh, ix, iy) {
        return carotene_linear_c1(src, dw, dh, (1.0 / ix) as f32, (1.0 / iy) as f32);
    }
    if let (Some(2), Some(2)) = (int_scale(1.0 / ix), int_scale(1.0 / iy)) {
        return area_fast(src, dw, dh, 2, 2);
    }
    linear_generic(src, dw, dh, ix, iy, false)
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)`, uint8.
pub fn resize_area(src: &Img, dw: usize, dh: usize) -> Img {
    if (dw, dh) == (src.w, src.h) {
        return src.clone();
    }
    let (ix, iy) = (dw as f64 / src.w as f64, dh as f64 / src.h as f64);
    let (sx, sy) = (1.0 / ix, 1.0 / iy);
    // Carotene's area paths (exact 2x/4x down, 2x up) produce the same values as OpenCV's own.
    if sx >= 1.0 && sy >= 1.0 {
        if let (Some(kx), Some(ky)) = (int_scale(sx), int_scale(sy)) {
            return area_fast(src, dw, dh, kx, ky);
        }
        return area_general(src, dw, dh, sx, sy);
    }
    linear_generic(src, dw, dh, ix, iy, true)
}

/// `resize_area` down (dw <= w, dh <= h) of a w x h, `cn`-channel image given a row at a time: `row(y, out)` fills
/// row y. Same tables, arithmetic and order as resize_area, so the same bytes, holding a few rows instead of the image.
pub fn resize_area_rows(
    w: usize,
    h: usize,
    cn: usize,
    dw: usize,
    dh: usize,
    mut row: impl FnMut(usize, &mut [u8]),
) -> Img {
    let (ix, iy) = (dw as f64 / w as f64, dh as f64 / h as f64);
    let (sx, sy) = (1.0 / ix, 1.0 / iy);
    assert!(sx >= 1.0 && sy >= 1.0 && (dw, dh) != (w, h), "resize_area_rows only shrinks");
    let mut out = Img::new(dw, dh, cn);
    if let (Some(kx), Some(ky)) = (int_scale(sx), int_scale(sy)) {
        // area_fast over a band of ky rows
        let scale = 1.0f32 / (kx * ky) as f32;
        let mut band = vec![0u8; ky * w * cn];
        for dy in 0..dh {
            let ys = dy * ky..((dy + 1) * ky).min(h);
            let n = ys.len();
            for (i, y) in ys.enumerate() {
                row(y, &mut band[i * w * cn..(i + 1) * w * cn]);
            }
            for dx in 0..dw {
                for k in 0..cn {
                    let (mut sum, mut cnt) = (0i32, 0i32);
                    for r in 0..n {
                        for x in dx * kx..((dx + 1) * kx).min(w) {
                            sum += band[(r * w + x) * cn + k] as i32;
                            cnt += 1;
                        }
                    }
                    let full = (dy + 1) * ky <= h && (dx + 1) * kx <= w;
                    out.d[(dy * dw + dx) * cn + k] = if cnt == 0 {
                        0
                    } else if !full {
                        sat_u8(rne32(sum as f32 / cnt as f32))
                    } else if kx == 2 && ky == 2 && cn != 2 {
                        ((sum + 2) >> 2) as u8
                    } else {
                        sat_u8(rne32(sum as f32 * scale))
                    };
                }
            }
        }
        return out;
    }
    // area_general, fetching each source row once
    let (xt, yt) = (area_tab(w, dw, sx), area_tab(h, dh, sy));
    let (mut buf, mut sum) = (vec![0f32; dw * cn], vec![0f32; dw * cn]);
    let (mut src, mut have) = (vec![0u8; w * cn], usize::MAX);
    let store = |sum: &[f32], o: &mut [u8]| o.iter_mut().zip(sum).for_each(|(o, &s)| *o = sat_u8(rne32(s)));
    let mut prev = usize::MAX;
    for &(dy, y, beta) in &yt {
        if y != have {
            row(y, &mut src);
            have = y;
        }
        buf.fill(0.0);
        for &(dx, x, a) in &xt {
            for k in 0..cn {
                buf[dx * cn + k] = (src[x * cn + k] as f32).gcc_fma(a, buf[dx * cn + k]);
            }
        }
        if dy != prev {
            if prev != usize::MAX {
                store(&sum, &mut out.d[prev * dw * cn..(prev + 1) * dw * cn]);
            }
            sum.iter_mut().zip(&buf).for_each(|(s, &b)| *s = beta * b);
            prev = dy;
        } else {
            sum.iter_mut().zip(&buf).for_each(|(s, &b)| *s = beta.gcc_fma(b, *s));
        }
    }
    store(&sum, &mut out.d[prev * dw * cn..(prev + 1) * dw * cn]);
    out
}

/// OpenCV's `is_area_fast` test: the scale is an integer to within DBL_EPSILON.
fn int_scale(s: f64) -> Option<usize> {
    let i = rne64(s);
    ((s - i as f64).abs() < f64::EPSILON && i > 0).then_some(i as usize)
}

fn linear_generic(src: &Img, dw: usize, dh: usize, ix: f64, iy: f64, area: bool) -> Img {
    let (sw, sh, cn) = (src.w as i64, src.h as i64, src.c);
    // returns (sx, fx) per OpenCV's coordinate setup for one axis
    let coord = |d: usize, inv: f64| -> (i64, f32) {
        let s = 1.0 / inv;
        if !area {
            let f = (d as f64 + 0.5).gcc_fma(s, -0.5) as f32;
            let i = f.floor();
            (i as i64, f - i)
        } else {
            let i = (d as f64 * s).floor() as i64;
            let f = (-((i + 1) as f64)).gcc_fma(inv, (d + 1) as f64) as f32;
            (i, if f <= 0.0 { 0.0 } else { f - f.floor() })
        }
    };
    let coef = |f: f32| (sat_i16(rne32((1.0 - f) * 2048.0)) as i32, sat_i16(rne32(f * 2048.0)) as i32);
    let xt: Vec<(usize, usize, i32, i32)> = (0..dw)
        .map(|dx| {
            let (mut sx, mut fx) = coord(dx, ix);
            if sx < 0 {
                (sx, fx) = (0, 0.0);
            }
            if sx >= sw - 1 {
                (sx, fx) = (sw - 1, 0.0);
            }
            let (a0, a1) = coef(fx);
            (sx as usize * cn, (sx + 1).min(sw - 1) as usize * cn, a0, a1)
        })
        .collect();
    let hrow = |y: i64| -> Vec<i32> {
        let r = &src.d[y.clamp(0, sh - 1) as usize * src.w * cn..];
        let mut o = Vec::with_capacity(dw * cn);
        for &(x0, x1, a0, a1) in &xt {
            for k in 0..cn {
                o.push(r[x0 + k] as i32 * a0 + r[x1 + k] as i32 * a1);
            }
        }
        o
    };
    let mut out = Img::new(dw, dh, cn);
    for (dy, orow) in out.d.chunks_mut(dw * cn).enumerate() {
        let (sy, fy) = coord(dy, iy);
        let (b0, b1) = coef(fy);
        let (r0, r1) = (hrow(sy), hrow(sy + 1));
        for (o, (&s0, &s1)) in orow.iter_mut().zip(r0.iter().zip(&r1)) {
            *o = (((b0 * (s0 >> 4)) >> 16) + ((b1 * (s1 >> 4)) >> 16) + 2 >> 2) as u8;
        }
    }
    out
}

fn area_fast(src: &Img, dw: usize, dh: usize, kx: usize, ky: usize) -> Img {
    let (sw, sh, cn) = (src.w, src.h, src.c);
    let scale = 1.0f32 / (kx * ky) as f32;
    let mut out = Img::new(dw, dh, cn);
    for dy in 0..dh {
        for dx in 0..dw {
            for k in 0..cn {
                let (mut sum, mut cnt) = (0i32, 0i32);
                for y in dy * ky..((dy + 1) * ky).min(sh) {
                    for x in dx * kx..((dx + 1) * kx).min(sw) {
                        sum += src.d[(y * sw + x) * cn + k] as i32;
                        cnt += 1;
                    }
                }
                let full = (dy + 1) * ky <= sh && (dx + 1) * kx <= sw;
                out.d[(dy * dw + dx) * cn + k] = if cnt == 0 {
                    0
                } else if !full {
                    sat_u8(rne32(sum as f32 / cnt as f32))
                } else if kx == 2 && ky == 2 && cn != 2 {
                    ((sum + 2) >> 2) as u8
                } else {
                    sat_u8(rne32(sum as f32 * scale))
                };
            }
        }
    }
    out
}

/// computeResizeAreaTab: (dst index, src index, weight)
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut t = vec![];
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cw = scale.min(ssize as f64 - fsx1);
        let sx2 = (fsx2.floor() as i64).min(ssize as i64 - 1);
        let sx1 = (fsx1.ceil() as i64).min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            t.push((dx, (sx1 - 1) as usize, ((sx1 as f64 - fsx1) / cw) as f32));
        }
        for sx in sx1..sx2 {
            t.push((dx, sx as usize, (1.0 / cw) as f32));
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            t.push((dx, sx2 as usize, ((fsx2 - sx2 as f64).min(1.0).min(cw) / cw) as f32));
        }
    }
    t
}

fn area_general(src: &Img, dw: usize, dh: usize, sx: f64, sy: f64) -> Img {
    let cn = src.c;
    let (xt, yt) = (area_tab(src.w, dw, sx), area_tab(src.h, dh, sy));
    let mut out = Img::new(dw, dh, cn);
    let (mut buf, mut sum) = (vec![0f32; dw * cn], vec![0f32; dw * cn]);
    let store = |sum: &[f32], o: &mut [u8]| o.iter_mut().zip(sum).for_each(|(o, &s)| *o = sat_u8(rne32(s)));
    let mut prev = usize::MAX;
    for &(dy, sy, beta) in &yt {
        let row = &src.d[sy * src.w * cn..];
        buf.fill(0.0);
        for &(dx, sx, a) in &xt {
            for k in 0..cn {
                buf[dx * cn + k] = (row[sx * cn + k] as f32).gcc_fma(a, buf[dx * cn + k]);
            }
        }
        if dy != prev {
            if prev != usize::MAX {
                store(&sum, &mut out.d[prev * dw * cn..(prev + 1) * dw * cn]);
            }
            sum.iter_mut().zip(&buf).for_each(|(s, &b)| *s = beta * b);
            prev = dy;
        } else {
            sum.iter_mut().zip(&buf).for_each(|(s, &b)| *s = beta.gcc_fma(b, *s));
        }
    }
    store(&sum, &mut out.d[prev * dw * cn..(prev + 1) * dw * cn]);
    out
}

// ---- Carotene (3rdparty/carotene/src/resize.cpp), used by the wheel for 1-channel INTER_LINEAR ----

fn carotene_linear_ok(sw: usize, sh: usize, dw: usize, dh: usize, ix: f64, iy: f64) -> bool {
    let (sw, sh, dw, dh) = (sw as f64, sh as f64, dw as f64, dh as f64);
    sw >= 8.0
        && dw >= 8.0
        && dh >= 8.0
        && (dw - 0.5) / ix - 0.5 < sw
        && (dh - 0.5) / iy - 0.5 < sh
        && (dw + 0.5) / ix + 0.5 >= sw
        && (dh + 0.5) / iy + 0.5 >= sh
        && (dw / ix - sw).abs() < 0.1
        && (dh / iy - sh).abs() < 0.1
}

fn carotene_linear_c1(src: &Img, dw: usize, dh: usize, wr: f32, hr: f32) -> Img {
    if !(wr <= 1.0 && hr <= 1.0) && wr <= 2.0 && hr <= 2.0 && src.w >= 16 {
        downsample_bilinear_8uc1(src, dw, dh, wr, hr)
    } else {
        resize_linear_opencv_c1(src, dw, dh, wr, hr)
    }
}

/// resizeLinearOpenCVchan<1> + resize_bilinear_rows: 7-bit weights, vertical pass first.
fn resize_linear_opencv_c1(src: &Img, dw: usize, dh: usize, wr: f32, hr: f32) -> Img {
    let (sw, sh) = (src.w as i64, src.h as i64);
    let ox = 0.5f32 * wr - 0.5;
    let cols: Vec<(usize, usize, u32)> = (0..dw)
        .map(|i| {
            let w = wr.gcc_fma(i as f32, ox);
            let wi = w as i32;
            let h = if (wi as f32) < w { wi + 1 } else { wi };
            let cw = ((h as f32 - w) * 128.0) as u32 & 0xff;
            (((h - 1).max(0) as i64).min(sw - 1) as usize, (h as i64).min(sw - 1) as usize, cw)
        })
        .collect();
    let oy = 0.5f32 * hr - 0.5;
    let mut out = Img::new(dw, dh, 1);
    let mut v = vec![0u32; src.w];
    for r in 0..dh {
        let w = (r as f32).gcc_fma(hr, oy);
        let r0 = w.floor() as i64;
        let rw = ((r0 + 1) as f32 - w) * 128.0;
        let rw = rw as u32 & 0xff;
        let s0 = &src.d[r0.max(0) as usize * src.w..];
        let s1 = &src.d[(r0 + 1).min(sh - 1) as usize * src.w..];
        for x in 0..src.w {
            v[x] = (s0[x] as u32 * rw + s1[x] as u32 * (128 - rw) + 64) >> 7 & 0xff;
        }
        for (o, &(l, h, cw)) in out.d[r * dw..(r + 1) * dw].iter_mut().zip(&cols) {
            *o = ((v[l] * cw + v[h] * (128 - cw) + 64) >> 7) as u8;
        }
    }
    out
}

/// downsample_bilinear_8uc1 ("ugly version matching to OpenCV's SSE optimization").
fn downsample_bilinear_8uc1(src: &Img, dw: usize, dh: usize, wr: f32, hr: f32) -> Img {
    let (sw, sh) = (src.w as i64, src.h as i64);
    let (ox, oy) = (0.5f32 * wr - 0.5, 0.5f32 * hr - 0.5);
    let cols: Vec<(usize, usize, i32)> = (0..dw)
        .map(|c| {
            let f = (c as f32).gcc_fma(wr, ox);
            let c1 = f as i64; // truncation, not floor
            let cw = ((((c1 + 1) as f32 - f) * 2048.0 + 0.5).floor() as i32) as i16 as i32;
            (c1.max(0) as usize, (c1 + 1).min(sw - 1) as usize, cw)
        })
        .collect();
    let qdmulh = |a: i16, b: i16| ((2 * a as i32 * b as i32) >> 16).clamp(-32768, 32767) as i16;
    let mut out = Img::new(dw, dh, 1);
    for row in 0..dh {
        let r = (row as f32).gcc_fma(hr, oy);
        let r0 = r.floor() as i64;
        let rw = (((r0 + 1) as f32 - r) * 2048.0 + 0.5).floor() as i32;
        let s0 = &src.d[r0.max(0) as usize * src.w..];
        let s1 = &src.d[(r0 + 1).min(sh - 1) as usize * src.w..];
        let (vrw, vrw2) = (rw as i16, (2048 - rw) as i16);
        for (o, &(c1, c2, cw)) in out.d[row * dw..(row + 1) * dw].iter_mut().zip(&cols) {
            let h = |s: &[u8]| ((((s[c2] as i32) << 11) + (s[c1] as i32 - s[c2] as i32) * cw) >> 4) as i16;
            let sum = (qdmulh(h(s0), vrw) >> 1).wrapping_add(qdmulh(h(s1), vrw2) >> 1);
            *o = sat_u8((sum as i32 + 2) >> 2);
        }
    }
    out
}

// ========================= perspective transform =========================

/// `cv2.getPerspectiveTransform(src, dst)` (DECOMP_LU).
pub fn get_perspective_transform(src: [[f32; 2]; 4], dst: [[f32; 2]; 4]) -> [f64; 9] {
    let mut a = [[0f64; 8]; 8];
    let mut b = [0f64; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (src[i], dst[i]);
        a[i][0] = x as f64;
        a[i + 4][3] = x as f64;
        a[i][1] = y as f64;
        a[i + 4][4] = y as f64;
        a[i][2] = 1.0;
        a[i + 4][5] = 1.0;
        // products are float32 in OpenCV (Point2f members)
        a[i][6] = (-x * u) as f64;
        a[i][7] = (-y * u) as f64;
        a[i + 4][6] = (-x * v) as f64;
        a[i + 4][7] = (-y * v) as f64;
        b[i] = u as f64;
        b[i + 4] = v as f64;
    }
    let mut m = [0f64; 9];
    if lu_solve(&mut a, &mut b) {
        m[..8].copy_from_slice(&b);
    }
    m[8] = 1.0;
    m
}

/// hal::LU64f (LUImpl) with one right-hand side.
fn lu_solve(a: &mut [[f64; 8]; 8], b: &mut [f64; 8]) -> bool {
    let m = 8;
    for i in 0..m {
        let mut k = i;
        for j in i + 1..m {
            if a[j][i].abs() > a[k][i].abs() {
                k = j;
            }
        }
        if a[k][i].abs() < f64::EPSILON * 100.0 {
            return false;
        }
        if k != i {
            a.swap(i, k);
            b.swap(i, k);
        }
        let d = -1.0 / a[i][i];
        for j in i + 1..m {
            let alpha = a[j][i] * d;
            for k in i + 1..m {
                a[j][k] = alpha.gcc_fma(a[i][k], a[j][k]);
            }
            b[j] = alpha.gcc_fma(b[i], b[j]);
        }
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s = (-a[i][k]).gcc_fma(b[k], s);
        }
        b[i] = s / a[i][i];
    }
    true
}

/// `a*b - c*d` as GCC contracts it
fn fms(a: f64, b: f64, c: f64, d: f64) -> f64 {
    a.gcc_fma(b, -(c * d))
}

/// cv::invert(DECOMP_LU) closed-form 3x3 path; zeros when singular.
fn invert3(s: &[f64; 9]) -> [f64; 9] {
    let m = |r: usize, c: usize| s[r * 3 + c];
    let c0 = fms(m(1, 1), m(2, 2), m(1, 2), m(2, 1));
    let c1 = fms(m(1, 0), m(2, 2), m(1, 2), m(2, 0));
    let c2 = fms(m(1, 0), m(2, 1), m(1, 1), m(2, 0));
    let det = m(0, 2).gcc_fma(c2, fms(m(0, 0), c0, m(0, 1), c1));
    if det == 0.0 {
        return [0.0; 9];
    }
    let d = 1.0 / det;
    [
        fms(m(1, 1), m(2, 2), m(1, 2), m(2, 1)) * d,
        fms(m(0, 2), m(2, 1), m(0, 1), m(2, 2)) * d,
        fms(m(0, 1), m(1, 2), m(0, 2), m(1, 1)) * d,
        // shares its products with det's c1 (CSE), so GCC fused m10*m22 into both uses
        (-m(1, 0)).gcc_fma(m(2, 2), m(1, 2) * m(2, 0)) * d,
        fms(m(0, 0), m(2, 2), m(0, 2), m(2, 0)) * d,
        fms(m(0, 2), m(1, 0), m(0, 0), m(1, 2)) * d,
        fms(m(1, 0), m(2, 1), m(1, 1), m(2, 0)) * d,
        fms(m(0, 1), m(2, 0), m(0, 0), m(2, 1)) * d,
        fms(m(0, 0), m(1, 1), m(0, 1), m(1, 0)) * d,
    ]
}

// ============================ warpPerspective ============================

const INTER_BITS: i32 = 5;
const INTER_TAB_SIZE: i32 = 1 << INTER_BITS;

/// initInterTab2D(INTER_CUBIC, fixpt=true): 1024 entries of 4x4 Q15 weights summing to 32768.
fn bicubic_tab() -> &'static [[i16; 16]; 1024] {
    static T: std::sync::OnceLock<Box<[[i16; 16]; 1024]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let cubic = |x: f32| {
            const A: f32 = -0.75;
            let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
            let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
            [c0, c1, c2, 1.0 - c0 - c1 - c2]
        };
        let t1: Vec<[f32; 4]> = (0..INTER_TAB_SIZE).map(|i| cubic(i as f32 * (1.0 / INTER_TAB_SIZE as f32))).collect();
        let mut t = Box::new([[0i16; 16]; 1024]);
        for i in 0..32 {
            for j in 0..32 {
                let it = &mut t[i * 32 + j];
                let mut isum = 0i32;
                for k1 in 0..4 {
                    for k2 in 0..4 {
                        it[k1 * 4 + k2] = sat_i16(rne32(t1[i][k1] * t1[j][k2] * 32768.0));
                        isum += it[k1 * 4 + k2] as i32;
                    }
                }
                let diff = isum - 32768;
                if diff != 0 {
                    // OpenCV only looks at the [2..4)x[2..4) block here
                    let (mut mk, mut big) = (2 * 4 + 2, 2 * 4 + 2);
                    for k1 in 2..4 {
                        for k2 in 2..4 {
                            let k = k1 * 4 + k2;
                            if it[k] < it[mk] {
                                mk = k;
                            } else if it[k] > it[big] {
                                big = k;
                            }
                        }
                    }
                    let k = if diff < 0 { big } else { mk };
                    it[k] = (it[k] as i32 - diff) as i16;
                }
            }
        }
        t
    })
}

/// `cv2.warpPerspective(src, m, (dw, dh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)`.
pub fn warp_perspective_cubic_replicate(src: &Img, m: [f64; 9], dw: usize, dh: usize) -> Img {
    let (dw, dh) = if dw == 0 || dh == 0 { (src.w, src.h) } else { (dw, dh) };
    let m = invert3(&m);
    let tab = bicubic_tab();
    let (sw, sh, cn) = (src.w as i32, src.h as i32, src.c);
    let mut out = Img::new(dw, dh, cn);
    // WarpPerspectiveInvoker works in blocks; X0/Y0/W0 restart at each block column.
    let bh0 = dh.min(16);
    let bw0 = (1024 / bh0).min(dw);
    for y in 0..dh {
        for x in (0..dw).step_by(bw0) {
            let (xf, yf) = (x as f64, y as f64);
            let x0 = m[0].gcc_fma(xf, m[1] * yf) + m[2];
            let y0 = m[3].gcc_fma(xf, m[4] * yf) + m[5];
            let w0 = m[6].gcc_fma(xf, m[7] * yf) + m[8];
            for x1 in 0..bw0.min(dw - x) {
                let xf1 = x1 as f64;
                let w = m[6].gcc_fma(xf1, w0);
                let w = if w != 0.0 { INTER_TAB_SIZE as f64 / w } else { 0.0 };
                let fx = (m[0].gcc_fma(xf1, x0) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let fy = (m[3].gcc_fma(xf1, y0) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let (xi, yi) = (rne64(fx), rne64(fy));
                let sx = sat_i16(xi >> INTER_BITS) as i32 - 1;
                let sy = sat_i16(yi >> INTER_BITS) as i32 - 1;
                let wt = &tab[((yi & (INTER_TAB_SIZE - 1)) * INTER_TAB_SIZE + (xi & (INTER_TAB_SIZE - 1))) as usize];
                let o = ((y * dw) + x + x1) * cn;
                for k in 0..cn {
                    let mut sum = 0i32;
                    for r in 0..4 {
                        let row = (sy + r).clamp(0, sh - 1) as usize * src.w;
                        for q in 0..4 {
                            let col = (sx + q).clamp(0, sw - 1) as usize;
                            sum += src.d[(row + col) * cn + k] as i32 * wt[(r * 4 + q) as usize] as i32;
                        }
                    }
                    out.d[o + k] = sat_u8((sum + (1 << 14)) >> 15);
                }
            }
        }
    }
    out
}

// ======================== RapidOCR get_rotate_crop_image ========================

/// np.linalg.norm(p - q) on float32 points: numpy -> OpenBLAS sdot, whose kernel OpenBLAS picks per CPU. Its arm64
/// kernels without SVE (Neoverse N1 = Graviton2, Cortex-A, ThunderX2, generic ARMv8) accumulate with FMA; its SVE
/// kernels (Neoverse N2/V1/V2 = Graviton3/4, A64FX) and every x86_64 kernel add two rounded products
/// (parity/run.sh cpu forces each kernel).
fn norm32(p: [f32; 2], q: [f32; 2]) -> f32 {
    let (a, b) = (p[0] - q[0], p[1] - q[1]);
    if sdot_fma() { b.mul_add(b, a * a) } else { a * a + b * b }.sqrt()
}

fn sdot_fma() -> bool {
    #[cfg(target_arch = "aarch64")]
    return !std::arch::is_aarch64_feature_detected!("sve");
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// rapidocr/utils/process_img.py::get_rotate_crop_image.
pub fn get_rotate_crop_image(img: &Img, p: [[f32; 2]; 4]) -> Img {
    let w = norm32(p[0], p[1]).max(norm32(p[2], p[3])) as i64 as usize;
    let h = norm32(p[0], p[3]).max(norm32(p[1], p[2])) as i64 as usize;
    let (wf, hf) = (w as f32, h as f32);
    let m = get_perspective_transform(p, [[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]]);
    let d = warp_perspective_cubic_replicate(img, m, w, h);
    if d.h as f64 / d.w as f64 >= 1.5 {
        rot90(&d)
    } else {
        d
    }
}

/// numpy.rot90(img, k): k = 1 a quarter turn anticlockwise, -1 clockwise, 2 a half turn.
pub fn turn(s: Img, k: i32) -> Img {
    let k = k.rem_euclid(4);
    if k == 0 {
        return s;
    }
    let (w, h) = if k == 2 { (s.w, s.h) } else { (s.h, s.w) };
    let mut d = vec![0u8; s.d.len()];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = match k {
                1 => (s.w - 1 - y, x),
                2 => (s.w - 1 - x, s.h - 1 - y),
                _ => (y, s.h - 1 - x),
            };
            let (o, i) = ((y * w + x) * s.c, (sy * s.w + sx) * s.c);
            d[o..o + s.c].copy_from_slice(&s.d[i..i + s.c]);
        }
    }
    Img { w, h, c: s.c, d }
}

/// np.rot90 (counter-clockwise): out[i][j] = in[j][w-1-i].
fn rot90(s: &Img) -> Img {
    let mut o = Img::new(s.h, s.w, s.c);
    for i in 0..s.w {
        for j in 0..s.h {
            let (di, si) = ((i * s.h + j) * s.c, (j * s.w + s.w - 1 - i) * s.c);
            o.d[di..di + s.c].copy_from_slice(&s.d[si..si + s.c]);
        }
    }
    o
}
