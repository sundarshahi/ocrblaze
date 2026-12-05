//! RapidOCR 3.10 detector post-processing (DBPostProcess + filter_det_res + sorted_boxes), bit-exact with the
//! reference image (OpenCV 4.10.0 aarch64 GCC -O3, pyclipper 1.4.0, shapely 2.2.0 / GEOS 3.14.1, numpy 2.3.5).
//! `fma(a, b, c)` marks where GCC contracts `a*b + c` into one FMA (it fuses the first product of an expression).
mod clipper;
pub use clipper::clipper_offset_round;

pub type Quad = [[f32; 2]; 4];

const THRESH: f32 = 0.3;
const BOX_THRESH: f64 = 0.6;
const UNCLIP_RATIO: f64 = 1.5;
const MAX_CANDIDATES: usize = 1000;
const MIN_SIZE: f32 = 3.0;

/// `DBPostProcess(thresh .3, box_thresh .6, unclip 1.5, fast, no dilation)` → `filter_det_res` → `sorted_boxes`.
/// `pred` is the ph x pw probability map; boxes are mapped to `dest_w` x `dest_h`.
pub fn db_boxes(pred: &[f32], pw: usize, ph: usize, dest_w: usize, dest_h: usize) -> Vec<Quad> {
    let bin: Vec<u8> = pred.iter().map(|&v| (v > THRESH) as u8).collect();
    let (w, h, dw, dh) = (pw as f32, ph as f32, dest_w as f32, dest_h as f32);
    let sc = |v: f32, s: f32, d: f32| (v / s * d).round_ties_even().max(0.0).min(d) as i32;
    let mut out: Vec<Quad> = vec![];
    for c in find_contours(&bin, pw, ph).iter().take(MAX_CANDIDATES) {
        let (pts, sside) = get_mini_boxes(c);
        if sside < MIN_SIZE || BOX_THRESH > box_score_fast(pred, pw, ph, &pts) {
            continue;
        }
        // cv2 casts the int64 array to int32
        let ex: Vec<[i32; 2]> = unclip(&pts, UNCLIP_RATIO).iter().map(|p| [p[0] as i32, p[1] as i32]).collect();
        let (b, sside) = get_mini_boxes(&ex);
        if sside < MIN_SIZE + 2.0 {
            continue;
        }
        let r = order_points_clockwise(&b.map(|p| [sc(p[0], w, dw), sc(p[1], h, dh)]));
        let r = r.map(|p| [p[0].clamp(0, dest_w as i32 - 1), p[1].clamp(0, dest_h as i32 - 1)]);
        let sq = |a: [i32; 2], b: [i32; 2]| {
            let (dx, dy) = ((a[0] - b[0]) as i64, (a[1] - b[1]) as i64);
            dx * dx + dy * dy
        };
        // int(np.linalg.norm(d)) <= 3  <=>  |d|^2 < 16 (exact in float32 for the small values that decide it)
        if sq(r[0], r[1]) < 16 || sq(r[0], r[3]) < 16 {
            continue;
        }
        out.push(r.map(|p| [p[0] as f32, p[1] as f32]));
    }
    sorted_boxes(out)
}

/// `TextDetector.sorted_boxes`: stable sort by top-left y, a new line where adjacent y differ by >= 10, then by x.
pub fn sorted_boxes(mut b: Vec<Quad>) -> Vec<Quad> {
    b.sort_by(|p, q| p[0][1].total_cmp(&q[0][1]));
    let mut line = 0;
    let mut keyed: Vec<(i32, Quad)> = vec![];
    for (i, q) in b.iter().enumerate() {
        if i > 0 && q[0][1] - b[i - 1][0][1] >= 10.0 {
            line += 1;
        }
        keyed.push((line, *q));
    }
    keyed.sort_by(|p, q| p.0.cmp(&q.0).then(p.1[0][0].total_cmp(&q.1[0][0])));
    keyed.into_iter().map(|k| k.1).collect()
}

// ponytail: numpy's argsort of 4 or 2 elements is its insertion sort (stable), so a stable sort matches.
fn order_points_clockwise(p: &[[i32; 2]; 4]) -> [[i32; 2]; 4] {
    let mut xs = *p;
    xs.sort_by_key(|q| q[0]);
    let (mut l, mut r) = ([xs[0], xs[1]], [xs[2], xs[3]]);
    l.sort_by_key(|q| q[1]);
    r.sort_by_key(|q| q[1]);
    [l[0], r[0], r[1], l[1]]
}

/// `cv2.findContours(bin != 0, RETR_LIST, CHAIN_APPROX_SIMPLE)`: points and order as OpenCV 4.10 returns them.
pub fn find_contours(bin: &[u8], w: usize, h: usize) -> Vec<Vec<[i32; 2]>> {
    let (cw, ch) = (w + 2, h + 2);
    let mut img = vec![0i8; cw * ch];
    for y in 0..h {
        for x in 0..w {
            img[(y + 1) * cw + x + 1] = (bin[y * w + x] != 0) as i8;
        }
    }
    let st = cw as isize;
    const CC: [[i32; 2]; 8] = [[1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1]];
    let delta = |s: i8| CC[(s % 8) as usize][0] as isize + CC[(s % 8) as usize][1] as isize * st;
    let at = |img: &[i8], x: i32, y: i32| img[y as usize * cw + x as usize] as i32;
    const RIGHT: i8 = 2 | -128; // MASK8_NEW | MASK8_RIGHT
    let mut found = vec![];
    let (width, height) = (cw as i32 - 1, ch as i32 - 1);
    let (mut x, mut y) = (1i32, 1i32);
    let mut prev = 0;
    while y < height {
        while x < width {
            let mut p = at(&img, x, y);
            while x < width && p == prev {
                x += 1;
                p = at(&img, x, y);
            }
            if x >= width {
                break;
            }
            let is_hole = !(prev == 0 && p == 1);
            if is_hole && (p != 0 || prev < 1) {
                prev = p;
                x += 1;
                continue;
            }
            // makeContour + icvFetchContourEx<schar>
            let sx = x - is_hole as i32;
            let i0 = y as isize * st + sx as isize;
            let mut pt = [sx - 1, y - 1];
            let mut pts = vec![];
            let s_end0: i8 = if is_hole { 0 } else { 4 };
            let mut s = s_end0;
            let mut i1;
            loop {
                s = (s - 1) & 7;
                i1 = i0 + delta(s);
                if img[i1 as usize] != 0 || s == s_end0 {
                    break;
                }
            }
            if s == s_end0 {
                img[i0 as usize] = RIGHT;
                pts.push(pt);
            } else {
                let (mut i3, mut prev_s) = (i0, s ^ 4);
                loop {
                    let s_end = s;
                    let mut i4 = i3;
                    while s < 15 {
                        s += 1;
                        i4 = i3 + delta(s);
                        if img[i4 as usize] != 0 {
                            break;
                        }
                    }
                    s &= 7;
                    if s != 0 && s - 1 < s_end {
                        img[i3 as usize] = RIGHT;
                    } else if img[i3 as usize] == 1 {
                        img[i3 as usize] = 2;
                    }
                    if s != prev_s {
                        pts.push(pt);
                    }
                    prev_s = s;
                    pt = [pt[0] + CC[s as usize][0], pt[1] + CC[s as usize][1]];
                    if i4 == i0 && i3 == i1 {
                        break;
                    }
                    i3 = i4;
                    s = (s + 4) & 7;
                }
            }
            found.push(pts);
            // findNext resumes at x + 1 with prev re-read from the (now marked) image
            x += 1;
            prev = at(&img, x - 1, y);
        }
        y += 1;
        x = 1;
        prev = 0;
    }
    found.reverse(); // RETR_LIST: each contour is prepended to the root's child list
    found
}

/// `cv2.minAreaRect` result ((cx, cy), (w, h), angle), float32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotRect {
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub angle: f32,
}

fn sklansky(p: &[[i32; 2]], start: i32, mut end: i32, stack: &mut [i32], nsign: i32, sign2: i32) -> usize {
    let incr = if end > start { 1 } else { -1 };
    let (mut pprev, mut pcur) = (start, start + incr);
    let mut pnext = pcur + incr;
    let mut ss = 3usize;
    if start == end || p[start as usize] == p[end as usize] {
        stack[0] = start;
        return 1;
    }
    stack[..3].copy_from_slice(&[pprev, pcur, pnext]);
    end += incr;
    while pnext != end {
        let (cury, nexty) = (p[pcur as usize][1], p[pnext as usize][1]);
        let by = nexty - cury;
        if by.signum() != nsign {
            let ax = p[pcur as usize][0] - p[pprev as usize][0];
            let bx = p[pnext as usize][0] - p[pcur as usize][0];
            let ay = cury - p[pprev as usize][1];
            let conv = ay as i64 * bx as i64 - ax as i64 * by as i64;
            if conv.signum() as i32 == sign2 && (ax != 0 || ay != 0) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[ss] = pnext;
                ss += 1;
            } else if pprev == start {
                pcur = pnext;
                stack[1] = pcur;
                pnext += incr;
                stack[2] = pnext;
            } else {
                stack[ss - 2] = pnext;
                pcur = pprev;
                pprev = stack[ss - 4];
                ss -= 1;
            }
        } else {
            pnext += incr;
            stack[ss - 1] = pnext;
        }
    }
    ss - 1
}

/// `cv::convexHull(points, clockwise=false, returnPoints=true)` for int points: same vertices, start and order.
pub fn convex_hull(data: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let total = data.len();
    if total == 0 {
        return vec![];
    }
    let mut ptr: Vec<usize> = (0..total).collect();
    ptr.sort_by(|&a, &b| data[a][0].cmp(&data[b][0]).then(data[a][1].cmp(&data[b][1])).then(a.cmp(&b)));
    let sp: Vec<[i32; 2]> = ptr.iter().map(|&i| data[i]).collect();
    let (mut miny, mut maxy) = (0, 0);
    for i in 1..total {
        if sp[miny][1] > sp[i][1] {
            miny = i;
        }
        if sp[maxy][1] < sp[i][1] {
            maxy = i;
        }
    }
    let mut hull: Vec<usize> = vec![];
    let mut stack = vec![0i32; 2 * total + 8];
    if sp[0] == sp[total - 1] {
        hull.push(0);
    } else {
        let last = total as i32 - 1;
        let tl = sklansky(&sp, 0, maxy as i32, &mut stack, -1, 1);
        let tr = sklansky(&sp, last, maxy as i32, &mut stack[tl..], -1, -1);
        // counter-clockwise output swaps the two upper chains: (offset, count)
        let ((tls, tlc), (trs, trc)) = ((tl, tr), (0, tl));
        for i in 0..tlc - 1 {
            hull.push(ptr[stack[tls + i] as usize]);
        }
        for i in (1..trc).rev() {
            hull.push(ptr[stack[trs + i] as usize]);
        }
        let stop = if trc > 2 {
            stack[trs + 1]
        } else if tlc > 2 {
            stack[tls + tlc - 2]
        } else {
            -1
        };
        let mut bl = sklansky(&sp, 0, miny as i32, &mut stack, 1, -1);
        let mut br = sklansky(&sp, last, miny as i32, &mut stack[bl..], 1, 1);
        let brs = bl;
        if stop >= 0 {
            let check = if bl > 2 {
                stack[1]
            } else if bl + br > 2 {
                stack[brs + 2 - bl]
            } else {
                -1
            };
            if check == stop || (check >= 0 && sp[check as usize] == sp[stop as usize]) {
                bl = bl.min(2);
                br = br.min(2);
            }
        }
        for i in 0..bl - 1 {
            hull.push(ptr[stack[i] as usize]);
        }
        for i in (1..br).rev() {
            hull.push(ptr[stack[brs + i] as usize]);
        }
        let n = hull.len();
        if n >= 3 {
            // cyclic shift so the original indices ascend or descend, if they can
            let (mut min_i, mut max_i, mut lt) = (0usize, 0usize, 0usize);
            for i in 1..n {
                let idx = hull[i];
                lt += (hull[i - 1] < idx) as usize;
                if lt > 1 && lt + 2 <= i {
                    break;
                }
                if idx < hull[min_i] {
                    min_i = i;
                }
                if idx > hull[max_i] {
                    max_i = i;
                }
            }
            let mm = max_i.abs_diff(min_i);
            if (mm == 1 || mm == n - 1) && (lt <= 1 || lt + 2 >= n) {
                let asc = (max_i + 1) % n == min_i;
                let i0 = if asc { min_i } else { max_i };
                if i0 > 0 {
                    let (mut j, mut i) = (i0, 0);
                    let mut tmp = Vec::with_capacity(n);
                    while i < n {
                        let cur = hull[j];
                        tmp.push(cur);
                        let nj = if j + 1 < n { j + 1 } else { 0 };
                        if i < n - 1 && asc != (cur < hull[nj]) {
                            break;
                        }
                        j = nj;
                        i += 1;
                    }
                    if i == n {
                        hull = tmp;
                    }
                }
            }
        }
    }
    hull.iter().map(|&i| data[i]).collect()
}

fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.gcc_fma(b, c)
}

/// `a*b + c` as the reference's GCC builds compute it: contracted into one FMA on aarch64 (-ffp-contract=fast);
/// two roundings on x86_64, whose baseline (the wheels' target) has no FMA instruction.
pub(crate) trait GccFma {
    fn gcc_fma(self, b: Self, c: Self) -> Self;
}
impl GccFma for f32 {
    fn gcc_fma(self, b: f32, c: f32) -> f32 {
        if cfg!(target_arch = "aarch64") {
            self.mul_add(b, c)
        } else {
            self * b + c
        }
    }
}
impl GccFma for f64 {
    fn gcc_fma(self, b: f64, c: f64) -> f64 {
        if cfg!(target_arch = "aarch64") {
            self.mul_add(b, c)
        } else {
            self * b + c
        }
    }
}

/// `rotatingCalipers(CALIPERS_MINAREARECT)` → (corner, vector1, vector2).
fn rotating_calipers(p: &[[f32; 2]]) -> [[f32; 2]; 3] {
    let n = p.len();
    let (mut vect, mut inv) = (vec![[0f32; 2]; n], vec![0f32; n]);
    let (mut left, mut bottom, mut right, mut top) = (0, 0, 0, 0);
    let mut pt0 = p[0];
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0[0], pt0[0], pt0[1], pt0[1]);
    for i in 0..n {
        if pt0[0] < left_x {
            (left_x, left) = (pt0[0], i);
        }
        if pt0[0] > right_x {
            (right_x, right) = (pt0[0], i);
        }
        if pt0[1] > top_y {
            (top_y, top) = (pt0[1], i);
        }
        if pt0[1] < bottom_y {
            (bottom_y, bottom) = (pt0[1], i);
        }
        let pt = p[if i + 1 < n { i + 1 } else { 0 }];
        let (dx, dy) = ((pt[0] - pt0[0]) as f64, (pt[1] - pt0[1]) as f64);
        vect[i] = [dx as f32, dy as f32];
        inv[i] = (1.0 / (dx * dx + dy * dy).sqrt()) as f32;
        pt0 = pt;
    }
    let mut orientation = 0f32;
    let (mut ax, mut ay) = (vect[n - 1][0] as f64, vect[n - 1][1] as f64);
    for v in &vect {
        let (bx, by) = (v[0] as f64, v[1] as f64);
        let c = ax * by - ay * bx;
        if c != 0.0 {
            orientation = if c > 0.0 { 1.0 } else { -1.0 };
            break;
        }
        (ax, ay) = (bx, by);
    }
    assert!(orientation != 0.0);
    let mut seq = [bottom, right, top, left];
    let mut minarea = f32::MAX;
    let mut buf = (0usize, 0f32, 0f32, 0f32, 0f32, 0usize);
    // firstVecIsRight: rotate90CW(v1) . v2 < 0
    let right_of = |v1: [f32; 2], v2: [f32; 2]| fma(v1[1], v2[0], -v1[0] * v2[1]) < 0.0;
    for _ in 0..n {
        let v = |i: usize| vect[seq[i]];
        let rv = [v(0), [v(1)[1], -v(1)[0]], [-v(2)[0], -v(2)[1]], [-v(3)[1], v(3)[0]]];
        let mut me = 0;
        for i in 1..4 {
            if right_of(rv[i], rv[me]) {
                me = i;
            }
        }
        let pi = seq[me];
        let (lx, ly) = (vect[pi][0] * inv[pi], vect[pi][1] * inv[pi]);
        let (base_a, base_b) = match me {
            0 => (lx, ly),
            1 => (ly, -lx),
            2 => (-lx, -ly),
            _ => (-ly, lx),
        };
        seq[me] = if seq[me] + 1 == n { 0 } else { seq[me] + 1 };
        let (dx, dy) = (p[seq[1]][0] - p[seq[3]][0], p[seq[1]][1] - p[seq[3]][1]);
        let width = fma(dx, base_a, dy * base_b);
        let (dx, dy) = (p[seq[2]][0] - p[seq[0]][0], p[seq[2]][1] - p[seq[0]][1]);
        let height = fma(-dx, base_b, dy * base_a);
        let area = width * height;
        if area <= minarea {
            minarea = area;
            buf = (seq[3], base_a, width, base_b, height, seq[0]);
        }
    }
    let (l, a1, wd, b1, ht, b) = buf;
    let (a2, b2) = (-b1, a1);
    let c1 = fma(a1, p[l][0], p[l][1] * b1);
    let c2 = fma(a2, p[b][0], p[b][1] * b2);
    let idet = 1.0 / fma(a1, b2, -(a2 * b1));
    let px = fma(c1, b2, -(c2 * b1)) * idet;
    let py = fma(a1, c2, -(a2 * c1)) * idet;
    [[px, py], [a1 * wd, b1 * wd], [a2 * ht, b2 * ht]]
}

/// `cv2.minAreaRect` on int points.
pub fn min_area_rect(pts: &[[i32; 2]]) -> RotRect {
    let hull: Vec<[f32; 2]> = convex_hull(pts).iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
    let mut r = RotRect { center: [0.0; 2], size: [0.0; 2], angle: 0.0 };
    let n = hull.len();
    if n > 2 {
        let o = rotating_calipers(&hull);
        r.center = [o[0][0] + (o[1][0] + o[2][0]) * 0.5, o[0][1] + (o[1][1] + o[2][1]) * 0.5];
        let len = |v: [f32; 2]| ((v[0] as f64) * (v[0] as f64) + (v[1] as f64) * (v[1] as f64)).sqrt() as f32;
        r.size = [len(o[1]), len(o[2])];
        r.angle = (o[1][1] as f64).atan2(o[1][0] as f64) as f32;
    } else if n == 2 {
        r.center = [(hull[0][0] + hull[1][0]) * 0.5, (hull[0][1] + hull[1][1]) * 0.5];
        let (dx, dy) = ((hull[1][0] - hull[0][0]) as f64, (hull[1][1] - hull[0][1]) as f64);
        r.size = [(dx * dx + dy * dy).sqrt() as f32, 0.0];
        r.angle = dy.atan2(dx) as f32;
    } else if n == 1 {
        r.center = hull[0];
    }
    // C++ `box.angle*180/CV_PI`: float * int stays float, then the division is in double
    r.angle = ((r.angle * 180.0) as f64 / std::f64::consts::PI) as f32;
    r
}

/// `cv2.boxPoints` (RotatedRect::points).
pub fn box_points(r: &RotRect) -> Quad {
    let ang = r.angle as f64 * std::f64::consts::PI / 180.0;
    let (b, a) = (ang.cos() as f32 * 0.5, ang.sin() as f32 * 0.5);
    let ([cx, cy], [w, h]) = (r.center, r.size);
    let p0 = [fma(-b, w, fma(-a, h, cx)), fma(-a, w, fma(b, h, cy))];
    let p1 = [fma(-b, w, fma(a, h, cx)), fma(-a, w, fma(-b, h, cy))];
    [p0, p1, [2.0 * cx - p0[0], 2.0 * cy - p0[1]], [2.0 * cx - p1[0], 2.0 * cy - p1[1]]]
}

/// `DBPostProcess.get_mini_boxes` → (box, min side).
pub fn get_mini_boxes(contour: &[[i32; 2]]) -> (Quad, f32) {
    let r = min_area_rect(contour);
    let mut p = box_points(&r);
    p.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap()); // Python sorted(): stable
    let (i1, i4) = if p[1][1] > p[0][1] { (0, 1) } else { (1, 0) };
    let (i2, i3) = if p[3][1] > p[2][1] { (2, 3) } else { (3, 2) };
    ([p[i1], p[i2], p[i3], p[i4]], r.size[0].min(r.size[1]))
}

fn clip_line(w: i64, h: i64, p1: &mut [i64; 2], p2: &mut [i64; 2]) -> bool {
    let (right, bottom) = (w - 1, h - 1);
    if w <= 0 || h <= 0 {
        return false;
    }
    let code = |p: &[i64; 2]| {
        (p[0] < 0) as i32 + (p[0] > right) as i32 * 2 + (p[1] < 0) as i32 * 4 + (p[1] > bottom) as i32 * 8
    };
    let (mut c1, mut c2) = (code(p1), code(p2));
    let lerp = |a: i64, b: i64, d1: i64, d2: i64| ((a - b) as f64 * d1 as f64 / d2 as f64) as i64;
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            p1[0] += lerp(a, p1[1], p2[0] - p1[0], p2[1] - p1[1]);
            p1[1] = a;
            c1 = (p1[0] < 0) as i32 + (p1[0] > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            p2[0] += lerp(a, p2[1], p2[0] - p1[0], p2[1] - p1[1]);
            p2[1] = a;
            c2 = (p2[0] < 0) as i32 + (p2[0] > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                p1[1] += lerp(a, p1[0], p2[1] - p1[1], p2[0] - p1[0]);
                p1[0] = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                p2[1] += lerp(a, p2[0], p2[1] - p1[1], p2[0] - p1[0]);
                p2[0] = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// OpenCV `Line()`: 8-connected LineIterator with leftToRight = true.
fn draw_line(m: &mut [u8], w: usize, h: usize, a: [i64; 2], b: [i64; 2], color: u8) {
    let (mut p1, mut p2) = (a, b);
    let outside = |p: [i64; 2]| p[0] < 0 || p[0] >= w as i64 || p[1] < 0 || p[1] >= h as i64;
    if (outside(p1) || outside(p2)) && !clip_line(w as i64, h as i64, &mut p1, &mut p2) {
        return;
    }
    let (mut dx, mut dy) = (p2[0] - p1[0], p2[1] - p1[1]);
    let (mut sx, mut sy) = (1i64, 1i64);
    if dx < 0 {
        (dx, dy, p1) = (-dx, -dy, p2);
    }
    if dy < 0 {
        (dy, sy) = (-dy, -1);
    }
    let vert = dy > dx;
    if vert {
        std::mem::swap(&mut dx, &mut dy);
        std::mem::swap(&mut sx, &mut sy);
    }
    let mut err = dx - (dy + dy);
    let (plus_delta, minus_delta) = (dx + dx, -(dy + dy));
    // x moves (shift) and y moves (step) for the "minus" and "plus" error branches
    let (mut minus_shift, mut plus_shift, mut minus_step, mut plus_step) = (sx, 0, 0, sy);
    if vert {
        std::mem::swap(&mut plus_step, &mut plus_shift);
        std::mem::swap(&mut minus_step, &mut minus_shift);
    }
    let mut p = p1;
    for _ in 0..=dx {
        m[p[1] as usize * w + p[0] as usize] = color;
        let mask = if err < 0 { -1 } else { 0 };
        err += minus_delta + (plus_delta & mask);
        p[0] += minus_shift + (plus_shift & mask);
        p[1] += minus_step + (plus_step & mask);
    }
}

#[derive(Clone, Copy, Default)]
struct Edge {
    y0: i32,
    y1: i32,
    x: i64,
    dx: i64,
    next: usize,
}
const NIL: usize = usize::MAX;

/// `cv2.fillPoly(img, [pts], color)` with LINE_8, shift 0, on a w x h u8 image.
pub fn fill_poly(m: &mut [u8], w: usize, h: usize, v: &[[i32; 2]], color: u8) {
    const ONE: i64 = 1 << 16;
    let cnt = v.len();
    if cnt == 0 {
        return;
    }
    let mut edges: Vec<Edge> = vec![];
    let sc = |p: [i32; 2]| [(p[0] as i64) << 16, p[1] as i64];
    let mut pt0 = sc(v[cnt - 1]);
    for &q in v {
        let pt1 = sc(q);
        let (mut c0, mut c1) = (pt0, pt1);
        let mut t0 = [(pt0[0] + (ONE >> 1)) >> 16, pt0[1]];
        let mut t1 = [(pt1[0] + (ONE >> 1)) >> 16, pt1[1]];
        draw_line(m, w, h, t0, t1, color);
        let out = |t: [i64; 2]| t[0] as u32 >= w as u32 || t[1] as u32 >= h as u32;
        if out(t0) || out(t1) {
            clip_line(w as i64, h as i64, &mut t0, &mut t1);
            if t0[1] != t1[1] {
                c0 = [t0[0] << 16, t0[1]];
                c1 = [t1[0] << 16, t1[1]];
            }
        } else {
            c0[0] += ONE >> 1;
            c1[0] += ONE >> 1;
        }
        if pt0[1] != pt1[1] {
            let dx = (c1[0] - c0[0]) / (c1[1] - c0[1]);
            edges.push(if pt0[1] < pt1[1] {
                Edge { y0: pt0[1] as i32, y1: pt1[1] as i32, x: c0[0] + (pt0[1] - c0[1]) * dx, dx, next: NIL }
            } else {
                Edge { y0: pt1[1] as i32, y1: pt0[1] as i32, x: c1[0] + (pt1[1] - c1[1]) * dx, dx, next: NIL }
            });
        }
        pt0 = pt1;
    }
    fill_edges(m, w, h, edges, color);
}

/// OpenCV `FillEdgeCollection` (LINE_8); pointers become indices, `head` is the local `tmp` list head.
fn fill_edges(m: &mut [u8], w: usize, h: usize, mut edges: Vec<Edge>, color: u8) {
    let total = edges.len();
    if total < 2 {
        return;
    }
    let (mut y_min, mut y_max, mut x_min, mut x_max) = (i32::MAX, i32::MIN, i64::MAX, -1i64);
    for e in &edges {
        let x1 = e.x + (e.y1 - e.y0) as i64 * e.dx;
        y_min = y_min.min(e.y0);
        y_max = y_max.max(e.y1);
        x_min = x_min.min(e.x).min(x1);
        x_max = x_max.max(e.x).max(x1);
    }
    if y_max < 0 || y_min >= h as i32 || x_max < 0 || x_min >= (w as i64) << 16 {
        return;
    }
    // ponytail: edges equal in (y0, x, dx) give the same pixels in either order, so stable vs introsort is moot
    edges.sort_by(|a, b| a.y0.cmp(&b.y0).then(a.x.cmp(&b.x)).then(a.dx.cmp(&b.dx)));
    edges.push(Edge { y0: i32::MAX, next: NIL, ..Default::default() });
    let head = edges.len();
    edges.push(Edge { next: NIL, ..Default::default() });
    let (mut i, mut e) = (0, 0);
    let y_max = y_max.min(h as i32);
    let mut y = edges[e].y0;
    while y < y_max {
        let mut draw = false;
        let mut prelast = head;
        let mut last = edges[head].next;
        while last != NIL || edges[e].y0 == y {
            if last != NIL && edges[last].y1 == y {
                edges[prelast].next = edges[last].next;
                last = edges[last].next;
                continue;
            }
            let keep = prelast;
            if last != NIL && (edges[e].y0 > y || edges[last].x < edges[e].x) {
                prelast = last;
                last = edges[last].next;
            } else if i < total {
                edges[prelast].next = e;
                edges[e].next = last;
                prelast = e;
                i += 1;
                e = i;
            } else {
                break;
            }
            if draw {
                if y >= 0 {
                    let (kx, px) = (edges[keep].x, edges[prelast].x);
                    let (x1, x2) = if kx > px { (px >> 16, kx >> 16) } else { (kx >> 16, px >> 16) };
                    let (x1, x2) = (x1 as i32, x2 as i32);
                    if x1 < w as i32 && x2 >= 0 {
                        let row = y as usize * w;
                        m[row + x1.max(0) as usize..=row + x2.min(w as i32 - 1) as usize].fill(color);
                    }
                }
                edges[keep].x += edges[keep].dx;
                edges[prelast].x += edges[prelast].dx;
            }
            draw = !draw;
        }
        // bubble sort of the active list
        let mut keep = NIL;
        loop {
            let mut prelast = head;
            let mut last = edges[head].next;
            let mut last_ex = NIL;
            while last != keep && edges[last].next != NIL {
                let te = edges[last].next;
                if edges[last].x > edges[te].x {
                    edges[prelast].next = te;
                    edges[last].next = edges[te].next;
                    edges[te].next = last;
                    prelast = te;
                    last_ex = prelast;
                } else {
                    prelast = last;
                    last = te;
                }
            }
            if last_ex == NIL {
                break;
            }
            keep = last_ex;
            if keep == edges[head].next || keep == head {
                break;
            }
        }
        y += 1;
    }
}

/// `DBPostProcess.box_score_fast`: mean of `pred` inside the int-truncated quad (fillPoly + cv2.mean).
pub fn box_score_fast(pred: &[f32], w: usize, h: usize, b: &Quad) -> f64 {
    let mn = |k: usize| b.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
    let mx = |k: usize| b.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
    let xmin = (mn(0).floor() as i32).clamp(0, w as i32 - 1);
    let xmax = (mx(0).ceil() as i32).clamp(0, w as i32 - 1);
    let ymin = (mn(1).floor() as i32).clamp(0, h as i32 - 1);
    let ymax = (mx(1).ceil() as i32).clamp(0, h as i32 - 1);
    let (mw, mh) = ((xmax - xmin + 1) as usize, (ymax - ymin + 1) as usize);
    let mut mask = vec![0u8; mw * mh];
    // float32 - int is exact here, so numpy's float64 detour changes nothing
    let pts: Vec<[i32; 2]> = b.iter().map(|p| [(p[0] - xmin as f32) as i32, (p[1] - ymin as f32) as i32]).collect();
    fill_poly(&mut mask, mw, mh, &pts, 1);
    let (mut s, mut nz) = (0f64, 0usize);
    for y in 0..mh {
        for x in 0..mw {
            if mask[y * mw + x] != 0 {
                s += pred[(y + ymin as usize) * w + x + xmin as usize] as f64;
                nz += 1;
            }
        }
    }
    if nz == 0 {
        0.0
    } else {
        s * (1.0 / nz as f64)
    }
}

/// shapely `Polygon(pts).area` and `.length` (GEOS Area::ofRingSigned / Length::ofLine; the ring is closed first).
pub fn geos_area_length(pts: &[[f64; 2]]) -> (f64, f64) {
    let mut r = pts.to_vec();
    if !r.is_empty() && r[0] != r[r.len() - 1] {
        r.push(r[0]);
    }
    let n = r.len();
    let mut area = 0.0;
    if n >= 3 {
        let x0 = r[0][0];
        let mut sum = 0.0;
        for i in 1..n - 1 {
            sum += (r[i][0] - x0) * (r[i - 1][1] - r[i + 1][1]);
        }
        area = (sum / 2.0f64).abs();
    }
    let mut len = 0.0;
    for i in 1..n {
        let (dx, dy) = (r[i][0] - r[i - 1][0], r[i][1] - r[i - 1][1]);
        len += (dx * dx + dy * dy).sqrt();
    }
    (area, len)
}

/// `DBPostProcess.unclip`: distance from GEOS area/length, points truncated toward zero (pyclipper's
/// IntPoint(np.float32)), every output path flattened as `np.array(...).reshape(-1, 1, 2)` does.
pub fn unclip(b: &Quad, ratio: f64) -> Vec<[i64; 2]> {
    let pts: Vec<[f64; 2]> = b.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    let (area, len) = geos_area_length(&pts);
    let path: Vec<[i64; 2]> = b.iter().map(|p| [p[0] as i64, p[1] as i64]).collect();
    clipper_offset_round(&path, area * ratio / len).concat()
}
