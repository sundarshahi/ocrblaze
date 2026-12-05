mod common;
use ocrblaze::cvgeom::*;

fn pairs<T: Copy>(v: &[T]) -> Vec<[T; 2]> {
    v.chunks(2).map(|c| [c[0], c[1]]).collect()
}
fn quad(v: &[f32]) -> Quad {
    [[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]
}
fn bits(q: &Quad) -> Vec<u32> {
    q.iter().flatten().map(|v| v.to_bits()).collect()
}

struct Tally(&'static str, usize, usize, usize);
impl Tally {
    fn add(&mut self, ok: bool, msg: impl FnOnce() -> String) {
        self.1 += 1;
        if ok {
            self.2 += 1;
        } else if self.3 < 4 {
            self.3 += 1;
            eprintln!("MISMATCH {}: {}", self.0, msg());
        }
    }
    fn report(&self) -> bool {
        println!("{}: {}/{} exact", self.0, self.2, self.1);
        self.1 == self.2
    }
}

#[test]
fn units_parity() {
    let Some(mut r) = common::R::open("units.bin") else {
        return;
    };
    let (mut hull, mut rect, mut bp, mut mb) = (
        Tally("convex_hull", 0, 0, 0),
        Tally("min_area_rect", 0, 0, 0),
        Tally("box_points", 0, 0, 0),
        Tally("get_mini_boxes", 0, 0, 0),
    );
    for _ in 0..r.u32() {
        let pts = pairs(&r.i32s());
        let h = pairs(&r.i32s());
        let rr = r.f32s();
        let b = quad(&r.f32s());
        let m = quad(&r.f32s());
        let ss = r.f64();
        let gh = convex_hull(&pts);
        hull.add(gh == h, || format!("{pts:?}\n want {h:?}\n got {gh:?}"));
        let gr = min_area_rect(&pts);
        let g = [gr.center[0], gr.center[1], gr.size[0], gr.size[1], gr.angle];
        rect.add(g.iter().map(|v| v.to_bits()).eq(rr.iter().map(|v| v.to_bits())), || {
            format!("{pts:?}\n want {rr:?}\n got {g:?}")
        });
        let want_r = RotRect { center: [rr[0], rr[1]], size: [rr[2], rr[3]], angle: rr[4] };
        let gb = box_points(&want_r);
        bp.add(bits(&gb) == bits(&b), || format!("{want_r:?}\n want {b:?}\n got {gb:?}"));
        let (gm, gs) = get_mini_boxes(&pts);
        mb.add(bits(&gm) == bits(&m) && gs as f64 == ss, || format!("{pts:?}\n want {m:?} {ss}\n got {gm:?} {gs}"));
    }
    let mut fill = Tally("fill_poly", 0, 0, 0);
    for _ in 0..r.u32() {
        let (w, h) = (r.u32(), r.u32());
        let pts = pairs(&r.i32s());
        let want = r.u8s();
        let mut got = vec![0u8; w * h];
        fill_poly(&mut got, w, h, &pts, 1);
        fill.add(got == want, || format!("{w}x{h} {pts:?}"));
    }
    let mut score = Tally("box_score_fast", 0, 0, 0);
    for _ in 0..r.u32() {
        let (w, h) = (r.u32(), r.u32());
        let pred = r.f32s();
        let b = quad(&r.f32s());
        let want = r.f64();
        let got = box_score_fast(&pred, w, h, &b);
        score.add(got.to_bits() == want.to_bits(), || format!("{w}x{h} {b:?} want {want} got {got}"));
    }
    let (mut geos, mut unc) = (Tally("geos_area_length", 0, 0, 0), Tally("unclip", 0, 0, 0));
    for _ in 0..r.u32() {
        let b = quad(&r.f32s());
        let (a, l) = (r.f64(), r.f64());
        let want = pairs(&r.i64s());
        let pts: Vec<[f64; 2]> = b.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        let (ga, gl) = geos_area_length(&pts);
        geos.add(ga.to_bits() == a.to_bits() && gl.to_bits() == l.to_bits(), || {
            format!("{b:?} want {a} {l} got {ga} {gl}")
        });
        let got = unclip(&b, 1.5);
        unc.add(got == want, || format!("{b:?}\n want {want:?}\n got {got:?}"));
    }
    let mut cont = Tally("find_contours", 0, 0, 0);
    for _ in 0..r.u32() {
        let (w, h) = (r.u32(), r.u32());
        let bm = r.u8s();
        let want: Vec<Vec<[i32; 2]>> = (0..r.u32()).map(|_| pairs(&r.i32s())).collect();
        let got = find_contours(&bm, w, h);
        cont.add(got == want, || format!("{w}x{h} {bm:?}\n want {want:?}\n got {got:?}"));
    }
    let all = [hull, rect, bp, mb, fill, score, geos, unc, cont];
    let ok = all.iter().map(|t| t.report()).fold(true, |a, b| a & b);
    assert!(ok);
}

fn e2e(file: &str, label: &'static str) {
    let Some(mut r) = common::R::open(file) else {
        return;
    };
    let (mut cn, mut bx) = (Tally("contour count", 0, 0, 0), Tally(label, 0, 0, 0));
    let mut nboxes = 0;
    for _ in 0..r.u32() {
        let (pw, ph, dw, dh) = (r.u32(), r.u32(), r.u32(), r.u32());
        let pred = r.f32s();
        let ncont = r.u32();
        let want: Vec<Quad> = r.f32s().chunks(8).map(quad).collect();
        let bin: Vec<u8> = pred.iter().map(|&v| (v > 0.3) as u8).collect();
        let gc = find_contours(&bin, pw, ph).len();
        cn.add(gc == ncont, || format!("{pw}x{ph}: want {ncont} got {gc}"));
        let got = db_boxes(&pred, pw, ph, dw, dh);
        nboxes += want.len();
        bx.add(got == want, || {
            let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            format!(
                "{pw}x{ph}->{dw}x{dh}: {} vs {} boxes, first diff #{first}: want {:?} got {:?}",
                want.len(),
                got.len(),
                want.get(first),
                got.get(first)
            )
        });
    }
    println!("{label}: {nboxes} boxes in total");
    assert!(cn.report() & bx.report());
}

#[test]
fn synth_parity() {
    e2e("synth.bin", "db_boxes synthetic maps");
}

#[test]
fn real_parity() {
    e2e("real.bin", "db_boxes real detector maps");
}
