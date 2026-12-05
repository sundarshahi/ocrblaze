mod common;
use ocrblaze::cvgeom::clipper_offset_round;

fn pairs(v: &[i64]) -> Vec<[i64; 2]> {
    v.chunks(2).map(|c| [c[0], c[1]]).collect()
}

#[test]
fn clipper_parity() {
    let Some(mut r) = common::R::open("clipper.bin") else {
        return;
    };
    let (mut total, mut exact) = ([0usize; 4], [0usize; 4]);
    let mut shown = 0;
    while !r.done() {
        let cat = r.u32();
        let input = pairs(&r.i64s());
        let delta = r.f64();
        let want: Vec<Vec<[i64; 2]>> = (0..r.u32()).map(|_| pairs(&r.i64s())).collect();
        let got = clipper_offset_round(&input, delta);
        total[cat] += 1;
        if got == want {
            exact[cat] += 1;
        } else if shown < 5 {
            shown += 1;
            eprintln!("MISMATCH cat {cat} input {input:?} delta {delta:?}\n  want {want:?}\n  got  {got:?}");
        }
    }
    for c in 1..4 {
        println!("clipper cat {c}: {}/{} exact", exact[c], total[c]);
    }
    let (e, t): (usize, usize) = (exact.iter().sum(), total.iter().sum());
    println!("clipper: {e}/{t} exact");
    assert_eq!(e, t);
}
