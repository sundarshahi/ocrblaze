//! The few Python/numpy number rules RapidOCR's output depends on, reproduced exactly (checked against the
//! reference image by parity/py/cases.py).

/// Python's round(x, nd): correctly rounded on the exact binary value, ties to even.
pub fn round(x: f64, nd: usize) -> f64 {
    // Rust's fixed-precision formatting is exact and ties to even, like CPython's dtoa mode 3.
    format!("{x:.nd$}").parse().unwrap()
}

/// numpy's ndarray.round(nd) for float64: rint(x * 10**nd) / 10**nd.
pub fn np_round(x: f64, nd: i32) -> f64 {
    let f = 10f64.powi(nd);
    (x * f).round_ties_even() / f
}

/// numpy's pairwise sum (loops_utils.h.src), the order np.add.reduce adds a contiguous float64 array in.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(-0.0, |s, v| s + v)
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &a[i..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// np.mean of a 1-D float64 array.
pub fn mean(a: &[f64]) -> f64 {
    pairwise_sum(a) / a.len() as f64
}

/// np.argsort(v) with the default kind, as numpy 2.3 runs it on this CPU: x86-simd-sort on x86_64 CPUs with
/// AVX512_SKX (8 lanes) or AVX2 (4 lanes), its own introsort everywhere else. Each leaves equal values in its own
/// order, so each is replayed exactly.
pub fn argsort(v: &[f64]) -> Vec<usize> {
    match simd_sort_lanes() {
        0 => introsort(v),
        lanes => crate::xss::argsort(v, lanes),
    }
}

/// The lanes numpy's x86_simd_argsort dispatch picks here (0 = none): its AVX512_SKX target needs AVX-512
/// F/CD/BW/DQ/VL, its AVX2 target AVX2 (+ F16C, which numpy's AVX2 implies).
pub fn simd_sort_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("avx512f") && has!("avx512cd") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl") {
            return 8;
        }
        if has!("avx2") && has!("f16c") {
            return 4;
        }
    }
    0
}

/// numpy's introsort (aquicksort_, quicksort.cpp), whose order of equal values is what it is, so it has to be
/// this exact algorithm.
pub fn introsort(v: &[f64]) -> Vec<usize> {
    let less = |a: f64, b: f64| a < b || (b.is_nan() && !a.is_nan());
    let mut t: Vec<usize> = (0..v.len()).collect();
    if t.len() < 2 {
        return t;
    }
    let (mut pl, mut pr) = (0usize, t.len() - 1);
    let mut stack: Vec<(usize, usize, i32)> = vec![];
    let mut cdepth = (usize::BITS - 1 - t.len().leading_zeros()) as i32 * 2;
    loop {
        if cdepth < 0 {
            aheapsort(v, &mut t[pl..=pr], less);
        } else {
            while pr - pl > 15 {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                if less(v[t[pr]], v[t[pm]]) {
                    t.swap(pr, pm);
                }
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                let vp = v[t[pm]];
                let (mut pi, mut pj) = (pl, pr - 1);
                t.swap(pm, pj);
                loop {
                    pi += 1;
                    while less(v[t[pi]], vp) {
                        pi += 1;
                    }
                    pj -= 1;
                    while less(vp, v[t[pj]]) {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                t.swap(pi, pr - 1);
                cdepth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let vi = t[pi];
                let mut pj = pi;
                while pj > pl && less(v[vi], v[t[pj - 1]]) {
                    t[pj] = t[pj - 1];
                    pj -= 1;
                }
                t[pj] = vi;
            }
        }
        let Some((l, r, d)) = stack.pop() else { break };
        (pl, pr, cdepth) = (l, r, d);
    }
    t
}

/// aheapsort_ (npysort_heapsort.h), numpy's fallback when the quicksort recursion gets too deep.
fn aheapsort(v: &[f64], s: &mut [usize], less: impl Fn(f64, f64) -> bool) {
    let mut n = s.len();
    let a = |i: usize| i - 1; // numpy indexes the heap from 1
    let mut l = n >> 1;
    while l > 0 {
        let tmp = s[a(l)];
        let (mut i, mut j) = (l, l << 1);
        while j <= n {
            if j < n && less(v[s[a(j)]], v[s[a(j + 1)]]) {
                j += 1;
            }
            if less(v[tmp], v[s[a(j)]]) {
                s[a(i)] = s[a(j)];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        s[a(i)] = tmp;
        l -= 1;
    }
    while n > 1 {
        let tmp = s[a(n)];
        s[a(n)] = s[a(1)];
        n -= 1;
        let (mut i, mut j) = (1, 2);
        while j <= n {
            if j < n && less(v[s[a(j)]], v[s[a(j + 1)]]) {
                j += 1;
            }
            if less(v[tmp], v[s[a(j)]]) {
                s[a(i)] = s[a(j)];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        s[a(i)] = tmp;
    }
}

/// Python's str.isspace() for one character (what str.strip() removes).
pub fn isspace(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

#[cfg(test)]
mod tests {
    use super::*;

    /// parity/py/data/cases.json, written by parity/py/cases.py inside the Python reference's image (parity/run.sh py).
    #[test]
    fn matches_python() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/parity/py/data/cases.json");
        let Ok(raw) = std::fs::read_to_string(path) else {
            return eprintln!("SKIPPED: no {path}; run parity/run.sh py");
        };
        let c: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let f = |v: &serde_json::Value| v.as_f64().unwrap();
        let mut n = 0;
        for r in c["round"].as_array().unwrap() {
            let (x, nd, want) = (f(&r[0]), r[1].as_u64().unwrap() as usize, f(&r[2]));
            assert_eq!(round(x, nd).to_bits(), want.to_bits(), "round({x:?}, {nd})");
            n += 1;
        }
        for r in c["np_round"].as_array().unwrap() {
            let (x, want) = (f(&r[0]), f(&r[1]));
            assert_eq!(np_round(x, 5).to_bits(), want.to_bits(), "np.round({x:?}, 5)");
            n += 1;
        }
        for r in c["mean"].as_array().unwrap() {
            let xs: Vec<f64> = r[0].as_array().unwrap().iter().map(f).collect();
            assert_eq!(mean(&xs).to_bits(), f(&r[1]).to_bits(), "mean of {} values", xs.len());
            n += 1;
        }
        for r in c["argsort"].as_array().unwrap() {
            let xs: Vec<f64> = r[0].as_array().unwrap().iter().map(f).collect();
            let want: Vec<usize> = r[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            assert_eq!(argsort(&xs), want, "argsort of {} values", xs.len());
            n += 1;
        }
        let space: Vec<u32> = c["isspace"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        for cp in 0..0x11000u32 {
            if let Some(ch) = char::from_u32(cp) {
                assert_eq!(isspace(ch), space.contains(&cp), "isspace U+{cp:04X}");
            }
        }
        eprintln!("{n} cases + isspace over the BMP+ identical to Python");
    }
}
