//! np.argsort of float64 on x86_64 (numpy 2.x): numpy hands it to Intel's x86-simd-sort (the copy numpy 2.3.5
//! pins, commit 6a7a01d), with 8 lanes on AVX512_SKX CPUs and 4 lanes on AVX2 ones. Equal values come out in
//! whatever order its sorting networks and compress-stores leave them, so this replays them lane by lane:
//! `xss_argsort`, `argsort_`, `argsort_n_vec`, the 4/8-lane networks, `argpartition_unrolled` with the AVX-512
//! and AVX2 compress-stores, and the `std::sort` (libstdc++) it falls back to when the quicksort stops
//! making progress. No NaN handling: the caller's values never hold NaN.

type Reg = Vec<(f64, usize)>; // one register: (key, index) per lane

// x86 MINPD/MAXPD: the second operand unless the first is strictly smaller/larger.
fn mn(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}
fn mx(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// kv cmp_merge(in1 = r, in2 = r permuted by `p`, mask): lanes in `mask` take the max, the rest the min; a lane
/// keeps its own index when its new key equals its old one.
fn cmp_merge(r: &mut Reg, p: impl Fn(usize) -> usize, mask: u32) {
    let o = r.clone();
    for (i, l) in r.iter_mut().enumerate() {
        let (k1, i1) = o[i];
        let (k2, i2) = o[p(i)];
        let k = if mask >> i & 1 == 1 { mx(k2, k1) } else { mn(k2, k1) };
        *l = (k, if k == k1 { i1 } else { i2 });
    }
}
fn swap_n(s: usize) -> impl Fn(usize) -> usize {
    move |i| i ^ (s / 2)
}
fn reverse_n(s: usize) -> impl Fn(usize) -> usize {
    move |i| i ^ (s - 1)
}

fn sort_reg(r: &mut Reg) {
    if r.len() == 4 {
        cmp_merge(r, reverse_n(2), 0xA);
        cmp_merge(r, reverse_n(4), 0xC);
        cmp_merge(r, swap_n(2), 0xA);
    } else {
        cmp_merge(r, reverse_n(2), 0xAA);
        cmp_merge(r, reverse_n(4), 0xCC);
        cmp_merge(r, swap_n(2), 0xAA);
        cmp_merge(r, reverse_n(8), 0xF0);
        cmp_merge(r, swap_n(4), 0xCC);
        cmp_merge(r, swap_n(2), 0xAA);
    }
}

fn bitonic_merge_reg(r: &mut Reg) {
    if r.len() == 8 {
        cmp_merge(r, swap_n(8), 0xF0);
    }
    cmp_merge(r, swap_n(4), if r.len() == 8 { 0xCC } else { 0xC });
    cmp_merge(r, swap_n(2), if r.len() == 8 { 0xAA } else { 0xA });
}

/// COEX of two registers, lane by lane: the first gets the min, the second the max; equal keys stay put.
fn coex(v: &mut [Reg], a: usize, b: usize) {
    for l in 0..v[a].len() {
        let ((k1, i1), (k2, i2)) = (v[a][l], v[b][l]);
        let (lo, hi) = (mn(k1, k2), mx(k1, k2));
        let eq = lo == k1;
        v[a][l] = (lo, if eq { i1 } else { i2 });
        v[b][l] = (hi, if eq { i2 } else { i1 });
    }
}

fn bitonic_merge_n_vec(v: &mut [Reg]) {
    let n = v.len();
    for i in 0..n / 2 {
        v[n - 1 - i].reverse();
        coex(v, i, n - 1 - i);
        v[n - 1 - i].reverse();
    }
    let mut num = n / 2;
    while num >= 2 {
        for j in (0..n).step_by(num) {
            for i in 0..num / 2 {
                coex(v, i + j, i + j + num / 2);
            }
        }
        num /= 2;
    }
    for r in v.iter_mut() {
        bitonic_merge_reg(r);
    }
}

/// argsort_n<.., 256>: up to 256 values in registers, padded with +inf keys and u64::MAX indices.
fn argsort_n(arr: &[f64], arg: &mut [usize], lanes: usize) {
    let n = arg.len();
    let mut nv = 256 / lanes;
    while nv > 1 && n * 2 <= nv * lanes {
        nv /= 2;
    }
    let mut v: Vec<Reg> = (0..nv)
        .map(|r| {
            (0..lanes).map(|l| arg.get(r * lanes + l).map_or((f64::INFINITY, usize::MAX), |&i| (arr[i], i))).collect()
        })
        .collect();
    v.iter_mut().for_each(sort_reg);
    let mut per = 2;
    while per <= nv {
        for g in v.chunks_mut(per) {
            bitonic_merge_n_vec(g);
        }
        per *= 2;
    }
    for (k, a) in arg.iter_mut().enumerate() {
        *a = v[k / lanes][k % lanes].1;
    }
}

/// One register partitioned around the pivot: indices with key < pivot to `l`, the rest towards `r_end`
/// (the AVX-512 and AVX2 compress-stores place them differently). Returns how many were >= pivot.
fn partition_vec(
    arg: &mut [usize],
    l: usize,
    r_end: usize,
    regv: &[(f64, usize)],
    pivot: f64,
    lo: &mut f64,
    hi: &mut f64,
) -> usize {
    let lanes = regv.len();
    let ge: Vec<bool> = regv.iter().map(|&(k, _)| k >= pivot).collect();
    let n_ge = ge.iter().filter(|&&g| g).count();
    if lanes == 8 {
        let (mut a, mut b) = (l, r_end - n_ge);
        for (j, &(_, i)) in regv.iter().enumerate() {
            if ge[j] {
                arg[b] = i;
                b += 1;
            } else {
                arg[a] = i;
                a += 1;
            }
        }
    } else {
        // avx2_double_compressstore64: < pivot from slot 0 up, >= pivot from slot 3 down; the whole register is
        // stored at l, then at r_end - 4
        let mut t = [0usize; 4];
        let (mut a, mut b) = (0, 4);
        for (j, &(_, i)) in regv.iter().enumerate() {
            if ge[j] {
                b -= 1;
                t[b] = i;
            } else {
                t[a] = i;
                a += 1;
            }
        }
        arg[l..l + 4].copy_from_slice(&t);
        arg[r_end - 4..r_end].copy_from_slice(&t);
    }
    for &(k, _) in regv {
        *lo = mn(k, *lo);
        *hi = mx(k, *hi);
    }
    n_ge
}

fn gather(arr: &[f64], arg: &[usize], at: usize, lanes: usize) -> Reg {
    arg[at..at + lanes].iter().map(|&i| (arr[i], i)).collect()
}

/// argpartition_unrolled<vtype, argtype, 4> over arg[left..right).
fn argpartition_unrolled(
    arr: &[f64],
    arg: &mut [usize],
    mut left: usize,
    mut right: usize,
    pivot: f64,
    smallest: &mut f64,
    biggest: &mut f64,
    lanes: usize,
) -> usize {
    const U: usize = 4;
    assert!(right - left > 8 * U * lanes, "only reached above 256 values");
    for _ in 0..(right - left) % (U * lanes) {
        let k = arr[arg[left]];
        *smallest = if k < *smallest { k } else { *smallest };
        *biggest = if *biggest < k { k } else { *biggest };
        if !(k < pivot) {
            right -= 1;
            arg.swap(left, right);
        } else {
            left += 1;
        }
    }
    if left == right {
        return left;
    }
    let (mut lo, mut hi) = (*smallest, *biggest);
    let vl: Vec<Reg> = (0..U).map(|i| gather(arr, arg, left + lanes * i, lanes)).collect();
    let vr: Vec<Reg> = (0..U).map(|i| gather(arr, arg, right - lanes * (U - i), lanes)).collect();
    let mut r_store = right - lanes;  // size_t in C++: the last store can step below 0 and wraps back
    let mut l_store = left;
    left += U * lanes;
    right -= U * lanes;
    while right != left {
        let cur: Vec<Reg> = if r_store.wrapping_add(lanes) - right < left - l_store {
            right -= U * lanes;
            (0..U).map(|i| gather(arr, arg, right + i * lanes, lanes)).collect()
        } else {
            let c = (0..U).map(|i| gather(arr, arg, left + i * lanes, lanes)).collect();
            left += U * lanes;
            c
        };
        for r in &cur {
            let g = partition_vec(arg, l_store, r_store.wrapping_add(lanes), r, pivot, &mut lo, &mut hi);
            l_store += lanes - g;
            r_store = r_store.wrapping_sub(g);
        }
    }
    for r in vl.iter().chain(&vr) {
        let g = partition_vec(arg, l_store, r_store.wrapping_add(lanes), r, pivot, &mut lo, &mut hi);
        l_store += lanes - g;
        r_store = r_store.wrapping_sub(g);
    }
    *smallest = lo;
    *biggest = hi;
    l_store
}

/// get_pivot_64bit: the 5th of 8 (AVX-512) or the 3rd of 4 (AVX2) evenly spaced samples, by value.
fn pivot(arr: &[f64], arg: &[usize], left: usize, right: usize, lanes: usize) -> f64 {
    let size = (right - left) / lanes;
    let mut s: Vec<f64> = (1..=lanes).map(|k| arr[arg[left + k * size]]).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[lanes / 2]
}

fn argsort_(arr: &[f64], arg: &mut [usize], left: usize, right: usize, max_iters: i64, lanes: usize) {
    if max_iters <= 0 {
        std_sort(arg, left, right + 1, &|a, b| arr[a] < arr[b]);
        return;
    }
    if right + 1 - left <= 256 {
        argsort_n(arr, &mut arg[left..=right], lanes);
        return;
    }
    let p = pivot(arr, arg, left, right, lanes);
    let (mut smallest, mut biggest) = (f64::INFINITY, f64::NEG_INFINITY);
    let pi = argpartition_unrolled(arr, arg, left, right + 1, p, &mut smallest, &mut biggest, lanes);
    if p != smallest {
        argsort_(arr, arg, left, pi - 1, max_iters - 1, lanes);
    }
    if p != biggest {
        argsort_(arr, arg, pi, right, max_iters - 1, lanes);
    }
}

/// np.argsort(v) as x86-simd-sort computes it with `lanes` 8 (AVX-512) or 4 (AVX2).
pub fn argsort(v: &[f64], lanes: usize) -> Vec<usize> {
    let mut arg: Vec<usize> = (0..v.len()).collect();
    if v.len() > 1 && !v.windows(2).all(|w| !(w[1] < w[0])) {
        let max_iters = 2 * (v.len() as f64).log2() as i64;
        argsort_(v, &mut arg, 0, v.len() - 1, max_iters, lanes);
    }
    arg
}

// ---------------- libstdc++ std::sort (introsort, threshold 16, heapsort at depth 0) ----------------

fn std_sort(a: &mut [usize], first: usize, last: usize, lt: &dyn Fn(usize, usize) -> bool) {
    if first == last {
        return;
    }
    let n = last - first;
    introsort_loop(a, first, last, 2 * (usize::BITS - 1 - n.leading_zeros()) as usize, lt);
    if n > 16 {
        insertion_sort(a, first, first + 16, lt);
        for i in first + 16..last {
            unguarded_linear_insert(a, i, lt);
        }
    } else {
        insertion_sort(a, first, last, lt);
    }
}

fn introsort_loop(a: &mut [usize], first: usize, mut last: usize, mut depth: usize, lt: &dyn Fn(usize, usize) -> bool) {
    while last - first > 16 {
        if depth == 0 {
            heap_sort(a, first, last, lt);
            return;
        }
        depth -= 1;
        let mid = first + (last - first) / 2;
        move_median_to_first(a, first, first + 1, mid, last - 1, lt);
        let cut = unguarded_partition(a, first + 1, last, first, lt);
        introsort_loop(a, cut, last, depth, lt);
        last = cut;
    }
}

fn move_median_to_first(a: &mut [usize], r: usize, x: usize, y: usize, z: usize, lt: &dyn Fn(usize, usize) -> bool) {
    let c = |i: usize, j: usize| lt(a[i], a[j]);
    let m = if c(x, y) {
        if c(y, z) {
            y
        } else if c(x, z) {
            z
        } else {
            x
        }
    } else if c(x, z) {
        x
    } else if c(y, z) {
        z
    } else {
        y
    };
    a.swap(r, m);
}

fn unguarded_partition(
    a: &mut [usize],
    mut first: usize,
    mut last: usize,
    pivot: usize,
    lt: &dyn Fn(usize, usize) -> bool,
) -> usize {
    loop {
        while lt(a[first], a[pivot]) {
            first += 1;
        }
        last -= 1;
        while lt(a[pivot], a[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        a.swap(first, last);
        first += 1;
    }
}

fn insertion_sort(a: &mut [usize], first: usize, last: usize, lt: &dyn Fn(usize, usize) -> bool) {
    for i in first + 1..last {
        if lt(a[i], a[first]) {
            let v = a[i];
            a.copy_within(first..i, first + 1);
            a[first] = v;
        } else {
            unguarded_linear_insert(a, i, lt);
        }
    }
}

fn unguarded_linear_insert(a: &mut [usize], mut last: usize, lt: &dyn Fn(usize, usize) -> bool) {
    let v = a[last];
    while lt(v, a[last - 1]) {
        a[last] = a[last - 1];
        last -= 1;
    }
    a[last] = v;
}

// std::__partial_sort(first, last, last): __make_heap then __sort_heap
fn heap_sort(a: &mut [usize], first: usize, last: usize, lt: &dyn Fn(usize, usize) -> bool) {
    let len = last - first;
    if len >= 2 {
        let mut parent = (len - 2) / 2;
        loop {
            let v = a[first + parent];
            adjust_heap(a, first, parent, len, v, lt);
            if parent == 0 {
                break;
            }
            parent -= 1;
        }
    }
    let mut end = last;
    while end - first > 1 {
        end -= 1;
        let v = a[end];
        a[end] = a[first];
        adjust_heap(a, first, 0, end - first, v, lt);
    }
}

fn adjust_heap(
    a: &mut [usize],
    first: usize,
    mut hole: usize,
    len: usize,
    v: usize,
    lt: &dyn Fn(usize, usize) -> bool,
) {
    let top = hole;
    let mut child = hole;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if lt(a[first + child], a[first + child - 1]) {
            child -= 1;
        }
        a[first + hole] = a[first + child];
        hole = child;
    }
    if len & 1 == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        a[first + hole] = a[first + child - 1];
        hole = child - 1;
    }
    // __push_heap
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && lt(a[first + parent], v) {
        a[first + hole] = a[first + parent];
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    a[first + hole] = v;
}

#[cfg(test)]
mod tests {
    #[test]
    fn sorts() {
        let mut s = 7u64;
        for n in [2usize, 3, 5, 9, 31, 64, 200, 256, 257, 300, 700, 1500] {
            for pool in [3u64, 1000] {
                let v: Vec<f64> = (0..n)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((s >> 33) % pool) as f64 * 0.5
                    })
                    .collect();
                for lanes in [4, 8] {
                    let a = super::argsort(&v, lanes);
                    let mut seen = a.clone();
                    seen.sort();
                    assert_eq!(seen, (0..n).collect::<Vec<_>>(), "a permutation, n={n}");
                    assert!(a.windows(2).all(|w| v[w[0]] <= v[w[1]]), "sorted, n={n} lanes={lanes}");
                }
            }
        }
    }
}
