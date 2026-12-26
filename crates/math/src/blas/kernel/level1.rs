//! Kernels on contiguous vectors: the inner loops of BLAS levels 1 and 2.
//!
//! The results for one element of a vector do not depend on its position, nor
//! on how many columns or rows a fused kernel handles at once.

use num_complex::Complex;

use super::simd::{MAX_LANES, Simd};
use crate::blas::BlasScalar;

/// `y += s[0] * cols[0] + s[1] * cols[1] + ..`, one column after the other.
#[inline(always)]
pub unsafe fn axpy_real<S: Simd, const K: usize>(
    n: usize,
    s: *const S::E,
    _conj: bool,
    cols: *const *const S::E,
    y: *mut S::E,
) {
    let s: [S::V; K] = std::array::from_fn(|c| S::splat(*s.add(c)));
    let cols: [*const S::E; K] = std::array::from_fn(|c| *cols.add(c));
    let mut i = 0;
    while i + 2 * S::LANES <= n {
        let mut v0 = S::load(y.add(i));
        let mut v1 = S::load(y.add(i + S::LANES));
        each!(C in [0 1 2 3] {
            if C < K {
                let c = cols[C % K].add(i);
                v0 = S::fma(S::load(c), s[C % K], v0);
                v1 = S::fma(S::load(c.add(S::LANES)), s[C % K], v1);
            }
        });
        S::store(y.add(i), v0);
        S::store(y.add(i + S::LANES), v1);
        i += 2 * S::LANES;
    }
    while i < n {
        let m = (n - i).min(S::LANES);
        let mut v = S::load_n(y.add(i), m);
        for c in 0..K {
            // Unused lanes multiply 0 by 0, which raises no flags.
            v = S::fma(S::load_n(cols[c].add(i), m), S::keep(s[c], m), v);
        }
        S::store_n(y.add(i), v, m);
        i += m;
    }
}

/// Complex counterpart of [`axpy_real`]; `conj` conjugates the columns.
#[inline(always)]
pub unsafe fn axpy_complex<S: Simd, const K: usize>(
    n: usize,
    s: *const Complex<S::E>,
    conj: bool,
    cols: *const *const Complex<S::E>,
    y: *mut Complex<S::E>,
) {
    // With x = [re, im, ..]: s * x = x * straight + swap(x) * crossed.
    let straight: [S::V; K] = std::array::from_fn(|c| {
        let re = (*s.add(c)).re;
        S::alternate(re, if conj { -re } else { re })
    });
    let crossed: [S::V; K] = std::array::from_fn(|c| {
        let im = (*s.add(c)).im;
        S::alternate(if conj { im } else { -im }, im)
    });
    let cols: [*const S::E; K] = std::array::from_fn(|c| (*cols.add(c)).cast());
    let y = y.cast::<S::E>();
    let n = 2 * n;
    let mut i = 0;
    while i + 2 * S::LANES <= n {
        let mut v0 = S::load(y.add(i));
        let mut v1 = S::load(y.add(i + S::LANES));
        each!(C in [0 1 2 3] {
            if C < K {
                let c = cols[C % K].add(i);
                let (x0, x1) = (S::load(c), S::load(c.add(S::LANES)));
                v0 = S::fma(x0, straight[C % K], v0);
                v1 = S::fma(x1, straight[C % K], v1);
                v0 = S::fma(S::swap(x0), crossed[C % K], v0);
                v1 = S::fma(S::swap(x1), crossed[C % K], v1);
            }
        });
        S::store(y.add(i), v0);
        S::store(y.add(i + S::LANES), v1);
        i += 2 * S::LANES;
    }
    while i < n {
        let m = (n - i).min(S::LANES);
        let mut v = S::load_n(y.add(i), m);
        for c in 0..K {
            let x = S::load_n(cols[c].add(i), m);
            v = S::fma(x, S::keep(straight[c], m), v);
            v = S::fma(S::swap(x), S::keep(crossed[c], m), v);
        }
        S::store_n(y.add(i), v, m);
        i += m;
    }
}

/// `out[r] = sum(rows[r] * x)` for `K` rows, with `U` accumulators each.
#[inline(always)]
pub unsafe fn dot_real<S: Simd, const K: usize, const U: usize>(
    n: usize,
    rows: *const *const S::E,
    _conj_rows: bool,
    x: *const S::E,
    _conj_x: bool,
    out: *mut S::E,
) {
    let rows: [*const S::E; K] = std::array::from_fn(|r| *rows.add(r));
    let mut acc = [[S::zero(); U]; K];
    let mut i = 0;
    while i + U * S::LANES <= n {
        each!(W in [0 1 2 3] {
            if W < U {
                let v = S::load(x.add(i + W * S::LANES));
                each!(R in [0 1 2 3] {
                    if R < K {
                        let a = S::load(rows[R % K].add(i + W * S::LANES));
                        acc[R % K][W % U] = S::fma(a, v, acc[R % K][W % U]);
                    }
                });
            }
        });
        i += U * S::LANES;
    }
    while i < n {
        let m = (n - i).min(S::LANES);
        let v = S::load_n(x.add(i), m);
        for r in 0..K {
            acc[r][0] = S::fma(S::load_n(rows[r].add(i), m), v, acc[r][0]);
        }
        i += m;
    }
    for r in 0..K {
        out.add(r).write(S::sum(total::<S, U>(&acc[r])));
    }
}

/// Complex counterpart of [`dot_real`], conjugating either factor on request.
#[inline(always)]
pub unsafe fn dot_complex<S: Simd, const K: usize, const U: usize>(
    n: usize,
    rows: *const *const Complex<S::E>,
    conj_rows: bool,
    x: *const Complex<S::E>,
    conj_x: bool,
    out: *mut Complex<S::E>,
) {
    let rows: [*const S::E; K] = std::array::from_fn(|r| (*rows.add(r)).cast());
    let x = x.cast::<S::E>();
    // [re * re, im * im, ..] and [re * im, im * re, ..]
    let mut straight = [[S::zero(); U]; K];
    let mut crossed = [[S::zero(); U]; K];
    let n = 2 * n;
    let mut i = 0;
    while i + U * S::LANES <= n {
        each!(W in [0 1 2 3] {
            if W < U {
                let v = S::load(x.add(i + W * S::LANES));
                let s = S::swap(v);
                each!(R in [0 1 2 3] {
                    if R < K {
                        let a = S::load(rows[R % K].add(i + W * S::LANES));
                        straight[R % K][W % U] = S::fma(a, v, straight[R % K][W % U]);
                        crossed[R % K][W % U] = S::fma(a, s, crossed[R % K][W % U]);
                    }
                });
            }
        });
        i += U * S::LANES;
    }
    while i < n {
        let m = (n - i).min(S::LANES);
        let v = S::load_n(x.add(i), m);
        for r in 0..K {
            let a = S::load_n(rows[r].add(i), m);
            straight[r][0] = S::fma(a, v, straight[r][0]);
            crossed[r][0] = S::fma(a, S::swap(v), crossed[r][0]);
        }
        i += m;
    }
    for r in 0..K {
        let (straight, crossed) = (total::<S, U>(&straight[r]), total::<S, U>(&crossed[r]));
        out.add(r).write(complex_sum::<S>(straight, crossed, conj_rows, conj_x));
    }
}

/// Both products with four columns `C` of a symmetric matrix in one pass:
/// `y += C * s` and `out[c] = sum(C[:, c] * x)`.
#[inline(always)]
pub unsafe fn symv4_real<S: Simd>(
    n: usize,
    cols: *const *const S::E,
    s: *const S::E,
    _conj_axpy: bool,
    y: *mut S::E,
    x: *const S::E,
    _conj_dot: bool,
    out: *mut S::E,
) {
    let cols: [*const S::E; 4] = std::array::from_fn(|c| *cols.add(c));
    let s: [S::V; 4] = std::array::from_fn(|c| S::splat(*s.add(c)));
    let mut acc = [S::zero(); 4];
    let mut i = 0;
    while i + S::LANES <= n {
        let mut v = S::load(y.add(i));
        let w = S::load(x.add(i));
        each!(C in [0 1 2 3] {
            let a = S::load(cols[C].add(i));
            v = S::fma(a, s[C], v);
            acc[C] = S::fma(a, w, acc[C]);
        });
        S::store(y.add(i), v);
        i += S::LANES;
    }
    if i < n {
        let m = n - i;
        let mut v = S::load_n(y.add(i), m);
        let w = S::load_n(x.add(i), m);
        for c in 0..4 {
            let a = S::load_n(cols[c].add(i), m);
            v = S::fma(a, S::keep(s[c], m), v);
            acc[c] = S::fma(a, w, acc[c]);
        }
        S::store_n(y.add(i), v, m);
    }
    for c in 0..4 {
        out.add(c).write(S::sum(acc[c]));
    }
}

/// Complex counterpart of [`symv4_real`]; the flags conjugate `C` in the first
/// and in the second product.
#[inline(always)]
pub unsafe fn symv4_complex<S: Simd>(
    n: usize,
    cols: *const *const Complex<S::E>,
    s: *const Complex<S::E>,
    conj_axpy: bool,
    y: *mut Complex<S::E>,
    x: *const Complex<S::E>,
    conj_dot: bool,
    out: *mut Complex<S::E>,
) {
    let cols: [*const S::E; 4] = std::array::from_fn(|c| (*cols.add(c)).cast());
    // As in `axpy_complex` and `dot_complex`.
    let along: [S::V; 4] = std::array::from_fn(|c| {
        let re = (*s.add(c)).re;
        S::alternate(re, if conj_axpy { -re } else { re })
    });
    let across: [S::V; 4] = std::array::from_fn(|c| {
        let im = (*s.add(c)).im;
        S::alternate(if conj_axpy { im } else { -im }, im)
    });
    let mut straight = [S::zero(); 4];
    let mut crossed = [S::zero(); 4];
    let (x, y) = (x.cast::<S::E>(), y.cast::<S::E>());
    let n = 2 * n;
    let mut i = 0;
    while i + S::LANES <= n {
        let mut v = S::load(y.add(i));
        let w = S::load(x.add(i));
        let t = S::swap(w);
        each!(C in [0 1 2 3] {
            let a = S::load(cols[C].add(i));
            v = S::fma(a, along[C], v);
            v = S::fma(S::swap(a), across[C], v);
            straight[C] = S::fma(a, w, straight[C]);
            crossed[C] = S::fma(a, t, crossed[C]);
        });
        S::store(y.add(i), v);
        i += S::LANES;
    }
    if i < n {
        let m = n - i;
        let mut v = S::load_n(y.add(i), m);
        let w = S::load_n(x.add(i), m);
        for c in 0..4 {
            let a = S::load_n(cols[c].add(i), m);
            v = S::fma(a, S::keep(along[c], m), v);
            v = S::fma(S::swap(a), S::keep(across[c], m), v);
            straight[c] = S::fma(a, w, straight[c]);
            crossed[c] = S::fma(a, S::swap(w), crossed[c]);
        }
        S::store_n(y.add(i), v, m);
    }
    for c in 0..4 {
        out.add(c).write(complex_sum::<S>(straight[c], crossed[c], conj_dot, false));
    }
}

/// Put a complex dot product together from the sums of `[re * re, im * im, ..]`
/// and `[re * im, im * re, ..]`.
#[inline(always)]
unsafe fn complex_sum<S: Simd>(
    straight: S::V,
    crossed: S::V,
    conj_a: bool,
    conj_x: bool,
) -> Complex<S::E> {
    let (rr, ii) = S::unzip(straight, S::zero());
    let (ri, ir) = S::unzip(crossed, S::zero());
    let (rr, ii, ri, ir) = (S::sum(rr), S::sum(ii), S::sum(ri), S::sum(ir));
    let re = if conj_a == conj_x { rr - ii } else { rr + ii };
    let ri = if conj_x { -ri } else { ri };
    let im = if conj_a { ri - ir } else { ri + ir };
    Complex { re, im }
}

/// Sum of the accumulators, pairwise.
#[inline(always)]
unsafe fn total<S: Simd, const U: usize>(acc: &[S::V; U]) -> S::V {
    match U {
        1 => acc[0],
        2 => S::add(acc[0], acc[1]),
        4 => S::add(S::add(acc[0], acc[1]), S::add(acc[2 % U], acc[3 % U])),
        _ => unreachable!(),
    }
}

/// `x *= alpha`
#[inline(always)]
pub unsafe fn scal_real<S: Simd>(n: usize, alpha: S::E, x: *mut S::E) {
    let a = S::splat(alpha);
    let mut i = 0;
    while i + S::LANES <= n {
        S::store(x.add(i), S::mul(S::load(x.add(i)), a));
        i += S::LANES;
    }
    if i < n {
        let m = n - i;
        S::store_n(x.add(i), S::mul(S::load_n(x.add(i), m), S::keep(a, m)), m);
    }
}

/// `x *= alpha`, rounding every operation as the reference BLAS does.
#[inline(always)]
pub unsafe fn scal_complex<S: Simd>(n: usize, alpha: Complex<S::E>, x: *mut Complex<S::E>) {
    let straight = S::splat(alpha.re);
    let crossed = S::alternate(-alpha.im, alpha.im);
    let x = x.cast::<S::E>();
    let n = 2 * n;
    let mut i = 0;
    while i + S::LANES <= n {
        let v = S::load(x.add(i));
        let v = S::add(S::mul(v, straight), S::mul(S::swap(v), crossed));
        S::store(x.add(i), v);
        i += S::LANES;
    }
    if i < n {
        let m = n - i;
        let v = S::load_n(x.add(i), m);
        let (straight, crossed) = (S::keep(straight, m), S::keep(crossed, m));
        let v = S::add(S::mul(v, straight), S::mul(S::swap(v), crossed));
        S::store_n(x.add(i), v, m);
    }
}

/// `(x, y) = (c * x + s * y, c * y - s * x)`, rounding every operation as the
/// reference BLAS does.
#[inline(always)]
pub unsafe fn rot<S: Simd>(n: usize, x: *mut S::E, y: *mut S::E, c: S::E, s: S::E) {
    let (vc, vs, vm) = (S::splat(c), S::splat(s), S::splat(-s));
    let mut i = 0;
    while i + S::LANES <= n {
        let (a, b) = (S::load(x.add(i)), S::load(y.add(i)));
        S::store(x.add(i), S::add(S::mul(vc, a), S::mul(vs, b)));
        S::store(y.add(i), S::add(S::mul(vc, b), S::mul(vm, a)));
        i += S::LANES;
    }
    if i < n {
        let m = n - i;
        let (vc, vs, vm) = (S::keep(vc, m), S::keep(vs, m), S::keep(vm, m));
        let (a, b) = (S::load_n(x.add(i), m), S::load_n(y.add(i), m));
        S::store_n(x.add(i), S::add(S::mul(vc, a), S::mul(vs, b)), m);
        S::store_n(y.add(i), S::add(S::mul(vc, b), S::mul(vm, a)), m);
    }
}

/// Sum of the absolute values of `n` real numbers.
#[inline(always)]
pub unsafe fn asum<S: Simd>(n: usize, x: *const S::E) -> S::E {
    let mut acc = [S::zero(); 2];
    let mut i = 0;
    while i + 2 * S::LANES <= n {
        acc[0] = S::add(acc[0], S::abs(S::load(x.add(i))));
        acc[1] = S::add(acc[1], S::abs(S::load(x.add(i + S::LANES))));
        i += 2 * S::LANES;
    }
    while i < n {
        let m = (n - i).min(S::LANES);
        acc[0] = S::add(acc[0], S::abs(S::load_n(x.add(i), m)));
        i += m;
    }
    S::sum(S::add(acc[0], acc[1]))
}

/// The largest of `start` and all `abs1(x[i])`, ignoring NaNs in `x`.
#[inline(always)]
pub unsafe fn max_abs1<S: Simd, T: BlasScalar<Real = S::E>>(
    n: usize,
    x: *const T,
    start: S::E,
) -> S::E {
    let mut best = [S::splat(start); 2];
    let mut i = 0;
    if !T::IS_COMPLEX {
        let x = x.cast::<S::E>();
        while i + 2 * S::LANES <= n {
            best[0] = S::max(S::abs(S::load(x.add(i))), best[0]);
            best[1] = S::max(S::abs(S::load(x.add(i + S::LANES))), best[1]);
            i += 2 * S::LANES;
        }
    } else {
        while i + S::LANES <= n {
            let p = x.add(i).cast::<S::E>();
            let (re, im) = S::unzip(S::load(p), S::load(p.add(S::LANES)));
            best[0] = S::max(S::add(S::abs(re), S::abs(im)), best[0]);
            i += S::LANES;
        }
    }
    // No lane is NaN unless `start` is, and then every comparison fails.
    let mut lanes = [S::E::ZERO; MAX_LANES];
    S::store(lanes.as_mut_ptr(), S::max(best[0], best[1]));
    let mut top = start;
    for &v in &lanes[..S::LANES] {
        if v > top {
            top = v;
        }
    }
    while i < n {
        let v = (*x.add(i)).abs1();
        if v > top {
            top = v;
        }
        i += 1;
    }
    top
}
