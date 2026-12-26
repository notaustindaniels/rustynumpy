//! Multiplying by and solving with a small triangle, for many right-hand sides
//! at once: the innermost level of `trmm` and `trsm`.

use num_complex::Complex;

use super::simd::Simd;

/// Apply the lower triangular `n` by `n` matrix `a` (row major, rows `n` apart)
/// to `W` vectors of columns: `X = A * X` if `MUL`, `X = A^-1 * X` otherwise.
///
/// Row `i` of `X` is at `x + i * W * LANES`. The upper triangle of `a` is not
/// read; the diagonal only if `!unit`.
#[inline(always)]
pub unsafe fn tri_real<S: Simd, const W: usize, const MUL: bool>(
    n: usize,
    unit: bool,
    a: *const S::E,
    x: *mut S::E,
) {
    let row = |i: usize| x.add(i * W * S::LANES);
    for step in 0..n {
        let i = if MUL { n - 1 - step } else { step };
        let xi = row(i);
        let ai = a.add(i * n);
        let mut acc = [S::zero(); W];
        for w in 0..W {
            acc[w] = S::load(xi.add(w * S::LANES));
        }
        if MUL && !unit {
            let d = S::splat(*ai.add(i));
            for w in 0..W {
                acc[w] = S::mul(acc[w], d);
            }
        }
        for j in 0..i {
            let v = S::splat(*ai.add(j));
            let xj = row(j);
            each!(I in [0 1 2 3 4 5 6 7] {
                if I < W {
                    let y = S::load(xj.add(I * S::LANES));
                    acc[I % W] = if MUL {
                        S::fma(v, y, acc[I % W])
                    } else {
                        S::fnma(v, y, acc[I % W])
                    };
                }
            });
        }
        if !MUL && !unit {
            let d = S::splat(*ai.add(i));
            for w in 0..W {
                acc[w] = S::div(acc[w], d);
            }
        }
        for w in 0..W {
            S::store(xi.add(w * S::LANES), acc[w]);
        }
    }
}

/// Complex counterpart of [`tri_real`]. Each row of `X` holds the real parts of
/// all its columns followed by the imaginary parts. To solve, the diagonal of
/// `a` must hold reciprocals.
#[inline(always)]
pub unsafe fn tri_complex<S: Simd, const W: usize, const MUL: bool>(
    n: usize,
    unit: bool,
    a: *const Complex<S::E>,
    x: *mut Complex<S::E>,
) {
    let x = x.cast::<S::E>();
    let row = |i: usize| x.add(2 * i * W * S::LANES);
    for step in 0..n {
        let i = if MUL { n - 1 - step } else { step };
        let xi = row(i);
        let ai = a.add(i * n);
        let mut re = [S::zero(); W];
        let mut im = [S::zero(); W];
        for w in 0..W {
            re[w] = S::load(xi.add(w * S::LANES));
            im[w] = S::load(xi.add((W + w) * S::LANES));
        }
        let times_diagonal = |re: &mut [S::V; W], im: &mut [S::V; W]| {
            let d = *ai.add(i);
            let (dr, di) = (S::splat(d.re), S::splat(d.im));
            for w in 0..W {
                let (r, m) = (re[w], im[w]);
                re[w] = S::fnma(m, di, S::mul(r, dr));
                im[w] = S::fma(r, di, S::mul(m, dr));
            }
        };
        if MUL && !unit {
            times_diagonal(&mut re, &mut im);
        }
        for j in 0..i {
            let v = *ai.add(j);
            let (vr, vi) = (S::splat(v.re), S::splat(v.im));
            let xj = row(j);
            each!(I in [0 1 2 3] {
                if I < W {
                    let yr = S::load(xj.add(I * S::LANES));
                    let yi = S::load(xj.add((W + I) * S::LANES));
                    if MUL {
                        re[I % W] = S::fnma(vi, yi, S::fma(vr, yr, re[I % W]));
                        im[I % W] = S::fma(vi, yr, S::fma(vr, yi, im[I % W]));
                    } else {
                        re[I % W] = S::fma(vi, yi, S::fnma(vr, yr, re[I % W]));
                        im[I % W] = S::fnma(vi, yr, S::fnma(vr, yi, im[I % W]));
                    }
                }
            });
        }
        if !MUL && !unit {
            times_diagonal(&mut re, &mut im);
        }
        for w in 0..W {
            S::store(xi.add(w * S::LANES), re[w]);
            S::store(xi.add((W + w) * S::LANES), im[w]);
        }
    }
}
