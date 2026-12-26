//! Micro-kernels of the matrix product and the packing that feeds them (the
//! role of OpenBLAS's `kernel/x86_64/*gemm*`).
//!
//! A micro-kernel computes `C += alpha * A * B` for `VR` vectors of rows and
//! `NR` columns. Every element of `C` goes through the same operations, whatever
//! the shape of the kernel and its position in it: sum the `k` products starting
//! from zero, multiply by `alpha`, add to `C`. That is what makes results
//! independent of blocking details and of the number of threads.

use num_complex::Complex;

use super::simd::Simd;
use super::{NEGATE_IMAG, OVERWRITE};
use crate::blas::BlasScalar;

/// `C += alpha * A * B` for real numbers.
///
/// `a` holds `VR` vectors per step of `k`, `inca` numbers apart. Element `(p, j)`
/// of `B` is at `b + p * rsb + j * csb`. `C` is contiguous along rows, with
/// columns `csc` apart; only its first `rows` rows exist, where
/// `(VR - 1) * LANES < rows <= VR * LANES`.
#[inline(always)]
pub unsafe fn ukr_real<S: Simd, const VR: usize, const NR: usize>(
    k: usize,
    alpha: S::E,
    mut a: *const S::E,
    inca: isize,
    mut b: *const S::E,
    rsb: isize,
    csb: isize,
    c: *mut S::E,
    csc: isize,
    rows: usize,
    flags: u8,
) {
    let mut acc = [[S::zero(); 3]; 8];
    for _ in 0..k {
        let a0 = S::load(a);
        let a1 = if VR > 1 { S::load(a.add(S::LANES)) } else { a0 };
        let a2 = if VR > 2 { S::load(a.add(2 * S::LANES)) } else { a0 };
        each!(J in [0 1 2 3 4 5 6 7] {
            if J < NR {
                let x = S::splat(*b.offset(J as isize * csb));
                acc[J][0] = S::fma(a0, x, acc[J][0]);
                if VR > 1 {
                    acc[J][1] = S::fma(a1, x, acc[J][1]);
                }
                if VR > 2 {
                    acc[J][2] = S::fma(a2, x, acc[J][2]);
                }
            }
        });
        // The last step may leave the allocation; it is not dereferenced.
        a = a.wrapping_offset(inca);
        b = b.wrapping_offset(rsb);
    }

    let alpha = S::splat(alpha);
    let overwrite = flags & OVERWRITE != 0;
    let tail = rows - (VR - 1) * S::LANES;
    each!(J in [0 1 2 3 4 5 6 7] {
        if J < NR {
            let c = c.offset(J as isize * csc);
            each!(I in [0 1 2] {
                if I < VR {
                    let p = c.add(I * S::LANES);
                    if I + 1 < VR || tail == S::LANES {
                        let old = if overwrite { S::zero() } else { S::load(p) };
                        S::store(p, S::fma(acc[J][I], alpha, old));
                    } else {
                        let old = if overwrite { S::zero() } else { S::load_n(p, tail) };
                        S::store_n(p, S::fma(acc[J][I], alpha, old), tail);
                    }
                }
            });
        }
    });
}

/// `C += alpha * A * B` for complex numbers.
///
/// Like [`ukr_real`], but each step of `a` holds the real parts of all its rows
/// followed `inca` real numbers later by their imaginary parts. With the flag
/// `NEGATE_IMAG` the conjugate of the sum of products is used.
#[inline(always)]
pub unsafe fn ukr_complex<S: Simd, const VR: usize, const NR: usize>(
    k: usize,
    alpha: Complex<S::E>,
    a: *const Complex<S::E>,
    inca: isize,
    mut b: *const Complex<S::E>,
    rsb: isize,
    csb: isize,
    c: *mut Complex<S::E>,
    csc: isize,
    rows: usize,
    flags: u8,
) {
    let mut re = [[S::zero(); 2]; 6];
    let mut im = [[S::zero(); 2]; 6];
    let mut a = a.cast::<S::E>();
    for _ in 0..k {
        let ar0 = S::load(a);
        let ar1 = if VR > 1 { S::load(a.add(S::LANES)) } else { ar0 };
        let ai0 = S::load(a.offset(inca));
        let ai1 = if VR > 1 { S::load(a.offset(inca).add(S::LANES)) } else { ai0 };
        each!(J in [0 1 2 3 4 5] {
            if J < NR {
                let p = b.offset(J as isize * csb).cast::<S::E>();
                let x = S::splat(*p);
                re[J][0] = S::fma(ar0, x, re[J][0]);
                im[J][0] = S::fma(ai0, x, im[J][0]);
                if VR > 1 {
                    re[J][1] = S::fma(ar1, x, re[J][1]);
                    im[J][1] = S::fma(ai1, x, im[J][1]);
                }
                let x = S::splat(*p.add(1));
                re[J][0] = S::fnma(ai0, x, re[J][0]);
                im[J][0] = S::fma(ar0, x, im[J][0]);
                if VR > 1 {
                    re[J][1] = S::fnma(ai1, x, re[J][1]);
                    im[J][1] = S::fma(ar1, x, im[J][1]);
                }
            }
        });
        a = a.wrapping_offset(2 * inca);
        b = b.wrapping_offset(rsb);
    }

    let (alpha_re, alpha_im) = (S::splat(alpha.re), S::splat(alpha.im));
    let overwrite = flags & OVERWRITE != 0;
    let negate = flags & NEGATE_IMAG != 0;
    let tail = rows - (VR - 1) * S::LANES;
    each!(J in [0 1 2 3 4 5] {
        if J < NR {
            let c = c.offset(J as isize * csc).cast::<S::E>();
            each!(I in [0 1] {
                if I < VR {
                    let lo = c.add(2 * I * S::LANES);
                    let hi = lo.wrapping_add(S::LANES);
                    let full = I + 1 < VR || tail == S::LANES;
                    // Numbers in the two vectors of interleaved pairs.
                    let (n_lo, n_hi) = if full {
                        (S::LANES, S::LANES)
                    } else {
                        ((2 * tail).min(S::LANES), (2 * tail).saturating_sub(S::LANES))
                    };
                    let (old_re, old_im) = if overwrite {
                        (S::zero(), S::zero())
                    } else if full {
                        S::unzip(S::load(lo), S::load(hi))
                    } else {
                        S::unzip(S::load_n(lo, n_lo), S::load_n(hi, n_hi))
                    };
                    let r = re[J][I];
                    let i = if negate { S::neg(im[J][I]) } else { im[J][I] };
                    let new_re = S::fnma(i, alpha_im, S::fma(r, alpha_re, old_re));
                    let new_im = S::fma(r, alpha_im, S::fma(i, alpha_re, old_im));
                    let (v_lo, v_hi) = S::zip(new_re, new_im);
                    if full {
                        S::store(lo, v_lo);
                        S::store(hi, v_hi);
                    } else {
                        S::store_n(lo, v_lo, n_lo);
                        S::store_n(hi, v_hi, n_hi);
                    }
                }
            });
        }
    });
}

/// Pack `rows` rows and `k` columns of `A` for a kernel that is `height` rows
/// high. Missing rows repeat the last one: unlike zeros they cannot raise
/// floating point flags of their own.
#[inline(always)]
pub unsafe fn pack_a_real<S: Simd>(
    height: usize,
    rows: usize,
    k: usize,
    a: *const S::E,
    rsa: isize,
    csa: isize,
    _conj: bool,
    dst: *mut S::E,
) {
    if rsa == 1 {
        for p in 0..k {
            let src = a.offset(p as isize * csa);
            let dst = dst.add(p * height);
            for i in (0..height).step_by(S::LANES) {
                let v = if i + S::LANES <= rows {
                    S::load(src.add(i))
                } else {
                    let n = rows - i;
                    S::merge(S::load_n(src.add(i), n), n, S::splat(*src.add(rows - 1)))
                };
                S::store(dst.add(i), v);
            }
        }
        return;
    }
    pack_transposed(height, rows, k, a, rsa, csa, dst);
}

/// Complex counterpart of [`pack_a_real`]: real parts first, then imaginary
/// parts, for each column.
#[inline(always)]
pub unsafe fn pack_a_complex<S: Simd>(
    height: usize,
    rows: usize,
    k: usize,
    a: *const Complex<S::E>,
    rsa: isize,
    csa: isize,
    conj: bool,
    dst: *mut Complex<S::E>,
) {
    let dst = dst.cast::<S::E>();
    for p in 0..k {
        let src = a.offset(p as isize * csa);
        let re = dst.add(2 * p * height);
        let im = re.add(height);
        if rsa == 1 {
            for i in (0..height).step_by(S::LANES) {
                let s = src.add(i).cast::<S::E>();
                let (r, m) = if i + S::LANES <= rows {
                    S::unzip(S::load(s), S::load(s.add(S::LANES)))
                } else {
                    let n = rows - i;
                    let lo = S::load_n(s, (2 * n).min(S::LANES));
                    let more = (2 * n).saturating_sub(S::LANES);
                    let hi = S::load_n(s.wrapping_add(S::LANES), more);
                    let (r, m) = S::unzip(lo, hi);
                    let last = *src.add(rows - 1);
                    (S::merge(r, n, S::splat(last.re)), S::merge(m, n, S::splat(last.im)))
                };
                S::store(re.add(i), r);
                S::store(im.add(i), if conj { S::neg(m) } else { m });
            }
            continue;
        }
        for i in 0..rows {
            let v = *src.offset(i as isize * rsa);
            *re.add(i) = v.re;
            *im.add(i) = if conj { -v.im } else { v.im };
        }
        for i in rows..height {
            *re.add(i) = *re.add(rows - 1);
            *im.add(i) = *im.add(rows - 1);
        }
    }
}

/// Pack `k` rows and `cols` columns of `B`, one row after the other.
#[inline(always)]
pub unsafe fn pack_b<T: BlasScalar>(
    cols: usize,
    k: usize,
    b: *const T,
    rsb: isize,
    csb: isize,
    dst: *mut T,
) {
    if csb == 1 {
        for p in 0..k {
            std::ptr::copy_nonoverlapping(b.offset(p as isize * rsb), dst.add(p * cols), cols);
        }
        return;
    }
    pack_transposed(cols, cols, k, b, csb, rsb, dst);
}

/// `dst[p * height + i] = src[i * rs + p * cs]`, the last row repeated up to
/// `height`. Reads four streams along `p` at a time, which suits sources that
/// are contiguous in that direction.
#[inline(always)]
unsafe fn pack_transposed<T: BlasScalar>(
    height: usize,
    rows: usize,
    k: usize,
    src: *const T,
    rs: isize,
    cs: isize,
    dst: *mut T,
) {
    let mut i = 0;
    while i + 4 <= rows {
        let s = [0, 1, 2, 3].map(|r| src.offset((i + r) as isize * rs));
        let d = dst.add(i);
        for p in 0..k {
            let from = p as isize * cs;
            let to = d.add(p * height);
            *to = *s[0].offset(from);
            *to.add(1) = *s[1].offset(from);
            *to.add(2) = *s[2].offset(from);
            *to.add(3) = *s[3].offset(from);
        }
        i += 4;
    }
    while i < height {
        let s = src.offset(i.min(rows - 1) as isize * rs);
        let d = dst.add(i);
        for p in 0..k {
            *d.add(p * height) = *s.offset(p as isize * cs);
        }
        i += 1;
    }
}
