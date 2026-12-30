//! Multishift QR sweeps: `xLAQR5` and `xLAQR1`.

use super::reflect::{Reflection, left, right};
use super::{Work, coupling, take, update};
use crate::blas::level1::{factors, mul_add};
use crate::blas::level3::Side;
use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::scalar::{Real, Scalar, fmax};
use crate::view::Mat;
use rnp_math::{Complex, Float};

/// A multiple of the first column of `(H - s1 * I) * (H - s2 * I)` for the diagonal
/// block of order `N`, 2 or 3, that starts at row `k` (`xLAQR1`). For real matrices, the
/// shifts must be real or a conjugate pair.
pub(crate) fn laqr1<T: Scalar, const N: usize>(
    h: Mat<'_, T>,
    k: usize,
    s1: Complex<T::Real>,
    s2: Complex<T::Real>,
) -> [T; 3] {
    let abs = |x: T::Real| Float::abs(x);
    let at = |i: usize, j: usize| h.at(k + i, k + j);
    let (h11, h21) = (at(0, 0), at(1, 0));
    let h31 = if N == 3 { at(2, 0) } else { T::zero() };
    let (re2, im2) = (h11.re() - s2.re, h11.im() - s2.im);
    let s = abs(re2) + abs(im2) + h21.abs1() + h31.abs1();
    if s == T::Real::ZERO {
        return [T::zero(); 3];
    }
    let (h21s, h31s) = (h21.div_real(s), h31.div_real(s));
    // (h11 - s1) * ((h11 - s2) / s); its imaginary part vanishes for real types.
    let (re1, im1, re2, im2) = (h11.re() - s1.re, h11.im() - s1.im, re2 / s, im2 / s);
    let product = T::new(re1 * re2 - im1 * im2, re1 * im2 + im1 * re2);
    let less_shifts = |x: T| T::new(x.re() - s1.re - s2.re, x.im() - s1.im - s2.im);
    if N == 2 {
        return [
            h21s * at(0, 1) + product,
            h21s * less_shifts(h11 + at(1, 1)),
            T::zero(),
        ];
    }
    [
        product + at(0, 1) * h21s + at(0, 2) * h31s,
        h21s * less_shifts(h11 + at(1, 1)) + at(1, 2) * h31s,
        h31s * less_shifts(h11 + at(2, 2)) + h21s * at(2, 1),
    ]
}

/// A reflection of order 3 with its derived factors `t = tau * conj(v)`.
#[derive(Clone, Copy)]
pub(super) struct Link<T> {
    r: Reflection<T>,
    t: [T; 3],
}

impl<T: Scalar> Link<T> {
    fn new(r: Reflection<T>) -> Link<T> {
        Link { r, t: r.factors() }
    }
}

/// Applies reflections of order 3, each of which starts two rows (or columns) after the
/// one before, the last one first, to `W` vectors of columns (or rows) at once.
///
/// Neighbours in a chain share a row, which stays in a register. Consecutive rows are
/// `along` reals apart, the vectors `across`.
#[inline(always)]
unsafe fn apply_chain<S: Simd, T: Scalar<Real = S::E>, const W: usize>(
    chain: &[Link<T>],
    from_left: bool,
    p: *mut S::E,
    along: usize,
    across: usize,
) {
    // SAFETY: the caller vouches for `2 * chain.len() + 1` rows of `W` vectors.
    unsafe {
        let conj = from_left;
        let mut x3 = [S::zero(); W];
        for w in 0..W {
            x3[w] = S::load(p.add(2 * chain.len() * along + w * across));
        }
        for (m, link) in chain.iter().enumerate().rev() {
            let v2 = factors::<S, T>(link.r.v2.conj_if(conj), false);
            let v3 = factors::<S, T>(link.r.v3.conj_if(conj), false);
            let t1 = factors::<S, T>(-link.t[0].conj_if(conj), false);
            let t2 = factors::<S, T>(-link.t[1].conj_if(conj), false);
            let t3 = factors::<S, T>(-link.t[2].conj_if(conj), false);
            let p1 = p.add(2 * m * along);
            let (p2, p3) = (p1.add(along), p1.add(2 * along));
            for w in 0..W {
                let o = w * across;
                let (x1, x2) = (S::load(p1.add(o)), S::load(p2.add(o)));
                let sum = mul_add::<S, T>(v2, x2, x1);
                let sum = mul_add::<S, T>(v3, x3[w], sum);
                S::store(p3.add(o), mul_add::<S, T>(t3, sum, x3[w]));
                S::store(p2.add(o), mul_add::<S, T>(t2, sum, x2));
                x3[w] = mul_add::<S, T>(t1, sum, x1);
            }
        }
        for w in 0..W {
            S::store(p.add(w * across), x3[w]);
        }
    }
}

/// Multiplies the `2 * chain.len() + 1` rows of `a` by a chain from the left.
#[inline(always)]
unsafe fn chain_left<S: Simd, T: Scalar<Real = S::E>>(chain: &[Link<T>], a: Mat<'_, T>) {
    if S::N > T::PARTS {
        // One element per vector.
        // SAFETY: forwarded.
        return unsafe { chain_left::<S::Half, T>(chain, a) };
    }
    if chain.is_empty() {
        return;
    }
    assert!(a.rows() == 2 * chain.len() + 1);
    let (p, ld) = (a.as_ptr() as *mut S::E, a.ld() * T::PARTS);
    let mut j = 0;
    // SAFETY: all columns touched are part of the view.
    unsafe {
        while a.cols() - j >= 4 {
            apply_chain::<S, T, 4>(chain, true, p.add(j * ld), T::PARTS, ld);
            j += 4;
        }
        while j < a.cols() {
            apply_chain::<S, T, 1>(chain, true, p.add(j * ld), T::PARTS, ld);
            j += 1;
        }
    }
}

/// Multiplies the `2 * chain.len() + 1` columns of `a` by a chain from the right.
#[inline(always)]
unsafe fn chain_right<S: Simd, T: Scalar<Real = S::E>>(chain: &[Link<T>], a: Mat<'_, T>) {
    if chain.is_empty() {
        return;
    }
    assert!(a.cols() == 2 * chain.len() + 1);
    // SAFETY: all rows touched are part of the view.
    unsafe {
        let (p, ld) = (a.as_ptr() as *mut S::E, a.ld() * T::PARTS);
        chain_right_rows::<S, T>(chain, a.rows() * T::PARTS, p, ld)
    }
}

#[inline(always)]
unsafe fn chain_right_rows<S: Simd, T: Scalar<Real = S::E>>(
    chain: &[Link<T>],
    len: usize,
    p: *mut S::E,
    ld: usize,
) {
    // SAFETY: the caller vouches for `len` reals in each column.
    unsafe {
        let mut i = 0;
        while len - i >= 4 * S::N {
            apply_chain::<S, T, 4>(chain, false, p.add(i), ld, S::N);
            i += 4 * S::N;
        }
        while len - i >= S::N {
            apply_chain::<S, T, 1>(chain, false, p.add(i), ld, S::N);
            i += S::N;
        }
        if S::N > T::PARTS && i < len {
            chain_right_rows::<S::Half, T>(chain, len - i, p.add(i), ld)
        }
    }
}

/// The part of a sweep near the diagonal: chases a chain of bulges by a number of
/// steps.
struct Chase<'a, T: Scalar> {
    h: Mat<'a, T>,
    /// The shifts, two for each bulge.
    shifts: &'a [Complex<T::Real>],
    /// The reflection at the head of each bulge.
    chain: &'a mut [Link<T>],
    /// First and last row of the active block.
    top: isize,
    bottom: isize,
    /// Column where the first bulge hangs at the first step. Can be negative, because
    /// bulges enter one after the other.
    start: isize,
    steps: usize,
    /// Rows from here on and columns before `cols` are updated.
    from_row: usize,
    cols: usize,
    /// What the reflections are applied to besides `H`: the vectors, or a matrix `U`
    /// whose first column stands for column `start + 1`.
    vectors: Mat<'a, T>,
    accumulate: bool,
    small: T::Real,
}

impl<T: Scalar> Kernel<T::Real> for Chase<'_, T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Chase {
            h,
            shifts,
            chain,
            top,
            bottom,
            start,
            steps,
            from_row,
            cols,
            vectors,
            ..
        } = self;
        let (accumulate, small, bulges) = (self.accumulate, self.small, chain.len());
        let kdu = 4 * bulges;
        let at = |i: isize, j: isize| h.at(i as usize, j as usize);
        let set = |i: isize, j: isize, x: T| h.set(i as usize, j as usize, x);
        // Columns k + 1.. of the rows a bulge in column k reaches.
        let columns = |k: isize, order: usize| {
            let rows = (bottom.min(k + 3) + 1) as usize - from_row;
            h.sub(from_row, (k + 1) as usize, rows, order)
        };
        // Columns that stand for k + 1.. in U or Z, without rows `..skip` of U.
        let accumulated = |k: isize, skip: usize, end: usize, count: usize| {
            if accumulate {
                vectors.sub(skip, (k - start) as usize, end - skip, count)
            } else {
                vectors.sub(0, (k + 1) as usize, vectors.rows(), count)
            }
        };
        // First row of U that is not trivial.
        let first_row = ((top - start).max(1) - 1) as usize;

        for step in start..(start + steps as isize).min(bottom - 1) {
            // Bulge m hangs in column step + 2 * m. Those from `first` to `end` are
            // active and of order 3; there may be one of order 2 at the end of the
            // matrix.
            let column = |m: usize| step + 2 * m as isize;
            let first = ((top - step) / 2).max(0) as usize;
            let end = bulges.min(((bottom - step - 1) / 2) as usize);
            if end < bulges && column(end) == bottom - 2 {
                let k = column(end);
                let r = if k == top - 1 {
                    let x = laqr1::<T, 2>(h, top as usize, shifts[2 * end], shifts[2 * end + 1]);
                    Reflection::generate(x).1
                } else {
                    let x = [at(k + 1, k), at(k + 2, k), T::zero()];
                    let (beta, r) = Reflection::generate(x);
                    set(k + 1, k, T::from_real(beta));
                    set(k + 2, k, T::zero());
                    r
                };
                let below = (k + 1) as usize;
                // SAFETY: the CPU supports `S`.
                unsafe {
                    right::<S, T, 2, true>(&r, columns(k, 2));
                    left::<S, T, 2, true>(&r, h.sub(below, below, 2, cols - below));
                    right::<S, T, 2, true>(&r, accumulated(k, first_row, kdu, 2));
                }
                if k >= top {
                    deflate(h, k, top, bottom, small);
                }
            }

            // The other bulges, the last one first.
            for m in (first..end).rev() {
                let k = column(m);
                if k == top - 1 {
                    let x = laqr1::<T, 3>(h, top as usize, shifts[2 * m], shifts[2 * m + 1]);
                    chain[m] = Link::new(Reflection::generate(x).1);
                } else {
                    // Catch up with the row below the bulge.
                    let Link { r, t: [t1, t2, t3] } = chain[m];
                    let sum = r.v3 * at(k + 3, k + 2);
                    set(k + 3, k, -sum * t1);
                    set(k + 3, k + 1, -sum * t2);
                    set(k + 3, k + 2, at(k + 3, k + 2) - sum * t3);
                    // Move the bulge.
                    let (h1, h2, h3) = (at(k + 1, k), at(k + 2, k), at(k + 3, k));
                    let (beta, r) = Reflection::generate([h1, h2, h3]);
                    let (mut r, mut beta) = (r, T::from_real(beta));
                    let zero = T::zero();
                    if h3 == zero && at(k + 3, k + 1) == zero && at(k + 3, k + 2) != zero {
                        // The bulge has collapsed. Reintroduce it unless this creates
                        // fill that is not negligible.
                        let x =
                            laqr1::<T, 3>(h, (k + 1) as usize, shifts[2 * m], shifts[2 * m + 1]);
                        let (_, new) = Reflection::generate(x);
                        let [t1, t2, t3] = new.factors().map(|t| t.conj());
                        let sum = h1 + new.v2.conj() * h2;
                        let fill = (h2 - sum * t2).abs1() + (sum * t3).abs1();
                        let size =
                            at(k, k).abs1() + at(k + 1, k + 1).abs1() + at(k + 2, k + 2).abs1();
                        let excessive = fill > T::Real::PREC * size;
                        if !excessive {
                            (r, beta) = (new, h1 - sum * t1);
                        }
                    }
                    set(k + 1, k, beta);
                    set(k + 2, k, zero);
                    set(k + 3, k, zero);
                    chain[m] = Link::new(r);
                }
                // Apply it from the right, but from the left only to the first column,
                // which the next step starts from.
                let below = (k + 1) as usize;
                // SAFETY: the CPU supports `S`.
                unsafe {
                    right::<S, T, 3, true>(&chain[m].r, columns(k, 3));
                    left::<S, T, 3, true>(&chain[m].r, h.sub(below, below, 3, 1));
                }
                if k >= top {
                    deflate(h, k, top, bottom, small);
                }
            }

            if first < end {
                let row = (column(first) + 1) as usize;
                // Multiply the other columns by the reflections from the left. Those
                // that a bulge has not reached yet are only affected by the ones before.
                let mut j = (column(first) + 2).max(top) as usize;
                while j < cols {
                    let reached = end.min(((j as isize - step) / 2) as usize);
                    let count = if reached < end { 1 } else { cols - j };
                    let links = &chain[first..reached];
                    // SAFETY: the CPU supports `S`.
                    unsafe { chain_left::<S, T>(links, h.sub(row, j, 2 * links.len() + 1, count)) };
                    j += count;
                }
                // Accumulate them, leaving out trivial rows of U.
                let links = &chain[first..end];
                let skip = first_row.max(2 * first);
                let bottom_row = (step - start + 2 * end as isize + 3) as usize;
                let part = accumulated(
                    column(first),
                    skip,
                    bottom_row.min(kdu).max(skip),
                    2 * links.len() + 1,
                );
                // SAFETY: the CPU supports `S`.
                unsafe { chain_right::<S, T>(links, part) };
            }
        }
    }
}

/// Sets the subdiagonal element in column `k` to zero if it is negligible, by the
/// criterion of small neighbours and the one of Ahues and Tisseur.
fn deflate<T: Scalar>(h: Mat<'_, T>, k: isize, top: isize, bottom: isize, small: T::Real) {
    let size = |i: isize, j: isize| h.at(i as usize, j as usize).abs1();
    let below = size(k + 1, k);
    if below == T::Real::ZERO {
        return;
    }
    let mut tst = size(k, k) + size(k + 1, k + 1);
    if tst == T::Real::ZERO {
        for d in 1..=3 {
            if k >= top + d {
                tst += size(k, k - d);
            }
        }
        for d in 2..=4 {
            if k <= bottom - d {
                tst += size(k + d, k + 1);
            }
        }
    }
    if below <= fmax(small, T::Real::PREC * tst) {
        let (lhs, rhs) = coupling(h, k as usize + 1);
        if rhs == T::Real::ZERO || lhs <= fmax(small, T::Real::PREC * rhs) {
            h.set(k as usize + 1, k as usize, T::zero());
        }
    }
}

/// A small-bulge multishift QR sweep over rows `top..end` (`xLAQR5`).
///
/// If `accumulate` is set, the reflections are collected in a matrix by which everything
/// away from the diagonal is multiplied. There must be an even number of shifts, in
/// pairs of real or of conjugate ones if the matrix is real.
pub(crate) fn laqr5<T: Scalar>(
    want_t: bool,
    accumulate: bool,
    h: Mat<'_, T>,
    top: usize,
    end: usize,
    shifts: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
    work: &mut Work<T>,
) {
    let n = h.cols();
    if shifts.len() < 2 || top + 1 >= end {
        return;
    }
    if !T::COMPLEX {
        // Shuffle them into pairs of real and pairs of conjugate shifts.
        for i in (0..shifts.len() - 2).step_by(2) {
            if shifts[i].im != -shifts[i + 1].im {
                shifts[i..i + 3].rotate_left(1);
            }
        }
    }
    let bulges = shifts.len() / 2;
    let small = T::Real::SAFE_MIN * (T::Real::from_usize(n) / T::Real::PREC);
    if top + 2 < end {
        h.set(top + 2, top, T::zero());
    }
    let mut chain = vec![Link::new(Reflection::zero()); bulges];
    // Width of the diagonal block a chain passes in one go.
    let kdu = 4 * bulges;
    let ubuf = take(&mut work.u, if accumulate { kdu * kdu } else { 0 });
    let (first_col, last) = if want_t { (0, n) } else { (top, end) };

    let (ktop, kbot, steps) = (top as isize, end as isize - 1, 2 * bulges);
    let mut start = ktop - steps as isize + 1;
    while start <= kbot - 2 {
        // Everything outside of the block is updated later by means of U, if at all.
        let block_end = start + kdu as isize;
        let (from_row, cols) = if accumulate {
            (ktop.max(start) as usize, block_end.min(kbot) as usize + 1)
        } else {
            (first_col, last)
        };
        let vectors = if accumulate {
            let u = Mat::packed(ubuf, kdu, kdu);
            u.fill(T::zero(), T::one());
            u
        } else {
            z
        };
        let chase = Chase {
            h,
            shifts,
            chain: &mut chain,
            top: ktop,
            bottom: kbot,
            start,
            steps,
            from_row,
            cols,
            vectors,
            accumulate,
            small,
        };
        // SAFETY: the kernel accesses matrices through checked views only.
        unsafe { T::Real::dispatch(chase) };

        if accumulate {
            let first = ((ktop - start).max(1) - 1) as usize;
            let size = kdu - (block_end - kbot).max(0) as usize - first;
            let u = vectors.sub(first, first, size, size);
            let at = (start + first as isize + 1) as usize;
            let above = h.sub(first_col.min(at), at, from_row - first_col, size);
            update(Side::Right, above, u, &mut work.w);
            update(Side::Right, z.sub(0, at, z.rows(), size), u, &mut work.w);
            update(
                Side::Left,
                h.sub(at, cols, size, last - cols),
                u,
                &mut work.w,
            );
        }
        start += steps as isize;
    }
}
