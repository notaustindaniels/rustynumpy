//! LU factorisation with partial pivoting, linear systems and inverses:
//! `xGETRF`, `xGETRS`, `xGESV`, `xGETRI`.
//!
//! The results follow the reference LAPACK. The order of operations follows
//! OpenBLAS (`lapack/getrf/getrf_single.c`, `lapack/getf2/getf2_k.c`), which
//! NumPy's binary releases use: determinants and inverses of small real matrices
//! then agree with it to the last bit on machines with FMA.

use super::Error;
use crate::blas::level1::{factors, iamax, mul_add, scal, swap_v};
use crate::blas::level2::{Diag, Op, Uplo};
use crate::blas::level3::{Side, gemm_v, reciprocal, trsm_v, trsv_v};
use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::scalar::{Real, Scalar};
use crate::view::{Mat, disjoint};

/// Matrices with at most this many columns are factored without recursion.
const LEAF: usize = 9;

/// Computes the factorisation `A = P * L * U` of a general matrix in place
/// (`xGETRF`).
///
/// `L` has a unit diagonal, which is not stored. `pivots[i] = p` says that row `i`
/// was exchanged with row `p >= i`, counting from 0; it needs one entry per
/// diagonal element.
///
/// Returns the index of the first exactly zero pivot, if any. The factorisation
/// has been completed then, but `U` is singular.
#[track_caller]
pub fn getrf<T: Scalar>(a: Mat<'_, T>, pivots: &mut [usize]) -> Option<usize> {
    let (m, n) = (a.rows(), a.cols());
    let min = m.min(n);
    assert_eq!(
        pivots.len(),
        min,
        "one pivot per diagonal element is needed"
    );
    if min == 0 {
        return None;
    }
    if n <= LEAF {
        // SAFETY: the view vouches for all elements, and `pivots` fits.
        return unsafe { T::Real::dispatch(Getf2 { a, pivots }) };
    }
    if min == 1 {
        // A single row: nothing to eliminate.
        return getrf(a.sub(0, 0, m, 1), pivots);
    }

    // Halving the columns recursively leads to large matrix products.
    let block = (min / 2).next_multiple_of(2).min(384);
    let mut singular = None;
    let mut j = 0;
    while j < min {
        let jb = block.min(min - j);
        let panel = a.sub(j, j, m - j, jb);
        if let Some(i) = getrf(panel, &mut pivots[j..j + jb]) {
            singular = singular.or(Some(j + i));
        }
        for p in &mut pivots[j..j + jb] {
            *p += j;
        }
        let right = n - j - jb;
        if right > 0 {
            swap_rows(a.sub(0, j + jb, m, right), j, &pivots[j..j + jb]);
            let rest = a.sub(j, j + jb, m - j, right);
            let (top, bottom) = (
                rest.sub(0, 0, jb, right),
                rest.sub(jb, 0, m - j - jb, right),
            );
            let l11 = panel.sub(0, 0, jb, jb);
            trsm_v(Side::Left, Uplo::Lower, Op::N, Diag::Unit, l11, top);
            let l21 = panel.sub(jb, 0, m - j - jb, jb);
            gemm_v(Op::N, Op::N, -T::one(), l21, top, T::one(), bottom);
        }
        j += jb;
    }
    // The left parts of the rows have not taken part in later exchanges yet.
    let mut j = 0;
    while j < min {
        let end = j + block.min(min - j);
        swap_rows(a.sub(0, j, m, end - j), end, &pivots[end..]);
        j = end;
    }
    singular
}

/// Exchanges row `first + i` with row `pivots[i]` for ascending `i` (`xLASWP`).
#[track_caller]
fn swap_rows<T: Scalar>(a: Mat<'_, T>, first: usize, pivots: &[usize]) {
    for j in 0..a.cols() {
        let col = a.col(j);
        for (i, &p) in (first..).zip(pivots) {
            if p != i {
                let x = col.at(i);
                col.set(i, col.at(p));
                col.set(p, x);
            }
        }
    }
}

/// Unblocked factorisation of a few columns.
struct Getf2<'a, 'b, T> {
    a: Mat<'a, T>,
    pivots: &'b mut [usize],
}

impl<T: Scalar> Kernel<T::Real> for Getf2<'_, '_, T> {
    type Out = Option<usize>;

    /// Handles one column after the other, bringing each up to date with all
    /// columns to its left first.
    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> Option<usize> {
        let (m, n, ld) = (self.a.rows(), self.a.cols(), self.a.ld());
        let a = self.a.as_ptr();
        let mut singular = None;
        // SAFETY: rows stay below `m` and columns below `n`; `pivots` has one
        // entry for each of the first `m.min(n)` columns.
        unsafe {
            for j in 0..n {
                let col = a.add(j * ld);
                let done = j.min(m);
                for i in 0..done {
                    let p = *self.pivots.get_unchecked(i);
                    core::ptr::swap(col.add(i), col.add(p));
                }
                for i in 1..done {
                    *col.add(i) -= strided_dot::<S, T>(i, |k| (*a.add(i + k * ld), *col.add(k)));
                }
                if j >= m {
                    continue;
                }
                let below = col.add(j);
                let len = m - j;
                // Whole groups of four rows and the rest round differently.
                let groups = len / 4 * 4;
                let x = |k: usize| *col.add(k);
                subtract_columns::<S, T>(groups * T::PARTS, j, a.add(j), ld, x, true, below);
                for i in groups..len {
                    let mut sum = T::zero();
                    for k in 0..j {
                        sum = fused::<S, T>(*a.add(j + i + k * ld), *col.add(k), sum);
                    }
                    *below.add(i) -= sum;
                }
                let p = j + iamax(len, below, 1);
                *self.pivots.get_unchecked_mut(j) = p;
                let pivot = *col.add(p);
                if pivot == T::zero() {
                    singular = singular.or(Some(j));
                    continue;
                }
                if p != j {
                    for k in 0..j + 1 {
                        core::ptr::swap(a.add(j + k * ld), a.add(p + k * ld));
                    }
                }
                // The reciprocal of a tiny pivot might overflow.
                if pivot.abs1() >= T::Real::SAFE_MIN {
                    scale_column::<S, T>((len - 1) * T::PARTS, reciprocal(pivot), below.add(1));
                } else {
                    for i in 1..len {
                        *below.add(i) = *below.add(i) / pivot;
                    }
                }
            }
        }
        singular
    }
}

/// `a * b + c`, fused for real types if the instruction set can.
#[inline(always)]
pub(crate) unsafe fn fused<S: Simd, T: Scalar<Real = S::E>>(a: T, b: T, c: T) -> T {
    if T::COMPLEX {
        return a * b + c;
    }
    // SAFETY: the caller runs on a CPU that supports `S`.
    T::from_real(unsafe { S::mul_add_scalar(a.re(), b.re(), c.re()) })
}

/// `sum(x(k) * y(k))` for `k < i`, added up like OpenBLAS's `ddot.c` does for
/// strided vectors.
#[inline(always)]
pub(crate) unsafe fn strided_dot<S: Simd, T: Scalar<Real = S::E>>(
    i: usize,
    at: impl Fn(usize) -> (T, T),
) -> T {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        let mul_add = |k: usize, c: T| fused::<S, T>(at(k).0, at(k).1, c);
        let (mut even, mut odd) = (T::zero(), T::zero());
        let whole = i / 4 * 4;
        let mut k = 0;
        while k < whole {
            let ((x2, y2), (x3, y3)) = (at(k + 2), at(k + 3));
            even += mul_add(k, x2 * y2);
            odd += mul_add(k + 1, x3 * y3);
            k += 4;
        }
        while k < i {
            even = mul_add(k, even);
            k += 1;
        }
        even + odd
    }
}

/// `y -= A * x` for `n` columns of `len` reals, combining four columns, then two
/// if `pairs` is set, then one, like OpenBLAS's `dgemv_n_4.c`.
#[inline(always)]
pub(crate) unsafe fn subtract_columns<S: Simd, T: Scalar<Real = S::E>>(
    len: usize,
    n: usize,
    a: *const T,
    ld: usize,
    x: impl Fn(usize) -> T,
    pairs: bool,
    y: *mut T,
) {
    // SAFETY: the caller vouches for the operands.
    unsafe {
        let mut k = 0;
        while n - k >= 4 {
            let x = [x(k), x(k + 1), x(k + 2), x(k + 3)];
            subtract_group::<S, T, 4>(len, a.add(k * ld), ld, x, y as *mut S::E);
            k += 4;
        }
        if pairs && n - k >= 2 {
            let x = [x(k), x(k + 1)];
            subtract_group::<S, T, 2>(len, a.add(k * ld), ld, x, y as *mut S::E);
            k += 2;
        }
        while k < n {
            subtract_group::<S, T, 1>(len, a.add(k * ld), ld, [x(k)], y as *mut S::E);
            k += 1;
        }
    }
}

/// `y -= A * x` for `C` columns of `len` reals.
#[inline(always)]
unsafe fn subtract_group<S: Simd, T: Scalar<Real = S::E>, const C: usize>(
    len: usize,
    a: *const T,
    ld: usize,
    x: [T; C],
    y: *mut S::E,
) {
    // SAFETY: the caller vouches for `len` reals per column.
    unsafe {
        // Closures that are passed on to library functions would not be inlined here,
        // hence loops instead of `map`.
        let mut k = [(S::zero(), S::zero()); C];
        for c in 0..C {
            k[c] = factors::<S, T>(x[c], false);
        }
        let col = |c: usize, i: usize| S::load((a.add(c * ld) as *const S::E).add(i));
        let mut i = 0;
        while len - i >= S::N {
            // GCC contracts a0 * x0 + a1 * x1 + ... in this order.
            let first = if C == 1 { 0 } else { 1 };
            let v = col(first, i);
            let mut sum = S::mul(v, k[first].0);
            if T::COMPLEX {
                sum = S::mul_add(k[first].1, S::swap_pairs(v), sum);
            }
            if C > 1 {
                sum = mul_add::<S, T>(k[0], col(0, i), sum);
            }
            for c in 2..C {
                sum = mul_add::<S, T>(k[c], col(c, i), sum);
            }
            S::store(y.add(i), S::sub(S::load(y.add(i)), sum));
            i += S::N;
        }
        if S::N > T::PARTS && i < len {
            subtract_group::<S::Half, T, C>(len - i, a.add(i / T::PARTS), ld, x, y.add(i));
        }
    }
}

/// `x *= f` for `len` reals.
///
/// Zero times anything is zero, as in the routines that OpenBLAS has written itself. The
/// reciprocal of an infinite pivot is zero, so this decides what becomes of matrices with
/// infinities: `det([[inf, 1], [inf, 2]])` is not NaN.
#[inline(always)]
pub(crate) unsafe fn scale_column<S: Simd, T: Scalar<Real = S::E>>(len: usize, f: T, x: *mut T) {
    // SAFETY: forwarded.
    unsafe {
        if f == T::zero() {
            return core::slice::from_raw_parts_mut(x, len / T::PARTS).fill(T::zero());
        }
        let k = factors::<S, T>(f, false);
        let p = x as *mut S::E;
        let mut i = 0;
        while len - i >= S::N {
            let v = S::load(p.add(i));
            let r = S::mul(k.0, v);
            let r = if T::COMPLEX {
                S::mul_add(k.1, S::swap_pairs(v), r)
            } else {
                r
            };
            S::store(p.add(i), r);
            i += S::N;
        }
        if S::N > T::PARTS && i < len {
            scale_column::<S::Half, T>(len - i, f, x.add(i / T::PARTS));
        }
    }
}

/// Solves `op(A) * X = B` with the factors [`getrf`] computed, overwriting `B`
/// (`xGETRS`).
#[track_caller]
pub fn getrs<T: Scalar>(op: Op, lu: Mat<'_, T>, pivots: &[usize], b: Mat<'_, T>) {
    let n = lu.rows();
    assert!(
        lu.cols() == n && b.rows() == n && pivots.len() == n,
        "shape mismatch"
    );
    assert!(disjoint(lu, b), "the matrices overlap");
    let solve = |uplo, diag| {
        if b.cols() == 1 {
            trsv_v(uplo, op, diag, lu, b.col(0));
        } else {
            trsm_v(Side::Left, uplo, op, diag, lu, b);
        }
    };
    if op == Op::N {
        swap_rows(b, 0, pivots);
        solve(Uplo::Lower, Diag::Unit);
        solve(Uplo::Upper, Diag::NonUnit);
    } else {
        solve(Uplo::Upper, Diag::NonUnit);
        solve(Uplo::Lower, Diag::Unit);
        for (i, &p) in pivots.iter().enumerate().rev() {
            if p != i {
                swap_v(b.row(i), b.row(p));
            }
        }
    }
}

/// Solves `A * X = B` (`xGESV`). `A` is overwritten with its factorisation and
/// `B` with the solution.
///
/// If a pivot is exactly zero, [`Error::Singular`] names it and `B` is unchanged.
#[track_caller]
pub fn gesv<T: Scalar>(a: Mat<'_, T>, pivots: &mut [usize], b: Mat<'_, T>) -> Result<(), Error> {
    assert!(
        a.rows() == a.cols() && b.rows() == a.rows(),
        "shape mismatch"
    );
    assert!(disjoint(a, b), "the matrices overlap");
    if let Some(i) = getrf(a, pivots) {
        return Err(Error::Singular(i));
    }
    if b.cols() > 0 && b.rows() > 0 {
        getrs(Op::N, a, pivots, b);
    }
    Ok(())
}

/// Computes the inverse of a matrix from the factors [`getrf`] computed, in place
/// (`xGETRI`).
#[track_caller]
pub fn getri<T: Scalar>(a: Mat<'_, T>, pivots: &[usize]) -> Result<(), Error> {
    const NB: usize = 48;
    let n = a.rows();
    assert!(a.cols() == n && pivots.len() == n, "shape mismatch");
    if let Some(i) = (0..n).find(|&i| a.at(i, i) == T::zero()) {
        return Err(Error::Singular(i));
    }
    invert_upper(a);
    // Solve inv(A) * L = inv(U), one block of columns after the other.
    let mut work = vec![T::zero(); n * NB.min(n)];
    let mut end = n;
    while end > 0 {
        let j = (end - 1) / NB * NB;
        let jb = end - j;
        let l = Mat::packed(&mut work, n, jb);
        l.fill(T::zero(), T::zero());
        for c in 0..jb {
            let below = n - j - c - 1;
            let (src, dst) = (
                a.col_at(j + c + 1, j + c, below),
                l.col_at(j + c + 1, c, below),
            );
            dst.copy_from(src);
            src.fill(T::zero());
        }
        let block = a.sub(0, j, n, jb);
        if end < n {
            let (right, below) = (a.sub(0, end, n, n - end), l.sub(end, 0, n - end, jb));
            gemm_v(Op::N, Op::N, -T::one(), right, below, T::one(), block);
        }
        let l11 = l.sub(j, 0, jb, jb);
        trsm_v(Side::Right, Uplo::Lower, Op::N, Diag::Unit, l11, block);
        end = j;
    }
    for (j, &p) in pivots.iter().enumerate().rev() {
        if p != j {
            swap_v(a.col(j), a.col(p));
        }
    }
    Ok(())
}

/// Replaces the upper triangle of a matrix with its inverse (`xTRTRI`).
fn invert_upper<T: Scalar>(a: Mat<'_, T>) {
    let n = a.rows();
    if n <= 16 {
        for j in 0..n {
            let own = reciprocal(a.at(j, j));
            a.set(j, j, own);
            // The part of the column above is multiplied by the inverse so far.
            for i in 0..j {
                let sum = (i..j).fold(T::zero(), |s, k| s + a.at(i, k) * a.at(k, j));
                a.set(i, j, sum);
            }
            // SAFETY: the view vouches for the elements.
            unsafe { scal(j, -own, a.col(j).as_ptr(), 1) };
        }
        return;
    }
    let n1 = (n / 2).next_multiple_of(16).min(n - 1);
    let n2 = n - n1;
    let (a11, a12, a22) = (
        a.sub(0, 0, n1, n1),
        a.sub(0, n1, n1, n2),
        a.sub(n1, n1, n2, n2),
    );
    trsm_v(Side::Left, Uplo::Upper, Op::N, Diag::NonUnit, a11, a12);
    trsm_v(Side::Right, Uplo::Upper, Op::N, Diag::NonUnit, a22, a12);
    for j in 0..n2 {
        // SAFETY: the view vouches for the elements.
        unsafe { scal(n1, -T::one(), a12.col(j).as_ptr(), 1) };
    }
    invert_upper(a11);
    invert_upper(a22);
}
