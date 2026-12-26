//! Matrix-matrix operations built on [`gemm`]: `xSYRK`, `xHERK`, `xSYR2K`,
//! `xHER2K`, `xTRSM` and `xTRMM`, and `xTRSV`.
//!
//! Semantics follow `f2c_blas.c`. Large problems are halved until a small
//! triangle remains, so nearly all of the work happens in [`gemm`].
//!
//! Rounding follows OpenBLAS where that is free: a system of up to
//! [`SMALL`] equations goes through the same operations in the same order as in
//! `kernel/generic/trsm_kernel_LT.c` and `trsm_kernel_LN.c`, so the inverse of a
//! small matrix comes out identical to the last bit on machines with FMA.

use super::gemm::{Operand, gemm};
use super::level1::{axpy_reals, dot_reals, factors, mul_add};
use super::level2::{Diag, Op, Uplo, gemv};
use super::scratch::Stack;
use super::simd::{Kernel, Simd, SimdReal, transpose};
use crate::scalar::Scalar;
use crate::view::{Mat, Vct};

/// Largest triangle that is handled directly.
const SMALL: usize = 16;

/// On which side of the unknown a triangular matrix stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    /// `op(A) * X`.
    Left,
    /// `X * op(A)`.
    Right,
}

/// Describes `op(A)` for a view.
#[inline]
pub(crate) fn operand<T: Scalar>(op: Op, a: Mat<'_, T>) -> Operand<T> {
    let (ptr, ld) = (a.as_ptr() as *const T, a.ld() as isize);
    match op {
        Op::N => Operand::new(ptr, 1, ld),
        Op::T => Operand::new(ptr, ld, 1),
        Op::C => Operand {
            ptr,
            rs: ld,
            cs: 1,
            conj: T::COMPLEX,
        },
    }
}

/// `C = alpha * op(A) * op(B) + beta * C`. `C` must not overlap `A` or `B`.
#[track_caller]
pub(crate) fn gemm_v<T: Scalar>(
    opa: Op,
    opb: Op,
    alpha: T,
    a: Mat<'_, T>,
    b: Mat<'_, T>,
    beta: T,
    c: Mat<'_, T>,
) {
    let (m, k) = if opa == Op::N {
        (a.rows(), a.cols())
    } else {
        (a.cols(), a.rows())
    };
    let (kb, n) = if opb == Op::N {
        (b.rows(), b.cols())
    } else {
        (b.cols(), b.rows())
    };
    assert!(k == kb && c.rows() == m && c.cols() == n, "shape mismatch");
    let (oa, ob) = (operand(opa, a), operand(opb, b));
    // SAFETY: the views vouch for all elements. Views stay on one thread, and
    // worker threads only see them while this call lasts.
    unsafe { gemm(m, n, k, alpha, oa, ob, beta, c.as_ptr(), 1, c.ld() as isize) }
}

/// One triangle (with the diagonal) of `C = alpha * A * B + beta * C`, for an
/// `n` x `k` matrix `A` and a `k` x `n` matrix `B`.
///
/// # Safety
/// As for [`gemm`]; the other triangle of `C` is not accessed.
unsafe fn gemm_triangle<T: Scalar>(
    uplo: Uplo,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    const BLOCK: usize = 48;
    // SAFETY: forwarded; blocks stay inside the triangle.
    unsafe {
        if n > BLOCK {
            let n1 = (n / 2).next_multiple_of(BLOCK).min(n - 1);
            let n2 = n - n1;
            let low = |c: *mut T, i: usize, j: usize| c.offset(i as isize * rsc + j as isize * csc);
            gemm_triangle(uplo, n1, k, alpha, a, b, beta, c, rsc, csc);
            match uplo {
                Uplo::Lower => {
                    let a = a.offset(n1, 0);
                    gemm(n2, n1, k, alpha, a, b, beta, low(c, n1, 0), rsc, csc);
                }
                Uplo::Upper => {
                    let b = b.offset(0, n1);
                    gemm(n1, n2, k, alpha, a, b, beta, low(c, 0, n1), rsc, csc);
                }
            }
            let (a, b) = (a.offset(n1, 0), b.offset(0, n1));
            gemm_triangle(uplo, n2, k, alpha, a, b, beta, low(c, n1, n1), rsc, csc);
            return;
        }
        let mut buf = Stack::<T, { BLOCK * BLOCK }>::new();
        let buf = buf.filled(n * n, T::zero());
        gemm(
            n,
            n,
            k,
            alpha,
            a,
            b,
            T::zero(),
            buf.as_mut_ptr(),
            1,
            n as isize,
        );
        for j in 0..n {
            let rows = match uplo {
                Uplo::Lower => j..n,
                Uplo::Upper => 0..j + 1,
            };
            for i in rows {
                let p = c.offset(i as isize * rsc + j as isize * csc);
                let x = buf[i + j * n];
                *p = if beta == T::zero() {
                    x
                } else if beta == T::one() {
                    *p + x
                } else {
                    beta * *p + x
                };
            }
        }
    }
}

/// One triangle of `C = alpha * A * A^T + beta * C` (`xSYRK`), or of
/// `alpha * A * A^H + beta * C` if `hermitian` is set (`xHERK`), for an `n` x `k`
/// matrix `A`. For the product `A^T * A` pass `A` with its strides swapped.
///
/// The other triangle of `C` is not accessed. In the Hermitian case `alpha` and
/// `beta` should be real, and the diagonal of the result is made real.
///
/// # Safety
/// Every element of `A` must be valid for reads and every element of the triangle
/// of `C` for reads and writes. They must not overlap.
pub unsafe fn syrk<T: Scalar>(
    uplo: Uplo,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    hermitian: bool,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if n == 0 {
        return;
    }
    let conj = a.conj != (hermitian && T::COMPLEX);
    let b = Operand {
        ptr: a.ptr,
        rs: a.cs,
        cs: a.rs,
        conj,
    };
    // SAFETY: forwarded.
    unsafe {
        gemm_triangle(uplo, n, k, alpha, a, b, beta, c, rsc, csc);
        if hermitian && T::COMPLEX {
            for i in 0..n as isize {
                let p = c.offset(i * (rsc + csc));
                *p = T::from_real((*p).re());
            }
        }
    }
}

/// `C = A * A^T` for an `n` x `k` matrix `A`, with both triangles filled in.
///
/// This is what `numpy.matmul` computes when both operands are the same array:
/// half the work of [`gemm`], and a result that is exactly symmetric.
///
/// # Safety
/// As for [`syrk`], but all of `C` is written.
pub unsafe fn gram<T: Scalar>(
    n: usize,
    k: usize,
    a: Operand<T>,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    // SAFETY: forwarded.
    unsafe {
        syrk(
            Uplo::Upper,
            n,
            k,
            T::one(),
            a,
            false,
            T::zero(),
            c,
            rsc,
            csc,
        );
        for j in 0..n as isize {
            for i in 0..j {
                *c.offset(j * rsc + i * csc) = *c.offset(i * rsc + j * csc);
            }
        }
    }
}

/// One triangle of `C = alpha * op(A) * op(A)^H + beta * C` with real factors.
#[track_caller]
pub(crate) fn herk_v<T: Scalar>(
    uplo: Uplo,
    op: Op,
    alpha: T::Real,
    a: Mat<'_, T>,
    beta: T::Real,
    c: Mat<'_, T>,
) {
    let (n, k) = if op == Op::N {
        (a.rows(), a.cols())
    } else {
        (a.cols(), a.rows())
    };
    assert!(c.rows() == n && c.cols() == n, "shape mismatch");
    let (alpha, beta) = (T::from_real(alpha), T::from_real(beta));
    // SAFETY: the views vouch for all elements.
    unsafe {
        syrk(
            uplo,
            n,
            k,
            alpha,
            operand(op, a),
            true,
            beta,
            c.as_ptr(),
            1,
            c.ld() as isize,
        )
    }
}

/// The lower triangle of `C -= A * B^H + B * A^H` (`xHER2K` with `alpha = -1`).
#[track_caller]
pub(crate) fn her2k_sub<T: Scalar>(a: Mat<'_, T>, b: Mat<'_, T>, c: Mat<'_, T>) {
    let (n, k) = (a.rows(), a.cols());
    assert!(
        b.rows() == n && b.cols() == k && c.rows() == n && c.cols() == n,
        "shape mismatch"
    );
    if n == 0 || k == 0 {
        return;
    }
    // [A B] * [B A]^H in one product; the second factor is the first with its
    // halves exchanged, so store A B A.
    let mut buf = vec![T::zero(); 3 * n * k];
    let abc = Mat::packed(&mut buf, n, 3 * k);
    abc.sub(0, 0, n, k).copy_from(a);
    abc.sub(0, k, n, k).copy_from(b);
    abc.sub(0, 2 * k, n, k).copy_from(a);
    let left = operand(Op::N, abc.sub(0, 0, n, 2 * k));
    let right = operand(Op::C, abc.sub(0, k, n, 2 * k));
    let (alpha, beta) = (-T::one(), T::one());
    let (lower, ld) = (Uplo::Lower, c.ld() as isize);
    // SAFETY: the views vouch for all elements.
    unsafe { gemm_triangle(lower, n, 2 * k, alpha, left, right, beta, c.as_ptr(), 1, ld) };
    if T::COMPLEX {
        for i in 0..n {
            c.set(i, i, T::from_real(c.at(i, i).re()));
        }
    }
}

/// A small triangular system or product, reordered so that equation `i` only
/// involves the unknowns up to `i`. Many right-hand sides are treated at once,
/// each occupying a lane.
struct Triangle<'a, T> {
    /// Order of the triangle.
    n: usize,
    /// Number of right-hand sides.
    lanes: usize,
    /// Unknown `i` of right-hand side `l` is at `x + l + i * step`.
    x: *mut T,
    step: isize,
    /// Row `i`, holding the coefficients of unknowns `0..i`, starts at `i * n`.
    coef: &'a [T],
    /// Reciprocals of the diagonal to solve, or the diagonal to multiply.
    diag: Option<&'a [T]>,
    /// Contributions of unknowns before `block[i]` are summed up first and then
    /// subtracted from equation `i` at once.
    block: &'a [usize; SMALL],
    /// Whether unknown 0 is the first one in memory. Sums always run upwards in
    /// memory.
    forward: bool,
    multiply: bool,
}

impl<T: Scalar> Kernel<T::Real> for Triangle<'_, T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        // SAFETY: forwarded.
        unsafe { triangle_lanes::<S, T>(&self, self.lanes * T::PARTS, self.x as *mut S::E) }
    }
}

#[inline(always)]
unsafe fn triangle_lanes<S: Simd, T: Scalar<Real = S::E>>(
    t: &Triangle<'_, T>,
    len: usize,
    x: *mut S::E,
) {
    // SAFETY: the caller vouches for `len` reals per unknown.
    unsafe {
        let mut l = 0;
        while len - l >= 6 * S::N {
            triangle_vectors::<S, T, 6>(t, x.add(l));
            l += 6 * S::N;
        }
        while len - l >= 2 * S::N {
            triangle_vectors::<S, T, 2>(t, x.add(l));
            l += 2 * S::N;
        }
        if len - l >= S::N {
            triangle_vectors::<S, T, 1>(t, x.add(l));
            l += S::N;
        }
        if S::N > T::PARTS && l < len {
            triangle_lanes::<S::Half, T>(t, len - l, x.add(l));
        }
    }
}

/// Handles `U` vectors of right-hand sides.
#[inline(always)]
unsafe fn triangle_vectors<S: Simd, T: Scalar<Real = S::E>, const U: usize>(
    t: &Triangle<'_, T>,
    x: *mut S::E,
) {
    let step = t.step * T::PARTS as isize;
    debug_assert!(t.coef.len() == t.n * t.n && t.diag.is_none_or(|d| d.len() == t.n));
    // SAFETY: the caller vouches for `U` vectors per unknown, and there are `n * n`
    // coefficients and `n` diagonal elements.
    unsafe {
        let unknown = |i: usize| x.offset(i as isize * step);
        let scaled = |k: (S::V, S::V), v: S::V| {
            let r = S::mul(k.0, v);
            if T::COMPLEX {
                S::mul_add(k.1, S::swap_pairs(v), r)
            } else {
                r
            }
        };
        if t.multiply {
            for i in (0..t.n).rev() {
                let mut acc = [S::zero(); U];
                let own = unknown(i);
                for u in 0..U {
                    let v = S::load(own.add(u * S::N));
                    acc[u] = match t.diag {
                        Some(d) => scaled(factors::<S, T>(*d.get_unchecked(i), false), v),
                        None => v,
                    };
                }
                for k in 0..i {
                    let f = factors::<S, T>(*t.coef.get_unchecked(i * t.n + k), false);
                    let other = unknown(k);
                    for u in 0..U {
                        acc[u] = mul_add::<S, T>(f, S::load(other.add(u * S::N)), acc[u]);
                    }
                }
                for u in 0..U {
                    S::store(own.add(u * S::N), acc[u]);
                }
            }
            return;
        }
        for i in 0..t.n {
            let own = unknown(i);
            let start = t.block[i];
            let mut acc = [S::zero(); U];
            for k in 0..start {
                let k = if t.forward { k } else { start - 1 - k };
                let f = factors::<S, T>(*t.coef.get_unchecked(i * t.n + k), false);
                let other = unknown(k);
                for u in 0..U {
                    acc[u] = mul_add::<S, T>(f, S::load(other.add(u * S::N)), acc[u]);
                }
            }
            for u in 0..U {
                let v = S::load(own.add(u * S::N));
                acc[u] = if start > 0 { S::sub(v, acc[u]) } else { v };
            }
            for k in start..i {
                let f = factors::<S, T>(-*t.coef.get_unchecked(i * t.n + k), false);
                let other = unknown(k);
                for u in 0..U {
                    acc[u] = mul_add::<S, T>(f, S::load(other.add(u * S::N)), acc[u]);
                }
            }
            for u in 0..U {
                let v = match t.diag {
                    Some(d) => scaled(factors::<S, T>(*d.get_unchecked(i), false), acc[u]),
                    None => acc[u],
                };
                S::store(own.add(u * S::N), v);
            }
        }
    }
}

/// `dst[j, i] = src[i, j]` for an `m` x `n` source, both with contiguous columns.
struct CopyTransposed<T> {
    m: usize,
    n: usize,
    src: *const T,
    lds: isize,
    dst: *mut T,
    ldd: isize,
}

impl<T: Scalar> Kernel<T::Real> for CopyTransposed<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let CopyTransposed {
            m,
            n,
            src,
            lds,
            dst,
            ldd,
        } = self;
        let from = |i: usize, j: usize| src.wrapping_offset(i as isize + j as isize * lds);
        let to = |i: usize, j: usize| dst.wrapping_offset(j as isize + i as isize * ldd);
        let mut j = 0;
        // SAFETY: the caller vouches for both matrices.
        unsafe {
            if !T::COMPLEX && S::N > 1 {
                while n - j >= S::N {
                    let mut i = 0;
                    while m - i >= S::N {
                        let mut v = [S::zero(); 16];
                        for l in 0..S::N {
                            v[l] = S::load(from(i, j + l) as *const S::E);
                        }
                        transpose::<S>(&mut v);
                        for l in 0..S::N {
                            S::store(to(i + l, j) as *mut S::E, v[l]);
                        }
                        i += S::N;
                    }
                    for i in i..m {
                        for l in 0..S::N {
                            *to(i, j + l) = *from(i, j + l);
                        }
                    }
                    j += S::N;
                }
            }
            for j in j..n {
                for i in 0..m {
                    *to(i, j) = *from(i, j);
                }
            }
        }
    }
}

/// Solves with, or multiplies by, a triangle of at most [`SMALL`] rows.
fn triangle_small<T: Scalar>(
    multiply: bool,
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    a: Mat<'_, T>,
    b: Mat<'_, T>,
) {
    let n = a.rows();
    // Equation i of op(A) * X = B has the coefficients op(A)[i, k], equation j of
    // X * op(A) = B has op(A)[k, j].
    let by_row = (side == Side::Left) == (op == Op::N);
    // Unknown 0 comes first if the coefficients are below the diagonal.
    let forward = by_row == (uplo == Uplo::Lower);
    let place = |i: usize| if forward { i } else { n - 1 - i };

    let mut coef = Stack::<T, { SMALL * SMALL }>::new();
    let coef = coef.filled(n * n, T::zero());
    let mut own = Stack::<T, SMALL>::new();
    let own = own.filled(n, T::one());
    for i in 0..n {
        for k in 0..i {
            let (r, c) = if by_row {
                (place(i), place(k))
            } else {
                (place(k), place(i))
            };
            coef[i * n + k] = a.at(r, c).conj_if(op == Op::C);
        }
        if diag == Diag::NonUnit {
            let d = a.at(place(i), place(i)).conj_if(op == Op::C);
            own[i] = if multiply { d } else { reciprocal(d) };
        }
    }
    // The blocks OpenBLAS works in: descending powers of two going down,
    // ascending ones going up.
    let mut block = [0; SMALL];
    let mut start = 0;
    for l in 0..=SMALL.ilog2() {
        let size = if forward { SMALL >> l } else { 1 << l };
        if n & size != 0 {
            block[start..start + size].fill(start);
            start += size;
        }
    }

    let solve = |lanes: usize, x: *mut T, step: isize| {
        // Unknown i is stored at place i.
        let first = x.wrapping_offset(place(0) as isize * step);
        let step = if forward { step } else { -step };
        let diag = (diag == Diag::NonUnit).then_some(&*own);
        let (coef, block) = (&*coef, &block);
        let t = Triangle {
            n,
            lanes,
            x: first,
            step,
            coef,
            diag,
            block,
            forward,
            multiply,
        };
        // SAFETY: the matrix or buffer behind `x` has `n` columns of `lanes` rows.
        unsafe { T::Real::dispatch(t) }
    };
    if side == Side::Right {
        solve(b.rows(), b.as_ptr(), b.ld() as isize);
        return;
    }
    // One right-hand side per lane requires the transposed layout.
    const WIDTH: usize = 48;
    let mut buf = Stack::<T, { SMALL * WIDTH }>::new();
    let mut j = 0;
    while j < b.cols() {
        let w = WIDTH.min(b.cols() - j);
        let part = b.sub(0, j, n, w);
        let (p, ldp, q, ldq) = (
            part.as_ptr(),
            part.ld() as isize,
            buf.as_mut_ptr(),
            w as isize,
        );
        // SAFETY: the buffer has room for `w` x `n` elements, and the first copy
        // initialises them.
        unsafe {
            T::Real::dispatch(CopyTransposed {
                m: n,
                n: w,
                src: p,
                lds: ldp,
                dst: q,
                ldd: ldq,
            });
            solve(w, q, ldq);
            T::Real::dispatch(CopyTransposed {
                m: w,
                n,
                src: q,
                lds: ldq,
                dst: p,
                ldd: ldp,
            });
        }
        j += w;
    }
}

/// `1 / x`; the complex version scales like OpenBLAS's `ztrsm_uncopy` does.
#[inline]
pub(crate) fn reciprocal<T: Scalar>(x: T) -> T {
    use rnp_math::Float;
    let one = T::Real::ONE;
    if !T::COMPLEX {
        return T::from_real(one / x.re());
    }
    let (re, im) = (x.re(), x.im());
    if Float::abs(re) >= Float::abs(im) {
        let ratio = im / re;
        let den = one / (re * (one + ratio * ratio));
        T::new(den, -ratio * den)
    } else {
        let ratio = re / im;
        let den = one / (im * (one + ratio * ratio));
        T::new(ratio * den, -den)
    }
}

/// Where to cut a triangle of order `n`.
fn halve(n: usize) -> usize {
    (n / 2).next_multiple_of(SMALL).min(n - 1)
}

/// Solves `op(A) * X = B` or `X * op(A) = B` for a triangular matrix `A` and
/// overwrites `B` with `X` (`xTRSM` with `alpha = 1`).
#[track_caller]
pub(crate) fn trsm_v<T: Scalar>(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    a: Mat<'_, T>,
    b: Mat<'_, T>,
) {
    let n = a.rows();
    let order = if side == Side::Left {
        b.rows()
    } else {
        b.cols()
    };
    assert!(a.cols() == n && order == n, "shape mismatch");
    if b.rows() == 0 || b.cols() == 0 {
        return;
    }
    if n <= SMALL {
        return triangle_small(false, side, uplo, op, diag, a, b);
    }
    let (n1, n2) = (halve(n), n - halve(n));
    let (a11, a22) = (a.sub(0, 0, n1, n1), a.sub(n1, n1, n2, n2));
    // The block of A that couples the halves.
    let off = match uplo {
        Uplo::Lower => a.sub(n1, 0, n2, n1),
        Uplo::Upper => a.sub(0, n1, n1, n2),
    };
    let (b1, b2) = match side {
        Side::Left => (b.sub(0, 0, n1, b.cols()), b.sub(n1, 0, n2, b.cols())),
        Side::Right => (b.sub(0, 0, b.rows(), n1), b.sub(0, n1, b.rows(), n2)),
    };
    let lower = (uplo == Uplo::Lower) == (op == Op::N);
    let first_half_first = lower == (side == Side::Left);
    let (af, bf, al, bl) = if first_half_first {
        (a11, b1, a22, b2)
    } else {
        (a22, b2, a11, b1)
    };
    trsm_v(side, uplo, op, diag, af, bf);
    match side {
        Side::Left => gemm_v(op, Op::N, -T::one(), off, bf, T::one(), bl),
        Side::Right => gemm_v(Op::N, op, -T::one(), bf, off, T::one(), bl),
    }
    trsm_v(side, uplo, op, diag, al, bl);
}

/// `B = op(A) * B` or `B = B * op(A)` for a triangular matrix `A` (`xTRMM` with
/// `alpha = 1`).
#[track_caller]
pub(crate) fn trmm_v<T: Scalar>(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    a: Mat<'_, T>,
    b: Mat<'_, T>,
) {
    let n = a.rows();
    let order = if side == Side::Left {
        b.rows()
    } else {
        b.cols()
    };
    assert!(a.cols() == n && order == n, "shape mismatch");
    if b.rows() == 0 || b.cols() == 0 {
        return;
    }
    if n <= SMALL {
        return triangle_small(true, side, uplo, op, diag, a, b);
    }
    let (n1, n2) = (halve(n), n - halve(n));
    let (a11, a22) = (a.sub(0, 0, n1, n1), a.sub(n1, n1, n2, n2));
    let off = match uplo {
        Uplo::Lower => a.sub(n1, 0, n2, n1),
        Uplo::Upper => a.sub(0, n1, n1, n2),
    };
    let (b1, b2) = match side {
        Side::Left => (b.sub(0, 0, n1, b.cols()), b.sub(n1, 0, n2, b.cols())),
        Side::Right => (b.sub(0, 0, b.rows(), n1), b.sub(0, n1, b.rows(), n2)),
    };
    // The half that depends on both goes first, while the other is unchanged.
    let lower = (uplo == Uplo::Lower) == (op == Op::N);
    let second_half_first = lower == (side == Side::Left);
    let (af, bf, al, bl) = if second_half_first {
        (a22, b2, a11, b1)
    } else {
        (a11, b1, a22, b2)
    };
    trmm_v(side, uplo, op, diag, af, bf);
    match side {
        Side::Left => gemm_v(op, Op::N, T::one(), off, bl, T::one(), bf),
        Side::Right => gemm_v(Op::N, op, T::one(), bl, off, T::one(), bf),
    }
    trmm_v(side, uplo, op, diag, al, bl);
}

/// Solves a triangular system of moderate size for one right-hand side.
struct Substitute<T> {
    n: usize,
    a: *const T,
    ld: isize,
    x: *mut T,
    /// Whether the first unknown is solved for first.
    forward: bool,
    op: Op,
    diag: Diag,
}

impl<T: Scalar> Kernel<T::Real> for Substitute<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Substitute {
            n,
            a,
            ld,
            x,
            forward,
            op,
            diag,
        } = self;
        let conj = op == Op::C;
        // SAFETY: the caller vouches for `n` x `n` elements of A and `n` of x.
        unsafe {
            for l in 0..n {
                let i = if forward { l } else { n - 1 - l };
                let col = a.offset(i as isize * ld);
                // The unknowns before (transposed) or after this one.
                let (from, len) = if forward == (op == Op::N) {
                    (i + 1, n - 1 - i)
                } else {
                    (0, i)
                };
                let (c, y) = (col.add(from) as *const S::E, x.add(from) as *mut S::E);
                let own = x.add(i);
                if op != Op::N {
                    *own -= dot_reals::<S, T>(len * T::PARTS, c, y, conj);
                }
                if diag == Diag::NonUnit {
                    let d = (*col.add(i)).conj_if(conj);
                    // Complex division is a product with the reciprocal.
                    *own = if T::COMPLEX {
                        reciprocal(d) * *own
                    } else {
                        *own / d
                    };
                }
                if op == Op::N {
                    axpy_reals::<S, T>(len * T::PARTS, -*own, c, y, false);
                }
            }
        }
    }
}

/// Solves `op(A) * x = b` for a triangular matrix and a contiguous vector and
/// overwrites `b` with `x`, in the order of OpenBLAS's `trsv_L.c` and `trsv_U.c`.
#[track_caller]
pub(crate) fn trsv_v<T: Scalar>(uplo: Uplo, op: Op, diag: Diag, a: Mat<'_, T>, x: Vct<'_, T>) {
    const BLOCK: usize = 64;
    let n = a.rows();
    assert!(
        a.cols() == n && x.len() == n && (x.inc() == 1 || n <= 1),
        "shape mismatch"
    );
    let conj = op == Op::C && T::COMPLEX;
    let (ap, ld, xp) = (a.as_ptr() as *const T, a.ld() as isize, x.as_ptr());
    let at = |i: usize, j: usize| ap.wrapping_offset(i as isize + j as isize * ld);
    let forward = (uplo == Uplo::Lower) == (op == Op::N);
    let minus = -T::one();
    let mut done = 0;
    while done < n {
        let w = BLOCK.min(n - done);
        // The block of unknowns `lo..hi`.
        let (lo, hi) = if forward {
            (done, done + w)
        } else {
            (n - done - w, n - done)
        };
        // SAFETY: all indices stay below `n`, which the views vouch for.
        unsafe {
            if op != Op::N {
                let (from, len) = if forward { (0, lo) } else { (hi, n - hi) };
                let known = Operand {
                    ptr: at(from, lo),
                    rs: ld,
                    cs: 1,
                    conj,
                };
                gemv(
                    w,
                    len,
                    minus,
                    known,
                    xp.add(from),
                    1,
                    T::one(),
                    xp.add(lo),
                    1,
                );
            }
            let (a, x) = (at(lo, lo), xp.add(lo));
            T::Real::dispatch(Substitute {
                n: w,
                a,
                ld,
                x,
                forward,
                op,
                diag,
            });
            if op == Op::N {
                let (from, len) = if forward { (hi, n - hi) } else { (0, lo) };
                let block = Operand::new(at(from, lo), 1, ld);
                gemv(
                    len,
                    w,
                    minus,
                    block,
                    xp.add(lo),
                    1,
                    T::one(),
                    xp.add(from),
                    1,
                );
            }
        }
        done += w;
    }
}

/// Solves `op(A) * X = alpha * B` or `X * op(A) = alpha * B` for a triangular
/// matrix `A` and overwrites the `m` x `n` matrix `B` with `X` (`xTRSM`). All
/// matrices are column-major.
///
/// Only the `uplo` triangle of `A` is referenced, without its diagonal if that is
/// declared to be [`Diag::Unit`]. Singular matrices are not detected.
///
/// # Safety
/// `a` must be valid for reads of a square matrix of order `m` ([`Side::Left`])
/// or `n` ([`Side::Right`]) with leading dimension `lda`, `b` for reads and
/// writes of an `m` x `n` matrix with leading dimension `ldb`. They must not
/// overlap.
pub unsafe fn trsm<T: Scalar>(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    lda: usize,
    b: *mut T,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let order = if side == Side::Left { m } else { n };
    // SAFETY: forwarded; nothing writes through the view of A.
    unsafe {
        super::gemm::scale(m, n, alpha, b, 1, ldb as isize);
        if alpha != T::zero() {
            let a = Mat::from_raw(a as *mut T, order, order, lda);
            trsm_v(side, uplo, op, diag, a, Mat::from_raw(b, m, n, ldb));
        }
    }
}

/// `B = alpha * op(A) * B` or `B = alpha * B * op(A)` for a triangular matrix `A`
/// and an `m` x `n` matrix `B` (`xTRMM`). All matrices are column-major.
///
/// # Safety
/// As for [`trsm`].
pub unsafe fn trmm<T: Scalar>(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    lda: usize,
    b: *mut T,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let order = if side == Side::Left { m } else { n };
    // SAFETY: forwarded; nothing writes through the view of A.
    unsafe {
        super::gemm::scale(m, n, alpha, b, 1, ldb as isize);
        if alpha != T::zero() {
            let a = Mat::from_raw(a as *mut T, order, order, lda);
            trmm_v(side, uplo, op, diag, a, Mat::from_raw(b, m, n, ldb));
        }
    }
}
