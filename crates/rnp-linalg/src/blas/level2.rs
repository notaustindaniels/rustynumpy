//! Matrix-vector operations: `xGEMV`, `xGERU`, `xGERC`, `xSYMV`/`xHEMV`,
//! `xSYR2`/`xHER2`, `xTRMV`, `xTRSV`.
//!
//! Semantics follow `f2c_blas.c`. The tridiagonal and bidiagonal reductions
//! spend half of their time here, so several columns are combined per pass over
//! memory, as in OpenBLAS's `dgemv_n_4.c` and `dsymv_L.c`.

use super::gemm::{Operand, is_unit, scale};
use super::level1::{axpy, axpy_v, factors, finish_dot, mul_add};
use super::scratch::Stack;
use super::simd::{Kernel, Simd, SimdReal};
use crate::scalar::Scalar;
use crate::view::{Mat, Vct};

/// How an operand enters a product.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    /// As it is.
    N,
    /// Transposed.
    T,
    /// Conjugate transposed.
    C,
}

/// Which triangle of a matrix is stored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Uplo {
    /// The lower triangle.
    Lower,
    /// The upper triangle.
    Upper,
}

/// Whether the diagonal of a triangular matrix is stored or known to be one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Diag {
    /// The diagonal is stored.
    NonUnit,
    /// The diagonal is all ones and not referenced.
    Unit,
}

/// Columns combined in one pass.
const FUSE: usize = 4;

/// `y += A * x`, with `x` already multiplied by the scalar factor.
struct GemvN<T> {
    m: usize,
    n: usize,
    a: *const T,
    lda: isize,
    conj: bool,
    x: *const T,
    y: *mut T,
}

impl<T: Scalar> Kernel<T::Real> for GemvN<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let GemvN {
            m,
            n,
            a,
            lda,
            conj,
            x,
            y,
        } = self;
        let len = m * T::PARTS;
        let y = y as *mut S::E;
        let mut j = 0;
        // SAFETY: `a` covers `m` x `n` elements, `x` `n` and `y` `m`.
        unsafe {
            while n - j >= 2 * FUSE {
                columns_n::<S, T, { 2 * FUSE }>(
                    len,
                    a.offset(j as isize * lda),
                    lda,
                    conj,
                    x.add(j),
                    y,
                );
                j += 2 * FUSE;
            }
            if n - j >= FUSE {
                columns_n::<S, T, FUSE>(len, a.offset(j as isize * lda), lda, conj, x.add(j), y);
                j += FUSE;
            }
            if n - j >= 2 {
                columns_n::<S, T, 2>(len, a.offset(j as isize * lda), lda, conj, x.add(j), y);
                j += 2;
            }
            if n - j >= 1 {
                columns_n::<S, T, 1>(len, a.offset(j as isize * lda), lda, conj, x.add(j), y);
            }
        }
    }
}

/// Adds `C` columns times elements of `x` to `y`, for `len` reals per column.
#[inline(always)]
unsafe fn columns_n<S: Simd, T: Scalar<Real = S::E>, const C: usize>(
    len: usize,
    a: *const T,
    lda: isize,
    conj: bool,
    x: *const T,
    y: *mut S::E,
) {
    // SAFETY: the caller vouches for the operands.
    unsafe {
        let mut k = [(S::zero(), S::zero()); C];
        let mut col = [a as *const S::E; C];
        for c in 0..C {
            k[c] = factors::<S, T>(*x.add(c), conj);
            col[c] = a.offset(c as isize * lda) as *const S::E;
        }
        let mut i = 0;
        while len - i >= S::N {
            let mut acc = S::load(y.add(i));
            for c in 0..C {
                acc = mul_add::<S, T>(k[c], S::load(col[c].add(i)), acc);
            }
            S::store(y.add(i), acc);
            i += S::N;
        }
        if S::N > T::PARTS && i < len {
            let a = a.add(i / T::PARTS);
            columns_n::<S::Half, T, C>(len - i, a, lda, conj, x, y.add(i));
        }
    }
}

/// `out[j] = sum(A[i, j] * x[i])`.
struct GemvT<T> {
    m: usize,
    n: usize,
    a: *const T,
    lda: isize,
    conj: bool,
    x: *const T,
    out: *mut T,
}

impl<T: Scalar> Kernel<T::Real> for GemvT<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let GemvT {
            m,
            n,
            a,
            lda,
            conj,
            x,
            out,
        } = self;
        let len = m * T::PARTS;
        let x = x as *const S::E;
        let mut j = 0;
        // SAFETY: `a` covers `m` x `n` elements, `x` `m` and `out` `n`.
        unsafe {
            for l in 0..n {
                *out.add(l) = T::zero();
            }
            if !T::COMPLEX {
                while n - j >= 2 * FUSE {
                    let a = a.offset(j as isize * lda);
                    columns_t::<S, T, { 2 * FUSE }>(len, a, lda, conj, x, out.add(j));
                    j += 2 * FUSE;
                }
            }
            while n - j >= FUSE {
                columns_t::<S, T, FUSE>(len, a.offset(j as isize * lda), lda, conj, x, out.add(j));
                j += FUSE;
            }
            if n - j >= 2 {
                columns_t::<S, T, 2>(len, a.offset(j as isize * lda), lda, conj, x, out.add(j));
                j += 2;
            }
            if n - j >= 1 {
                columns_t::<S, T, 1>(len, a.offset(j as isize * lda), lda, conj, x, out.add(j));
            }
        }
    }
}

/// Adds the dot products of `C` columns with `x` to `out`.
#[inline(always)]
unsafe fn columns_t<S: Simd, T: Scalar<Real = S::E>, const C: usize>(
    len: usize,
    a: *const T,
    lda: isize,
    conj: bool,
    x: *const S::E,
    out: *mut T,
) {
    // SAFETY: the caller vouches for the operands.
    unsafe {
        let mut col = [a as *const S::E; C];
        for c in 0..C {
            col[c] = a.offset(c as isize * lda) as *const S::E;
        }
        let mut par = [S::zero(); C];
        let mut cross = [S::zero(); C];
        let mut i = 0;
        while len - i >= S::N {
            let xv = S::load(x.add(i));
            if T::COMPLEX {
                let xs = S::swap_pairs(xv);
                for c in 0..C {
                    let av = S::load(col[c].add(i));
                    par[c] = S::mul_add(av, xv, par[c]);
                    cross[c] = S::mul_add(av, xs, cross[c]);
                }
            } else {
                for c in 0..C {
                    par[c] = S::mul_add(S::load(col[c].add(i)), xv, par[c]);
                }
            }
            i += S::N;
        }
        if i > 0 {
            for c in 0..C {
                *out.add(c) += finish_dot::<S, T>(par[c], cross[c], conj);
            }
        }
        if S::N > T::PARTS && i < len {
            let a = a.add(i / T::PARTS);
            columns_t::<S::Half, T, C>(len - i, a, lda, conj, x.add(i), out);
        }
    }
}

/// Runs `f` on a contiguous copy of a strided vector, or on the vector itself.
#[inline]
unsafe fn with_contiguous<T: Scalar, R>(
    n: usize,
    x: *const T,
    inc: isize,
    f: impl FnOnce(*const T) -> R,
) -> R {
    if inc == 1 || n <= 1 {
        return f(x);
    }
    let copy = |buf: &mut [T]| {
        for (i, b) in buf.iter_mut().enumerate() {
            // SAFETY: the caller vouches for `n` elements.
            *b = unsafe { *x.offset(i as isize * inc) };
        }
    };
    if n <= 64 {
        let mut buf = Stack::<T, 64>::new();
        let buf = buf.filled(n, T::zero());
        copy(buf);
        f(buf.as_ptr())
    } else {
        let mut buf = vec![T::zero(); n];
        copy(&mut buf);
        f(buf.as_ptr())
    }
}

/// `y = alpha * A * x + beta * y` for an `m` x `n` matrix `A` with arbitrary
/// strides, or `alpha * conj(A) * x + beta * y` if `a.conj` is set.
///
/// A transposed matrix is described by swapping its strides and dimensions. `y`
/// is not read if `beta` is zero, and `A` and `x` are not read if `alpha` is.
///
/// # Safety
/// `x + j * incx` for `j < n` and every element of `A` must be valid for reads,
/// `y + i * incy` for `i < m` for reads and writes. `y` must not overlap `A` or
/// `x`, and its elements must be distinct.
pub unsafe fn gemv<T: Scalar>(
    m: usize,
    n: usize,
    alpha: T,
    a: Operand<T>,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    if m == 0 {
        return;
    }
    // SAFETY: forwarded.
    unsafe {
        scale(m, 1, beta, y, incy, 1);
        if n == 0 || alpha == T::zero() {
            return;
        }
        if a.rs == 1 || (m == 1 && a.cs != 1) {
            // Contiguous columns: y is a combination of them.
            if m <= 4 && n > 4 * m {
                // Very flat; rows as strided dot products do better.
            } else {
                return gemv_columns(m, n, alpha, a, x, incx, y, incy);
            }
        }
        if a.cs == 1 || n == 1 {
            // Contiguous rows: every element of y is a dot product.
            with_contiguous(n, x, incx, |x| {
                let mut out = Stack::<T, 64>::new();
                let mut i = 0;
                while i < m {
                    let h = (m - i).min(64);
                    let out = out.filled(h, T::zero()).as_mut_ptr();
                    let block = a.ptr.wrapping_offset(i as isize * a.rs);
                    let k = GemvT {
                        m: n,
                        n: h,
                        a: block,
                        lda: a.rs,
                        conj: a.conj,
                        x,
                        out,
                    };
                    T::Real::dispatch(k);
                    for l in 0..h {
                        let p = y.offset((i + l) as isize * incy);
                        let v = *out.add(l);
                        *p += if is_unit(alpha) { v } else { alpha * v };
                    }
                    i += h;
                }
            });
            return;
        }
        for i in 0..m {
            let row = a.ptr.wrapping_offset(i as isize * a.rs);
            let mut sum = T::zero();
            for j in 0..n as isize {
                sum += (*row.wrapping_offset(j * a.cs)).conj_if(a.conj) * *x.offset(j * incx);
            }
            *y.offset(i as isize * incy) += if is_unit(alpha) { sum } else { alpha * sum };
        }
    }
}

/// `y += alpha * A * x` for contiguous columns of `A`.
unsafe fn gemv_columns<T: Scalar>(
    m: usize,
    n: usize,
    alpha: T,
    a: Operand<T>,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
) {
    /// Rows per pass, so that `y` stays in the L1 cache.
    const ROWS: usize = 2048;
    let mut sum = Stack::<T, 128>::new();
    let mut long = Vec::new();
    let mut coef = Stack::<T, 64>::new();
    // The complex kernels of OpenBLAS scale the sums, not x, which makes a
    // difference for infinities.
    let direct = incy == 1 && !T::COMPLEX;
    let rows = if direct { ROWS } else { m.min(ROWS) };
    let sum: *mut T = if direct {
        core::ptr::null_mut()
    } else if rows <= 128 {
        sum.as_mut_ptr()
    } else {
        long.resize(rows, T::zero());
        long.as_mut_ptr()
    };
    let mut i = 0;
    // SAFETY: forwarded; the buffers hold `rows` and 64 elements.
    unsafe {
        while i < m {
            let h = rows.min(m - i);
            let dst = if direct {
                y.add(i)
            } else {
                for l in 0..h {
                    *sum.add(l) = T::zero();
                }
                sum
            };
            let mut j = 0;
            while j < n {
                let w = (n - j).min(64);
                let coef = coef.filled(w, T::zero());
                for (l, c) in coef.iter_mut().enumerate() {
                    let v = *x.offset((j + l) as isize * incx);
                    *c = if T::COMPLEX || is_unit(alpha) {
                        v
                    } else {
                        alpha * v
                    };
                }
                T::Real::dispatch(GemvN {
                    m: h,
                    n: w,
                    a: a.ptr.wrapping_offset(i as isize + j as isize * a.cs),
                    lda: a.cs,
                    conj: a.conj,
                    x: coef.as_ptr(),
                    y: dst,
                });
                j += w;
            }
            if !direct {
                for l in 0..h {
                    let v = *sum.add(l);
                    *y.offset((i + l) as isize * incy) += if T::COMPLEX { alpha * v } else { v };
                }
            }
            i += h;
        }
    }
}

/// `y = alpha * op(A) * x + beta * y`.
#[track_caller]
pub(crate) fn gemv_v<T: Scalar>(
    op: Op,
    alpha: T,
    a: Mat<'_, T>,
    x: Vct<'_, T>,
    beta: T,
    y: Vct<'_, T>,
) {
    let ld = a.ld() as isize;
    let (m, n, a) = match op {
        Op::N => (
            a.rows(),
            a.cols(),
            Operand::new(a.as_ptr() as *const T, 1, ld),
        ),
        Op::T => (
            a.cols(),
            a.rows(),
            Operand::new(a.as_ptr() as *const T, ld, 1),
        ),
        Op::C => {
            let conj = T::COMPLEX;
            (
                a.cols(),
                a.rows(),
                Operand {
                    ptr: a.as_ptr(),
                    rs: ld,
                    cs: 1,
                    conj,
                },
            )
        }
    };
    assert!(x.len() == n && y.len() == m, "shape mismatch");
    // SAFETY: the views vouch for all elements. Accesses go through raw pointers,
    // so overlap would change results but not soundness.
    unsafe {
        gemv(
            m,
            n,
            alpha,
            a,
            x.as_ptr(),
            x.inc() as isize,
            beta,
            y.as_ptr(),
            y.inc() as isize,
        )
    }
}

/// `A += alpha * x * y^T`, or `alpha * x * y^H` if `conj` is set.
#[track_caller]
pub(crate) fn ger<T: Scalar>(alpha: T, x: Vct<'_, T>, y: Vct<'_, T>, conj: bool, a: Mat<'_, T>) {
    assert!(x.len() == a.rows() && y.len() == a.cols(), "shape mismatch");
    if a.rows() == 0 || a.cols() == 0 || alpha == T::zero() {
        return;
    }
    // SAFETY: the views vouch for all elements.
    unsafe {
        with_contiguous(x.len(), x.as_ptr(), x.inc() as isize, |xp| {
            for j in 0..a.cols() {
                let f = y.at(j).conj_if(conj);
                // As in the reference, zeros in y leave a column alone.
                if f != T::zero() {
                    axpy(a.rows(), alpha * f, xp, 1, a.col(j).as_ptr(), 1, false);
                }
            }
        })
    }
}

/// Four columns `A[.., j..j + 4]` below the diagonal block:
/// `y += A * tx` and `out = A^H * x` in a single pass.
struct HemvColumns<T> {
    m: usize,
    a: *const T,
    lda: isize,
    tx: [T; FUSE],
    x: *const T,
    y: *mut T,
}

impl<T: Scalar> Kernel<T::Real> for HemvColumns<T> {
    type Out = [T; FUSE];

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> [T; FUSE] {
        #[inline(always)]
        unsafe fn go<S: Simd, T: Scalar<Real = S::E>>(
            len: usize,
            a: *const T,
            lda: isize,
            tx: &[T; FUSE],
            x: *const S::E,
            y: *mut S::E,
            out: &mut [T; FUSE],
        ) {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                let mut k = [(S::zero(), S::zero()); FUSE];
                let mut col = [a as *const S::E; FUSE];
                for c in 0..FUSE {
                    k[c] = factors::<S, T>(tx[c], false);
                    col[c] = a.offset(c as isize * lda) as *const S::E;
                }
                let mut par = [S::zero(); FUSE];
                let mut cross = [S::zero(); FUSE];
                let mut i = 0;
                while len - i >= S::N {
                    let mut acc = S::load(y.add(i));
                    let xv = S::load(x.add(i));
                    let xs = if T::COMPLEX { S::swap_pairs(xv) } else { xv };
                    for c in 0..FUSE {
                        let av = S::load(col[c].add(i));
                        acc = mul_add::<S, T>(k[c], av, acc);
                        par[c] = S::mul_add(av, xv, par[c]);
                        if T::COMPLEX {
                            cross[c] = S::mul_add(av, xs, cross[c]);
                        }
                    }
                    S::store(y.add(i), acc);
                    i += S::N;
                }
                if i > 0 {
                    for c in 0..FUSE {
                        out[c] += finish_dot::<S, T>(par[c], cross[c], true);
                    }
                }
                if S::N > T::PARTS && i < len {
                    let a = a.add(i / T::PARTS);
                    go::<S::Half, T>(len - i, a, lda, tx, x.add(i), y.add(i), out);
                }
            }
        }
        let mut out = [T::zero(); FUSE];
        let (x, y) = (self.x as *const S::E, self.y as *mut S::E);
        // SAFETY: forwarded.
        unsafe {
            go::<S, T>(
                self.m * T::PARTS,
                self.a,
                self.lda,
                &self.tx,
                x,
                y,
                &mut out,
            )
        };
        out
    }
}

/// `y = A * x` for a Hermitian (or real symmetric) matrix of which only the lower
/// triangle is referenced; imaginary parts on the diagonal are taken to be zero.
#[track_caller]
pub(crate) fn hemv<T: Scalar>(a: Mat<'_, T>, x: Vct<'_, T>, y: Vct<'_, T>) {
    let n = a.rows();
    assert!(
        a.cols() == n && x.len() == n && y.len() == n,
        "shape mismatch"
    );
    let mut long = Vec::new();
    let mut short = Stack::<T, 64>::new();
    // A contiguous accumulator, copied to `y` at the end.
    let acc: &mut [T] = if n <= 64 {
        short.filled(n, T::zero())
    } else {
        long.resize(n, T::zero());
        &mut long
    };
    let lda = a.ld() as isize;
    // SAFETY: the views vouch for all elements; `acc` holds `n`.
    unsafe {
        with_contiguous(n, x.as_ptr(), x.inc() as isize, |x| {
            let y = acc.as_mut_ptr();
            let at = |i: usize, j: usize| *a.as_ptr().offset(i as isize + j as isize * lda);
            let mut j = 0;
            while j < n {
                let w = FUSE.min(n - j);
                // The triangle on the diagonal.
                for c in j..j + w {
                    let xc = *x.add(c);
                    *y.add(c) += xc.mul_real(at(c, c).re());
                    for r in c + 1..j + w {
                        let v = at(r, c);
                        *y.add(r) += v * xc;
                        *y.add(c) += v.conj() * *x.add(r);
                    }
                }
                // The rectangle below.
                let (below, m) = (j + w, n - j - w);
                if m > 0 {
                    let block = a.as_ptr().offset(below as isize + j as isize * lda) as *const T;
                    let (xb, yb) = (x.add(below), y.add(below));
                    let tx = [*x.add(j), *x.add(j + 1), *x.add(j + 2), *x.add(j + 3)];
                    let dots = T::Real::dispatch(HemvColumns {
                        m,
                        a: block,
                        lda,
                        tx,
                        x: xb,
                        y: yb,
                    });
                    for c in 0..FUSE {
                        *y.add(j + c) += dots[c];
                    }
                }
                j += w;
            }
        });
    }
    for (i, &v) in acc.iter().enumerate() {
        y.set(i, v);
    }
}

/// `A -= x * y^H + y * x^H` for a Hermitian (or real symmetric) matrix of which
/// only the lower triangle is referenced.
#[track_caller]
pub(crate) fn her2_sub<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>, a: Mat<'_, T>) {
    let n = a.rows();
    assert!(
        a.cols() == n && x.len() == n && y.len() == n,
        "shape mismatch"
    );
    for j in 0..n {
        let m = n - j;
        let col = a.col_at(j, j, m);
        axpy_v(-y.at(j).conj(), x.sub(j, m), col);
        axpy_v(-x.at(j).conj(), y.sub(j, m), col);
        if T::COMPLEX {
            a.set(j, j, T::from_real(a.at(j, j).re()));
        }
    }
}

/// `x = op(A) * x` for a triangular matrix.
#[track_caller]
pub(crate) fn trmv<T: Scalar>(uplo: Uplo, op: Op, diag: Diag, a: Mat<'_, T>, x: Vct<'_, T>) {
    let n = a.rows();
    assert!(a.cols() == n && x.len() == n, "shape mismatch");
    let conj = op == Op::C;
    let own = |j: usize| {
        if diag == Diag::Unit {
            T::one()
        } else {
            a.at(j, j).conj_if(conj)
        }
    };
    match (uplo, op) {
        (Uplo::Upper, Op::N) => {
            for j in 0..n {
                axpy_v(x.at(j), a.col_at(0, j, j), x.sub(0, j));
                x.set(j, x.at(j) * own(j));
            }
        }
        (Uplo::Lower, Op::N) => {
            for j in (0..n).rev() {
                let m = n - j - 1;
                axpy_v(x.at(j), a.col_at(j + 1, j, m), x.sub(j + 1, m));
                x.set(j, x.at(j) * own(j));
            }
        }
        (Uplo::Upper, _) => {
            for j in (0..n).rev() {
                let d = dot_col(a.col_at(0, j, j), x.sub(0, j), conj);
                x.set(j, x.at(j) * own(j) + d);
            }
        }
        (Uplo::Lower, _) => {
            for j in 0..n {
                let m = n - j - 1;
                let d = dot_col(a.col_at(j + 1, j, m), x.sub(j + 1, m), conj);
                x.set(j, x.at(j) * own(j) + d);
            }
        }
    }
}

fn dot_col<T: Scalar>(a: Vct<'_, T>, x: Vct<'_, T>, conj: bool) -> T {
    if conj {
        super::level1::dotc(a, x)
    } else {
        super::level1::dotu(a, x)
    }
}
