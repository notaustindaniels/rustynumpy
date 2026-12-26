//! Matrix-vector operations: `xGERU`, `xGERC`, `xSYMV`/`xHEMV`, `xSYR2`/`xHER2`,
//! `xTRMV`. See [`gemv`](super::gemv) for general matrices.
//!
//! Semantics follow `f2c_blas.c`, the order of the additions is that of OpenBLAS.

use super::gemv::gemv_v;
use super::level1::{axpy_any, axpy_v, is_single};
use super::scratch::with_zeros;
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

/// Runs `f` on a contiguous copy of a strided vector, or on the vector itself.
#[inline]
pub(super) unsafe fn with_contiguous<T: Scalar, R>(
    n: usize,
    x: *const T,
    inc: isize,
    f: impl FnOnce(*const T) -> R,
) -> R {
    if inc == 1 || n <= 1 {
        return f(x);
    }
    with_zeros(n, |copy| {
        for (i, to) in copy.iter_mut().enumerate() {
            // SAFETY: the caller vouches for `n` elements.
            *to = unsafe { *x.offset(i as isize * inc) };
        }
        f(copy.as_ptr())
    })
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
                // Unlike the reference, OpenBLAS does not skip zeros in y.
                let f = alpha * y.at(j).conj_if(conj);
                axpy_any(a.rows(), f, xp, 1, a.col(j).as_ptr(), 1, false);
            }
        })
    }
}

/// `y = alpha * A * x` for a Hermitian (or real symmetric) matrix of which only the lower
/// triangle is referenced; imaginary parts on the diagonal are taken to be zero.
#[track_caller]
pub(crate) fn hemv<T: Scalar>(alpha: T, a: Mat<'_, T>, x: Vct<'_, T>, y: Vct<'_, T>) {
    let n = a.rows();
    assert!(
        a.cols() == n && x.len() == n && y.len() == n,
        "shape mismatch"
    );
    y.fill(T::zero());
    if !T::COMPLEX {
        add_symmetric(alpha, a, x, y);
    } else if is_single::<T::Real>() {
        add_hermitian_blocks(alpha, a, x, y);
    } else {
        add_hermitian_pairs(alpha, a, x, y);
    }
}

/// `y += alpha * A * x` for [`hemv`] with complex numbers in single precision
/// (`zhemv_k.c`).
fn add_hermitian_blocks<T: Scalar>(alpha: T, a: Mat<'_, T>, x: Vct<'_, T>, y: Vct<'_, T>) {
    /// Columns that are handled together (`SYMV_P`).
    const WIDTH: usize = 8;
    let (n, one) = (a.rows(), T::one());
    for start in (0..n).step_by(WIDTH) {
        let w = WIDTH.min(n - start);
        let (near_x, near_y) = (x.sub(start, w), y.sub(start, w));
        // The block on the diagonal becomes a full matrix.
        let part = a.sub(start, start, w, w);
        let mut block = [T::zero(); WIDTH * WIDTH];
        let block = Mat::packed(&mut block[..w * w], w, w);
        for j in 0..w {
            block.set(j, j, T::from_real(part.at(j, j).re()));
            for i in j + 1..w {
                block.set(i, j, part.at(i, j));
                block.set(j, i, part.at(i, j).conj());
            }
        }
        gemv_v(Op::N, alpha, block, near_x, one, near_y);
        let (next, rest) = (start + w, n - start - w);
        let below = a.sub(next, start, rest, w);
        gemv_v(Op::C, alpha, below, x.sub(next, rest), one, near_y);
        gemv_v(Op::N, alpha, below, near_x, one, y.sub(next, rest));
    }
}

/// `y += alpha * A * x` for [`hemv`] with complex numbers in double precision
/// (`zsymv_L_sse2.S`).
fn add_hermitian_pairs<T: Scalar>(alpha: T, a: Mat<'_, T>, x: Vct<'_, T>, y: Vct<'_, T>) {
    let n = a.rows();
    // `sum + k * x`, beginning with the real part of `k`.
    let add =
        |sum: T, k: T, x: T| sum + x.mul_real(k.re()) + T::new(-x.im(), x.re()).mul_real(k.im());
    with_zeros(n, |scaled| {
        for (i, to) in scaled.iter_mut().enumerate() {
            *to = alpha * x.at(i);
        }
        let x = &*scaled;
        for j in (0..n - n % 2).step_by(2) {
            // Both columns stand for rows, too, whose sums are added to `y` at the end.
            let below = a.at(j + 1, j);
            let mut sum0 = add(x[j].mul_real(a.at(j, j).re()), below.conj(), x[j + 1]);
            let mut sum1 = add(T::zero(), below, x[j]);
            sum1 += x[j + 1].mul_real(a.at(j + 1, j + 1).re());
            // Rows are handled in pairs, the second one of which begins with the other column.
            for i in j + 2..n {
                let (k0, k1) = (a.at(i, j), a.at(i, j + 1));
                let sum = if i % 2 == 0 {
                    add(add(y.at(i), k0, x[j]), k1, x[j + 1])
                } else {
                    add(add(y.at(i), k1, x[j + 1]), k0, x[j])
                };
                y.set(i, sum);
                sum0 = add(sum0, k0.conj(), x[i]);
                // The sum for the second column takes the rows of a pair the other way round.
                let other = (i ^ 1).min(n - 1);
                sum1 = add(sum1, a.at(other, j + 1).conj(), x[other]);
            }
            y.set(j, y.at(j) + sum0);
            y.set(j + 1, y.at(j + 1) + sum1);
        }
        if n % 2 == 1 {
            let i = n - 1;
            y.set(i, y.at(i) + x[i].mul_real(a.at(i, i).re()));
        }
    })
}

/// `y += alpha * A * x` for [`hemv`] with real numbers (`[sd]symv_L.c`).
fn add_symmetric<T: Scalar>(alpha: T, a: Mat<'_, T>, x: Vct<'_, T>, y: Vct<'_, T>) {
    let n = a.rows();
    let mut j = 0;
    while j < n {
        // Every column stands for a row, too. The products with it are added in `dots`.
        let w = if n - j >= 4 { 4 } else { 1 };
        let (mut factors, mut dots) = ([T::zero(); 4], [T::zero(); 4]);
        for c in 0..w {
            factors[c] = alpha * x.at(j + c);
            y.set(j + c, y.at(j + c) + factors[c] * a.at(j + c, j + c));
        }
        let add = |i: usize, c: usize, dots: &mut [T; 4]| {
            let element = a.at(i, j + c);
            y.set(i, y.at(i) + factors[c] * element);
            dots[c] += element * x.at(i);
        };
        for c in 0..w {
            for i in j + c + 1..j + w {
                add(i, c, &mut dots);
            }
        }
        let mut done = j + w;
        if n - j > 12 {
            let rows = n - n % 4 - done;
            let (x, y) = (x.sub(done, rows), y.sub(done, rows));
            assert!(x.inc() == 1 && y.inc() == 1, "vectors must be contiguous");
            // SAFETY: the views vouch for the elements.
            let sums = unsafe {
                T::Real::dispatch_256(SymmetricColumns {
                    a: a.sub(done, j, rows, 4),
                    factors,
                    x: x.as_ptr(),
                    y: y.as_ptr(),
                })
            };
            for c in 0..4 {
                dots[c] += sums[c];
            }
            done += rows;
        }
        for i in done..n {
            for c in 0..w {
                add(i, c, &mut dots);
            }
        }
        for c in 0..w {
            y.set(j + c, y.at(j + c) + alpha * dots[c]);
        }
        j += w;
    }
}

/// `y += A * factors` for four columns of real numbers whose length is a multiple of 4.
/// Returns `A^T * x`.
struct SymmetricColumns<'a, T> {
    a: Mat<'a, T>,
    factors: [T; 4],
    x: *const T,
    y: *mut T,
}

impl<T: Scalar> Kernel<T::Real> for SymmetricColumns<'_, T> {
    type Out = [T; 4];

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> [T; 4] {
        // SAFETY: the caller vouches for the operands. Vectors have four elements at most.
        unsafe {
            if S::N > 4 {
                return self.run::<S::Half>();
            }
            let (x, y) = (self.x as *const S::E, self.y as *mut S::E);
            let columns = [0, 1, 2, 3].map(|c| self.a.col(c).as_ptr() as *const S::E);
            let factors = self.factors.map(|f| S::splat(f.re()));
            let mut sums = [S::zero(); 4];
            for i in (0..self.a.rows()).step_by(S::N) {
                let (x, mut sum) = (S::load(x.add(i)), S::load(y.add(i)));
                for c in 0..4 {
                    let column = S::load(columns[c].add(i));
                    sum = S::mul_add(factors[c], column, sum);
                    sums[c] = S::mul_add(x, column, sums[c]);
                }
                S::store(y.add(i), sum);
            }
            sums.map(|sum| T::from_real(S::sum(sum)))
        }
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
        // Unlike the reference, OpenBLAS begins with the products with `y`.
        axpy_v(-x.at(j).conj(), y.sub(j, m), col);
        axpy_v(-y.at(j).conj(), x.sub(j, m), col);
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
