//! LU and Cholesky factorisations, solvers and inverses
//! (`f2c_{s,d,c,z}_lapack.c`: `?getf2`, `?getrf`, `?getrs`, `?gesv`, `?potf2`,
//! `?potrf`, `?potrs`, `?potri`, `?trti2`, `?trtri`, `?lauu2`, `?lauum`; from LAPACK
//! itself `?trtrs`).
//!
//! The factorisations split the matrix into halves instead of blocks of a fixed
//! size, which leaves more of the work to `gemm`. In exact arithmetic the results
//! are the same. The smallest parts are done column by column, with the rounding errors
//! of OpenBLAS. QR and LQ factorisations are in [`super::householder`].

use rustynumpy_math::blas::{BlasScalar, Diag, Mat, Side, Trans, Uplo, Vector};

use super::util::{Direct, lacpy, laswp, space};

mod small;

/// Columns that [`getrf`] eliminates one by one. At least 10, up to which the results are
/// those of OpenBLAS (see [`small`]).
const LU_LEAF: usize = 16;
/// Order up to which [`potrf`] works column by column, as OpenBLAS does.
const CHOLESKY_LEAF: usize = 32;
/// Order of the triangles that the other routines treat without splitting.
const LEAF: usize = 16;

/// Size of the first half of `n > leaf` rows or columns.
fn half(n: usize, leaf: usize) -> usize {
    (n / 2).next_multiple_of(leaf).min(n - 1)
}

/// LU factorisation with partial pivoting of an `m` by `n` matrix:
/// `a = P * L * U`. `a` receives `U` and, below the diagonal, `L` without its unit
/// diagonal; `ipiv`, whose length is `k = min(m, n)`, the rows that were
/// exchanged: row `i` with row `ipiv[i] >= i`, for `i` from `0` to `k - 1`.
///
/// Returns 0, or `i` if the `i`th pivot is the first one that is zero, counted
/// from 1. The factorisation is complete then, too, but `U` is singular.
///
/// The pivot is the first element with the largest `|re| + |im|`, where a NaN only
/// counts if it is the first element.
///
/// As in OpenBLAS, and unlike the reference implementation, nothing is divided by a
/// pivot that is NaN or smaller than the smallest normal number, and the rows are
/// not exchanged to the left of it, although `ipiv` says so. The factors are wrong then,
/// and a matrix with a NaN may be called singular:
/// `numpy.linalg.inv([[nan, 1], [1, 1]])` raises an error.
pub unsafe fn getrf<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize]) -> usize {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    assert_eq!(ipiv.len(), k, "getrf: length of ipiv");
    if k == 0 {
        return 0;
    }
    let (left, right) = a.split_cols(k);
    let info = lu(left, ipiv);
    if n > k {
        laswp(right, 0, ipiv, Direct::Forward);
        right.trsm(Side::Left, Uplo::Lower, Trans::No, Diag::Unit, T::ONE, left);
    }
    info
}

/// [`getrf`] column by column.
pub unsafe fn getf2<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize]) -> usize {
    assert_eq!(ipiv.len(), a.rows().min(a.cols()), "getf2: length of ipiv");
    with_contiguous_columns(a, |a| small::lu(a, ipiv))
}

/// Call `f` with `a` or, if its columns are not contiguous, with a copy that then
/// replaces `a`.
unsafe fn with_contiguous_columns<T: BlasScalar, R>(a: Mat<T>, f: impl FnOnce(Mat<T>) -> R) -> R {
    if a.rs() == 1 || a.is_empty() {
        return f(a);
    }
    let mut copy = Vec::new();
    let copy = Mat::col_major(space(&mut copy, a.rows() * a.cols()), a.rows(), a.cols(), a.rows());
    copy.copy_from(a);
    let result = f(copy);
    a.copy_from(copy);
    result
}

/// Vectors up to this length are not worth a call of BLAS.
const SHORT: usize = 24;

#[inline]
unsafe fn scale<T: BlasScalar>(x: Vector<T>, by: T) {
    if x.len() > SHORT {
        return x.scal(by);
    }
    for i in 0..x.len() {
        x.set(i, x.at(i) * by);
    }
}

/// [`getrf`] for `m >= n`.
unsafe fn lu<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize]) -> usize {
    let n = a.cols();
    if n <= LU_LEAF {
        return getf2(a, ipiv);
    }
    let n1 = half(n, LU_LEAF);
    let (left, right) = a.split_cols(n1);
    let (ipiv1, ipiv2) = ipiv.split_at_mut(n1);
    let info1 = lu(left, ipiv1);
    laswp(right, 0, ipiv1, Direct::Forward);
    let (a11, a21) = left.split_rows(n1);
    let (a12, a22) = right.split_rows(n1);
    a12.trsm(Side::Left, Uplo::Lower, Trans::No, Diag::Unit, T::ONE, a11);
    a22.gemm(-T::ONE, a21, a12, T::ONE);
    let info2 = lu(a22, ipiv2);
    laswp(a21, 0, ipiv2, Direct::Forward);
    for p in ipiv2 {
        *p += n1;
    }
    match (info1, info2) {
        (0, 0) => 0,
        (0, i) => n1 + i,
        (i, _) => i,
    }
}

/// Solve `op(A) * X = B` with the factorisation of [`getrf`]. `b` is overwritten
/// with `X`. A zero pivot gives inf and NaN.
pub unsafe fn getrs<T: BlasScalar>(trans: Trans, lu: Mat<T>, ipiv: &[usize], b: Mat<T>) {
    let n = lu.order();
    assert!(ipiv.len() == n && b.rows() == n, "getrs: sizes do not fit together");
    let one = T::ONE;
    if trans.is_transposed() {
        b.trsm(Side::Left, Uplo::Upper, trans, Diag::NonUnit, one, lu);
        b.trsm(Side::Left, Uplo::Lower, trans, Diag::Unit, one, lu);
        laswp(b, 0, ipiv, Direct::Backward);
    } else {
        laswp(b, 0, ipiv, Direct::Forward);
        b.trsm(Side::Left, Uplo::Lower, trans, Diag::Unit, one, lu);
        b.trsm(Side::Left, Uplo::Upper, trans, Diag::NonUnit, one, lu);
    }
}

/// Solve `A * X = B`. `a` and `ipiv` receive the factorisation of [`getrf`], whose
/// `info` is returned, and `b`, unless that is not zero, the solution.
pub unsafe fn gesv<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize], b: Mat<T>) -> usize {
    assert!(a.order() == b.rows(), "gesv: sizes do not fit together");
    let info = getrf(a, ipiv);
    if info == 0 {
        getrs(Trans::No, a, ipiv, b);
    }
    info
}

/// A triangular matrix as a lower one: the lower triangle of the transposed
/// view.
///
/// If `U` is the upper triangle of `a`, the lower one of `a.t()` is
/// `U^T = conj(U^H)`. A Hermitian matrix is `conj` of its transpose, and so all
/// Hermitian algorithms do the same operations on both, up to conjugation.
fn as_lower<T: Copy>(uplo: Uplo, a: Mat<T>) -> Mat<T> {
    if uplo == Uplo::Lower { a } else { a.t() }
}

/// Cholesky factorisation of a Hermitian positive definite matrix of which the
/// triangle `uplo` is stored: `A = L * L^H` or `A = U^H * U`. The factor replaces
/// the triangle; the other one is neither read nor written. The imaginary parts
/// of the diagonal are taken as zero.
///
/// Returns 0, or the order `i` of the first leading minor that is not positive
/// definite. The factorisation stops there.
///
/// As in OpenBLAS, and unlike the reference implementation, a NaN is no error: it
/// spreads.
pub unsafe fn potrf<T: BlasScalar>(uplo: Uplo, a: Mat<T>) -> usize {
    cholesky(as_lower(uplo, a))
}

/// [`potrf`] column by column.
pub unsafe fn potf2<T: BlasScalar>(uplo: Uplo, a: Mat<T>) -> usize {
    cholesky_by_columns(as_lower(uplo, a), &mut vec![T::ZERO; a.order()])
}

unsafe fn cholesky<T: BlasScalar>(a: Mat<T>) -> usize {
    let n = a.order();
    if n <= CHOLESKY_LEAF {
        return cholesky_by_columns(a, &mut [T::ZERO; CHOLESKY_LEAF]);
    }
    let n1 = half(n, CHOLESKY_LEAF);
    let (a11, a21, a22) = (a.sub(0, 0, n1, n1), a.sub(n1, 0, n - n1, n1), a.from(n1, n1));
    let info = cholesky(a11);
    if info != 0 {
        return info;
    }
    a21.trsm(Side::Right, Uplo::Lower, Trans::ConjTrans, Diag::NonUnit, T::ONE, a11);
    a22.herk(Uplo::Lower, Trans::No, -T::Real::ONE, a21, T::Real::ONE);
    let info = cholesky(a22);
    if info == 0 { 0 } else { n1 + info }
}

/// `space` holds at least one row.
unsafe fn cholesky_by_columns<T: BlasScalar>(a: Mat<T>, space: &mut [T]) -> usize {
    if a.rs() == 1 || a.is_empty() {
        return small::cholesky(a, space);
    }
    let n = a.order();
    let mut copy = vec![T::ZERO; n * n];
    let copy = Mat::from_slice(&mut copy, n, n, n);
    lacpy(Some(Uplo::Lower), a, copy);
    let info = small::cholesky(copy, space);
    lacpy(Some(Uplo::Lower), copy, a);
    info
}

/// Solve `A * X = B` with the factor of [`potrf`]. `b` is overwritten with `X`.
pub unsafe fn potrs<T: BlasScalar>(uplo: Uplo, factor: Mat<T>, b: Mat<T>) {
    assert!(factor.order() == b.rows(), "potrs: sizes do not fit together");
    let (first, second) = match uplo {
        Uplo::Lower => (Trans::No, Trans::ConjTrans),
        Uplo::Upper => (Trans::ConjTrans, Trans::No),
    };
    b.trsm(Side::Left, uplo, first, Diag::NonUnit, T::ONE, factor);
    b.trsm(Side::Left, uplo, second, Diag::NonUnit, T::ONE, factor);
}

/// Overwrite the factor of [`potrf`] with the same triangle of the inverse of `A`.
///
/// Returns 0, or `i` if the `i`th diagonal element of the factor is zero, which
/// leaves it unchanged.
pub unsafe fn potri<T: BlasScalar>(uplo: Uplo, a: Mat<T>) -> usize {
    let info = trtri(uplo, Diag::NonUnit, a);
    if info == 0 {
        lauum(uplo, a);
    }
    info
}

/// Overwrite a triangular matrix with its inverse. The other triangle and, for
/// `Diag::Unit`, the diagonal are neither read nor written.
///
/// Returns 0, or `i` if the `i`th diagonal element is the first that is zero,
/// which leaves the matrix unchanged.
pub unsafe fn trtri<T: BlasScalar>(uplo: Uplo, diag: Diag, a: Mat<T>) -> usize {
    a.order();
    let info = if diag == Diag::NonUnit { first_zero(a.diag()) } else { 0 };
    if info == 0 {
        // The inverse of the transpose is the transpose of the inverse.
        invert_lower(diag, as_lower(uplo, a));
    }
    info
}

/// 1-based position of the first zero, or 0.
unsafe fn first_zero<T: BlasScalar>(x: Vector<T>) -> usize {
    (0..x.len()).find(|&i| x.at(i) == T::ZERO).map_or(0, |i| i + 1)
}

unsafe fn invert_lower<T: BlasScalar>(diag: Diag, a: Mat<T>) {
    let n = a.order();
    if n > LEAF {
        let n1 = half(n, LEAF);
        let (a11, a21, a22) = (a.sub(0, 0, n1, n1), a.sub(n1, 0, n - n1, n1), a.from(n1, n1));
        a21.trsm(Side::Right, Uplo::Lower, Trans::No, diag, -T::ONE, a11);
        a21.trsm(Side::Left, Uplo::Lower, Trans::No, diag, T::ONE, a22);
        invert_lower(diag, a11);
        invert_lower(diag, a22);
        return;
    }
    for j in (0..n).rev() {
        let mut d = -T::ONE;
        if diag == Diag::NonUnit {
            let v = a.at(j, j).recip();
            a.set(j, j, v);
            d = -v;
        }
        // Column j of the inverse is -inverse(A[j+1.., j+1..]) * A[j+1.., j] / A[j, j].
        let below = a.col(j).from(j + 1);
        below.trmv(Uplo::Lower, Trans::No, diag, a.from(j + 1, j + 1));
        scale(below, d);
    }
}

/// Overwrite the triangular factor with the same triangle of `L^H * L`
/// (`Uplo::Lower`) or `U * U^H`. The imaginary parts of the diagonal are taken as
/// zero.
pub unsafe fn lauum<T: BlasScalar>(uplo: Uplo, a: Mat<T>) {
    multiply_by_adjoint(as_lower(uplo, a))
}

/// The lower triangle of `L^H * L`.
unsafe fn multiply_by_adjoint<T: BlasScalar>(a: Mat<T>) {
    let n = a.order();
    let (one, adjoint) = (T::ONE, Trans::ConjTrans);
    if n > LEAF {
        let n1 = half(n, LEAF);
        let (a11, a21, a22) = (a.sub(0, 0, n1, n1), a.sub(n1, 0, n - n1, n1), a.from(n1, n1));
        multiply_by_adjoint(a11);
        a11.herk(Uplo::Lower, adjoint, T::Real::ONE, a21, T::Real::ONE);
        a21.trmm(Side::Left, Uplo::Lower, adjoint, Diag::NonUnit, one, a22);
        multiply_by_adjoint(a22);
        return;
    }
    for i in 0..n {
        // Row i of the result needs the rows from i on, which are still those of L.
        let d = a.at(i, i).real();
        let below = a.col(i).from(i + 1);
        for j in 0..i {
            let left = a.at(i, j).scale(d);
            a.set(i, j, left + below.dotc(a.col(j).from(i + 1)));
        }
        a.set(i, i, T::from_real(d * d + below.dotc(below).real()));
    }
}

/// Solve `op(A) * X = B` for a triangular `A`. `b` is overwritten with `X`.
///
/// Returns 0, or `i` if the `i`th diagonal element of `A` is the first that is
/// zero, which leaves `b` unchanged.
pub unsafe fn trtrs<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    a: Mat<T>,
    b: Mat<T>,
) -> usize {
    assert!(a.order() == b.rows(), "trtrs: sizes do not fit together");
    let info = if diag == Diag::NonUnit { first_zero(a.diag()) } else { 0 };
    if info == 0 {
        b.trsm(Side::Left, uplo, trans, diag, T::ONE, a);
    }
    info
}
