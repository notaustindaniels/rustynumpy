//! Decompositions, eigenvalues and singular values.

use super::{Types, call, cast, check_finite, check_matrices, check_square, one, several};
use crate::args::{Ellipsis, NewAxis, Slice, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, calls};
use rustynumpy_core as engine;

const NOT_CONVERGED: &str = "Eigenvalues did not converge";

/// Which half of a symmetric or Hermitian matrix a function reads. The elements of the other one
/// do not matter.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[doc(alias = "UPLO")]
#[doc(alias = "upper")]
pub enum Triangle {
    /// `UPLO="L"`, `upper=False`: the diagonal and what is below.
    #[default]
    Lower,
    /// `UPLO="U"`, `upper=True`: the diagonal and what is above.
    Upper,
}

/// The default of all functions.
impl From<()> for Triangle {
    fn from((): ()) -> Triangle {
        Triangle::Lower
    }
}

impl Triangle {
    fn choose(self, lower: &'static str, upper: &'static str) -> &'static str {
        match self {
            Triangle::Lower => lower,
            Triangle::Upper => upper,
        }
    }
}

/// `np.linalg.cholesky(a, upper)`: the lower triangular matrix `l` with `l @ l.conj().T == a`, or
/// the upper triangular `u` with `u.conj().T @ u == a`.
///
/// ```
/// # use rustynumpy as np;
/// use np::linalg::Triangle;
/// let a = np::array([[4.0, 2.0], [2.0, 10.0]]);
/// assert_eq!(np::linalg::cholesky(&a, ())?, [[2.0, 0.0], [1.0, 3.0]]);
/// assert_eq!(np::linalg::cholesky(&a, Triangle::Upper)?, [[2.0, 1.0], [0.0, 3.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Only this triangle of `a` is read; whether the matrix is symmetric is not checked.
///
/// # Errors
/// If the matrix is not positive definite or not square.
#[track_caller]
pub fn cholesky(a: impl ArrayLike, triangle: impl Into<Triangle>) -> Result<Array> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let factor = call(
        triangle.into().choose("cholesky_lo", "cholesky_up"),
        &[&a],
        types.choose("d->d", "D->D"),
        "Matrix is not positive definite",
    )?;
    Ok(cast(one(factor), &types.result())?)
}

/// What [`np::linalg::qr`](qr) computes. The matrix has the shape `(m, n)`, and `k = min(m, n)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum QrMode {
    /// `"reduced"`: `q` has the shape `(m, k)`, and `r` `(k, n)`.
    #[default]
    Reduced,
    /// `"complete"`: `q` has the shape `(m, m)`, and `r` `(m, n)`.
    Complete,
    /// `"raw"`: what LAPACK calculates, instead of `q` and `r`: `h` with the shape `(n, m)`, which
    /// has `r` and the vectors of the reflections, and `tau` with the factors of these.
    Raw,
}

/// The default of [`np::linalg::qr`](qr).
impl From<()> for QrMode {
    fn from((): ()) -> QrMode {
        QrMode::Reduced
    }
}

/// `np.linalg.qr(a, mode)`: the matrices `q`, whose columns are orthonormal, and `r`, which is upper
/// triangular, with `q @ r == a`.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[3.0, 1.0], [4.0, 2.0], [0.0, 5.0]]);
/// let (q, r) = np::linalg::qr(&a, ())?;
/// assert!(np::allclose(q.matmul(&r), &a, ())?);
/// assert!(np::allclose(q.t().matmul(&q), np::eye(2, ())?, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`qr_r`] only calculates `r`.
///
/// # Errors
/// If the array has fewer than two dimensions.
#[track_caller]
pub fn qr(a: impl ArrayLike, mode: impl Into<QrMode>) -> Result<(Array, Array)> {
    let Reflections {
        factors,
        scalars,
        types,
    } = reflections(&a.asarray())?;
    let (m, n) = check_matrices(&factors)?;
    let mode = mode.into();
    if mode == QrMode::Raw {
        let factors = cast(factors.mt()?.into_owned(), &types.result())?;
        return Ok((factors, cast(scalars, &types.result())?));
    }
    let (name, size) = match mode {
        QrMode::Complete if m > n => ("qr_complete", m),
        _ => ("qr_reduced", m.min(n)),
    };
    let types_of_loop = types.choose("dd->d", "DD->D");
    let q = call(name, &[&factors, &scalars], types_of_loop, QR_FAILED)?;
    let r = upper_rows(&factors, size)?;
    Ok((cast(one(q), &types.result())?, cast(r, &types.result())?))
}

/// `np.linalg.qr(a, mode="r")`: only the matrix `r` of the [QR decomposition](qr).
///
/// ```
/// # use rustynumpy as np;
/// let r = np::linalg::qr_r([[3.0, 1.0], [4.0, 2.0], [0.0, 5.0]])?;
/// assert_eq!(r.shape(), [2, 2]);
/// assert_eq!(r.at::<f64>((1, 0))?, 0.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has fewer than two dimensions.
#[track_caller]
pub fn qr_r(a: impl ArrayLike) -> Result<Array> {
    let Reflections { factors, types, .. } = reflections(&a.asarray())?;
    let (m, n) = check_matrices(&factors)?;
    Ok(cast(upper_rows(&factors, m.min(n))?, &types.result())?)
}

const QR_FAILED: &str = "Incorrect argument found while performing QR factorization";

/// What LAPACK makes of a matrix.
struct Reflections {
    /// `r`, and the vectors below the diagonal.
    factors: Array,
    scalars: Array,
    types: Types,
}

fn reflections(a: &ArrayView<'_>) -> engine::Result<Reflections> {
    check_matrices(a)?;
    let types = Types::of(&[a])?;
    let (factors, scalars) = calls::qr_raw(a, types.is_complex)?;
    Ok(Reflections {
        factors,
        scalars,
        types,
    })
}

/// `np.triu(factors[..., :size, :])`
fn upper_rows(factors: &ArrayView<'_>, size: usize) -> engine::Result<Array> {
    Ok(crate::triu(factors.get((Ellipsis, ..size, ..))?, ())?)
}

/// `np.linalg.eig(a)`: the eigenvalues of a square matrix, and the eigenvectors, which are the
/// columns of the second array: `a @ v[:, i] == w[i] * v[:, i]`.
///
/// ```
/// # use rustynumpy as np;
/// // This turns vectors by 90 degrees.
/// let a = np::array([[0.0, -1.0], [1.0, 0.0]]);
/// let (w, v) = np::linalg::eig(&a)?;
/// assert_eq!(w.imag()?, [1.0, -1.0]);
/// assert!(np::allclose(a.matmul(&v), &v * &w, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Both arrays are always complex. The eigenvalues are in no particular order. For symmetric and
/// Hermitian matrices, there is [`eigh`].
///
/// # Errors
/// If the matrix is not square, has elements that are infinite or NaN, or the calculation does not
/// converge.
#[track_caller]
pub fn eig(a: impl ArrayLike) -> Result<(Array, Array)> {
    let a = a.asarray();
    check_square(&a)?;
    check_finite(&a)?;
    let types = Types::of(&[&a])?;
    let results = call("eig", &[&a], types.choose("d->DD", "D->DD"), NOT_CONVERGED)?;
    let [values, vectors] = several(results);
    let dtype = types.complex();
    Ok((cast(values, &dtype)?, cast(vectors, &dtype)?))
}

/// `np.linalg.eigvals(a)`: only the eigenvalues, see [`eig`].
///
/// ```
/// # use rustynumpy as np;
/// let w = np::linalg::eigvals([[2.0, 0.0], [1.0, 3.0]])?;
/// assert_eq!(np::sort(w.real()?, ())?, [2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the matrix is not square, has elements that are infinite or NaN, or the calculation does not
/// converge.
#[track_caller]
pub fn eigvals(a: impl ArrayLike) -> Result<Array> {
    let a = a.asarray();
    check_square(&a)?;
    check_finite(&a)?;
    let types = Types::of(&[&a])?;
    let values = call(
        "eigvals",
        &[&a],
        types.choose("d->D", "D->D"),
        NOT_CONVERGED,
    )?;
    Ok(cast(one(values), &types.complex())?)
}

/// `np.linalg.eigh(a, UPLO)`: the eigenvalues and eigenvectors of a symmetric matrix, or of a
/// Hermitian one if it is complex. The eigenvalues are real and in ascending order, and the
/// eigenvectors, which are the columns of the second array, are orthonormal.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[2.0, 1.0], [1.0, 2.0]]);
/// let (w, v) = np::linalg::eigh(&a, ())?;
/// assert!(np::allclose(&w, [1.0, 3.0], ())?);
/// assert!(np::allclose((&v * &w).matmul(&v.t()), &a, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Only one [`Triangle`] of the matrix is read, the lower one by default; whether the matrix is
/// symmetric is not checked.
///
/// # Errors
/// If the matrix is not square, or the calculation does not converge.
#[track_caller]
pub fn eigh(a: impl ArrayLike, triangle: impl Into<Triangle>) -> Result<(Array, Array)> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let name = triangle.into().choose("eigh_lo", "eigh_up");
    let results = call(name, &[&a], types.choose("d->dd", "D->dD"), NOT_CONVERGED)?;
    let [values, vectors] = several(results);
    Ok((
        cast(values, &types.real())?,
        cast(vectors, &types.result())?,
    ))
}

/// `np.linalg.eigvalsh(a, UPLO)`: only the eigenvalues of a symmetric or Hermitian matrix, in
/// ascending order, see [`eigh`].
///
/// ```
/// # use rustynumpy as np;
/// let w = np::linalg::eigvalsh([[2.0, 1.0], [1.0, 2.0]], ())?;
/// assert!(np::allclose(w, [1.0, 3.0], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the matrix is not square, or the calculation does not converge.
#[track_caller]
pub fn eigvalsh(a: impl ArrayLike, triangle: impl Into<Triangle>) -> Result<Array> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let name = triangle.into().choose("eigvalsh_lo", "eigvalsh_up");
    let values = call(name, &[&a], types.choose("d->d", "D->d"), NOT_CONVERGED)?;
    Ok(cast(one(values), &types.real())?)
}

options! {
    /// Options of [`np::linalg::svd`](crate::linalg::svd). `full_matrices` can also be given
    /// directly, as a `bool`.
    Svd from value(full_matrices: bool) {
        /// `full_matrices=`: whether `u` and `vh` are square, which is the default. Otherwise, they
        /// only have as many columns and rows as there are singular values.
        full_matrices: value(bool) = true;
        /// `hermitian=`: whether the matrix is symmetric, or Hermitian if it is complex, which takes
        /// less time.
        hermitian: flag;
    }
}

/// What [`np::linalg::svd`](svd) returns: `a == (u * s) @ vh`, if `u` and `vh` are not
/// [`full_matrices`](Svd::full_matrices).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SvdResult {
    /// The left singular vectors, which are the columns.
    pub u: Array,
    /// The singular values, starting with the largest one.
    pub s: Array,
    /// The right singular vectors, which are the rows. They are complex conjugates.
    pub vh: Array,
}

/// `np.linalg.svd(a, full_matrices, hermitian)`: the singular value decomposition.
///
/// ```
/// # use rustynumpy as np;
/// use np::linalg::SvdResult;
/// let a = np::array([[3.0, 0.0], [0.0, 5.0], [0.0, 0.0]]);
/// let SvdResult { u, s, vh, .. } = np::linalg::svd(&a, false)?;
/// assert!(np::allclose(&s, [5.0, 3.0], ())?);
/// assert!(np::allclose((u * s).matmul(&vh), &a, ())?);
///
/// let full = np::linalg::svd(&a, ())?;
/// assert_eq!(full.u.shape(), [3, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// What NumPy does for `compute_uv=False`, is [`svdvals`] here.
///
/// # Errors
/// If the array has fewer than two dimensions, or the calculation does not converge.
#[track_caller]
pub fn svd(a: impl ArrayLike, options: impl Into<Svd>) -> Result<SvdResult> {
    let (a, options) = (a.asarray(), options.into());
    if options.hermitian {
        return Ok(hermitian_svd(&a)?);
    }
    check_matrices(&a)?;
    let types = Types::of(&[&a])?;
    let name = if options.full_matrices {
        "svd_f"
    } else {
        "svd_s"
    };
    let results = call(name, &[&a], types.choose("d->ddd", "D->DdD"), SVD_FAILED)?;
    let [u, s, vh] = several(results);
    Ok(SvdResult {
        u: cast(u, &types.result())?,
        s: cast(s, &types.real())?,
        vh: cast(vh, &types.result())?,
    })
}

const SVD_FAILED: &str = "SVD did not converge";

/// Finds the decomposition with the eigenvalues, which may be negative and are in another order.
fn hermitian_svd(a: &ArrayView<'_>) -> engine::Result<SvdResult> {
    let (values, vectors) = eigh(a, ())?;
    let signs = crate::copysign(1.0, &values)?;
    let s = crate::absolute(values)?;
    let order = crate::argsort(&s, ())?;
    let order = order.get((Ellipsis, Slice::from(..).step(-1)))?;
    let signs = crate::take_along_axis(signs, &order, -1)?;
    let s = crate::take_along_axis(s, &order, -1)?;
    let u = crate::take_along_axis(vectors, order.get((Ellipsis, NewAxis, ..))?, -1)?;
    let v = &u * signs.get((Ellipsis, NewAxis, ..))?;
    let vh = crate::conjugate(v.mt()?)?;
    Ok(SvdResult { u, s, vh })
}

/// `np.linalg.svdvals(x)`: only the singular values, starting with the largest one, see [`svd`].
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::linalg::svdvals([[3.0, 0.0], [0.0, 5.0]])?, [5.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For a symmetric or Hermitian matrix, the absolute values of [`eigvalsh`] are the same, and take
/// less time.
///
/// # Errors
/// If the array has fewer than two dimensions, or the calculation does not converge.
#[track_caller]
pub fn svdvals(x: impl ArrayLike) -> Result<Array> {
    let x = x.asarray();
    check_matrices(&x)?;
    let types = Types::of(&[&x])?;
    let s = call("svd", &[&x], types.choose("d->d", "D->d"), SVD_FAILED)?;
    Ok(cast(one(s), &types.real())?)
}
