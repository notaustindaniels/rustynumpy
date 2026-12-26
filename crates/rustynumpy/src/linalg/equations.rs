//! Linear equations, inverse matrices, and powers.

use super::{
    Svd, SvdResult, Types, are_empty, call, cast, check_matrices, check_matrix, check_square,
    linalg_error, one, several, svd,
};
use crate::args::{
    Call, Ellipsis, Integer, IntoAxes, IntoFloat, IntoInteger, NewAxis, distinct_axes,
    options::options,
};
use crate::error::Result;
use crate::ufunc::DIVIDE;
use crate::{Array, ArrayLike, ArrayView, calls, dims_of};
use rustynumpy_core::Error;

const SINGULAR: &str = "Singular matrix";

/// `np.linalg.solve(a, b)`: finds `x` with `a @ x == b`. `b` is a vector, or a matrix with several of
/// them as columns.
///
/// ```
/// # use rustynumpy as np;
/// // x + 2y = 5 and 3x + 4y = 11
/// let x = np::linalg::solve([[1, 2], [3, 4]], [5, 11])?;
/// assert!(np::allclose(x, [1, 2], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Only an array with a single dimension counts as a vector. For a stack of matrices with a vector
/// for each, `b` needs the shape `(k, n, 1)`.
///
/// # Errors
/// If the matrix is singular or not square, or the shapes do not fit together.
#[track_caller]
pub fn solve(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    let (a, b) = (a.asarray(), b.asarray());
    check_square(&a)?;
    let types = Types::of(&[&a, &b])?;
    let name = if b.ndim() == 1 { "solve1" } else { "solve" };
    let x = call(name, &[&a, &b], types.choose("dd->d", "DD->D"), SINGULAR)?;
    Ok(cast(one(x), &types.result())?)
}

/// `np.linalg.tensorsolve(a, b, axes)`: finds `x` with `np::tensordot(a, x, x.ndim()) == b`.
///
/// The first axes of `a` are those of `b`, the others those of `x`. `axes` are the axes of `a` to move
/// to the end first, if there are any.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::eye(12, ())?;
/// let a = a.reshape((3, 4, 2, 6))?;
/// let x = np::linalg::tensorsolve(&a, np::ones((3, 4), ())?, ())?;
/// assert_eq!(x, np::ones((2, 6), ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the equations have no unique solution, or their number is not that of the unknowns.
#[track_caller]
pub fn tensorsolve(a: impl ArrayLike, b: impl ArrayLike, axes: impl IntoAxes) -> Result<Array> {
    let (mut a, b, axes) = (a.asarray(), b.asarray(), axes.into_axes());
    if let Some(axes) = axes.list() {
        let last = distinct_axes(axes, a.ndim(), None)?;
        let others = (0..a.ndim()).filter(|axis| !last.contains(axis));
        let order: Vec<usize> = others.chain(last.iter().copied()).collect();
        a = a.transpose(order)?;
    }
    let shape = a.shape()[b.ndim().min(a.ndim())..].to_vec();
    let unknowns: usize = shape.iter().product();
    if a.size() != unknowns.pow(2) {
        return Err(linalg_error(
            "Input arrays must satisfy the requirement \
             prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])",
        ))?;
    }
    let x = solve(a.reshape((unknowns, unknowns))?, b.ravel()?)?;
    Ok(x.reshape(shape)?.into_owned())
}

/// `np.linalg.inv(a)`: the inverse of a matrix.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 2.0], [3.0, 4.0]]);
/// let inverse = np::linalg::inv(&a)?;
/// assert!(np::allclose(a.matmul(&inverse), np::eye(2, ())?, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// To solve equations, [`solve`] is faster and more precise.
///
/// # Errors
/// If the matrix is singular or not square.
#[track_caller]
pub fn inv(a: impl ArrayLike) -> Result<Array> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let inverse = call("inv", &[&a], types.choose("d->d", "D->D"), SINGULAR)?;
    Ok(cast(one(inverse), &types.result())?)
}

/// `np.linalg.tensorinv(a, ind)`: the inverse for [`np::tensordot`](crate::tensordot): the first `ind`
/// axes of `a`, 2 if it is `()`, stand for the rows of a matrix, and the others for its columns.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::eye(24, ())?;
/// let inverse = np::linalg::tensorinv(a.reshape((4, 6, 8, 3))?, ())?;
/// assert_eq!(inverse.shape(), [8, 3, 4, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this matrix is singular or not square, or `ind` is not positive.
#[track_caller]
pub fn tensorinv(a: impl ArrayLike, ind: impl IntoInteger) -> Result<Array> {
    let (a, ind) = (a.asarray(), ind.into_integer().unwrap_or(2));
    if ind <= 0 {
        return Err(Error::value("Invalid ind argument."))?;
    }
    let (rows, columns) = a.shape().split_at(a.ndim().min(ind as usize));
    let matrix = a.reshape((columns.iter().product::<usize>(), -1))?;
    Ok(inv(matrix)?.reshape([columns, rows].concat())?.into_owned())
}

/// `np.linalg.matrix_power(a, n)`: the product of `n` times the same matrix. For negative numbers, it
/// is that of its inverse.
///
/// ```
/// # use rustynumpy as np;
/// let fibonacci = np::linalg::matrix_power([[1, 1], [1, 0]], 10)?;
/// assert_eq!(fibonacci, [[89, 55], [55, 34]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the matrix is not square, or if it is singular and `n` is negative.
#[track_caller]
pub fn matrix_power(a: impl ArrayLike, n: impl Integer) -> Result<Array> {
    let (a, n) = (a.asarray(), n.to_isize());
    let size = check_square(&a)?;
    if n == 0 {
        let identity = crate::identity(size, a.dtype())?;
        return calls::broadcast_to(&identity, &dims_of(a.shape()))?.copy();
    }
    let mut square = match n < 0 {
        true => inv(&a)?,
        false => a.into_owned(),
    };
    let mut n = n.unsigned_abs();
    if n == 3 {
        return crate::matmul(crate::matmul(&square, &square)?, &square);
    }
    // The product of `a ** (2 ** i)` for all bits `i` of the exponent.
    let mut result = None;
    loop {
        if n & 1 == 1 {
            result = Some(match result {
                Some(result) => crate::matmul(&result, &square)?,
                None => square.clone(),
            });
        }
        n >>= 1;
        if n == 0 {
            return Ok(result.expect("the last bit was 1"));
        }
        square = crate::matmul(&square, &square)?;
    }
}

options! {
    /// Options of [`np::linalg::pinv`](crate::linalg::pinv). The smallest singular value can also be
    /// given directly.
    Pinv from array(rcond) {
        /// `rcond=`: singular values that are not larger than this multiple of the largest one count
        /// as 0. It is `1e-15` by default. For a stack of matrices, there can be one for each.
        rcond: array;
        /// `hermitian=`: whether the matrix is symmetric, or Hermitian if it is complex, which takes
        /// less time.
        hermitian: flag;
        /// `rtol=`: another name of `rcond`.
        rtol: array;
    }
}

/// `np.linalg.pinv(a, rcond, hermitian)`: the (Moore-Penrose) pseudo-inverse of a matrix, which
/// also exists if it is singular or not square.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]);
/// let inverse = np::linalg::pinv(&a, ())?;
/// assert!(np::allclose(inverse, [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If both `rcond` and `rtol` are given, or the calculation does not converge.
#[track_caller]
pub fn pinv(a: impl ArrayLike, options: impl Into<Pinv>) -> Result<Array> {
    let (a, options) = (a.asarray(), options.into());
    let rcond = match (options.rcond, options.rtol) {
        (Some(_), Some(_)) => {
            return Err(Error::value("`rtol` and `rcond` can't be both set."))?;
        }
        (Some(rcond), None) | (None, Some(rcond)) => rcond,
        (None, None) => crate::array(1e-15),
    };
    if are_empty(&a) {
        check_matrices(&a)?;
        return a.mt()?.copy();
    }
    let reduced = Svd::new().full_matrices(false).hermitian(options.hermitian);
    let SvdResult { u, s, vh } = svd(crate::conjugate(&a)?, reduced)?;
    let largest = s.max(crate::axis(-1).keepdims(true))?;
    let cutoff = crate::multiply(rcond.get((Ellipsis, NewAxis))?, largest)?;
    let is_large = crate::greater(&s, cutoff)?;
    // The others stay 0.
    let inverses = DIVIDE.call((1, &s), Call::new().where_(is_large))?;
    let scaled = crate::multiply(inverses.get((Ellipsis, NewAxis))?, u.mt()?)?;
    crate::matmul(vh.mt()?, scaled)
}

/// What [`np::linalg::lstsq`](lstsq) returns.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LstsqResult {
    /// The solution, with a column for each one of `b`.
    pub x: Array,
    /// The sums of the squares of what remains of `b - a @ x`, for each column of `b`. This is empty
    /// if the matrix does not have full rank, or not more rows than columns.
    pub residuals: Array,
    /// The rank of `a`.
    pub rank: usize,
    /// The singular values of `a`.
    pub s: Array,
}

/// `np.linalg.lstsq(a, b, rcond)`: the least-squares solution of `a @ x == b`: the `x` for which the
/// sum of the squares of `b - a @ x` is as small as possible.
///
/// ```
/// # use rustynumpy as np;
/// use np::linalg::LstsqResult;
///
/// // A line through points: y = 2x + 1
/// let x = np::array([0.0, 1.0, 2.0, 3.0]);
/// let y = np::array([1.0, 3.0, 5.0, 7.0]);
/// let a = np::stack([&x, &np::ones(4, ())?], 1)?;
/// let LstsqResult { x: line, rank, .. } = np::linalg::lstsq(&a, &y, ())?;
/// assert!(np::allclose(line, [2.0, 1.0], ())?);
/// assert_eq!(rank, 2);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Singular values that are smaller than `rcond` times the largest one count as 0. If it is `()`,
/// this is the precision of `float64` times the larger dimension of `a`.
///
/// # Errors
/// If the shapes do not fit together, or the calculation does not converge.
#[track_caller]
pub fn lstsq(a: impl ArrayLike, b: impl ArrayLike, rcond: impl IntoFloat) -> Result<LstsqResult> {
    let (a, b) = (a.asarray(), b.asarray());
    let is_vector = b.ndim() == 1;
    let b = match is_vector {
        true => b.get((.., NewAxis))?,
        false => b,
    };
    check_matrix(&a)?;
    check_matrix(&b)?;
    let ([m, n], [rows, columns]) = (a.dims()?, b.dims()?);
    if m != rows {
        return Err(linalg_error("Incompatible dimensions"))?;
    }
    let types = Types::of(&[&a, &b])?;
    let rcond = rcond.into_float();
    let rcond = crate::array(rcond.unwrap_or(f64::EPSILON * m.max(n) as f64));
    // LAPACK needs at least one column.
    let b = match columns {
        0 => crate::zeros((m, 1), b.dtype())?.into(),
        _ => b,
    };
    let results = call(
        "lstsq",
        &[&a, &b, &rcond],
        types.choose("ddd->ddid", "DDd->Ddid"),
        "SVD did not converge in Linear Least Squares",
    )?;
    let [mut x, residuals, rank, s] = several(results);
    if m == 0 {
        x.fill(0)?;
    }
    let mut solution = x.get((.., ..columns))?;
    if is_vector {
        solution = solution.squeeze(-1)?;
    }
    let rank: usize = rank.item()?;
    let residuals: ArrayView<'_> = match rank == n && m > n {
        true => residuals.get(..columns)?,
        false => crate::zeros(0, types.real())?.into(),
    };
    Ok(LstsqResult {
        x: solution.astype(types.result())?,
        residuals: cast(residuals.into_owned(), &types.real())?,
        rank,
        s: cast(s, &types.real())?,
    })
}
