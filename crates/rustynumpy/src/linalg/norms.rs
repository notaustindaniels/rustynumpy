//! Norms, determinants, and other numbers that describe a matrix.

use super::{
    Types, are_empty, call, cast, check_square, eigvalsh, linalg_error, one, several, svdvals,
    try_call,
};
use crate::args::{
    Ellipsis, NewAxis, Reduce, distinct_axes,
    options::{options, unexpected},
};
use crate::error::Result;
use crate::ufunc::{ADD, MAXIMUM, MINIMUM, POWER};
use crate::{Array, ArrayLike, ArrayView, ErrState, Kind, calls};
use rustynumpy_core::dims::normalize_axis;
use rustynumpy_core::{self as engine, Error};

/// Which norm to calculate: a number, `"fro"`, `"nuc"`, or `()`.
///
/// | | for vectors | for matrices |
/// |---|---|---|
/// | `()` | the length, like 2 | like `"fro"` |
/// | `"fro"` | | Frobenius norm: the square root of the sum of all squares |
/// | `"nuc"` | | nuclear norm: the sum of the singular values |
/// | `np::inf` | the largest absolute value | the largest sum of a row |
/// | `-np::inf` | the smallest absolute value | the smallest sum of a row |
/// | `0` | how many elements are not 0 | |
/// | `1` | the sum of the absolute values | the largest sum of a column |
/// | `-1` | as below | the smallest sum of a column |
/// | `2` | the length | the largest singular value |
/// | `-2` | as below | the smallest singular value |
/// | another number `p` | `sum(abs(x)**p)**(1/p)` | |
///
/// The sums of rows and columns are those of the absolute values.
#[derive(Clone, PartialEq, Debug, Default)]
#[non_exhaustive]
pub enum NormOrder {
    /// `None`: what the function calculates without this argument.
    #[default]
    Default,
    /// A number.
    Number(f64),
    /// `"fro"` or `"nuc"`.
    Name(String),
}

impl From<()> for NormOrder {
    fn from((): ()) -> NormOrder {
        NormOrder::Default
    }
}

impl From<&str> for NormOrder {
    fn from(name: &str) -> NormOrder {
        NormOrder::Name(name.to_owned())
    }
}

macro_rules! numbers {
    ($($t:ty)*) => {$(
        impl From<$t> for NormOrder {
            fn from(number: $t) -> NormOrder {
                NormOrder::Number(number as f64)
            }
        }
    )*};
}

numbers!(i32 i64 f32 f64);

options! {
    /// Options of [`np::linalg::norm`](crate::linalg::norm),
    /// [`vector_norm`](crate::linalg::vector_norm) and [`matrix_norm`](crate::linalg::matrix_norm).
    ///
    /// The order can also be given directly, and [`np::axis`](crate::axis) is a short way to give the
    /// axis:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::linalg::{Norm, norm};
    /// let a = np::array([[3.0, 4.0], [6.0, 8.0]]);
    /// assert_eq!(norm(&a, 1)?, 12.0);
    /// assert_eq!(norm(&a, np::axis(1))?, [5.0, 10.0]);
    /// assert_eq!(norm(&a, np::axis(1).ord(1))?, [7.0, 14.0]);
    /// assert_eq!(norm(&a, Norm::new().ord(1).axis(1).keepdims(true))?, [[7.0], [14.0]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Norm from into(ord: NormOrder) {
        /// `ord=`: which norm, see [`NormOrder`].
        ord: into(NormOrder) = NormOrder::Default;
        /// `axis=`: the axis of the vectors, or the two axes of the matrices.
        axis: axes;
        /// `keepdims=`: whether these axes stay, with length 1.
        keepdims: flag;
        /// What was given as an option of another reduction, and which norms do not have.
        unexpected: hidden(Option<&'static str>);
    }
}

/// The functions fail if there are other options than `axis` and `keepdims`.
impl From<Reduce> for Norm {
    fn from(options: Reduce) -> Norm {
        Norm {
            unexpected: options.other_than(&["keepdims"]),
            axis: options.axis,
            keepdims: options.keepdims,
            ..Norm::default()
        }
    }
}

impl Reduce {
    /// `ord=`, which only [norms](crate::linalg::norm) have.
    pub fn ord(self, ord: impl Into<NormOrder>) -> Norm {
        Norm::from(self).ord(ord)
    }
}

impl Norm {
    fn check(&self, function: &str) -> engine::Result<()> {
        match self.unexpected {
            Some(name) => Err(unexpected(function, name)),
            None => Ok(()),
        }
    }
}

/// `np.linalg.norm(x, ord, axis, keepdims)`: a norm of a vector or a matrix. By default this is the
/// square root of the sum of the squares of all elements, which is the length of a vector.
///
/// ```
/// # use rustynumpy as np;
/// use np::linalg::norm;
/// assert_eq!(norm([3, 4], ())?, 5.0);
/// assert_eq!(norm([3, -4], 1)?, 7.0);
/// assert_eq!(norm([3, -4], np::inf)?, 4.0);
///
/// let a = np::array([[3.0, 4.0], [6.0, 8.0]]);
/// assert_eq!(norm(&a, np::axis(1))?, [5.0, 10.0]);
/// assert_eq!(norm(&a, "fro")?, norm(&a, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`NormOrder`] has a list of all norms, and [`Norm`] shows how to combine the options.
/// [`vector_norm`] and [`matrix_norm`] leave no doubt about which of the two is meant.
///
/// # Errors
/// If there is no such norm for a vector or matrix, or the array has more than two dimensions and
/// neither `ord` nor `axis` is `()`.
#[track_caller]
pub fn norm(x: impl ArrayLike, options: impl Into<Norm>) -> Result<Array> {
    let options = options.into();
    options.check("norm")?;
    let axes = options.axis.list();
    Ok(norm_along(
        x.asarray(),
        &options.ord,
        axes,
        options.keepdims,
    )?)
}

fn norm_along(
    mut x: ArrayView<'_>,
    ord: &NormOrder,
    axes: Option<&[isize]>,
    keepdims: bool,
) -> engine::Result<Array> {
    if !matches!(x.dtype().kind(), Kind::Float | Kind::Complex) {
        x = x.astype(crate::float64)?.into();
    }
    let ndim = x.ndim();
    let axes = match axes {
        Some(axes) => axes,
        None if is_length(ord, ndim) => {
            let length = length(&x)?;
            return match keepdims {
                true => Ok(length.reshape(vec![1; ndim])?.into_owned()),
                false => Ok(length),
            };
        }
        None => match ndim {
            1 => &[0][..],
            2 => &[0, 1],
            _ => &[],
        },
    };
    match *axes {
        [axis] => norm_of_vectors(&x, ord, crate::axis(axis).keepdims(keepdims)),
        [row, column] => {
            let axes = [normalize_axis(row, ndim)?, normalize_axis(column, ndim)?];
            let norm = norm_of_matrices(&x, ord, axes)?;
            if !keepdims {
                return Ok(norm);
            }
            let mut shape = x.shape().to_vec();
            axes.iter().for_each(|&axis| shape[axis] = 1);
            Ok(norm.reshape(shape)?.into_owned())
        }
        _ => Err(Error::value("Improper number of dimensions to norm.")),
    }
}

/// Whether the norm of an array with this number of dimensions is the root of the sum of all squares.
fn is_length(ord: &NormOrder, ndim: usize) -> bool {
    match ord {
        NormOrder::Default => true,
        NormOrder::Number(number) => *number == 2.0 && ndim == 1,
        NormOrder::Name(name) => matches!(&**name, "fro" | "f") && ndim == 2,
    }
}

fn length(x: &ArrayView<'_>) -> engine::Result<Array> {
    let x = calls::ravel(x, engine::Order::Keep)?;
    let sum = match x.dtype().kind() {
        Kind::Complex => {
            let (re, im) = (x.real()?, x.imag()?);
            crate::add(calls::dot(&re, &re)?, calls::dot(&im, &im)?)?
        }
        _ => calls::dot(&x, &x)?,
    };
    Ok(crate::sqrt(sum)?)
}

/// `(x.conj() * x).real`
fn squares(x: &ArrayView<'_>) -> engine::Result<Array> {
    match x.dtype().kind() {
        Kind::Complex => {
            let squares = crate::multiply(crate::conjugate(x)?, x)?;
            Ok(squares.real()?.into_owned())
        }
        _ => Ok(crate::multiply(x, x)?),
    }
}

fn norm_of_vectors(x: &ArrayView<'_>, ord: &NormOrder, options: Reduce) -> engine::Result<Array> {
    let ord = match ord {
        NormOrder::Default => 2.0,
        NormOrder::Number(number) => *number,
        NormOrder::Name(name) => {
            return Err(Error::value(format!(
                "Invalid norm order '{name}' for vectors"
            )));
        }
    };
    Ok(match ord {
        f64::INFINITY => MAXIMUM.reduce(crate::absolute(x)?, options.initial(0))?,
        f64::NEG_INFINITY => MINIMUM.reduce(crate::absolute(x)?, options)?,
        0.0 => {
            let real = x.real()?.dtype();
            crate::not_equal(x, 0)?.astype(real)?.sum(options)?
        }
        1.0 => ADD.reduce(crate::absolute(x)?, options)?,
        2.0 => crate::sqrt(ADD.reduce(squares(x)?, options)?)?,
        _ => {
            let mut powers = crate::absolute(x)?;
            POWER.update(&mut powers, ord, ())?;
            let mut norm = ADD.reduce(powers, options)?;
            let inverse = crate::array(1.0 / ord).astype(norm.dtype())?;
            POWER.update(&mut norm, inverse, ())?;
            norm
        }
    })
}

fn norm_of_matrices(
    x: &ArrayView<'_>,
    ord: &NormOrder,
    [row, column]: [usize; 2],
) -> engine::Result<Array> {
    if row == column {
        return Err(Error::value("Duplicate axes given."));
    }
    let singular_values = || svdvals(crate::moveaxis(x, (row, column), (-2, -1))?);
    // The sums along an axis, and where the other one is in the result.
    let sums = |axis: usize, other: usize| -> Result<(Array, usize)> {
        let sums = ADD.reduce(crate::absolute(x)?, axis)?;
        Ok((sums, if other > axis { other - 1 } else { other }))
    };
    let largest = |(values, axis): (Array, usize)| values.max(crate::axis(axis).initial(0));
    let number = match ord {
        NormOrder::Default => None,
        NormOrder::Number(number) => Some(*number),
        NormOrder::Name(name) => match &**name {
            "fro" | "f" => None,
            "nuc" => return Ok(singular_values()?.sum(-1)?),
            _ => return Err(invalid_order()),
        },
    };
    Ok(match number {
        None => crate::sqrt(ADD.reduce(squares(x)?, (row, column))?)?,
        Some(2.0) => singular_values()?.max(crate::axis(-1).initial(0))?,
        Some(-2.0) => singular_values()?.min(-1)?,
        Some(1.0) => largest(sums(row, column)?)?,
        Some(f64::INFINITY) => largest(sums(column, row)?)?,
        Some(-1.0) => {
            let (sums, axis) = sums(row, column)?;
            sums.min(axis)?
        }
        Some(f64::NEG_INFINITY) => {
            let (sums, axis) = sums(column, row)?;
            sums.min(axis)?
        }
        Some(_) => return Err(invalid_order()),
    })
}

fn invalid_order() -> Error {
    Error::value("Invalid norm order for matrices.")
}

/// `np.linalg.matrix_norm(x, keepdims, ord)`: the norm of a matrix in the last two axes, by default
/// the Frobenius norm.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((5, 2, 2), ())?;
/// assert_eq!(np::linalg::matrix_norm(&a, ())?, [2.0; 5]);
/// assert_eq!(np::linalg::matrix_norm([[1, 2], [3, 4]], np::inf)?, 7.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such norm, the array has fewer than two dimensions, or `axis` is among the options.
#[track_caller]
pub fn matrix_norm(x: impl ArrayLike, options: impl Into<Norm>) -> Result<Array> {
    let options = options.into();
    options.check("matrix_norm")?;
    if options.axis.list().is_some() {
        return Err(unexpected("matrix_norm", "axis"))?;
    }
    Ok(norm_along(
        x.asarray(),
        &options.ord,
        Some(&[-2, -1]),
        options.keepdims,
    )?)
}

/// `np.linalg.vector_norm(x, axis, keepdims, ord)`: the norm of a vector, by default its length. The
/// vector consists of all elements, or of those along one or more axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [2, 4]]);
/// assert_eq!(np::linalg::vector_norm(&a, ())?, 5.0);
/// assert_eq!(np::linalg::vector_norm(&a, 1)?, 9.0);
/// assert_eq!(np::linalg::vector_norm(&a, np::axis(0).ord(1))?, [3.0, 6.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, or no such norm.
#[track_caller]
pub fn vector_norm(x: impl ArrayLike, options: impl Into<Norm>) -> Result<Array> {
    let (x, options) = (x.asarray(), options.into());
    options.check("vector_norm")?;
    let axes = match options.axis.list() {
        None => (0..x.ndim()).collect(),
        Some(axes) => distinct_axes(axes, x.ndim(), None)?,
    };
    let (vectors, axis) = match (options.axis.list(), &axes[..]) {
        (None, _) => (x.ravel()?, 0),
        (_, &[axis]) => (x.view(), axis),
        // The axes become a single one.
        (_, axes) => {
            let others = (0..x.ndim()).filter(|axis| !axes.contains(axis));
            let order: Vec<usize> = axes.iter().copied().chain(others).collect();
            let moved = x.transpose(order)?;
            let (vector, rest) = moved.shape().split_at(axes.len());
            let shape = [&[vector.iter().product()], rest].concat();
            (moved.reshape(shape)?, 0)
        }
    };
    let norm = norm_along(vectors, &options.ord, Some(&[axis as isize]), false)?;
    if !options.keepdims {
        return Ok(norm);
    }
    let mut shape = x.shape().to_vec();
    axes.iter().for_each(|&axis| shape[axis] = 1);
    Ok(norm.reshape(shape)?.into_owned())
}

/// `np.linalg.cond(x, p)`: the condition number of a matrix: by how much relative errors can grow
/// when equations with it are solved. It is the norm of the matrix times that of its inverse.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 0.0], [0.0, 0.01]]);
/// assert!(np::allclose(np::linalg::cond(&a, ())?, 100, ())?);
/// assert_eq!(np::linalg::cond([[1, 1], [1, 1]], 1)?, np::inf);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`NormOrder`] has a list of the norms `p`. It is 2 by default.
///
/// # Errors
/// If the matrix is empty, or not square if the norm is another one than 2 or -2.
#[track_caller]
pub fn cond(x: impl ArrayLike, p: impl Into<NormOrder>) -> Result<Array> {
    let (x, p) = (x.asarray(), p.into());
    if are_empty(&x) {
        return Err(linalg_error("cond is not defined on empty arrays"))?;
    }
    let quiet = ErrState::default();
    let mut result = match p {
        NormOrder::Default | NormOrder::Number(2.0 | -2.0) => {
            let s = svdvals(&x)?;
            let (first, last) = (s.get((Ellipsis, 0))?, s.get((Ellipsis, -1))?);
            crate::errstate(quiet, || match p {
                NormOrder::Number(-2.0) => crate::divide(last, first),
                _ => crate::divide(first, last),
            })?
        }
        _ => {
            check_square(&x)?;
            let types = Types::of(&[&x])?;
            // Where there is no inverse, its elements are NaN.
            let (inverse, _) = try_call("inv", &[&x], types.choose("d->d", "D->D"))?;
            let inverse = one(inverse).into();
            let axes = Some(&[-2, -1][..]);
            let product = crate::errstate(quiet, || -> engine::Result<Array> {
                let norm = norm_along(x.view(), &p, axes, false)?;
                Ok(crate::multiply(
                    norm,
                    norm_along(inverse, &p, axes, false)?,
                )?)
            })?;
            cast(product, &types.real())?
        }
    };
    let is_nan = crate::isnan(&result)?;
    if is_nan.any_true()? {
        // Infinite, if the matrix itself has no NaN.
        let has_nan = crate::isnan(&x)?.any((-2, -1))?;
        result.set(is_nan & !has_nan, f64::INFINITY)?;
    }
    Ok(result)
}

options! {
    /// Options of [`np::linalg::matrix_rank`](crate::linalg::matrix_rank). The limit for singular
    /// values can also be given directly.
    MatrixRank from array(tol) {
        /// `tol=`: singular values that are not larger count as 0. For a stack of matrices, there can
        /// be one limit for each.
        tol: array;
        /// `hermitian=`: whether the matrix is symmetric, or Hermitian if it is complex, which takes
        /// less time.
        hermitian: flag;
        /// `rtol=`: the same as `tol`, but as a multiple of the largest singular value. By default
        /// it is the precision of the dtype times the larger dimension of the matrix.
        rtol: array;
    }
}

/// `np.linalg.matrix_rank(A, tol, hermitian, rtol)`: the rank of a matrix: how many singular values
/// are not 0, except for rounding errors.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::linalg::matrix_rank(np::eye(4, ())?, ())?, 4);
/// assert_eq!(np::linalg::matrix_rank([[1, 2], [2, 4]], ())?, 1);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For a vector, it is 1, unless all elements are 0.
///
/// # Errors
/// If both `tol` and `rtol` are given, or the calculation does not converge.
#[track_caller]
#[allow(non_snake_case)]
pub fn matrix_rank(A: impl ArrayLike, options: impl Into<MatrixRank>) -> Result<Array> {
    let (a, options) = (A.asarray(), options.into());
    if options.tol.is_some() && options.rtol.is_some() {
        return Err(Error::value("`tol` and `rtol` can't be both set."))?;
    }
    let [.., m, n] = *a.shape() else {
        return Ok(crate::array(i64::from(calls::count_nonzero(&a)? > 0)));
    };
    let s = match options.hermitian {
        true => crate::absolute(eigvalsh(&a, ())?)?,
        false => svdvals(&a)?,
    };
    let limit = match options.tol {
        Some(tol) => tol.get((Ellipsis, NewAxis))?.into_owned(),
        None => {
            let rtol = match options.rtol {
                Some(rtol) => rtol.get((Ellipsis, NewAxis))?.into_owned(),
                None => {
                    let precision = m.max(n) as f64 * crate::finfo(s.dtype())?.eps;
                    crate::array(precision).astype(s.dtype())?
                }
            };
            crate::multiply(s.max(crate::axis(-1).keepdims(true).initial(0))?, rtol)?
        }
    };
    crate::count_nonzero(crate::greater(s, limit)?, -1)
}

/// `np.linalg.det(a)`: the determinant of a matrix.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::linalg::det([[1, 2], [3, 4]])?, -2, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For large matrices, the result may be too large or too small for a float. [`slogdet`] returns its
/// logarithm.
///
/// # Errors
/// If the matrix is not square.
#[track_caller]
pub fn det(a: impl ArrayLike) -> Result<Array> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let det = calls::matrix_ufunc("det", &[&a], types.choose("d->d", "D->D"))?;
    Ok(cast(one(det), &types.result())?)
}

/// `np.linalg.slogdet(a)`: the sign of the determinant, and the natural logarithm of its absolute
/// value: `det == sign * exp(logabsdet)`.
///
/// ```
/// # use rustynumpy as np;
/// let (sign, logabsdet) = np::linalg::slogdet([[1, 2], [3, 4]])?;
/// assert_eq!(sign, -1.0);
/// assert!(np::allclose(np::exp(logabsdet)?, 2, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The sign of a singular matrix is 0, and the logarithm `-np::inf`. For complex matrices, the sign
/// is a complex number with the absolute value 1.
///
/// # Errors
/// If the matrix is not square.
#[track_caller]
pub fn slogdet(a: impl ArrayLike) -> Result<(Array, Array)> {
    let a = a.asarray();
    check_square(&a)?;
    let types = Types::of(&[&a])?;
    let results = calls::matrix_ufunc("slogdet", &[&a], types.choose("d->dd", "D->Dd"))?;
    let [sign, logarithm] = several(results);
    Ok((
        cast(sign, &types.result())?,
        cast(logarithm, &types.real())?,
    ))
}
