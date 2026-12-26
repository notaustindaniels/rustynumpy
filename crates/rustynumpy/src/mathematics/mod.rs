//! Mathematical functions that are no ufuncs (`numpy/_core/fromnumeric.py`,
//! `numpy/lib/_function_base_impl.py`).

mod calculus;
mod special;

pub use calculus::*;
pub use special::*;

use crate::args::{Accumulate, IntoInteger, Operand, Reduce, along, options::options};
use crate::error::Result;
use crate::ufunc::{self, UFunc};
use crate::{Array, ArrayLike, ArrayView, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

static CLIP: UFunc<3, 1> = UFunc::new("clip");

/// A limit of [`np::clip`](clip): what is [`ArrayLike`], or `None`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a limit",
    label = "expected a number, an array, or `None`"
)]
pub trait Limit {
    #[doc(hidden)]
    fn limit(&self) -> Option<Operand<'_>>;
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike + ?Sized> Limit for T {
    fn limit(&self) -> Option<Operand<'_>> {
        Some(self.operand())
    }
}

// Only for this type: with any other `Option`, a plain `None` would be ambiguous.
impl Limit for Option<f64> {
    fn limit(&self) -> Option<Operand<'_>> {
        self.as_ref().map(ArrayLike::operand)
    }
}

/// `np.clip(a, a_min, a_max)`: replaces smaller elements by `a_min` and larger ones by `a_max`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::clip([-5, 0, 5, 300], 0, 255)?, [0, 0, 5, 255]);
/// assert_eq!(np::clip([-5, 0, 5], None, 1)?, [-5, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes do not fit together, or the elements cannot be compared.
#[track_caller]
pub fn clip(a: impl ArrayLike, a_min: impl Limit, a_max: impl Limit) -> Result<Array> {
    Ok(clipped(a.asarray(), a_min.limit(), a_max.limit())?)
}

fn clipped(
    a: ArrayView<'_>,
    mut min: Option<Operand<'_>>,
    mut max: Option<Operand<'_>>,
) -> engine::Result<Array> {
    if a.dtype().kind().is_integer() {
        // Numbers that the dtype does not have are no limits if they are outside of its range.
        let (smallest, largest) = crate::types::integer_limits(&a.dtype());
        if matches!(min, Some(Operand::Number(crate::args::Number::Int(min))) if min <= smallest) {
            min = None;
        }
        if matches!(max, Some(Operand::Number(crate::args::Number::Int(max))) if max >= largest) {
            max = None;
        }
    }
    let a = Operand::View(a);
    match (min, max) {
        (None, None) => calls::ufunc_one(ufunc::POSITIVE.engine(), &mut [a]),
        (None, Some(max)) => calls::ufunc_one(ufunc::MINIMUM.engine(), &mut [a, max]),
        (Some(min), None) => calls::ufunc_one(ufunc::MAXIMUM.engine(), &mut [a, min]),
        (Some(min), Some(max)) => calls::ufunc_one(CLIP.engine(), &mut [a, min, max]),
    }
}

/// `np.round(a, decimals)`: rounds to this number of digits after the point, which is 0 if it is
/// `()`. What is in the middle goes to the even digit: `0.5` becomes `0`, and `1.5` becomes `2`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::round([0.4, 1.5, 2.5], ())?, [0.0, 2.0, 2.0]);
/// assert_eq!(np::round(3.14159, 2)?, 3.14);
/// assert_eq!(np::round([149, 151], -2)?, [100, 200]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This multiplies, rounds, and divides again, which can be inexact in rare cases:
/// `np::round(56294995342131.5, 3)` is `56294995342131.51`.
///
/// # Errors
/// If these are no numbers.
#[doc(alias = "around")]
#[track_caller]
pub fn round(a: impl ArrayLike, decimals: impl IntoInteger) -> Result<Array> {
    Ok(rounded(&a.asarray(), decimals.into_integer().unwrap_or(0))?)
}

/// Another name of [`np::round`](round).
pub use self::round as around;

/// `PyArray_Round`
fn rounded(a: &ArrayView<'_>, decimals: isize) -> engine::Result<Array> {
    let dtype = a.dtype();
    let kind = dtype.kind();
    if kind == Kind::Complex {
        let mut result = a.duplicate()?;
        result.real_mut()?.assign(rounded(&a.real()?, decimals)?)?;
        result.imag_mut()?.assign(rounded(&a.imag()?, decimals)?)?;
        return Ok(result);
    }
    if kind.is_integer() && decimals >= 0 {
        return a.duplicate();
    }
    if decimals == 0 {
        return Ok(crate::rint(a)?);
    }
    let factor = power_of_ten(decimals.unsigned_abs());
    let (first, second) = match decimals > 0 {
        true => (&ufunc::MULTIPLY, &ufunc::DIVIDE),
        false => (&ufunc::DIVIDE, &ufunc::MULTIPLY),
    };
    // Integers become floats for the calculation.
    let float = match kind.is_integer() {
        true => crate::float64,
        false => dtype.clone(),
    };
    let mut result = Array::zeroed(&a.raw().shape, &float)?;
    first.call_into((a, factor), &mut result, ())?;
    ufunc::RINT.update(&mut result, ())?;
    second.update(&mut result, factor, ())?;
    match kind.is_integer() {
        true => result.cast_to(dtype.engine()),
        false => Ok(result),
    }
}

fn power_of_ten(n: usize) -> f64 {
    const POWERS: [f64; 9] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    match POWERS.get(n) {
        Some(&power) => power,
        None => 10f64.powf(n.min(i32::MAX as usize) as f64),
    }
}

/// `np.cumsum(a, ...)`: the sums of all elements up to each place, along an axis. Without one, the
/// array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::cumsum([1, 2, 3], ())?, [1, 3, 6]);
/// assert_eq!(np::cumsum([[1, 2], [3, 4]], 0)?, [[1, 2], [4, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Small integers are added as integers with 64 bits.
///
/// # Errors
/// If there is no such axis, or the elements cannot be added.
#[track_caller]
pub fn cumsum(a: impl ArrayLike, options: impl Into<Accumulate>) -> Result<Array> {
    Ok(accumulated(&ufunc::ADD, a.asarray(), options.into())?)
}

/// `np.cumprod(a, ...)`: the products of all elements up to each place, along an axis. Without one,
/// the array is flattened.
///
/// # Errors
/// If there is no such axis, or the elements cannot be multiplied.
#[track_caller]
pub fn cumprod(a: impl ArrayLike, options: impl Into<Accumulate>) -> Result<Array> {
    Ok(accumulated(&ufunc::MULTIPLY, a.asarray(), options.into())?)
}

options! {
    /// Options of [`np::cumulative_sum`](crate::cumulative_sum) and
    /// [`np::cumulative_prod`](crate::cumulative_prod). The axis can also be given directly.
    Cumulative from axes {
        /// `axis=`: the axis. It may only be left out if there is only one.
        axis: axes;
        /// `dtype=`: the dtype of the result.
        dtype: dtype;
        /// `include_initial=`: whether the result begins with the sum or product of no elements,
        /// so that it is longer by one.
        include_initial: flag;
    }
}

/// `np.cumulative_sum(x, axis, dtype, include_initial)`: the sums of all elements up to each place,
/// along an axis.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::cumulative_sum([1, 2, 3], ())?, [1, 3, 6]);
/// let with_zero = np::Cumulative::new().include_initial(true);
/// assert_eq!(np::cumulative_sum([1, 2, 3], with_zero)?, [0, 1, 3, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike [`np::cumsum`](cumsum), this never flattens an array.
///
/// # Errors
/// If there are several axes and none is given, there is no such axis, or the elements cannot be
/// added.
#[track_caller]
pub fn cumulative_sum(x: impl ArrayLike, options: impl Into<Cumulative>) -> Result<Array> {
    Ok(cumulative(&ufunc::ADD, 0, x.asarray(), options.into())?)
}

/// `np.cumulative_prod(x, axis, dtype, include_initial)`: the products of all elements up to each
/// place, along an axis.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::cumulative_prod([[1, 2], [3, 4]], 1)?, [[1, 2], [3, 12]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike [`np::cumprod`](cumprod), this never flattens an array.
///
/// # Errors
/// If there are several axes and none is given, there is no such axis, or the elements cannot be
/// multiplied.
#[track_caller]
pub fn cumulative_prod(x: impl ArrayLike, options: impl Into<Cumulative>) -> Result<Array> {
    Ok(cumulative(
        &ufunc::MULTIPLY,
        1,
        x.asarray(),
        options.into(),
    )?)
}

/// `_cumulative_func`
fn cumulative(
    ufunc: &UFunc<2, 1>,
    initial: i64,
    x: ArrayView<'_>,
    options: Cumulative,
) -> engine::Result<Array> {
    let x = crate::atleast_1d(x);
    let axis = match options.axis.one(None)? {
        Some(axis) => normalize_axis(axis, x.ndim())?,
        None if x.ndim() == 1 => 0,
        None => {
            return Err(Error::value(
                "For arrays which have more than one dimension ``axis`` argument is required.",
            ));
        }
    };
    let result = calls::accumulate(ufunc.engine(), &x, axis as isize, options.dtype.get()?)?;
    if !options.include_initial {
        return Ok(result);
    }
    let mut shape = x.shape().to_vec();
    shape[axis] = 1;
    let first = crate::full(shape, initial, result.dtype())?;
    Ok(crate::concatenate((first, result), axis)?)
}

/// Unlike the method of the ufunc, this flattens arrays by default.
fn accumulated(
    ufunc: &UFunc<2, 1>,
    a: ArrayView<'_>,
    options: Accumulate,
) -> engine::Result<Array> {
    let (a, axis) = match options.axis.one(None)? {
        Some(axis) => (crate::atleast_1d(a), axis),
        None => (a.ravel()?, 0),
    };
    calls::accumulate(ufunc.engine(), &a, axis, options.dtype.get()?)
}

/// `np.ptp(a, ...)`: the largest element minus the smallest one, of all elements or along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ptp([[3, 9], [5, 1]], 1)?, [6, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `keepdims` of [`Reduce`].
///
/// # Errors
/// If there is no such axis, or no element.
#[track_caller]
pub fn ptp(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let (a, options) = (a.asarray(), options.into());
    options.only("ptp", &["keepdims"])?;
    let largest = calls::reduce(ufunc::MAXIMUM.engine(), &a, &options)?;
    let smallest = calls::reduce(ufunc::MINIMUM.engine(), &a, &options)?;
    crate::subtract(largest, smallest)
}

/// `np.count_nonzero(a, axis, keepdims)`: how many elements are not 0, of all of them or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[0, 1, 7], [3, 0, 0]]);
/// assert_eq!(np::count_nonzero(&a, ())?, 3);
/// assert_eq!(np::count_nonzero(a.greater(2), 0)?, [1, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `keepdims` of [`Reduce`].
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn count_nonzero(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let (a, options) = (a.asarray(), options.into());
    options.only("count_nonzero", &["keepdims"])?;
    if options.axis.list().is_none() && !options.keepdims {
        return Ok(crate::array(calls::count_nonzero(&a)?));
    }
    a.astype(crate::bool_)?.sum(options.dtype(crate::int64))
}

options! {
    /// Options of [`np::diff`](crate::diff). How often to do it can also be given directly.
    Diff from integer(n) {
        /// `n=`: how often to take the differences.
        n: integer = 1;
        /// `axis=`: the axis along which the neighbours are, which is the last one by default.
        axis: axes;
        /// `prepend=`: values that come before those of the array.
        prepend: array;
        /// `append=`: values that come behind those of the array.
        append: array;
    }
}

/// `np.diff(a, n, axis, prepend, append)`: the differences between neighbours: `a[i + 1] - a[i]`.
///
/// ```
/// # use rustynumpy as np;
/// use np::Diff;
/// let a = np::array([1, 4, 9, 16]);
/// assert_eq!(np::diff(&a, ())?, [3, 5, 7]);
/// assert_eq!(np::diff(&a, 2)?, [2, 2]);
/// assert_eq!(np::diff(&a, Diff::new().prepend(0))?, [1, 3, 5, 7]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For booleans, it says whether they are different.
///
/// # Errors
/// If the array has no dimensions, there is no such axis, or `n` is negative.
#[track_caller]
pub fn diff(a: impl ArrayLike, options: impl Into<Diff>) -> Result<Array> {
    let options = options.into();
    let mut a = a.asarray();
    if options.n == 0 {
        return a.copy();
    }
    if options.n < 0 {
        return Err(Error::value(format!(
            "order must be non-negative but got {}",
            options.n
        )))?;
    }
    if a.ndim() == 0 {
        return Err(Error::value(
            "diff requires input that is at least one dimensional",
        ))?;
    }
    let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
    let axis = normalize_axis(axis, a.ndim())?;
    if options.prepend.is_some() || options.append.is_some() {
        // A number is repeated along the other axes.
        let mut shape = a.raw().shape.clone();
        shape[axis] = 1;
        let expanded = |values: Array| match values.ndim() {
            0 => calls::broadcast_to(&values, &shape),
            _ => Ok(values.into()),
        };
        let mut parts = Vec::new();
        parts.extend(options.prepend.map(expanded).transpose()?);
        parts.push(a);
        parts.extend(options.append.map(expanded).transpose()?);
        a = crate::concatenate(&parts, axis)?.into();
    }
    let ufunc = match a.dtype().kind() {
        Kind::Bool => &ufunc::NOT_EQUAL,
        _ => &ufunc::SUBTRACT,
    };
    for _ in 0..options.n {
        let next = calls::get(&a, &along(axis, 1..))?;
        let previous = calls::get(&a, &along(axis, ..-1))?;
        a = ufunc::binary(ufunc, Operand::View(next), Operand::View(previous))?.into();
    }
    Ok(a.into_owned())
}

/// # Mathematics
impl ArrayView<'_> {
    /// `a.clip(min, max)`, see [`np::clip`](crate::clip).
    #[track_caller]
    pub fn clip(&self, min: impl Limit, max: impl Limit) -> Result<Array> {
        clip(self, min, max)
    }

    /// `a.round(decimals)`, see [`np::round`](crate::round).
    #[track_caller]
    pub fn round(&self, decimals: impl IntoInteger) -> Result<Array> {
        round(self, decimals)
    }

    /// `a.cumsum(...)`, see [`np::cumsum`](crate::cumsum).
    #[track_caller]
    pub fn cumsum(&self, options: impl Into<Accumulate>) -> Result<Array> {
        cumsum(self, options)
    }

    /// `a.cumprod(...)`, see [`np::cumprod`](crate::cumprod).
    #[track_caller]
    pub fn cumprod(&self, options: impl Into<Accumulate>) -> Result<Array> {
        cumprod(self, options)
    }
}
