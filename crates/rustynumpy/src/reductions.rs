//! `sum`, `max`, `mean` and similar functions (`numpy/_core/_methods.py`).

use crate::args::{Axes, GivenDType, Reduce, Var};
use crate::error::Result;
use crate::ufunc::{self, UFunc};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, DType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::dims::normalize_axis;

/// Functions that are the reduction of a ufunc over all axes.
macro_rules! reductions {
    ($(
        $(#[$doc:meta])*
        $name:ident = $UFUNC:ident [$($option:literal)*];
    )*) => {
        $(
            $(#[$doc])*
            #[track_caller]
            pub fn $name(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
                let accepted = &[$($option),*];
                Ok(reduce(&ufunc::$UFUNC, stringify!($name), accepted, &a.asarray(), options.into())?)
            }
        )*

        /// # Reductions
        impl ArrayView<'_> {$(
            #[doc = concat!("`a.", stringify!($name), "(...)`, see [`np::", stringify!($name), "`](crate::", stringify!($name), ").")]
            #[track_caller]
            pub fn $name(&self, options: impl Into<Reduce>) -> Result<Array> {
                $name(self, options)
            }
        )*}
    };
}

reductions! {
    /// `np.sum(a, ...)`: the sum of all elements, or along axes.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[1, 2], [3, 4]]);
    /// assert_eq!(np::sum(&a, ())?, 10);
    /// assert_eq!(np::sum(&a, 0)?, [4, 6]);
    /// assert_eq!(np::sum(&a, np::axis(1).keepdims(true))?, [[3], [7]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// Small integers are added as integers with 64 bits.
    ///
    /// Options: all of [`Reduce`].
    ///
    /// # Errors
    /// If there is no such axis, or the elements cannot be added.
    sum = ADD ["keepdims" "dtype" "initial" "where"];

    /// `np.prod(a, ...)`: the product of all elements, or along axes.
    ///
    /// Options: all of [`Reduce`].
    ///
    /// # Errors
    /// If there is no such axis, or the elements cannot be multiplied.
    prod = MULTIPLY ["keepdims" "dtype" "initial" "where"];

    /// `np.max(a, ...)`: the largest element, or those along axes. It is NaN if there is one.
    ///
    /// Options: all of [`Reduce`] but `dtype`.
    ///
    /// # Errors
    /// If there is no such axis, or no element. In the latter case, `initial` helps.
    max = MAXIMUM ["keepdims" "initial" "where"];

    /// `np.min(a, ...)`: the smallest element, or those along axes. It is NaN if there is one.
    ///
    /// Options: all of [`Reduce`] but `dtype`.
    ///
    /// # Errors
    /// If there is no such axis, or no element. In the latter case, `initial` helps.
    min = MINIMUM ["keepdims" "initial" "where"];
}

/// Another name of [`np::max`](max).
pub use self::max as amax;

/// Another name of [`np::min`](min).
pub use self::min as amin;

fn reduce(
    ufunc: &UFunc<2, 1>,
    name: &str,
    accepted: &[&str],
    a: &ArrayView<'_>,
    options: Reduce,
) -> engine::Result<Array> {
    options.only(name, accepted)?;
    calls::reduce(ufunc.engine(), a, &options)
}

/// `np.any(a, ...)`: whether any element is true, of all elements or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 0], [0, 0]]);
/// assert_eq!(np::any(&a, 0)?, [true, false]);
/// if np::any(a.greater(5), ())?.truth()? {
///     println!("large numbers");
/// }
/// # Ok::<(), np::Error>(())
/// ```
///
/// NaN is true. Options: `keepdims` and `where` of [`Reduce`].
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn any(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let options = options.into();
    Ok(truth(&ufunc::LOGICAL_OR, "any", &a.asarray(), options)?)
}

/// `np.all(a, ...)`: whether all elements are true, or all along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 0], [2, 3]]);
/// assert_eq!(np::all(&a, ())?, false);
/// assert_eq!(np::all(&a, 1)?, [false, true]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// NaN is true. Options: `keepdims` and `where` of [`Reduce`].
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn all(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let options = options.into();
    Ok(truth(&ufunc::LOGICAL_AND, "all", &a.asarray(), options)?)
}

fn truth(
    ufunc: &UFunc<2, 1>,
    name: &str,
    a: &ArrayView<'_>,
    options: Reduce,
) -> engine::Result<Array> {
    options.only(name, &["keepdims", "where"])?;
    calls::reduce(ufunc.engine(), a, &options.dtype(crate::bool_))
}

/// `np.mean(a, ...)`: the arithmetic mean of all elements, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::mean(&a, ())?, 2.5);
/// assert_eq!(np::mean(&a, 0)?, [2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers are converted to `np::float64`, and `np::float16` is calculated with 32 bits.
///
/// Options: all of [`Reduce`] but `initial`.
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn mean(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let mut options = options.into();
    options.only("mean", &["keepdims", "dtype", "where"])?;
    let a = a.asarray();
    check_axes(&a, &options.axis, options.where_.is_some())?;
    let count = count_items(
        &a,
        &options.axis,
        options.keepdims,
        options.where_.as_deref(),
    )?;
    if count.equal_to_zero()? {
        warn(WarningKind::Runtime, "Mean of empty slice");
    }
    let mut is_half = false;
    if !options.dtype.is_given() {
        let dtype = a.dtype();
        if dtype.kind().is_integer() || dtype.kind() == Kind::Bool {
            options.dtype = GivenDType::new(crate::float64);
        } else if dtype == crate::float16 {
            options.dtype = GivenDType::new(crate::float32);
            is_half = true;
        }
    }
    let mut mean = calls::reduce(ufunc::ADD.engine(), &a, &options)?;
    divide_in_place(&mut mean, &count.into_array())?;
    match is_half {
        true => mean.astype(crate::float16),
        false => Ok(mean),
    }
}

/// Divides sums by numbers of elements. The quotient has 64 bits before it is rounded to the
/// dtype of the sums.
/// Other reductions accept the axis 0 or -1 of an array without dimensions, but NumPy counts the
/// elements in Python here, which is stricter without `where=`.
fn check_axes(a: &ArrayView<'_>, axes: &Axes, has_where: bool) -> Result<()> {
    if !has_where {
        for &axis in axes.list().unwrap_or_default() {
            engine::dims::normalize_axis(axis, a.ndim())?;
        }
    }
    Ok(())
}

pub(crate) fn divide_in_place(sums: &mut Array, counts: &Array) -> Result<()> {
    let casting = crate::Call::new().casting(crate::Casting::Unsafe);
    ufunc::DIVIDE.update(sums, counts, casting)
}

/// `np.var(a, ...)`: the variance of all elements, or along axes: the mean of the squares of
/// the distances from the mean.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::var(&a, ())?, 1.25);
/// assert_eq!(np::var(&a, 0)?, [1.0, 1.0]);
/// assert_eq!(np::var(&a, np::axis(0).ddof(1))?, [2.0, 2.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers are converted to `np::float64`. Floats are calculated in their own precision, which
/// can be inaccurate for `np::float32`; use the option `dtype` to change that.
///
/// Options: [`Var`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn var(a: impl ArrayLike, options: impl Into<Var>) -> Result<Array> {
    let mut options = options.into();
    options.only("var")?;
    let a = a.asarray();
    check_axes(&a, &options.axis, options.where_.is_some())?;
    let mask = options.where_.as_deref();
    let count = count_items(&a, &options.axis, options.keepdims, mask)?.into_array();
    if crate::less_equal(&count, options.ddof)?.any_true()? {
        warn(WarningKind::Runtime, "Degrees of freedom <= 0 for slice");
    }
    let kind = a.dtype().kind();
    if !options.dtype.is_given() && (kind.is_integer() || kind == Kind::Bool) {
        options.dtype = GivenDType::new(crate::float64);
    }
    let sum = Reduce {
        axis: options.axis,
        keepdims: options.keepdims,
        dtype: options.dtype,
        initial: None,
        where_: options.where_,
    };
    let mean = match options.mean {
        Some(mean) => mean,
        None => {
            let kept = sum.clone().keepdims(true);
            let mut mean = calls::reduce(ufunc::ADD.engine(), &a, &kept)?;
            let count = match count.ndim() {
                0 => count.clone(),
                _ => count.reshape(mean.shape())?.into_owned(),
            };
            divide_in_place(&mut mean, &count)?;
            mean
        }
    };
    let distance = crate::subtract(&a, mean)?;
    let squares = match distance.dtype().kind() {
        Kind::Complex => crate::square(distance.real()?)? + crate::square(distance.imag()?)?,
        _ => crate::square(distance)?,
    };
    let mut variance = calls::reduce(ufunc::ADD.engine(), &squares, &sum)?;
    let freedom = crate::maximum(count - options.ddof, 0)?;
    divide_in_place(&mut variance, &freedom)?;
    Ok(variance)
}

/// `np.std(a, ...)`: the standard deviation of all elements, or along axes: the square root of
/// the [variance](var).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::std([1, 3, 5, 7], ())?, 5.0f64.sqrt());
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: [`Var`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn std(a: impl ArrayLike, options: impl Into<Var>) -> Result<Array> {
    let options = options.into();
    options.only("std")?;
    crate::sqrt(var(a, options)?)
}

impl ArrayView<'_> {
    /// `a.mean(...)`, see [`np::mean`](crate::mean).
    #[track_caller]
    pub fn mean(&self, options: impl Into<Reduce>) -> Result<Array> {
        mean(self, options)
    }

    /// `a.any(...)`, see [`np::any`](crate::any).
    #[track_caller]
    pub fn any(&self, options: impl Into<Reduce>) -> Result<Array> {
        any(self, options)
    }

    /// `a.all(...)`, see [`np::all`](crate::all).
    #[track_caller]
    pub fn all(&self, options: impl Into<Reduce>) -> Result<Array> {
        all(self, options)
    }

    /// `a.var(...)`, see [`np::var`](crate::var).
    #[track_caller]
    pub fn var(&self, options: impl Into<Var>) -> Result<Array> {
        var(self, options)
    }

    /// `a.std(...)`, see [`np::std`](crate::std).
    #[track_caller]
    pub fn std(&self, options: impl Into<Var>) -> Result<Array> {
        std(self, options)
    }

    /// `a.argmax(axis, keepdims)`: the index of the largest element, or of those along an axis.
    /// Without an axis, it is an index for the flattened array.
    ///
    /// # Errors
    /// If there is no such axis, or no element.
    #[track_caller]
    pub fn argmax(&self, options: impl Into<Reduce>) -> Result<Array> {
        let options = options.into();
        options.only("argmax", &["keepdims"])?;
        Ok(calls::argmax(
            self,
            options.axis.one(None)?,
            options.keepdims,
        )?)
    }

    /// `a.argmin(axis, keepdims)`: the index of the smallest element, or of those along an axis.
    /// Without an axis, it is an index for the flattened array.
    ///
    /// # Errors
    /// If there is no such axis, or no element.
    #[track_caller]
    pub fn argmin(&self, options: impl Into<Reduce>) -> Result<Array> {
        let options = options.into();
        options.only("argmin", &["keepdims"])?;
        Ok(calls::argmin(
            self,
            options.axis.one(None)?,
            options.keepdims,
        )?)
    }
}

/// How many elements each result of a reduction comes from (`_count_reduce_items`).
pub(crate) enum Count {
    All(usize),
    /// With a mask, there may be a different number for each result.
    Each(Array),
}

impl Count {
    /// Whether this is 0 somewhere.
    pub fn equal_to_zero(&self) -> engine::Result<bool> {
        match self {
            Count::All(count) => Ok(*count == 0),
            Count::Each(counts) => crate::equal(counts, 0)?.any_true(),
        }
    }

    /// Not a number, which would adapt to the dtype of the sums.
    pub fn into_array(self) -> Array {
        match self {
            Count::All(count) => crate::array(count),
            Count::Each(counts) => counts,
        }
    }
}

impl ArrayView<'_> {
    /// Whether any element is true.
    pub(crate) fn any_true(&self) -> engine::Result<bool> {
        Ok(calls::count_nonzero(self)? > 0)
    }
}

pub(crate) fn count_items(
    a: &ArrayView<'_>,
    axes: &Axes,
    keepdims: bool,
    mask: Option<&ArrayView<'_>>,
) -> engine::Result<Count> {
    let Some(mask) = mask else {
        let shape = a.shape();
        let Some(axes) = axes.list() else {
            return Ok(Count::All(a.size()));
        };
        let mut count = 1;
        for &axis in axes {
            count *= match (axis, shape) {
                // A reduction of an array without dimensions.
                (0 | -1, []) => 1,
                _ => shape[normalize_axis(axis, shape.len())?],
            };
        }
        return Ok(Count::All(count));
    };
    let mask = calls::broadcast_to(mask, &a.raw().shape)?;
    let options = Reduce {
        axis: axes.clone(),
        keepdims,
        dtype: GivenDType::new(DType::of::<isize>()),
        ..Reduce::default()
    };
    Ok(Count::Each(calls::reduce(
        ufunc::ADD.engine(),
        &mask,
        &options,
    )?))
}
