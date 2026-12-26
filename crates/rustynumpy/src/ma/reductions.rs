//! Sums, means and other functions that combine the elements that are not masked.

use super::operators::update;
use super::ufunc::single;
use super::{MaskedArray, MaskedLike, fill_values, masks};
use crate::args::{Accumulate, Axes, IntoAxes, IntoInteger, Reduce, Var, options::accept};
use crate::error::Result;
use crate::ufunc as plain;
use crate::{Array, Kind, calls};
use rustynumpy_core as engine;

// ---- Inside of the module

/// `_check_mask_axis(mask, axis, keepdims)`: what is masked if every element was.
fn reduced_mask(array: &MaskedArray, options: &Reduce) -> engine::Result<Option<Array>> {
    let Some(mask) = array.known_mask() else {
        return Ok(None);
    };
    let options = Reduce {
        axis: options.axis.clone(),
        keepdims: options.keepdims,
        ..Reduce::default()
    };
    Ok(Some(crate::all(mask, options)?))
}

/// A result, of whose mask nothing is left if it has no dimensions and is not masked.
fn finished(result: Array, mask: Option<Array>) -> engine::Result<MaskedArray> {
    match result.ndim() {
        0 => single(result, mask),
        _ => Ok(MaskedArray::from_parts(result, mask)),
    }
}

/// The largest or smallest elements.
fn extremum(array: &MaskedArray, is_maximum: bool, options: Reduce) -> engine::Result<MaskedArray> {
    let (name, ufunc) = match is_maximum {
        true => ("max", &plain::MAXIMUM),
        false => ("min", &plain::MINIMUM),
    };
    options.only(name, &["keepdims"])?;
    let mask = reduced_mask(array, &options)?;
    let elements = filled_with_extremum(array, is_maximum)?;
    let mut result = calls::reduce(ufunc.engine(), &elements, &options)?;
    if let Some(mask) = &mask
        && result.ndim() > 0
    {
        result = masks::filled(&result, mask, &fill_values::default(&result.dtype())?)?;
    }
    finished(result, mask)
}

/// The elements, and in place of the masked ones those that no maximum or minimum is.
pub fn filled_with_extremum(array: &MaskedArray, smallest: bool) -> engine::Result<Array> {
    let fill_value = fill_values::extremum(&array.dtype(), smallest)?;
    Ok(array.filled(fill_value)?)
}

/// `np.ma.count`, for the options of other reductions.
fn count_along(array: &MaskedArray, axis: &Axes, keepdims: bool) -> engine::Result<Array> {
    if array.ndim() == 0 && array.known_mask().is_none() {
        // The functions that add elements up are not as strict.
        if let Some(&axis) = axis
            .list()
            .and_then(|axes| axes.iter().find(|&&axis| axis != 0))
        {
            return Err(engine::Error::axis(axis, 0));
        }
    }
    let mask = masks::inverted(&array.full_mask()?)?;
    let options = Reduce::new().axis(axis.clone()).keepdims(keepdims);
    Ok(crate::sum(mask, options.dtype(crate::intp))?)
}

/// `sum * 1.0 / count`
fn quotient(sum: MaskedArray, count: &Array) -> Result<MaskedArray> {
    if sum.ndim() == 0 {
        let mean = crate::divide(crate::multiply(sum.data(), 1.0)?, count)?;
        return Ok(MaskedArray::from_parts(mean, sum.known_mask().cloned()));
    }
    super::divide(super::multiply(sum, 1.0)?, count)
}

// ---- The methods

/// # Reductions
///
/// They only use the elements that are not masked. If there are none, the result is masked.
impl MaskedArray {
    /// `m.count(axis)`: how many elements are not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
    /// assert_eq!(m.count(())?, 3);
    /// assert_eq!(m.count(0)?, [2, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, or for options other than `axis` and `keepdims`.
    #[track_caller]
    pub fn count(&self, options: impl Into<Reduce>) -> Result<Array> {
        let options = options.into();
        options.only("count", &["keepdims"])?;
        Ok(count_along(self, &options.axis, options.keepdims)?)
    }

    /// `m.sum(axis)`: the sum of the elements that are not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, true]])?;
    /// assert_eq!(m.sum(())?, 4);
    /// assert_eq!(m.sum(0)?, [Some(4), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, the elements cannot be added, or for options other than `axis`,
    /// `keepdims` and `dtype`.
    #[track_caller]
    pub fn sum(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("sum", &["keepdims", "dtype"])?;
        let mask = reduced_mask(self, &options)?;
        Ok(finished(crate::sum(self.filled(0)?, options)?, mask)?)
    }

    /// `m.prod(axis)`: the product of the elements that are not masked.
    ///
    /// # Errors
    /// As for [`sum`](Self::sum).
    #[doc(alias = "product")]
    #[track_caller]
    pub fn prod(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("prod", &["keepdims", "dtype"])?;
        let mask = reduced_mask(self, &options)?;
        Ok(finished(crate::prod(self.filled(1)?, options)?, mask)?)
    }

    /// `m.cumsum(axis)`: the sums of all elements up to each one. Masked elements count as 0, and
    /// stay masked. Without an axis, the array is flattened.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// assert_eq!(m.cumsum(())?, [Some(1), None, Some(4)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, or the elements cannot be added.
    #[track_caller]
    pub fn cumsum(&self, options: impl Into<Accumulate>) -> Result<MaskedArray> {
        self.with_mask_of(crate::cumsum(self.filled(0)?, options)?)
    }

    /// `m.cumprod(axis)`: the products of all elements up to each one. Masked elements count as 1,
    /// and stay masked. Without an axis, the array is flattened.
    ///
    /// # Errors
    /// If the axis does not exist, or the elements cannot be multiplied.
    #[track_caller]
    pub fn cumprod(&self, options: impl Into<Accumulate>) -> Result<MaskedArray> {
        self.with_mask_of(crate::cumprod(self.filled(1)?, options)?)
    }

    /// The mask of this array for as many elements, which may be flattened.
    fn with_mask_of(&self, data: Array) -> Result<MaskedArray> {
        let mask = match self.known_mask() {
            Some(mask) => Some(mask.reshape(data.shape())?.into_owned()),
            None => None,
        };
        Ok(MaskedArray::from_parts(data, mask))
    }

    /// `m.mean(axis)`: the arithmetic mean of the elements that are not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1.0, 2.0], [3.0, 4.0]], [[false, true], [false, true]])?;
    /// assert_eq!(m.mean(())?, 2.0);
    /// assert_eq!(m.mean(0)?, [Some(2.0), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// If the array has a mask, the result has the dtype `np::float64` for `np::float32`, too, and
    /// means that are NaN or infinite are masked, unless there is only one.
    ///
    /// # Errors
    /// If the axis does not exist, the elements are no numbers, or for options other than `axis`,
    /// `keepdims` and `dtype`.
    #[track_caller]
    pub fn mean(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let mut options = options.into();
        options.only("mean", &["keepdims", "dtype"])?;
        if self.known_mask().is_none() {
            return Ok(self.derive(crate::mean(self.data(), options)?, None));
        }
        let kind = self.dtype().kind();
        let is_half = self.dtype() == crate::float16 && !options.dtype.is_given();
        if is_half {
            options = options.dtype(crate::float32);
        } else if !options.dtype.is_given() && (kind.is_integer() || kind == Kind::Bool) {
            options = options.dtype(crate::float64);
        }
        let count = count_along(self, &options.axis, options.keepdims)?;
        let sum = self.sum(options)?;
        let mean = match count.ndim() == 0 && !count.truth()? {
            true => MaskedArray::from_parts(sum.data().clone(), Some(crate::array(true))),
            false => quotient(sum, &count)?,
        };
        match is_half {
            true => mean.astype(crate::float16),
            false => Ok(mean),
        }
    }

    /// `m.anom(axis, dtype)`: the differences to the mean along an axis.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.0, 2.0, 3.0], [false, false, true])?;
    /// assert_eq!(m.anom(())?, [Some(-0.5), Some(0.5), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, or the elements are no numbers.
    #[doc(alias = "anomalies")]
    #[track_caller]
    pub fn anom(&self, options: impl Into<Accumulate>) -> Result<MaskedArray> {
        let options = options.into();
        let axis = options.axis.one(None)?;
        let mean = self.mean(Reduce {
            axis: options.axis,
            dtype: options.dtype,
            ..Reduce::default()
        })?;
        match axis {
            None | Some(0) => super::subtract(self, mean),
            Some(axis) => super::subtract(
                self,
                mean.both(|a| Ok(crate::expand_dims(a, axis)?.into_owned()))?,
            ),
        }
    }

    /// `m.var(axis, ddof)`: the variance of the elements that are not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.0, 2.0, 3.0, 9.0], [false, false, false, true])?;
    /// assert_eq!(m.var(())?, 2.0 / 3.0);
    /// assert_eq!(m.var(np::Var::new().ddof(1))?, 1.0);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The result is masked if there are not more than `ddof` elements.
    ///
    /// # Errors
    /// If the axis does not exist, the elements are no numbers, or for the options `initial` and
    /// `where`.
    #[track_caller]
    pub fn var(&self, options: impl Into<Var>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("var")?;
        accept("var", options.where_.as_ref().map(|_| "where"))?;
        let Some(mask) = self.known_mask() else {
            let variance = crate::var(self.data(), options)?;
            return Ok(match self.dtype().kind() {
                Kind::SignedInteger | Kind::UnsignedInteger | Kind::Float => {
                    self.derive(variance, None)
                }
                _ => variance.into(),
            });
        };
        let sum = Reduce::new()
            .axis(options.axis.clone())
            .keepdims(options.keepdims);
        let count = count_along(self, &options.axis, options.keepdims)?;
        let freedom = crate::subtract(count, crate::array(options.ddof))?;
        let distance = match options.mean {
            Some(mean) => super::subtract(self, mean)?,
            None => {
                let mean = Reduce {
                    axis: options.axis,
                    dtype: options.dtype,
                    ..Reduce::new().keepdims(true)
                };
                super::subtract(self, self.mean(mean)?)?
            }
        };
        let squares = match self.dtype().kind() {
            Kind::Complex => super::absolute(distance)?.pow(2),
            _ => super::multiply(&distance, &distance)?,
        };
        let variance = super::divide(squares.sum(sum.clone())?, &freedom)?;
        if variance.ndim() == 0 {
            return Ok(variance);
        }
        let mask = crate::all(mask, sum)?;
        let mask = masks::union(Some(mask), Some(crate::less_equal(freedom, 0)?))?;
        let mask = mask.map(masks::shrunk).transpose()?.flatten();
        Ok(self.derive(variance.data().clone(), mask))
    }

    /// `m.std(axis, ddof)`: the standard deviation of the elements that are not masked, which is the
    /// square root of the [variance](Self::var).
    ///
    /// # Errors
    /// As for [`var`](Self::var).
    #[track_caller]
    pub fn std(&self, options: impl Into<Var>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("std")?;
        accept("std", options.where_.as_ref().map(|_| "where"))?;
        super::sqrt(self.var(options)?)
    }

    /// `m.min(axis)`: the smallest element that is not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[true, true], [false, true]])?;
    /// assert_eq!(m.min(())?, 3);
    /// assert_eq!(m.min(0)?, [Some(3), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, there are no elements, they cannot be compared, or for options
    /// other than `axis` and `keepdims`.
    #[track_caller]
    pub fn min(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        Ok(extremum(self, false, options.into())?)
    }

    /// `m.max(axis)`: the largest element that is not masked.
    ///
    /// # Errors
    /// As for [`min`](Self::min).
    #[track_caller]
    pub fn max(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        Ok(extremum(self, true, options.into())?)
    }

    /// `m.ptp(axis)`: the difference between the largest and the smallest element.
    ///
    /// # Errors
    /// As for [`min`](Self::min).
    #[track_caller]
    pub fn ptp(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("ptp", &["keepdims"])?;
        let mut range = self.max(options.clone())?;
        let min = self.min(options)?;
        update(&plain::SUBTRACT, &mut range, &min.argument(), 0)?;
        Ok(range)
    }

    /// `m.any(axis)`: whether any element is true that is not masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([false, true], [false, true])?;
    /// assert!(!m.any(())?.truth()?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, or for options other than `axis` and `keepdims`.
    #[track_caller]
    pub fn any(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("any", &["keepdims"])?;
        let mask = reduced_mask(self, &options)?;
        Ok(finished(crate::any(self.filled(false)?, options)?, mask)?)
    }

    /// `m.all(axis)`: whether all elements are true that are not masked. If all of them are masked,
    /// so is the result.
    ///
    /// # Errors
    /// If the axis does not exist, or for options other than `axis` and `keepdims`.
    #[track_caller]
    pub fn all(&self, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let options = options.into();
        options.only("all", &["keepdims"])?;
        let mask = reduced_mask(self, &options)?;
        Ok(finished(crate::all(self.filled(true)?, options)?, mask)?)
    }

    /// `m.argmin(axis)`: the index of the smallest element that is not masked. If all are masked, it
    /// is 0.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([3, 1, 2], [false, true, false])?;
    /// assert_eq!(m.argmin(())?, 2);
    /// assert_eq!(m.argmax(())?, 0);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// To let the masked elements count as another value, use [`filled`](Self::filled).
    ///
    /// # Errors
    /// If the axis does not exist, there are no elements, they cannot be compared, or for options
    /// other than `axis` and `keepdims`.
    #[track_caller]
    pub fn argmin(&self, options: impl Into<Reduce>) -> Result<Array> {
        filled_with_extremum(self, false)?.argmin(options)
    }

    /// `m.argmax(axis)`: the index of the largest element that is not masked. If all are masked, it is
    /// 0.
    ///
    /// # Errors
    /// As for [`argmin`](Self::argmin).
    #[track_caller]
    pub fn argmax(&self, options: impl Into<Reduce>) -> Result<Array> {
        filled_with_extremum(self, true)?.argmax(options)
    }

    /// `m.round(decimals)`: the elements, rounded to some decimals. `()` stands for 0.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.234, 5.678], [false, true])?;
    /// assert_eq!(m.round(1)?, [Some(1.2), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the elements are no numbers.
    #[track_caller]
    pub fn round(&self, decimals: impl IntoInteger) -> Result<MaskedArray> {
        let data = crate::round(self.data(), decimals)?;
        Ok(self.derive(data, self.known_mask().cloned()))
    }
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($Options:ident) -> $Output:ident: $what:literal;)*) => {$(
        #[doc = concat!("`np.ma.", stringify!($name), "(a, axis, ...)`: ", $what, " See [`MaskedArray::",
            stringify!($name), "`].")]
        ///
        $(#[$doc])*
        /// # Errors
        /// As for the method.
        #[track_caller]
        pub fn $name(a: impl MaskedLike, options: impl Into<$Options>) -> Result<$Output> {
            a.argument().into_masked_array().$name(options)
        }
    )*};
}

functions! {
    all(Reduce) -> MaskedArray: "whether all elements are true that are not masked.";
    anom(Accumulate) -> MaskedArray: "the differences to the mean.";
    any(Reduce) -> MaskedArray: "whether any element is true that is not masked.";
    argmax(Reduce) -> Array: "the index of the largest element that is not masked.";
    argmin(Reduce) -> Array: "the index of the smallest element that is not masked.";
    count(Reduce) -> Array: "how many elements are not masked.";
    cumprod(Accumulate) -> MaskedArray: "the products of all elements up to each one.";
    cumsum(Accumulate) -> MaskedArray: "the sums of all elements up to each one.";
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::ma::max([Some(1), None, Some(3)], ())?, 3);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    max(Reduce) -> MaskedArray: "the largest element that is not masked.";
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::ma::mean([Some(1.0), None, Some(4.0)], ())?, 2.5);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    mean(Reduce) -> MaskedArray: "the mean of the elements that are not masked.";
    min(Reduce) -> MaskedArray: "the smallest element that is not masked.";
    prod(Reduce) -> MaskedArray: "the product of the elements that are not masked.";
    ptp(Reduce) -> MaskedArray: "the difference between the largest and the smallest element.";
    std(Var) -> MaskedArray: "the standard deviation of the elements that are not masked.";
    sum(Reduce) -> MaskedArray: "the sum of the elements that are not masked.";
    var(Var) -> MaskedArray: "the variance of the elements that are not masked.";
}

pub use self::{anom as anomalies, max as amax, min as amin, prod as product};

/// `np.ma.round(a, decimals)`: the elements, rounded to some decimals. See [`MaskedArray::round`].
///
/// # Errors
/// If the elements are no numbers.
#[track_caller]
pub fn round(a: impl MaskedLike, decimals: impl IntoInteger) -> Result<MaskedArray> {
    a.argument().into_masked_array().round(decimals)
}

pub use self::round as around;

/// `np.ma.count_masked(arr, axis)`: how many elements are masked.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, true]])?;
/// assert_eq!(np::ma::count_masked(&m, ())?, 2);
/// assert_eq!(np::ma::count_masked(&m, 0)?, [0, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the axis does not exist.
#[track_caller]
pub fn count_masked(arr: impl MaskedLike, axis: impl IntoAxes) -> Result<Array> {
    let mask = arr.argument().full_mask()?;
    crate::sum(mask, Reduce::new().axis(axis))
}
