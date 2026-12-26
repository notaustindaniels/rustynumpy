//! Products of vectors and matrices, in which masked elements count as 0.

use super::{Argument, MaskedArray, MaskedLike, masks};
use crate::args::{Number, Operand, Reduce, options::options};
use crate::error::Result;
use crate::{Array, ConvolveMode, Diagonal};
use rustynumpy_core as engine;

// ---- Inside of the module

fn with_zeros(a: &Argument<'_>) -> engine::Result<Array> {
    a.filled(Some(&Operand::Number(Number::Int(0))))
}

/// Where the elements are not masked.
fn valid(a: &Argument<'_>) -> engine::Result<Array> {
    masks::inverted(&masks::of_records(&a.full_mask()?)?)
}

/// The products, and where no product of two valid elements is part of them.
fn product(
    a: &Argument<'_>,
    b: &Argument<'_>,
    f: impl Fn(&Array, &Array) -> Result<Array>,
) -> engine::Result<MaskedArray> {
    let data = f(&with_zeros(a)?, &with_zeros(b)?)?;
    if a.mask().is_none() && b.mask().is_none() {
        return Ok(data.into());
    }
    let mask = masks::inverted(&f(&valid(a)?, &valid(b)?)?)?;
    Ok(MaskedArray::from_parts(data, Some(mask)))
}

/// `_mask_propagate(a, axis)`: masks what is in one line with a masked element.
fn with_masked_lines(a: Argument<'_>, axis: isize) -> engine::Result<MaskedArray> {
    let a = a.into_masked_array();
    let Some(mask) = a.known_mask() else {
        return Ok(a);
    };
    let lines = crate::any(mask, Reduce::new().axis(axis).keepdims(true))?;
    let mask = crate::logical_or(mask, lines)?;
    Ok(a.with_mask(Some(mask)))
}

// ---- The functions of NumPy

/// `np.ma.dot(a, b)`: the product of two matrices, or the sum of the products of two vectors, see
/// [`np::dot`](crate::dot). Products with a masked element are left out. The result is masked if none
/// is left.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::array([[1, 2], [3, 4]], [[true, false], [true, false]])?;
/// let b = np::ma::array([[1, 2], [3, 4]], [[false, false], [false, true]])?;
/// assert_eq!(np::ma::dot(&a, &b)?, [[Some(6), None], [Some(12), None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// `strict=True` is [`np::ma::dot_strict`](dot_strict).
///
/// # Errors
/// If the lengths of the axes differ, or the elements cannot be multiplied.
#[track_caller]
pub fn dot(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
    Ok(product(&a.argument(), &b.argument(), |a, b| {
        crate::dot(a, b)
    })?)
}

/// `np.ma.dot(a, b, strict=True)`: like [`dot`], but a row of `a` or a column of `b` that has a masked
/// element counts as masked completely.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::masked_equal([[1, 0], [3, 4]], 0)?;
/// assert_eq!(np::ma::dot_strict(&a, [1, 1])?, [None, Some(7)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the lengths of the axes differ, or the elements cannot be multiplied.
#[track_caller]
pub fn dot_strict(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
    let (a, b) = (a.argument(), b.argument());
    let (a_ndim, b_ndim) = (a.data().ndim(), b.data().ndim());
    if a_ndim == 0 || b_ndim == 0 {
        return Ok(product(&a, &b, |a, b| crate::dot(a, b))?);
    }
    let a = with_masked_lines(a, -1)?;
    let b = with_masked_lines(b, if b_ndim == 1 { -1 } else { -2 })?;
    dot(a, b)
}

/// `np.ma.inner(a, b)`: the sums of the products along the last axes of both arrays. Masked elements
/// count as 0, and the result has no mask.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::masked_equal([1, 2, 3], 2)?;
/// assert_eq!(np::ma::inner(&a, [1, 10, 100])?, 301);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the lengths of these axes differ, or the elements cannot be multiplied.
#[track_caller]
pub fn inner(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
    let vector =
        |a: &Argument<'_>| Ok::<_, engine::Error>(crate::atleast_1d(&with_zeros(a)?).into_owned());
    Ok(crate::inner(vector(&a.argument())?, vector(&b.argument())?)?.into())
}

pub use self::inner as innerproduct;

/// `np.ma.outer(a, b)`: the product of each element of `a` with each element of `b`, as a matrix.
/// Products with a masked element are masked.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::outer(&a, [3, 4])?, [[Some(3), Some(4)], [None, None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be multiplied.
#[track_caller]
pub fn outer(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
    let result = product(&a.argument(), &b.argument(), |a, b| crate::outer(a, b))?;
    let mask = result.known_mask().cloned().map(masks::shrunk);
    Ok(result.with_mask(mask.transpose()?.flatten()))
}

pub use self::outer as outerproduct;

options! {
    /// Options of [`np::ma::convolve`](crate::ma::convolve) and
    /// [`np::ma::correlate`](crate::ma::correlate). The mode can also be given directly.
    Convolve from value(mode: ConvolveMode) {
        /// `mode=`: which part to compute. The default is `Full` for `convolve` and `Valid` for
        /// `correlate`.
        mode: some(ConvolveMode);
        /// `propagate_mask=`: whether a sum is masked if any of its elements is, which is the
        /// default. Otherwise the masked ones count as 0, and the sum is masked if all are.
        propagate_mask: value(bool) = true;
    }
}

fn convolved(
    a: &Argument<'_>,
    v: &Argument<'_>,
    propagate_mask: bool,
    f: impl Fn(&Array, &Array) -> Result<Array>,
) -> engine::Result<MaskedArray> {
    if !propagate_mask {
        return product(a, v, f);
    }
    let (a_data, v_data) = (a.data().to_owned(), v.data().to_owned());
    let data = f(&a_data, &v_data)?;
    if a.mask().is_none() && v.mask().is_none() {
        return Ok(data.into());
    }
    let all_true = |array: &Array| crate::ones_like(array, crate::bool_);
    let mask = crate::logical_or(
        f(&a.full_mask()?, &all_true(&v_data)?)?,
        f(&all_true(&a_data)?, &v.full_mask()?)?,
    )?;
    Ok(MaskedArray::from_parts(data, Some(mask)))
}

/// `np.ma.convolve(a, v, mode, propagate_mask)`: the sums of the products of one array with the other
/// one in reverse order, see [`np::convolve`](crate::convolve).
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::masked_equal([1, 0, 2], 0)?;
/// assert_eq!(np::ma::convolve(&a, [1, 1], ())?, [Some(1), None, None, Some(2)]);
/// let options = np::ma::Convolve::new().propagate_mask(false);
/// assert_eq!(np::ma::convolve(&a, [1, 1], options)?, [1, 1, 2, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an array is empty or has more than one dimension.
#[track_caller]
pub fn convolve(
    a: impl MaskedLike,
    v: impl MaskedLike,
    options: impl Into<Convolve>,
) -> Result<MaskedArray> {
    let options = options.into();
    let mode = options.mode.unwrap_or(ConvolveMode::Full);
    let (a, v) = (a.argument(), v.argument());
    Ok(convolved(&a, &v, options.propagate_mask, |a, v| {
        crate::convolve(a, v, mode)
    })?)
}

/// `np.ma.correlate(a, v, mode, propagate_mask)`: the sums of the products of both arrays at all
/// distances, see [`np::correlate`](crate::correlate).
///
/// # Errors
/// If an array is empty or has more than one dimension.
#[track_caller]
pub fn correlate(
    a: impl MaskedLike,
    v: impl MaskedLike,
    options: impl Into<Convolve>,
) -> Result<MaskedArray> {
    let options = options.into();
    let mode = options.mode.unwrap_or(ConvolveMode::Valid);
    let (a, v) = (a.argument(), v.argument());
    Ok(convolved(&a, &v, options.propagate_mask, |a, v| {
        crate::correlate(a, v, mode)
    })?)
}

/// `np.ma.trace(a, offset, axis1, axis2)`: see [`MaskedArray::trace`].
///
/// # Errors
/// If the array has less than two dimensions, or there are no such axes.
#[track_caller]
pub fn trace(a: impl MaskedLike, options: impl Into<Diagonal>) -> Result<Array> {
    a.argument().into_masked_array().trace(options)
}

// ---- The methods

/// # Products
impl MaskedArray {
    /// `m.dot(b)`: see [`np::ma::dot`](dot).
    ///
    /// # Errors
    /// If the lengths of the axes differ, or the elements cannot be multiplied.
    #[track_caller]
    pub fn dot(&self, b: impl MaskedLike) -> Result<MaskedArray> {
        dot(self, b)
    }

    /// `m.trace(offset, axis1, axis2)`: the sum of the elements on a diagonal. Masked elements count as
    /// 0, and the result has no mask.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[true, false], [false, false]])?;
    /// assert_eq!(m.trace(())?, 4);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the array has less than two dimensions, or there are no such axes.
    #[track_caller]
    pub fn trace(&self, options: impl Into<Diagonal>) -> Result<Array> {
        self.diagonal(options)?.filled(0)?.sum(-1)
    }
}
