//! Unique elements, and sets, in which all masked elements count as one.

use super::{MaskedArray, MaskedLike, concatenate, masks};
use crate::error::Result;
use crate::{Array, ArrayLike as _, IsIn, SetOperation, calls};
use rustynumpy_core as engine;

// ---- Inside of the module

/// The elements that are not masked, and whether there are others.
struct Elements {
    values: Array,
    has_masked: bool,
}

impl Elements {
    fn new(a: impl MaskedLike) -> Result<Elements> {
        let a = a.argument().into_masked_array();
        let has_masked = match a.known_mask() {
            Some(mask) => masks::any(masks::of_records(mask)?)?,
            None => false,
        };
        Ok(Elements {
            values: a.compressed()?,
            has_masked,
        })
    }
}

/// The elements, and a masked one after them, if there is one.
fn with_masked(values: Array, has_masked: bool) -> engine::Result<MaskedArray> {
    if !has_masked {
        return Ok(values.into());
    }
    let last = Array::zeroed(&[1], &values.dtype())?;
    let mask = crate::concatenate((crate::zeros_like(&values, crate::bool_)?, [true]), ())?;
    let data = crate::concatenate((values, last), ())?;
    Ok(MaskedArray::from_parts(data, Some(mask)))
}

// ---- The functions of NumPy

/// `np.ma.unique(ar1)`: the different elements, sorted. If there are masked ones, a single one of them
/// is at the end.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([3, 1, 2, 1, 5], [false, false, false, true, true])?;
/// assert_eq!(np::ma::unique(&m)?, [Some(1), Some(2), Some(3), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `return_index` or `return_inverse` this is [`np::ma::unique_all`](unique_all). A complex NaN
/// comes before the masked element, unlike in NumPy.
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn unique(ar1: impl MaskedLike) -> Result<MaskedArray> {
    let found = Elements::new(ar1)?;
    Ok(with_masked(
        crate::unique(found.values, ())?,
        found.has_masked,
    )?)
}

/// `np.ma.unique(ar1, return_index=True, return_inverse=True)`: the different elements, the first
/// index of each of them, and the indices that make the flattened array out of them.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([3, 1, 2, 1, 5], [false, false, false, true, true])?;
/// let (values, index, inverse) = np::ma::unique_all(&m)?;
/// assert_eq!(values, [Some(1), Some(2), Some(3), None]);
/// assert_eq!(index, [1, 2, 0, 3]);
/// assert_eq!(inverse, [2, 0, 1, 3, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn unique_all(ar1: impl MaskedLike) -> Result<(MaskedArray, Array, Array)> {
    let ar1 = ar1.argument().into_masked_array();
    let mask = masks::of_records(&ar1.full_mask()?)?.flatten()?;
    let masked_places = crate::flatnonzero(&mask)?;
    let valid_places = crate::flatnonzero(crate::logical_not(&mask)?)?;
    let options = crate::Unique::new().equal_nan(true);
    let found = crate::unique_all(ar1.compressed()?, options)?;

    let mut index = valid_places.get(&found.indices)?.into_owned();
    // The masked element is the last one.
    let mut inverse = crate::full(mask.shape(), found.values.size(), crate::intp)?;
    inverse.set(&valid_places, &found.inverse_indices)?;
    if masked_places.size() > 0 {
        index = crate::concatenate((index, masked_places.get(..1)?), ())?;
    }
    let values = with_masked(found.values, masked_places.size() > 0)?;
    Ok((values, index, inverse))
}

/// `np.ma.intersect1d(ar1, ar2, assume_unique)`: the elements that are in both arrays, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::intersect1d([Some(3), None, Some(1)], [Some(1), None], ())?, [Some(1), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn intersect1d(
    ar1: impl MaskedLike,
    ar2: impl MaskedLike,
    options: impl Into<SetOperation>,
) -> Result<MaskedArray> {
    let (a, b) = (Elements::new(ar1)?, Elements::new(ar2)?);
    let values = crate::intersect1d(a.values, b.values, options)?;
    Ok(with_masked(values, a.has_masked && b.has_masked)?)
}

/// `np.ma.setxor1d(ar1, ar2, assume_unique)`: the elements that are in exactly one of the arrays,
/// sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::setxor1d([Some(3), None, Some(1)], [1, 2], ())?, [Some(2), Some(3), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn setxor1d(
    ar1: impl MaskedLike,
    ar2: impl MaskedLike,
    options: impl Into<SetOperation>,
) -> Result<MaskedArray> {
    let (a, b) = (Elements::new(ar1)?, Elements::new(ar2)?);
    let values = crate::setxor1d(a.values, b.values, options)?;
    Ok(with_masked(values, a.has_masked != b.has_masked)?)
}

/// `np.ma.union1d(ar1, ar2)`: the elements that are in at least one of the arrays, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::union1d([Some(3), None], [1, 3])?, [Some(1), Some(3), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn union1d(ar1: impl MaskedLike, ar2: impl MaskedLike) -> Result<MaskedArray> {
    unique(concatenate(
        (
            ar1.argument().into_masked_array(),
            ar2.argument().into_masked_array(),
        ),
        None,
    )?)
}

/// `np.ma.setdiff1d(ar1, ar2, assume_unique)`: the elements of the first array that are not in the
/// second one, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::setdiff1d([Some(3), None, Some(1)], [1, 2], ())?, [Some(3), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `assume_unique`, they stay in the order that they have.
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn setdiff1d(
    ar1: impl MaskedLike,
    ar2: impl MaskedLike,
    options: impl Into<SetOperation>,
) -> Result<MaskedArray> {
    let options = options.into();
    let ar1 = match options.assume_unique {
        true => ar1.argument().into_masked_array().ravel()?,
        false => unique(ar1)?,
    };
    let is_other = !is_in(&ar1, &Elements::new(ar2)?, options.assume_unique)?;
    ar1.get(is_other)
}

/// `np.ma.isin(element, test_elements, assume_unique, invert)`: which elements of the first array are
/// in the second one. The result is masked for masked elements, if the second array has some, too.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 3], 3)?;
/// assert_eq!(np::ma::isin(&m, [2, 3], ())?, [false, true, false]);
/// assert_eq!(np::ma::isin(&m, [Some(2), None], ())?, [Some(false), Some(true), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If there is a masked one among the `test_elements`, NumPy also masks the result for the largest
/// element, just because these two are neighbours after sorting. That does not happen here.
///
/// # Errors
/// If the elements cannot be compared.
#[doc(alias = "in1d")]
#[track_caller]
pub fn isin(
    element: impl MaskedLike,
    test_elements: impl MaskedLike,
    options: impl Into<IsIn>,
) -> Result<MaskedArray> {
    let (element, options) = (element.argument().into_masked_array(), options.into());
    let test_elements = Elements::new(test_elements)?;
    let is_in = is_in(&element, &test_elements, options.assume_unique)?;
    let result = if options.invert { !is_in } else { is_in };
    let mask = match element.known_mask() {
        Some(mask) if test_elements.has_masked => Some(masks::of_records(mask)?),
        _ => None,
    };
    Ok(MaskedArray::from_parts(result, mask))
}

/// Whether the elements are among others. A masked one is if there is a masked one.
fn is_in(element: &MaskedArray, test_elements: &Elements, assume_unique: bool) -> Result<Array> {
    let options = IsIn::new().assume_unique(assume_unique);
    let mut is_in = crate::isin(element.data(), &test_elements.values, options)?;
    if let Some(mask) = element.known_mask() {
        let mask = masks::of_records(mask)?;
        let is_masked = crate::array(test_elements.has_masked);
        calls::putmask(&mut *is_in.elements_mut()?, &mask, &is_masked.operand())?;
    }
    Ok(is_in)
}
