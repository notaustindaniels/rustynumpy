//! Masks: arrays of booleans that say which elements are missing.
//!
//! The mask of an array with fields has the same fields, each of them with booleans. The
//! functions here see such a mask as one of plain booleans with another axis at the end, which
//! goes along the fields.

use super::MaskedLike;
use crate::args::{IntoIndex, IntoShape, NewAxis, Operand, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, Elements, Ellipsis, IntoDType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::{Casting, Error};

// ---- Inside of the module

/// The dtype of the mask for elements of a dtype.
pub fn dtype_for(dtype: &DType) -> engine::Result<DType> {
    if dtype.names().is_none() {
        return Ok(crate::bool_);
    }
    let fields = dtype.fields().into_iter().map(|field| {
        let mask = match field.dtype.subdtype() {
            Some((base, shape)) => DType::subarray(dtype_for(&base)?, shape)?,
            None => dtype_for(&field.dtype)?,
        };
        Ok((field.name, mask))
    });
    Ok(crate::dtype(fields.collect::<engine::Result<Vec<_>>>()?)?)
}

/// A mask for arrays of this shape and dtype that does not mask anything. This takes no memory.
pub fn nothing(shape: &[isize], dtype: &DType) -> engine::Result<Array> {
    let element = Array::zeroed(&[], &dtype_for(dtype)?)?;
    Ok(calls::broadcast_to(&element, shape)?.into_owned())
}

/// A single element of a mask with this dtype, all of whose fields are true.
pub fn everything(dtype: &DType) -> engine::Result<Array> {
    converted(&crate::array(true), dtype)
}

/// The mask, or one that does not mask anything.
pub fn full(mask: Option<&Array>, data: &ArrayView<'_>) -> engine::Result<Array> {
    match mask {
        Some(mask) => Ok(mask.clone()),
        None => nothing(&data.raw().shape, &data.dtype()),
    }
}

/// The mask as plain booleans: those of the fields are along the last axis.
fn flags<'a>(mask: &ArrayView<'a>) -> engine::Result<ArrayView<'a>> {
    match mask.dtype().names() {
        None => Ok(mask.clone()),
        Some(_) => {
            let elements = calls::get(mask, &(Ellipsis, NewAxis).into_index())?;
            calls::view_as(&elements, &crate::bool_)
        }
    }
}

/// The opposite of [`flags`], for a mask with this dtype.
fn from_flags(flags: Array, dtype: &DType) -> engine::Result<Array> {
    if dtype.names().is_none() {
        return Ok(flags);
    }
    let flags = calls::copy(&flags, None, engine::Order::C)?;
    let elements = calls::view_as(&flags, dtype)?;
    Ok(calls::get(&elements, &(Ellipsis, 0).into_index())?.into_owned())
}

/// Whether anything is masked.
pub fn any(mask: impl ArrayLike) -> engine::Result<bool> {
    flags(&mask.asarray())?.any_true()
}

/// Whether everything is masked.
pub fn all(mask: impl ArrayLike) -> engine::Result<bool> {
    let flags = flags(&mask.asarray())?;
    Ok(calls::count_nonzero(&flags)? == flags.size())
}

/// Whether all fields of each element are masked. Without fields, this is the mask.
pub fn of_records(mask: &Array) -> engine::Result<Array> {
    match mask.dtype().names() {
        None => Ok(mask.clone()),
        Some(_) => Ok(crate::all(flags(mask)?, -1)?),
    }
}

/// Whether any field of each element is masked. Without fields, this is the mask.
pub fn of_any_field(mask: &Array) -> engine::Result<Array> {
    match mask.dtype().names() {
        None => Ok(mask.clone()),
        Some(_) => Ok(crate::any(flags(mask)?, -1)?),
    }
}

/// `mask` if it masks anything, or else nothing. Masks with fields stay as they are.
pub fn shrunk(mask: Array) -> engine::Result<Option<Array>> {
    Ok((mask.dtype().names().is_some() || any(&mask)?).then_some(mask))
}

/// `a | b`, where the masks have the same dtype.
pub fn either(a: impl ArrayLike, b: impl ArrayLike) -> engine::Result<Array> {
    let (a, b) = (a.asarray(), b.asarray());
    let dtype = a.dtype();
    if dtype != b.dtype() {
        return Err(Error::value(format!(
            "Incompatible dtypes '{dtype}'<>'{}'",
            b.dtype()
        )));
    }
    let either = crate::logical_or(flags(&a)?, flags(&b)?)?;
    from_flags(either, &dtype)
}

/// The union of two masks, one of which may not be there.
pub fn union(a: Option<Array>, b: Option<Array>) -> engine::Result<Option<Array>> {
    match (a, b) {
        (Some(a), Some(b)) => either(&a, &b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

/// `~mask`
pub fn inverted(mask: impl ArrayLike) -> engine::Result<Array> {
    let mask = mask.asarray();
    from_flags(crate::logical_not(flags(&mask)?)?, &mask.dtype())
}

/// Converts an array to a mask with this dtype. If only the mask has fields, each boolean counts
/// for all of them.
pub fn converted(mask: impl ArrayLike, dtype: &DType) -> engine::Result<Array> {
    let mask = mask.asarray();
    let given = mask.dtype();
    if given == *dtype {
        return Ok(mask.into_owned());
    }
    if given.names().is_some() || dtype.names().is_none() {
        return Ok(mask.astype(dtype)?);
    }
    let mut shape = mask.raw().shape.clone();
    shape.push(dtype.itemsize() as isize);
    let mask = mask.astype(crate::bool_)?;
    let single = calls::get(&mask, &(Ellipsis, NewAxis).into_index())?;
    from_flags(calls::broadcast_to(&single, &shape)?.into_owned(), dtype)
}

/// The elements with `fill_value` in place of the masked ones.
pub fn filled(
    data: &ArrayView<'_>,
    mask: &ArrayView<'_>,
    fill_value: &Array,
) -> engine::Result<Array> {
    if !any(mask)? {
        return Ok(data.to_owned());
    }
    let mut result = data.duplicate()?;
    replace(&mut *result.elements_mut()?, mask, fill_value)?;
    Ok(result)
}

/// Replaces the masked elements, field by field.
fn replace(
    data: &mut Elements<'_>,
    mask: &ArrayView<'_>,
    fill_value: &ArrayView<'_>,
) -> engine::Result<()> {
    let dtype = data.dtype();
    let Some(names) = dtype.names() else {
        let fill_value = Operand::Borrowed(fill_value);
        return calls::copy_to(data, &fill_value, Casting::Unsafe, Some(mask));
    };
    for name in names {
        let (mask, fill_value) = (mask.field(name)?, fill_value.field(name)?);
        replace(&mut *data.field_mut(name)?, &mask, &fill_value)?;
    }
    Ok(())
}

// ---- The functions of NumPy

/// `np.ma.getmask(a)`: which elements are masked, or `None` (`np.ma.nomask` in Python) if the
/// array does not have a mask.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 3], 2)?;
/// assert_eq!(np::ma::getmask(&m).unwrap(), [false, true, false]);
/// assert!(np::ma::getmask([1, 2, 3]).is_none());
/// # Ok::<(), np::Error>(())
/// ```
///
/// A structured array always has a mask. [`getmaskarray`] and [`MaskedArray::mask`](super::MaskedArray::mask) return an array
/// for all others, too.
pub fn getmask(a: impl MaskedLike) -> Option<Array> {
    let a = a.argument();
    match a.source() {
        Some(array) if array.dtype().names().is_some() => Some(array.mask()),
        _ => a.mask().cloned(),
    }
}

/// `np.ma.getmaskarray(arr)`: which elements are masked. All of it is false if the array does not
/// have a mask.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn getmaskarray(arr: impl MaskedLike) -> Result<Array> {
    Ok(arr.argument().full_mask()?)
}

/// `np.ma.is_mask(m)`: whether an array has the dtype of a mask, `np::bool_`.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::ma::is_mask([true, false]));
/// assert!(!np::ma::is_mask([1, 0]));
/// ```
pub fn is_mask(m: impl ArrayLike) -> bool {
    m.asarray().dtype().kind() == Kind::Bool
}

options! {
    /// Options of [`np::ma::make_mask`](make_mask). `shrink` can also be given directly.
    MakeMask from value(shrink: bool) {
        /// `shrink=`: whether there is no mask if nothing is masked.
        shrink: value(bool) = true;
        /// `dtype=`: the dtype of the mask, or one that [`make_mask_descr`] accepts.
        dtype: dtype;
    }
}

/// `np.ma.make_mask(m, shrink, dtype)`: a mask from an array, whose elements that are not 0 are
/// masked, as well as those that are already. There is none if nothing is masked.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::make_mask([0, 1, 2], ())?.unwrap(), [false, true, true]);
/// assert!(np::ma::make_mask([0, 0, 0], ())?.is_none());
/// assert!(np::ma::make_mask([0, 0, 0], false)?.is_some());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be converted to booleans.
#[track_caller]
pub fn make_mask(m: impl MaskedLike, options: impl Into<MakeMask>) -> Result<Option<Array>> {
    let options = options.into();
    let dtype = dtype_for(options.dtype.get()?.unwrap_or(&crate::bool_))?;
    let m = m.argument();
    if m.data().dtype().names().is_some() && dtype.names().is_none() {
        return Ok(Some(crate::ones(m.data().shape(), dtype)?));
    }
    let mask = converted(
        &m.filled(Some(&Operand::View(crate::array(true).into())))?,
        &dtype,
    )?;
    Ok(match options.shrink {
        true => shrunk(mask)?,
        false => Some(mask),
    })
}

/// `np.ma.make_mask_none(newshape, dtype)`: a mask that does not mask anything. If the dtype has
/// fields, so has the mask.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::make_mask_none(3, ())?, [false, false, false]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a dimension is negative, or there is no such dtype.
#[track_caller]
pub fn make_mask_none(newshape: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(crate::bool_);
    crate::zeros(&newshape.into_shape().0[..], dtype_for(&dtype)?)
}

/// `np.ma.make_mask_descr(ndtype)`: the dtype of the mask for an array with this dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::make_mask_descr(np::float64)?, np::bool_);
/// let mask = np::ma::make_mask_descr([("x", "f8"), ("name", "U10")])?;
/// assert_eq!(mask, np::dtype([("x", "?"), ("name", "?")])?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such dtype.
#[track_caller]
pub fn make_mask_descr(ndtype: impl IntoDType) -> Result<DType> {
    let dtype = ndtype.into_dtype()?.unwrap_or(crate::float64);
    Ok(dtype_for(&dtype)?)
}

/// A mask that may be missing: an array, or an `Option<Array>` like the result of [`getmask`].
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a mask",
    label = "expected an array or an `Option<Array>`"
)]
pub trait OptionalMask {
    #[doc(hidden)]
    fn optional_mask(&self) -> Option<Array>;
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike + ?Sized> OptionalMask for T {
    fn optional_mask(&self) -> Option<Array> {
        Some(self.operand().into_array())
    }
}

impl OptionalMask for Option<Array> {
    fn optional_mask(&self) -> Option<Array> {
        self.clone()
    }
}

impl OptionalMask for &Option<Array> {
    fn optional_mask(&self) -> Option<Array> {
        (*self).clone()
    }
}

options! {
    /// Options of [`np::ma::mask_or`](mask_or). `shrink` can also be given directly.
    MaskOr from value(shrink: bool) {
        /// `shrink=`: whether there is no mask if nothing is masked.
        shrink: value(bool) = true;
    }
}

/// `np.ma.mask_or(m1, m2, shrink)`: what one of two masks masks, or both. There is no mask if
/// nothing is masked.
///
/// ```
/// # use rustynumpy as np;
/// let mask = np::ma::mask_or([false, true, false], [false, false, true], ())?;
/// assert_eq!(mask.unwrap(), [false, true, true]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the masks have different fields, or shapes that do not fit together.
#[track_caller]
pub fn mask_or(
    m1: impl OptionalMask,
    m2: impl OptionalMask,
    options: impl Into<MaskOr>,
) -> Result<Option<Array>> {
    let mask = match (m1.optional_mask(), m2.optional_mask()) {
        (Some(m1), Some(m2)) => either(&m1, &m2)?,
        (Some(mask), None) | (None, Some(mask)) => {
            let dtype = dtype_for(&mask.dtype())?;
            converted(&mask, &dtype)?
        }
        (None, None) => return Ok(None),
    };
    Ok(match options.into().shrink {
        true => shrunk(mask)?,
        false => Some(mask),
    })
}

/// `np.ma.flatten_mask(mask)`: the booleans of a mask with fields, one field after the other.
///
/// ```
/// # use rustynumpy as np;
/// let mut mask = np::zeros(2, [("a", "?"), ("b", "?")])?;
/// mask.field_mut("b")?.set(0, true)?;
/// assert_eq!(np::ma::flatten_mask(&mask)?, [false, false, true, false]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be converted to booleans.
#[track_caller]
pub fn flatten_mask(mask: impl ArrayLike) -> Result<Array> {
    fn flat(mask: &ArrayView<'_>) -> engine::Result<Array> {
        let dtype = mask.dtype();
        let Some(names) = dtype.names() else {
            return Ok(mask.ravel()?.astype(crate::bool_)?);
        };
        let parts = names.iter().map(|name| flat(&mask.field(name)?));
        Ok(crate::concatenate(
            parts.collect::<engine::Result<Vec<_>>>()?,
            0,
        )?)
    }
    Ok(flat(&mask.asarray())?)
}

/// `np.ma.is_masked(x)`: whether any element is masked.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::ma::is_masked(np::ma::masked_equal([1, 2, 3], 2)?)?);
/// assert!(!np::ma::is_masked(np::ma::masked_equal([1, 2, 3], 4)?)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn is_masked(x: impl MaskedLike) -> Result<bool> {
    match x.argument().mask() {
        Some(mask) => Ok(any(mask)?),
        None => Ok(false),
    }
}

/// `np.ma.isMaskedArray(x)`: whether something is a [`MaskedArray`](super::MaskedArray), for functions that accept
/// anything [`MaskedLike`].
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::ma::isMaskedArray(np::ma::zeros(2, ())?));
/// assert!(!np::ma::isMaskedArray(np::zeros(2, ())?));
/// # Ok::<(), np::Error>(())
/// ```
#[doc(alias = "isMA")]
#[allow(non_snake_case)]
pub fn isMaskedArray(x: impl MaskedLike) -> bool {
    x.argument().source().is_some()
}

pub use self::isMaskedArray as isMA;
pub use self::isMaskedArray as isarray;
