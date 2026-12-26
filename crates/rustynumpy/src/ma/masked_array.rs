//! The type `MaskedArray`: its parts, its elements, and how it changes.

use super::{Argument, FillValue, IntoMaskedIndex, MaskedLike, MaskedValue, fill_values, masks};
use crate::args::{Index, IntoIndex, Item, Operand, Order};
use crate::error::{Result, unwrap};
use crate::types::HasDType;
use crate::{
    Array, ArrayLike, ArrayView, DType, Element, ErrMode, IntoDType, Kind, Scalar, Value, calls,
    dims_of,
};
use rustynumpy_core as engine;
use rustynumpy_core::dtype::OpType;
use rustynumpy_core::{Casting, Error, ErrorKind};
use std::sync::LazyLock;

/// `np.ma.MaskedArray`: an array some of whose elements are missing.
///
/// It consists of an ordinary array, [`data`](Self::data), and one of booleans,
/// [`mask`](Self::mask), that are true for the elements that are missing, or not valid. The
/// functions of [`np::ma`](crate::ma) and the methods here leave these out, and have a masked
/// element as their result if there is nothing left.
///
/// ```
/// # use rustynumpy as np;
/// // -999 means that the sensor did not work.
/// let measured = np::array([[21.0, 22.0, -999.0], [23.0, -999.0, -999.0]]);
/// let t = np::ma::masked_equal(&measured, -999)?;
///
/// assert_eq!(t.mean(())?, 22.0);
/// assert_eq!(t.max(0)?, [Some(23.0), Some(22.0), None]);
/// assert_eq!((&t + 273.15).to_string(), "[[294.15 295.15 --]\n [296.15 -- --]]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Making one
///
/// [`masked_where`](super::masked_where) and its relatives mask elements by a condition,
/// [`masked_invalid`](super::masked_invalid) those that are NaN or infinite, and
/// [`array`](super::array) takes the mask itself. Lists may contain missing elements:
/// `np::ma::array([Some(1), None], ())`.
///
/// # Single elements
///
/// An element is a masked array without dimensions, like a single element of an [`Array`] is one.
/// If it is masked, it equals [`np::ma::masked`](super::masked), and [`item`](Self::item) fails.
///
/// ```
/// # use rustynumpy as np;
/// let mut m = np::ma::array([1, 2, 3], [false, true, false])?;
/// assert_eq!(m.at::<i64>(0)?, 1);
/// assert_eq!(m.get(1)?, np::ma::masked);
/// assert_eq!(m.to_vec::<i64>()?, [Some(1), None, Some(3)]);
///
/// m.set(0, np::ma::masked)?;
/// m.set(1, 20)?;
/// assert_eq!(m, [None, Some(20), Some(3)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Differences from NumPy
///
/// * A masked array is a value, like [`Array`]: nobody else sees it when it changes, nor does its
///   mask. Cloning takes no time.
/// * It is no [`ArrayLike`](crate::ArrayLike): functions like `np::sum` would use the masked
///   elements, too, so that it has to be [`np::ma::sum`](super::sum) or `m.sum(())`. For the
///   other functions, [`filled`](Self::filled) and [`compressed`](Self::compressed) return ordinary
///   arrays.
/// * Results without dimensions keep their dtype if they are masked, whereas `np.ma.masked` always
///   is `float64`.
#[derive(Clone)]
pub struct MaskedArray {
    data: Array,
    /// Booleans in the shape of the data (see [`masks`]). Without one, nothing is masked.
    mask: Option<Array>,
    /// One element, whose dtype is that of the data or of a default. `None` is the default.
    fill_value: Option<Array>,
    is_hard: bool,
}

/// The type of [`np::ma::masked`](masked).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Masked;

/// `np.ma.masked`: a masked element, to be stored in an array, or to compare a result with.
///
/// ```
/// # use rustynumpy as np;
/// let mut m = np::ma::array([1.0, 2.0, 3.0], ())?;
/// m.set(1.., np::ma::masked)?;
/// assert_eq!(m.sum(())?, 1.0);
/// assert_eq!(m.get(1..)?.sum(())?, np::ma::masked);
/// # Ok::<(), np::Error>(())
/// ```
#[doc(alias = "masked_singleton")]
#[allow(non_upper_case_globals)]
pub const masked: Masked = Masked;

/// What [`masked`] is as an array.
pub(super) static MASKED: LazyLock<MaskedArray> = LazyLock::new(|| {
    let (zero, mask) = (crate::array(0.0), crate::array(true));
    MaskedArray::from_parts(zero, Some(mask))
});

// ---- Inside of the module

impl MaskedArray {
    /// The mask has the shape of the data, and the dtype that belongs to theirs.
    pub(super) fn from_parts(data: Array, mask: Option<Array>) -> MaskedArray {
        debug_assert!(
            mask.as_ref()
                .is_none_or(|mask| mask.shape() == data.shape())
        );
        MaskedArray {
            data,
            mask,
            fill_value: None,
            is_hard: false,
        }
    }

    /// `result._update_from(self)`: a result with the fill value of this array, if its dtype has
    /// that, and with a hard mask if this one is.
    pub(super) fn derive(&self, data: Array, mask: Option<Array>) -> MaskedArray {
        let dtype = data.dtype();
        let fill_value = match &self.fill_value {
            Some(value) if dtype != self.data.dtype() => {
                fill_values::checked(&Operand::Borrowed(value), &dtype).ok()
            }
            value => value.clone(),
        };
        MaskedArray {
            fill_value,
            is_hard: self.is_hard,
            ..MaskedArray::from_parts(data, mask)
        }
    }

    pub(super) fn known_mask(&self) -> Option<&Array> {
        self.mask.as_ref()
    }

    /// `m._mask = mask`, for a mask that fits.
    pub(super) fn replace_known_mask(&mut self, mask: Option<Array>) {
        debug_assert!(
            mask.as_ref()
                .is_none_or(|mask| mask.shape() == self.shape())
        );
        self.mask = mask;
    }

    /// The array with another mask, which has to fit.
    pub(super) fn with_mask(self, mask: Option<Array>) -> MaskedArray {
        debug_assert!(
            mask.as_ref()
                .is_none_or(|mask| mask.shape() == self.shape())
        );
        MaskedArray { mask, ..self }
    }

    pub(super) fn with_fill_value(self, fill_value: Option<Array>) -> MaskedArray {
        MaskedArray { fill_value, ..self }
    }

    /// The fill value, or the default.
    pub(super) fn fill(&self) -> engine::Result<Array> {
        match &self.fill_value {
            Some(value) => Ok(value.clone()),
            None => fill_values::default(&self.data.dtype()),
        }
    }

    pub(super) fn full_mask(&self) -> engine::Result<Array> {
        masks::full(self.mask.as_ref(), &self.data)
    }

    /// The data, for operators that change them.
    pub(super) fn data_mut(&mut self) -> &mut Array {
        &mut self.data
    }

    /// Applies the same function to data and mask.
    pub(super) fn both(
        &self,
        f: impl Fn(&Array) -> engine::Result<Array>,
    ) -> engine::Result<MaskedArray> {
        let mask = self.mask.as_ref().map(&f).transpose()?;
        Ok(self.derive(f(&self.data)?, mask))
    }

    /// The only element, unless that is masked.
    fn only_item<T: Scalar>(&self) -> engine::Result<T> {
        let item = self.data.only_item()?;
        match &self.mask {
            Some(mask) if masks::any(mask)? => Err(Error::new(
                ErrorKind::Mask,
                "Cannot convert a masked element to a Rust value.",
            )),
            _ => Ok(item),
        }
    }

    fn select(&self, index: &Index<'_>) -> engine::Result<MaskedArray> {
        self.both(|array| Ok(calls::get(array, index)?.into_owned()))
    }

    /// `m[index] = value`
    fn store(
        &mut self,
        index: Index<'_>,
        is_masked_index: bool,
        value: &Argument<'_>,
    ) -> engine::Result<()> {
        let dtype = masks::dtype_for(&self.data.dtype())?;
        if value.is_masked_element()? {
            let everything = masks::everything(&dtype)?;
            return self.with_editable_mask(|mask| Ok(mask.set(index, everything)?));
        }
        let new_mask = match value.mask() {
            Some(mask) => masks::converted(mask, &dtype)?,
            None => Array::zeroed(&[], &dtype)?,
        };
        let is_unmasked = value.mask().is_none();
        match &self.mask {
            None if is_unmasked => Ok(self.data.set(index, value.operand())?),
            Some(_) if self.is_hard => self.store_unmasked(index, value, new_mask),
            Some(_) if is_masked_index && value.source().is_none() => {
                Ok(self.data.set(index, value.operand())?)
            }
            _ => {
                self.data.set(&index, value.operand())?;
                self.with_editable_mask(|mask| Ok(mask.set(index, new_mask)?))
            }
        }
    }

    /// `m[index] = value`, if elements that are masked have to stay as they are.
    fn store_unmasked(
        &mut self,
        index: Index<'_>,
        value: &Argument<'_>,
        new_mask: Array,
    ) -> engine::Result<()> {
        if let [Item::Array(selected)] = index.items()
            && selected.dtype().kind() == Kind::Bool
        {
            let selected = crate::logical_and(selected, crate::logical_not(self.full_mask()?)?)?;
            return Ok(self.data.set(selected, value.operand())?);
        }
        if self.data.dtype().names().is_some() {
            return Err(Error::not_implemented(
                "Flexible 'hard' masks are not yet supported.",
            ));
        }
        let mask = self.full_mask()?;
        let mask = calls::get(&mask, &index)?;
        let mask = crate::logical_or(mask, new_mask)?;
        let mut data = calls::get(&self.data, &index)?.into_owned();
        let is_free = crate::logical_not(&mask)?;
        calls::copy_to(
            &mut *data.elements_mut()?,
            &value.operand(),
            Casting::Unsafe,
            Some(&is_free),
        )?;
        self.data.set(&index, data)?;
        self.with_editable_mask(|all| Ok(all.set(index, mask)?))
    }

    /// Changes the mask. If there is none, it starts with one that masks nothing.
    pub(super) fn with_editable_mask(
        &mut self,
        f: impl FnOnce(&mut Array) -> engine::Result<()>,
    ) -> engine::Result<()> {
        let mut mask = match self.mask.take() {
            Some(mask) => mask,
            None => masks::nothing(&self.data.raw().shape, &self.data.dtype())?,
        };
        let result = f(&mut mask);
        self.mask = Some(mask);
        result
    }

    /// `m.mask = mask` (`__setmask__`)
    fn replace_mask(&mut self, given: &ArrayView<'_>) -> engine::Result<()> {
        let (size, is_hard) = (self.data.size(), self.is_hard);
        let dtype = masks::dtype_for(&self.data.dtype())?;
        let given = masks::converted(given, &dtype)?;
        let shape = dims_of(self.data.shape());
        let new = match given.size() {
            1 => calls::broadcast_to(&given.reshape(())?, &shape)?.into_owned(),
            n if n == size => given.reshaped(&shape)?.into_owned(),
            0 => return Err(Error::value("the mask has no elements")),
            // Like `mask.flat = given`, which starts again when it comes to the end.
            n => {
                let positions = crate::remainder(crate::arange(size)?, n)?;
                let flat = crate::take(given.ravel()?, positions, ())?;
                flat.reshaped(&shape)?.into_owned()
            }
        };
        let new = match &self.mask {
            Some(mask) if is_hard => masks::either(mask, &new)?,
            _ => new,
        };
        self.mask = Some(new);
        Ok(())
    }
}

/// `np.errstate(over="ignore", invalid="ignore")`, for assignments.
fn quietly<R>(f: impl FnOnce() -> R) -> R {
    let state = crate::geterr()
        .over(ErrMode::Ignore)
        .invalid(ErrMode::Ignore);
    crate::errstate(state, f)
}

// ---- The parts

impl MaskedArray {
    /// `m.data`: all elements, also the masked ones, whose values mean nothing.
    #[doc(alias = "_data")]
    pub fn data(&self) -> &Array {
        &self.data
    }

    /// `m.mask`: true for the elements that are masked. If the array has no mask, all of it is
    /// false; [`np::ma::getmask`](super::getmask) tells the difference.
    ///
    /// The mask of an array with fields has the same fields.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_greater([1, 5, 2, 7], 4)?;
    /// assert_eq!(m.mask(), [false, true, false, true]);
    /// // The valid elements:
    /// assert_eq!(m.data().get(!m.mask())?, [1, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// Python can write to `m.mask`. Here [`set_mask`](Self::set_mask) replaces it, and
    /// `m.set(index, np::ma::masked)` masks some elements.
    pub fn mask(&self) -> Array {
        unwrap(self.full_mask())
    }

    /// `m.mask = mask`: replaces the mask. A single `bool` counts for all elements. If the mask is
    /// [hard](Self::harden_mask), it can only grow.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([1, 2, 3], ())?;
    /// m.set_mask([true, false, true])?;
    /// assert_eq!(m, [None, Some(2), None]);
    /// m.set_mask(false)?;
    /// assert_eq!(m, [1, 2, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the elements cannot be converted to booleans.
    #[track_caller]
    pub fn set_mask(&mut self, mask: impl Value) -> Result<()> {
        Ok(self.replace_mask(&mask.value().into_view())?)
    }

    /// `m.recordmask`: for an array with fields, whether all fields of an element are masked.
    /// Otherwise this is the mask.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[track_caller]
    pub fn recordmask(&self) -> Result<Array> {
        Ok(masks::of_records(&self.full_mask()?)?)
    }

    /// `m.fill_value`: what stands for the masked elements in [`filled`](Self::filled).
    ///
    /// Unless [`set_fill_value`](Self::set_fill_value) or a function has changed it, this is
    /// [`np::ma::default_fill_value`](super::default_fill_value) of the dtype: 999999 for
    /// integers, 1e20 for floats.
    pub fn fill_value(&self) -> Array {
        unwrap(self.fill())
    }

    /// `m.fill_value = fill_value`
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([1, 2, 3], [false, false, true])?;
    /// m.set_fill_value(-1)?;
    /// assert_eq!(m.filled(())?, [1, 2, -1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the value cannot be converted to the dtype of the array, or is not a single one.
    #[track_caller]
    pub fn set_fill_value(&mut self, fill_value: impl Value) -> Result<()> {
        let value = fill_values::single(&fill_value.value(), &self.data.dtype())?;
        self.fill_value = Some(value);
        Ok(())
    }

    /// `m.hardmask`: whether masked elements stay masked if something is assigned to them.
    pub fn hardmask(&self) -> bool {
        self.is_hard
    }

    /// `m.harden_mask()`: from now on, assignments leave masked elements as they are.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// m.harden_mask();
    /// m.set(.., 0)?;
    /// assert_eq!(m, [Some(0), None, Some(0)]);
    /// m.soften_mask();
    /// m.set(.., 0)?;
    /// assert_eq!(m, [0, 0, 0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn harden_mask(&mut self) {
        self.is_hard = true;
    }

    /// `m.soften_mask()`: from now on, assigning to an element unmasks it, which is the default.
    pub fn soften_mask(&mut self) {
        self.is_hard = false;
    }

    /// `m.shrink_mask()`: removes the mask if nothing is masked.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[track_caller]
    pub fn shrink_mask(&mut self) -> Result<()> {
        self.mask = self.mask.take().map(masks::shrunk).transpose()?.flatten();
        Ok(())
    }

    /// `m.filled(fill_value)`: an ordinary array, with a value in place of the masked elements.
    /// This is the [`fill_value`](Self::fill_value) of the array if it is `()`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.0, 2.0, 3.0], [false, true, false])?;
    /// assert_eq!(m.filled(0)?, [1.0, 0.0, 3.0]);
    /// assert_eq!(m.filled(())?, [1.0, 1e20, 3.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the value cannot be converted to the dtype of the array.
    #[track_caller]
    pub fn filled(&self, fill_value: impl FillValue) -> Result<Array> {
        super::filled(self, fill_value)
    }

    /// `m.compressed()`: the elements that are not masked, in one dimension.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
    /// assert_eq!(m.compressed()?, [1, 3, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the array has fields.
    #[track_caller]
    pub fn compressed(&self) -> Result<Array> {
        let data = self.data.ravel()?;
        match &self.mask {
            None => Ok(data.into_owned()),
            Some(mask) => {
                let is_valid = crate::logical_not(mask.ravel()?)?;
                Ok(calls::compress(&data, &is_valid, None)?)
            }
        }
    }
}

/// `np.ma.compressed(x)`: see [`MaskedArray::compressed`].
///
/// # Errors
/// If the array has fields.
#[track_caller]
pub fn compressed(x: impl MaskedLike) -> Result<Array> {
    x.argument().into_masked_array().compressed()
}

/// `np.ma.getdata(a)`: see [`MaskedArray::data`].
#[doc(alias = "get_data")]
pub fn getdata(a: impl MaskedLike) -> Array {
    a.argument().operand().into_array()
}

// ---- Like those of ordinary arrays

impl MaskedArray {
    /// `m.shape`
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }

    /// `m.ndim`: the number of dimensions.
    pub fn ndim(&self) -> usize {
        self.data.ndim()
    }

    /// `m.size`: the number of elements, including the masked ones. [`count`](Self::count) is that
    /// of the others.
    pub fn size(&self) -> usize {
        self.data.size()
    }

    /// `m.dtype`
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// `m.copy()`: an array that shares its memory with no other one. This is rarely necessary,
    /// since arrays never see changes of others.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[track_caller]
    pub fn copy(&self) -> Result<MaskedArray> {
        Ok(self.both(|array| array.duplicate())?)
    }

    /// `m.astype(dtype)`: converts the elements, and the fill value.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.5, 2.5], [false, true])?;
    /// assert_eq!(m.astype(np::int64)?, [Some(1), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the elements or the fill value cannot be converted.
    #[track_caller]
    pub fn astype(&self, dtype: impl IntoDType) -> Result<MaskedArray> {
        let data = self.data.astype(dtype)?;
        let dtype = data.dtype();
        let mask_dtype = masks::dtype_for(&dtype)?;
        let mask = match &self.mask {
            Some(mask) => Some(masks::converted(mask, &mask_dtype)?),
            None => None,
        };
        let fill_value = match &self.fill_value {
            Some(value) => Some(fill_values::checked(&Operand::Borrowed(value), &dtype)?),
            None => None,
        };
        Ok(self.derive(data, mask).with_fill_value(fill_value))
    }

    /// `m[index]`: the selected elements, with their masks.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
    /// assert_eq!(m.get(0)?, [Some(1), None]);
    /// assert_eq!(m.get((0, 1))?, np::ma::masked);
    /// assert_eq!(m.get(m.greater(2))?, [3, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// For a field there is [`field`](Self::field).
    ///
    /// # Errors
    /// If the index is out of bounds, or there are too many indices.
    #[track_caller]
    pub fn get<'i>(&self, index: impl IntoMaskedIndex<'i>) -> Result<MaskedArray> {
        Ok(self.select(&index.into_masked_index().0)?)
    }

    /// `m[index].item()`: a single element as a Rust value.
    ///
    /// # Errors
    /// If the element is masked, with a [`MaskError`](crate::ErrorKind::Mask). Otherwise as for
    /// [`ArrayView::at`].
    #[track_caller]
    pub fn at<'i, T: Scalar>(&self, index: impl IntoIndex<'i>) -> Result<T> {
        Ok(self.select(&index.into_index())?.only_item()?)
    }

    /// `m.item()`: the only element as a Rust value.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.0, 2.0], [false, true])?;
    /// assert_eq!(m.sum(())?.item::<f64>()?, 1.0);
    /// assert!(m.get(1)?.item::<f64>().unwrap_err().is(np::ErrorKind::Mask));
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the element is masked, with a [`MaskError`](crate::ErrorKind::Mask), if there is not
    /// exactly one, or if it cannot be converted to the type.
    #[track_caller]
    pub fn item<T: Scalar>(&self) -> Result<T> {
        Ok(self.only_item()?)
    }

    /// `bool(m)`: whether the only element is true. A masked one is not.
    ///
    /// # Errors
    /// If there is not exactly one element.
    #[track_caller]
    pub fn truth(&self) -> Result<bool> {
        let truth = self.data.truth()?;
        Ok(truth && !super::is_masked(self)?)
    }

    /// `m.tolist()`: all elements in C order, with `None` for the masked ones.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1.0, 2.0], [false, true])?;
    /// assert_eq!(m.to_vec::<f64>()?, [Some(1.0), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the elements cannot be converted to the type.
    #[doc(alias = "tolist")]
    #[track_caller]
    pub fn to_vec<T: Scalar>(&self) -> Result<Vec<Option<T>>> {
        let items = self.data.to_vec::<T>()?;
        let Some(mask) = &self.mask else {
            return Ok(items.into_iter().map(Some).collect());
        };
        let is_masked = masks::of_records(mask)?.to_vec::<bool>()?;
        let pairs = items.into_iter().zip(is_masked);
        Ok(pairs
            .map(|(item, is_masked)| (!is_masked).then_some(item))
            .collect())
    }

    /// `m.tobytes(fill_value, order)`: the bytes of the elements, with a value in place of the masked
    /// ones.
    ///
    /// # Errors
    /// If the value cannot be converted to the dtype of the array.
    #[track_caller]
    pub fn tobytes(&self, fill_value: impl FillValue, order: impl Into<Order>) -> Result<Vec<u8>> {
        self.filled(fill_value)?.tobytes(order)
    }

    /// `m[name]`: a field of a structured array.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::zeros(2, [("x", "f8"), ("n", "i8")])?;
    /// m.set_field("n", [Some(5), None])?;
    /// assert_eq!(m.field("n")?, [Some(5), None]);
    /// assert_eq!(m.field("x")?, [0.0, 0.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such field.
    #[track_caller]
    pub fn field(&self, name: &str) -> Result<MaskedArray> {
        let data = self.data.field(name)?.into_owned();
        let mask = match &self.mask {
            Some(mask) => Some(mask.field(name)?.into_owned()),
            None => None,
        };
        let fill_value = match &self.fill_value {
            // A field with several elements still has a single fill value.
            Some(value) => Some(value.field(name)?.ravel()?.get(0)?.into_owned()),
            None => None,
        };
        Ok(MaskedArray {
            is_hard: self.is_hard,
            fill_value,
            ..MaskedArray::from_parts(data, mask)
        })
    }

    /// `m[index] = value`: changes elements. They are no longer masked, unless the value is, or the
    /// mask is [hard](Self::harden_mask).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::zeros((2, 3), np::int64)?;
    /// m.set((0, 1), np::ma::masked)?;
    /// m.set(1, [Some(4), None, Some(6)])?;
    /// assert_eq!(m, [[Some(0), None, Some(0)], [Some(4), None, Some(6)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the index is out of bounds, or the shape of the value does not fit.
    #[track_caller]
    pub fn set<'i>(
        &mut self,
        index: impl IntoMaskedIndex<'i>,
        value: impl MaskedValue,
    ) -> Result<()> {
        let (index, is_masked) = index.into_masked_index();
        let value = value.masked_value();
        Ok(quietly(|| self.store(index, is_masked, &value))?)
    }

    /// `m[name] = value`: changes a field of a structured array.
    ///
    /// # Errors
    /// If there is no such field, or the shape of the value does not fit.
    #[track_caller]
    pub fn set_field(&mut self, name: &str, value: impl MaskedValue) -> Result<()> {
        let mut field = self.field(name)?;
        field.soften_mask();
        field.set(crate::Ellipsis, value)?;
        self.data.field_mut(name)?.assign(field.data())?;
        let mask = field.full_mask()?;
        Ok(self.with_editable_mask(|all| Ok(all.field_mut(name)?.assign(mask)?))?)
    }

    /// `m[...] = value`: changes all elements.
    ///
    /// # Errors
    /// If the shape of the value does not fit.
    #[track_caller]
    pub fn assign(&mut self, value: impl MaskedValue) -> Result<()> {
        self.set(crate::Ellipsis, value)
    }

    /// `m[index] = f(m[index])`: replaces elements by something that depends on them.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// m.update(1.., |part| part * 10)?;
    /// assert_eq!(m, [Some(1), None, Some(30)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the index is out of bounds, or the shape of the new elements does not fit.
    #[track_caller]
    pub fn update<'i, V: MaskedValue>(
        &mut self,
        index: impl IntoMaskedIndex<'i>,
        f: impl FnOnce(MaskedArray) -> V,
    ) -> Result<()> {
        let (index, is_masked) = index.into_masked_index();
        let value = f(self.select(&index)?);
        let value = value.masked_value();
        Ok(quietly(|| self.store(index, is_masked, &value))?)
    }
}

/// Without a mask.
impl From<Array> for MaskedArray {
    fn from(data: Array) -> MaskedArray {
        MaskedArray::from_parts(data, None)
    }
}

/// Without a mask.
impl From<ArrayView<'_>> for MaskedArray {
    fn from(data: ArrayView<'_>) -> MaskedArray {
        MaskedArray::from_parts(data.into_owned(), None)
    }
}

/// `None` is a masked element.
impl<T: Element + Default> FromIterator<Option<T>> for MaskedArray {
    fn from_iter<I: IntoIterator<Item = Option<T>>>(iter: I) -> MaskedArray {
        let pairs = iter
            .into_iter()
            .map(|item| (item.unwrap_or_default(), item.is_none()));
        let (data, is_masked): (Vec<T>, Vec<bool>) = pairs.unzip();
        MaskedArray::from_parts(Array::of_vec(data), Some(Array::of_vec(is_masked)))
    }
}

/// `m == other` for the whole array: whether the shape and the masks are the same, and all
/// elements that are not masked. [`equal`](MaskedArray::equal) compares each element.
impl<R: MaskedValue + ?Sized> PartialEq<R> for MaskedArray {
    fn eq(&self, other: &R) -> bool {
        // What cannot be compared is not equal.
        let other = other.masked_value();
        is_equal(self, &other).unwrap_or(false)
    }
}

fn is_equal(array: &MaskedArray, other: &Argument<'_>) -> engine::Result<bool> {
    let masks = [array.full_mask()?, other.full_mask()?];
    if !calls::array_equal(&masks[0].operand(), &masks[1].operand())? {
        return Ok(false);
    }
    // What the masked elements are does not matter, as long as they are the same.
    let zero = Array::zeroed(&[], &array.dtype())?;
    let other = other.filled(Some(&zero.operand()))?;
    calls::array_equal(&array.filled(&zero)?.operand(), &other.operand())
}

impl HasDType for MaskedArray {
    fn op_type(&self) -> engine::Result<OpType> {
        self.data.op_type()
    }
}
