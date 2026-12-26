//! Record arrays with a mask for every field (`ma/mrecords.py`).
//!
//! ```
//! use rustynumpy_core::create::array;
//! use rustynumpy_ma::mrecords::fromarrays;
//! use rustynumpy_ma::{MASKED, MaskedArray};
//!
//! let price = MaskedArray::with_mask([1.5, 2.5, 3.5], [false, true, false])?;
//! let mut r = fromarrays([price, MaskedArray::from_ndarray(array(["a", "b", "c"])?)?])?;
//! r.set_attr("f1", ["x", "y", "z"])?;
//! r.set_i(2, MASKED)?;
//! let price = r.attr("f0")?.into_array()?;
//! assert_eq!(price.filled(-1.0)?.to_vec::<f64>()?, [1.5, -1.0, -1.0]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod create;
mod text_file;

use std::fmt;
use std::ops::{Deref, DerefMut};

use rustynumpy_core::create::{self as core_create, ArrayOpts, Nested};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::index::IntoIndex;
use rustynumpy_core::raw::Buffer;
use rustynumpy_core::{DType, Index, NdArray, Result, bail};
use rustynumpy_lib::rec::{FieldNames, Formats, RecArray, RecArrayOpts, RecShape};

pub use self::create::{
    FromarraysOpts, FromrecordsOpts, addfield, fromarrays, fromarrays_with, fromrecords,
    fromrecords_with,
};
pub use self::text_file::{
    FromtextfileOpts, fromtextfile, fromtextfile_from, fromtextfile_with, openfile,
};
use crate::array::{MASKED, MaArg, MaViewOpts, MaskedArray, MaskedValue, filled_default};
use crate::masks::{
    Mask, MaskArg, field_names, flatten_mask, getmaskarray, is_structured, make_mask_descr,
    none_like, repeat_for_fields,
};

/// Masked array of records (`np.ma.mrecords.MaskedRecords`, also called `mrecarray`): its fields
/// are attributes, and each of them can be masked on its own.
///
/// It dereferences to the [`MaskedArray`], whose methods all work. Indexing, copies and views
/// are different: as in NumPy, their results have no fill value, unless noted otherwise.
#[derive(Clone, Debug)]
pub struct MaskedRecords(MaskedArray);

/// Another name for [`MaskedRecords`].
#[allow(non_camel_case_types, reason = "the name in NumPy")]
pub type mrecarray = MaskedRecords;

/// Options of [`MaskedRecords::new_with`]. Up to `aligned` they are those of [`RecArrayOpts`].
#[derive(Clone)]
pub struct MaskedRecordsOpts {
    /// The dtype. By default it is made of `formats`, `names`, `titles`, `aligned` and
    /// `byteorder`, which have no effect if it is given.
    pub dtype: Option<DType>,
    /// Memory that the array uses instead of its own.
    pub buf: Option<Buffer>,
    /// Where the elements start in `buf`, in bytes.
    pub offset: isize,
    /// Bytes from one element to the next along each axis.
    pub strides: Option<Vec<isize>>,
    pub formats: Option<Formats>,
    pub names: Option<FieldNames>,
    pub titles: Option<Vec<String>>,
    pub byteorder: Option<String>,
    pub aligned: bool,
    /// The mask: one value for each record, or an array with one for each field. A single value
    /// counts for everything, and the shape may differ if the size does not.
    pub mask: MaskArg,
    /// NumPy accepts this without any effect. Call [`MaskedArray::harden_mask`].
    pub hard_mask: bool,
    /// NumPy accepts this without any effect. Call [`MaskedArray::set_fill_value`].
    pub fill_value: Option<MaArg>,
    /// NumPy combines a mask with the one from before, which has no true values. The flag still
    /// matters: with `false`, the mask is copied and may be anything that
    /// [`MaskedArray::set_mask`] takes.
    pub keep_mask: bool,
    /// Copy the mask. Without this, a mask that is not an array is an error.
    pub copy: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// The memory shows only as its presence.
impl fmt::Debug for MaskedRecordsOpts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaskedRecordsOpts")
            .field("buf", &self.buf.is_some())
            .field("dtype", &self.dtype)
            .field("offset", &self.offset)
            .field("strides", &self.strides)
            .field("formats", &self.formats)
            .field("names", &self.names)
            .field("titles", &self.titles)
            .field("byteorder", &self.byteorder)
            .field("aligned", &self.aligned)
            .field("mask", &self.mask)
            .field("hard_mask", &self.hard_mask)
            .field("fill_value", &self.fill_value)
            .field("keep_mask", &self.keep_mask)
            .field("copy", &self.copy)
            .finish_non_exhaustive()
    }
}

impl Default for MaskedRecordsOpts {
    fn default() -> Self {
        MaskedRecordsOpts {
            dtype: None,
            buf: None,
            offset: 0,
            strides: None,
            formats: None,
            names: None,
            titles: None,
            byteorder: None,
            aligned: false,
            mask: MaskArg::NoMask,
            hard_mask: false,
            fill_value: None,
            keep_mask: true,
            copy: false,
            __more: (),
        }
    }
}

/// What an index or a field of masked records is.
#[derive(Clone, Debug)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant, reason = "results live as long as one expression")]
pub enum MaskedRecValue {
    /// A field, or a view with a dtype that has no fields.
    Field(MaskedValue),
    Records(MaskedRecords),
}

impl MaskedRecValue {
    /// The records, if there are fields.
    pub fn into_records(self) -> Option<MaskedRecords> {
        if let MaskedRecValue::Records(r) = self { Some(r) } else { None }
    }

    /// The field, if it is one.
    pub fn into_field(self) -> Option<MaskedValue> {
        if let MaskedRecValue::Field(v) = self { Some(v) } else { None }
    }

    /// Either of them as a masked array: see [`MaskedValue::into_array`].
    pub fn into_array(self) -> Result<MaskedArray> {
        match self {
            MaskedRecValue::Field(v) => v.into_array(),
            MaskedRecValue::Records(r) => Ok(r.into_masked_array()),
        }
    }
}

/// Is anything masked, in any field?
fn any_true(mask: &Mask) -> Result<bool> {
    mask.as_array().map_or(Ok(false), |m| flatten_mask(m)?.any(None)?.item())
}

/// `bool(record)` for each element: is any field true?
fn truth_of_records(a: &NdArray) -> Result<NdArray> {
    let out = core_create::zeros(a.shape(), DType::BOOL)?;
    for name in field_names(a.dtype()) {
        let field = a.field_view(&name)?;
        let field = if is_structured(field.dtype()) { truth_of_records(&field)? } else { field };
        let is_true = field.astype(DType::BOOL)?;
        let is_true = match field.ndim() - a.ndim() {
            0 => is_true,
            n => is_true.any((1..=n).map(|i| -(i as isize)).collect::<Vec<_>>())?,
        };
        out.set_i(is_true, true)?;
    }
    Ok(out)
}

/// `a[index]`, with elements as views.
fn select(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    Ok(RecArray::from_ndarray(a.clone()).index(index)?.into_array())
}

impl MaskedRecords {
    /// New records, all bytes zero, without masked elements.
    pub fn new(shape: impl Into<RecShape>, dtype: impl IntoDType) -> Result<MaskedRecords> {
        let opts = MaskedRecordsOpts { dtype: Some(dtype.into_dtype()?), ..Default::default() };
        MaskedRecords::new_with(shape, &opts)
    }

    /// `np.ma.mrecords.MaskedRecords(shape, dtype, buf, offset, strides, formats, names, titles,
    /// byteorder, aligned, mask, hard_mask, fill_value, keep_mask, copy)`
    ///
    /// ```
    /// use rustynumpy_core::create::array;
    /// use rustynumpy_ma::mrecords::{MaskedRecords, MaskedRecordsOpts};
    /// let opts = MaskedRecordsOpts {
    ///     formats: Some("i4, f8".into()),
    ///     mask: array([true, false])?.into(),
    ///     ..Default::default()
    /// };
    /// let r = MaskedRecords::new_with(2, &opts)?;
    /// assert_eq!(r.attr("f1")?.into_array()?.count(None)?.item::<i64>()?, 1);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn new_with(shape: impl Into<RecShape>, opts: &MaskedRecordsOpts) -> Result<MaskedRecords> {
        let data = RecArray::new_with(
            shape,
            &RecArrayOpts {
                dtype: opts.dtype.clone(),
                buf: opts.buf.clone(),
                offset: opts.offset,
                strides: opts.strides.clone(),
                formats: opts.formats.clone(),
                names: opts.names.clone(),
                titles: opts.titles.clone(),
                byteorder: opts.byteorder.clone(),
                aligned: opts.aligned,
                ..Default::default()
            },
        )?;
        let mut out = MaskedRecords::from_ndarray(data.into_array())?;
        if matches!(opts.mask, MaskArg::NoMask) || opts.mask.to_ndarray()?.size() == 0 {
            return Ok(out);
        }
        let copy = ArrayOpts { copy: Some(opts.copy), ..Default::default() };
        let mut mask = opts.mask.to_ndarray_with(&copy)?;
        if mask.shape() != out.shape() {
            let (nd, nm) = (out.size(), mask.size());
            mask = if nm == 1 {
                core_create::resize(&mask, out.shape())?
            } else if nm == nd {
                mask.reshape(out.shape())?
            } else {
                // The second number is missing in NumPy, too.
                bail!(
                    MaskedArray,
                    "Mask and data not compatible: data size is {nd}, mask size is {{nm}}."
                );
            };
        }
        if !opts.keep_mask {
            out.0.set_mask(mask)?;
            out.0.set_shared_mask(true);
            return Ok(out);
        }
        let dtype = make_mask_descr(out.dtype())?;
        if *mask.dtype() != dtype {
            if mask.dtype().names().is_some() {
                mask = truth_of_records(&mask)?;
            }
            mask = repeat_for_fields(Nested::Array(mask), &dtype)?;
        }
        out.0.set_raw_mask(mask);
        Ok(out)
    }

    /// `a.view(MaskedRecords)` for a plain array: the same memory, without masked elements.
    pub fn from_ndarray(a: NdArray) -> Result<MaskedRecords> {
        let mut out = MaskedArray::from_ndarray(a)?;
        out.set_raw_fill_value(None);
        MaskedRecords(out).with_mask_array()
    }

    /// `a.view(MaskedRecords)` for a masked array: the same memory, mask and fill value.
    pub fn from_masked_array(a: MaskedArray) -> Result<MaskedRecords> {
        Ok(MaskedRecords(a))
    }

    /// Records made from plain arrays have an array as their mask from the start.
    fn with_mask_array(mut self) -> Result<MaskedRecords> {
        self.make_mask()?;
        Ok(self)
    }

    fn make_mask(&mut self) -> Result<()> {
        if self.0.mask().is_nomask() {
            let mask = none_like(self.0.data())?;
            self.0.set_raw_mask(mask);
        }
        Ok(())
    }

    /// The masked array with the same memory, mask and fill value (`r.view(MaskedArray)`).
    pub fn into_masked_array(self) -> MaskedArray {
        self.0
    }

    /// The data as a record array with the same memory (`r._data`). The values of masked elements
    /// mean nothing.
    pub fn records(&self) -> RecArray {
        RecArray::from_ndarray(self.0.data().clone())
    }

    /// The array of truth values, one for each field of each record (`r._fieldmask`).
    pub fn fieldmask(&self) -> Result<NdArray> {
        self.0.full_mask()
    }

    /// `len(r)`: the number of records, or of fields for a single record.
    #[allow(clippy::len_without_is_empty, reason = "the size of something else for 0-d arrays")]
    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or_else(|| self.dtype().len())
    }

    /// `r.name`: a field, given by its name or title, with the same memory and mask. Its fill value
    /// is that of the records, if they have got one. A single valid element is a value, a masked
    /// one an array without dimensions.
    pub fn attr(&self, name: &str) -> Result<MaskedValue> {
        let Some(field) = self.dtype().field(name) else {
            bail!(Attribute, "record array has no attribute {name}");
        };
        let data = self.data().getfield(&field.dtype, field.offset as isize)?;
        if is_structured(data.dtype()) {
            bail!(NotImplemented, "MaskedRecords is currently limited to simple records.");
        }
        let mask = self.mask().map(|m| m.field_view(name))?;
        if data.ndim() == 0 && !any_true(&mask)? {
            return Ok(MaskedValue::Value(data.copy()?));
        }
        let mut out = MaskedArray::from_ndarray(data)?;
        out.set_raw_mask(mask);
        out.set_raw_fill_value(self.fill_value_of(name)?);
        Ok(out.into())
    }

    /// The fill value of a field, unless that of the records is not known yet.
    fn fill_value_of(&self, name: &str) -> Result<Option<NdArray>> {
        self.raw_fill_value().map(|value| value.field_view(name)).transpose()
    }

    /// `r.name = value` for a field, given by its name or title. [`MASKED`](crate::MASKED) masks
    /// it and sets its data to the fill value, or to zero if there is none. Everything else brings
    /// its mask along, also if the mask of the records is [hard](MaskedArray::harden_mask).
    pub fn set_attr(&mut self, name: &str, value: impl Into<MaArg>) -> Result<()> {
        let Some(field) = self.dtype().field(name) else {
            bail!(Attribute, "record array has no attribute {name}");
        };
        let value = value.into();
        let mask = getmaskarray(&value)?;
        let data = if value.is_masked_constant() {
            self.fill_value_of(name)?.unwrap_or_else(|| MASKED.to_array().data().clone())
        } else {
            filled_default(&value)?
        };
        self.data().setfield(&data, &field.dtype, field.offset as isize)?;
        self.make_mask()?;
        self.fieldmask()?.set_index(&[Index::Field(name.to_owned())], mask)
    }

    /// `r[name]`: a field, given by its name or title, with the same memory and mask, also if it
    /// has fields of its own. A masked field of a single record is
    /// [`masked`](MaskedValue::Masked).
    pub fn field(&self, name: &str) -> Result<MaskedValue> {
        let index = [Index::Field(name.to_owned())];
        let data = select(self.data(), &index)?;
        let mask = self.mask().map(|m| select(m, &index))?;
        if data.ndim() == 0 && any_true(&mask)? {
            return Ok(MaskedValue::Masked);
        }
        let mut out = MaskedArray::from_ndarray(data)?;
        out.set_raw_mask(mask);
        out.set_shared_mask(true);
        if let Some(fill) = self.fill_value_of(name)? {
            out.set_raw_fill_value(Some(fill));
        }
        Ok(out.into())
    }

    /// `r[index]`: the [field](MaskedRecords::field) for a name, otherwise records, also for a
    /// single one, which shares its memory and its mask.
    pub fn i(&self, index: impl IntoIndex) -> Result<MaskedRecValue> {
        self.index(&index.into_index())
    }

    /// `r[index]` for a list of entries: see [`MaskedRecords::i`].
    pub fn index(&self, index: &[Index]) -> Result<MaskedRecValue> {
        if let [Index::Field(name)] = index {
            return self.field(name).map(MaskedRecValue::Field);
        }
        let mut out = MaskedRecords::from_ndarray(select(self.data(), index)?)?;
        out.0.set_raw_mask(select(&self.fieldmask()?, index)?);
        Ok(MaskedRecValue::Records(out))
    }

    /// `r[index] = value`, as for [masked arrays](MaskedArray::set_i).
    pub fn set_i(&mut self, index: impl IntoIndex, value: impl Into<MaArg>) -> Result<()> {
        self.set_index(&index.into_index(), value)
    }

    /// `r[index] = value` for a list of entries.
    pub fn set_index(&mut self, index: &[Index], value: impl Into<MaArg>) -> Result<()> {
        let value = value.into();
        self.0.set_index(index, &value)?;
        if let [Index::Field(_)] = index {
            self.make_mask()?;
            self.fieldmask()?.set_index(index, getmaskarray(&value)?)?;
        }
        Ok(())
    }

    /// `r.view()`: the same memory and mask, with the same fill value.
    pub fn view(&self) -> MaskedRecords {
        self.clone()
    }

    /// `r.view(dtype)`: records for a dtype with fields, otherwise a masked array. The mask gets
    /// the dtype that belongs to it, for which it must have as many elements as before.
    pub fn view_dtype(&self, dtype: impl IntoDType) -> Result<MaskedRecValue> {
        let dtype = dtype.into_dtype()?;
        let structured = is_structured(&dtype);
        let mut out = self.0.view_with(&MaViewOpts { dtype: Some(dtype), ..Default::default() })?;
        out.set_raw_fill_value(None);
        Ok(if structured {
            MaskedRecValue::Records(MaskedRecords(out))
        } else {
            MaskedRecValue::Field(out.into())
        })
    }

    /// `r.copy()`: data and mask are copied. The fill value is lost, and the mask is soft.
    pub fn copy(&self) -> Result<MaskedRecords> {
        let mut out = MaskedRecords::from_ndarray(self.records().copy()?.into_array())?;
        out.0.set_raw_mask(self.fieldmask()?.copy()?);
        Ok(out)
    }
}

impl Deref for MaskedRecords {
    type Target = MaskedArray;
    fn deref(&self) -> &MaskedArray {
        &self.0
    }
}
impl DerefMut for MaskedRecords {
    fn deref_mut(&mut self) -> &mut MaskedArray {
        &mut self.0
    }
}

impl From<MaskedRecords> for MaskedArray {
    fn from(r: MaskedRecords) -> MaskedArray {
        r.0
    }
}
impl From<MaskedRecords> for MaArg {
    fn from(r: MaskedRecords) -> MaArg {
        MaArg::Array(r.0)
    }
}
impl From<&MaskedRecords> for MaArg {
    fn from(r: &MaskedRecords) -> MaArg {
        r.clone().into()
    }
}
impl From<MaskedRecValue> for MaArg {
    fn from(v: MaskedRecValue) -> MaArg {
        match v {
            MaskedRecValue::Field(v) => v.into(),
            MaskedRecValue::Records(r) => r.into(),
        }
    }
}

/// Names that fields cannot have, as records use them themselves.
const RESERVED_FIELDS: [&str; 4] = ["_data", "_mask", "_fieldmask", "dtype"];
