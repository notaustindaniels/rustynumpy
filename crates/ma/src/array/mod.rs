//! `MaskedArray` (`ma/core.py`).
//!
//! # Sharing
//!
//! A masked array is a pair of handles to arrays, the data and the mask, plus a few attributes.
//! Elements are shared like those of [`NdArray`]: writing to a view changes the array it was taken
//! from. The attributes belong to each `MaskedArray`:
//!
//! * [`Clone`] copies the handles. Data, mask and fill value stay shared; attributes that are set
//!   later do not.
//! * Views, results of indexing with slices and of `reshape` see the data *and* the mask of the
//!   original. Masking an element there masks it here. [`MaskedArray::shared_mask`] says that this
//!   may be so, and [`MaskedArray::unshare_mask`] ends it.
//! * If there is no mask yet ([`Mask::NoMask`]), masking an element makes a new one, which other
//!   arrays with the same data do not see.
//!
//! # Writing operations
//!
//! An operation computes a plain array from [`MaskedArray::data`], a mask from
//! [`MaskedArray::mask`], and puts both together with [`MaskedArray::wrap`], which takes over the
//! fill value and the flags of an operand as `_update_from` does. [`MaskedArray::map`] does all of
//! this for functions that move elements around.
//!
//! # Names and errors
//!
//! `isMaskedArray` and `isMA` are [`is_masked_array`] and [`is_ma`], `masked` is [`MASKED`],
//! `masked_singleton` is [`MASKED_SINGLETON`], `MaskType` and `bool_` are
//! [`MASK_TYPE`](crate::masks::MASK_TYPE). A `MaskError` has the kind [`ErrorKind::Mask`]. Its base
//! class `MAError` has no kind of its own, as nothing raises it.

mod arg;
mod construct;
mod export;
mod fill;
mod flat;
mod index;
mod mask;
mod shape;
mod value;

use std::cell::OnceCell;

use rustynumpy_core::{DType, ErrorKind, NdArray, Order, Result};

pub use self::arg::MaArg;
pub(crate) use self::arg::{is_less, truth};
pub use self::construct::{
    MaArrayOpts, MaskedArrayOpts, array, array_with, asanyarray, asanyarray_with, asarray,
    asarray_with, copy, getdata, masked_array, masked_array_with,
};
pub use self::export::{MaList, flatten_structured_array, fromflex, ids};
pub use self::fill::{
    HasDType, check_fill_value, common_fill_value, default_fill_value, filled, filled_default,
    get_fill_value, maximum_fill_value, minimum_fill_value, recursive_filled, set_fill_value,
};
pub use self::flat::MaskedIterator;
pub use self::index::IntoMaIndex;
pub use self::shape::{MaCountOpts, MaViewOpts};
pub use self::value::{
    MASKED, MASKED_SINGLETON, MVoid, MVoidOpts, MaskedConstant, MaskedValue, is_ma,
    is_masked_array, isarray,
};
pub use crate::constructors::{
    CopyOpts, FixInvalidOpts, MaskedObjectOpts, MaskedValuesOpts, fix_invalid, fix_invalid_with,
    masked_equal, masked_equal_with, masked_greater, masked_greater_equal,
    masked_greater_equal_with, masked_greater_with, masked_inside, masked_inside_with,
    masked_invalid, masked_invalid_with, masked_less, masked_less_equal, masked_less_equal_with,
    masked_less_with, masked_not_equal, masked_not_equal_with, masked_object, masked_object_with,
    masked_outside, masked_outside_with, masked_values, masked_values_with, masked_where,
    masked_where_with,
};
use crate::masks::{Mask, field_names, is_structured, make_mask_descr, none_like};
pub use crate::print::{MASKED_PRINT_OPTION, MaTextOpts, MaskedPrintOption};

/// An array some of whose elements are masked: missing or invalid (`np.ma.MaskedArray`).
///
/// It has the [data](MaskedArray::data) with values also for the masked elements, the
/// [mask](MaskedArray::mask), and a [fill value](MaskedArray::fill_value) that can take the place
/// of masked elements. Clones and views share elements: see the
/// [module documentation](self#sharing).
#[derive(Clone)]
pub struct MaskedArray {
    pub(super) data: NdArray,
    pub(super) mask: Mask,
    /// Not known until somebody asks for it. The array inside can be shared with others.
    fill_value: OnceCell<NdArray>,
    hard_mask: bool,
    shared_mask: bool,
}

impl MaskedArray {
    /// A masked array that shares the memory of `data`, without a mask
    /// (`data.view(MaskedArray)`). For a dtype with fields the mask is an array of `false`, as
    /// single fields can be masked.
    pub fn from_ndarray(data: NdArray) -> Result<MaskedArray> {
        let structured = is_structured(data.dtype());
        let mut out = MaskedArray {
            mask: if structured { none_like(&data)?.into() } else { Mask::NoMask },
            data,
            fill_value: OnceCell::new(),
            hard_mask: false,
            shared_mask: false,
        };
        if structured {
            out.set_raw_fill_value(Some(check_fill_value(None, out.dtype())?));
        }
        Ok(out)
    }

    /// The result of an operation on `like`: new data and mask, with the fill value and the flags
    /// of `like`. For a dtype with fields, `nomask` becomes an array of `false`.
    pub fn wrap(data: NdArray, mask: Mask, like: &MaskedArray) -> Result<MaskedArray> {
        let mut out = match mask {
            Mask::NoMask => MaskedArray::from_ndarray(data)?,
            mask => MaskedArray {
                data,
                mask,
                fill_value: OnceCell::new(),
                hard_mask: false,
                shared_mask: false,
            },
        };
        out.update_from(like)?;
        Ok(out)
    }

    /// Apply a function that moves elements, such as `|a| a.t().copy()`, to the data and to the
    /// mask (`_arraymethod`).
    pub fn map(&self, f: impl Fn(&NdArray) -> Result<NdArray>) -> Result<MaskedArray> {
        MaskedArray::wrap(f(&self.data)?, self.mask.map(f)?, self)
    }

    /// Take over the fill value, the hardness of the mask and the flag for a shared mask from
    /// `other` (`_update_from`). The fill value is shared if the dtypes are equal. Otherwise it is
    /// converted, and dropped if that is impossible.
    pub fn update_from(&mut self, other: &MaskedArray) -> Result<()> {
        self.set_raw_fill_value(other.fill_value_as(self.dtype())?);
        self.hard_mask = other.hard_mask;
        self.shared_mask = other.shared_mask;
        Ok(())
    }

    /// The fill value for an array with this dtype that is made from this one, if there is any.
    fn fill_value_as(&self, dtype: &DType) -> Result<Option<NdArray>> {
        let value = match self.fill_value.get() {
            Some(value) if self.dtype() != dtype => value,
            value => return Ok(value.cloned()),
        };
        match check_fill_value(Some(&value.into()), dtype) {
            Ok(value) => Ok(Some(value)),
            Err(e)
                if e.is_type_error() || e.is_value_error() || e.kind() == ErrorKind::Overflow =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// This array with its fill value converted to `dtype` already, for a cast of the elements to
    /// it: warnings about the fill value come before those about the elements.
    fn with_fill_value_for(&self, dtype: &DType) -> Result<MaskedArray> {
        let mut out = self.clone();
        // Texts may still have to find out their length.
        if dtype.itemsize() > 0 {
            out.set_raw_fill_value(self.fill_value_as(dtype)?);
        }
        Ok(out)
    }

    /// What NumPy does whenever a method of `ndarray` makes a new masked array from `obj`
    /// (`__array_finalize__`): like [`update_from`](MaskedArray::update_from), but with a fill
    /// value of its own, and with the mask of `obj`: a view if `data` starts at the same address
    /// as the data of `obj`, otherwise a copy. A mask that does not fit the shape of `data` is
    /// dropped.
    pub fn finalize(data: NdArray, obj: &MaskedArray) -> Result<MaskedArray> {
        let mut mask = match &obj.mask {
            Mask::NoMask if is_structured(obj.dtype()) => none_like(&obj.data)?.into(),
            mask => mask.clone(),
        };
        if let Mask::Array(m) = &mask {
            let same_dtype = data.dtype() == obj.dtype();
            // The address of arrays without elements says nothing, but the mask of a copy must be
            // writeable.
            let shared = match data.size() {
                0 => same_dtype && (m.is_writeable() || !data.is_writeable()),
                _ => data.data_ptr() == obj.data.data_ptr(),
            };
            let m = if shared {
                m.view()
            } else {
                let dtype = if same_dtype {
                    m.dtype().clone()
                } else {
                    make_mask_descr(data.dtype())?
                };
                let order = match (data.is_c_contiguous(), data.is_f_contiguous()) {
                    (true, _) => Order::C,
                    (_, true) => Order::F,
                    _ => Order::K,
                };
                m.astype_with(
                    dtype,
                    &rustynumpy_core::array::AstypeOpts { order, ..Default::default() },
                )?
            };
            mask = match m.reshape(data.shape()) {
                Ok(m) => m.into(),
                Err(e) if e.is_value_error() => Mask::NoMask,
                Err(e) => return Err(e),
            };
        }
        let mut out = MaskedArray {
            data,
            mask,
            fill_value: OnceCell::new(),
            hard_mask: false,
            shared_mask: false,
        };
        out.update_from(obj)?;
        let own = match out.fill_value.get() {
            Some(value) => Some(check_fill_value(Some(&value.into()), out.dtype())?),
            None if is_structured(out.dtype()) => Some(check_fill_value(None, out.dtype())?),
            None => None,
        };
        out.set_raw_fill_value(own);
        Ok(out)
    }

    /// The data as a plain array with the same memory (`x.data`). The values of masked elements
    /// mean nothing.
    pub fn data(&self) -> &NdArray {
        &self.data
    }

    /// Data and mask.
    pub fn into_parts(self) -> (NdArray, Mask) {
        (self.data, self.mask)
    }

    /// Lengths of the axes.
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }
    /// Number of axes.
    pub fn ndim(&self) -> usize {
        self.data.ndim()
    }
    /// Number of elements, masked ones included. [`MaskedArray::count`] leaves these out.
    pub fn size(&self) -> usize {
        self.data.size()
    }
    /// Dtype of the data.
    pub fn dtype(&self) -> &DType {
        self.data.dtype()
    }
    /// Names of the fields; none for dtypes without.
    pub fn field_names(&self) -> Vec<String> {
        field_names(self.dtype())
    }
}
