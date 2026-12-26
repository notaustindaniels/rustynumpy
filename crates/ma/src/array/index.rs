//! `x[index]` and `x[index] = value` (`MaskedArray.__getitem__`, `__setitem__`).

use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::create::{self, CopytoOpts, IntoArray, Nested};
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::index::{Indices, IntoIndex};
use rustynumpy_core::object::{CmpOp, runtime};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Index, NdArray, Result, Scalar, TypeNum, bail, printing, umath};

use super::arg::any_true;
use super::{MVoid, MaArg, MaskedArray, MaskedConstant, MaskedValue};
use crate::masks::{self, Mask, MaskArg, MaskOrOpts, field_names, is_structured, none_like};

/// An index for a masked array: everything that is one for [`NdArray`], or a masked array. The
/// mask of that does not matter.
pub trait IntoMaIndex {
    /// The entries of the index, and the mask if it is a masked array.
    #[doc(hidden)]
    fn into_ma_index(self) -> (Indices, Option<Mask>);
}
impl<T: IntoIndex> IntoMaIndex for T {
    fn into_ma_index(self) -> (Indices, Option<Mask>) {
        (self.into_index(), None)
    }
}
impl IntoMaIndex for &MaskedArray {
    fn into_ma_index(self) -> (Indices, Option<Mask>) {
        (self.data.view().into_index(), Some(self.mask.clone()))
    }
}
impl IntoMaIndex for MaskedArray {
    fn into_ma_index(self) -> (Indices, Option<Mask>) {
        (&self).into_ma_index()
    }
}

/// Does the index select one element, which NumPy returns as a scalar: an integer for every axis?
fn selects_scalar(index: &[Index], ndim: usize) -> bool {
    let is_integer = |i: &Index| match i {
        Index::Int(_) => true,
        Index::Array(a) => a.ndim() == 0 && a.dtype().num().is_integer(),
        _ => false,
    };
    index.len() == ndim && index.iter().all(is_integer)
}

/// The names in an index that is a field name or a list of them, as Python prints it.
fn names_text(index: &[Index]) -> Option<String> {
    match index {
        [Index::Field(name)] => Some(name.clone()),
        [Index::Fields(names)] => {
            let names: Vec<String> = names
                .iter()
                .map(|n| {
                    rustynumpy_core::pytext::repr_str(&n.chars().map(u32::from).collect::<Vec<_>>())
                })
                .collect();
            Some(format!("[{}]", names.join(", ")))
        }
        _ => None,
    }
}

impl MaskedArray {
    /// `x[index]`: [`MASKED`](super::MASKED) or a value for an integer in every axis, otherwise
    /// a masked array. The data and the mask are views for integers, slices and field names, as in
    /// [`NdArray::i`].
    pub fn i(&self, index: impl IntoMaIndex) -> Result<MaskedValue> {
        self.index(&index.into_ma_index().0)
    }

    /// `x[index]` for a list of entries.
    pub fn index(&self, index: &[Index]) -> Result<MaskedValue> {
        let data = self.data.index(index)?;
        let mask = self.mask.map(|m| m.index(index))?;
        if selects_scalar(index, self.ndim()) {
            return Ok(if data.dtype().num() == TypeNum::Void {
                let mask = if mask.is_nomask() || is_structured(data.dtype()) || any_true(&mask)? {
                    mask
                } else {
                    // The scalar `False` is `nomask`.
                    Mask::NoMask
                };
                MVoid::new(data, mask, self.hard_mask)?.into()
            } else if any_true(&mask)? {
                MaskedValue::Masked
            } else {
                MaskedValue::Value(data)
            });
        }
        let mut out = MaskedArray {
            mask: match mask {
                Mask::NoMask if is_structured(data.dtype()) => none_like(&data)?.into(),
                Mask::NoMask => Mask::NoMask,
                Mask::Array(m) => m.reshape(data.shape())?.into(),
            },
            data,
            fill_value: Default::default(),
            hard_mask: false,
            shared_mask: false,
        };
        out.update_from(self)?;
        if let (Some(names), Some(fill)) = (names_text(index), self.fill_value.get()) {
            out.set_raw_fill_value(Some(field_fill_value(fill.index(index)?, &names)?));
        }
        out.shared_mask |= !self.mask.is_nomask();
        Ok(out.into())
    }

    /// `x[index] = value`
    ///
    /// [`MASKED`](super::MASKED) masks elements and leaves their data alone. A masked array gives
    /// its data and its mask. Everything else makes the elements valid, unless they are masked and
    /// the mask is [hard](MaskedArray::harden_mask): then they do not change at all.
    ///
    /// A mask that is shared with another array is changed there too. See
    /// [`unshare_mask`](MaskedArray::unshare_mask).
    pub fn set_i(&mut self, index: impl IntoMaIndex, value: impl Into<MaArg>) -> Result<()> {
        let (index, index_mask) = index.into_ma_index();
        self.set_item(&index, index_mask, &value.into())
    }

    /// `x[index] = value` for a list of entries.
    pub fn set_index(&mut self, index: &[Index], value: impl Into<MaArg>) -> Result<()> {
        self.set_item(index, None, &value.into())
    }

    fn set_item(&mut self, index: &[Index], index_mask: Option<Mask>, value: &MaArg) -> Result<()> {
        let state =
            ErrState { over: ErrMode::Ignore, invalid: ErrMode::Ignore, ..errstate::current()? };
        errstate::with(state, || self.set_item_quietly(index, index_mask, value))
    }

    fn set_item_quietly(
        &mut self,
        index: &[Index],
        index_mask: Option<Mask>,
        value: &MaArg,
    ) -> Result<()> {
        if let [Index::Field(_)] = index {
            self.data.set_index(index, assigned(&self.data, index, value)?)?;
            return self.mask_array()?.set_index(index, value.mask().into_value());
        }
        let nfields = is_structured(self.dtype()).then(|| field_names(self.dtype()).len());
        let all_fields = |v: bool| match nfields {
            Some(n) => Nested::Tuple(vec![v.into_nested(); n]),
            None => v.into_nested(),
        };
        if value.is_masked_constant() {
            return self.mask_array()?.set_index(index, all_fields(true));
        }
        let target = self.data.clone();
        let scalar = selects_scalar(index, self.ndim());
        let data = |index: &[Index]| {
            if scalar && nfields.is_none() {
                // An element takes no list, whatever is in it.
                return Ok(value.plain());
            }
            assigned(&target, index, value)
        };
        let value_mask = value.mask();
        let mask_value = || match &value_mask {
            Mask::NoMask => all_fields(false),
            Mask::Array(m) => Nested::Array(m.clone()),
        };
        let Mask::Array(mask) = self.mask.clone() else {
            self.data.set_index(index, data(index)?)?;
            if nfields.is_some() || !value_mask.is_nomask() {
                self.mask_array()?.set_index(index, mask_value())?;
            }
            return Ok(());
        };
        if !self.hard_mask {
            self.data.set_index(index, data(index)?)?;
            // NumPy forgets the mask if the index is a masked array.
            if index_mask.is_none() || matches!(value, MaArg::Array(_)) {
                mask.set_index(index, mask_value())?;
            }
            return Ok(());
        }
        if let [Index::Array(chosen)] = index
            && chosen.dtype().num().is_bool()
            // Python's `True` goes the other way.
            && chosen.ndim() > 0
        {
            let visible = umath::multiply(chosen, umath::logical_not(&mask)?)?;
            if let Some(Mask::Array(m)) = index_mask {
                // Products keep the first factor where it is masked.
                create::copyto_with(&visible, chosen, &where_(m))?;
            }
            let visible = [Index::Array(visible)];
            return self.data.set_index(&visible, data(&visible)?);
        }
        if nfields.is_some() {
            bail!(NotImplemented, "Flexible 'hard' masks are not yet supported.");
        }
        let current = mask.index(index)?;
        let current =
            if scalar && !current.item::<bool>()? { MaskArg::NoMask } else { current.into() };
        let opts = MaskOrOpts { copy: true, ..Default::default() };
        let hidden = masks::mask_or_with(current, &value_mask, &opts)?;
        let selected = self.data.index(index)?;
        if scalar {
            check_size_attribute(&selected)?;
        }
        let new = if selected.size() > 1 {
            let visible = match &hidden {
                Mask::NoMask => None,
                Mask::Array(m) => Some(umath::logical_not(m)?),
            };
            let opts = CopytoOpts { where_: visible, ..Default::default() };
            create::copyto_with(&selected, value.to_operand()?, &opts)?;
            Nested::Array(selected)
        } else if hidden.is_nomask() {
            data(index)?
        } else {
            Nested::Array(selected)
        };
        self.data.set_index(index, new)?;
        mask.set_index(index, hidden.into_value())
    }

    /// The mask as an array, which is created if there is none.
    pub(super) fn mask_array(&mut self) -> Result<&NdArray> {
        if self.mask.is_nomask() {
            self.mask = none_like(&self.data)?.into();
        }
        Ok(self.mask.as_array().expect("there is a mask now"))
    }

    /// `x.flat = value`: assign to the elements of [`ravel`](MaskedArray::ravel). As in NumPy,
    /// arrays that are not contiguous do not change, and a mask that has to be created is lost.
    pub fn set_flat(&mut self, value: impl Into<MaArg>) -> Result<()> {
        self.ravel()?.set_i(.., value)
    }
}

/// Assigning to the constant itself.
impl MaskedConstant {
    /// Always a `MaskError`.
    pub fn set_i(self, _index: impl IntoMaIndex, _value: impl Into<MaArg>) -> Result<()> {
        bail!(Mask, "Cannot alter the masked element.")
    }
}

fn where_(mask: NdArray) -> CopytoOpts {
    CopytoOpts { where_: Some(mask), ..Default::default() }
}

/// The fill value of a field from that of the record: a single value, also if the field has a
/// shape.
fn field_fill_value(fill: NdArray, names: &str) -> Result<NdArray> {
    if fill.ndim() == 0 {
        return Ok(fill);
    }
    if fill.size() == 0 {
        bail!(Index, "index 0 is out of bounds for size 0");
    }
    let first = fill.ravel()?.i(0)?;
    if !fill.rich_compare(&(&first).into(), CmpOp::Eq)?.all(None)?.item::<bool>()? {
        let row = fill.i(0)?;
        let text = if row.ndim() == 0 {
            printing::scalar_str(&row.to_scalar()?)?
        } else {
            printing::array_str(&row)?
        };
        warnings::warn(
            Category::User,
            &format!(
                "Upon accessing multidimensional field {names}, need to keep dimensionality of \
                 fill_value at 0. Discarding heterogeneous fill_value and setting all to {text}."
            ),
        )?;
    }
    first.copy()
}

/// `value` for `target[index] = value`, without its mask. If that fails for a list, the elements
/// that come before the wrong one are written already, as in NumPy.
fn assigned(target: &NdArray, index: &[Index], value: &MaArg) -> Result<Nested> {
    if value.as_list().is_none() {
        return value.to_nested(target.dtype());
    }
    // A wrong index is an error before the values are looked at.
    let selected = target.assignment_target(index)?;
    let (dtype, ndim) = match &selected {
        Some(a) => (a.dtype(), a.ndim()),
        None => (target.dtype(), MAXDIMS),
    };
    let has_ellipsis = index.iter().any(|i| matches!(i, Index::Ellipsis | Index::Field(_)));
    let result = if ndim == 0 && !has_ellipsis {
        if matches!(value, MaArg::List(_)) && value.has_masked_elements()? {
            let element = NdArray::zeros((), dtype)?;
            fill_with_list(&element, value).map(|()| element.into_nested())
        } else {
            value.to_nested(dtype)
        }
    } else {
        value.to_nested_within(dtype, ndim)
    };
    if let (Err(_), Some(selected)) = (&result, &selected) {
        if ndim == 0 {
            write_leading_fields(selected, value)?;
        } else if let Ok(values) = value.plain_or_nan() {
            // This has an error of its own at the same element.
            let _ = selected.set_index(&[Index::Ellipsis], values);
        }
    }
    result
}

/// `element[()] = value` for a list: each field of a record gets the whole list, which fits only
/// into fields that are arrays.
fn fill_with_list(element: &NdArray, value: &MaArg) -> Result<()> {
    let names = field_names(element.dtype());
    if names.is_empty() {
        // The error is the same whether elements of the list are masked or not.
        return element.set_index(&[], value.plain());
    }
    for name in names {
        let field = element.field_view(&name)?;
        if field.ndim() == 0 {
            fill_with_list(&field, value)?;
        } else {
            let value = value.to_nested_within(field.dtype(), field.ndim())?;
            field.set_index(&[Index::Ellipsis], value)?;
        }
    }
    Ok(())
}

/// Write the fields of a record up to the first that `value` has no value for: a record takes one
/// value after the other, so that these remain when there is an error.
fn write_leading_fields(record: &NdArray, value: &MaArg) -> Result<()> {
    let MaArg::Tuple(items) = value else { return Ok(()) };
    let names = field_names(record.dtype());
    if names.len() != items.len() {
        return Ok(());
    }
    for (name, item) in names.iter().zip(items) {
        let field = record.field_view(name)?;
        match item.converted(field.dtype()) {
            Ok(v) => field.set_index(&[Index::Ellipsis], v)?,
            Err(_) => return write_leading_fields(&field, item),
        }
    }
    Ok(())
}

/// NumPy asks the selected element for its `size`, which only its own scalars have.
fn check_size_attribute(element: &NdArray) -> Result<()> {
    let class = match (element.dtype().num(), element.to_scalar()?) {
        (_, Scalar::Object(v)) => {
            if runtime().get_attr(&v, "size")?.is_some() {
                return Ok(());
            }
            runtime().type_name(&v)
        }
        (TypeNum::VString, _) => "str".to_owned(),
        _ => return Ok(()),
    };
    bail!(Attribute, "'{class}' object has no attribute 'size'")
}
