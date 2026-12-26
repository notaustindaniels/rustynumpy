//! Functions on structured arrays (`lib/recfunctions.py`): join, stack and merge them, add,
//! drop and rename fields, and convert from and to arrays with one more axis.
//!
//! They take plain arrays, record arrays and their masked counterparts as [`StructuredArray`], and
//! return it where the options or the arguments decide which of them the result is.
//!
//! ```
//! use rustynumpy_lib::rec::fromrecords;
//! use rustynumpy_ma::recfunctions::{append_fields, drop_fields, join_by};
//!
//! let people = fromrecords([("ann", 31i64), ("bob", 42)])?.into_array();
//! let people = append_fields(&people, &["score"], &[rustynumpy_core::create::array([1.5, 2.5])?])?;
//! assert_eq!(people.data().to_string(), "[('ann', 31, 1.5) ('bob', 42, 2.5)]");
//! let names = drop_fields(people.data(), &["f1", "score"])?;
//! assert_eq!(names.data().to_string(), "[('ann',) ('bob',)]");
//!
//! let cities = fromrecords([("bob", "Oslo"), ("cid", "Rome")])?.into_array();
//! let both = join_by(&["f0"], people.data(), &cities)?;
//! assert_eq!(both.data().to_string(), "[('bob', 42, 'Oslo', 2.5)]");
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod convert;
mod fields;
mod join;
mod merge;
mod names;
mod stack;

use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::dtype::{FieldSpec, Title, can_cast_dtypes};
use rustynumpy_core::{Casting, DType, Index, NdArray, Order, Result, bail, create, err};
use rustynumpy_lib::rec::RecArray;

pub use self::convert::{
    StructuredToUnstructuredOpts, UnstructuredToStructuredOpts, apply_along_fields,
    structured_to_unstructured, structured_to_unstructured_with, unstructured_to_structured,
    unstructured_to_structured_with,
};
pub use self::fields::{
    AppendFieldsOpts, AssignFieldsByNameOpts, DropFieldsOpts, RepackFieldsOpts, append_fields,
    append_fields_with, assign_fields_by_name, assign_fields_by_name_with, drop_fields,
    drop_fields_with, rec_append_fields, rec_append_fields_with, rec_drop_fields,
    recursive_fill_fields, rename_fields, repack_fields, repack_fields_with, require_fields,
};
pub use self::join::{JoinByOpts, JoinType, join_by, join_by_with, rec_join, rec_join_with};
pub use self::merge::{MergeArraysOpts, merge_arrays, merge_arrays_with};
pub use self::names::{
    FieldName, flatten_descr, get_fieldstructure, get_fieldstructure_with, get_names,
    get_names_flat,
};
pub use self::stack::{
    FindDuplicatesOpts, FindDuplicatesResult, StackArraysOpts, find_duplicates,
    find_duplicates_with, stack_arrays, stack_arrays_with,
};
use crate::array::{MaArg, MaViewOpts, MaskedArray, MaskedValue};
use crate::masks::{Mask, make_mask_descr};
use crate::mrecords::MaskedRecords;

/// A plain or a masked array, with or without records. Clones share the elements.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant, reason = "values live as long as one call")]
pub enum StructuredArray {
    Array(NdArray),
    /// `recarray`
    Records(RecArray),
    Masked(MaskedArray),
    /// `MaskedRecords`
    MaskedRecords(MaskedRecords),
}

impl StructuredArray {
    /// The data, without the mask.
    pub fn data(&self) -> &NdArray {
        match self {
            StructuredArray::Array(a) => a,
            StructuredArray::Records(a) => a,
            StructuredArray::Masked(a) => a.data(),
            StructuredArray::MaskedRecords(a) => a.data(),
        }
    }

    /// See [`StructuredArray::data`].
    pub fn into_data(self) -> NdArray {
        self.data().clone()
    }

    /// The mask, [`NoMask`](Mask::NoMask) for plain arrays.
    pub fn mask(&self) -> Mask {
        self.masked().map_or(Mask::NoMask, |a| a.mask().clone())
    }

    pub fn dtype(&self) -> &DType {
        self.data().dtype()
    }

    pub fn shape(&self) -> &[usize] {
        self.data().shape()
    }

    /// A masked array with the same memory, also of plain arrays.
    pub fn into_masked_array(self) -> Result<MaskedArray> {
        match self {
            StructuredArray::Array(a) => MaskedArray::from_ndarray(a),
            StructuredArray::Records(a) => MaskedArray::from_ndarray(a.into_array()),
            StructuredArray::Masked(a) => Ok(a),
            StructuredArray::MaskedRecords(a) => Ok(a.into_masked_array()),
        }
    }

    fn masked(&self) -> Option<&MaskedArray> {
        match self {
            StructuredArray::Array(_) | StructuredArray::Records(_) => None,
            StructuredArray::Masked(a) => Some(a),
            StructuredArray::MaskedRecords(a) => Some(a),
        }
    }

    /// `len(a)`
    fn len(&self) -> Result<usize> {
        match (self, self.shape().first()) {
            (_, Some(&n)) => Ok(n),
            (StructuredArray::MaskedRecords(a), None) => Ok(a.len()),
            _ => bail!(Type, "len() of unsized object"),
        }
    }

    /// `a[index]`
    fn index(&self, index: &[Index]) -> Result<StructuredArray> {
        Ok(match self {
            StructuredArray::Array(a) => a.index(index)?.into(),
            StructuredArray::Records(a) => match a.index(index)? {
                rustynumpy_lib::rec::RecValue::Records(a) => a.into(),
                other => other.into_array().into(),
            },
            StructuredArray::Masked(a) => a.index(index)?.into_array()?.into(),
            StructuredArray::MaskedRecords(a) => match a.index(index)? {
                crate::mrecords::MaskedRecValue::Records(a) => a.into(),
                other => other.into_array()?.into(),
            },
        })
    }

    /// `a[name]`
    fn field(&self, name: &str) -> Result<StructuredArray> {
        self.index(&[Index::Field(name.to_owned())])
    }

    /// `a[index] = value`. The handle stays the same, as Python's temporary objects do.
    fn assign(&self, index: &[Index], value: impl Into<MaArg>) -> Result<()> {
        let value = value.into();
        match self {
            StructuredArray::Array(a) => a.set_index(index, value.to_nested(a.dtype())?),
            StructuredArray::Records(a) => a.set_index(index, value.to_nested(a.dtype())?),
            StructuredArray::Masked(a) => a.clone().set_index(index, value),
            StructuredArray::MaskedRecords(a) => a.clone().set_index(index, value),
        }
    }

    /// `a.ravel()`
    fn ravel(&self) -> Result<StructuredArray> {
        Ok(match self {
            StructuredArray::Array(a) => a.ravel()?.into(),
            StructuredArray::Records(a) => RecArray::from_ndarray(a.ravel()?).into(),
            StructuredArray::Masked(a) => a.ravel()?.into(),
            StructuredArray::MaskedRecords(a) => {
                MaskedRecords::from_masked_array(a.ravel()?)?.into()
            }
        })
    }

    /// `a.view(dtype)`
    fn view(&self, dtype: &DType) -> Result<StructuredArray> {
        Ok(match self {
            StructuredArray::Array(a) => a.view_dtype(dtype)?.into(),
            StructuredArray::Records(a) => a.view_dtype(dtype)?.into(),
            StructuredArray::Masked(a) => view_masked(a, dtype)?.into(),
            StructuredArray::MaskedRecords(a) => match a.view_dtype(dtype)? {
                crate::mrecords::MaskedRecValue::Records(a) => a.into(),
                other => other.into_array()?.into(),
            },
        })
    }

    /// `a.astype(dtype, casting=casting, copy=copy)`
    fn astype(&self, dtype: &DType, casting: Casting, copy: bool) -> Result<StructuredArray> {
        let opts = AstypeOpts { casting, copy, order: Order::K, ..Default::default() };
        Ok(match self {
            StructuredArray::Array(a) => a.astype_with(dtype, &opts)?.into(),
            StructuredArray::Records(a) => {
                RecArray::from_ndarray(a.astype_with(dtype, &opts)?).into()
            }
            StructuredArray::Masked(a) => a.astype_with(dtype, &opts)?.into(),
            StructuredArray::MaskedRecords(a) => {
                MaskedRecords::from_masked_array(a.astype_with(dtype, &opts)?)?.into()
            }
        })
    }
}

/// `a.view(dtype)`, which starts with the default fill value.
fn view_masked(a: &MaskedArray, dtype: &DType) -> Result<MaskedArray> {
    a.view_with(&MaViewOpts { dtype: Some(dtype.clone()), ..Default::default() })
}

macro_rules! conversions {
    ($($t:ty => $variant:ident),*) => {$(
        impl From<$t> for StructuredArray {
            fn from(a: $t) -> StructuredArray {
                StructuredArray::$variant(a)
            }
        }
        impl From<&$t> for StructuredArray {
            fn from(a: &$t) -> StructuredArray {
                StructuredArray::$variant(a.clone())
            }
        }
    )*};
}
conversions! {
    NdArray => Array, RecArray => Records, MaskedArray => Masked, MaskedRecords => MaskedRecords
}
impl From<&StructuredArray> for StructuredArray {
    fn from(a: &StructuredArray) -> StructuredArray {
        a.clone()
    }
}
impl From<StructuredArray> for MaArg {
    fn from(a: StructuredArray) -> MaArg {
        match a {
            StructuredArray::Array(a) => a.into(),
            StructuredArray::Records(a) => a.into_array().into(),
            StructuredArray::Masked(a) => a.into(),
            StructuredArray::MaskedRecords(a) => a.into(),
        }
    }
}
impl From<&StructuredArray> for MaArg {
    fn from(a: &StructuredArray) -> MaArg {
        a.clone().into()
    }
}
impl From<StructuredArray> for MaskedValue {
    fn from(a: StructuredArray) -> MaskedValue {
        match a {
            StructuredArray::Array(a) => MaskedValue::Value(a),
            StructuredArray::Records(a) => MaskedValue::Value(a.into_array()),
            StructuredArray::Masked(a) => MaskedValue::Array(a),
            StructuredArray::MaskedRecords(a) => MaskedValue::Array(a.into_masked_array()),
        }
    }
}

/// `np.dtype` of the arguments, seen as arrays.
fn arrays<A: Into<StructuredArray> + Clone>(items: &[A]) -> Vec<StructuredArray> {
    items.iter().map(|a| a.clone().into()).collect()
}

/// The names of a dtype that Python would iterate over.
fn names_of(dtype: &DType) -> Result<Vec<String>> {
    match dtype.names() {
        Some(names) => Ok(names.map(str::to_owned).collect()),
        None => bail!(Type, "'NoneType' object is not iterable"),
    }
}

/// `name in dtype.names`
fn has_name(dtype: &DType, name: &str) -> Result<bool> {
    match dtype.names() {
        Some(mut names) => Ok(names.any(|n| n == name)),
        None => bail!(Type, "argument of type 'NoneType' is not iterable"),
    }
}

/// Names, titles and dtypes of all fields, or a single one without a name (`_get_fieldspec`).
fn fieldspec(dtype: &DType) -> Vec<FieldSpec> {
    let Some(fields) = dtype.fields() else {
        return vec![FieldSpec::new("", dtype.clone())];
    };
    let spec = |f: &rustynumpy_core::dtype::Field| FieldSpec {
        title: f.title.clone(),
        ..FieldSpec::new(f.name.clone(), f.dtype.clone())
    };
    fields.iter().map(spec).collect()
}

/// Do both have the same name and title?
fn same_name(a: &FieldSpec, b: &FieldSpec) -> bool {
    let title = |f: &FieldSpec| f.title.as_ref().and_then(Title::as_str).map(str::to_owned);
    a.name == b.name && a.title.is_some() == b.title.is_some() && title(a) == title(b)
}

/// `max(a, b)` of dtypes: the second one if the first one can be cast to it safely.
fn larger(a: &DType, b: &DType) -> DType {
    if !a.is_equivalent(b) && can_cast_dtypes(a, b, Casting::Safe) { b.clone() } else { a.clone() }
}

/// `np.ma.masked_all(shape, dtype)`. The data, which mean nothing, are zeros.
fn masked_all(n: usize, dtype: &DType) -> Result<MaskedArray> {
    let mut out = MaskedArray::from_ndarray(create::zeros(n, dtype)?)?;
    out.set_raw_mask(create::ones(n, make_mask_descr(dtype)?)?);
    Ok(out)
}

/// The kind of array that the options ask for (`_fix_output`).
fn fix_output(output: MaskedArray, usemask: bool, asrecarray: bool) -> Result<StructuredArray> {
    Ok(match (usemask, asrecarray) {
        (true, true) => MaskedRecords::from_masked_array(output)?.into(),
        (true, false) => output.into(),
        (false, _) => fix_plain_output(output.filled_default()?, asrecarray),
    })
}

fn fix_plain_output(output: NdArray, asrecarray: bool) -> StructuredArray {
    if asrecarray { RecArray::from_ndarray(output).into() } else { output.into() }
}

/// The record array out of a result that was asked to be one.
fn into_records(output: StructuredArray) -> RecArray {
    match output {
        StructuredArray::Records(a) => a,
        other => RecArray::from_ndarray(other.into_data()),
    }
}

/// Values for the masked elements of some fields, which also become the fill values
/// (`_fix_defaults`).
fn fix_defaults(output: &MaskedArray, defaults: &[(String, MaArg)]) -> Result<()> {
    // This creates the fill value if there is none.
    output.fill_value()?;
    if defaults.is_empty() {
        return Ok(());
    }
    let fill_value = output.raw_fill_value().ok_or_else(|| err!(Value, "no fill value"))?;
    for (name, value) in defaults {
        if !has_name(output.dtype(), name)? {
            continue;
        }
        let field = output.data().field_view(name)?;
        let value = value.to_nested(field.dtype())?;
        fill_value.field_view(name)?.set_index(&[], value.clone())?;
        let mask = output.mask().map(|m| m.field_view(name))?;
        let Mask::Array(mask) = mask else {
            bail!(Index, "invalid index to scalar variable.");
        };
        field.set_index(&[Index::Array(mask)], value)?;
    }
    Ok(())
}
