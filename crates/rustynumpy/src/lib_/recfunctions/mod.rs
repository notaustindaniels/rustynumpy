//! `np.lib.recfunctions`: functions for structured arrays.
//!
//! ```
//! # use rustynumpy as np;
//! use np::lib::recfunctions as rfn;
//! let people = np::rec::array([("Ada", 36), ("Grace", 85)], [("name", "U5"), ("age", "i4")])?;
//! let heights = np::rec::array([("Grace", 1.68), ("Ada", 1.65)], [("name", "U5"), ("height", "f8")])?;
//!
//! let both = rfn::join_by("name", &people, &heights, ())?;
//! assert_eq!(both.field("height")?, [1.65, 1.68]);
//! let both = rfn::append_fields(&both, ("id", [7, 8]), ())?;
//! assert_eq!(both.dtype().names().unwrap(), ["name", "age", "height", "id"]);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! These functions return what NumPy's do with `usemask=False`: where a value is missing, the
//! result has the one that NumPy fills masked elements with, which is 999999 for integers, 1e20
//! for floats, `"N/A"` for strings, `NaT` for times and `true` for `bool`. Some functions have
//! an option for other values.

mod fields;
mod layout;
mod rows;

pub use fields::*;
pub use layout::*;
pub use rows::*;

use crate::args::{Output, options::options};
use crate::dtype::dtype_of_fields;
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayList, ArrayView, ArrayViewMut, DType, Field, IntoDType, Kind};
use rustynumpy_core::{self as engine, Error};
use std::collections::BTreeMap;

// ---- The fields of a dtype

/// A field with a name, but without a title or an offset.
fn named(name: impl Into<String>, dtype: DType) -> Field {
    Field {
        name: name.into(),
        dtype,
        offset: 0,
        title: None,
    }
}

/// `_get_fieldspec`: the fields, or a single one without a name.
fn fields_of(dtype: &DType) -> Vec<Field> {
    match dtype.names() {
        Some(_) => dtype.fields(),
        None => vec![named("", dtype.clone())],
    }
}

/// The dtype of an array that needs to have fields.
fn structured_dtype(array: &ArrayView<'_>) -> engine::Result<DType> {
    let dtype = array.dtype();
    match is_structured(&dtype) {
        true => Ok(dtype),
        false => Err(Error::value("arr must be a structured array")),
    }
}

fn is_structured(dtype: &DType) -> bool {
    dtype.names().is_some()
}

/// The name of a field, and those of the fields inside of it: a result of [`get_names`].
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct FieldName {
    /// Its name.
    pub name: String,
    /// The names of its fields, if it is structured itself.
    pub fields: Vec<FieldName>,
}

/// `np.lib.recfunctions.get_names(adtype)`: the names of the fields, and of those inside of them.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let point = np::dtype([("x", "f8"), ("y", "f8")])?;
/// let names = rfn::get_names(&np::dtype([("id", np::int64), ("center", point)])?);
/// assert_eq!(names[1].name, "center");
/// assert_eq!(names[1].fields[0].name, "x");
/// # Ok::<(), np::Error>(())
/// ```
///
/// If there are no fields, the list is empty.
pub fn get_names(adtype: &DType) -> Vec<FieldName> {
    let fields = adtype.fields().into_iter();
    let names = fields.map(|field| FieldName {
        name: field.name,
        fields: get_names(&field.dtype),
    });
    names.collect()
}

/// `np.lib.recfunctions.get_names_flat(adtype)`: the names of the fields and of those inside of
/// them, in one list.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let point = np::dtype([("x", "f8"), ("y", "f8")])?;
/// let names = rfn::get_names_flat(&np::dtype([("id", np::int64), ("center", point)])?);
/// assert_eq!(names, ["id", "center", "x", "y"]);
/// # Ok::<(), np::Error>(())
/// ```
pub fn get_names_flat(adtype: &DType) -> Vec<String> {
    let mut names = Vec::new();
    for field in adtype.fields() {
        names.push(field.name);
        names.extend(get_names_flat(&field.dtype));
    }
    names
}

/// `np.lib.recfunctions.flatten_descr(ndtype)`: the names and dtypes of the innermost fields.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let point = np::dtype([("x", "f8"), ("y", "f8")])?;
/// let fields = rfn::flatten_descr(&np::dtype([("id", np::int64), ("center", point)])?);
/// assert_eq!(np::dtype(fields)?, np::dtype([("id", "i8"), ("x", "f8"), ("y", "f8")])?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A dtype without fields gives a single pair, whose name is empty.
pub fn flatten_descr(ndtype: &DType) -> Vec<(String, DType)> {
    if !is_structured(ndtype) {
        return vec![(String::new(), ndtype.clone())];
    }
    let mut fields = Vec::new();
    for field in ndtype.fields() {
        match is_structured(&field.dtype) {
            true => fields.extend(flatten_descr(&field.dtype)),
            false => fields.push((field.name, field.dtype)),
        }
    }
    fields
}

/// `np.lib.recfunctions.get_fieldstructure(adtype)`: for each field the names of those that it is
/// in.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let point = np::dtype([("x", "f8"), ("y", "f8")])?;
/// let circle = np::dtype([("center", point), ("radius", np::float64)])?;
/// let parents = rfn::get_fieldstructure(&circle);
/// assert_eq!(parents["x"], ["center"]);
/// assert!(parents["radius"].is_empty());
/// # Ok::<(), np::Error>(())
/// ```
pub fn get_fieldstructure(adtype: &DType) -> BTreeMap<String, Vec<String>> {
    fn collect(dtype: &DType, path: &mut Vec<String>, parents: &mut BTreeMap<String, Vec<String>>) {
        for field in dtype.fields() {
            parents.insert(field.name.clone(), path.clone());
            path.push(field.name);
            collect(&field.dtype, path, parents);
            path.pop();
        }
    }
    let mut parents = BTreeMap::new();
    collect(adtype, &mut Vec::new(), &mut parents);
    parents
}

// ---- Copying fields

/// `np.lib.recfunctions.recursive_fill_fields(input, output)`: copies the fields of an array to
/// those with the same names of another one, which may be longer.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 10.0), (2, 20.0)], [("A", "i8"), ("B", "f8")])?;
/// let mut b = np::zeros(3, a.dtype())?;
/// rfn::recursive_fill_fields(&a, &mut b)?;
/// assert_eq!(b.field("B")?, [10.0, 20.0, 0.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a value cannot be converted, or `output` is shorter.
#[track_caller]
pub fn recursive_fill_fields(input: impl ArrayLike, mut output: impl Output) -> Result<()> {
    Ok(fill_fields(&input.asarray(), &mut output.target(true)?)?)
}

fn fill_fields(input: &ArrayView<'_>, output: &mut ArrayViewMut<'_>) -> engine::Result<()> {
    let from = input.dtype();
    for field in output.dtype().fields() {
        let Some(source) = from.field(&field.name) else {
            continue;
        };
        let source = input.field(&source.name)?;
        let mut target = output.field_mut(&field.name)?;
        match is_structured(&source.dtype()) {
            true => fill_fields(&source, &mut target)?,
            false if source.ndim() == 0 => target.assign(&source)?,
            false => target.slice_mut(..source.shape()[0])?.assign(&source)?,
        }
    }
    Ok(())
}

/// Sets all elements to what NumPy fills masked elements with: `default_fill_value`.
fn fill_with_defaults(output: &mut ArrayViewMut<'_>) -> engine::Result<()> {
    let dtype = output.dtype();
    for field in dtype.fields() {
        fill_with_defaults(&mut output.field_mut(&field.name)?)?;
    }
    match dtype.kind() {
        Kind::Bool => output.assign(true)?,
        // Small integers have the lowest bits of the number.
        Kind::SignedInteger | Kind::UnsignedInteger => {
            output.assign(crate::array(999_999).astype(&dtype)?)?;
        }
        Kind::Float | Kind::Complex => output.assign(1e20)?,
        Kind::Datetime | Kind::Timedelta => output.assign("NaT")?,
        Kind::Bytes | Kind::Str | Kind::String => output.assign("N/A")?,
        Kind::Void if !is_structured(&dtype) => {
            let len = dtype.itemsize();
            let bytes: Vec<u8> = b"???"
                .iter()
                .copied()
                .chain(std::iter::repeat(0))
                .take(len)
                .collect();
            let value = crate::files::array_of_bytes(&bytes, &dtype);
            if len > 0 {
                output.assign(value?.reshaped(&[])?)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// An array for results, whose elements are those for missing values.
fn missing(len: usize, dtype: &DType) -> engine::Result<Array> {
    let mut array = Array::zeroed(&[len as isize], dtype)?;
    fill_with_defaults(&mut array.elements_mut()?)?;
    Ok(array)
}

/// The arrays of a list. A single array is one of them, and no list of its elements.
fn arrays_of(arrays: &impl ArrayList) -> Vec<ArrayView<'_>> {
    match arrays.whole() {
        Some(array) => vec![array],
        None => arrays.views(),
    }
}

/// Sets all fields to the same value, by the rules for conversions like that of -1 to a string.
fn fill_records(output: &mut ArrayViewMut<'_>, value: &Array) -> engine::Result<()> {
    let dtype = output.dtype();
    match is_structured(&dtype) {
        true => dtype
            .fields()
            .iter()
            .try_for_each(|field| fill_records(&mut output.field_mut(&field.name)?, value)),
        false => Ok(output.assign(value.astype(dtype)?)?),
    }
}

/// The array in one dimension. A structured dtype without other fields if it has none.
fn as_records<'a>(array: &ArrayView<'a>) -> engine::Result<ArrayView<'a>> {
    let array = array.ravel()?;
    match is_structured(&array.dtype()) {
        true => Ok(array),
        false => as_field(&array, ""),
    }
}

/// The array as the only field of a structured array.
fn as_field<'a>(array: &ArrayView<'a>, name: &str) -> engine::Result<ArrayView<'a>> {
    let dtype = dtype_of_fields([named(name, array.dtype())], false)?;
    Ok(array.view_as(dtype)?)
}

options! {
    /// Options of [`assign_fields_by_name`]. `()` stands for the defaults.
    AssignFieldsByName from value(zero_unassigned: bool) {
        /// `zero_unassigned=`: whether fields that `src` does not have become zero.
        zero_unassigned: value(bool) = true;
    }
}

/// `np.lib.recfunctions.assign_fields_by_name(dst, src, zero_unassigned)`: copies each field to the
/// one with the same name. An assignment of arrays goes by the position of the fields.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let src = np::rec::array([(1, 2.5), (3, 4.5)], [("a", "i4"), ("b", "f8")])?;
/// let mut dst = np::ones(2, [("b", "f8"), ("c", "f8")])?;
/// rfn::assign_fields_by_name(&mut dst, &src, ())?;
/// assert_eq!(dst.field("b")?, [2.5, 4.5]);
/// assert_eq!(dst.field("c")?, [0.0, 0.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a value cannot be converted, or the shapes do not fit together.
#[track_caller]
pub fn assign_fields_by_name(
    mut dst: impl Output,
    src: impl ArrayLike,
    options: impl Into<AssignFieldsByName>,
) -> Result<()> {
    let zero_unassigned = options.into().zero_unassigned;
    Ok(assign_by_name(
        &mut dst.target(true)?,
        &src.asarray(),
        zero_unassigned,
    )?)
}

fn assign_by_name(
    dst: &mut ArrayViewMut<'_>,
    src: &ArrayView<'_>,
    zero_unassigned: bool,
) -> engine::Result<()> {
    if !is_structured(&dst.dtype()) {
        return Ok(dst.assign(src)?);
    }
    let from = src.dtype();
    for field in dst.dtype().fields() {
        let mut target = dst.field_mut(&field.name)?;
        let has_field = from.names().unwrap_or_default().contains(&&field.name[..]);
        if has_field {
            assign_by_name(&mut target, &src.field(&field.name)?, zero_unassigned)?;
        } else if zero_unassigned {
            fill_records(&mut target, &crate::array(0))?;
        }
    }
    Ok(())
}

/// `np.lib.recfunctions.require_fields(array, required_dtype)`: the array with the fields of
/// another dtype, each from the one with the same name. Those that the array does not have are
/// zero.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::ones(4, [("a", "i4"), ("b", "f8"), ("c", "u1")])?;
/// let b = rfn::require_fields(&a, [("b", "f4"), ("new", "u1")])?;
/// assert_eq!(b.field("b")?, [1.0; 4]);
/// assert_eq!(b.field("new")?, [0; 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a value cannot be converted.
#[track_caller]
pub fn require_fields(array: impl ArrayLike, required_dtype: impl IntoDType) -> Result<Array> {
    let array = array.asarray();
    let dtype = crate::dtype(required_dtype)?;
    let mut result = Array::zeroed(&crate::dims_of(array.shape()), &dtype)?;
    assign_by_name(&mut result.elements_mut()?, &array, true)?;
    Ok(result)
}
