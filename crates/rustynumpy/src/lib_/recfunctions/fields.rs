//! Adding, removing and renaming fields.

use super::*;
use crate::args::{GivenDType, IntoView, Strings, options::options};
use crate::dtype::dtype_of_fields;
use crate::error::Result;
use crate::files::NamedArrays;
use crate::{Array, ArrayLike, ArrayList, ArrayView, DType, Field, IntoDType};
use rustynumpy_core::{self as engine, Error};
use std::collections::BTreeMap;

options! {
    /// Options of [`merge_arrays`]. The value for missing elements can also be given directly.
    MergeArrays from array(fill_value) {
        /// `fill_value=`: what the arrays have after their end, if another one is longer. The
        /// default is -1.
        fill_value: array;
        /// `flatten=`: whether the result has the innermost fields of the arrays, instead of a
        /// field for each array.
        flatten: flag;
    }
}

/// `np.lib.recfunctions.merge_arrays(seqarrays, fill_value, flatten)`: a structured array with a
/// field for each of the arrays.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let merged = rfn::merge_arrays(([1, 2], [10.0, 20.0, 30.0]), ())?;
/// assert_eq!(merged.dtype(), np::dtype("i8,f8")?);
/// assert_eq!(merged.field("f0")?, [1, 2, -1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Arrays with several dimensions are flattened. An array that has one field gives this field
/// its name. To flatten the fields of a single array, give a list with it: `[&a]`.
///
/// # Errors
/// If two fields have the same name, or `fill_value` cannot be converted.
#[track_caller]
pub fn merge_arrays(seqarrays: impl ArrayList, options: impl Into<MergeArrays>) -> Result<Array> {
    let options = options.into();
    let fill_value = options.fill_value.unwrap_or_else(|| crate::array(-1));
    Ok(merge(&arrays_of(&seqarrays), &fill_value, options.flatten)?)
}

fn merge(arrays: &[ArrayView<'_>], fill_value: &Array, flatten: bool) -> engine::Result<Array> {
    if let [array] = arrays
        && (!flatten || !is_structured(&array.dtype()))
    {
        return Ok(as_records(array)?.into_owned());
    }
    let mut fields = Vec::new();
    // What the fields of the result are parts of.
    let mut columns = Vec::new();
    for array in arrays {
        let array = array.ravel()?;
        let dtype = array.dtype();
        if flatten {
            for (name, dtype) in flatten_descr(&dtype) {
                fields.push(named(name, dtype));
            }
            innermost_fields(&array, &mut columns)?;
        } else if dtype.fields().len() == 1 {
            let field = dtype.fields().remove(0);
            columns.push(array.field(&field.name)?);
            fields.push(field);
        } else {
            fields.push(named("", dtype));
            columns.push(array);
        }
    }
    let len = columns.iter().map(|column| column.shape()[0]).max();
    let len = len.ok_or_else(|| Error::value("max() iterable argument is empty"))?;
    let dtype = dtype_of_fields(fields, false)?;
    let mut merged = Array::zeroed(&[len as isize], &dtype)?;
    for (column, field) in columns.iter().zip(dtype.fields()) {
        let mut target = merged.field_mut(&field.name)?;
        let given = column.shape()[0];
        target.slice_mut(..given)?.assign(column)?;
        if given < len {
            fill_records(&mut target.slice_mut(given..)?, fill_value)?;
        }
    }
    Ok(merged)
}

fn innermost_fields<'a>(
    array: &ArrayView<'a>,
    columns: &mut Vec<ArrayView<'a>>,
) -> engine::Result<()> {
    if !is_structured(&array.dtype()) {
        columns.push(array.clone());
        return Ok(());
    }
    for field in array.dtype().fields() {
        innermost_fields(&array.field(&field.name)?, columns)?;
    }
    Ok(())
}

options! {
    /// Options of [`append_fields`]. `()` stands for the defaults.
    AppendFields {
        /// `fill_value=`: what the shorter ones of several new fields have after their end. The
        /// default is -1.
        fill_value: array;
        /// The dtypes of the new fields.
        dtypes: hidden(Vec<GivenDType>);
    }
}

impl AppendFields {
    /// `dtypes=`: the dtypes of the new fields, or a list with a single one for all of them.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::lib::recfunctions as rfn;
    /// let options = rfn::AppendFields::new().dtypes(["f4", "i2"]);
    /// let table = rfn::append_fields([0, 1], (("a", [0.5, 1.5]), ("b", [2, 3])), options)?;
    /// assert_eq!(table.dtype(), np::dtype([("f0", "i8"), ("a", "f4"), ("b", "i2")])?);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn dtypes<D: IntoDType>(self, dtypes: impl IntoIterator<Item = D>) -> AppendFields {
        let dtypes = dtypes.into_iter().map(GivenDType::new).collect();
        AppendFields { dtypes, ..self }
    }
}

/// `np.lib.recfunctions.append_fields(base, names, data, ...)`: the array with additional fields.
///
/// A new field is a pair of its name and its elements:
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 10.0), (2, 20.0)], [("x", "i8"), ("y", "f8")])?;
/// let b = rfn::append_fields(&a, ("z", [0.5, 1.5]), ())?;
/// assert_eq!(b.dtype(), np::dtype([("x", "i8"), ("y", "f8"), ("z", "f8")])?);
/// let b = rfn::append_fields(&a, (("z", [0.5, 1.5]), ("label", ["a", "b"])), ())?;
/// assert_eq!(b.field("label")?, ["a", "b"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If the lengths differ, the result has the largest one.
///
/// # Errors
/// If two fields have the same name.
#[track_caller]
pub fn append_fields(
    base: impl ArrayLike,
    fields: impl NamedArrays,
    options: impl Into<AppendFields>,
) -> Result<Array> {
    let options = options.into();
    let fill_value = options
        .fill_value
        .clone()
        .unwrap_or_else(|| crate::array(-1));
    let base = as_records(&base.asarray())?;
    let fields = fields.arrays();
    let dtype_of = |i: usize| match options.dtypes.len() {
        0 => Ok(None),
        1 => options.dtypes[0].get(),
        _ => options.dtypes[i].get(),
    };
    if options.dtypes.len() > 1 && options.dtypes.len() != fields.len() {
        return Err(Error::value(
            "The dtypes argument must be None, a dtype, or a list.",
        ))?;
    }
    let mut columns = Vec::with_capacity(fields.len());
    for (i, (name, array)) in fields.into_iter().enumerate() {
        let mut array = array.into_view();
        if let Some(dtype) = dtype_of(i)? {
            array = array.astype(dtype)?.into();
        }
        columns.push(as_field(&array, name)?);
    }
    let columns = merge(&columns, &fill_value, true)?;
    let mut specification = base.dtype().fields();
    specification.extend(columns.dtype().fields());
    let len = base.shape()[0].max(columns.shape()[0]);
    let mut output = missing(len, &dtype_of_fields(specification, false)?)?;
    fill_fields(&base, &mut output.elements_mut()?)?;
    fill_fields(&columns, &mut output.elements_mut()?)?;
    Ok(output)
}

/// `np.lib.recfunctions.rec_append_fields(base, names, data, dtypes)`: the same as
/// [`append_fields`], since arrays of records are ordinary arrays here.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 10.0), (2, 20.0)], [("x", "i8"), ("y", "f8")])?;
/// assert_eq!(rfn::rec_append_fields(&a, ("n", [3, 4]), ())?.field("n")?, [3, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If two fields have the same name.
#[track_caller]
pub fn rec_append_fields(
    base: impl ArrayLike,
    fields: impl NamedArrays,
    options: impl Into<AppendFields>,
) -> Result<Array> {
    append_fields(base, fields, options)
}

/// `np.lib.recfunctions.drop_fields(base, drop_names)`: the array without some fields, also
/// inside of others.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 2.5, "a"), (3, 4.5, "b")], "i4,f8,U1")?;
/// assert_eq!(rfn::drop_fields(&a, "f1")?.dtype(), np::dtype([("f0", "i4"), ("f2", "U1")])?);
/// assert_eq!(rfn::drop_fields(&a, ["f0", "f1"])?.field("f2")?, ["a", "b"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Names that do not exist are ignored. To keep some fields, use `a.fields(["f0", "f2"])?`.
///
/// # Errors
/// If the array has no fields.
#[track_caller]
pub fn drop_fields(base: impl ArrayLike, drop_names: impl Into<Strings>) -> Result<Array> {
    fn without(dtype: &DType, names: &[String]) -> engine::Result<Vec<Field>> {
        let mut fields = Vec::new();
        for field in dtype.fields() {
            if names.contains(&field.name) {
                continue;
            }
            if is_structured(&field.dtype) {
                let inner = without(&field.dtype, names)?;
                if !inner.is_empty() {
                    fields.push(named(field.name, dtype_of_fields(inner, false)?));
                }
            } else {
                fields.push(named(field.name, field.dtype));
            }
        }
        Ok(fields)
    }

    let base = base.asarray();
    let dtype = structured_dtype(&base)?;
    let fields = without(&dtype, drop_names.into().as_slice())?;
    let shape = crate::dims_of(base.shape());
    let mut output = Array::zeroed(&shape, &dtype_of_fields(fields, false)?)?;
    fill_fields(&base, &mut output.elements_mut()?)?;
    Ok(output)
}

/// `np.lib.recfunctions.rec_drop_fields(base, drop_names)`: the same as [`drop_fields`], since
/// arrays of records are ordinary arrays here.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 2.5), (3, 4.5)], "i4,f8")?;
/// assert_eq!(rfn::rec_drop_fields(&a, "f1")?.dtype().names().unwrap(), ["f0"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no fields.
#[track_caller]
pub fn rec_drop_fields(base: impl ArrayLike, drop_names: impl Into<Strings>) -> Result<Array> {
    drop_fields(base, drop_names)
}

/// `np.lib.recfunctions.rename_fields(base, namemapper)`: the same array with other names for
/// some fields, also inside of others.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 2.5), (3, 4.5)], "i4,f8")?;
/// let b = rfn::rename_fields(&a, [("f0", "id"), ("f1", "value")])?;
/// assert_eq!(b.field("value")?, [2.5, 4.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The new names are pairs, or a map.
///
/// # Errors
/// If two fields would have the same name, or there are gaps between the fields.
#[track_caller]
pub fn rename_fields<'a, Old: AsRef<str>, New: AsRef<str>>(
    base: impl IntoView<'a>,
    namemapper: impl IntoIterator<Item = (Old, New)>,
) -> Result<ArrayView<'a>> {
    fn renamed(dtype: &DType, names: &BTreeMap<String, String>) -> engine::Result<DType> {
        let mut fields = Vec::new();
        for field in dtype.fields() {
            let dtype = match is_structured(&field.dtype) {
                true => renamed(&field.dtype, names)?,
                false => field.dtype,
            };
            let name = names.get(&field.name).cloned().unwrap_or(field.name);
            fields.push(named(name, dtype));
        }
        dtype_of_fields(fields, false)
    }

    let base = base.into_view();
    let names = namemapper.into_iter();
    let names = names.map(|(old, new)| (old.as_ref().to_owned(), new.as_ref().to_owned()));
    let dtype = renamed(&structured_dtype(&base)?, &names.collect())?;
    base.view_as(dtype)
}
