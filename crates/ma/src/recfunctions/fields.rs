//! Adding, dropping, renaming and assigning fields.

use rustynumpy_core::dtype::{FieldSpec, IntoDType};
use rustynumpy_core::{Casting, DType, Ellipsis, Index, NdArray, Result, bail, create};
use rustynumpy_lib::rec::RecArray;

use super::merge::{MergeArraysOpts, merge_arrays_with};
use super::{
    StructuredArray, arrays, fieldspec, fix_output, fix_plain_output, has_name, into_records,
    masked_all, names_of,
};
use crate::array::MaArg;

/// Copy the fields of `input` to the fields of `output` with the same names, at all levels. The
/// output, which is also the result, may be longer and have other fields.
///
/// ```
/// use rustynumpy_core::create::zeros;
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::recursive_fill_fields;
/// let a = fromrecords([(1i64, 10.0), (2, 20.0)])?;
/// let b = zeros(3, "f8, i8".parse::<rustynumpy_core::DType>()?)?;
/// recursive_fill_fields(&a, &b)?;
/// assert_eq!(b.to_string(), "[(1., 10) (2., 20) (0.,  0)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn recursive_fill_fields(
    input: impl Into<StructuredArray>,
    output: impl Into<StructuredArray>,
) -> Result<StructuredArray> {
    let output = output.into();
    fill_fields(&input.into(), &output)?;
    Ok(output)
}

fn fill_fields(input: &StructuredArray, output: &StructuredArray) -> Result<()> {
    for name in names_of(output.dtype())? {
        if input.dtype().names().is_some() && input.dtype().field(&name).is_none() {
            continue;
        }
        let current = input.field(&name)?;
        let target = output.field(&name)?;
        if current.dtype().names().is_some() {
            fill_fields(&current, &target)?;
        } else {
            target.assign(&[Index::from(..current.len()? as isize)], &current)?;
        }
    }
    Ok(())
}

/// Options of [`drop_fields_with`].
#[derive(Clone, Debug)]
pub struct DropFieldsOpts {
    /// NumPy accepts this without any effect: the result has no mask, also if `base` has one.
    pub usemask: bool,
    /// Return a record array.
    pub asrecarray: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for DropFieldsOpts {
    fn default() -> Self {
        DropFieldsOpts { usemask: true, asrecarray: false, __more: () }
    }
}

/// A new array without the fields in `drop_names`, at all levels: `drop_fields(base, names)`. A
/// field all of whose own fields are dropped goes as well. The result has no mask.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::drop_fields;
/// let a = fromrecords([(1i64, 2i64, 3.0), (4, 5, 6.0)])?;
/// assert_eq!(drop_fields(&a, &["f1"])?.data().to_string(), "[(1, 3.) (4, 6.)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn drop_fields<S: AsRef<str>>(
    base: impl Into<StructuredArray>,
    drop_names: &[S],
) -> Result<StructuredArray> {
    drop_fields_with(base, drop_names, &DropFieldsOpts::default())
}

/// `drop_fields(base, drop_names, usemask, asrecarray)`
pub fn drop_fields_with<S: AsRef<str>>(
    base: impl Into<StructuredArray>,
    drop_names: &[S],
    opts: &DropFieldsOpts,
) -> Result<StructuredArray> {
    let base = base.into();
    let dropped: Vec<&str> = drop_names.iter().map(AsRef::as_ref).collect();
    let dtype = DType::from_list(&remaining(base.dtype(), &dropped)?, false)?;
    let output = create::zeros(base.shape(), dtype)?;
    fill_fields(&base, &output.clone().into())?;
    Ok(fix_plain_output(output, opts.asrecarray))
}

fn remaining(dtype: &DType, dropped: &[&str]) -> Result<Vec<FieldSpec>> {
    let mut out = Vec::new();
    for name in names_of(dtype)? {
        let current = &dtype.get_field(&name)?.dtype;
        if dropped.contains(&name.as_str()) {
            continue;
        }
        if current.names().is_some() {
            let inner = remaining(current, dropped)?;
            if !inner.is_empty() {
                out.push(FieldSpec::new(name, DType::from_list(&inner, false)?));
            }
        } else {
            out.push(FieldSpec::new(name, current.clone()));
        }
    }
    Ok(out)
}

/// The array with some of its fields only, in the order given (`_keep_fields`).
pub(super) fn keep_fields(base: &StructuredArray, names: &[&String]) -> Result<NdArray> {
    let spec =
        |name: &&String| Ok(FieldSpec::new(*name, base.dtype().get_field(name)?.dtype.clone()));
    let dtype = names.iter().map(spec).collect::<Result<Vec<_>>>()?;
    let output = create::zeros(base.shape(), DType::from_list(&dtype, false)?)?;
    fill_fields(base, &output.clone().into())?;
    Ok(output)
}

/// [`drop_fields`] with a record array as its result.
pub fn rec_drop_fields<S: AsRef<str>>(
    base: impl Into<StructuredArray>,
    drop_names: &[S],
) -> Result<RecArray> {
    let opts = DropFieldsOpts { asrecarray: true, ..Default::default() };
    drop_fields_with(base, drop_names, &opts).map(into_records)
}

/// A view with other names for some fields, at all levels: `rename_fields(base, {old: new})`.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::rename_fields;
/// let a = fromrecords([(1i64, 2.0)])?;
/// let b = rename_fields(&a, &[("f1", "price")])?;
/// assert_eq!(b.dtype().names().unwrap().collect::<Vec<_>>(), ["f0", "price"]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn rename_fields<K: AsRef<str>, V: AsRef<str>>(
    base: impl Into<StructuredArray>,
    namemapper: &[(K, V)],
) -> Result<StructuredArray> {
    fn renamed(dtype: &DType, new_name: &dyn Fn(&str) -> Option<String>) -> Result<DType> {
        let mut out = Vec::new();
        for name in names_of(dtype)? {
            let current = &dtype.get_field(&name)?.dtype;
            let current = match current.names() {
                Some(_) => renamed(current, new_name)?,
                None => current.clone(),
            };
            out.push(FieldSpec::new(new_name(&name).unwrap_or(name), current));
        }
        DType::from_list(&out, false)
    }
    let new_name = |name: &str| {
        let entry = namemapper.iter().rev().find(|(old, _)| old.as_ref() == name);
        entry.map(|(_, new)| new.as_ref().to_owned())
    };
    let base = base.into();
    base.view(&renamed(base.dtype(), &new_name)?)
}

/// Options of [`append_fields_with`].
#[derive(Clone, Debug)]
pub struct AppendFieldsOpts {
    /// Dtypes of the new fields, or a single one for all of them. By default the arrays keep
    /// theirs.
    pub dtypes: Option<Vec<DType>>,
    /// For missing data in arrays that are shorter than others, if there are several and `usemask`
    /// is false.
    pub fill_value: Option<MaArg>,
    /// Return a masked array.
    pub usemask: bool,
    /// Return a record array, or masked records.
    pub asrecarray: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AppendFieldsOpts {
    fn default() -> Self {
        AppendFieldsOpts {
            dtypes: None,
            fill_value: Some((-1).into()),
            usemask: true,
            asrecarray: false,
            __more: (),
        }
    }
}

/// A new array with one more field for each array in `data`: `append_fields(base, names, data)`.
/// The result is a masked array, where elements are masked that `base` or the new data are too
/// short for.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::append_fields;
/// let a = fromrecords([(1i64, 2.0), (3, 4.0)])?;
/// let b = append_fields(&a, &["x"], &[array([5i64, 6, 7])?])?.into_masked_array()?;
/// assert_eq!(b.filled((0i64, 0.0, 0i64))?.to_string(), "[(1, 2., 5) (3, 4., 6) (0, 0., 7)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn append_fields<S: AsRef<str>, A: Into<StructuredArray> + Clone>(
    base: impl Into<StructuredArray>,
    names: &[S],
    data: &[A],
) -> Result<StructuredArray> {
    append_fields_with(base, names, data, &AppendFieldsOpts::default())
}

/// `append_fields(base, names, data, dtypes, fill_value, usemask, asrecarray)`
pub fn append_fields_with<S: AsRef<str>, A: Into<StructuredArray> + Clone>(
    base: impl Into<StructuredArray>,
    names: &[S],
    data: &[A],
    opts: &AppendFieldsOpts,
) -> Result<StructuredArray> {
    if names.len() != data.len() {
        bail!(Value, "The number of arrays does not match the number of names");
    }
    let dtype_of = |i: usize| match opts.dtypes.as_deref() {
        None => Ok(None),
        Some([dtype]) => Ok(Some(dtype)),
        Some(dtypes) if dtypes.len() == data.len() => Ok(Some(&dtypes[i])),
        Some(_) => bail!(Value, "The dtypes argument must be None, a dtype, or a list."),
    };
    if data.is_empty() && opts.dtypes.as_ref().is_some_and(|dtypes| dtypes.len() > 1) {
        dtype_of(0)?;
    }
    let mut named = Vec::with_capacity(data.len());
    let data = arrays(data);
    // All conversions come before the first view.
    if opts.dtypes.is_none() {
        named.extend(data);
    } else {
        for (i, a) in data.iter().enumerate() {
            named.push(match dtype_of(i)? {
                Some(dtype) => a.astype(dtype, Casting::Unsafe, false)?,
                None => a.clone(),
            });
        }
    }
    for (a, name) in named.iter_mut().zip(names) {
        let field = FieldSpec::new(name.as_ref(), a.dtype().clone());
        *a = a.view(&DType::from_list(&[field], false)?)?;
    }

    let mut merge = MergeArraysOpts {
        fill_value: opts.fill_value.clone(),
        usemask: opts.usemask,
        ..Default::default()
    };
    let base = base.into();
    if base.shape().is_empty() {
        bail!(Type, "dispatcher for __array_function__ did not return an iterable");
    }
    let base = merge_arrays_with(&[base], &merge)?;
    let data = match named.len() {
        0 => bail!(Index, "pop from empty list"),
        1 => named.remove(0),
        _ => {
            merge.flatten = true;
            merge_arrays_with(&named, &merge)?
        }
    };
    let mut fields = fieldspec(base.dtype());
    let n = base.len()?.max(data.len()?);
    fields.extend(fieldspec(data.dtype()));
    let output = masked_all(n, &DType::from_list(&fields, false)?)?;
    let target = StructuredArray::from(&output);
    fill_fields(&base, &target)?;
    fill_fields(&data, &target)?;
    fix_output(output, opts.usemask, opts.asrecarray)
}

/// [`append_fields`] with a record array as its result: missing data get the default fill value
/// of their dtype.
pub fn rec_append_fields<S: AsRef<str>, A: Into<StructuredArray> + Clone>(
    base: impl Into<StructuredArray>,
    names: &[S],
    data: &[A],
) -> Result<RecArray> {
    rec_append_fields_with(base, names, data, None)
}

/// `rec_append_fields(base, names, data, dtypes)`: see [`AppendFieldsOpts::dtypes`].
pub fn rec_append_fields_with<S: AsRef<str>, A: Into<StructuredArray> + Clone>(
    base: impl Into<StructuredArray>,
    names: &[S],
    data: &[A],
    dtypes: Option<Vec<DType>>,
) -> Result<RecArray> {
    let opts = AppendFieldsOpts { dtypes, usemask: false, asrecarray: true, ..Default::default() };
    append_fields_with(base, names, data, &opts).map(into_records)
}

/// Options of [`repack_fields_with`].
#[derive(Clone, Debug, Default)]
pub struct RepackFieldsOpts {
    /// Put the fields where a C compiler puts them, instead of one directly after the other.
    pub align: bool,
    /// Do the same with fields inside of fields.
    pub recurse: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// The array without gaps between its fields: `repack_fields(a)`. If there are none, this is the
/// array itself. [`DType::repack_fields`] does it for dtypes.
///
/// ```
/// use rustynumpy_core::create::zeros;
/// use rustynumpy_core::{DType, Index};
/// use rustynumpy_ma::recfunctions::repack_fields;
/// let a = zeros(2, "i1, f8, i1".parse::<DType>()?)?.index(&[Index::Fields(vec!["f0".into(), "f2".into()])])?;
/// assert_eq!(a.itemsize(), 10);
/// assert_eq!(repack_fields(&a)?.data().itemsize(), 2);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn repack_fields(a: impl Into<StructuredArray>) -> Result<StructuredArray> {
    repack_fields_with(a, &RepackFieldsOpts::default())
}

/// `repack_fields(a, align, recurse)`
pub fn repack_fields_with(
    a: impl Into<StructuredArray>,
    opts: &RepackFieldsOpts,
) -> Result<StructuredArray> {
    let a = a.into();
    a.astype(&a.dtype().repack_fields(opts.align, opts.recurse)?, Casting::Unsafe, false)
}

/// Options of [`assign_fields_by_name_with`].
#[derive(Clone, Debug)]
pub struct AssignFieldsByNameOpts {
    /// Fields of the target that the source does not have become zero.
    pub zero_unassigned: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AssignFieldsByNameOpts {
    fn default() -> Self {
        AssignFieldsByNameOpts { zero_unassigned: true, __more: () }
    }
}

/// Assign to every field of `dst` the field of `src` with the same name, at all levels, and zero
/// if there is none: `assign_fields_by_name(dst, src)`. A plain assignment goes by position.
///
/// The result is `dst`. This matters only for a masked array that had neither fields nor a mask:
/// if the source has a mask, the result has one, too.
///
/// ```
/// use rustynumpy_core::create::zeros;
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::{assign_fields_by_name, rename_fields};
/// let a = fromrecords([(1i64, 2i64), (3, 4)])?;
/// let b = zeros(2, "i8, i8".parse::<rustynumpy_core::DType>()?)?;
/// assign_fields_by_name(rename_fields(&b, &[("f0", "f1"), ("f1", "f0")])?, &a)?;
/// assert_eq!(b.to_string(), "[(2, 1) (4, 3)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn assign_fields_by_name(
    dst: impl Into<StructuredArray>,
    src: impl Into<StructuredArray>,
) -> Result<StructuredArray> {
    assign_fields_by_name_with(dst, src, &AssignFieldsByNameOpts::default())
}

/// `assign_fields_by_name(dst, src, zero_unassigned)`
pub fn assign_fields_by_name_with(
    dst: impl Into<StructuredArray>,
    src: impl Into<StructuredArray>,
    opts: &AssignFieldsByNameOpts,
) -> Result<StructuredArray> {
    let (mut dst, src) = (dst.into(), src.into());
    let every = [Ellipsis.into()];
    match &mut dst {
        StructuredArray::Masked(a) if a.dtype().names().is_none() => a.set_index(&every, src)?,
        dst => assign_by_name(dst, &src, opts.zero_unassigned)?,
    }
    Ok(dst)
}

fn assign_by_name(dst: &StructuredArray, src: &StructuredArray, zero: bool) -> Result<()> {
    if dst.dtype().names().is_none() {
        return dst.assign(&[Ellipsis.into()], src);
    }
    for name in names_of(dst.dtype())? {
        if has_name(src.dtype(), &name)? {
            assign_by_name(&dst.field(&name)?, &src.field(&name)?, zero)?;
        } else if zero {
            dst.assign(&[Index::Field(name)], 0)?;
        }
    }
    Ok(())
}

/// A new array with another dtype, whose fields are assigned by name instead of by position:
/// `require_fields(array, required_dtype)`. Fields that the array does not have are zero.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::require_fields;
/// let a = fromrecords([(1i64, 2.5)])?;
/// let b = require_fields(&a, "f4, i2, u1")?;
/// assert_eq!(b.to_string(), "[(1., 2, 0)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn require_fields(
    array: impl Into<StructuredArray>,
    required_dtype: impl IntoDType,
) -> Result<NdArray> {
    let array = array.into();
    let out = create::zeros(array.shape(), required_dtype)?;
    assign_by_name(&out.clone().into(), &array, true)?;
    Ok(out)
}
