//! `merge_arrays`: the fields of several arrays next to each other.

use rustynumpy_core::create::{IntoArray, Nested, fromiter};
use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::{DType, Index, NdArray, Result, Scalar, bail, create};
use rustynumpy_lib::rec::RecArray;
use rustynumpy_lib::rec::values::{children, python_values};

use super::names::flatten_descr;
use super::{StructuredArray, arrays, fieldspec, fix_plain_output, view_masked};
use crate::array::{MaArg, MaskedArray, MaskedArrayOpts, check_fill_value};
use crate::masks::getmaskarray;
use crate::mrecords::MaskedRecords;

/// Options of [`merge_arrays_with`].
#[derive(Clone, Debug)]
pub struct MergeArraysOpts {
    /// For missing data in arrays that are shorter than others: one value, or a value for each
    /// field. `None` stands for the default of each dtype.
    pub fill_value: Option<MaArg>,
    /// Fields inside of fields become fields of the result.
    pub flatten: bool,
    /// Return a masked array, where missing data are masked.
    pub usemask: bool,
    /// Return a record array, or masked records.
    pub asrecarray: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MergeArraysOpts {
    fn default() -> Self {
        MergeArraysOpts {
            fill_value: Some((-1).into()),
            flatten: false,
            usemask: false,
            asrecarray: false,
            __more: (),
        }
    }
}

/// One array with a field for each of the arrays: `merge_arrays(arrays)`. Arrays that are shorter
/// than others are filled up with -1. All of them are flattened first.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_ma::recfunctions::merge_arrays;
/// let merged = merge_arrays(&[array([1i64, 2])?, array([10.0, 20.0, 30.0])?])?;
/// assert_eq!(merged.data().to_string(), "[( 1, 10.) ( 2, 20.) (-1, 30.)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// An array with a single field counts like an array without fields. As in NumPy, arrays of bytes
/// do not work, because Python sees a sequence of numbers in each of them, and neither do missing
/// data together with [`flatten`](MergeArraysOpts::flatten).
pub fn merge_arrays<A: Into<StructuredArray> + Clone>(seqarrays: &[A]) -> Result<StructuredArray> {
    merge_arrays_with(seqarrays, &MergeArraysOpts::default())
}

/// `merge_arrays(seqarrays, fill_value, flatten, usemask, asrecarray)`
pub fn merge_arrays_with<A: Into<StructuredArray> + Clone>(
    seqarrays: &[A],
    opts: &MergeArraysOpts,
) -> Result<StructuredArray> {
    let seqarrays = arrays(seqarrays);
    if let [a] = &seqarrays[..] {
        let dtype = match a.dtype().names() {
            Some(_) => a.dtype().clone(),
            None => DType::from_list(&[FieldSpec::new("", a.dtype().clone())], false)?,
        };
        if !opts.flatten || zip_dtype(&seqarrays, true)?.is_equivalent(&dtype) {
            return view_single(a, &dtype, opts);
        }
    }
    let Some(maxlength) = seqarrays.iter().map(|a| a.data().size()).max() else {
        bail!(Value, "max() iterable argument is empty");
    };
    let dtype = zip_dtype(&seqarrays, opts.flatten)?;

    let mut columns = Vec::with_capacity(seqarrays.len());
    let mut masks = Vec::with_capacity(seqarrays.len());
    for a in &seqarrays {
        let mut data = Column { values: a.data().ravel()?, filler: true.into_nested() };
        let mut mask = Column { values: getmaskarray(a)?.ravel()?, filler: true.into_nested() };
        if data.values.size() < maxlength {
            let fill = check_fill_value(opts.fill_value.as_ref(), a.dtype())?;
            data.filler = if fill.dtype().len() == 1 {
                let Nested::Tuple(mut items) = python_values(&fill)? else {
                    bail!(Type, "'{:?}' object is not subscriptable", fill.dtype());
                };
                items.swap_remove(0)
            } else {
                mask.filler = create::ones(1, mask.values.dtype())?.into_nested();
                let fill = fill.astype(a.dtype())?;
                Nested::Array(if fill.ndim() == 0 { fill.reshape(1)? } else { fill })
            };
        }
        columns.push(data);
        masks.push(mask);
    }
    let row = |columns: &[Column], i: usize| -> Result<Nested> {
        let mut items = Vec::with_capacity(columns.len());
        for column in columns {
            column.push(i, opts.flatten, &mut items)?;
        }
        Ok(Nested::Tuple(items))
    };
    let rows = |columns: &[Column]| {
        (0..maxlength).map(|i| row(columns, i)).collect::<Result<Vec<Nested>>>()
    };
    let output = fromiter(rows(&columns)?, dtype, maxlength as isize)?;
    if !opts.usemask {
        return Ok(fix_plain_output(output, opts.asrecarray));
    }
    let mask = MaArg::Nested(Nested::List(rows(&masks)?));
    let mask = MaskedArrayOpts { mask: mask.into(), ..Default::default() };
    let output = MaskedArray::new_with(output, &mask)?;
    Ok(if opts.asrecarray {
        MaskedRecords::from_masked_array(output)?.into()
    } else {
        output.into()
    })
}

/// A single array, flattened, as the kind of array that the options ask for.
fn view_single(
    a: &StructuredArray,
    dtype: &DType,
    opts: &MergeArraysOpts,
) -> Result<StructuredArray> {
    let a = a.ravel()?;
    if !opts.usemask {
        let data = a.data().view_dtype(dtype)?;
        return Ok(if opts.asrecarray { RecArray::from_ndarray(data).into() } else { data.into() });
    }
    if opts.asrecarray && matches!(a, StructuredArray::Array(_) | StructuredArray::Records(_)) {
        return Ok(MaskedRecords::from_ndarray(a.data().view_dtype(dtype)?)?.into());
    }
    // An array without a mask does not get one with the fields.
    let masked = match a {
        StructuredArray::Array(_) | StructuredArray::Records(_) => {
            let mut masked = a.into_masked_array()?;
            masked.set_dtype_unwarned(dtype)?;
            masked
        }
        a => view_masked(&a.into_masked_array()?, dtype)?,
    };
    Ok(if opts.asrecarray {
        MaskedRecords::from_masked_array(masked)?.into()
    } else {
        masked.into()
    })
}

/// The dtype of merged arrays (`_zip_dtype`).
fn zip_dtype(seqarrays: &[StructuredArray], flatten: bool) -> Result<DType> {
    let mut fields = Vec::new();
    for a in seqarrays {
        let current = a.dtype();
        if flatten {
            let flat = flatten_descr(current)?;
            fields.extend(flat.into_iter().map(|(name, dtype)| FieldSpec::new(name, dtype)));
        } else if current.names().is_some_and(|names| names.len() == 1) {
            fields.extend(fieldspec(current));
        } else {
            fields.push(FieldSpec::new("", current.clone()));
        }
    }
    DType::from_list(&fields, false)
}

/// Values of one array, and what follows them if it is too short.
struct Column {
    values: NdArray,
    filler: Nested,
}

impl Column {
    /// Add what row number `i` has from this array.
    fn push(&self, i: usize, flatten: bool, out: &mut Vec<Nested>) -> Result<()> {
        let element =
            if i < self.values.size() { element(&self.values, i)? } else { self.filler.clone() };
        if flatten { push_flat(element, out) } else { push_single(element, out) }
    }
}

/// `a[i]` of an array with one axis, as Python iterates over it.
fn element(a: &NdArray, i: usize) -> Result<Nested> {
    let element = a.basic_view(&[Index::Int(i as isize)])?;
    Ok(if element.ndim() > 0 {
        Nested::Array(element)
    } else if element.dtype().has_object() && element.dtype().names().is_none() {
        python_values(&element)?
    } else {
        Nested::Scalars(element)
    })
}

/// The values of a record, `None` for everything else. A `void` without fields has none.
fn record_items(element: &Nested) -> Result<Option<Vec<Nested>>> {
    let Nested::Scalars(a) = element else { return Ok(None) };
    if a.dtype().num() != rustynumpy_core::TypeNum::Void || a.ndim() > 0 {
        return Ok(None);
    }
    let value = |name| {
        let value = a.field_view(name)?;
        Ok(if value.ndim() == 0 { Nested::Scalars(value) } else { Nested::Array(value) })
    };
    a.dtype().names().into_iter().flatten().map(value).collect::<Result<_>>().map(Some)
}

/// Records at all levels give all of their values (`_izip_fields_flat`).
fn push_flat(element: Nested, out: &mut Vec<Nested>) -> Result<()> {
    match record_items(&element)? {
        Some(items) => items.into_iter().try_for_each(|item| push_flat(item, out)),
        None => {
            out.push(element);
            Ok(())
        }
    }
}

/// Records with a single field give its value, and everything that Python can iterate over except
/// for `str` gives its items (`_izip_fields`).
fn push_single(element: Nested, out: &mut Vec<Nested>) -> Result<()> {
    if let Nested::Scalars(a) | Nested::Values(a) = &element
        && a.ndim() == 0
        && let Scalar::Bytes(bytes) = a.to_scalar()?
    {
        out.extend(bytes.into_iter().map(|b| i64::from(b).into_nested()));
        return Ok(());
    }
    let items = match record_items(&element)? {
        Some(items) if items.len() == 1 => Some(items),
        Some(_) => None,
        None => children(&element)?,
    };
    match items {
        Some(items) => items.into_iter().try_for_each(|item| push_single(item, out)),
        None => {
            out.push(element);
            Ok(())
        }
    }
}
