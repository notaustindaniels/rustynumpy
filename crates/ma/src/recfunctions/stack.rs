//! `stack_arrays` and `find_duplicates`.

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::{DType, Index, NdArray, Result, bail, create, err, umath};

use super::{
    StructuredArray, arrays, fieldspec, fix_defaults, fix_output, get_fieldstructure, larger,
    masked_all, same_name,
};
use crate::array::MaArg;
use crate::functions::{concatenate, default_argsort_axis};
use crate::masks::Mask;

/// Options of [`stack_arrays_with`].
#[derive(Clone, Debug)]
pub struct StackArraysOpts {
    /// Values for the elements of some fields that are missing. Others get the default fill value
    /// of their dtype.
    pub defaults: Vec<(String, MaArg)>,
    /// Return a masked array.
    pub usemask: bool,
    /// Return a record array, or masked records.
    pub asrecarray: bool,
    /// Fields with the same name may have different dtypes if one of them can be cast to the
    /// other.
    pub autoconvert: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for StackArraysOpts {
    fn default() -> Self {
        StackArraysOpts {
            defaults: Vec::new(),
            usemask: true,
            asrecarray: false,
            autoconvert: false,
            __more: (),
        }
    }
}

/// One array after the other, with the fields of all of them: `stack_arrays(arrays)`. Elements
/// are masked for fields that an array does not have. A single array is returned as it is.
///
/// ```
/// use rustynumpy_lib::rec::{FromrecordsOpts, fromrecords, fromrecords_with};
/// use rustynumpy_ma::recfunctions::stack_arrays;
/// let a = fromrecords([("A", 1i64), ("B", 2)])?;
/// let names = FromrecordsOpts { names: Some("f0, x".into()), ..Default::default() };
/// let b = fromrecords_with([("a", 0.5)], &names)?;
/// let both = stack_arrays(&[&a, &b])?.into_masked_array()?;
/// assert_eq!(both.filled(("", -1i64, -1.0))?.to_string(),
///     "[('A',  1, -1. ) ('B',  2, -1. ) ('a', -1,  0.5)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn stack_arrays<A: Into<StructuredArray> + Clone>(arrays: &[A]) -> Result<StructuredArray> {
    stack_arrays_with(arrays, &StackArraysOpts::default())
}

/// `stack_arrays(arrays, defaults, usemask, asrecarray, autoconvert)`
pub fn stack_arrays_with<A: Into<StructuredArray> + Clone>(
    seqarrays: &[A],
    opts: &StackArraysOpts,
) -> Result<StructuredArray> {
    let mut seqarrays = arrays(seqarrays);
    if seqarrays.len() == 1 {
        return Ok(seqarrays.remove(0));
    }
    let seqarrays = seqarrays.iter().map(StructuredArray::ravel).collect::<Result<Vec<_>>>()?;
    let [first, rest @ ..] = &seqarrays[..] else {
        bail!(Index, "list index out of range");
    };
    let mut fields = fieldspec(first.dtype());
    for a in rest {
        for new in fieldspec(a.dtype()) {
            let Some(old) = fields.iter_mut().find(|f| same_name(f, &new)) else {
                fields.push(new);
                continue;
            };
            if opts.autoconvert {
                old.dtype = larger(&new.dtype, &old.dtype);
            } else if !new.dtype.is_equivalent(&old.dtype) {
                bail!(Type, "Incompatible type '{}' <> '{}'", old.dtype, new.dtype);
            }
        }
    }
    let output = if fields.len() == 1 {
        concatenate(&seqarrays, 0)?
    } else {
        stack_fields(&seqarrays, &fields)?
    };
    fix_defaults(&output, &opts.defaults)?;
    fix_output(output, opts.usemask, opts.asrecarray)
}

fn stack_fields(seqarrays: &[StructuredArray], fields: &[FieldSpec]) -> Result<crate::MaskedArray> {
    let total = seqarrays.iter().map(|a| a.data().size()).sum();
    let output = masked_all(total, &DType::from_list(fields, false)?)?;
    let target = StructuredArray::from(&output);
    let mut seen: Vec<&str> = Vec::new();
    let mut start = 0;
    for a in seqarrays {
        let end = start + a.data().size();
        let rows = range(start, end);
        match a.dtype().names() {
            None => target.field(&format!("f{}", seen.len()))?.assign(&rows, a)?,
            Some(names) => {
                for name in names {
                    target.field(name)?.assign(&rows, a.field(name)?)?;
                    if !seen.contains(&name) {
                        seen.push(name);
                    }
                }
            }
        }
        start = end;
    }
    Ok(output)
}

/// Options of [`find_duplicates_with`].
#[derive(Clone, Debug)]
pub struct FindDuplicatesOpts {
    /// Compare only this field, which may be inside of another one.
    pub key: Option<String>,
    /// Masked elements are no duplicates. For whole records, all fields have to be masked for
    /// that. Without this, masked elements count as their fill value.
    pub ignoremask: bool,
    /// Return also where the duplicates are.
    pub return_index: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FindDuplicatesOpts {
    fn default() -> Self {
        FindDuplicatesOpts { key: None, ignoremask: true, return_index: false, __more: () }
    }
}

/// The result of [`find_duplicates_with`].
#[derive(Clone, Debug)]
pub struct FindDuplicatesResult {
    /// The records that are equal to others, in sorted order: a masked array.
    pub duplicates: StructuredArray,
    /// Where they are in the array, if `return_index` was given.
    pub index: Option<NdArray>,
}

/// All records of a masked array that occur more than once: `find_duplicates(a)`.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::recfunctions::find_duplicates;
/// let a = fromrecords([(1i64, "x"), (2, "y"), (1, "x")])?;
/// let found = find_duplicates(MaskedArray::from_ndarray(a.into_array())?)?;
/// assert_eq!(found.data().to_string(), "[(1, 'x') (1, 'x')]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn find_duplicates(a: impl Into<StructuredArray>) -> Result<StructuredArray> {
    find_duplicates_with(a, &FindDuplicatesOpts::default()).map(|found| found.duplicates)
}

/// `find_duplicates(a, key, ignoremask, return_index)`. Arrays without a mask are an error.
pub fn find_duplicates_with(
    a: impl Into<StructuredArray>,
    opts: &FindDuplicatesOpts,
) -> Result<FindDuplicatesResult> {
    let a = a.into().ravel()?;
    let structure = get_fieldstructure(a.dtype())?;
    let mut base = a.clone();
    if let Some(key) = opts.key.as_deref().filter(|key| !key.is_empty()) {
        let Some((_, path)) = structure.into_iter().find(|(name, _)| name == key) else {
            return Err(err!(Key, "{key}"));
        };
        for name in path.iter().map(String::as_str).chain([key]) {
            base = base.field(name)?;
        }
    }
    let Some(masked) = base.masked() else {
        // Sorting comes first, and not everything can be sorted.
        base.data().argsort(-1)?;
        let e = match base {
            StructuredArray::Records(_) => err!(Attribute, "recarray has no attribute filled"),
            _ => err!(Attribute, "'numpy.ndarray' object has no attribute 'filled'"),
        };
        return Err(e);
    };
    let order = masked.argsort(default_argsort_axis(masked)?)?;
    let sorted = base.index(&[Index::Array(order.clone())])?.into_masked_array()?;
    let values = sorted.filled_default()?;
    let tail = [Index::from(1..)];
    let flag = values
        .index(&[Index::from(..-1)])?
        .rich_compare(&values.index(&tail)?.into(), CmpOp::Eq)?;
    if opts.ignoremask
        && let Mask::Array(mask) = sorted.recordmask()?
    {
        if mask.ndim() == 0 {
            bail!(Index, "invalid index to scalar variable.");
        }
        flag.set_index(&[Index::Array(mask.index(&tail)?)], false)?;
    }
    let flag = [Index::Array(with_neighbours(&flag)?)];
    Ok(FindDuplicatesResult {
        duplicates: a.index(&[Index::Array(order.clone())])?.index(&flag)?,
        index: opts.return_index.then(|| order.index(&flag)).transpose()?,
    })
}

/// Which elements are equal to the one before or after them, from whether each but the first is
/// equal to the one before.
pub(super) fn with_neighbours(equal: &NdArray) -> Result<NdArray> {
    let first = create::zeros(1, DType::BOOL)?;
    let flag = create::concatenate(&[first, equal.clone()], 0)?;
    let head = flag.index(&[Index::from(..-1)])?;
    let either = umath::logical_or(&head, flag.index(&[Index::from(1..)])?)?;
    head.set_index(&[Index::Ellipsis], either.into_nested())?;
    Ok(flag)
}

/// `[start:end]`
pub(super) fn range(start: usize, end: usize) -> [Index; 1] {
    [Index::from(start as isize..end as isize)]
}
