//! Structured arrays as arrays with one more axis, and back.

use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::dtype::{FieldSpec, result_type};
use rustynumpy_core::{Casting, DType, Index, NdArray, Result, bail, create};

use super::{StructuredArray, names_of};

/// Values inside of a dtype: `count` of them directly after each other.
struct Part {
    /// The dtype of a single value.
    base: DType,
    count: usize,
    offset: usize,
}

/// All innermost fields of a dtype, those of subarrays of records included
/// (`_get_fields_and_offsets`).
fn parts(dtype: &DType, offset: usize, out: &mut Vec<Part>) -> Result<()> {
    if dtype.names().is_none() {
        names_of(dtype)?;
    }
    for f in dtype.fields().unwrap_or_default() {
        let (mut base, mut count) = (&f.dtype, 1usize);
        while let Some((inner, shape)) = base.subarray_parts() {
            // A dtype has at most 2^31 bytes, but values of no bytes can be more.
            let n = shape.iter().try_fold(count, |n, &m| n.checked_mul(m));
            let Some(n) = n else { bail!(Value, "Maximum allowed dimension exceeded") };
            (base, count) = (inner, n);
        }
        let start = f.offset + offset;
        if base.names().is_none() {
            out.push(Part { base: base.clone(), count, offset: start });
        } else {
            for i in 0..count {
                parts(base, start + i * base.itemsize(), out)?;
            }
        }
    }
    Ok(())
}

/// A dtype with fields `f0`, `f1` and so on for the parts. All of them have a dtype of their own
/// if there is none for all; then they stay where they are.
fn dtype_of_parts(parts: &[Part], itemsize: usize, all: Option<&DType>) -> Result<DType> {
    let field = |(i, part): (usize, &Part)| {
        let base = all.unwrap_or(&part.base);
        let spec = FieldSpec::new(format!("f{i}"), DType::subarray(base.clone(), &[part.count])?);
        Ok(if all.is_none() { spec.at(part.offset) } else { spec })
    };
    let fields = parts.iter().enumerate().map(field).collect::<Result<Vec<_>>>()?;
    DType::from_dict(&fields, all.is_none().then_some(itemsize), false)
}

/// The number of bytes between values that are all the same distance apart (`_common_stride`).
fn common_stride(parts: &[Part], itemsize: usize) -> Option<isize> {
    let size = itemsize as isize;
    let [first, second, ..] = parts else { return Some(size) };
    let negative = second.offset < first.offset;
    let mut order: Vec<&Part> = parts.iter().collect();
    if negative {
        order.reverse();
    }
    let (mut last, mut stride) = (None, None);
    for part in order {
        let offset = part.offset as isize;
        let mut end = offset;
        if part.count != 1 {
            if negative || *stride.get_or_insert(size) != size {
                // Subarrays go in one direction only.
                return None;
            }
            end += (part.count as isize - 1) * size;
        }
        if let Some(last) = last
            && *stride.get_or_insert(offset - last) != offset - last
        {
            return None;
        }
        last = Some(end);
    }
    stride.map(|stride| if negative { -stride } else { stride })
}

/// Options of [`structured_to_unstructured_with`].
#[derive(Clone, Debug)]
pub struct StructuredToUnstructuredOpts {
    /// The dtype of the result. By default it is one that all fields can be cast to.
    pub dtype: Option<DType>,
    /// Always return new memory.
    pub copy: bool,
    /// Which conversions of the fields are allowed.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for StructuredToUnstructuredOpts {
    fn default() -> Self {
        StructuredToUnstructuredOpts {
            dtype: None,
            copy: false,
            casting: Casting::Unsafe,
            __more: (),
        }
    }
}

/// The values of all fields along a new last axis: `structured_to_unstructured(arr)`. Subarrays
/// and fields of fields count as many fields.
///
/// The result shares its memory with `arr` if that is a plain array, all fields have the dtype of
/// the result, and they are at the same distance from each other.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::structured_to_unstructured;
/// let a = fromrecords([(1i64, 2.5), (3, 4.5)])?;
/// let b = structured_to_unstructured(&a)?;
/// assert_eq!(b.data().to_string(), "[[1.  2.5]\n [3.  4.5]]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn structured_to_unstructured(arr: impl Into<StructuredArray>) -> Result<StructuredArray> {
    structured_to_unstructured_with(arr, &StructuredToUnstructuredOpts::default())
}

/// `structured_to_unstructured(arr, dtype, copy, casting)`
pub fn structured_to_unstructured_with(
    arr: impl Into<StructuredArray>,
    opts: &StructuredToUnstructuredOpts,
) -> Result<StructuredArray> {
    let arr = arr.into();
    if arr.dtype().names().is_none() {
        bail!(Value, "arr must be a structured array");
    }
    let mut fields = Vec::new();
    parts(arr.dtype(), 0, &mut fields)?;
    if fields.is_empty() {
        match opts.dtype {
            None => bail!(Value, "arr has no fields. Unable to guess dtype"),
            Some(_) => bail!(NotImplemented, "arr with no fields is not supported"),
        }
    }
    let dtype = match &opts.dtype {
        Some(dtype) => dtype.clone(),
        None => result_type(fields.iter().map(|part| part.base.clone()))?,
    };
    // Without titles and padding, which can stand in the way of a conversion.
    let arr = arr.view(&dtype_of_parts(&fields, arr.dtype().itemsize(), None)?)?;
    let count = fields.iter().map(|part| part.count).sum::<usize>();
    let plain = matches!(arr, StructuredArray::Array(_) | StructuredArray::Records(_));
    if !opts.copy
        && plain
        && fields.iter().all(|part| part.base.is_equivalent(&dtype))
        && let Some(stride) = common_stride(&fields, dtype.itemsize())
    {
        let out = strided_view(arr.data(), &fields, &dtype, count, stride)?;
        return Ok(match arr {
            StructuredArray::Records(_) => rustynumpy_lib::rec::RecArray::from_ndarray(out).into(),
            _ => out.into(),
        });
    }
    let packed = dtype_of_parts(&fields, 0, Some(&dtype))?;
    arr.astype(&packed, opts.casting, opts.copy)?.view(&DType::subarray(dtype, &[count])?)
}

/// The values in place.
fn strided_view(
    arr: &NdArray,
    fields: &[Part],
    dtype: &DType,
    count: usize,
    stride: isize,
) -> Result<NdArray> {
    if dtype.is_refcounted() {
        bail!(Type, "Cannot change data-type for array of references.");
    }
    // Subarrays without elements have offsets, too.
    let first = fields.iter().map(|part| part.offset).min().unwrap_or(0);
    let mut shape = Dims::from_slice(arr.shape());
    shape.push(count);
    let mut strides = Strides::from_slice(arr.strides());
    strides.push(stride);
    if shape.contains(&0) {
        return create::zeros(&shape, dtype)?.view_layout(0, shape, strides);
    }
    let start = if stride < 0 { (count as isize - 1) * -stride } else { 0 };
    arr.getfield(dtype, first as isize)?.view_layout(start, shape, strides)
}

/// Options of [`unstructured_to_structured_with`].
#[derive(Clone, Debug)]
pub struct UnstructuredToStructuredOpts {
    /// The dtype of the result, which must have as many fields as the last axis is long.
    /// Subarrays and fields of fields count as many fields. By default all fields have the dtype
    /// of the array.
    pub dtype: Option<DType>,
    /// Names of the fields, instead of `dtype`. By default they are `f0`, `f1` and so on.
    pub names: Option<Vec<String>>,
    /// Put the fields where a C compiler puts them. A `dtype` must be aligned already.
    pub align: bool,
    /// Always return new memory.
    pub copy: bool,
    /// Which conversions of the values are allowed.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UnstructuredToStructuredOpts {
    fn default() -> Self {
        UnstructuredToStructuredOpts {
            dtype: None,
            names: None,
            align: false,
            copy: false,
            casting: Casting::Unsafe,
            __more: (),
        }
    }
}

/// The last axis as the fields of a structured array: `unstructured_to_structured(arr)`. The
/// result shares its memory with `arr` if that is contiguous and there is nothing to convert.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_ma::recfunctions::unstructured_to_structured;
/// let a = unstructured_to_structured(&array([[1i64, 2], [3, 4]])?)?;
/// assert_eq!(a.to_string(), "[(1, 2) (3, 4)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unstructured_to_structured(arr: &NdArray) -> Result<NdArray> {
    unstructured_to_structured_with(arr, &UnstructuredToStructuredOpts::default())
}

/// `unstructured_to_structured(arr, dtype, names, align, copy, casting)`
pub fn unstructured_to_structured_with(
    arr: &NdArray,
    opts: &UnstructuredToStructuredOpts,
) -> Result<NdArray> {
    let Some(&n) = arr.shape().last() else {
        bail!(Value, "arr must have at least one dimension");
    };
    if n == 0 {
        bail!(NotImplemented, "last axis with size 0 is not supported");
    }
    let mut fields = Vec::new();
    let dtype = match &opts.dtype {
        None => {
            let names = opts.names.clone();
            let names = names.unwrap_or_else(|| (0..n).map(|i| format!("f{i}")).collect());
            let spec = |name| FieldSpec::new(name, arr.dtype().clone());
            let specs: Vec<FieldSpec> = names.into_iter().map(spec).collect();
            let dtype = DType::from_list(&specs, opts.align)?;
            parts(&dtype, 0, &mut fields)?;
            if fields.is_empty() {
                bail!(Value, "not enough values to unpack (expected 3, got 0)");
            }
            dtype
        }
        Some(_) if opts.names.is_some() => bail!(Value, "don't supply both dtype and names"),
        Some(dtype) => {
            parts(dtype, 0, &mut fields)?;
            if fields.iter().map(|part| part.count).sum::<usize>() != n {
                bail!(
                    Value,
                    "The length of the last dimension of arr must be equal to the number of \
                     fields in dtype"
                );
            }
            if opts.align && !dtype.is_aligned_struct() {
                bail!(Value, "align was True but dtype is not aligned");
            }
            dtype.clone()
        }
    };
    let packed = dtype_of_parts(&fields, 0, Some(arr.dtype()))?;
    let packed = create::ascontiguousarray(arr)?.view_dtype(packed)?;
    let flattened = dtype_of_parts(&fields, dtype.itemsize(), None)?;
    let out = StructuredArray::from(packed).astype(&flattened, opts.casting, opts.copy)?;
    out.data().view_dtype(dtype)?.index(&[Index::Ellipsis, Index::Int(0)])
}

/// Call a function that reduces an axis on the fields of an array:
/// `apply_along_fields(func, arr)`. The function gets the array of
/// [`structured_to_unstructured`] and the axis of the fields, which is -1.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// use rustynumpy_ma::recfunctions::apply_along_fields;
/// let a = fromrecords([(1i64, 2.5), (3, 4.5)])?;
/// let sums = apply_along_fields(|a, axis| a.data().sum(axis), &a)?;
/// assert_eq!(sums.to_vec::<f64>()?, [3.5, 7.5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn apply_along_fields<R>(
    func: impl FnOnce(&StructuredArray, isize) -> Result<R>,
    arr: impl Into<StructuredArray>,
) -> Result<R> {
    func(&structured_to_unstructured(arr)?, -1)
}
