//! Fields and elements in another layout.

use super::*;
use crate::args::{IntoView, Item, Operand, Strings, options::options};
use crate::dtype::dtype_of_fields;
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, IntoDType, Slice, calls};
use rustynumpy_core::{self as engine, Error, ErrorKind};

options! {
    /// Options of [`repack_fields`]. `()` stands for the defaults, and a `bool` for `align`.
    RepackFields from value(align: bool) {
        /// `align=`: whether to place the fields as a C compiler does.
        align: flag;
        /// `recurse=`: whether to do the same inside of the fields.
        recurse: flag;
    }
}

/// What [`repack_fields`] accepts: arrays and dtypes.
///
/// This trait cannot be implemented by other crates.
pub trait Repack<'a> {
    /// What it becomes.
    type Output;

    #[doc(hidden)]
    fn repack(self, options: &RepackFields) -> engine::Result<Self::Output>;
}

impl<'a, A: IntoView<'a>> Repack<'a> for A {
    type Output = ArrayView<'a>;

    fn repack(self, options: &RepackFields) -> engine::Result<ArrayView<'a>> {
        let array = self.into_view();
        let dtype = (&array.dtype()).repack(options)?;
        match dtype == array.dtype() && dtype.itemsize() == array.itemsize() {
            true => Ok(array),
            false => Ok(array.astype(dtype)?.into()),
        }
    }
}

impl Repack<'static> for &DType {
    type Output = DType;

    fn repack(self, options: &RepackFields) -> engine::Result<DType> {
        if !is_structured(self) {
            return Ok(self.clone());
        }
        let mut fields = self.fields();
        if options.recurse {
            for field in &mut fields {
                field.dtype = (&field.dtype).repack(options)?;
            }
        }
        dtype_of_fields(fields, options.align)
    }
}

impl Repack<'static> for DType {
    type Output = DType;

    fn repack(self, options: &RepackFields) -> engine::Result<DType> {
        (&self).repack(options)
    }
}

/// `np.lib.recfunctions.repack_fields(a, align, recurse)`: the array or dtype without gaps between
/// the fields.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::ones(3, "u1,i8,f8")?;
/// // This still has the memory of all fields.
/// let some = a.fields(["f0", "f2"])?;
/// assert_eq!(some.itemsize(), 17);
/// assert_eq!(rfn::repack_fields(&some, ())?.itemsize(), 9);
/// assert_eq!(rfn::repack_fields(some.dtype(), true)?.itemsize(), 16);
/// # Ok::<(), np::Error>(())
/// ```
#[track_caller]
pub fn repack_fields<'a, A: Repack<'a>>(
    a: A,
    options: impl Into<RepackFields>,
) -> Result<A::Output> {
    Ok(a.repack(&options.into())?)
}

/// The number of elements in a sub-array.
fn count_of(dtype: &DType) -> usize {
    dtype.subdtype().map_or(1, |(base, shape)| {
        shape.iter().product::<usize>() * count_of(&base)
    })
}

/// `_get_fields_and_offsets`: dtype, number of elements and offset of the innermost fields.
fn innermost(dtype: &DType, offset: usize) -> Vec<(DType, usize, usize)> {
    let mut found = Vec::new();
    for field in dtype.fields() {
        let count = count_of(&field.dtype);
        let mut base = field.dtype;
        while let Some((inner, _)) = base.subdtype() {
            base = inner;
        }
        let offset = offset + field.offset;
        if !is_structured(&base) {
            found.push((base, count, offset));
            continue;
        }
        for i in 0..count {
            found.extend(innermost(&base, offset + i * base.itemsize()));
        }
    }
    found
}

/// `[..., start:stop]`
fn last_axis<'i>(start: usize, stop: usize) -> [Item<'i>; 2] {
    [Item::Ellipsis, Item::Slice(Slice::new(start, stop, ()))]
}

/// `_common_stride`: the distance between the elements in bytes, if it is always the same.
fn common_stride(fields: &[(DType, usize, usize)], itemsize: usize) -> Option<isize> {
    let mut offsets = Vec::new();
    for &(_, count, offset) in fields {
        offsets.extend((0..count).map(|i| (offset + i * itemsize) as isize));
    }
    let Some(stride) = offsets.windows(2).map(|pair| pair[1] - pair[0]).next() else {
        return Some(itemsize as isize);
    };
    // The elements of a sub-array always go forwards.
    let is_common = offsets.windows(2).all(|pair| pair[1] - pair[0] == stride);
    (is_common && stride != 0).then_some(stride)
}

/// `np.lib.recfunctions.structured_to_unstructured(arr, dtype)`: the fields become an
/// additional axis at the end.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let points = np::rec::array([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], "f8,f8,f8")?;
/// let matrix = rfn::structured_to_unstructured(&points, ())?;
/// assert_eq!(matrix, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
/// assert_eq!(matrix.mean(-1)?, [2.0, 5.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Without a dtype the result has the one that fits to all fields. Fields that are arrays or have
/// fields themselves become several elements. If all have the same dtype and distance, the result
/// shares the memory of the array.
///
/// # Errors
/// If the array has no fields, or these cannot be converted.
#[track_caller]
pub fn structured_to_unstructured<'a>(
    arr: impl IntoView<'a>,
    dtype: impl IntoDType,
) -> Result<ArrayView<'a>> {
    Ok(to_unstructured(&arr.into_view(), dtype.into_dtype()?)?)
}

fn to_unstructured<'a>(
    array: &ArrayView<'a>,
    dtype: Option<DType>,
) -> engine::Result<ArrayView<'a>> {
    let fields = innermost(&structured_dtype(array)?, 0);
    let dtype = match dtype {
        _ if fields.is_empty() => {
            return Err(match dtype {
                None => Error::value("arr has no fields. Unable to guess dtype"),
                Some(_) => Error::new(
                    ErrorKind::NotImplemented,
                    "arr with no fields is not supported",
                ),
            });
        }
        Some(dtype) => dtype,
        None => {
            let samples = fields
                .iter()
                .map(|(dtype, ..)| Ok(Operand::Owned(Array::zeroed(&[1], dtype)?.into())))
                .collect::<engine::Result<Vec<_>>>()?;
            calls::result_type(&samples)?
        }
    };
    if fields.iter().all(|(from, ..)| *from == dtype)
        && let Some(view) = in_steps(array, &fields, &dtype)?
    {
        return Ok(view);
    }

    let total: usize = fields.iter().map(|&(_, count, _)| count).sum();
    let mut shape = crate::dims_of(array.shape());
    shape.push(total as isize);
    let mut result = Array::zeroed(&shape, &dtype)?;
    let mut start = 0;
    for part in parts(array)? {
        let stop = start + part.shape()[array.ndim()];
        let mut elements = result.elements_mut()?;
        elements
            .slice_mut(crate::Index::new(last_axis(start, stop)))?
            .assign(&part)?;
        start = stop;
    }
    Ok(result.into())
}

/// The elements of all fields as a view of the same memory, if they are at equal distances which
/// are multiples of their size.
fn in_steps<'a>(
    array: &ArrayView<'a>,
    fields: &[(DType, usize, usize)],
    dtype: &DType,
) -> engine::Result<Option<ArrayView<'a>>> {
    let size = dtype.itemsize();
    let Some(stride) = common_stride(fields, size) else {
        return Ok(None);
    };
    let first = fields[0].2;
    if size == 0
        || !array.itemsize().is_multiple_of(size)
        || !first.is_multiple_of(size)
        || stride.unsigned_abs() % size != 0
    {
        return Ok(None);
    }
    let count: usize = fields.iter().map(|&(_, count, _)| count).sum();
    let axis = [Item::Ellipsis, Item::NewAxis];
    let elements = array.get(crate::Index::new(axis))?.view_as(dtype)?;
    let (first, step) = ((first / size) as isize, stride / size as isize);
    let stop = first + step * count as isize;
    // A negative index would count from the end.
    let stop = (stop >= 0).then_some(stop);
    let slice = Item::Slice(Slice::new(first, stop, step));
    Ok(Some(
        elements.get(crate::Index::new([Item::Ellipsis, slice]))?,
    ))
}

/// The innermost fields, each with one more axis than the array.
fn parts<'a>(array: &ArrayView<'a>) -> engine::Result<Vec<ArrayView<'a>>> {
    fn collect<'a>(
        array: ArrayView<'a>,
        ndim: usize,
        found: &mut Vec<ArrayView<'a>>,
    ) -> engine::Result<()> {
        // All axes that come from sub-arrays become one.
        let mut shape = crate::dims_of(&array.shape()[..ndim]);
        shape.push(array.shape()[ndim..].iter().product::<usize>() as isize);
        let array = array.reshaped(&shape)?;
        if !is_structured(&array.dtype()) {
            found.push(array);
            return Ok(());
        }
        for i in 0..array.shape()[ndim] {
            let index = [Item::Ellipsis, Item::Integer(i as isize)];
            let element = array.get(crate::Index::new(index))?;
            for field in element.dtype().fields() {
                collect(element.field(&field.name)?, ndim, found)?;
            }
        }
        Ok(())
    }
    let mut found = Vec::new();
    collect(array.clone(), array.ndim(), &mut found)?;
    Ok(found)
}

options! {
    /// Options of [`unstructured_to_structured`]. The dtype can also be given directly.
    UnstructuredToStructured from dtype {
        /// `dtype=`: the dtype of the result.
        dtype: dtype;
        /// `names=`: the names of the fields, if there is no `dtype`.
        names: some_into(Strings);
        /// `align=`: whether to place the fields as a C compiler does.
        align: flag;
    }
}

/// `np.lib.recfunctions.unstructured_to_structured(arr, dtype, names, ...)`: the last axis becomes
/// the fields.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let points = rfn::unstructured_to_structured([[1, 2], [3, 4]], [("x", "f8"), ("n", "i4")])?;
/// assert_eq!(points.field("x")?, [1.0, 3.0]);
/// let options = rfn::UnstructuredToStructured::new().names("x,y");
/// let points = rfn::unstructured_to_structured([[1, 2], [3, 4]], options)?;
/// assert_eq!(points.field("y")?, [2, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the length of the last axis is not the number of elements in all fields.
#[track_caller]
pub fn unstructured_to_structured(
    arr: impl ArrayLike,
    options: impl Into<UnstructuredToStructured>,
) -> Result<Array> {
    Ok(to_structured(&arr.asarray(), &options.into())?)
}

fn to_structured(
    array: &ArrayView<'_>,
    options: &UnstructuredToStructured,
) -> engine::Result<Array> {
    let Some((&len, outer)) = array.shape().split_last() else {
        return Err(Error::value("arr must have at least one dimension"));
    };
    if len == 0 {
        return Err(Error::new(
            ErrorKind::NotImplemented,
            "last axis with size 0 is not supported",
        ));
    }
    let dtype = match (options.dtype.get()?, &options.names) {
        (Some(_), Some(_)) => return Err(Error::value("don't supply both dtype and names")),
        (Some(dtype), None) => {
            let fields = innermost(dtype, 0);
            if len != fields.iter().map(|&(_, count, _)| count).sum::<usize>() {
                return Err(Error::value(
                    "The length of the last dimension of arr must be equal to the number of fields \
                     in dtype",
                ));
            }
            if options.align && !dtype.is_aligned_struct() {
                return Err(Error::value("align was True but dtype is not aligned"));
            }
            dtype.clone()
        }
        (None, names) => {
            let names = match names {
                Some(names) => names.split_commas(),
                None => (0..len).map(|i| format!("f{i}")).collect(),
            };
            if names.len() != len {
                return Err(Error::value(
                    "The length of the last dimension of arr must be equal to the number of names",
                ));
            }
            let fields = names.into_iter().map(|name| named(name, array.dtype()));
            dtype_of_fields(fields, options.align)?
        }
    };
    let mut result = Array::zeroed(&crate::dims_of(outer), &dtype)?;
    let used = set_parts(&mut result.elements_mut()?, outer.len(), array, 0)?;
    debug_assert_eq!(used, len);
    Ok(result)
}

/// Writes elements of the last axis, from `start` on, to the innermost fields. Returns the end.
fn set_parts(
    target: &mut ArrayViewMut<'_>,
    ndim: usize,
    values: &ArrayView<'_>,
    mut start: usize,
) -> engine::Result<usize> {
    let inner = crate::dims_of(&target.shape()[ndim..]);
    let count = inner.iter().product::<isize>() as usize;
    if !is_structured(&target.dtype()) {
        let stop = start + count;
        let part = values.get(crate::Index::new(last_axis(start, stop)))?;
        let shape = crate::dims_of(target.shape());
        target.assign(part.reshaped(&shape)?)?;
        return Ok(stop);
    }
    for i in 0..count {
        let mut position = vec![Item::Ellipsis];
        let mut rest = i as isize;
        let mut indices = Vec::new();
        for &dim in inner.iter().rev() {
            indices.push(Item::Integer(rest % dim));
            rest /= dim;
        }
        position.extend(indices.into_iter().rev());
        let mut element = target.slice_mut(crate::Index(position))?;
        for field in element.dtype().fields() {
            start = set_parts(&mut element.field_mut(&field.name)?, ndim, values, start)?;
        }
    }
    Ok(start)
}

/// `np.lib.recfunctions.apply_along_fields(func, arr)`: calls a function for reductions like
/// `np::mean` with the fields as the last axis. It gets the array and the number of this axis.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let b = np::rec::array([(1, 2, 5.0), (4, 5, 7.5)], "i4,f4,f8")?;
/// let means = rfn::apply_along_fields(|values, axis| values.mean(axis), &b)?;
/// assert_eq!(means, [2.6666666666666665, 5.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no fields, or the function fails.
#[track_caller]
pub fn apply_along_fields(
    func: impl FnOnce(&ArrayView<'_>, isize) -> Result<Array>,
    arr: impl ArrayLike,
) -> Result<Array> {
    func(&to_unstructured(&arr.asarray(), None)?, -1)
}
