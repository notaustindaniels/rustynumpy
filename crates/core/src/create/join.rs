//! `concatenate` (`multiarraymodule.c`), `resize` (`_core/fromnumeric.py`) and
//! `fromiter` (`ctors.c`).

use std::borrow::Borrow;

use smallvec::smallvec;

use super::filled::{LikeOpts, zeros_like_with};
use super::nested::IntoArray;
use super::pack::store;
use crate::args::{Axis, Casting, IntoNewShape, Order};
use crate::array::{NdArray, as_type_arg, assign_with, may_overlap, require_cast};
use crate::cast::{self, CastOpts};
use crate::dtype::{DType, IntoDType, can_cast_weak, concatenation_dtype};
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};

/// Options of [`concatenate_with`].
#[derive(Clone, Debug)]
pub struct ConcatenateOpts {
    /// Array to write the result to. Its shape must be right.
    pub out: Option<NdArray>,
    /// Dtype of the result, by default the common one of the arrays. Cannot be
    /// combined with `out`.
    pub dtype: Option<DType>,
    /// Which conversions to the dtype of the result are allowed.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ConcatenateOpts {
    fn default() -> Self {
        ConcatenateOpts { out: None, dtype: None, casting: Casting::SameKind, __more: () }
    }
}

/// Join arrays along an existing axis: `np.concatenate(arrays, axis)`. With
/// `None` as axis all of them are flattened. The shapes may only differ along
/// the axis.
///
/// ```
/// use rustynumpy_core::create::{array, concatenate};
/// let (a, b) = (array([[1i64, 2]])?, array([[3i64, 4], [5, 6]])?);
/// let c = concatenate(&[&a, &b], 0)?;
/// assert_eq!(c.shape(), [3, 2]);
/// assert_eq!(c.to_vec::<i64>()?, [1, 2, 3, 4, 5, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn concatenate<A: Borrow<NdArray>>(arrays: &[A], axis: impl Into<Axis>) -> Result<NdArray> {
    concatenate_with(arrays, axis, &ConcatenateOpts::default())
}

/// `np.concatenate(arrays, axis, out, dtype=dtype, casting=casting)`
pub fn concatenate_with<A: Borrow<NdArray>>(
    arrays: &[A],
    axis: impl Into<Axis>,
    opts: &ConcatenateOpts,
) -> Result<NdArray> {
    let arrays: Vec<Operand> = arrays.iter().map(|a| a.borrow().into()).collect();
    concatenate_operands(&arrays, axis, opts)
}

/// The same as [`concatenate`].
pub fn concat<A: Borrow<NdArray>>(arrays: &[A], axis: impl Into<Axis>) -> Result<NdArray> {
    concatenate(arrays, axis)
}

/// The same as [`concatenate_with`].
pub fn concat_with<A: Borrow<NdArray>>(
    arrays: &[A],
    axis: impl Into<Axis>,
    opts: &ConcatenateOpts,
) -> Result<NdArray> {
    concatenate_with(arrays, axis, opts)
}

/// [`concatenate_with`] for arrays and plain numbers. Numbers are only possible
/// if everything is flattened, and adapt to the dtype of the arrays.
pub fn concatenate_operands(
    arrays: &[Operand],
    axis: impl Into<Axis>,
    opts: &ConcatenateOpts,
) -> Result<NdArray> {
    let axis = axis.into();
    opts.casting.reject_same_value()?;
    if opts.out.is_some() && opts.dtype.is_some() {
        crate::bail!(
            Type,
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided."
        );
    }
    let values = arrays.iter().map(Operand::to_array).collect::<Result<Vec<_>>>()?;
    let Some(first) = values.first() else {
        crate::bail!(Value, "need at least one array to concatenate");
    };
    if axis.is_none() {
        return concatenate_flat(arrays, &values, opts);
    }
    let ndim = first.ndim();
    if ndim == 0 {
        crate::bail!(Value, "zero-dimensional arrays cannot be concatenated");
    }
    let axis = axis.single(ndim)?;
    let mut shape = first.shape().to_vec();
    for (i, a) in values.iter().enumerate().skip(1) {
        if a.ndim() != ndim {
            crate::bail!(
                Value,
                "all the input arrays must have same number of dimensions, but the array at index \
                 0 has {ndim} dimension(s) and the array at index {i} has {} dimension(s)",
                a.ndim()
            );
        }
        for (d, (have, &n)) in shape.iter_mut().zip(a.shape()).enumerate() {
            if d == axis {
                *have = have.saturating_add(n);
            } else if *have != n {
                crate::bail!(
                    Value,
                    "all the input array dimensions except for the concatenation axis must match \
                     exactly, but along dimension {d}, the array at index 0 has size {have} and \
                     the array at index {i} has size {n}"
                );
            }
        }
    }
    let out = match &opts.out {
        Some(out) if out.ndim() != ndim => {
            crate::bail!(Value, "Output array has wrong dimensionality")
        }
        Some(out) if out.shape() != shape => crate::bail!(Value, "Output array is the wrong shape"),
        Some(out) => out.clone(),
        None => {
            let dtype = result_descriptor(arrays, opts)?;
            if shape[axis] > isize::MAX as usize {
                // The sum has overflowed in NumPy.
                crate::bail!(Value, "negative dimensions are not allowed");
            }
            let like: Vec<&NdArray> = values.iter().collect();
            // SAFETY: the arrays fill the result completely.
            unsafe { NdArray::uninit_joined(&shape, &dtype, &like)? }
        }
    };
    let mut start = 0;
    for a in &values {
        let mut part = shape.clone();
        part[axis] = a.shape()[axis];
        let offset = if part[axis] == 0 { 0 } else { start as isize * out.strides()[axis] };
        let window = out.view_layout(offset, part.into(), out.strides().into())?;
        assign_with(&window, a, opts.casting, None)?;
        start += a.shape()[axis];
    }
    Ok(out)
}

/// `PyArray_ConcatenateFlattenedArrays`
fn concatenate_flat(
    arrays: &[Operand],
    values: &[NdArray],
    opts: &ConcatenateOpts,
) -> Result<NdArray> {
    let size = values
        .iter()
        .try_fold(0usize, |n, a| n.checked_add(a.size()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::value("total number of elements too large to concatenate"))?;
    let out = match &opts.out {
        Some(out) if out.ndim() != 1 => crate::bail!(Value, "Output array must be 1D"),
        Some(out) if out.size() != size => crate::bail!(Value, "Output array is the wrong size"),
        Some(out) => out.clone(),
        None => {
            let dtype = result_descriptor(arrays, opts)?;
            // SAFETY: the arrays fill the result completely.
            unsafe { NdArray::uninit(size, &dtype, Order::C)? }
        }
    };
    let mut start = 0;
    for (a, value) in arrays.iter().zip(values) {
        match a {
            // The kind of the number counts, not the dtype it has as an array.
            Operand::Weak(v) if can_cast_weak(v.class(), out.dtype(), opts.casting) => {}
            _ => require_cast(value.dtype(), out.dtype(), opts.casting, value.ndim() == 0)?,
        }
        let a = value;
        let offset = if a.size() == 0 { 0 } else { start as isize * out.strides()[0] };
        let window = out.view_layout(offset, smallvec![a.size()], out.strides().into())?;
        copy_flat(&window, a)?;
        start += a.size();
    }
    Ok(out)
}

/// Copy the elements of `src` in C order to the one-dimensional `dst`, which has
/// the same size (`PyArray_CopyAsFlat`).
fn copy_flat(dst: &NdArray, src: &NdArray) -> Result<()> {
    dst.require_writeable("destination array")?;
    if src.ndim() == 1 {
        return dst.assign(src);
    }
    if src.size() == 0 {
        return Ok(());
    }
    let copied;
    let mut src = src;
    if may_overlap(src, dst) {
        copied = src.copy()?;
        src = &copied;
    }
    let kernel = cast::get_cast(src.dtype(), dst.dtype(), CastOpts::default())?;
    let step = dst.strides()[0];
    let mut target = dst.data_ptr();
    let nest = LoopNest::new(src.shape(), &[(src.data_ptr(), src.strides())], NestOrder::C);
    // SAFETY: the runs add up to the size of both, which do not overlap.
    kernel.checked(|| unsafe {
        nest.run(|p, s, n| {
            kernel.call(p[0], s[0], target, step, n)?;
            target = target.wrapping_offset(n as isize * step);
            Ok(())
        })
    })
}

fn result_descriptor(arrays: &[Operand], opts: &ConcatenateOpts) -> Result<DType> {
    concatenation_dtype(arrays, opts.dtype.as_ref().map(as_type_arg).as_ref())
}

/// The elements in C order, repeated or cut off to fill another shape:
/// `np.resize(a, new_shape)`. Without any element the result is zero.
pub fn resize(a: &NdArray, new_shape: impl IntoNewShape) -> Result<NdArray> {
    let new_shape = new_shape.into_new_shape();
    let mut shape = Vec::with_capacity(new_shape.len());
    for &n in &new_shape {
        let Ok(n) = usize::try_from(n) else {
            crate::bail!(Value, "all elements of `new_shape` must be non-negative");
        };
        shape.push(n);
    }
    if a.size() == 0 || shape.contains(&0) {
        return zeros_like_with(a, &LikeOpts { shape: Some(shape), ..Default::default() });
    }
    let out = NdArray::zeros(&shape, a.dtype().to_native())?;
    let size = out.size();
    let flat = out.view_layout(0, smallvec![size], smallvec![out.itemsize() as isize])?;
    let once = a.size().min(size);
    let window = |start: usize, n: usize| {
        flat.view_layout((start * flat.itemsize()) as isize, smallvec![n], flat.strides().into())
    };
    if once == a.size() {
        copy_flat(&window(0, once)?, a)?;
    } else {
        window(0, once)?.assign(&flat_prefix(a, once)?)?;
    }
    // Every copy doubles what is there.
    let mut done = once;
    while done < size {
        let n = done.min(size - done);
        window(done, n)?.assign(&window(0, n)?)?;
        done += n;
    }
    Ok(out)
}

/// The first `n` elements in C order.
fn flat_prefix(a: &NdArray, n: usize) -> Result<NdArray> {
    let all = if a.is_c_contiguous() { a.clone() } else { a.copy()? };
    all.view_layout(0, smallvec![n], smallvec![all.itemsize() as isize])
}

/// One-dimensional array of the items of an iterator: `np.fromiter(iter, dtype,
/// count)`. A `count` of -1 takes all; otherwise the iterator must have at least
/// `count` items, and no more are taken.
///
/// ```
/// use rustynumpy_core::{DType, create::fromiter};
/// let squares = fromiter((0..5).map(|x| x * x), DType::F64, -1)?;
/// assert_eq!(squares.to_vec::<f64>()?, [0.0, 1.0, 4.0, 9.0, 16.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromiter<T: IntoArray>(
    iter: impl IntoIterator<Item = T>,
    dtype: impl IntoDType,
    count: isize,
) -> Result<NdArray> {
    const CHUNK: usize = 4096;
    let dtype = dtype.into_dtype()?;
    if dtype.is_unsized() {
        crate::bail!(Value, "Must specify length when using variable-size data-type.");
    }
    let wanted = match count {
        -1 => usize::MAX,
        n => n.max(0) as usize,
    };
    let mut iter = iter.into_iter().take(wanted);
    let mut chunks = Vec::new();
    let mut taken = 0;
    loop {
        let items: Vec<T> = iter.by_ref().take(CHUNK).collect();
        let n = items.len();
        if n > 0 || chunks.is_empty() {
            let chunk = NdArray::zeros(n, &dtype)?;
            if n > 0 {
                store(&chunk, &dtype, 1, &T::list(items))?;
            }
            chunks.push(chunk);
        }
        taken += n;
        if n < CHUNK {
            break;
        }
    }
    if count > 0 && taken < count as usize {
        crate::bail!(
            Value,
            "iterator too short: Expected {count} but iterator had only {taken} items."
        );
    }
    if chunks.len() == 1 {
        let all = chunks.remove(0);
        return Ok(if all.size() == 0 { all.with_resized_strides() } else { all });
    }
    let opts = ConcatenateOpts { dtype: Some(chunks[0].dtype().clone()), ..Default::default() };
    concatenate_with(&chunks, 0, &opts)
}
