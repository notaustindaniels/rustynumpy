//! Making arrays like `numpy.ndarray(shape, dtype, buffer, offset, strides, order)`.

use rustynumpy_core::args::{
    Dims, IntoNewShape, NewShape, SignedArg, Strides, c_strides, checked_nbytes, f_strides,
    with_subarray,
};
use rustynumpy_core::array::overlap::offset_bounds;
use rustynumpy_core::raw::{Buffer, frombuffer};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, NdArray, Order, Result, bail};

/// The shape of a record array. Where it can be inferred, numbers and tuples differ.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RecShape {
    /// One dimension.
    Int(isize),
    Tuple(NewShape),
}

impl RecShape {
    /// The lengths, which may still be negative.
    pub fn lengths(&self) -> NewShape {
        match self {
            RecShape::Int(n) => NewShape::from_slice(&[*n]),
            RecShape::Tuple(shape) => shape.clone(),
        }
    }
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl From<$t> for RecShape {
            fn from(n: $t) -> RecShape {
                RecShape::Int(n.to_isize())
            }
        }
    )*};
}
integers!(i32, i64, isize, usize);
macro_rules! tuples {
    ($([$($generic:tt)*] $t:ty),* $(,)?) => {$(
        impl<$($generic)*> From<$t> for RecShape {
            fn from(shape: $t) -> RecShape {
                RecShape::Tuple(shape.into_new_shape())
            }
        }
    )*};
}
tuples! {
    [] (), [] NewShape, [T: SignedArg] &[T], [T: SignedArg] Vec<T>,
    [T: SignedArg, const N: usize] [T; N], [T: SignedArg, const N: usize] &[T; N],
    [A: SignedArg] (A,), [A: SignedArg, B: SignedArg] (A, B),
    [A: SignedArg, B: SignedArg, C: SignedArg] (A, B, C),
}

/// `_deprecate_shape_0_as_None`
pub(super) fn zero_as_none(shape: Option<RecShape>) -> Result<Option<RecShape>> {
    if shape != Some(RecShape::Int(0)) {
        return Ok(shape);
    }
    warnings::warn(
        Category::Future,
        "Passing `shape=0` to have the shape be inferred is deprecated, and in future will be \
         equivalent to `shape=(0,)`. To infer the shape and suppress this warning, pass \
         `shape=None` instead.",
    )?;
    Ok(None)
}

fn lengths(shape: &[isize]) -> Result<Dims> {
    let lengths: Option<Dims> = shape.iter().map(|&n| usize::try_from(n).ok()).collect();
    match lengths {
        Some(lengths) => Ok(lengths),
        None => bail!(Value, "negative dimensions are not allowed"),
    }
}

/// Do all elements lie inside of `length` bytes, seen from the first element at `offset`? No
/// length means just as many as the elements need (`PyArray_CheckStrides`).
fn strides_fit(
    itemsize: usize,
    length: usize,
    offset: isize,
    shape: &[isize],
    strides: &[isize],
) -> bool {
    let length = match length {
        0 => shape.iter().fold(itemsize as i128, |n, &m| n.saturating_mul(m as i128)),
        n => n as i128,
    };
    let (mut low, mut high) = (0i128, itemsize as i128);
    for (&n, &stride) in shape.iter().zip(strides) {
        if n == 0 {
            (low, high) = (0, 0);
            break;
        }
        let reach = (stride as i128).saturating_mul(n as i128 - 1);
        if reach > 0 {
            high = high.saturating_add(reach);
        } else {
            low = low.saturating_add(reach);
        }
    }
    high <= length - offset as i128 && low >= -(offset as i128)
}

/// The bytes of a buffer as an array.
pub(super) fn bytes_of(buffer: impl Into<Buffer>) -> Result<NdArray> {
    frombuffer(buffer, DType::U8)
}

/// `ndarray(shape, dtype, buffer, offset, strides, order)`. The buffer is one of
/// bytes. New memory is filled with zeros, and `offset` has no effect on it.
pub(super) fn ndarray(
    shape: &[isize],
    dtype: &DType,
    memory: Option<&NdArray>,
    offset: isize,
    strides: Option<&[isize]>,
    order: Order,
) -> Result<NdArray> {
    let Some(memory) = memory else {
        let order = if order == Order::F { Order::F } else { Order::C };
        return NdArray::zeros_order(lengths(shape)?, dtype, order);
    };
    let itemsize = dtype.itemsize();
    let len = memory.size();
    if let Some(strides) = strides {
        if strides.len() != shape.len() {
            bail!(Value, "strides, if given, must be the same length as shape");
        }
        if !strides_fit(itemsize, len, offset, shape, strides) {
            bail!(
                Value,
                "strides is incompatible with shape of requested array and size of buffer"
            );
        }
    }
    if dtype.is_refcounted() {
        // NumPy would take any bytes for the addresses of objects.
        bail!(Value, "cannot create an OBJECT array from memory buffer");
    }

    let mut shape = NewShape::from_slice(shape);
    if shape[..] == [-1] {
        shape[0] = (len as isize).wrapping_sub(offset).checked_div(itemsize as isize).unwrap_or(-1);
    } else if strides.is_none() {
        let needed = shape.iter().fold(itemsize as isize, |n, &m| n.wrapping_mul(m));
        if (len as isize) < offset.wrapping_add(needed) {
            bail!(Type, "buffer is too small for requested array");
        }
    }
    let shape = lengths(&shape)?;
    let strides = match strides {
        Some(strides) => Strides::from_slice(strides),
        None if order == Order::F => f_strides(&shape, itemsize),
        None => c_strides(&shape, itemsize),
    };
    checked_nbytes(&shape, itemsize)?;
    let (low, high) = offset_bounds(itemsize, &shape, &strides);
    let inside = offset.checked_add(low).is_some_and(|n| n >= 0)
        && offset.checked_add(high).is_some_and(|n| n <= len as isize);
    // Where nothing is read, NumPy does not mind an offset outside of the buffer. In all other
    // cases it lets the offset lead to memory before the buffer.
    if low != high && !inside {
        bail!(Type, "buffer is too small for requested array");
    }
    let start = memory.data_ptr().wrapping_offset(offset.clamp(0, len as isize));
    let (base, sub) = dtype.array_parts();
    let shape = with_subarray(&shape, &sub)?;
    let strides = all_strides(dtype, strides);
    // SAFETY: all elements lie inside of the memory, whose bytes are initialised, and any bytes
    // are elements of dtypes without references.
    Ok(unsafe { memory.view_raw(start, base.clone(), shape, strides) })
}

/// The strides together with those of the axes that a subarray dtype adds.
fn all_strides(dtype: &DType, mut strides: Strides) -> Strides {
    let (base, shape) = dtype.array_parts();
    strides.extend_from_slice(&c_strides(&shape, base.itemsize()));
    strides
}
