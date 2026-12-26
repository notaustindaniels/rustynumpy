//! `lexsort`.
//!
//! Ported from `PyArray_LexSort` in `multiarray/item_selection.c`.

use super::compare::{Comparator, chars};
use super::lanes::{Scratch, indices, no_memory};
use super::sorter::finish;
use crate::alloc::Allocated;
use crate::dims::{Dims, check_flat_ndim, normalize_axis};
use crate::dtype::user::UserType;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::match_numeric;
use crate::raw::RawArray;
use crate::sort_kernels::lexsort::{self as kernels, ByteOrder};
use crate::sort_kernels::{Datetime64, NoMemory, SortKey};

/// How to sort indices by the elements of a dtype. Those of equal elements keep their
/// order.
enum Method {
    /// Numbers and dates.
    Typed(unsafe fn(*const u8, isize, ByteOrder, &mut [isize]) -> Result<(), NoMemory>),
    Text,
    /// All others. Objects are compared in a private copy of the lane.
    Generic(Comparator, Option<Scratch>),
}

/// One of the keys to sort by.
struct Key<'a> {
    array: &'a RawArray,
    method: Method,
    /// The first element of the current lane.
    lane: *mut u8,
}

impl Key<'_> {
    fn new(array: &RawArray, axis: usize, len: usize) -> Result<Key<'_>> {
        fn typed<T: SortKey>() -> Method {
            Method::Typed(kernels::by_strided_key::<T>)
        }
        let dtype = &array.dtype;
        let method = match dtype.num() {
            TypeNum::Datetime | TypeNum::Timedelta => typed::<Datetime64>(),
            num => match_numeric!(num, T => typed::<T>(), _ => {
                if chars(dtype).is_some() {
                    Method::Text
                } else {
                    let scratch = Scratch::if_needed(array, axis, len)?;
                    Method::Generic(Comparator::for_private_copies(dtype)?, scratch)
                }
            }),
        };
        Ok(Key {
            array,
            method,
            lane: array.data,
        })
    }

    /// Sorts the indices in `perm` by the elements of the current lane.
    ///
    /// # Safety
    /// `perm` must be a permutation of the indices of the lane, which must be readable.
    unsafe fn sort(&mut self, axis: usize, perm: &mut [isize]) -> Result<()> {
        let (lane, stride) = (self.lane, self.array.strides[axis]);
        let (dtype, size) = (&self.array.dtype, self.array.itemsize());
        let order = if dtype.is_swapped() {
            ByteOrder::SwappedAsInNumPy
        } else {
            ByteOrder::Native
        };
        // SAFETY: guaranteed by the caller; the comparisons get pointers to elements.
        unsafe {
            match &mut self.method {
                Method::Typed(sort) => sort(lane, stride, order, perm).map_err(|_| no_memory()),
                Method::Text => {
                    let is_unicode = dtype.num() == TypeNum::Unicode;
                    kernels::by_string(lane, stride, size, is_unicode, order, perm)
                        .map_err(|_| no_memory())
                }
                Method::Generic(cmp, scratch) => {
                    let (data, stride) = match scratch {
                        Some(scratch) => {
                            scratch.load(lane, stride, perm.len())?;
                            (scratch.as_ptr(), size as isize)
                        }
                        None => (lane, stride),
                    };
                    let mut error = None;
                    let result = kernels::by_compare(data, stride, size, perm, |a, b| {
                        Ok(cmp.order(a, b, &mut error))
                    });
                    finish(result, error)
                }
            }
        }
    }
}

/// The indices that sort elements by several keys, the last of which is the most
/// significant (`PyArray_LexSort`).
///
/// All keys must have the same shape, which is also that of the result. Its type is
/// `intp`. Elements that are equal in all keys keep their order.
///
/// # Safety
/// The arrays must be readable. Comparing objects requires the host's interpreter
/// lock.
pub unsafe fn lexsort(keys: &[&RawArray], axis: isize) -> Result<Allocated> {
    let Some(first) = keys.first() else {
        return Err(Error::type_(
            "need sequence of keys with len > 0 in lexsort",
        ));
    };
    if keys.iter().any(|key| key.shape != first.shape) {
        return Err(Error::value("all keys need to be the same shape"));
    }
    let shape = &first.shape;
    let axis = match axis {
        // Accepted for keys without dimensions, too.
        0 | -1 if shape.is_empty() => 0,
        axis => normalize_axis(axis, shape.len())?,
    };
    let is_unordered = |key: &&RawArray| key.dtype.user().is_some_and(UserType::is_unordered);
    if let Some(i) = keys.iter().position(is_unordered) {
        return Err(Error::type_(format!(
            "item {i} type does not have compare function"
        )));
    }
    let out = Allocated::zeros(shape, DType::intp(), Order::C)?;
    if first.size() <= 1 {
        return Ok(out);
    }
    check_flat_ndim(shape.len())?;

    let len = shape[axis] as usize;
    let mut keys = keys
        .iter()
        .map(|key| Key::new(key, axis, len))
        .collect::<Result<Vec<_>>>()?;
    let mut perm = indices(len)?;
    let mut out_lane = out.data;
    let mut position = Dims::from_elem(0, shape.len());
    loop {
        kernels::start(&mut perm);
        for key in &mut keys {
            // SAFETY: the lane is part of the array and has as many elements.
            unsafe { key.sort(axis, &mut perm)? };
        }
        for (i, &index) in perm.iter().enumerate() {
            // SAFETY: the lane is part of the result, which is aligned.
            unsafe {
                *out_lane
                    .offset(i as isize * out.strides[axis])
                    .cast::<isize>() = index
            };
        }

        // Go on with the next lane in C order.
        let mut dim = shape.len();
        loop {
            if dim == 0 {
                return Ok(out);
            }
            dim -= 1;
            if dim == axis {
                continue;
            }
            position[dim] += 1;
            let done = position[dim] == shape[dim];
            let steps = if done { 1 - shape[dim] } else { 1 };
            for key in &mut keys {
                key.lane = key.lane.wrapping_offset(steps * key.array.strides[dim]);
            }
            out_lane = out_lane.wrapping_offset(steps * out.strides[dim]);
            if !done {
                break;
            }
            position[dim] = 0;
        }
    }
}
