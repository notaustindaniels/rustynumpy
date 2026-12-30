//! Arrays for tests.

use crate::dims::c_strides;
use crate::dtype::{ByteOrderChange, DType};
use crate::error::{ErrorKind, Result};
use crate::flags::{Casting, Order};
use crate::raw::RawArray;
use crate::{Element, transfer};

pub(crate) fn view<T: Element>(values: &[T], shape: &[isize]) -> RawArray {
    assert_eq!(values.len(), shape.iter().product::<isize>() as usize);
    let data = values.as_ptr().cast_mut().cast();
    RawArray::contiguous(data, shape, DType::of::<T>(), false)
}

pub(crate) fn view_mut<T: Element>(values: &mut [T], shape: &[isize]) -> RawArray {
    assert_eq!(values.len(), shape.iter().product::<isize>() as usize);
    RawArray::contiguous(values.as_mut_ptr().cast(), shape, DType::of::<T>(), true)
}

/// The same memory as elements of another type.
pub(crate) fn with_type(array: &RawArray, dtype: &str) -> RawArray {
    let dtype: DType = dtype.parse().unwrap();
    assert_eq!(dtype.itemsize(), array.itemsize());
    RawArray::contiguous(array.data, &array.shape, dtype, array.is_writeable())
}

/// An array that no kernel can work on directly, and its memory.
pub(crate) struct Awkward(pub RawArray, #[expect(dead_code)] Vec<u8>);

/// Copies an array so that its elements have the other byte order, are not aligned,
/// have gaps between them and are in reverse order in memory.
pub(crate) fn awkward(array: &RawArray) -> Awkward {
    let step = array.itemsize() as isize + 3;
    let mut memory = vec![0u8; array.size() * step as usize + 1];
    let last = (array.size() as isize - 1) * step + 1;
    let data = memory.as_mut_ptr().wrapping_offset(last);
    let strides: Vec<isize> = c_strides(&array.shape, step)
        .iter()
        .map(|stride| -stride)
        .collect();
    let dtype = array.dtype.new_byteorder(ByteOrderChange::Swap);
    let copy = RawArray::new(data, &array.shape, &strides, dtype, true);
    // SAFETY: the memory has room for all elements.
    unsafe { transfer::assign_array(&copy, array, None, Casting::Equiv) }.unwrap();
    Awkward(copy, memory)
}

pub(crate) fn values<T: Element>(array: &RawArray) -> Vec<T> {
    // SAFETY: tests only pass valid arrays.
    let copy = unsafe { transfer::to_new(array, &DType::of::<T>(), Order::C) }.unwrap();
    // SAFETY: the copy is contiguous.
    unsafe { std::slice::from_raw_parts(copy.data.cast(), copy.size()) }.to_vec()
}

pub(crate) fn message<T>(result: Result<T>) -> (ErrorKind, String) {
    let error = result.err().expect("should fail");
    (error.kind(), error.message().to_string())
}

/// Runs a check on an array that kernels can work on and on one where they cannot.
pub(crate) fn both_ways(array: &RawArray, check: impl Fn(&RawArray)) {
    check(array);
    check(&awkward(array).0);
}
