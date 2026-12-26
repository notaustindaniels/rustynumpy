//! Arrays, indices and comparisons for tests.

use super::{Index, IndexItem, Subscript, get};
use crate::alloc::Allocated;
use crate::dtype::DType;
use crate::element::Element;
use crate::error::Result;
use crate::flags::Order;
use crate::raw::RawArray;
pub(super) use crate::select::testing::{awkward, both_ways, message, values, view, view_mut};

/// `np.arange(n).reshape(shape)`
pub(super) fn arange(shape: &[isize]) -> Allocated {
    let array = Allocated::uninit(shape, DType::of::<i64>(), Order::C).unwrap();
    for i in 0..array.size() {
        // SAFETY: a new contiguous array.
        unsafe { array.data.cast::<i64>().add(i).write(i as i64) };
    }
    array
}

/// `np.zeros(shape, int)`
pub(super) fn zeros(shape: &[isize]) -> Allocated {
    Allocated::zeros(shape, DType::of::<i64>(), Order::C).unwrap()
}

/// The same memory as a read-only array.
pub(super) fn read_only(array: &RawArray) -> RawArray {
    let dtype = array.dtype.clone();
    RawArray::new(array.data, &array.shape, &array.strides, dtype, false)
}

/// An index array.
pub(super) fn array<T: Element>(values: &'static [T], shape: &[isize]) -> IndexItem {
    IndexItem::Array(view(values, shape))
}

pub(super) fn slice(
    start: impl Into<Option<isize>>,
    stop: impl Into<Option<isize>>,
    step: impl Into<Option<isize>>,
) -> IndexItem {
    IndexItem::Slice {
        start: start.into(),
        stop: stop.into(),
        step: step.into(),
    }
}

/// `:`
pub(super) fn all() -> IndexItem {
    slice(None, None, None)
}

/// `array[items]`
pub(super) fn subscript(array: &RawArray, items: Vec<IndexItem>) -> Result<Subscript> {
    // SAFETY: tests pass valid arrays.
    unsafe { get(array, Index::new(&array.shape, items)?) }
}

/// Compares an array of numbers with what NumPy returns.
#[track_caller]
pub(super) fn assert_array(
    array: &RawArray,
    shape: &[isize],
    strides: &[isize],
    expected: impl IntoIterator<Item = i64>,
) {
    assert_eq!(
        (&array.shape[..], &array.strides[..]),
        (shape, strides),
        "shape and strides"
    );
    assert_eq!(values::<i64>(array), Vec::from_iter(expected));
}
