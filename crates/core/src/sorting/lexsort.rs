//! `np.lexsort` (`PyArray_LexSort` of `multiarray/item_selection.c`).

use std::borrow::Borrow;

use smallvec::SmallVec;

use super::integer;
use super::kernel::{Kernel, Task};
use super::lanes::{Indices, LaneBuffer, Transfer, for_each_lane};
use crate::args::{Axis, Order};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::DType;
use crate::dtype_ops;
use crate::error::Result;

/// Indices that sort by several keys: by the last key first, then by the one before it, and
/// so on, like the columns of a spreadsheet. The sort is stable, and each key is sorted along
/// `axis` (NumPy's default is -1).
///
/// The rows of a two-dimensional array are given one by one.
///
/// Byte-swapped complex numbers and strings are ordered as in NumPy, which reverses all
/// bytes of an element here: the imaginary part comes before the real part, and strings are
/// read backwards.
///
/// ```
/// use rustynumpy_core::{create::array, sorting::lexsort};
/// let first = array(["Galilei", "Hertz", "Hertz"])?;
/// let second = array(["Galileo", "Heinrich", "Gustav"])?;
/// assert_eq!(lexsort(&[second, first], -1)?.to_vec::<i64>()?, [0, 2, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn lexsort<A: Borrow<NdArray>>(keys: &[A], axis: impl Into<Axis>) -> Result<NdArray> {
    let axis = integer(axis.into())?;
    let Some(first) = keys.first().map(Borrow::borrow) else {
        bail!(Type, "need sequence of keys with len > 0 in lexsort");
    };
    for (i, key) in keys.iter().map(Borrow::borrow).enumerate() {
        if key.shape() != first.shape() {
            bail!(Value, "all keys need to be the same shape");
        }
        if dtype_ops::sort_order(key.dtype()).is_none() {
            return Err(dtype_ops::no_compare_item(i));
        }
    }
    if first.ndim() == 0 && matches!(axis, Axis::One(0 | -1)) {
        return NdArray::zeros((), DType::I64);
    }
    let axis = axis.single(first.ndim())?;
    if first.size() <= 1 {
        return NdArray::zeros(first.shape(), DType::I64);
    }

    let n = first.shape()[axis];
    // SAFETY: every lane of the result is written below.
    let out = unsafe { NdArray::uninit_numbers(first.shape(), &DType::I64, Order::C)? };
    let dtypes: SmallVec<[DType; 4]> =
        keys.iter().map(|k| k.borrow().dtype().to_native()).collect();
    let mut sorts: SmallVec<[KeySort; 4]> = SmallVec::with_capacity(keys.len());
    for (key, dtype) in keys.iter().zip(&dtypes) {
        sorts.push(KeySort::new(key.borrow(), dtype, axis)?);
    }
    let indices = Indices::new(&out, axis)?;
    // Lanes come in C order, so the index of their first elements counts up like a clock.
    let mut index: SmallVec<[usize; 4]> = SmallVec::from_elem(0, out.ndim());
    // SAFETY: the pointers are those of lanes of the result, which nobody else knows, and
    // `index` stays inside of the shape.
    unsafe {
        for_each_lane([&out], axis, |[lane]| {
            let idx = indices.start(lane);
            for sort in &sorts {
                sort.apply(&index, idx, n)?;
            }
            indices.finish(lane);
            for ax in (0..index.len()).rev().filter(|&ax| ax != axis) {
                index[ax] += 1;
                if index[ax] < out.shape()[ax] {
                    break;
                }
                index[ax] = 0;
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// One of the keys.
struct KeySort<'a> {
    key: &'a NdArray,
    step: isize,
    kernel: Kernel<'a>,
    /// Memory for a lane that cannot be used where it is.
    buffer: Option<(LaneBuffer, Transfer)>,
}

impl<'a> KeySort<'a> {
    fn new(key: &'a NdArray, native: &'a DType, axis: usize) -> Result<KeySort<'a>> {
        let (n, step, dtype) = (key.shape()[axis], key.strides()[axis], key.dtype());
        // Fields in foreign byte order are the business of the comparison.
        let native = if dtype.is_swapped() { native } else { dtype };
        let direct = !dtype.is_swapped() && key.is_aligned() && step == dtype.itemsize() as isize;
        let buffer = if direct {
            None
        } else {
            // SAFETY: `apply` fills the buffer first.
            let buffer = unsafe { LaneBuffer::new(native, n)? };
            Some((buffer, Transfer::new(dtype, dtype)?))
        };
        Ok(KeySort { key, step, kernel: Kernel::new(native), buffer })
    }

    /// Sort the `n` indices `idx` by the lane that begins at `index`.
    ///
    /// # Safety
    /// `index` must be inside of the array, and `idx` must point to that many indices.
    unsafe fn apply(&self, index: &[usize], idx: *mut i64, n: usize) -> Result<()> {
        let dtype = self.key.dtype();
        let size = dtype.itemsize();
        let mut data = index
            .iter()
            .zip(self.key.strides())
            .fold(self.key.data_ptr(), |p, (&i, &s)| p.wrapping_offset(i as isize * s));
        if let Some((buffer, load)) = &self.buffer {
            let to = buffer.as_ptr();
            // SAFETY: the buffer has room for the lane.
            unsafe {
                load.copy(data, self.step, to, size as isize, n)?;
                if dtype.is_swapped() && size > 0 {
                    let bytes = std::slice::from_raw_parts_mut(to, n * size);
                    bytes.chunks_exact_mut(size).for_each(<[u8]>::reverse);
                }
            }
            data = to;
        }
        // SAFETY: the lane is aligned and contiguous now.
        unsafe { self.kernel.argsort(data, idx, n, Task::Lexsort) }
    }
}
