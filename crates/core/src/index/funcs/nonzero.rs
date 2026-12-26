//! Positions of true elements: `np.nonzero`, `np.flatnonzero` and `np.argwhere`
//! (`PyArray_Nonzero` in `multiarray/item_selection.c`; `numpy/_core/numeric.py`).

use smallvec::SmallVec;

use super::count::{count_nonzero, truth_kernel};
use crate::args::{Dims, Order, Strides};
use crate::array::NdArray;
use crate::bail;
use crate::cast::CastLoop;
use crate::dtype::DType;
use crate::dtype_ops::is_true;
use crate::error::Result;

/// Elements whose truth value is determined together.
const CHUNK: usize = 512;

/// Positions of the elements that are true (not zero): one array for each dimension.
/// `a.i(&nonzero(&a)?)` are the elements themselves.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::index::funcs::nonzero;
/// let a = NdArray::from_shape_vec([2, 2], vec![0, 5, 6, 0])?;
/// let [rows, columns] = &nonzero(&a)?[..] else { panic!("two dimensions") };
/// assert_eq!(rows.to_vec::<i64>()?, [0, 1]);
/// assert_eq!(columns.to_vec::<i64>()?, [1, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nonzero(a: &NdArray) -> Result<Vec<NdArray>> {
    if a.ndim() == 0 {
        let hint = if a.dtype().num().is_bool() {
            " If the context of this error is of the form `arr[nonzero(cond)]`, just use \
             `arr[cond]`."
        } else {
            ""
        };
        bail!(
            Value,
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() \
             instead.{hint}"
        );
    }
    let block = positions(a)?;
    let count = block.shape()[0];
    let item = size_of::<isize>() as isize;
    let axis = |i: usize| {
        let (shape, stride) = (Dims::from_slice(&[count]), a.ndim() as isize * item);
        let strides = Strides::from_slice(&[stride]);
        let data = block.data_ptr().wrapping_offset(if count == 0 { 0 } else { i as isize * item });
        // SAFETY: one column of the block.
        unsafe { block.view_raw(data, DType::INTP, shape, strides) }
    };
    Ok((0..a.ndim()).map(axis).collect())
}

/// Positions of the true elements in the flattened array.
pub fn flatnonzero(a: &NdArray) -> Result<NdArray> {
    Ok(nonzero(&a.ravel()?)?.swap_remove(0))
}

/// Positions of the true elements as an array with one row for each of them.
pub fn argwhere(a: &NdArray) -> Result<NdArray> {
    if a.ndim() > 0 {
        let columns = positions(a)?;
        let (rows, ndim) = (columns.shape()[0], a.ndim());
        let out = NdArray::zeros((ndim, rows), DType::INTP)?.t();
        out.assign(&columns)?;
        return Ok(out);
    }
    // As many rows as there are true elements, but no columns.
    let rows = argwhere(&a.reshape([1])?)?;
    let strides = Strides::from_slice(rows.strides());
    rows.view_layout(0, Dims::from_slice(&[rows.shape()[0], 0]), strides)
}

impl NdArray {
    /// `a.nonzero()`: see [`nonzero`].
    pub fn nonzero(&self) -> Result<Vec<NdArray>> {
        nonzero(self)
    }
}

/// The positions of all true elements as rows of an array.
fn positions(a: &NdArray) -> Result<NdArray> {
    let ndim = a.ndim();
    let count = count_nonzero(a)?;
    let shape = Dims::from_slice(&[count, ndim]);
    // SAFETY: all rows are written below.
    let out = unsafe { NdArray::uninit(shape, DType::INTP, Order::C)? };
    let mut rows = Rows { next: out.data_ptr() as *mut isize, left: count, ndim };
    if a.size() > 0 {
        let truth = Truth::new(a)?;
        let (inner, outer) = (ndim - 1, &a.shape()[..ndim - 1]);
        let (n, stride) = (a.shape()[inner], a.strides()[inner]);
        let mut index: SmallVec<[isize; 4]> = SmallVec::from_elem(0, inner);
        let mut row = a.data_ptr() as *const u8;
        let mut flags = [0; CHUNK];
        'rows: loop {
            // SAFETY: a row of the array, and `rows` counts what there is room for.
            unsafe { truth.collect(row, stride, n, &index, &mut flags, &mut rows)? };
            for axis in (0..inner).rev() {
                let step = a.strides()[axis];
                index[axis] += 1;
                if index[axis] < outer[axis] as isize {
                    row = row.wrapping_offset(step);
                    continue 'rows;
                }
                row = row.wrapping_offset(-step * (index[axis] - 1));
                index[axis] = 0;
            }
            break;
        }
    }
    if rows.left > 0 || rows.next.is_null() {
        bail!(Runtime, "number of non-zero array elements changed during function execution.");
    }
    Ok(out)
}

/// Rows of the result that are still to be written.
struct Rows {
    next: *mut isize,
    left: usize,
    ndim: usize,
}

/// How to find out which elements are true.
enum Truth<'a> {
    /// The elements are flags.
    Flags,
    /// Numbers can be converted to flags.
    Cast(CastLoop),
    /// Everything else is looked at one by one.
    Single(&'a DType),
}

impl Truth<'_> {
    fn new(a: &NdArray) -> Result<Truth<'_>> {
        Ok(match truth_kernel(a.dtype())? {
            _ if a.dtype().num().is_bool() => Truth::Flags,
            Some(cast) => Truth::Cast(cast),
            None => Truth::Single(a.dtype()),
        })
    }

    /// Write the positions of the true ones among `n` elements. `flags` is room to work in.
    #[inline]
    unsafe fn collect(
        &self,
        p: *const u8,
        stride: isize,
        n: usize,
        outer: &[isize],
        flags: &mut [u8; CHUNK],
        rows: &mut Rows,
    ) -> Result<()> {
        let mut start = 0;
        while start < n {
            // SAFETY (all blocks): valid according to the caller.
            let from = p.wrapping_offset(start as isize * stride);
            let count = (n - start).min(CHUNK);
            match self {
                Truth::Flags if stride == 1 => {
                    unsafe { rows.add(from, n - start, start, outer) };
                    return Ok(());
                }
                Truth::Flags => {
                    for (i, flag) in flags[..count].iter_mut().enumerate() {
                        *flag = unsafe { *from.wrapping_offset(i as isize * stride) };
                    }
                }
                Truth::Cast(cast) => unsafe {
                    cast.call(from, stride, flags.as_mut_ptr(), 1, count)?;
                },
                Truth::Single(dtype) => {
                    for (i, flag) in flags[..count].iter_mut().enumerate() {
                        let element = from.wrapping_offset(i as isize * stride);
                        *flag = unsafe { is_true(dtype, element)? } as u8;
                    }
                }
            }
            unsafe { rows.add(flags.as_ptr(), count, start, outer) };
            start += count;
        }
        Ok(())
    }
}

impl Rows {
    /// Add a row for each of `n` flags that is set. The flags belong to the last axis from
    /// position `start` on. Rows for which there is no room are dropped and reported by
    /// setting `next` to null.
    #[inline(always)]
    unsafe fn add(&mut self, flags: *const u8, n: usize, start: usize, outer: &[isize]) {
        let ndim = self.ndim;
        let mut i = 0;
        // SAFETY (all blocks): `left` rows can be written, and there are `n` flags.
        while i < n {
            if n - i >= 8 {
                let word = unsafe { (flags.add(i) as *const u64).read_unaligned() };
                if word == 0 {
                    i += 8;
                    continue;
                }
                if ndim == 1 && self.left >= 8 {
                    // Write a position for every flag, and move on for those that are set.
                    let mut k = 0;
                    for j in 0..8 {
                        unsafe {
                            self.next.add(k).write((start + i + j) as isize);
                            k += (*flags.add(i + j) != 0) as usize;
                        }
                    }
                    self.next = unsafe { self.next.add(k) };
                    self.left -= k;
                    i += 8;
                    continue;
                }
            }
            let flag = unsafe { *flags.add(i) != 0 };
            if self.left > 0 {
                // Without a branch, which nobody could predict: a row that does not count is
                // replaced by the next one.
                unsafe {
                    for (axis, &position) in outer.iter().enumerate() {
                        self.next.add(axis).write(position);
                    }
                    self.next.add(ndim - 1).write((start + i) as isize);
                    self.next = self.next.add(if flag { ndim } else { 0 });
                }
                self.left -= flag as usize;
            } else if flag {
                self.next = std::ptr::null_mut();
                return;
            }
            i += 1;
        }
    }
}
