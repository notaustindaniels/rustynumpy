//! Locating elements that are true (`PyArray_Nonzero` in `item_selection.c`,
//! `_nonzero_indices` in `mapping.c`). Testing and counting them is the job of
//! [`NonzeroTest`] and [`count_nonzero`].

use super::indices::{INTP, Line};
use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::raw::RawArray;
use crate::select::{NonzeroTest, count_nonzero};
use smallvec::SmallVec;
use std::ops::BitAnd;

/// Decides whether an element is true. The search is compiled once per
/// implementation, because calling a function for each element is slow.
trait Truth {
    /// # Safety
    /// `item` must be a valid element.
    unsafe fn test(&self, item: *const u8) -> Result<bool>;

    /// Whether [`BLOCK`] elements without gaps are all false. This may also return
    /// `false` if finding out takes longer than testing each element.
    ///
    /// # Safety
    /// The elements must be valid.
    #[inline(always)]
    unsafe fn none(&self, _items: *const u8) -> bool {
        false
    }
}

/// Number of elements that are looked at together.
const BLOCK: usize = 8;

/// Numbers are true if one of the bits of `mask` is set, which are all except for
/// the signs of floats.
struct Bits<T> {
    mask: T,
    /// The same for eight bytes full of elements or, if these are larger, for each
    /// half of one.
    word: u64,
}

impl<T: Copy + BitAnd<Output = T> + PartialEq + From<bool>> Truth for Bits<T> {
    #[inline(always)]
    unsafe fn test(&self, item: *const u8) -> Result<bool> {
        // SAFETY: elements are as large as `T`.
        Ok(unsafe { item.cast::<T>().read_unaligned() } & self.mask != T::from(false))
    }

    #[inline(always)]
    unsafe fn none(&self, items: *const u8) -> bool {
        // SAFETY: eight elements have as many words as one has bytes.
        let word = |i: usize| unsafe { items.cast::<u64>().add(i).read_unaligned() };
        (0..size_of::<T>()).fold(0, |bits, i| bits | word(i)) & self.word == 0
    }
}

/// Strings of this many bytes are true if any of them is not zero.
struct Text(usize);

impl Truth for Text {
    #[inline(always)]
    unsafe fn test(&self, item: *const u8) -> Result<bool> {
        // SAFETY: an element has this many bytes.
        let bytes = unsafe { std::slice::from_raw_parts(item, self.0) };
        Ok(bytes.iter().any(|&byte| byte != 0))
    }
}

impl Truth for NonzeroTest {
    #[inline]
    unsafe fn test(&self, item: *const u8) -> Result<bool> {
        // SAFETY: forwarded.
        unsafe { NonzeroTest::test(self, item) }
    }
}

/// The bits of a numeric element that decide whether it is true, in the element's
/// own byte order and repeated until they fill a number. `None` for other types.
fn deciding_bits(dtype: &DType) -> Option<u128> {
    let num = dtype.num();
    let size = dtype.itemsize();
    if !(num.is_numeric() || num.is_datetime()) || !matches!(size, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    if num == TypeNum::LongDouble && size > 8 {
        // The two halves need different masks. In particular the x87
        // sign is bit 79 and only the first ten bytes carry a value.
        // Use the same typed test as count_nonzero, also for swapped data.
        return None;
    }
    let mut mask = [0xffu8; 16];
    if num.is_inexact() {
        // Clear the sign bit of each part, wherever its byte is.
        let part = if num.is_complex() { size / 2 } else { size };
        let sign_at_end = cfg!(target_endian = "little") != dtype.is_swapped();
        for part in mask.chunks_exact_mut(part) {
            let sign = if sign_at_end { part.len() - 1 } else { 0 };
            part[sign] = 0x7f;
        }
    }
    Some(u128::from_ne_bytes(mask))
}

/// Runs `$body` with `$truth` bound to the fastest [`Truth`] for a dtype.
macro_rules! with_truth {
    ($dtype:expr, $truth:ident => $body:expr) => {{
        let dtype: &DType = $dtype;
        match (deciding_bits(dtype), dtype.itemsize()) {
            (Some(mask), 1) => {
                let $truth = Bits {
                    mask: mask as u8,
                    word: mask as u64,
                };
                $body
            }
            (Some(mask), 2) => {
                let $truth = Bits {
                    mask: mask as u16,
                    word: mask as u64,
                };
                $body
            }
            (Some(mask), 4) => {
                let $truth = Bits {
                    mask: mask as u32,
                    word: mask as u64,
                };
                $body
            }
            (Some(mask), 8) => {
                let $truth = Bits {
                    mask: mask as u64,
                    word: mask as u64,
                };
                $body
            }
            (Some(mask), 16) => {
                let $truth = Bits {
                    mask,
                    word: mask as u64,
                };
                $body
            }
            (_, size) if matches!(dtype.num(), TypeNum::String | TypeNum::Unicode) => {
                let $truth = Text(size);
                $body
            }
            _ => {
                let $truth = NonzeroTest::new(dtype)?;
                $body
            }
        }
    }};
}

/// Strides as `nditer` looks at them, 0 along axes of length 1.
pub(super) fn walk_strides(array: &RawArray) -> Dims {
    array
        .shape
        .iter()
        .zip(&array.strides)
        .map(|(&len, &stride)| if len == 1 { 0 } else { stride })
        .collect()
}

/// The indices of all elements that count as true, in C order, as an integer
/// array of shape `(count, ndim)`. NumPy returns its columns as a tuple of
/// arrays; [`nonzero_column`] describes one of them.
///
/// # Safety
/// `array` must be readable. Arrays holding objects require the host's
/// interpreter lock.
pub unsafe fn nonzero(array: &RawArray) -> Result<Allocated> {
    if array.ndim() == 0 {
        return Err(Error::value(if array.dtype.num().is_bool() {
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead. \
             If the context of this error is of the form `arr[nonzero(cond)]`, just use `arr[cond]`."
        } else {
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead."
        }));
    }
    // SAFETY: forwarded.
    let count = unsafe { count_nonzero(array)? };
    let ndim = array.ndim();
    let out = Allocated::uninit(&[count as isize, ndim as isize], DType::intp(), Order::C)?;
    let columns: SmallVec<[*mut isize; 4]> = (0..ndim)
        .map(|axis| {
            out.data
                .cast::<isize>()
                .wrapping_add(if count == 0 { 0 } else { axis })
        })
        .collect();
    // SAFETY: each column has room for `count` indices.
    let found = unsafe {
        with_truth!(&array.dtype, truth => locate(array, &truth, &columns, ndim, count)?)
    };
    if found != count {
        return Err(changed_while_counting());
    }
    Ok(out)
}

/// Someone else has changed elements between counting and looking for those that are not zero.
#[cold]
pub(super) fn changed_while_counting() -> Error {
    Error::runtime("number of non-zero array elements changed during function execution.")
}

/// The indices along `axis` in the result of [`nonzero`].
pub fn nonzero_column(indices: &RawArray, axis: usize) -> RawArray {
    let count = indices.shape[0];
    // NumPy leaves the pointer of empty columns alone.
    let offset = if count == 0 { 0 } else { axis as isize * INTP };
    let stride = indices.shape[1] * INTP;
    RawArray::new(
        indices.data.wrapping_offset(offset),
        &[count],
        &[stride],
        indices.dtype.clone(),
        true,
    )
}

/// Like [`nonzero`] for a boolean array, but with a separate array for each axis
/// (`_nonzero_indices`), which index arrays are made of.
///
/// # Safety
/// `mask` must be a readable array of booleans with at least one dimension.
pub(super) unsafe fn nonzero_arrays(mask: &RawArray) -> Result<SmallVec<[Allocated; 1]>> {
    // SAFETY: forwarded.
    let count = unsafe { count_nonzero(mask)? };
    let arrays = (0..mask.ndim())
        .map(|_| Allocated::uninit(&[count as isize], DType::intp(), Order::C))
        .collect::<Result<SmallVec<[Allocated; 1]>>>()?;
    let columns: SmallVec<[*mut isize; 4]> = arrays.iter().map(|array| array.data.cast()).collect();
    // SAFETY: each array has room for `count` indices.
    unsafe {
        let truth = Bits {
            mask: u8::MAX,
            word: u64::MAX,
        };
        locate(mask, &truth, &columns, 1, count)?;
    }
    Ok(arrays)
}

/// Writes the indices of true elements into one column per axis and returns how
/// many there are. Stops after finding more than `count`, of which only `count`
/// are written.
///
/// # Safety
/// `array` must be readable and suit `truth`. The columns must have room for
/// `count` items at intervals of `step` items.
unsafe fn locate(
    array: &RawArray,
    truth: &impl Truth,
    columns: &[*mut isize],
    step: usize,
    count: usize,
) -> Result<usize> {
    let ndim = array.ndim();
    let (len, stride) = (array.shape[ndim - 1], array.strides[ndim - 1]);
    let outer = &array.shape[..ndim - 1];
    // NumPy asks objects a second time, except those of 1-d arrays without any
    // that are true.
    if array.shape.contains(&0) || count == 0 && (ndim == 1 || !array.dtype.has_refs()) {
        return Ok(0);
    }
    let last = columns[ndim - 1];
    // Looking for blocks without any true elements takes time if there are few.
    let sparse = count < array.size() / 32 && stride == array.itemsize() as isize;
    let mut found = 0;
    let mut index = Dims::from_elem(0, outer.len());
    let mut row = array.data;
    loop {
        // SAFETY: `row` is a row of the array; `found` never exceeds `count` here.
        let here = unsafe {
            let items = Line { data: row, stride };
            let out = Line {
                data: last.wrapping_add(found * step).cast(),
                stride: step as isize * INTP,
            };
            locate_in_row(truth, items, len as usize, out, count - found, sparse)?
        };
        for (axis, &i) in index.iter().enumerate() {
            for k in found..(found + here).min(count) {
                // SAFETY: within the column.
                unsafe { columns[axis].add(k * step).write(i) };
            }
        }
        found += here;
        if found > count {
            return Ok(found);
        }
        // Next row, in C order.
        let mut axis = outer.len();
        loop {
            if axis == 0 {
                return Ok(found);
            }
            axis -= 1;
            index[axis] += 1;
            row = row.wrapping_offset(array.strides[axis]);
            if index[axis] < outer[axis] {
                break;
            }
            index[axis] = 0;
            let back = array.strides[axis].wrapping_mul(outer[axis]);
            row = row.wrapping_offset(back.wrapping_neg());
        }
    }
}

/// Writes the positions of true elements of a run and returns how many there
/// are, stopping at the first one beyond `room`, which is not written. `sparse`
/// tells to look for blocks without any, which needs elements without gaps.
///
/// # Safety
/// The run must be readable and `out` have room for `room` integers.
#[inline]
unsafe fn locate_in_row(
    truth: &impl Truth,
    items: Line,
    n: usize,
    out: Line,
    room: usize,
    sparse: bool,
) -> Result<usize> {
    let mut found = 0;
    let mut i = 0;
    let item = |i: usize| items.item(i as isize);
    // SAFETY: there is room for the position if `found < room`.
    let write = |found: usize, i: usize| unsafe {
        out.item(found as isize).cast::<isize>().write(i as isize);
    };
    // SAFETY: only called if there are `BLOCK` more elements.
    let skips = |i: usize| unsafe { sparse && truth.none(item(i)) };
    // As long as a whole block fits, positions are written without branching on
    // the element, because mispredicted branches would dominate.
    while i + BLOCK <= n && found + BLOCK <= room {
        if skips(i) {
            i += BLOCK;
            continue;
        }
        for _ in 0..BLOCK {
            // There is room for as many positions as the block has elements.
            write(found, i);
            // SAFETY: within the run.
            found += unsafe { truth.test(item(i))? } as usize;
            i += 1;
        }
    }
    while i < n {
        if i + BLOCK <= n && skips(i) {
            i += BLOCK;
            continue;
        }
        // SAFETY: within the run.
        if unsafe { truth.test(item(i))? } {
            if found == room {
                return Ok(found + 1);
            }
            write(found, i);
            found += 1;
        }
        i += 1;
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Element;
    use crate::dtype::ByteOrderChange;
    use crate::math::{c64, c128, f16};

    fn array<T: Element>(data: &[T], shape: &[isize]) -> RawArray {
        RawArray::contiguous(data.as_ptr() as *mut u8, shape, DType::of::<T>(), false)
    }

    fn columns(array: &RawArray) -> Vec<Vec<isize>> {
        // SAFETY: the tests pass valid arrays.
        let out = unsafe { nonzero(array) }.unwrap();
        (0..array.ndim())
            .map(|axis| {
                let column = nonzero_column(&out, axis);
                (0..column.shape[0])
                    .map(|i| unsafe { *column.data.offset(i * column.strides[0]).cast::<isize>() })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn numbers_of_every_width() {
        fn check<T: Element>(zero: T, one: T) {
            for n in [0usize, 1, 3, 31, 33, 100] {
                let data: Vec<T> = (0..n)
                    .map(|i| if i % 3 == 1 { one } else { zero })
                    .collect();
                let expected: Vec<isize> = (1..n as isize).step_by(3).collect();
                let array = array(&data, &[n as isize]);
                assert_eq!(columns(&array), [expected]);
            }
        }
        check(false, true);
        check(0i8, -128);
        check(0u16, 256);
        check(0i32, i32::MIN);
        check(0i64, i64::MIN);
        check(-0f32, 1e-45);
        check(-0f64, f64::NAN);
        check(f16::from_bits(0x8000), f16::from_bits(1));
        check(c64::new(-0.0, 0.0), c64::new(0.0, f32::NAN));
        check(c128::new(0.0, -0.0), c128::new(5e-324, 0.0));
    }

    #[test]
    fn long_double_indices_ignore_the_sign_of_zero() {
        use crate::math::{Float, LongDouble};
        let data = [
            -0.0,
            0.0,
            f64::NAN,
            1.0,
            f64::INFINITY,
            -0.0,
            0.0,
            -1.0,
            0.0,
        ]
        .map(LongDouble::from_f64);
        let a = RawArray::contiguous(
            data.as_ptr() as *mut u8,
            &[9],
            DType::builtin(TypeNum::LongDouble),
            false,
        );
        assert_eq!(columns(&a), [[2, 3, 4, 7]]);
    }

    #[test]
    fn booleans_may_hold_any_byte() {
        let data = [0u8, 2, 0, 255, 1, 0];
        let mask = RawArray::contiguous(data.as_ptr() as *mut u8, &[6], DType::boolean(), false);
        assert_eq!(columns(&mask), [[1, 3, 4]]);
    }

    #[test]
    fn swapped_signed_zeros() {
        let data = [(-0f64).to_bits().swap_bytes(), 0x80, 0, 1];
        let dtype = DType::of::<f64>().new_byteorder(ByteOrderChange::Swap);
        let a = RawArray::contiguous(data.as_ptr() as *mut u8, &[4], dtype, false);
        // 0x80 swapped is the sign bit alone.
        assert_eq!(columns(&a), [[3]]);
    }

    #[test]
    fn several_dimensions() {
        let data = [0, 1, 0, 0, 5, 6i32];
        assert_eq!(columns(&array(&data, &[2, 3])), [[0, 1, 1], [1, 1, 2]]);
        // np.array([[0, 1, 0], [0, 5, 6]]).T.nonzero()
        assert_eq!(
            columns(&array(&data, &[2, 3]).reversed()),
            [[1, 1, 2], [0, 1, 1]]
        );
        let zeros = [0f32; 4];
        assert_eq!(columns(&array(&zeros, &[2, 2])), [[0isize; 0]; 2]);
        assert_eq!(columns(&array(&zeros, &[2, 0])), [[0isize; 0]; 2]);
    }

    #[test]
    fn strings_and_structures() {
        let text = *b"\0\0a\0\0b\0\0\0";
        let strings = RawArray::contiguous(text.as_ptr() as *mut u8, &[3], DType::bytes(3), false);
        assert_eq!(columns(&strings), [[0, 1]]);
        // Within a structure, a signed zero is zero but the bytes of a block count.
        let block = DType::subarray(DType::of::<f32>(), &[1]).unwrap();
        let dtype = DType::structured([("a", DType::of::<f32>()), ("b", block)], false).unwrap();
        let data = [-0f32, 0.0, 0.0, -0.0, 1.0, 0.0];
        let records = RawArray::contiguous(data.as_ptr() as *mut u8, &[3], dtype, false);
        assert_eq!(columns(&records), [[1, 2]]);
    }

    #[test]
    fn zero_dimensions_are_refused() {
        let error = unsafe { nonzero(&array(&[1.0f64], &[])) }.unwrap_err();
        assert_eq!(
            error.message(),
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead."
        );
        let error = unsafe { nonzero(&array(&[true], &[])) }.unwrap_err();
        assert!(error.message().ends_with("just use `arr[cond]`."));
    }
}
