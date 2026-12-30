//! Reversing the bytes of elements where they are.
//!
//! Ported from `PyArray_Byteswap` in `multiarray/methods.c` and the `copyswapn` functions
//! of `multiarray/arraytypes.c.src`, which do this if they get no source.

use super::copy::{order_unit, swap_bytes};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::raw::RawArray;
use crate::select::lanes::lanes;

/// Reverses the bytes of every number in an array, but leaves its dtype alone.
///
/// Unlike a cast this does not copy anything first: bytes that belong to several elements
/// or fields change places several times, in the order of NumPy.
///
/// # Safety
/// The array must be valid for reads and writes.
pub unsafe fn swap_in_place(array: &RawArray) -> Result<()> {
    let dtype = &array.dtype;
    dtype.has_copyswap()?;
    if array.is_c_contiguous() || array.is_f_contiguous() {
        // SAFETY: all elements are in one piece.
        return unsafe { swap_run(dtype, array.data, dtype.itemsize() as isize, array.size()) };
    }
    let axis = shortest_axis(&array.strides);
    let (len, step) = (array.shape[axis] as usize, array.strides[axis]);
    let mut outcome = Ok(());
    lanes(&array.shape, axis, [(array.data, &array.strides)]).for_each(|[lane], [stride], n| {
        for i in 0..n as isize {
            let lane = lane.wrapping_offset(i * stride);
            // SAFETY: the lane is part of the array.
            if let Err(error) = unsafe { swap_run(dtype, lane, step, len) } {
                outcome = Err(error);
            }
        }
        Ok(())
    })?;
    outcome
}

/// The axis with the smallest steps upwards, along which `PyArray_IterAllButAxis` does not
/// iterate if it may choose.
fn shortest_axis(strides: &[isize]) -> usize {
    let first = strides.iter().copied().find(|&stride| stride != 0);
    let mut shortest = (0, first.unwrap_or(0));
    for (axis, &stride) in strides.iter().enumerate().skip(1) {
        if stride > 0 && stride < shortest.1 {
            shortest = (axis, stride);
        }
    }
    shortest.0
}

/// [`swap_in_place`] for `n` elements with a distance of `step` bytes and a dtype that
/// implements it.
///
/// Fields and blocks in which something cannot be swapped do not stop the others from being
/// swapped: NumPy looks for errors at the end, and only finds the last one.
///
/// # Safety
/// The elements must be valid for reads and writes.
pub(crate) unsafe fn swap_run(dtype: &DType, data: *mut u8, step: isize, n: usize) -> Result<()> {
    let at = |i: usize| data.wrapping_offset(i as isize * step);
    let size = dtype.itemsize();
    if let Some(user) = dtype.user() {
        if let Some(swap) = user.swap() {
            // SAFETY: guaranteed by the caller.
            (0..n).for_each(|i| unsafe { swap.call(at(i)) });
        }
        return Ok(());
    }
    if dtype.num() == TypeNum::Void {
        let mut outcome = Ok(());
        if let Some(fields) = dtype.fields() {
            for field in fields {
                field.dtype.has_copyswap()?;
                let first = data.wrapping_add(field.offset);
                // SAFETY: the field is part of the elements.
                if let Err(error) = unsafe { swap_run(&field.dtype, first, step, n) } {
                    outcome = Err(error);
                }
            }
        } else if let Some((base, _)) = dtype.subarray_info()
            && base.itemsize() > 0
        {
            let base = base.block_element();
            base.has_copyswap()?;
            let part = base.itemsize();
            for i in 0..n {
                // SAFETY: the element consists of this many parts.
                if let Err(error) = unsafe { swap_run(base, at(i), part as isize, size / part) } {
                    outcome = Err(error);
                }
            }
        }
        return outcome;
    }
    let unit = order_unit(dtype);
    if unit == 1 || size == 0 {
        return Ok(());
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        if step == size as isize {
            swap_bytes(std::slice::from_raw_parts_mut(data, n * size), unit);
            return Ok(());
        }
        // The imaginary parts follow after all real parts.
        let part = if dtype.num().is_complex() { unit } else { size };
        for start in (0..size).step_by(part) {
            for i in 0..n {
                let item = std::slice::from_raw_parts_mut(at(i).wrapping_add(start), part);
                swap_bytes(item, unit);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::Allocated;
    use crate::dtype::StructBuilder;
    use crate::flags::Order;
    use crate::vstring::VStringInfo;

    /// Swaps an array in the first bytes of a buffer with the numbers from 0, and returns
    /// what is in the buffer then.
    fn swapped(dtype: &DType, shape: &[isize], strides: &[isize]) -> Vec<u8> {
        let mut bytes: Vec<u8> = (0..16).collect();
        let array = RawArray::new(bytes.as_mut_ptr(), shape, strides, dtype.clone(), true);
        assert!(array.byte_bounds().1 <= bytes.as_ptr().addr() + bytes.len());
        // SAFETY: the array is within the buffer.
        unsafe { swap_in_place(&array).unwrap() };
        bytes
    }

    #[test]
    fn numbers_and_text() {
        let dt = |text: &str| DType::parse(text).unwrap();
        let first = |dtype: &str, n| swapped(&dt(dtype), &[n], &[dt(dtype).itemsize() as isize]);
        assert_eq!(first("i2", 3)[..8], [1, 0, 3, 2, 5, 4, 6, 7]);
        assert_eq!(first("c8", 1)[..9], [3, 2, 1, 0, 7, 6, 5, 4, 8]);
        assert_eq!(first("U2", 1)[..9], [3, 2, 1, 0, 7, 6, 5, 4, 8]);
        assert_eq!(first("S4", 2), (0..16).collect::<Vec<_>>());
        // Every other element
        assert_eq!(
            swapped(&dt("i2"), &[2], &[4])[..8],
            [1, 0, 2, 3, 5, 4, 6, 7]
        );
    }

    #[test]
    fn shared_bytes_are_swapped_several_times() {
        let i2 = DType::of::<i16>();
        assert_eq!(swapped(&i2, &[2], &[0])[..2], [0, 1]);
        // A sliding window: the element in the middle is in both rows.
        assert_eq!(swapped(&i2, &[2, 2], &[2, 2])[..6], [1, 0, 2, 3, 5, 4]);
        // Elements that share a part of their bytes: the axis with short steps is the
        // innermost one.
        assert_eq!(swapped(&i2, &[2, 2], &[1, 3])[..6], [1, 2, 0, 4, 5, 3]);
        assert_eq!(swapped(&i2, &[2, 2], &[3, 1])[..6], [1, 2, 0, 4, 5, 3]);
        let c8 = DType::of::<crate::math::c64>();
        assert_eq!(
            swapped(&c8, &[2], &[4])[..12],
            [3, 2, 1, 0, 4, 5, 6, 7, 11, 10, 9, 8]
        );
    }

    #[test]
    fn fields_come_one_after_the_other() {
        let (i4, i2) = (DType::of::<i32>(), DType::of::<i16>());
        let both_at_0 = |dtypes: [&DType; 2]| {
            let mut builder = StructBuilder::new(false);
            for (dtype, name) in dtypes.into_iter().zip(["a", "b"]) {
                let name = || Ok(name.into());
                builder.place(None, dtype.clone(), Some(0), name).unwrap();
            }
            builder.finish().unwrap()
        };
        assert_eq!(
            swapped(&both_at_0([&i4, &i2]), &[1], &[4])[..5],
            [2, 3, 1, 0, 4]
        );
        assert_eq!(
            swapped(&both_at_0([&i2, &i4]), &[1], &[4])[..5],
            [3, 2, 0, 1, 4]
        );

        // Nor does text without characters.
        let dt = |text: &str| DType::parse(text).unwrap();
        let fields = [("a", dt("U0")), ("b", dt("i2")), ("c", dt("U"))];
        let dtype = DType::structured(fields, false).unwrap();
        assert_eq!(swapped(&dtype, &[2], &[2])[..5], [1, 0, 3, 2, 4]);

        // One that cannot be swapped does not matter for the others.
        let texts = DType::subarray(DType::vstring(VStringInfo::default()), &[1]).unwrap();
        let dtype = DType::structured([("a", i2.clone()), ("b", texts), ("c", i2)], false).unwrap();
        let (at_c, dtype_of_c) = (dtype.itemsize() - 2, DType::of::<i16>());
        let array = Allocated::zeros(&[1], dtype, Order::C).unwrap();
        // SAFETY: a new array with one element.
        unsafe {
            let c = RawArray::scalar(array.data.add(at_c), dtype_of_c);
            array.data.write(1);
            c.data.write(1);
            let error = swap_in_place(array.raw()).unwrap_err().to_string();
            assert!(error.ends_with("does not implement copyswap"), "{error}");
            assert_eq!([array.data.read(), array.data.add(1).read()], [0, 1]);
            assert_eq!([c.data.read(), c.data.add(1).read()], [0, 1]);
        }
    }
}
