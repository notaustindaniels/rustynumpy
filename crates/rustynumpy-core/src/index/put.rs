//! Changing elements of an array by their position in C order (`PyArray_PutTo`
//! and `PyArray_PutMask` in `item_selection.c`, `arr_place` in
//! `compiled_base.c`).

use super::argument::{Argument, Layout, convert, through_copy};
use super::boolean::for_true_positions;
use super::copy::{CopyItem, Mover, with_mover};
use super::indices::{Rule, with_rule};
use super::shares_memory;
use crate::dims::index_out_of_bounds;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, ClipMode};
use crate::overlap::arrays_overlap;
use crate::raw::RawArray;

/// `array.flat[indices] = values`, where values are used again from the start if
/// there are too few. `mode` says what happens to indices that are out of bounds.
///
/// If one of them is an error, values for the indices before it have been written
/// if `array` is contiguous in C order and shares no memory with the others.
///
/// Values for an array of datetimes without a unit may have one. Like NumPy, these
/// functions then copy their bytes, whatever the byte orders are.
///
/// # Safety
/// The arrays must be readable, and `array` writable unless it says that it is
/// not. Arrays holding objects require the host's interpreter lock.
pub unsafe fn put(
    array: &RawArray,
    indices: impl Argument,
    values: impl Argument,
    mode: ClipMode,
) -> Result<()> {
    if !array.is_writeable() {
        return Err(Error::value("put: output array is read-only"));
    }
    // SAFETY: forwarded.
    unsafe {
        let indices = indices.into_array(&DType::intp(), Casting::Safe)?;
        let indices = convert(indices, &DType::intp(), Casting::Safe, Layout::CArray)?;
        if indices.size() > 0 && array.size() == 0 {
            return Err(Error::index("cannot replace elements of an empty array"));
        }
        let values = values.into_array(&array.dtype, Casting::Unsafe)?;
        let values = convert(values, &array.dtype, Casting::Unsafe, Layout::CArray)?;
        if values.size() == 0 {
            return Ok(());
        }
        let overlaps = arrays_overlap(array, &values) || arrays_overlap(array, &indices);
        let write = |target: &RawArray| {
            let mover = mover_into(target, &values, true)?;
            with_rule!(mode, rule => with_mover!(&mover, item => {
                scatter(item, rule, target, &indices, &values)
            }))
        };
        if overlaps || !array.is_c_contiguous() {
            through_copy(array, &array.dtype, false, write)
        } else {
            write(array)
        }
    }
}

/// How `values`, which were converted to the dtype of `target`, get there. For `whole`
/// see [`Mover::new`].
fn mover_into(target: &RawArray, values: &RawArray, whole: bool) -> Result<Mover> {
    let aligned = target.is_aligned() && values.is_aligned();
    Mover::new(&target.dtype, &target.dtype, aligned, whole)
}

/// # Safety
/// All arrays must be contiguous; only `target` is written, and it does not
/// overlap with the others.
unsafe fn scatter<I: CopyItem, R: Rule>(
    item: &I,
    rule: R,
    target: &RawArray,
    indices: &RawArray,
    values: &RawArray,
) -> Result<()> {
    let itemsize = target.itemsize();
    let len = target.size() as isize;
    let first = indices.data as *const isize;
    let mut next = Cycle::new(values);
    for i in 0..indices.size() {
        // SAFETY: within the indices.
        let index = unsafe { first.add(i).read() };
        let Some(position) = rule.position(index, len) else {
            return Err(index_out_of_bounds(index, len, Some(0)));
        };
        // SAFETY: the position is one of the target's elements.
        unsafe { item.copy(next.item(), target.data.add(position as usize * itemsize))? };
        next.advance();
    }
    Ok(())
}

/// Goes through the elements of a contiguous array again and again.
struct Cycle {
    data: *const u8,
    itemsize: usize,
    nbytes: usize,
    offset: usize,
}

impl Cycle {
    /// `values` must have at least one element.
    fn new(values: &RawArray) -> Cycle {
        Cycle {
            data: values.data,
            itemsize: values.itemsize(),
            nbytes: values.nbytes(),
            offset: 0,
        }
    }

    #[inline(always)]
    fn item(&self) -> *const u8 {
        self.data.wrapping_add(self.offset)
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.offset += self.itemsize;
        if self.offset >= self.nbytes {
            self.offset = 0;
        }
    }
}

/// `array[mask] = values`, except that each element gets the value at its own
/// position in C order. Values are used again from the start if there are too
/// few.
///
/// # Safety
/// The arrays must be readable, and `array` writable unless it says that it is
/// not. Arrays holding objects require the host's interpreter lock.
pub unsafe fn putmask(array: &RawArray, mask: impl Argument, values: impl Argument) -> Result<()> {
    if !array.is_writeable() {
        return Err(Error::value("putmask: output array is read-only"));
    }
    // SAFETY: forwarded.
    unsafe {
        let mask = mask.into_array(&DType::boolean(), Casting::Unsafe)?;
        let mask = convert(mask, &DType::boolean(), Casting::Unsafe, Layout::CArray)?;
        if mask.size() != array.size() {
            return Err(Error::value("putmask: mask and data must be the same size"));
        }
        let values = values.into_array(&array.dtype, Casting::Safe)?;
        let values = convert(values, &array.dtype, Casting::Safe, Layout::CArray)?;
        if values.size() == 0 {
            return Ok(());
        }
        let overlaps = arrays_overlap(array, &values) || arrays_overlap(array, &mask);
        let write = |target: &RawArray| {
            let mover = mover_into(target, &values, true)?;
            with_mover!(&mover, item => write_masked::<_, false>(item, target, &mask, &values))
        };
        if overlaps || !array.is_c_contiguous() {
            through_copy(array, &array.dtype, false, write)
        } else {
            write(array)
        }
    }
}

/// `array[mask] = values` for a mask of any shape with as many elements as the
/// array. Values are used again from the start if there are too few.
///
/// # Safety
/// As for [`putmask`].
pub unsafe fn place(array: &RawArray, mask: impl Argument, values: impl Argument) -> Result<()> {
    let write = |target: &RawArray| {
        // SAFETY: forwarded.
        unsafe {
            let mask = mask.into_array(&DType::boolean(), Casting::Unsafe)?;
            let mask = convert(mask, &DType::boolean(), Casting::Unsafe, Layout::CArray)?;
            if mask.size() != target.size() {
                return Err(Error::value("place: mask and data must be the same size"));
            }
            let values = values.into_array(&target.dtype, Casting::Safe)?;
            let values = convert(values, &target.dtype, Casting::Safe, Layout::CArray)?;
            if values.size() == 0 {
                if (0..mask.size()).any(|i| *mask.data.add(i) != 0) {
                    return Err(Error::value("Cannot insert from an empty array!"));
                }
                return Ok(());
            }
            let mover = mover_into(target, &values, false)?;
            with_mover!(&mover, item => write_masked::<_, true>(item, target, &mask, &values))
        }
    };
    if Layout::CArray.suits(array) {
        return write(array);
    }
    // SAFETY: forwarded.
    unsafe { through_copy(array, &array.dtype, false, write) }
}

/// Goes through the elements for which `mask` is true, one after the other, and
/// gives them the next value. `SKIP` tells whether elements that are left alone
/// use up no value.
///
/// # Safety
/// All arrays must be contiguous, the mask as long as the target, and `values` not
/// empty.
unsafe fn write_masked<I: CopyItem, const SKIP: bool>(
    item: &I,
    target: &RawArray,
    mask: &RawArray,
    values: &RawArray,
) -> Result<()> {
    let itemsize = target.itemsize();
    let (n, count) = (mask.size(), values.size());
    let mut next = Cycle::new(values);
    // Finding the true elements in advance is faster because the processor cannot
    // guess which these are, unless writing to the target changes the mask.
    if (SKIP || count == 1 || count >= n) && !shares_memory(target, mask) {
        // SAFETY: within the arrays.
        return unsafe {
            for_true_positions(mask.data, 1, n, |start, positions| {
                for &position in positions {
                    let offset = (start + position as usize) * itemsize;
                    let value = if SKIP || count == 1 {
                        next.item()
                    } else {
                        values.data.add(offset)
                    };
                    item.copy(value, target.data.add(offset))?;
                    if SKIP {
                        next.advance();
                    }
                }
                Ok(())
            })
        };
    }
    for i in 0..n {
        // SAFETY: within the arrays.
        unsafe {
            if *mask.data.add(i) != 0 {
                item.copy(next.item(), target.data.add(i * itemsize))?;
                if SKIP {
                    next.advance();
                }
            }
        }
        if !SKIP {
            next.advance();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;
    use ClipMode::{Clip, Raise, Wrap};

    /// Runs `change` on `np.arange(size)` and on an awkward version of it, and
    /// returns the elements afterwards.
    #[track_caller]
    fn changed(size: isize, change: impl Fn(&RawArray)) -> Vec<i64> {
        let plain = arange(&[size]);
        let other = awkward(&plain);
        change(&plain);
        change(&other.0);
        assert_eq!(values::<i64>(&plain), values::<i64>(&other.0));
        values(&plain)
    }

    #[test]
    fn put_by_position() {
        let found = changed(8, |array| {
            let (indices, new) = (view(&[0isize, -1, 5], &[3]), view(&[10i64, 20], &[2]));
            // SAFETY: valid arrays.
            unsafe { put(array, indices, new, Raise).unwrap() }
        });
        assert_eq!(found, [10, 1, 2, 3, 4, 10, 6, 20]);
        for (mode, expected) in [(Wrap, [0, 10, 20, 3]), (Clip, [20, 1, 2, 10])] {
            let found = changed(4, |array| {
                let (indices, new) = (view(&[5isize, -6], &[2]), view(&[10.5, 20.5], &[2]));
                // SAFETY: valid arrays.
                unsafe { put(array, indices, new, mode).unwrap() }
            });
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn put_stops_at_a_bad_index() {
        let (indices, new) = ([0isize, 1, 9, 2], [10i64, 11, 12, 13]);
        let put = |array: &RawArray| {
            // SAFETY: valid arrays.
            unsafe { put(array, view(&indices, &[4]), view(&new, &[4]), Raise) }
        };
        let array = arange(&[6]);
        assert_eq!(
            message(put(&array)),
            (
                ErrorKind::Index,
                "index 9 is out of bounds for axis 0 with size 6".into()
            )
        );
        assert_eq!(values::<i64>(&array), [10, 11, 2, 3, 4, 5]);
        // Arrays that are not contiguous are changed all at once.
        let array = awkward(&arange(&[6]));
        assert!(put(&array.0).is_err());
        assert_eq!(values::<i64>(&array.0), [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn put_reads_overlapping_values_first() {
        // a = np.arange(6); a.put([0, 1, 2, 3], a[::-1])
        let a = arange(&[6]);
        let reversed = RawArray::new(a.data.wrapping_add(40), &[6], &[-8], a.dtype.clone(), true);
        let indices = view(&[0isize, 1, 2, 3], &[4]);
        // SAFETY: valid arrays.
        unsafe { put(&a, indices, reversed, Raise).unwrap() };
        assert_eq!(values::<i64>(&a), [5, 4, 3, 2, 4, 5]);
    }

    #[test]
    fn put_checks_its_arguments() {
        let (one, none) = (view(&[0isize], &[1]), view::<isize>(&[], &[0]));
        let put = |array: &RawArray, indices: &RawArray, new: &RawArray| {
            // SAFETY: valid arrays.
            unsafe { put(array, indices, new, Raise) }
        };
        let array = arange(&[4]);
        assert_eq!(
            message(put(&read_only(&array), &one, &one)).1,
            "put: output array is read-only"
        );
        assert_eq!(
            message(put(&zeros(&[0]), &one, &none)),
            (
                ErrorKind::Index,
                "cannot replace elements of an empty array".into()
            )
        );
        assert!(put(&zeros(&[0]), &none, &one).is_ok());
        let unsigned = view(&[0u64], &[1]);
        assert_eq!(
            message(put(&array, &unsigned, &one)).1,
            "Cannot cast array data from dtype('uint64') to dtype('int64') according to the rule 'safe'"
        );
        // Without values nothing happens, not even an error.
        assert!(put(&array, &view(&[99isize], &[1]), &none).is_ok());
        assert_eq!(values::<i64>(&array), [0, 1, 2, 3]);
    }

    #[test]
    fn putmask_takes_values_by_position() {
        let mask = view(&[0i8, 0, 0, 1, 1, 0, 7, 1], &[2, 4]);
        let found = changed(8, |array| {
            // SAFETY: valid arrays.
            unsafe { putmask(array, &mask, view(&[10i32, 20, 30], &[3])).unwrap() }
        });
        assert_eq!(found, [0, 1, 2, 10, 20, 5, 10, 20]);
    }

    #[test]
    fn place_takes_values_in_order() {
        let mask = view(&[0i8, 0, 0, 1, 1, 0, 7, 1], &[2, 4]);
        let found = changed(8, |array| {
            // SAFETY: valid arrays.
            unsafe { place(array, &mask, view(&[10i32, 20, 30], &[3])).unwrap() }
        });
        assert_eq!(found, [0, 1, 2, 10, 20, 5, 30, 10]);
    }

    /// Compares with going through the elements one by one.
    #[test]
    fn long_masks() {
        let n = 1000;
        let is_true = |i: usize| i % 3 == 1 || (300..700).contains(&i);
        let mask: Vec<bool> = (0..n).map(is_true).collect();
        for count in [1, 7, 1000, 1200] {
            let new: Vec<i64> = (0..count as i64).map(|i| -1 - i).collect();
            let (mask, new) = (view(&mask, &[1000]), view(&new, &[count as isize]));
            // SAFETY: valid arrays.
            let (by_position, in_order) = unsafe {
                (
                    changed(n as isize, |array| putmask(array, &mask, &new).unwrap()),
                    changed(n as isize, |array| place(array, &mask, &new).unwrap()),
                )
            };
            let mut taken = 0;
            for i in 0..n {
                let expected = if is_true(i) {
                    taken += 1;
                    [i, taken - 1].map(|k| -1 - (k % count) as i64)
                } else {
                    [i as i64; 2]
                };
                assert_eq!([by_position[i], in_order[i]], expected);
            }
        }
    }

    /// `a = np.array([1, 0, 0, 0, 1, 0, 1, 0, 0], bool)`, whose first elements are
    /// a mask for the last ones.
    #[test]
    fn masks_that_overlap_with_the_array() {
        let run = |change: &dyn Fn(&RawArray, &RawArray)| {
            let mut memory = [1u8, 0, 0, 0, 1, 0, 1, 0, 0].map(|byte| byte != 0);
            let all = view_mut(&mut memory, &[9]);
            let part = |start: usize| {
                let data = all.data.wrapping_add(start);
                RawArray::new(data, &[8], &[1], all.dtype.clone(), true)
            };
            change(&part(1), &part(0));
            values::<bool>(&all).into_iter().map(i64::from).collect()
        };
        let (one, two) = (view(&[true], &[1]), view(&[true, false], &[2]));
        // SAFETY: valid arrays.
        let [placed, placed_two, masked]: [Vec<i64>; 3] = unsafe {
            [
                run(&|array, mask| place(array, mask, &one).unwrap()),
                run(&|array, mask| place(array, mask, &two).unwrap()),
                run(&|array, mask| putmask(array, mask, &one).unwrap()),
            ]
        };
        // `place` looks at the mask while it changes, `putmask` copies it.
        assert_eq!(placed, [1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(placed_two, [1, 1, 0, 0, 1, 1, 0, 0, 0]);
        assert_eq!(masked, [1, 1, 0, 0, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn putmask_and_place_check_their_arguments() {
        let array = arange(&[2]);
        let (mask, short) = (view(&[true, false], &[2]), view(&[true], &[1]));
        let (new, none) = (view(&[5i64], &[1]), view::<i64>(&[], &[0]));
        // SAFETY: valid arrays.
        unsafe {
            let error = |result| message(result).1;
            assert_eq!(
                error(putmask(&read_only(&array), &short, &new)),
                "putmask: output array is read-only"
            );
            assert_eq!(
                error(putmask(&array, &short, &new)),
                "putmask: mask and data must be the same size"
            );
            assert_eq!(
                error(putmask(&array, &mask, view(&[1.5], &[1]))),
                "Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'"
            );
            assert!(putmask(&array, &mask, &none).is_ok());
            assert_eq!(
                error(place(&read_only(&array), &short, &new)),
                "WRITEBACKIFCOPY base is read-only"
            );
            assert_eq!(
                error(place(&array, &short, &new)),
                "place: mask and data must be the same size"
            );
            assert_eq!(
                error(place(&array, &mask, &none)),
                "Cannot insert from an empty array!"
            );
            assert!(place(&array, view(&[false, false], &[2]), &none).is_ok());
        }
        assert_eq!(values::<i64>(&array), [0, 1]);
    }
}
