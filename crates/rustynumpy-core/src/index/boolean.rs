//! Indexing with a boolean array of the same shape (`array_boolean_subscript` and
//! `array_assign_boolean_subscript` in `mapping.c`).

use super::copy::{CopyItem, Mover, with_mover};
use super::nonzero::{changed_while_counting, walk_strides};
use super::shares_memory;
use super::walk::Walk;
use crate::alloc::Allocated;
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::Order;
use crate::raw::RawArray;
use crate::select::count_nonzero;
use crate::transfer::for_true_runs;

/// Elements of an array for which a boolean array is true.
pub struct Masked<'a> {
    array: &'a RawArray,
    mask: &'a RawArray,
}

impl<'a> Masked<'a> {
    /// Both arrays must have the same shape.
    pub(super) fn new(array: &'a RawArray, mask: &'a RawArray) -> Masked<'a> {
        // The caller may have made the index for another array.
        assert_eq!(array.shape, mask.shape, "a mask for another array");
        Masked { array, mask }
    }

    fn walk(&self, keep_order: bool) -> Walk {
        let ops = [
            (self.array.data, &self.array.strides[..]),
            (self.mask.data, &self.mask.strides[..]),
        ];
        if keep_order {
            let keys = [walk_strides(self.array), walk_strides(self.mask)];
            Walk::keep_order(&self.array.shape, &[&keys[0], &keys[1]], false, &ops)
        } else {
            Walk::c_order(&self.array.shape, &ops)
        }
    }

    /// A new one-dimensional array with the selected elements, in C order.
    ///
    /// # Safety
    /// Both arrays must be readable. Arrays holding objects require the host's
    /// interpreter lock.
    pub unsafe fn get(&self) -> Result<Allocated> {
        // SAFETY: forwarded.
        let count = unsafe { count_nonzero(self.mask)? };
        let dtype = &self.array.dtype;
        let out = Allocated::uninit(&[count as isize], dtype.of_new_array(), Order::C)?;
        if count == 0 {
            return Ok(out);
        }
        let itemsize = out.itemsize() as isize;
        let mover = Mover::new(dtype, &out.dtype, self.array.is_aligned(), true)?;
        let in_runs = self.has_long_runs(count);
        let mut walk = self.walk(false);
        let mut found = 0;
        with_mover!(&mover, item => loop {
            let (ptrs, strides, n) = walk.run();
            let (src, stride) = (ptrs[0], strides[0]);
            // SAFETY: the mask covers the array; the mask is counted again while
            // elements are copied, in case someone changes it at the same time.
            unsafe {
                let place = |start: usize, found: usize| (
                    src.offset(start as isize * stride),
                    out.data.offset(found as isize * itemsize),
                );
                if in_runs {
                    for_true_runs(ptrs[1], strides[1], n, |start, len| {
                        let len = len.min(count - found);
                        let (src, dst) = place(start, found);
                        found += len;
                        item.run(src, stride, dst, itemsize, len)
                    })?;
                } else {
                    for_true_positions(ptrs[1], strides[1], n, |start, positions| {
                        let positions = &positions[..positions.len().min(count - found)];
                        let (src, dst) = place(start, found);
                        found += positions.len();
                        copy_positions::<_, false>(item, src, stride, dst, itemsize, positions)
                    })?;
                }
            }
            if !walk.advance() {
                break;
            }
        });
        if found < count {
            // The same as for `np.nonzero`. The other elements have no contents.
            return Err(changed_while_counting());
        }
        Ok(out)
    }

    /// Whether copying runs of selected elements, which are `count` in all, is
    /// faster than copying single ones. That takes long ones, as the processor
    /// cannot predict where they end.
    fn has_long_runs(&self, count: usize) -> bool {
        let size = self.mask.size();
        size - count.min(size) < size / 32
    }

    /// Assigns one value to all selected elements, or one of several to each in C
    /// order.
    ///
    /// # Safety
    /// The array must be writable, `value` and the mask readable. Arrays holding
    /// objects require the host's interpreter lock.
    pub unsafe fn set(&self, value: &RawArray) -> Result<()> {
        if value.ndim() > 1 {
            return Err(Error::type_(format!(
                "NumPy boolean array indexing assignment requires a 0 or 1-dimensional input, input has {} dimensions",
                value.ndim()
            )));
        }
        // SAFETY: forwarded.
        let count = unsafe { count_nonzero(self.mask)? };
        let value_stride = match (&value.shape[..], &value.strides[..]) {
            ([len], [stride]) if *len != 1 => {
                if *len != count as isize {
                    return Err(Error::value(format!(
                        "NumPy boolean array indexing assignment cannot assign {len} input values to the \
                         {count} output values where the mask is true"
                    )));
                }
                *stride
            }
            _ => 0,
        };
        if count == 0 {
            return Ok(());
        }
        let aligned = self.array.is_copy_aligned() && value.is_copy_aligned();
        let mover = Mover::new(&value.dtype, &self.array.dtype, aligned, false)?;
        // Visiting order does not matter for a single value.
        let mut walk = self.walk(value_stride == 0);
        let overlapping = shares_memory(self.array, value);
        let itemsize = self.array.itemsize() as isize;
        // Assigning to an array that overlaps with the mask changes what is
        // selected. NumPy looks at a run of the mask right before it writes the
        // elements, so there is no way to look ahead then.
        let in_runs =
            overlapping || shares_memory(self.array, self.mask) || self.has_long_runs(count);
        // By then there may be more selected elements than values.
        let available = if value_stride == 0 { usize::MAX } else { count };
        let mut taken = 0;
        // NumPy looks for errors even if the cast says that it raises none. Those of objects,
        // which have been reported one by one, come up again.
        errstate::checked("cast", true, || {
            with_mover!(&mover, item => loop {
                let (ptrs, strides, n) = walk.run();
                let (dst, stride) = (ptrs[0], strides[0]);
                // SAFETY: the mask covers the array, and at most as many values
                // are taken as there are.
                unsafe {
                    let place = |start: usize, taken: usize| (
                        value.data.cast_const().offset(taken as isize * value_stride),
                        dst.offset(start as isize * stride),
                    );
                    if in_runs {
                        for_true_runs(ptrs[1], strides[1], n, |start, len| {
                            let len = len.min(available - taken);
                            let (src, dst) = place(start, taken);
                            taken += len;
                            if !overlapping {
                                return item.run(src, value_stride, dst, stride, len);
                            }
                            // NumPy makes no copy of the values, so that some may
                            // be overwritten before they are used.
                            if value_stride == itemsize
                                && stride == itemsize
                                && let Mover::Bytes(size) = mover
                            {
                                std::ptr::copy(src, dst, len * size);
                                return Ok(());
                            }
                            for i in 0..len as isize {
                                item.copy(src.offset(i * value_stride), dst.offset(i * stride))?;
                            }
                            Ok(())
                        })?;
                    } else {
                        for_true_positions(ptrs[1], strides[1], n, |start, positions| {
                            let positions = &positions[..positions.len().min(available - taken)];
                            let (src, dst) = place(start, taken);
                            taken += positions.len();
                            copy_positions::<_, true>(item, dst, stride, src.cast_mut(), value_stride, positions)
                        })?;
                    }
                }
                if !walk.advance() {
                    return Ok(());
                }
            })
        })
    }
}

/// Copies the elements of a run that are at certain positions to a run without
/// gaps, or the other way around if `SET`.
///
/// # Safety
/// The positions must be valid for `selected`, and `packed` have as many
/// elements.
#[inline]
unsafe fn copy_positions<I: CopyItem, const SET: bool>(
    item: &I,
    selected: *mut u8,
    stride: isize,
    packed: *mut u8,
    packed_stride: isize,
    positions: &[u8],
) -> Result<()> {
    let mut done = 0;
    while done < positions.len() {
        // SAFETY: forwarded.
        unsafe {
            let first = positions[done] as usize;
            let rest = positions.len() - done;
            let run = if positions[positions.len() - 1] as usize - first + 1 == rest {
                rest
            } else if I::PREFERS_RUNS {
                (1..rest)
                    .find(|&i| positions[done + i] as usize != first + i)
                    .unwrap_or(rest)
            } else {
                for (i, &position) in positions.iter().enumerate().skip(done) {
                    let selected = selected.offset(position as isize * stride);
                    let packed = packed.offset(i as isize * packed_stride);
                    if SET {
                        item.copy(packed, selected)?;
                    } else {
                        item.copy(selected, packed)?;
                    }
                }
                return Ok(());
            };
            let selected = selected.offset(first as isize * stride);
            let packed = packed.offset(done as isize * packed_stride);
            if SET {
                item.run(packed, packed_stride, selected, stride, run)?;
            } else {
                item.run(selected, stride, packed, packed_stride, run)?;
            }
            done += run;
        }
    }
    Ok(())
}

/// Number of booleans that are looked at together; positions fit into a byte.
const BLOCK: usize = 256;

/// The positions in a block where everything is true.
const ALL: [u8; BLOCK] = {
    let mut positions = [0; BLOCK];
    let mut i = 0;
    while i < BLOCK {
        positions[i] = i as u8;
        i += 1;
    }
    positions
};

/// Calls `f` with a starting point and the positions of true booleans relative to
/// it, for one block after another. Blocks without any are skipped.
///
/// Finding positions takes no branch per element, whose outcome the processor
/// would have to guess.
///
/// # Safety
/// The mask must be readable for `n` elements.
#[inline]
pub(super) unsafe fn for_true_positions(
    mask: *const u8,
    stride: isize,
    n: usize,
    mut f: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<()> {
    const WORD: usize = size_of::<u64>();
    const TRUE: u64 = 0x0101_0101_0101_0101;
    let mut positions = [0u8; BLOCK];
    let mut start = 0;
    while start < n {
        let len = BLOCK.min(n - start);
        let mut found = 0;
        let mut i = 0;
        // SAFETY: within the mask.
        unsafe {
            let block = mask.offset(start as isize * stride);
            if stride == 1 {
                let word = |i: usize| block.add(i).cast::<u64>().read_unaligned();
                if len == BLOCK {
                    let words = (0..BLOCK).step_by(WORD).map(word);
                    let uniform = match words.fold((0, !0), |(any, all), w| (any | w, all & w)) {
                        (0, _) => true,
                        (TRUE, TRUE) => {
                            f(start, &ALL)?;
                            true
                        }
                        _ => false,
                    };
                    if uniform {
                        start += BLOCK;
                        continue;
                    }
                }
                while i + WORD <= len {
                    if word(i) == 0 {
                        i += WORD;
                        continue;
                    }
                    for _ in 0..WORD {
                        positions[found as u8 as usize] = i as u8;
                        found += (*block.add(i) != 0) as usize;
                        i += 1;
                    }
                }
            }
            while i < len {
                positions[found as u8 as usize] = i as u8;
                found += (*block.offset(i as isize * stride) != 0) as usize;
                i += 1;
            }
        }
        if found > 0 {
            f(start, &positions[..found])?;
        }
        start += len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::super::{Index, IndexItem, Subscript, set};
    use super::*;
    use crate::error::ErrorKind;

    /// Selects some elements from arrays that are long enough for all the ways of
    /// looking for them.
    #[test]
    fn selected_elements_in_c_order() {
        let n = 1000;
        let patterns: [fn(isize) -> bool; 5] = [
            |i| i % 7 == 3,
            |i| (300..900).contains(&i),
            |_| true,
            |_| false,
            |i| i == 999,
        ];
        for selects in patterns {
            let mask: Vec<bool> = (0..n).map(selects).collect();
            let expected: Vec<i64> = (0..n).filter(|&i| selects(i)).map(|i| i as i64).collect();
            for shape in [&[n][..], &[10, 100], &[100, 5, 2]] {
                both_ways(&arange(shape), |array| {
                    both_ways(&view(&mask, shape), |mask| {
                        let index = IndexItem::Array(mask.clone());
                        let Subscript::New(result) = subscript(array, vec![index]).unwrap() else {
                            panic!();
                        };
                        let strides = [if expected.is_empty() { 0 } else { 8 }];
                        let shape = [expected.len() as isize];
                        assert_array(&result, &shape, &strides, expected.iter().copied());
                    });
                });
            }
        }
    }

    /// Assigns to the elements of `np.arange(24).reshape(2, 3, 4)` that leave a
    /// remainder of 3 when divided by 7: 3, 10 and 17.
    fn assign(value: &RawArray) -> Result<Vec<(usize, i64)>> {
        let mask: Vec<bool> = (0..24).map(|i| i % 7 == 3).collect();
        let mask = view(&mask, &[2, 3, 4]);
        let other = awkward(&mask);
        let [first, second] = [&mask, &other.0].map(|mask| {
            let array = arange(&[2, 3, 4]);
            let index = [IndexItem::Array(mask.clone())];
            // SAFETY: valid arrays.
            unsafe { set(&array, Index::new(&[2, 3, 4], index)?, value)? };
            let elements = values::<i64>(&array).into_iter().enumerate();
            Ok(elements
                .filter(|&(i, value)| value != i as i64)
                .collect::<Vec<_>>())
        });
        assert_eq!(first.as_ref().ok(), second.as_ref().ok());
        first
    }

    #[test]
    fn assignment() {
        let three = view(&[1i64, 2, 0], &[3]);
        assert_eq!(assign(&three).unwrap(), [(3, 1), (10, 2), (17, 0)]);
        let same = [(3, 6), (10, 6), (17, 6)];
        assert_eq!(assign(&view(&[6.5f32], &[])).unwrap(), same);
        assert_eq!(assign(&view(&[6i8], &[1])).unwrap(), same);
        assert_eq!(
            message(assign(&view(&[1i64, 2], &[2]))),
            (
                ErrorKind::Value,
                "NumPy boolean array indexing assignment cannot assign 2 input values to the 3 output values \
                 where the mask is true"
                    .into()
            )
        );
        assert_eq!(
            message(assign(&view(&[1i64, 2, 3], &[1, 3]))),
            (
                ErrorKind::Type,
                "NumPy boolean array indexing assignment requires a 0 or 1-dimensional input, input has 2 \
                 dimensions"
                    .into()
            )
        );
    }

    #[test]
    fn values_that_overlap_with_the_array() {
        let shifted = |mask: &'static [bool; 6], start: usize| {
            let array = arange(&[6]);
            let data = array.data.wrapping_add(start * 8);
            let value = RawArray::new(data, &[5], &[8], array.dtype.clone(), false);
            let mask = IndexItem::Array(view(mask, &[6]));
            // SAFETY: valid arrays.
            unsafe { set(&array, Index::new(&[6], [mask]).unwrap(), &value).unwrap() };
            values::<i64>(&array)
        };
        // a[[True, True, True, True, True, False]] = a[1:]
        let found = shifted(&[true, true, true, true, true, false], 1);
        assert_eq!(found, [1, 2, 3, 4, 5, 5]);
        // a[[False, True, True, True, True, True]] = a[:-1]
        let found = shifted(&[false, true, true, true, true, true], 0);
        assert_eq!(found, [0, 0, 1, 2, 3, 4]);
    }

    /// Whether an element is selected is decided right before it is its turn, like
    /// in NumPy.
    #[test]
    fn masks_that_overlap_with_the_array() {
        // Assigns to the array from `start` on; the mask starts at `mask_start`.
        let assign = |start: usize, mask_start: usize, value: &RawArray| {
            let mut memory = [1u8, 0, 0, 0, 1, 0, 1, 0, 0].map(|byte| byte != 0);
            let all = view_mut(&mut memory, &[9]);
            let part = |start: usize| {
                let data = all.data.wrapping_add(start);
                RawArray::new(data, &[8], &[1], all.dtype.clone(), true)
            };
            let mask = IndexItem::Array(part(mask_start));
            // SAFETY: valid arrays.
            unsafe { set(&part(start), Index::new(&[8], [mask]).unwrap(), value).unwrap() };
            values::<bool>(&all)
                .into_iter()
                .map(u8::from)
                .collect::<Vec<_>>()
        };
        let one = view(&[true], &[]);
        assert_eq!(assign(1, 0, &one), [1; 9]);
        assert_eq!(assign(0, 1, &one), [1, 0, 0, 1, 1, 1, 1, 0, 0]);
        // Values are only used once, no matter how many elements are selected in
        // the end. NumPy uses whatever follows them in memory.
        let three = view(&[true, true, true], &[3]);
        assert_eq!(assign(1, 0, &three), [1, 1, 1, 1, 1, 0, 1, 0, 0]);
    }
}
