//! Picking and repeating parts of an array along an axis (`PyArray_TakeFrom`,
//! `PyArray_Compress` and `PyArray_Repeat` in `item_selection.c`).

use super::argument::{Argument, Layout, along_axis, convert, through_copy};
use super::copy::{CopyItem, Mover, with_mover};
use super::indices::{Axis, INTP, Line, check_run, copy_indexed, with_rule};
use super::nonzero::{nonzero, nonzero_column};
use super::walk::Walk;
use crate::alloc::Allocated;
use crate::dims::{Dims, product};
use crate::dtype::{DType, can_cast_types};
use crate::error::{Error, Result};
use crate::flags::{Casting, ClipMode, Order};
use crate::overlap::arrays_overlap;
use crate::raw::RawArray;
use crate::warn::{WarningKind, warn};
use std::borrow::Borrow;

/// The parts of `array` at some positions along `axis`, or its elements at some
/// positions in C order. The result has the dimensions of `indices` in place of
/// the axis. `mode` says what happens to indices that are out of bounds.
///
/// `out` receives the result if it is given, which must then have the right
/// shape. It is left alone if an index turns out to be out of bounds.
///
/// # Safety
/// The arrays must be readable, and `out` writable unless it says that it is not.
/// Arrays holding objects require the host's interpreter lock.
pub unsafe fn take(
    array: &RawArray,
    indices: impl Argument,
    axis: Option<isize>,
    out: Option<&RawArray>,
    mode: ClipMode,
) -> Result<Option<Allocated>> {
    // SAFETY: forwarded.
    unsafe {
        let (source, axis) = along_axis(array, axis)?;
        let indices = indices.into_array(&DType::intp(), Casting::SameKind)?;
        let indices = convert(indices, &DType::intp(), Casting::SameKind, Layout::CArray)?;
        let mut shape = Dims::from_slice(&source.shape[..axis]);
        shape.extend_from_slice(&indices.shape);
        shape.extend_from_slice(&source.shape[axis + 1..]);

        let gather = |target: &RawArray| {
            if source.shape[axis] == 0 && target.size() != 0 {
                return Err(Error::index(
                    "cannot do a non-empty take from an empty axes.",
                ));
            }
            gather(&source, axis, &indices, mode, target)
        };
        let dtype = &array.dtype;
        let Some(out) = out else {
            let result = Allocated::uninit(&shape, dtype.of_new_array(), Order::C)?;
            gather(&result)?;
            return Ok(Some(result));
        };
        if out.shape != shape {
            return Err(Error::value(
                "output array does not match result of ndarray.take",
            ));
        }
        let same_dtype = out.dtype == *dtype;
        if !same_dtype && !can_cast_types(dtype, &out.dtype, Casting::SameKind) {
            warn(
                WarningKind::Deprecation,
                "Implicit casting of output to a different kind is deprecated. In a future version, this \
                 will result in an error. (Deprecated NumPy 2.5)",
            )?;
        }
        if same_dtype
            && mode != ClipMode::Raise
            && Layout::CArray.suits(out)
            && !arrays_overlap(out, &source)
        {
            // Like NumPy, do not care whether this overwrites indices that are
            // still to be used.
            gather(out)?;
        } else {
            through_copy(out, dtype, true, gather)?;
        }
        Ok(None)
    }
}

/// The parts of `array` along `axis` for which the one-dimensional `condition` is
/// true, or its elements in C order. Positions beyond the end of `condition` are
/// left out. See [`take`] for `out`.
///
/// # Safety
/// As for [`take`].
pub unsafe fn compress(
    array: &RawArray,
    condition: impl Argument,
    axis: Option<isize>,
    out: Option<&RawArray>,
) -> Result<Option<Allocated>> {
    let condition = condition.into_array(&DType::boolean(), Casting::Safe)?;
    let condition: &RawArray = condition.borrow();
    if condition.ndim() != 1 {
        return Err(Error::value("condition must be a 1-d array"));
    }
    // SAFETY: forwarded.
    unsafe {
        let indices = nonzero(condition)?;
        take(
            array,
            nonzero_column(&indices, 0),
            axis,
            out,
            ClipMode::Raise,
        )
    }
}

/// Copies the parts of `source` that `indices` point to into the C array `target`.
///
/// # Safety
/// `source` and `indices` must come from [`along_axis`] and [`convert`], and
/// `target` have room for the result.
unsafe fn gather(
    source: &RawArray,
    axis: usize,
    indices: &RawArray,
    mode: ClipMode,
    target: &RawArray,
) -> Result<()> {
    let len = source.shape[axis];
    let mut outer = Walk::c_order(
        &source.shape[..axis],
        &[(source.data, &source.strides[..axis])],
    );
    let count = indices.size();
    if outer.is_empty() || count == 0 {
        return Ok(());
    }
    let indices = Line {
        data: indices.data,
        stride: INTP,
    };
    if target.size() == 0 {
        return match mode {
            // SAFETY: within the indices.
            ClipMode::Raise => unsafe { check_run(indices, count, len, Some(axis)) },
            // NumPy never returns if it is asked to wrap around an empty axis.
            ClipMode::Wrap | ClipMode::Clip => Ok(()),
        };
    }
    let chunk = Chunk::new(source, axis, target)?;
    let chunk_len = chunk.len();
    let mut to = Line {
        data: target.data,
        stride: chunk_len as isize,
    };
    with_rule!(mode, rule => with_mover!(&chunk.mover, item => loop {
        let (ptrs, strides, runs) = outer.run();
        for i in 0..runs as isize {
            let items = Line {
                data: ptrs[0].wrapping_offset(i * strides[0]),
                stride: source.strides[axis],
            };
            let axis = Axis { items, len, number: Some(axis) };
            // SAFETY: there is a chunk of the target for each index.
            unsafe {
                copy_indexed::<_, false>(rule, indices, count, axis, to, size_of_item(item), |from, to| {
                    chunk.copy(item, from, to)
                })?;
            }
            to.data = to.data.wrapping_add(count * chunk_len);
        }
        if !outer.advance() {
            return Ok(());
        }
    }))
}

/// The size of the elements that `item` copies if the compiler knows it.
#[inline(always)]
fn size_of_item<I: CopyItem>(_item: &I) -> isize {
    I::SIZE
}

/// How to copy what belongs to one position along an axis: as one big item if
/// it is plain data, or else element by element.
struct Chunk {
    mover: Mover,
    count: usize,
    /// The size of an item in the source.
    from_size: usize,
    /// The size of an item in the target, which is larger for empty strings.
    to_size: usize,
}

impl Chunk {
    /// Chunks of `source` that go to an array made for its elements.
    fn new(source: &RawArray, axis: usize, target: &RawArray) -> Result<Chunk> {
        let count = product(&source.shape[axis + 1..]) as usize;
        let aligned = source.is_aligned() && target.is_aligned();
        Ok(
            match Mover::new(&source.dtype, &target.dtype, aligned, true)? {
                Mover::Bytes(itemsize) => Chunk {
                    mover: Mover::Bytes(itemsize * count),
                    count: 1,
                    from_size: itemsize * count,
                    to_size: itemsize * count,
                },
                mover => Chunk {
                    mover,
                    count,
                    from_size: source.itemsize(),
                    to_size: target.itemsize(),
                },
            },
        )
    }

    /// Number of bytes that a chunk takes in the target.
    fn len(&self) -> usize {
        self.to_size * self.count
    }

    /// For plain data the compiler knows the answer, which leaves nothing to
    /// decide in the innermost loop.
    #[inline(always)]
    fn is_one_item<I: CopyItem>(&self) -> bool {
        I::PLAIN || self.count == 1
    }

    /// `item` must be the one for `self.mover`.
    ///
    /// # Safety
    /// Both chunks must be valid and may not overlap.
    #[inline(always)]
    unsafe fn copy<I: CopyItem>(&self, item: &I, from: *const u8, to: *mut u8) -> Result<()> {
        let strides = (self.from_size as isize, self.to_size as isize);
        // SAFETY: forwarded.
        unsafe {
            if self.is_one_item::<I>() {
                item.copy(from, to)
            } else {
                item.run(from, strides.0, to, strides.1, self.count)
            }
        }
    }

    /// Copies a chunk `n` times. There must be room for `spare` more, which may
    /// change as well.
    ///
    /// # Safety
    /// As for [`copy`](Self::copy).
    #[inline(always)]
    unsafe fn repeat<I: CopyItem>(
        &self,
        item: &I,
        from: *const u8,
        to: *mut u8,
        n: usize,
        spare: usize,
    ) -> Result<()> {
        // SAFETY: forwarded.
        unsafe {
            if self.is_one_item::<I>() {
                return item.fill(from, to, self.to_size, n, spare * self.to_size);
            }
            for i in 0..n {
                self.copy(item, from, to.add(i * self.len()))?;
            }
        }
        Ok(())
    }
}

/// Repeats each part of `array` along `axis`, or each element in C order, as many
/// times as `repeats` says: the same number for all of them or one for each.
///
/// # Safety
/// The arrays must be readable. Arrays holding objects require the host's
/// interpreter lock.
pub unsafe fn repeat(
    array: &RawArray,
    repeats: impl Argument,
    axis: Option<isize>,
) -> Result<Allocated> {
    let repeats = repeats.into_array(&DType::intp(), Casting::Safe)?;
    if repeats.borrow().ndim() > 1 {
        return Err(Error::value("object too deep for desired array"));
    }
    // SAFETY: forwarded.
    unsafe {
        let repeats = convert(repeats, &DType::intp(), Casting::Safe, Layout::CArray)?;
        let counts = Line {
            data: repeats.data,
            stride: INTP,
        };
        let count = |i: isize| counts.item(i).cast::<isize>().read();
        let same_for_all = (repeats.size() == 1).then(|| count(0));
        let (source, axis) = along_axis(array, axis)?;
        let len = source.shape[axis];
        let total = if let Some(count) = same_for_all {
            count.checked_mul(len)
        } else {
            if repeats.size() as isize != len {
                return Err(Error::value(format!(
                    "operands could not be broadcast together with shape ({len},) ({},)",
                    repeats.size()
                )));
            }
            if (0..len).any(|i| count(i) < 0) {
                return Err(Error::value("repeats may not contain negative values."));
            }
            (0..len).try_fold(0isize, |total, i| total.checked_add(count(i)))
        };
        // Such a sum wraps around in NumPy, normally to a negative number.
        let total = total.ok_or_else(|| Error::value("negative dimensions are not allowed"))?;
        let mut shape = source.shape.clone();
        shape[axis] = total;
        let out = Allocated::uninit(&shape, array.dtype.of_new_array(), Order::C)?;
        if out.size() == 0 {
            return Ok(out);
        }
        let chunk = Chunk::new(&source, axis, &out)?;
        let mut rest = Rest {
            data: out.data,
            room: out.size() / product(&shape[axis + 1..]) as usize,
        };
        let mut outer = Walk::c_order(
            &source.shape[..axis],
            &[(source.data, &source.strides[..axis])],
        );
        with_mover!(&chunk.mover, item => loop {
            let (ptrs, strides, runs) = outer.run();
            for i in 0..runs as isize {
                let row = Line {
                    data: ptrs[0].offset(i * strides[0]),
                    stride: source.strides[axis],
                };
                match same_for_all {
                    Some(count) => repeat_row(&chunk, item, row, len, &mut rest, |_, _| count as usize)?,
                    None => repeat_row(&chunk, item, row, len, &mut rest, |i, room| {
                        // There may be more if someone changes them at the same time.
                        (count(i).max(0) as usize).min(room)
                    })?,
                }
            }
            if !outer.advance() {
                break;
            }
        });
        if rest.room > 0 {
            return Err(Error::runtime(
                "the numbers of repeats changed during function execution.",
            ));
        }
        Ok(out)
    }
}

/// The part of a new array that has no contents yet.
struct Rest {
    data: *mut u8,
    /// Number of chunks that it has room for.
    room: usize,
}

/// Repeats the `len` chunks of a row, each as many times as `count` says when it
/// is told which one it is and how many there is room for. This is a function of its
/// own to make the compiler keep all variables of the loop in registers.
///
/// # Safety
/// `item` must be the one for the chunk's mover. The row must be readable and the
/// rest writable. `count` may not return more than there is room for.
#[inline(never)]
unsafe fn repeat_row<I: CopyItem>(
    chunk: &Chunk,
    item: &I,
    row: Line,
    len: isize,
    rest: &mut Rest,
    count: impl Fn(isize, usize) -> usize,
) -> Result<()> {
    let Rest { mut data, mut room } = *rest;
    for i in 0..len {
        let count = count(i, room);
        room -= count;
        // SAFETY: forwarded.
        unsafe {
            chunk.repeat(item, row.item(i), data, count, room)?;
            data = data.add(count * chunk.len());
        }
    }
    *rest = Rest { data, room };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;
    use ClipMode::{Clip, Raise, Wrap};

    /// `np.arange(12).reshape(3, 4).take(indices, axis, mode=mode)`
    fn take_new(
        indices: &RawArray,
        axis: impl Into<Option<isize>>,
        mode: ClipMode,
    ) -> Result<Allocated> {
        // SAFETY: valid arrays.
        let result = unsafe { take(&arange(&[3, 4]), indices, axis.into(), None, mode)? };
        Ok(result.expect("a new array"))
    }

    #[test]
    fn dimensions_of_the_indices_replace_the_axis() {
        let result = take_new(&view(&[1isize, -1, 5, 0], &[2, 2]), None, Raise).unwrap();
        assert_array(&result, &[2, 2], &[16, 8], [1, 11, 5, 0]);
        let result = take_new(&view(&[2i8, 0, 2], &[3]), 0, Raise).unwrap();
        let expected = [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11];
        assert_array(&result, &[3, 4], &[32, 8], expected);
        let result = take_new(&view(&[3isize, 0], &[1, 2]), -1, Raise).unwrap();
        assert_array(&result, &[3, 1, 2], &[16, 16, 8], [3, 0, 7, 4, 11, 8]);
        let result = take_new(&view(&[1isize], &[]), 0, Raise).unwrap();
        assert_array(&result, &[4], &[8], [4, 5, 6, 7]);
    }

    #[test]
    fn many_indices_and_awkward_arrays() {
        let n = 1000;
        let indices: Vec<isize> = (0..n).map(|i| (i * 7919) % 60 - 30).collect();
        let expected = indices
            .iter()
            .flat_map(|i| [0, 1].map(|j| (i.rem_euclid(30) * 2 + j) as i64));
        both_ways(&arange(&[30, 2]), |array| {
            both_ways(&view(&indices, &[n]), |indices| {
                // SAFETY: valid arrays.
                let result = unsafe { take(array, indices, Some(0), None, Raise) };
                let result = result.unwrap().unwrap();
                assert_array(&result, &[n, 2], &[16, 8], expected.clone());
            });
        });
    }

    #[test]
    fn indices_out_of_bounds() {
        let indices = view(&[-13isize, 4, 30], &[3]);
        let result = take_new(&indices, None, Wrap).unwrap();
        assert_array(&result, &[3], &[8], [11, 4, 6]);
        let result = take_new(&indices, None, Clip).unwrap();
        assert_array(&result, &[3], &[8], [0, 4, 11]);
        let error = |values: &[isize], axis: Option<isize>| {
            message(take_new(
                &view(values, &[values.len() as isize]),
                axis,
                Raise,
            ))
        };
        assert_eq!(
            error(&[0, 4], Some(1)),
            (
                ErrorKind::Index,
                "index 4 is out of bounds for axis 1 with size 4".into()
            )
        );
        assert_eq!(
            error(&[0, -4], Some(0)).1,
            "index -4 is out of bounds for axis 0 with size 3"
        );
        assert_eq!(
            error(&[12], None).1,
            "index 12 is out of bounds for axis 0 with size 12"
        );
    }

    #[test]
    fn empty_axes() {
        let take = |shape: &[isize], index: isize, axis, mode| {
            // SAFETY: valid arrays.
            unsafe { take(&zeros(shape), view(&[index], &[1]), Some(axis), None, mode) }
        };
        assert_eq!(
            message(take(&[0, 2], 0, 0, Raise)).1,
            "cannot do a non-empty take from an empty axes."
        );
        assert_eq!(
            message(take(&[0, 0], 0, 0, Raise)).1,
            "index 0 is out of bounds for axis 0 with size 0"
        );
        let shape = |result: Result<Option<Allocated>>| result.unwrap().unwrap().shape.to_vec();
        assert_eq!(shape(take(&[0, 0], 0, 0, Clip)), [1, 0]);
        // Indices are not even looked at without something to take them from.
        assert_eq!(shape(take(&[0, 2], 10, 1, Raise)), [0, 1]);
    }

    /// `np.arange(12).reshape(3, 4).take(indices, out=out, mode=mode)`
    fn take_into(indices: &[isize], out: &RawArray, mode: ClipMode) -> Result<()> {
        let indices = view(indices, &[indices.len() as isize]);
        // SAFETY: valid arrays.
        let result = unsafe { take(&arange(&[3, 4]), indices, None, Some(out), mode)? };
        assert!(result.is_none());
        Ok(())
    }

    #[test]
    fn existing_arrays_as_output() {
        for mode in [Raise, Wrap, Clip] {
            both_ways(&zeros(&[2]), |out| {
                take_into(&[1, 2], out, mode).unwrap();
                assert_eq!(values::<i64>(out), [1, 2]);
            });
            let mut data = [0f32; 2];
            take_into(&[1, 2], &view_mut(&mut data, &[2]), mode).unwrap();
            assert_eq!(data, [1.0, 2.0]);
        }
        assert_eq!(
            message(take_into(&[1, 2], &zeros(&[3]), Raise)),
            (
                ErrorKind::Value,
                "output array does not match result of ndarray.take".into()
            )
        );
        assert_eq!(
            message(take_into(&[1, 2], &read_only(&zeros(&[2])), Raise)).1,
            "WRITEBACKIFCOPY base is read-only"
        );
        let out = arange(&[2]);
        assert_eq!(
            message(take_into(&[5, 99], &out, Raise)).1,
            "index 99 is out of bounds for axis 0 with size 12"
        );
        assert_eq!(values::<i64>(&out), [0, 1]);
    }

    #[test]
    fn output_that_overlaps_with_the_input() {
        // a = np.arange(6); a[:5].take([4, 3, 2, 1, 0], out=a[1:], mode='clip')
        let a = arange(&[6]);
        let part = |start: usize| {
            let data = a.data.wrapping_add(start * 8);
            RawArray::new(data, &[5], &[8], a.dtype.clone(), true)
        };
        let indices = view(&[4isize, 3, 2, 1, 0], &[5]);
        // SAFETY: valid arrays.
        unsafe { take(&part(0), indices, None, Some(&part(1)), Clip).unwrap() };
        assert_eq!(values::<i64>(&a), [0, 4, 3, 2, 1, 0]);
    }

    #[test]
    fn arguments_are_checked_in_the_order_of_numpys() {
        let float = view(&[1.5], &[1]);
        assert_eq!(
            message(take_new(&float, 2, Raise)),
            (
                ErrorKind::Axis,
                "axis 2 is out of bounds for array of dimension 2".into()
            )
        );
        assert_eq!(
            message(take_new(&float, 0, Raise)),
            (
                ErrorKind::Type,
                "Cannot cast array data from dtype('float64') to dtype('int64') according to the rule \
                 'same_kind'"
                    .into()
            )
        );
    }

    #[test]
    fn compression() {
        let compress = |condition: &RawArray, axis| {
            // SAFETY: valid arrays.
            unsafe { compress(&arange(&[3, 4]), condition, axis, None) }.map(Option::unwrap)
        };
        let result = compress(&view(&[true, false, false, true, true], &[5]), None);
        assert_array(&result.unwrap(), &[3], &[8], [0, 3, 4]);
        let result = compress(&view(&[false, true], &[2]), Some(0));
        assert_array(&result.unwrap(), &[1, 4], &[32, 8], [4, 5, 6, 7]);
        // Everything that is not zero counts as true.
        let result = compress(&view(&[0i8, 1, 5, 0], &[4]), Some(1));
        assert_array(&result.unwrap(), &[3, 2], &[16, 8], [1, 2, 5, 6, 9, 10]);
        assert_eq!(
            message(compress(&view(&[false, true, true, true], &[4]), Some(0))).1,
            "index 3 is out of bounds for axis 0 with size 3"
        );
        assert_eq!(
            message(compress(&view(&[true], &[1, 1]), Some(0))).1,
            "condition must be a 1-d array"
        );
    }

    /// `np.arange(12).reshape(3, 4).repeat(counts, axis)`
    fn repeat_new(counts: &RawArray, axis: impl Into<Option<isize>>) -> Result<Allocated> {
        // SAFETY: valid arrays.
        unsafe { repeat(&arange(&[3, 4]), counts, axis.into()) }
    }

    #[test]
    fn repetition() {
        let result = repeat_new(&view(&[2isize], &[]), None).unwrap();
        assert_array(&result, &[24], &[8], (0..24).map(|i| i / 2));
        let result = repeat_new(&view(&[20isize], &[1]), 1).unwrap();
        let expected = (0..240).map(|i| i / 20);
        assert_array(&result, &[3, 80], &[640, 8], expected);
        let result = repeat_new(&view(&[2isize, 0, 1], &[3]), 0).unwrap();
        let expected = [0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11];
        assert_array(&result, &[3, 4], &[32, 8], expected);
        let result = repeat_new(&view(&[1i8, 0, 0, 2], &[4]), -1).unwrap();
        let expected = [0, 3, 3, 4, 7, 7, 8, 11, 11];
        assert_array(&result, &[3, 3], &[24, 8], expected);
    }

    #[test]
    fn bad_counts() {
        let error =
            |counts: &[isize], shape: &[isize]| message(repeat_new(&view(counts, shape), 0)).1;
        assert_eq!(error(&[-1], &[]), "negative dimensions are not allowed");
        assert_eq!(
            error(&[1, -1, 1], &[3]),
            "repeats may not contain negative values."
        );
        assert_eq!(
            error(&[1, 2], &[2]),
            "operands could not be broadcast together with shape (3,) (2,)"
        );
        assert_eq!(error(&[1, 2], &[1, 2]), "object too deep for desired array");
        assert_eq!(
            message(repeat_new(&view(&[1.5], &[]), 0)).1,
            "Cannot cast scalar from dtype('float64') to dtype('int64') according to the rule 'safe'"
        );
        let huge = |len| {
            // SAFETY: valid arrays.
            message(unsafe { repeat(&zeros(&[len]), view(&[1isize << 62], &[]), None) }).1
        };
        assert_eq!(huge(2), "negative dimensions are not allowed");
        assert_eq!(
            huge(1),
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size."
        );
    }
}
