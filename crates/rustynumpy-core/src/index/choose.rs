//! Picking each element from one of several arrays (`PyArray_Choose` in
//! `item_selection.c`).

use super::argument::{Input, Layout, convert};
use super::copy::{CopyItem, Mover, with_mover};
use super::dtype_of_new;
use super::flat::broadcast;
use super::walk::{Operand, Walk};
use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, ClipMode, Order};
use crate::overlap::arrays_overlap;
use crate::raw::{RawArray, broadcast_strides};
use crate::transfer::assign_array;
use smallvec::SmallVec;

/// An array whose elements come from `choices[i]` where `index` is `i`, with all
/// of them broadcast together. `mode` says what happens to indices without a
/// choice.
///
/// `dtype` is the dtype of the result, which the choices are converted to. NumPy
/// uses the one that [`result_type`](crate::dtype::result_type) finds for them,
/// or that of an array whose rows are the choices.
///
/// `out` receives the result if it is given, which must then have the right
/// shape. It is left alone if an index is an error.
///
/// # Safety
/// The arrays must be readable, and `out` writable unless it says that it is not.
/// Arrays holding objects require the host's interpreter lock.
pub unsafe fn choose(
    index: &RawArray,
    choices: &[RawArray],
    dtype: &DType,
    out: Option<&RawArray>,
    mode: ClipMode,
) -> Result<Option<Allocated>> {
    if choices.is_empty() {
        return Err(Error::value("0-length sequence."));
    }
    // SAFETY: forwarded.
    unsafe {
        let choices = choices
            .iter()
            .map(|choice| convert(choice, dtype, Casting::Unsafe, Layout::Any))
            .collect::<Result<SmallVec<[Input<&RawArray>; 4]>>>()?;
        let index = convert(index, &DType::intp(), Casting::Safe, Layout::Any)?;
        let mut arrays: SmallVec<[&RawArray; 8]> = choices.iter().map(|choice| &**choice).collect();
        arrays.push(&index);
        let shape = broadcast(&arrays)?;
        // The index comes first from here on.
        arrays.rotate_right(1);

        let Some(out) = out else {
            let result = Allocated::uninit(&shape, dtype_of_new(dtype), Order::C)?;
            pick(&arrays, &result, mode)?;
            return Ok(Some(result));
        };
        if out.shape != shape {
            return Err(Error::type_("choose: invalid shape for output array."));
        }
        if !out.is_writeable() {
            return Err(Error::value("output array is read-only"));
        }
        let overlaps = arrays[1..].iter().any(|choice| arrays_overlap(out, choice));
        if overlaps || mode == ClipMode::Raise || *dtype != out.dtype {
            let result = Allocated::uninit(&shape, dtype_of_new(dtype), Order::C)?;
            pick(&arrays, &result, mode)?;
            assign_array(out, &result, None, Casting::Unsafe)?;
        } else {
            pick(&arrays, out, mode)?;
        }
        Ok(None)
    }
}

/// Fills `target` with elements of the choices, which follow the index in
/// `arrays`.
///
/// # Safety
/// The arrays must broadcast to the shape of `target`. The choices must have its
/// dtype and not overlap with it.
unsafe fn pick(arrays: &[&RawArray], target: &RawArray, mode: ClipMode) -> Result<()> {
    let strides = arrays
        .iter()
        .map(|array| broadcast_strides(&target.shape, &array.shape, &array.strides, "input array"))
        .collect::<Result<SmallVec<[Dims; 4]>>>()?;
    let mut ops: SmallVec<[Operand; 8]> = arrays
        .iter()
        .zip(&strides)
        .map(|(array, strides)| (array.data, &strides[..]))
        .collect();
    ops.push((target.data, &target.strides));
    let mut walk = Walk::c_order(&target.shape, &ops);
    if walk.is_empty() {
        return Ok(());
    }
    let mover = Mover::new(&arrays[1].dtype, &target.dtype, false, true)?;
    let count = arrays.len() - 1;
    // SAFETY: forwarded.
    unsafe {
        if let Mover::Transfer(_) = mover {
            // Elements that own something may be stored differently in each array.
            let movers = arrays[1..]
                .iter()
                .map(|choice| Mover::new(&choice.dtype, &target.dtype, false, true))
                .collect::<Result<SmallVec<[Mover; 4]>>>()?;
            return pick_items(
                &mut walk,
                count,
                mode,
                |choice, from, to| with_mover!(&movers[choice], item => item.copy(from, to)),
            );
        }
        with_mover!(&mover, item => pick_items(&mut walk, count, mode, |_, from, to| item.copy(from, to)))
    }
}

/// Finds the choice for each element and copies it with `copy`, which gets the
/// number of the choice, the address of its element, and that of the result's.
///
/// # Safety
/// The operands of `walk` must be the index, `count` choices and the target.
unsafe fn pick_items(
    walk: &mut Walk,
    count: usize,
    mode: ClipMode,
    copy: impl Fn(usize, *const u8, *mut u8) -> Result<()>,
) -> Result<()> {
    loop {
        let (ptrs, strides, n) = walk.run();
        let (choices, choice_strides) = (&ptrs[1..=count], &strides[1..=count]);
        for i in 0..n as isize {
            // SAFETY: within the run; the choice exists.
            unsafe {
                let mut choice = ptrs[0]
                    .offset(i * strides[0])
                    .cast::<isize>()
                    .read_unaligned();
                if choice as usize >= count {
                    choice = match mode {
                        ClipMode::Raise => {
                            return Err(Error::value("invalid entry in choice array"));
                        }
                        ClipMode::Wrap => choice.rem_euclid(count as isize),
                        ClipMode::Clip => choice.clamp(0, count as isize - 1),
                    };
                }
                let choice = choice as usize;
                copy(
                    choice,
                    choices[choice].offset(i * choice_strides[choice]),
                    ptrs[count + 1].offset(i * strides[count + 1]),
                )?;
            }
        }
        if !walk.advance() {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;
    use ClipMode::{Clip, Raise, Wrap};

    /// `[[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]`, one array for each row.
    fn rows() -> [RawArray; 3] {
        const ROWS: [i64; 12] = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23];
        [0, 4, 8].map(|start| view(&ROWS[start..start + 4], &[4]))
    }

    fn choose_new(index: &RawArray, choices: &[RawArray], mode: ClipMode) -> Result<Allocated> {
        // SAFETY: valid arrays.
        let result = unsafe { choose(index, choices, &DType::of::<i64>(), None, mode)? };
        Ok(result.expect("a new array"))
    }

    #[test]
    fn elements_come_from_their_choice() {
        let index = view(&[2i8, 0, 1, 0], &[4]);
        let result = choose_new(&index, &rows(), Raise).unwrap();
        assert_array(&result, &[4], &[8], [20, 1, 12, 3]);
        let index = view(&[2isize, 0, 1, 0, 1, 1, 1, 1], &[2, 4]);
        let [first, _, last] = rows();
        let first = awkward(&first);
        let choices = [first.0.clone(), view(&[-1.0], &[]), last];
        let result = choose_new(&index, &choices, Raise).unwrap();
        let expected = [20, 1, -1, 3, -1, -1, -1, -1];
        assert_array(&result, &[2, 4], &[32, 8], expected);
        let nothing = choose_new(&view::<isize>(&[], &[0, 4]), &rows(), Raise).unwrap();
        assert_array(&nothing, &[0, 4], &[0, 0], []);
    }

    #[test]
    fn indices_without_a_choice() {
        let index = view(&[3isize, 7, -1, -5], &[4]);
        let result = choose_new(&index, &rows(), Wrap).unwrap();
        assert_array(&result, &[4], &[8], [0, 11, 22, 13]);
        let result = choose_new(&index, &rows(), Clip).unwrap();
        assert_array(&result, &[4], &[8], [20, 21, 2, 3]);
        for bad in [3, -1] {
            assert_eq!(
                message(choose_new(&view(&[0, bad], &[2, 1]), &rows(), Raise)),
                (ErrorKind::Value, "invalid entry in choice array".into())
            );
        }
    }

    #[test]
    fn existing_arrays_as_output() {
        let index = view(&[2isize, 0, 1, 0], &[4]);
        let into = |index: &RawArray, out: &RawArray, mode| {
            // SAFETY: valid arrays.
            unsafe { choose(index, &rows(), &DType::of::<i64>(), Some(out), mode) }
                .map(|result| assert!(result.is_none()))
        };
        for mode in [Raise, Wrap, Clip] {
            both_ways(&zeros(&[4]), |out| {
                into(&index, out, mode).unwrap();
                assert_eq!(values::<i64>(out), [20, 1, 12, 3]);
            });
            let mut data = [0f32; 4];
            into(&index, &view_mut(&mut data, &[4]), mode).unwrap();
            assert_eq!(data, [20.0, 1.0, 12.0, 3.0]);
        }
        let out = arange(&[4]);
        assert!(into(&view(&[2isize, 0, 1, 9], &[4]), &out, Raise).is_err());
        assert_eq!(values::<i64>(&out), [0, 1, 2, 3]);
        assert_eq!(
            message(into(&index, &zeros(&[3]), Raise)),
            (
                ErrorKind::Type,
                "choose: invalid shape for output array.".into()
            )
        );
        assert_eq!(
            message(into(&index, &read_only(&out), Raise)).1,
            "output array is read-only"
        );
    }

    #[test]
    fn output_that_overlaps_with_a_choice() {
        // a = np.arange(4); np.choose([1, 0, 1, 0], [a[::-1], 100], out=a, mode='clip')
        let a = arange(&[4]);
        let dtype = &a.dtype;
        let data = a.data.wrapping_add(24);
        let reversed = RawArray::new(data, &[4], &[-8], dtype.clone(), true);
        let index = view(&[1isize, 0, 1, 0], &[4]);
        let choices = [reversed, view(&[100i64], &[])];
        // SAFETY: valid arrays.
        unsafe { choose(&index, &choices, dtype, Some(&a), Clip).unwrap() };
        assert_eq!(values::<i64>(&a), [100, 2, 100, 0]);
    }

    #[test]
    fn errors() {
        let zero = view(&[0isize], &[1]);
        let one = || view(&[1i64], &[]);
        assert_eq!(
            message(choose_new(&zero, &[], Raise)).1,
            "0-length sequence."
        );
        let index = view(&[0isize, 1, 1], &[3]);
        assert_eq!(
            message(choose_new(&index, &[view(&[0i64, 1], &[2]), one()], Raise)).1,
            "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with \
             shape (2,) and arg 2 with shape (3,)."
        );
        assert_eq!(
            message(choose_new(&view(&[1.5], &[1]), &rows(), Raise)).1,
            "Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'"
        );
        // The index counts as well.
        assert_eq!(
            message(choose_new(&zero, &vec![one(); 64], Raise)).1,
            "Need at least 0 and at most 64 array objects."
        );
        assert_eq!(
            message(choose_new(&view(&[0isize], &[1; 33]), &[one()], Raise)),
            (
                ErrorKind::Runtime,
                "this function only supports up to 32 dimensions but the array has 33.".into()
            )
        );
    }
}
