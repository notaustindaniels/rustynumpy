//! Loops over indices into a single axis: checking them, turning them into
//! positions, and copying the elements there (`check_and_adjust_index` in
//! `common.h`, `npy_fasttake_impl` in `item_selection.c`, `mapiter_trivial_get`
//! and `mapiter_trivial_set` in `lowlevel_strided_loops.c.src`).

use crate::dims::index_out_of_bounds;
use crate::error::{Error, Result};

/// The distance between indices that are next to each other.
pub(super) const INTP: isize = size_of::<isize>() as isize;

/// What to do about indices that are out of bounds (`NPY_CLIPMODE`). Loops are
/// compiled for each rule; [`with_rule`] picks the right one.
pub(super) trait Rule: Copy {
    /// The position an index refers to on an axis of length `len`, or `None` if
    /// the index is an error.
    fn position(self, index: isize, len: isize) -> Option<isize>;
}

/// Negative indices count from the end. Any beyond either end are errors.
#[derive(Clone, Copy)]
pub(super) struct Raise;

/// Indices beyond the ends start over from the other one. The axis must not be
/// empty.
#[derive(Clone, Copy)]
pub(super) struct Wrap;

/// Indices beyond the ends refer to the first or last position, negative ones to
/// the first. The axis must not be empty.
#[derive(Clone, Copy)]
pub(super) struct Clip;

impl Rule for Raise {
    #[inline(always)]
    fn position(self, index: isize, len: isize) -> Option<isize> {
        // The processor cannot predict the signs, so do not branch on them.
        let position = index + (len & (index >> (isize::BITS - 1)));
        ((position as usize) < len as usize).then_some(position)
    }
}

impl Rule for Wrap {
    #[inline(always)]
    fn position(self, index: isize, len: isize) -> Option<isize> {
        if (index as usize) < len as usize {
            return Some(index);
        }
        // Hardly any index is further away than this, which saves a division.
        let next = if index < 0 { index + len } else { index - len };
        Some(if (next as usize) < len as usize {
            next
        } else {
            wrap_around(index, len)
        })
    }
}

/// Not part of the loop, because divisions occupy registers that it needs.
#[cold]
#[inline(never)]
fn wrap_around(index: isize, len: isize) -> isize {
    index.rem_euclid(len)
}

impl Rule for Clip {
    #[inline(always)]
    fn position(self, index: isize, len: isize) -> Option<isize> {
        Some(index.min(len - 1).max(0))
    }
}

/// Compiles `$body` for each [`Rule`], bound to `$rule`, and runs the one for
/// `$mode`.
macro_rules! with_rule {
    ($mode:expr, $rule:ident => $body:expr) => {
        match $mode {
            $crate::flags::ClipMode::Raise => {
                let $rule = $crate::index::indices::Raise;
                $body
            }
            $crate::flags::ClipMode::Wrap => {
                let $rule = $crate::index::indices::Wrap;
                $body
            }
            $crate::flags::ClipMode::Clip => {
                let $rule = $crate::index::indices::Clip;
                $body
            }
        }
    };
}
pub(super) use with_rule;

/// Items at regular distances.
#[derive(Clone, Copy)]
pub(super) struct Line {
    pub data: *mut u8,
    pub stride: isize,
}

impl Line {
    /// The address of an item.
    #[inline(always)]
    pub fn item(self, i: isize) -> *mut u8 {
        self.data.wrapping_offset(i.wrapping_mul(self.stride))
    }
}

/// An axis that indices refer to.
#[derive(Clone, Copy)]
pub(super) struct Axis {
    pub items: Line,
    pub len: isize,
    /// Which axis it is, for error messages.
    pub number: Option<usize>,
}

/// Goes through `n` indices and items of `other`, and calls `copy(from, to)` for
/// each pair: from the axis to `other`, or the other way around if `SET`. Stops at
/// the first index that is an error.
///
/// Items of `size` bytes without gaps get a loop of their own if `size` is known
/// to the compiler. It keeps everything it needs in registers only because this is
/// not inlined into functions that have more to do.
///
/// # Safety
/// The indices must be readable and aligned. `copy` must accept all items of the
/// axis and `n` items of `other`.
#[inline(never)]
pub(super) unsafe fn copy_indexed<R: Rule, const SET: bool>(
    rule: R,
    indices: Line,
    n: usize,
    axis: Axis,
    other: Line,
    size: isize,
    copy: impl Fn(*const u8, *mut u8) -> Result<()>,
) -> Result<()> {
    #[inline(always)]
    unsafe fn run<R: Rule, const SET: bool>(
        rule: R,
        indices: Line,
        n: usize,
        axis: Axis,
        other: Line,
        copy: impl Fn(*const u8, *mut u8) -> Result<()>,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: forwarded.
            let index = unsafe { indices.item(i).cast::<isize>().read() };
            let Some(position) = rule.position(index, axis.len) else {
                return Err(index_out_of_bounds(index, axis.len, axis.number));
            };
            let (selected, other) = (axis.items.item(position), other.item(i));
            if SET {
                copy(other, selected)?;
            } else {
                copy(selected, other)?;
            }
        }
        Ok(())
    }
    let line = |line: Line, stride: isize| Line { stride, ..line };
    // SAFETY: forwarded; the strides are the same.
    unsafe {
        if indices.stride == INTP && axis.items.stride == size && other.stride == size {
            let items = line(axis.items, size);
            let axis = Axis { items, ..axis };
            run::<R, SET>(rule, line(indices, INTP), n, axis, line(other, size), copy)
        } else {
            run::<R, SET>(rule, indices, n, axis, other, copy)
        }
    }
}

/// Checks a run of indices into an axis of length `len`.
///
/// # Safety
/// The run must be readable and aligned.
#[inline]
pub(super) unsafe fn check_run(
    indices: Line,
    n: usize,
    len: isize,
    axis: Option<usize>,
) -> Result<()> {
    // SAFETY: within the run.
    let at = |i: usize| unsafe { indices.item(i as isize).cast::<isize>().read() };
    // Blocks without a branch per index can be vectorised.
    const BLOCK: usize = 128;
    let mut start = 0;
    while start < n {
        let end = (start + BLOCK).min(n);
        // Bad indices make one of these negative. So do some good ones if the
        // axis is so long that the sum overflows.
        let mut signs = 0;
        for i in start..end {
            let index = at(i);
            signs |= index.wrapping_add(len) | (len - 1).wrapping_sub(index);
        }
        if signs < 0
            && let Some(index) = (start..end).map(at).find(|&index| is_beyond(index, len))
        {
            return Err(index_out_of_bounds(index, len, axis));
        }
        start = end;
    }
    Ok(())
}

fn is_beyond(index: isize, len: isize) -> bool {
    Raise.position(index, len).is_none()
}

/// Adds how far indices are from position 0, in bytes, to `offsets`.
///
/// This checks the indices as it reads them, whether or not [`check_run`] has done that before.
/// In between, someone else may have changed them: another thread, or the host while it converted
/// an object.
///
/// # Safety
/// The indices must be readable and aligned.
#[inline]
pub(super) unsafe fn add_offsets(
    indices: Line,
    len: isize,
    axis: Option<usize>,
    stride: isize,
    offsets: &mut [isize],
) -> Result<()> {
    // SAFETY: within the run.
    let at = |i: usize| unsafe { indices.item(i as isize).cast::<isize>().read() };
    let mut signs = 0;
    for (i, offset) in offsets.iter_mut().enumerate() {
        let index = at(i);
        let position = index.wrapping_add(len & (index >> (isize::BITS - 1)));
        // One of these is negative if the index is out of bounds.
        signs |= position | (len - 1).wrapping_sub(position);
        *offset = offset.wrapping_add(position.wrapping_mul(stride));
    }
    match signs < 0 {
        true => Err((0..offsets.len())
            .map(at)
            .find(|&index| is_beyond(index, len))
            .map_or_else(changed, |index| index_out_of_bounds(index, len, axis))),
        false => Ok(()),
    }
}

#[cold]
fn changed() -> Error {
    Error::index("an index changed while it was used")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(indices: &[isize], step: usize) -> Line {
        Line {
            data: indices.as_ptr() as *mut u8,
            stride: step as isize * INTP,
        }
    }

    #[test]
    fn bounds() {
        for len in [0, 1, 5, isize::MAX] {
            for index in [isize::MIN, -len - 1, -len, -1, 0, len - 1, len, isize::MAX] {
                let expected = if (0..len).contains(&index) {
                    Some(index)
                } else if index < 0 && index >= -len {
                    Some(index + len)
                } else {
                    None
                };
                assert_eq!(Raise.position(index, len), expected, "{index} {len}");
                // SAFETY: a run of one index.
                let checked = unsafe { check_run(line(&[index], 1), 1, len, None) };
                assert_eq!(checked.is_ok(), expected.is_some(), "{index} {len}");
                let mut offset = [100];
                // SAFETY: as above.
                let added = unsafe { add_offsets(line(&[index], 1), len, None, -8, &mut offset) };
                assert_eq!(added.is_ok(), expected.is_some(), "{index} {len}");
                if let Some(position) = expected {
                    assert_eq!(offset[0], position.wrapping_mul(-8).wrapping_add(100));
                }
            }
        }
    }

    #[test]
    fn beyond_the_ends() {
        let positions = |rule: fn(isize) -> Option<isize>| {
            [isize::MIN, -4, -3, -1, 0, 2, 3, 7, isize::MAX].map(|index| rule(index).unwrap())
        };
        // The same as `index % 3` in Python.
        let wrapped = positions(|index| Wrap.position(index, 3));
        assert_eq!(wrapped, [1, 2, 0, 2, 0, 2, 0, 1, 1]);
        let clipped = positions(|index| Clip.position(index, 3));
        assert_eq!(clipped, [0, 0, 0, 0, 0, 2, 2, 2, 2]);
    }

    /// Copies to and from an axis of ten bytes, in every combination of gaps.
    #[test]
    fn copying_both_ways() {
        let indices: [isize; 8] = [1, 7, -1, 7, 0, 7, 9, 7];
        let copy = |from: *const u8, to: *mut u8| {
            // SAFETY: the test passes valid bytes.
            unsafe { to.write(from.read()) };
            Ok(())
        };
        for step in [1, 2] {
            for (stride, gap) in [(1, 1), (-1, 1), (1, 3), (2, 1)] {
                let mut axis: Vec<u8> = (0..20).collect();
                let first = if stride < 0 { 9 } else { 0 };
                let items = Line {
                    data: axis.as_mut_ptr().wrapping_add(first),
                    stride,
                };
                let item = |position: isize| (first as isize + position * stride) as u8;
                let axis_of = |len| Axis {
                    items,
                    len,
                    number: Some(2),
                };
                let n = indices.len() / step;
                let expected = |i: usize| {
                    let index = indices[i * step];
                    item(if index < 0 { index + 10 } else { index })
                };
                let mut out = vec![0u8; n * gap];
                let other = Line {
                    data: out.as_mut_ptr(),
                    stride: gap as isize,
                };
                // SAFETY: all of it is within the arrays.
                unsafe {
                    let indices = line(&indices, step);
                    let axis = axis_of(10);
                    copy_indexed::<_, false>(Raise, indices, n, axis, other, 1, copy).unwrap();
                    assert!((0..n).all(|i| out[i * gap] == expected(i)));
                    let bad =
                        copy_indexed::<_, false>(Raise, indices, n, axis_of(5), other, 1, copy);
                    let first_bad = if step == 1 { 7 } else { 9 };
                    assert_eq!(
                        bad.unwrap_err().message(),
                        format!("index {first_bad} is out of bounds for axis 2 with size 5")
                    );
                    out.iter_mut()
                        .zip(100..)
                        .for_each(|(out, value)| *out = value);
                    copy_indexed::<_, true>(Raise, indices, n, axis, other, 1, copy).unwrap();
                }
                // The last value for a position counts.
                for i in 0..n {
                    let last = (i..n).rfind(|&j| expected(j) == expected(i)).unwrap();
                    assert_eq!(axis[expected(i) as usize], out[last * gap]);
                }
            }
        }
    }
}
