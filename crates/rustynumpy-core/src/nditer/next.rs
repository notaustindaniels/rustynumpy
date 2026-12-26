//! Advancing the iterator (`nditer_templ.c.src`).
//!
//! As in NumPy there are several versions of the same function: the common
//! numbers of axes and operands are constants in some of them, which lets the
//! compiler unroll the loops. The one that fits is chosen once, whenever the
//! iterator changes in a way that matters.

use super::NdIter;
use super::construct::too_large;
use super::state::{INDEX, ItFlags, SHAPE, STRIDES, State, axis_words};
use crate::error::{Error, Result};

/// Advances an iterator, see [`NdIter::iternext`].
///
/// # Safety
/// The function must be the one that [`State::choose_advance`] chose for this
/// iterator, and the operands must be valid as described for [`NdIter::new`].
pub(super) type AdvanceFn = unsafe fn(&mut State) -> Result<bool>;

/// Stands for any number of axes or operands.
const ANY: usize = usize::MAX;

const PLAIN: u32 = 0;
const INDEXED: u32 = ItFlags::HASINDEX.0;
const EXTERNAL: u32 = ItFlags::EXLOOP.0;
const RANGED: u32 = ItFlags::RANGE.0;
const RANGED_INDEXED: u32 = RANGED | INDEXED;

impl State {
    /// Chooses the function that advances the iterator (`NpyIter_GetIterNext`).
    /// Must be called after changes to the flags, the axes or the iteration
    /// size.
    pub(super) fn choose_advance(&mut self) {
        self.advance = if self.itersize < 0 {
            advance_too_large
        } else if self.itflags.contains(ItFlags::DELAYBUF) {
            advance_without_buffers
        } else if self.itflags.contains(ItFlags::ONEITERATION) {
            advance_single
        } else if self.itflags.contains(ItFlags::BUFFER) {
            match (self.itflags.contains(ItFlags::REDUCE), self.nop) {
                (false, 1) => advance_buffered::<1>,
                (false, 2) => advance_buffered::<2>,
                (false, _) => advance_buffered::<ANY>,
                (true, 1) => advance_reduction::<1>,
                (true, 2) => advance_reduction::<2>,
                (true, 3) => advance_reduction::<3>,
                (true, 4) => advance_reduction::<4>,
                (true, _) => advance_reduction::<ANY>,
            }
        } else {
            match self.layout_flags() {
                PLAIN => for_ndim::<PLAIN>(self.ndim, self.nop),
                INDEXED => for_ndim::<INDEXED>(self.ndim, self.nop),
                EXTERNAL => for_ndim::<EXTERNAL>(self.ndim, self.nop),
                RANGED => for_ndim::<RANGED>(self.ndim, self.nop),
                RANGED_INDEXED => for_ndim::<RANGED_INDEXED>(self.ndim, self.nop),
                _ => advance_impossible,
            }
        };
    }

    fn layout_flags(&self) -> u32 {
        (self.itflags & (ItFlags::HASINDEX | ItFlags::EXLOOP | ItFlags::RANGE)).0
    }

    #[cold]
    fn impossible_combination(&self) -> Error {
        Error::value(format!(
            "GetIterNext internal iterator error - unexpected itflags/ndim/nop combination \
             ({:04x}/{}/{})",
            self.layout_flags(),
            self.ndim,
            self.nop
        ))
    }

    /// Stores the position along every axis into the entries for the original
    /// axes.
    pub(super) fn current_multi_index(&self, out: &mut [isize]) {
        for (axis, &p) in self.perm.iter().enumerate() {
            let index = self.axes.index(axis);
            // Negative entries are for axes that are walked backwards.
            if p < 0 {
                out[(self.ndim as isize + p as isize) as usize] = self.axes.shape(axis) - index - 1;
            } else {
                out[self.ndim - 1 - p as usize] = index;
            }
        }
    }

    /// How many elements are left along the innermost axis before the range ends.
    /// Such an iterator can only get an external loop later on. In NumPy that has
    /// the whole axis, and goes beyond the array if the range does not start at 0.
    pub(super) fn rest_of_axis(&self) -> isize {
        let rest = self.axes.shape(0) - self.axes.index(0);
        rest.min(self.iterend - self.iterindex).max(0)
    }

    /// Moves to a position in the order of iteration without looking at buffers
    /// (`npyiter_goto_iterindex`).
    pub(super) fn seek(&mut self, iterindex: isize) {
        self.iterindex = iterindex;
        self.data_ptrs.copy_from_slice(&self.reset_ptrs);
        let nstrides = self.nstrides();
        let mut rest = iterindex;
        for axis in 0..self.ndim.max(1) {
            // An axis of length 0 is never divided by: then `iterindex` is 0.
            let index = if rest == 0 {
                0
            } else {
                rest % self.axes.shape(axis)
            };
            if rest != 0 {
                rest /= self.axes.shape(axis);
            }
            self.axes.set_index(axis, index);
            if index != 0 {
                let strides = &self.axes.strides(axis)[..nstrides];
                for (ptr, &stride) in self.data_ptrs.iter_mut().zip(strides) {
                    *ptr = ptr.wrapping_offset(index.wrapping_mul(stride));
                }
            }
        }
        if let Some(buffers) = &mut self.buffers {
            buffers.core_offset = iterindex % buffers.core_size;
        }
    }
}

impl NdIter {
    /// Fails if this iterator can be built but not iterated: if it is too large,
    /// or if it does without buffers and the external loop was enabled for a
    /// range, unless there is just one inner loop. NumPy finds out when it looks
    /// for the function that advances the iterator (`NpyIter_GetIterNext`), and
    /// `np.nditer` does that after every change.
    pub fn check_iterable(&self) -> Result<()> {
        let state = &*self.state;
        if state.itersize < 0 {
            return Err(too_large());
        }
        let is_plain = !state
            .itflags
            .intersects(ItFlags::ONEITERATION | ItFlags::BUFFER);
        if is_plain && state.layout_flags() == RANGED | EXTERNAL {
            return Err(state.impossible_combination());
        }
        Ok(())
    }
}

fn for_ndim<const KIND: u32>(ndim: usize, nop: usize) -> AdvanceFn {
    match ndim {
        1 => for_nop::<KIND, 1>(nop),
        2 => for_nop::<KIND, 2>(nop),
        _ => for_nop::<KIND, ANY>(nop),
    }
}

fn for_nop<const KIND: u32, const NDIM: usize>(nop: usize) -> AdvanceFn {
    match nop {
        1 => advance_axes::<KIND, NDIM, 1>,
        2 => advance_axes::<KIND, NDIM, 2>,
        _ => advance_axes::<KIND, NDIM, ANY>,
    }
}

/// Iterates without buffers. `KIND` has the flags that make a difference.
unsafe fn advance_axes<const KIND: u32, const NDIM: usize, const NOP: usize>(
    iter: &mut State,
) -> Result<bool> {
    if KIND & RANGED != 0 {
        iter.iterindex += 1;
        if iter.iterindex >= iter.iterend {
            return Ok(false);
        }
    }
    let mut ndim = if NDIM == ANY { iter.ndim } else { NDIM };
    let nop = if NOP == ANY { iter.nop } else { NOP };
    let nstrides = nop + (KIND & INDEXED != 0) as usize;
    let step = axis_words(nop);
    let ptrs = iter.data_ptrs.as_mut_ptr();
    let mut axis = iter.axes.as_mut_ptr();
    // SAFETY: There is a pointer for each operand and for the index. The table of
    // axes has `max(ndim, 1)` rows of `step` words. With an external loop at least
    // two of them are in use: with a single one, one inner loop covers everything,
    // and `advance_single` is chosen.
    unsafe {
        if KIND & EXTERNAL != 0 {
            axis = axis.add(step);
            ndim -= 1;
        }
        let advance = |axis: *mut isize| {
            *axis.add(INDEX) += 1;
            for i in 0..nstrides {
                let ptr = ptrs.add(i);
                *ptr = (*ptr).wrapping_offset(*axis.add(STRIDES + i));
            }
            *axis.add(INDEX) < *axis.add(SHAPE)
        };
        if advance(axis) {
            return Ok(true);
        }
        for _ in 1..ndim {
            // Back to the start of this axis, and on along the next one.
            *axis.add(INDEX) = 0;
            let shape = *axis.add(SHAPE);
            for i in 0..nstrides {
                let ptr = ptrs.add(i);
                *ptr = (*ptr)
                    .wrapping_offset(shape.wrapping_mul(*axis.add(STRIDES + i)).wrapping_neg());
            }
            axis = axis.add(step);
            if advance(axis) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Iterates through buffers, for iterators without a reduction.
unsafe fn advance_buffered<const NOP: usize>(iter: &mut State) -> Result<bool> {
    let nop = if NOP == ANY { iter.nop } else { NOP };
    if let Some(buffers) = &mut iter.buffers {
        if iter.itflags.contains(ItFlags::EXLOOP) {
            iter.iterindex += buffers.size;
        } else {
            iter.iterindex += 1;
            if iter.iterindex < buffers.iterend {
                step(&mut buffers.user_ptrs[..nop], &buffers.strides[..nop]);
                return Ok(true);
            }
        }
    }
    // SAFETY: forwarded.
    unsafe { next_buffers(iter, false) }
}

#[inline(always)]
fn step(ptrs: &mut [*mut u8], strides: &[isize]) {
    for (ptr, &stride) in ptrs.iter_mut().zip(strides) {
        *ptr = ptr.wrapping_offset(stride);
    }
}

/// Iterates through buffers in a double loop for reductions.
unsafe fn advance_reduction<const NOP: usize>(iter: &mut State) -> Result<bool> {
    let nop = if NOP == ANY { iter.nop } else { NOP };
    if let Some(buffers) = &mut iter.buffers {
        if iter.itflags.contains(ItFlags::EXLOOP) {
            iter.iterindex += buffers.size;
        } else {
            iter.iterindex += 1;
            if iter.iterindex < buffers.iterend {
                step(&mut buffers.user_ptrs[..nop], &buffers.strides[..nop]);
                return Ok(true);
            }
        }
        buffers.reduce_pos += 1;
        let ptrs = &mut buffers.user_ptrs[..nop];
        if buffers.reduce_pos < buffers.outer_size {
            for (ptr, op) in ptrs.iter_mut().zip(&mut buffers.ops) {
                op.outer_ptr = op.outer_ptr.wrapping_offset(op.outer_stride);
                *ptr = op.outer_ptr;
            }
            buffers.iterend = iter.iterindex + buffers.size;
            return Ok(true);
        }
        // Lets `fill_buffers` see which operands do not move.
        ptrs.copy_from_slice(&iter.data_ptrs[..nop]);
    }
    // SAFETY: forwarded.
    unsafe { next_buffers(iter, true) }
}

/// Writes the buffers back and fills them again.
unsafe fn next_buffers(iter: &mut State, reuse: bool) -> Result<bool> {
    // SAFETY: the caller vouches for the operands. The axes are still at the start
    // of the buffers.
    if let Err(error) = unsafe { iter.flush_buffers() } {
        iter.clear_buffers();
        return Err(error);
    }
    if iter.iterindex >= iter.iterend {
        if let Some(buffers) = &mut iter.buffers {
            buffers.size = 0;
        }
        return Ok(false);
    }
    iter.seek(iter.iterindex);
    // SAFETY: as above.
    unsafe { iter.fill_buffers(reuse)? };
    Ok(true)
}

/// For iterators with a single element or inner loop.
pub(super) unsafe fn advance_single(_: &mut State) -> Result<bool> {
    Ok(false)
}

unsafe fn advance_too_large(_: &mut State) -> Result<bool> {
    Err(too_large())
}

unsafe fn advance_impossible(iter: &mut State) -> Result<bool> {
    Err(iter.impossible_combination())
}

/// `np.nditer` has no value to offer in this state, but would let the iterator
/// advance without buffers to copy to.
unsafe fn advance_without_buffers(_: &mut State) -> Result<bool> {
    Err(Error::value(
        "Iterator construction used delayed buffer allocation, and no reset has been done yet",
    ))
}
