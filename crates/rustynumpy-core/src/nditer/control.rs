//! Moving the iterator and changing its axes (`nditer_api.c`).

use super::NdIter;
use super::axes::original_axis;
use super::construct::too_large;
use super::state::{ItFlags, OpItFlags, State};
use crate::error::{Error, Result};

/// Positions outside of the range that was asked for.
fn index_error(message: &'static str) -> Error {
    Error::index(message)
}

impl NdIter {
    /// Goes back to the start (`NpyIter_Reset`). Buffers are written back first,
    /// and allocated if that was delayed.
    pub fn reset(&mut self) -> Result<()> {
        let iter = &mut *self.state;
        if iter.itflags.contains(ItFlags::DELAYBUF) {
            iter.allocate_delayed_buffers()?;
        } else if let Some(buffers) = &iter.buffers {
            // Nothing to do if it is there already. Single elements can also start in
            // the middle of the buffers, but an external loop has all of them. (NumPy
            // makes no difference, so that a loop can go beyond the buffers.)
            let is_loop_start = iter.iterindex == buffers.iterend - buffers.size;
            if iter.iterindex == iter.iterstart
                && buffers.size > 0
                && buffers.loop_end() <= iter.iterend
                && (is_loop_start || !iter.itflags.contains(ItFlags::EXLOOP))
            {
                return Ok(());
            }
            // SAFETY: `NdIter::new` requires the operands to be valid.
            unsafe { iter.flush_buffers()? };
        }
        iter.restart(iter.iterstart)
    }

    /// Goes back to the start and replaces the data pointers of all operands that
    /// have elements (`NpyIter_ResetBasePointers`).
    ///
    /// # Safety
    /// The pointers to operands with elements must be valid for the same accesses
    /// as the data pointers of these operands, and equally aligned.
    pub unsafe fn reset_base_pointers(&mut self, pointers: &[*mut u8]) -> Result<()> {
        let iter = &mut *self.state;
        assert_eq!(pointers.len(), iter.nop, "one pointer per operand");
        if iter.itflags.contains(ItFlags::DELAYBUF) {
            iter.allocate_delayed_buffers()?;
        } else {
            // SAFETY: the previous operands are valid as well.
            unsafe { iter.flush_buffers()? };
        }
        for (iop, base) in pointers.iter().enumerate() {
            if !iter.is_replaced(iop) {
                iter.reset_ptrs[iop] = base.wrapping_offset(iter.base_offsets[iop]);
            }
        }
        iter.restart(iter.iterstart)
    }

    /// Restricts the iteration to the elements `start..end` in the order of
    /// iteration, and goes to the first one (`NpyIter_ResetToIterIndexRange`).
    pub fn reset_to_iter_index_range(&mut self, start: isize, end: isize) -> Result<()> {
        let iter = &mut *self.state;
        if !iter.itflags.contains(ItFlags::RANGE) {
            return Err(Error::value(
                "Cannot call ResetToIterIndexRange on an iterator without requesting ranged iteration \
                 support in the constructor",
            ));
        }
        if start < 0 || end > iter.itersize {
            if iter.itersize < 0 {
                return Err(too_large());
            }
            return Err(Error::value(format!(
                "Out-of-bounds range [{start}, {end}) passed to ResetToIterIndexRange"
            )));
        }
        if end < start {
            return Err(Error::value(format!(
                "Invalid range [{start}, {end}) passed to ResetToIterIndexRange"
            )));
        }
        iter.iterstart = start;
        iter.iterend = end;
        self.reset()
    }

    /// Moves to an element by its index along every axis
    /// (`NpyIter_GotoMultiIndex`).
    pub fn goto_multi_index(&mut self, multi_index: &[isize]) -> Result<()> {
        let iter = &mut *self.state;
        if !iter.itflags.contains(ItFlags::HASMULTIINDEX) {
            return Err(Error::value(
                "Cannot call GotoMultiIndex on an iterator without requesting a multi-index in the \
                 constructor",
            ));
        }
        if iter.itflags.contains(ItFlags::BUFFER) {
            return Err(Error::value(
                "Cannot call GotoMultiIndex on an iterator which is buffered",
            ));
        }
        if iter.itflags.contains(ItFlags::EXLOOP) {
            return Err(Error::value(
                "Cannot call GotoMultiIndex on an iterator which has the flag EXTERNAL_LOOP",
            ));
        }
        if multi_index.len() != iter.ndim {
            return Err(Error::value("Wrong number of indices"));
        }
        let mut iterindex = 0isize;
        let mut factor = 1isize;
        for axis in 0..iter.ndim {
            let shape = iter.axes.shape(axis);
            let (original, flipped) = original_axis(&iter.perm, axis, iter.ndim);
            let mut index = multi_index[original as usize];
            if flipped {
                index = shape.wrapping_sub(index).wrapping_sub(1);
            }
            if !(0..shape).contains(&index) {
                return Err(index_error(
                    "Iterator GotoMultiIndex called with an out-of-bounds multi-index",
                ));
            }
            iterindex = iterindex.wrapping_add(factor.wrapping_mul(index));
            factor = factor.wrapping_mul(shape);
        }
        if iterindex < iter.iterstart || iterindex >= iter.iterend {
            if iter.itersize < 0 {
                return Err(too_large());
            }
            return Err(index_error(
                "Iterator GotoMultiIndex called with a multi-index outside the restricted iteration range",
            ));
        }
        iter.seek(iterindex);
        Ok(())
    }

    /// Moves to an element by its flat index, if the iterator tracks one
    /// (`NpyIter_GotoIndex`).
    pub fn goto_index(&mut self, flat_index: isize) -> Result<()> {
        let iter = &mut *self.state;
        if !iter.itflags.contains(ItFlags::HASINDEX) {
            return Err(Error::value(
                "Cannot call GotoIndex on an iterator without requesting a C or Fortran index in the \
                 constructor",
            ));
        }
        if iter.itflags.contains(ItFlags::BUFFER) {
            return Err(Error::value(
                "Cannot call GotoIndex on an iterator which is buffered",
            ));
        }
        if iter.itflags.contains(ItFlags::EXLOOP) {
            return Err(Error::value(
                "Cannot call GotoIndex on an iterator which has the flag EXTERNAL_LOOP",
            ));
        }
        if flat_index < 0 || flat_index >= iter.itersize {
            return Err(index_error(
                "Iterator GotoIndex called with an out-of-bounds index",
            ));
        }
        let mut iterindex = 0;
        let mut factor = 1;
        for axis in 0..iter.ndim {
            let shape = iter.axes.shape(axis);
            let index = match iter.axes.strides(axis)[iter.nop] {
                0 => 0,
                stride if stride < 0 => shape - (flat_index / -stride) % shape - 1,
                stride => (flat_index / stride) % shape,
            };
            iterindex += factor * index;
            factor *= shape;
        }
        if iterindex < iter.iterstart || iterindex >= iter.iterend {
            return Err(index_error(
                "Iterator GotoIndex called with an index outside the restricted iteration range.",
            ));
        }
        iter.seek(iterindex);
        Ok(())
    }

    /// Moves to an element by its position in the order of iteration
    /// (`NpyIter_GotoIterIndex`).
    pub fn goto_iter_index(&mut self, iterindex: isize) -> Result<()> {
        let iter = &mut *self.state;
        if iter.itflags.contains(ItFlags::EXLOOP) {
            return Err(Error::value(
                "Cannot call GotoIterIndex on an iterator which has the flag EXTERNAL_LOOP",
            ));
        }
        if iterindex < iter.iterstart || iterindex >= iter.iterend {
            if iter.itersize < 0 {
                return Err(too_large());
            }
            return Err(index_error(
                "Iterator GotoIterIndex called with an iterindex outside the iteration range.",
            ));
        }
        if iter.itflags.contains(ItFlags::DELAYBUF) {
            // Only a reset allocates the buffers, and that goes back to the start.
            iter.seek(iterindex);
            return Ok(());
        }
        let is_reduction = iter.itflags.contains(ItFlags::REDUCE);
        if let Some(buffers) = &mut iter.buffers {
            if !is_reduction
                && (buffers.iterend - buffers.size..buffers.iterend).contains(&iterindex)
            {
                let delta = iterindex - iter.iterindex;
                for (ptr, &stride) in buffers.user_ptrs.iter_mut().zip(&buffers.strides) {
                    *ptr = ptr.wrapping_offset(delta.wrapping_mul(stride));
                }
                iter.iterindex = iterindex;
                return Ok(());
            }
            // SAFETY: `NdIter::new` requires the operands to be valid.
            unsafe { iter.flush_buffers()? };
        }
        iter.restart(iterindex)
    }

    /// The position in the order of iteration (`NpyIter_GetIterIndex`).
    pub fn iter_index(&self) -> isize {
        let iter = &*self.state;
        if iter.itflags.intersects(ItFlags::RANGE | ItFlags::BUFFER) {
            return iter.iterindex;
        }
        (0..iter.ndim).rev().fold(0, |iterindex: isize, axis| {
            iterindex
                .wrapping_mul(iter.axes.shape(axis))
                .wrapping_add(iter.axes.index(axis))
        })
    }

    /// The first position and the end of the iteration
    /// (`NpyIter_GetIterIndexRange`).
    pub fn iter_index_range(&self) -> (isize, isize) {
        (self.state.iterstart, self.state.iterend)
    }

    /// Takes an axis out of the iteration, which then covers only the elements at
    /// its start, and goes back to the start (`NpyIter_RemoveAxis`).
    pub fn remove_axis(&mut self, axis: usize) -> Result<()> {
        let iter = &mut *self.state;
        if !iter.itflags.contains(ItFlags::HASMULTIINDEX) {
            return Err(Error::runtime(
                "Iterator RemoveAxis may only be called if a multi-index is being tracked",
            ));
        }
        if iter.itflags.contains(ItFlags::HASINDEX) {
            return Err(Error::runtime(
                "Iterator RemoveAxis may not be called on an index is being tracked",
            ));
        }
        if iter.itflags.contains(ItFlags::BUFFER) {
            return Err(Error::runtime(
                "Iterator RemoveAxis may not be called on a buffered iterator",
            ));
        }
        if axis >= iter.ndim {
            return Err(Error::value("axis out of bounds in iterator RemoveAxis"));
        }
        // The iterator counts axes from the last one.
        let axis = (iter.ndim - 1 - axis) as i8;
        let find = |perm: &[i8]| perm.iter().position(|&p| p == axis || -1 - p == axis);
        let Some(position) = find(&iter.perm) else {
            return Err(Error::runtime("internal error in iterator perm"));
        };
        if iter.perm[position] < 0 {
            // It is walked backwards. Its first element is the one that counts.
            let last = iter.axes.shape(position) - 1;
            for iop in 0..iter.nop {
                let offset = last.wrapping_mul(iter.axes.strides(position)[iop]);
                iter.base_offsets[iop] = iter.base_offsets[iop].wrapping_add(offset);
                iter.reset_ptrs[iop] = iter.reset_ptrs[iop].wrapping_offset(offset);
            }
        }
        iter.perm.remove(position);
        for p in &mut iter.perm {
            if *p > axis {
                *p -= 1;
            } else if *p < -1 - axis {
                *p += 1;
            }
        }
        iter.axes.move_axes(position + 1, iter.ndim, position);
        iter.ndim -= 1;

        iter.itersize = (0..iter.ndim)
            .try_fold(1isize, |size, axis| size.checked_mul(iter.axes.shape(axis)))
            .unwrap_or(-1);
        iter.iterend = iter.itersize;
        if iter.ndim == 0 {
            iter.axes.set_shape(0, 1);
            iter.axes.strides_mut(0).fill(0);
            iter.itflags |= ItFlags::ONEITERATION;
        }
        iter.replace_empty_operands()?;
        iter.choose_advance();
        self.reset()
    }

    /// Goes back to the start and gives up the multi-index, so that axes can be
    /// merged (`NpyIter_RemoveMultiIndex`).
    pub fn remove_multi_index(&mut self) -> Result<()> {
        self.reset()?;
        let iter = &mut *self.state;
        if iter.itflags.contains(ItFlags::HASMULTIINDEX) {
            if iter.itersize < 0 {
                return Err(too_large());
            }
            iter.coalesce_axes();
            // Merged axes have a new position. NumPy forgets that, and visits the wrong
            // elements if the range does not start at 0.
            let iterindex = iter.iterindex;
            let axes_at = iter.buffers.as_ref().map_or(iterindex, |b| b.start());
            iter.seek(axes_at);
            iter.iterindex = iterindex;
            iter.choose_advance();
        }
        Ok(())
    }

    /// Leaves the inner loop to the caller, and goes back to the start
    /// (`NpyIter_EnableExternalLoop`).
    pub fn enable_external_loop(&mut self) -> Result<()> {
        let iter = &mut *self.state;
        if iter
            .itflags
            .intersects(ItFlags::HASINDEX | ItFlags::HASMULTIINDEX)
        {
            return Err(Error::value(
                "Iterator flag EXTERNAL_LOOP cannot be used if an index or multi-index is being tracked",
            ));
        }
        let flags = iter.itflags & (ItFlags::BUFFER | ItFlags::RANGE | ItFlags::EXLOOP);
        if flags == ItFlags::RANGE | ItFlags::EXLOOP {
            return Err(Error::value(
                "Iterator flag EXTERNAL_LOOP cannot be used with ranged iteration unless buffering is \
                 also enabled",
            ));
        }
        // First of all, because writing the buffers back can fail. An external loop cannot start in
        // the middle of them.
        self.reset()?;
        let iter = &mut *self.state;
        if !flags.contains(ItFlags::EXLOOP) {
            iter.itflags |= ItFlags::EXLOOP;
            if !flags.contains(ItFlags::BUFFER) && iter.itersize == iter.axes.shape(0) {
                iter.itflags |= ItFlags::ONEITERATION;
            }
            iter.choose_advance();
        }
        self.reset()
    }

    /// Makes an independent copy at the same position (`NpyIter_Copy`). It has its
    /// own buffers, which are filled from the operands: what the caller wrote into
    /// the buffers of this iterator is not in there yet.
    pub fn try_clone(&self) -> Result<NdIter> {
        let iter = &*self.state;
        let mut copy = Box::new(State {
            data_ptrs: iter.data_ptrs.clone(),
            axes: iter.axes.clone(),
            buffers: iter
                .buffers
                .as_ref()
                .map(|buffers| Box::new(buffers.without_memory())),
            reset_ptrs: iter.reset_ptrs.clone(),
            base_offsets: iter.base_offsets.clone(),
            perm: iter.perm.clone(),
            op_itflags: iter.op_itflags.clone(),
            dtypes: iter.dtypes.clone(),
            operands: iter.operands.clone(),
            ..*iter
        });
        let is_filled = iter
            .buffers
            .as_ref()
            .is_some_and(|buffers| buffers.size > 0);
        if let Some(buffers) = &mut copy.buffers {
            buffers.size = 0;
        }
        if copy.itflags.contains(ItFlags::BUFFER) && !copy.itflags.contains(ItFlags::DELAYBUF) {
            copy.allocate_buffers()?;
        }
        if is_filled {
            copy.restart(iter.iterindex)?;
        }
        Ok(NdIter { state: copy })
    }

    /// Writes buffers back, and then copies of operands (`NpyIter_Deallocate`).
    ///
    /// An iterator that is dropped without this gives up what it has not written
    /// yet. That is meant for errors: NumPy does the same if there is an exception
    /// when it deallocates an iterator.
    pub fn close(mut self) -> Result<()> {
        self.finish()
    }

    /// Does the same as [`close`](Self::close), but keeps the memory of the buffers,
    /// which something else may still refer to. The iterator cannot be used any more.
    pub fn finish(&mut self) -> Result<()> {
        // SAFETY: `NdIter::new` requires the operands to be valid.
        unsafe {
            self.state.flush_buffers()?;
            if let Some(buffers) = &mut self.state.buffers {
                buffers.size = 0;
            }
            self.state.resolve_write_backs()
        }
    }

    /// Whether an operand is a temporary copy that has to be written back
    /// (`npyiter_has_writeback`), be it by [`close`](Self::close) or by whoever has
    /// [taken](Self::take_allocated) it. `np.nditer` warns when such an iterator is
    /// dropped without having been closed.
    pub fn has_write_back(&self, i: usize) -> bool {
        self.state.op_itflags[i].contains(OpItFlags::HAS_WRITEBACK)
    }
}

impl State {
    fn allocate_delayed_buffers(&mut self) -> Result<()> {
        self.allocate_buffers()?;
        self.itflags.set(ItFlags::DELAYBUF, false);
        self.choose_advance();
        Ok(())
    }

    /// Moves to a position. The buffers must have been written back.
    fn restart(&mut self, iterindex: isize) -> Result<()> {
        self.seek(iterindex);
        // SAFETY: `NdIter::new` requires the operands to be valid.
        unsafe { self.fill_buffers(false) }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(buffers) = &mut self.buffers {
            buffers.release(&self.dtypes);
        }
        self.discard_write_backs();
    }
}
