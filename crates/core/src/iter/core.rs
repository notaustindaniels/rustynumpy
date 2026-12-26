//! The state of an iterator without buffers and how it moves (`nditer_impl.h`,
//! `nditer_templ.c.src`, the position functions of `nditer_api.c`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use super::buffer::Buffers;
use super::flags::{ItFlags, IterOperand, OpItFlags};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::DType;
use crate::error::Result;
use crate::storage::Storage;

/// One axis of the iteration.
#[derive(Clone, Copy, Debug)]
pub(super) struct Axis {
    pub len: isize,
    pub index: isize,
}

/// How an operand of the iterator came to be, see
/// [`NdIter::op_origin`](super::NdIter::op_origin).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OpOrigin {
    /// It is the array that was passed in.
    Given,
    /// The iterator allocated it, because it was missing.
    Allocated,
    /// It is a temporary copy of the array that was passed in.
    Copied,
}

/// The array that a temporary copy has to be written to. Shared by copies of the iterator, of
/// which the first one that is closed does it.
pub(super) struct Writeback {
    pub target: IterOperand,
    pub done: AtomicBool,
}

/// One operand.
#[derive(Clone)]
pub(super) struct Op {
    /// Missing only during the construction, like the dtype.
    pub array: Option<NdArray>,
    /// Of the array that was passed in, see [`IterOperand`].
    pub identity: usize,
    /// Dtype of the values.
    pub dtype: Option<DType>,
    pub flags: OpItFlags,
    pub origin: OpOrigin,
    pub writeback: Option<Arc<Writeback>>,
    /// The one element that all values are if the array has none, see [`Core::fill_voids`].
    pub element: Option<NdArray>,
}

impl Op {
    /// What the pointers of the iterator point into.
    pub fn storage(&self) -> &Storage {
        self.element.as_ref().unwrap_or_else(|| self.array()).storage()
    }
    pub fn array(&self) -> &NdArray {
        self.array.as_ref().expect("operands are complete after the construction")
    }
    pub fn dtype(&self) -> &DType {
        self.dtype.as_ref().expect("dtypes are complete after the construction")
    }
}

pub(super) type Ptrs = SmallVec<[*mut u8; 4]>;
pub(super) type Offsets = SmallVec<[isize; 4]>;

/// `NpyIter`: position and layout, without the state of the Python object.
///
/// Rows of pointers and strides have one entry for each operand and one more for the index in
/// C or Fortran order, which moves like a pointer that starts at address zero.
#[derive(Clone)]
pub(super) struct Core {
    pub flags: ItFlags,
    /// May be zero, although there is always one entry in `axes`.
    pub ndim: usize,
    pub mask: Option<usize>,
    /// Number of elements, or -1 if that does not fit. Then all that is possible is to remove
    /// axes.
    pub size: isize,
    pub start: isize,
    pub end: isize,
    /// Position in the order of the iterator, kept for ranged and buffered iterators only.
    pub index: isize,
    /// Which axis of the operands (counted from the last one) an axis is; -1 minus that if
    /// it runs backwards.
    pub perm: SmallVec<[i8; 4]>,
    /// From the fastest to the slowest one.
    pub axes: SmallVec<[Axis; 4]>,
    /// `strides[axis * (nop + 1) + op]`
    pub strides: SmallVec<[isize; 12]>,
    pub ops: SmallVec<[Op; 2]>,
    /// Position in the operands. With buffers, where the current ones were filled from.
    pub ptrs: Ptrs,
    /// What the caller sees, if that is something else.
    pub user_ptrs: Ptrs,
    pub reset_ptrs: Ptrs,
    /// Distance of `reset_ptrs` from the first elements, because of axes that run backwards.
    pub base_offsets: Offsets,
    pub buffers: Option<Box<Buffers>>,
}

impl Core {
    #[inline]
    pub fn nop(&self) -> usize {
        self.ops.len()
    }
    /// Entries per row of strides and pointers.
    #[inline]
    pub fn row(&self) -> usize {
        self.ops.len() + 1
    }
    #[inline]
    pub fn stride(&self, axis: usize, op: usize) -> isize {
        self.strides[axis * self.row() + op]
    }
    #[inline]
    pub fn axis_strides(&self, axis: usize) -> &[isize] {
        let row = self.row();
        &self.strides[axis * row..(axis + 1) * row]
    }

    /// Axis of the operands for an axis of the iterator, and whether it runs backwards
    /// (`npyiter_undo_iter_axis_perm`). Negative if an operand of `ndim` dimensions does not
    /// have it.
    #[inline]
    pub fn original_axis(&self, axis: usize, ndim: usize) -> (isize, bool) {
        let p = self.perm[axis] as isize;
        let ndim = ndim as isize;
        if p < 0 { (ndim + p, true) } else { (ndim - p - 1, false) }
    }

    /// Is there nothing to iterate over?
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Pointers to the values (`NpyIter_GetDataPtrArray`).
    #[inline]
    pub fn data_ptrs(&self) -> &[*mut u8] {
        let ptrs = if self.flags.intersects(ItFlags::BUFFER | ItFlags::EXLOOP) {
            &self.user_ptrs
        } else {
            &self.ptrs
        };
        &ptrs[..self.nop()]
    }

    /// Distances of the values of one step (`NpyIter_GetInnerStrideArray`).
    #[inline]
    pub fn inner_strides(&self) -> &[isize] {
        match &self.buffers {
            Some(b) => &b.strides,
            None => &self.strides[..self.nop()],
        }
    }

    /// Number of values of one step with an external loop (`NpyIter_GetInnerLoopSizePtr`).
    #[inline]
    pub fn inner_size(&self) -> isize {
        match &self.buffers {
            Some(b) => b.size,
            // NumPy ignores the range, and reads beyond the end of the operands.
            None if self.flags.contains(ItFlags::RANGE) => {
                (self.axes[0].len - self.axes[0].index).min(self.end - self.index).max(0)
            }
            None => self.axes[0].len,
        }
    }

    /// Fails if there are too many elements.
    pub fn check_size(&self) -> Result<()> {
        if self.size < 0 {
            bail!(Value, "iterator is too large");
        }
        Ok(())
    }

    /// Is there a way to the next step (`NpyIter_GetIterNext`)?
    pub fn check_step(&self) -> Result<()> {
        self.check_size()?;
        let relevant = self.flags & (ItFlags::HASINDEX | ItFlags::EXLOOP | ItFlags::RANGE);
        if !self.flags.intersects(ItFlags::ONEITERATION | ItFlags::BUFFER)
            && relevant == ItFlags::EXLOOP | ItFlags::RANGE
        {
            bail!(
                Value,
                "GetIterNext internal iterator error - unexpected \
                 itflags/ndim/nop combination ({:04x}/{}/{})",
                relevant.bits(),
                self.ndim,
                self.nop()
            );
        }
        Ok(())
    }

    /// Go to the next step; false at the end (the functions of `NpyIter_GetIterNext`).
    #[inline]
    pub fn next(&mut self) -> Result<bool> {
        if self.flags.contains(ItFlags::ONEITERATION) {
            return Ok(false);
        }
        if self.flags.contains(ItFlags::BUFFER) {
            return self.next_buffered();
        }
        if self.flags.contains(ItFlags::RANGE) {
            self.index += 1;
            if self.index >= self.end {
                return Ok(false);
            }
        }
        Ok(if self.flags.contains(ItFlags::EXLOOP) {
            self.step::<true>()
        } else {
            self.step::<false>()
        })
    }

    /// Advance the position by one, or by one row if the caller does the first axis.
    #[inline]
    fn step<const EXTERNAL: bool>(&mut self) -> bool {
        // The stride of the index is zero if there is none.
        let row = self.row();
        let first = EXTERNAL as usize;
        let mut more = false;
        let ptrs = &mut self.ptrs[..row];
        let axes = self.axes.iter_mut().zip(self.strides.chunks_exact(row)).skip(first);
        let mut last: Option<(&mut Axis, &[isize])> = None;
        for (axis, strides) in axes {
            if let Some((inner, strides)) = last {
                inner.index = 0;
                for (p, s) in ptrs.iter_mut().zip(strides) {
                    *p = p.wrapping_offset(-inner.len * s);
                }
            }
            axis.index += 1;
            for (p, s) in ptrs.iter_mut().zip(strides) {
                *p = p.wrapping_offset(*s);
            }
            if axis.index < axis.len {
                more = true;
                break;
            }
            last = Some((axis, strides));
        }
        if EXTERNAL {
            self.user_ptrs.copy_from_slice(ptrs);
        }
        more
    }

    /// Go to this position in the order of the iterator (`npyiter_goto_iterindex`).
    pub fn goto(&mut self, index: isize) {
        let row = self.row();
        self.index = index;
        self.ptrs.copy_from_slice(&self.reset_ptrs);
        let mut rest = index;
        for (axis, strides) in self.axes.iter_mut().zip(self.strides.chunks_exact(row)) {
            axis.index = 0;
            if rest != 0 && axis.len > 0 {
                axis.index = rest % axis.len;
                rest /= axis.len;
                for (p, s) in self.ptrs.iter_mut().zip(strides) {
                    *p = p.wrapping_offset(axis.index * s);
                }
            }
        }
        if let Some(b) = &mut self.buffers {
            b.core_offset = index % b.core_size;
        } else if self.flags.contains(ItFlags::EXLOOP) {
            self.user_ptrs.copy_from_slice(&self.ptrs);
        }
    }

    /// Go back to the start of the range (`NpyIter_Reset`).
    pub fn reset(&mut self) -> Result<()> {
        if self.flags.contains(ItFlags::BUFFER) {
            if self.flags.contains(ItFlags::DELAYBUF) {
                self.allocate_buffers()?;
                self.flags.remove(ItFlags::DELAYBUF);
            } else {
                let b = self.buffers.as_ref().expect("a buffered iterator");
                // NumPy forgets the outer loop of reductions, which may go beyond a new end, and
                // that an external loop that was just enabled takes a whole step.
                let steps = (b.outer_size - b.reduce_pos - 1).max(0);
                if self.index == self.start
                    && b.end + steps * b.size <= self.end
                    && b.size > 0
                    && (!self.flags.contains(ItFlags::EXLOOP) || self.index == b.end - b.size)
                {
                    return Ok(());
                }
                self.store_buffers()?;
            }
        }
        self.goto(self.start);
        if self.flags.contains(ItFlags::BUFFER) {
            self.fill_buffers(None)?;
        }
        Ok(())
    }

    /// Start again with other first elements (`NpyIter_ResetBasePointers`).
    ///
    /// # Safety
    /// The operands must have as many elements around the new pointers as around the old
    /// ones.
    pub unsafe fn reset_base_ptrs(&mut self, base: &[*mut u8]) -> Result<()> {
        if self.flags.contains(ItFlags::BUFFER) {
            if self.flags.contains(ItFlags::DELAYBUF) {
                self.allocate_buffers()?;
                self.flags.remove(ItFlags::DELAYBUF);
            } else {
                self.store_buffers()?;
            }
        }
        for (i, op) in self.ops.iter().enumerate() {
            if op.element.is_none() {
                self.reset_ptrs[i] = base[i].wrapping_offset(self.base_offsets[i]);
            }
        }
        self.goto(self.start);
        if self.flags.contains(ItFlags::BUFFER) {
            self.fill_buffers(None)?;
        }
        Ok(())
    }

    /// Restrict the iteration to a range (`NpyIter_ResetToIterIndexRange`).
    pub fn set_range(&mut self, start: isize, end: isize) -> Result<()> {
        if !self.flags.contains(ItFlags::RANGE) {
            bail!(
                Value,
                "Cannot call ResetToIterIndexRange on an iterator without \
                 requesting ranged iteration support in the constructor"
            );
        }
        if start < 0 || end > self.size {
            self.check_size()?;
            bail!(Value, "Out-of-bounds range [{start}, {end}) passed to ResetToIterIndexRange");
        }
        if end < start {
            bail!(Value, "Invalid range [{start}, {end}) passed to ResetToIterIndexRange");
        }
        (self.start, self.end) = (start, end);
        self.reset()
    }

    /// `NpyIter_GotoMultiIndex`
    pub fn goto_multi_index(&mut self, index: &[isize]) -> Result<()> {
        if !self.flags.contains(ItFlags::HASMULTIINDEX) {
            bail!(
                Value,
                "Cannot call GotoMultiIndex on an iterator without \
                 requesting a multi-index in the constructor"
            );
        }
        if self.flags.contains(ItFlags::BUFFER) {
            bail!(Value, "Cannot call GotoMultiIndex on an iterator which is buffered");
        }
        if self.flags.contains(ItFlags::EXLOOP) {
            bail!(
                Value,
                "Cannot call GotoMultiIndex on an iterator which has the flag EXTERNAL_LOOP"
            );
        }
        let (mut iterindex, mut factor) = (0isize, 1isize);
        for d in 0..self.ndim {
            let len = self.axes[d].len;
            let (axis, backwards) = self.original_axis(d, self.ndim);
            let mut i = index[axis as usize];
            if backwards {
                i = len.wrapping_sub(i).wrapping_sub(1);
            }
            if i < 0 || i >= len {
                bail!(Index, "Iterator GotoMultiIndex called with an out-of-bounds multi-index");
            }
            iterindex = iterindex.wrapping_add(factor.wrapping_mul(i));
            factor = factor.wrapping_mul(len);
        }
        if iterindex < self.start || iterindex >= self.end {
            self.check_size()?;
            bail!(
                Index,
                "Iterator GotoMultiIndex called with a multi-index outside the \
                 restricted iteration range"
            );
        }
        self.goto(iterindex);
        Ok(())
    }

    /// `NpyIter_GotoIndex`
    pub fn goto_index(&mut self, index: isize) -> Result<()> {
        if !self.flags.contains(ItFlags::HASINDEX) {
            bail!(
                Value,
                "Cannot call GotoIndex on an iterator without \
                 requesting a C or Fortran index in the constructor"
            );
        }
        if self.flags.contains(ItFlags::BUFFER) {
            bail!(Value, "Cannot call GotoIndex on an iterator which is buffered");
        }
        if self.flags.contains(ItFlags::EXLOOP) {
            bail!(Value, "Cannot call GotoIndex on an iterator which has the flag EXTERNAL_LOOP");
        }
        if index < 0 || index >= self.size {
            bail!(Index, "Iterator GotoIndex called with an out-of-bounds index");
        }
        let (mut iterindex, mut factor) = (0isize, 1isize);
        for d in 0..self.ndim {
            let (len, stride) = (self.axes[d].len, self.stride(d, self.nop()));
            let i = match stride {
                0 => 0,
                s if s < 0 => len - (index / -s) % len - 1,
                s => (index / s) % len,
            };
            iterindex += factor * i;
            factor *= len;
        }
        if iterindex < self.start || iterindex >= self.end {
            bail!(
                Index,
                "Iterator GotoIndex called with an index outside the restricted iteration range."
            );
        }
        self.goto(iterindex);
        Ok(())
    }

    /// `NpyIter_GotoIterIndex`
    pub fn goto_iterindex(&mut self, index: isize) -> Result<()> {
        if self.flags.contains(ItFlags::EXLOOP) {
            bail!(
                Value,
                "Cannot call GotoIterIndex on an iterator which has the flag EXTERNAL_LOOP"
            );
        }
        if index < self.start || index >= self.end {
            self.check_size()?;
            bail!(
                Index,
                "Iterator GotoIterIndex called with an iterindex outside the iteration range."
            );
        }
        let Some(b) = &self.buffers else {
            self.goto(index);
            return Ok(());
        };
        if !self.flags.contains(ItFlags::REDUCE) && index < b.end && index >= b.end - b.size {
            let delta = index - self.index;
            for (p, s) in self.user_ptrs.iter_mut().zip(&b.strides) {
                *p = p.wrapping_offset(delta * s);
            }
            self.index = index;
            return Ok(());
        }
        self.require_buffers()?;
        self.store_buffers()?;
        self.goto(index);
        self.fill_buffers(None)
    }

    /// `NpyIter_GetIterIndex`
    pub fn iterindex(&self) -> isize {
        if self.flags.intersects(ItFlags::RANGE | ItFlags::BUFFER) {
            return self.index;
        }
        self.axes[..self.ndim].iter().rev().fold(0, |i, a| i * a.len + a.index)
    }

    /// The tracked index in C or Fortran order of the current element.
    pub fn flat_index(&self) -> isize {
        let nop = self.nop();
        if !self.flags.contains(ItFlags::BUFFER) {
            return self.ptrs[nop].addr() as isize;
        }
        // The indices of the axes are those of the first element in the buffers. NumPy
        // returns uninitialised memory in this case.
        let mut rest = self.index;
        let mut at = self.reset_ptrs[nop].addr() as isize;
        for d in 0..self.ndim {
            let len = self.axes[d].len.max(1);
            at += rest % len * self.stride(d, nop);
            rest /= len;
        }
        at
    }

    /// Index along each axis (`npyiter_get_multi_index`). With buffers it is that of the first
    /// element in them, as in NumPy.
    pub fn multi_index(&self) -> SmallVec<[isize; 4]> {
        let mut out = SmallVec::from_elem(0, self.ndim);
        for d in 0..self.ndim {
            let (axis, backwards) = self.original_axis(d, self.ndim);
            let Axis { len, index } = self.axes[d];
            out[axis as usize] = if backwards { len - index - 1 } else { index };
        }
        out
    }

    /// `NpyIter_GetShape`
    pub fn shape(&self) -> SmallVec<[usize; 4]> {
        let mut out = SmallVec::from_elem(0, self.ndim);
        for d in 0..self.ndim {
            let axis = if self.flags.contains(ItFlags::HASMULTIINDEX) {
                self.original_axis(d, self.ndim).0 as usize
            } else {
                d
            };
            out[axis] = self.axes[d].len as usize;
        }
        out
    }

    /// Merge neighbouring axes where all operands allow it (`npyiter_coalesce_axes`).
    pub fn coalesce(&mut self) {
        self.flags.remove(ItFlags::IDENTPERM | ItFlags::HASMULTIINDEX);
        if self.ndim < 2 {
            return;
        }
        // Without an index its strides are zero, which would only forbid nothing.
        let row = self.row();
        let mut to = 0;
        for from in 1..self.ndim {
            let (len0, len1) = (self.axes[to].len, self.axes[from].len);
            let (done, rest) = self.strides.split_at_mut(from * row);
            let (inner, outer) = (&mut done[to * row..(to + 1) * row], &rest[..row]);
            let merges = inner.iter().zip(outer).all(|(&s0, &s1)| {
                len0 == 1 && s0 == 0 || len1 == 1 && s1 == 0 || s0.wrapping_mul(len0) == s1
            });
            if merges {
                self.axes[to].len *= len1;
                for (s0, &s1) in inner.iter_mut().zip(outer) {
                    if *s0 == 0 {
                        *s0 = s1;
                    }
                }
            } else {
                to += 1;
                self.axes[to] = self.axes[from];
                self.strides.copy_within(from * row..(from + 1) * row, to * row);
            }
        }
        if to + 1 < self.ndim {
            self.ndim = to + 1;
            self.axes.truncate(self.ndim);
            self.strides.truncate(self.ndim * row);
            self.perm = (0..self.ndim as i8).collect();
        }
    }

    /// `NpyIter_RemoveAxis`
    pub fn remove_axis(&mut self, axis: isize) -> Result<()> {
        if !self.flags.contains(ItFlags::HASMULTIINDEX) {
            bail!(
                Runtime,
                "Iterator RemoveAxis may only be called if a multi-index is being tracked"
            );
        }
        if self.flags.contains(ItFlags::HASINDEX) {
            bail!(Runtime, "Iterator RemoveAxis may not be called on an index is being tracked");
        }
        if self.flags.contains(ItFlags::BUFFER) {
            bail!(Runtime, "Iterator RemoveAxis may not be called on a buffered iterator");
        }
        if axis < 0 || axis >= self.ndim as isize {
            bail!(Value, "axis out of bounds in iterator RemoveAxis");
        }
        let nop = self.nop();
        let axis = self.ndim as isize - 1 - axis;
        let found = self.perm.iter().position(|&p| p as isize == axis || -1 - p as isize == axis);
        let Some(d) = found else { bail!(Runtime, "internal error in iterator perm") };
        if self.perm[d] < 0 {
            // Back to the first element along an axis that runs backwards.
            for op in 0..nop {
                let offset = (self.axes[d].len - 1) * self.stride(d, op);
                self.base_offsets[op] += offset;
                self.reset_ptrs[op] = self.reset_ptrs[op].wrapping_offset(offset);
            }
        }
        self.perm.remove(d);
        for p in &mut self.perm {
            if *p as isize > axis {
                *p -= 1;
            } else if (*p as isize) < -1 - axis {
                *p += 1;
            }
        }
        let row = self.row();
        self.ndim -= 1;
        if self.ndim > 0 {
            self.axes.remove(d);
            self.strides.drain(d * row..(d + 1) * row);
        } else {
            self.axes[0].len = 1;
            self.strides[..row].fill(0);
            self.flags.insert(ItFlags::ONEITERATION);
        }
        let lens = self.axes[..self.ndim].iter();
        self.size = lens.map(|a| a.len).try_fold(1isize, isize::checked_mul).unwrap_or(-1);
        self.end = self.size;
        self.fill_voids()?;
        self.reset()
    }

    /// An iterator can have elements although an operand has none, because of `op_axes` or an axis
    /// that was removed. NumPy reads outside of the operand then; here all its values are one
    /// element of zeros.
    pub fn fill_voids(&mut self) -> Result<()> {
        if self.size == 0 {
            return Ok(());
        }
        let row = self.row();
        for (i, op) in self.ops.iter_mut().enumerate() {
            if op.array().size() > 0 || op.element.is_some() {
                continue;
            }
            let element = NdArray::zeros((), op.array().dtype())?;
            self.ptrs[i] = element.data_ptr();
            self.reset_ptrs[i] = element.data_ptr();
            self.strides.iter_mut().skip(i).step_by(row).for_each(|s| *s = 0);
            op.element = Some(element);
        }
        Ok(())
    }

    /// `NpyIter_RemoveMultiIndex`
    pub fn remove_multi_index(&mut self) -> Result<()> {
        self.reset()?;
        if self.flags.contains(ItFlags::HASMULTIINDEX) {
            self.check_size()?;
            // The merged axes have other indices. NumPy keeps the old ones, and goes on beyond
            // the end of an axis if the range does not start with the first element. The buffers
            // need the old axes to be stored.
            let buffered = self.flags.contains(ItFlags::BUFFER);
            if buffered {
                self.store_buffers()?;
            }
            self.coalesce();
            self.goto(self.start);
            if buffered {
                self.fill_buffers(None)?;
            }
        }
        Ok(())
    }

    /// `NpyIter_EnableExternalLoop`
    pub fn enable_external_loop(&mut self) -> Result<()> {
        if self.flags.intersects(ItFlags::HASINDEX | ItFlags::HASMULTIINDEX) {
            bail!(
                Value,
                "Iterator flag EXTERNAL_LOOP cannot be used \
                 if an index or multi-index is being tracked"
            );
        }
        // `check_step` finds the iterators that are only ranged so far.
        let relevant = ItFlags::BUFFER | ItFlags::RANGE | ItFlags::EXLOOP;
        if self.flags & relevant == ItFlags::RANGE | ItFlags::EXLOOP {
            bail!(
                Value,
                "Iterator flag EXTERNAL_LOOP cannot be used \
                 with ranged iteration unless buffering is also enabled"
            );
        }
        if !self.flags.contains(ItFlags::EXLOOP) {
            self.flags.insert(ItFlags::EXLOOP);
            if !self.flags.contains(ItFlags::BUFFER) && self.size == self.axes[0].len {
                self.flags.insert(ItFlags::ONEITERATION);
            }
        }
        self.reset()
    }

    /// `NpyIter_IsFirstVisit`
    pub fn is_first_visit(&self, op: usize) -> bool {
        (0..self.ndim).all(|d| self.stride(d, op) != 0 || self.axes[d].index == 0)
            && self.buffers.as_ref().is_none_or(|b| b.reduce_pos == 0 || b.outer_strides[op] != 0)
    }

    /// Write temporary copies to the arrays that they stand for, or forget about it after an
    /// error.
    pub fn resolve_writebacks(&mut self, mut result: Result<()>) -> Result<()> {
        for op in &mut self.ops {
            let Some(w) = op.writeback.take() else { continue };
            if !w.done.swap(true, Ordering::AcqRel) && result.is_ok() {
                let copy = op.array.as_ref().expect("a finished iterator");
                result = w.target.array.as_ref().expect("an array").assign(copy);
            }
        }
        result
    }
}
