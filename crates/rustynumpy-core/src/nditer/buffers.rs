//! Buffered iteration: which operands to buffer, how many elements at a time, and
//! copying them back and forth (`nditer_constr.c`, `nditer_api.c`).
//!
//! An inner loop walks memory with one stride per operand. An operand is buffered
//! if it needs a cast, or if its axes cannot be walked that way for as many
//! elements as the others.
//!
//! A reduction has a stride of 0 along some axes only, so that a single loop would
//! have to be short. It is done in a double loop instead: the *core* has the
//! innermost axes, and one more axis, the *outer* one, is walked around it. Each
//! operand then has a stride of 0 in the core or along the outer axis, or two
//! strides that differ. Buffers are filled only once for the whole double loop.
//!
//! Buffers never extend beyond the outer axis. After the iterator was put into the
//! middle of a core, the first buffer covers just the rest of it.

use super::DEFAULT_BUFFER_SIZE;
use super::operands::Backing;
use super::state::{Axes, ItFlags, OpItFlags, PerAxis, PerOp, PerStride, State, filled};
use crate::alloc::Buffer;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::refs;
use crate::transfer::{self, LoopFlags, Request, Transfer, for_true_runs};
use std::sync::Arc;

/// State of a buffered iterator (`NpyIter_BufferData`).
pub(super) struct Buffers {
    /// The number of elements buffers have room for. Without any buffers, the
    /// number of elements to handle at a time.
    pub capacity: isize,
    /// Whether they start with zeros.
    pub zeroed: bool,
    /// Elements in the current inner loop. 0 also means that the buffers hold
    /// nothing but strings that have been written back.
    pub size: isize,
    /// Where in the iteration the current inner loop ends.
    pub iterend: isize,
    /// Position and length of the outer loop of a reduction.
    pub reduce_pos: isize,
    pub outer_size: isize,
    /// Elements in the core, and where in it the current buffer starts.
    pub core_size: isize,
    pub core_offset: isize,
    /// The axis around the core.
    pub outer_axis: usize,
    /// Its length at the time of the setup.
    pub outer_shape: isize,
    /// Strides of the inner loop.
    pub strides: PerOp<isize>,
    /// Pointers to the current elements, in the buffers or in operands without a
    /// buffer, followed by the flat index.
    pub user_ptrs: PerStride<*mut u8>,
    pub ops: PerOp<BufferedOperand>,
}

/// The part of the state that belongs to one operand.
pub(super) struct BufferedOperand {
    /// The operand's stride along the outer axis at the time of the setup.
    pub axis_stride: isize,
    /// Stride and position of the outer loop of a reduction.
    pub outer_stride: isize,
    pub outer_ptr: *mut u8,
    /// The buffer, if the operand has one.
    pub memory: Option<Buffer>,
    /// How elements get into the buffer and back. Copies of an iterator share this.
    pub read: Option<Arc<dyn Transfer>>,
    pub write: Option<Arc<dyn Transfer>>,
}

impl BufferedOperand {
    /// The start of the buffer.
    pub fn buffer(&self) -> *mut u8 {
        self.memory
            .as_ref()
            .map_or(std::ptr::null_mut(), Buffer::as_ptr)
    }
}

impl Buffers {
    /// Where in the iteration the elements in the buffers start. The axes stay there
    /// while the buffers are in use.
    pub fn start(&self) -> isize {
        self.iterend - (self.reduce_pos + 1) * self.size
    }

    /// The end of all inner loops that can run before the buffers are filled
    /// again.
    pub fn loop_end(&self) -> isize {
        self.iterend + (self.outer_size - 1 - self.reduce_pos).max(0) * self.size
    }

    /// How many steps are left along the outer axis.
    ///
    /// Removing the multi-index merges axes after the buffers were set up. NumPy
    /// goes on using the axis number, although a different axis, or the remains of
    /// one, may have taken its place. The result must not exceed what is really
    /// left, but can be less, giving shorter inner loops than necessary.
    fn remaining_cores(&self, axes: &Axes, iterindex: isize) -> isize {
        if self.outer_shape == 0 {
            return 0;
        }
        let left = self.outer_shape - (iterindex / self.core_size) % self.outer_shape;
        left.min(axes.shape(self.outer_axis) - axes.index(self.outer_axis))
    }

    /// A copy whose buffers are still to be allocated.
    pub fn without_memory(&self) -> Buffers {
        Buffers {
            // Nothing gets into the buffers if the range is empty, but `np.nditer` can show them
            // even so. NumPy would then show those of the original.
            zeroed: self.zeroed || self.size == 0,
            strides: self.strides.clone(),
            user_ptrs: self.user_ptrs.clone(),
            ops: self
                .ops
                .iter()
                .map(|op| BufferedOperand {
                    memory: None,
                    read: op.read.clone(),
                    write: op.write.clone(),
                    ..*op
                })
                .collect(),
            ..*self
        }
    }

    /// Releases what the elements in the buffers own.
    pub fn release(&mut self, dtypes: &[DType]) {
        for (op, dtype) in self.ops.iter().zip(dtypes) {
            let may_own = self.size != 0 && dtype.has_refs() || is_string(dtype);
            if let Some(memory) = op.memory.as_ref().filter(|_| may_own) {
                let (itemsize, count) = (dtype.itemsize() as isize, self.capacity as usize);
                // SAFETY: the whole buffer is initialised, because such dtypes get zeroed
                // memory.
                unsafe { refs::clear_strided(dtype, memory.as_ptr(), itemsize, count) };
            }
        }
        self.size = 0;
    }
}

/// Whether the elements are strings of any length. Unlike objects, those that have been written
/// back stay in the buffer, where `np.nditer` still shows them.
fn is_string(dtype: &DType) -> bool {
    dtype.num() == TypeNum::VString
}

/// How the elements of a buffer lie in the operand
/// (`npyiter_fill_buffercopy_params`).
struct Layout {
    /// The number of elements to copy.
    count: isize,
    /// The operand's stride, or `None` if several axes must be walked.
    stride: Option<isize>,
    buffer_stride: isize,
    /// How many of the elements belong to one step of the outer loop.
    per_step: isize,
}

impl Layout {
    fn new(buffers: &Buffers, axes: &Axes, itflags: OpItFlags, iop: usize, count: isize) -> Layout {
        let op = &buffers.ops[iop];
        let is_reduced = itflags.contains(OpItFlags::REDUCE);
        if is_reduced && op.axis_stride != 0 {
            // The core has a single element of this operand, so that there is one
            // for each step of the outer loop.
            return Layout {
                count: buffers.outer_size,
                stride: Some(op.axis_stride),
                buffer_stride: op.outer_stride,
                per_step: 1,
            };
        }
        let mut layout = Layout {
            count,
            stride: None,
            buffer_stride: buffers.strides[iop],
            per_step: buffers.size,
        };
        if is_reduced {
            // All steps of the outer loop see the same elements.
            layout.count = count.min(buffers.core_size);
        }
        if itflags.contains(OpItFlags::BUF_SINGLESTRIDE) {
            let stride = axes.strides(0)[iop];
            layout.stride = Some(stride);
            let wants_copies =
                itflags.contains(OpItFlags::CONTIG) && !itflags.contains(OpItFlags::WRITE);
            if stride == 0 && !wants_copies {
                layout.count = 1;
                layout.buffer_stride = 0;
            }
        }
        layout
    }

    /// Calls `f(pointer, done, n)` for runs of elements that lie `stride(0)` apart
    /// in the operand, starting at the position of the iterator
    /// (`PyArray_TransferNDimToStrided` and its relatives).
    fn for_each_run(
        &self,
        axes: &Axes,
        ndim: usize,
        iop: usize,
        start: *mut u8,
        mut f: impl FnMut(*mut u8, isize, isize, usize) -> Result<()>,
    ) -> Result<()> {
        if let Some(stride) = self.stride {
            return f(start, stride, 0, self.count as usize);
        }
        let mut ptr = start;
        let mut index: PerAxis<isize> = (0..ndim.max(1)).map(|axis| axes.index(axis)).collect();
        let (len, stride) = (axes.shape(0), axes.strides(0)[iop]);
        let mut done = 0;
        loop {
            let n = (len - index[0]).min(self.count - done);
            f(ptr, stride, done, n as usize)?;
            done += n;
            if done >= self.count {
                return Ok(());
            }
            ptr = ptr.wrapping_offset(index[0].wrapping_mul(stride).wrapping_neg());
            index[0] = 0;
            for axis in 1.. {
                if axis == index.len() {
                    return Ok(());
                }
                let (len, stride) = (axes.shape(axis), axes.strides(axis)[iop]);
                index[axis] += 1;
                ptr = ptr.wrapping_offset(stride);
                if index[axis] < len {
                    break;
                }
                index[axis] = 0;
                ptr = ptr.wrapping_offset(stride.wrapping_mul(len).wrapping_neg());
            }
        }
    }
}

/// The mask of an operand that is being written back.
struct Mask {
    start: *mut u8,
    /// The strides of the mask in the inner loop and in the outer one. NumPy uses the
    /// first of them for all elements, so that from the second step of the outer loop
    /// on it takes the wrong ones, which can lie outside of the mask.
    stride: isize,
    outer_stride: isize,
    /// How many elements of the operand belong to one step of the outer loop.
    per_step: isize,
}

impl Mask {
    /// Divides the `len` elements that follow the first `done` ones into runs of
    /// those to be written and of others. Calls `f(i, n, is_written)` for each of
    /// them, where `i` counts from there.
    ///
    /// # Safety
    /// The mask must be readable for all of them.
    unsafe fn for_each_run(
        &self,
        done: isize,
        len: usize,
        mut f: impl FnMut(isize, usize, bool) -> Result<()>,
    ) -> Result<()> {
        let end = done + len as isize;
        let mut at = done;
        while at < end {
            let (step, inner) = (at / self.per_step, at % self.per_step);
            let n = (self.per_step - inner).min(end - at);
            let offset = step * self.outer_stride + inner * self.stride;
            let mask = self.start.wrapping_offset(offset);
            let mut run = |from: usize, to: usize, is_written| {
                if from == to {
                    return Ok(());
                }
                f(at - done + from as isize, to - from, is_written)
            };
            let mut next = 0;
            // SAFETY: guaranteed by the caller.
            unsafe {
                for_true_runs(mask, self.stride, n as usize, |i, n| {
                    run(next, i, false)?;
                    next = i + n;
                    run(i, next, true)
                })?
            };
            run(next, n as usize, false)?;
            at += n;
        }
        Ok(())
    }
}

impl State {
    /// Finds the axes to walk in one inner loop, or in the double loop of a
    /// reduction, and the operands that need a buffer for that
    /// (`npyiter_find_buffering_setup`).
    ///
    /// Merging one more axis makes inner loops longer, but operands may have to
    /// be buffered for it. The cost of a setup is taken to be the number of inner
    /// loops times one more than the number of buffers.
    pub(super) fn find_buffering_setup(&mut self, buffer_size: usize, zeroed: bool) {
        let nop = self.nop;
        let max_size = match isize::try_from(buffer_size) {
            Ok(0) => DEFAULT_BUFFER_SIZE as isize,
            size => size.unwrap_or(isize::MAX),
        };
        let grow_inner = self.itflags.contains(ItFlags::GROWINNER);
        let must_cast = |itflags: &OpItFlags| itflags.contains(OpItFlags::CAST);
        let mut cost = 1 + self
            .op_itflags
            .iter()
            .filter(|itflags| must_cast(itflags))
            .count();

        // For each operand, how many axes can be walked with a single stride, and
        // the axis along which it is reduced.
        let mut single_axes: PerOp<usize> = filled(1, nop);
        let mut reduce_axes: PerOp<usize> = filled(0, nop);
        let mut reduce_axis = 0;

        let mut size = self.axes.shape(0);
        let mut best_axis = 0;
        let mut best_cost = cost;
        let mut best_size = size;
        let mut core_size = 1;
        for axis in 1..self.ndim {
            // A reduction cannot be extended beyond its outer axis. Beyond the
            // size of a buffer there is nothing to gain, unless there is none.
            if reduce_axis != 0 || size >= max_size && (cost > 1 || !grow_inner) {
                break;
            }
            let prev_len = self.axes.shape(axis - 1);
            for iop in 0..nop {
                let prev = self.axes.strides(axis - 1)[iop];
                let stride = self.axes.strides(axis)[iop];
                if single_axes[iop] == axis {
                    if prev.wrapping_mul(prev_len) == stride {
                        single_axes[iop] += 1;
                        continue;
                    }
                    if !must_cast(&self.op_itflags[iop]) {
                        cost += 1;
                    }
                }
                if self.op_itflags[iop].contains(OpItFlags::REDUCE) && (stride == 0 || prev == 0) {
                    reduce_axes[iop] = axis;
                    reduce_axis = axis;
                }
            }
            let inner = size;
            size *= self.axes.shape(axis);
            if size == 0 {
                break;
            }
            let is_limited = size > max_size && (cost > 1 || !grow_inner);
            let loop_size = if is_limited { max_size } else { size };
            if cost as f64 * best_size as f64 <= best_cost as f64 * loop_size as f64 {
                best_axis = axis;
                best_cost = cost;
                best_size = size;
                core_size = inner;
            }
        }

        let is_reduction = reduce_axis != 0 && best_axis == reduce_axis;
        if !is_reduction {
            self.itflags.set(ItFlags::REDUCE, false);
        }
        let mut strides: PerOp<isize> = filled(0, nop);
        let mut ops = PerOp::new();
        let mut any_buffer = false;
        for iop in 0..nop {
            let itflags = self.op_itflags[iop];
            let itemsize = self.dtypes[iop].itemsize() as isize;
            let stride = self.axes.strides(0)[iop];
            let outer_stride = self.axes.strides(reduce_axis)[iop];
            let mut buffered = must_cast(&itflags);
            // Contiguous memory was asked for, not the same element repeatedly.
            let avoid_zero =
                itflags.contains(OpItFlags::CONTIG) && !itflags.contains(OpItFlags::WRITE);
            // Other operands may take part in the double loop if that saves them
            // from being buffered, or from being buffered repeatedly.
            let is_reduced = is_reduction
                && (reduce_axes[iop] == best_axis
                    || single_axes[iop] == best_axis && !buffered
                    || outer_stride == 0 && single_axes[iop] <= best_axis && !avoid_zero);
            let is_single = single_axes[iop] + is_reduced as usize > best_axis;
            buffered |= !is_single;
            let (inner, outer) = match (buffered, is_reduced) {
                (true, true) if outer_stride == 0 => (itemsize, 0),
                (true, true) => (0, itemsize),
                (true, false) if is_single && stride == 0 && !avoid_zero => (0, 0),
                (true, false) => (itemsize, itemsize.wrapping_mul(core_size)),
                (false, _) => (stride, outer_stride),
            };
            strides[iop] = inner;
            ops.push(BufferedOperand {
                axis_stride: outer_stride,
                outer_stride: if is_reduction { outer } else { isize::MIN },
                outer_ptr: std::ptr::null_mut(),
                memory: None,
                read: None,
                write: None,
            });
            let itflags = &mut self.op_itflags[iop];
            itflags.set(OpItFlags::REDUCE, is_reduced);
            if is_single {
                *itflags |= OpItFlags::BUF_SINGLESTRIDE;
            }
            if !buffered {
                *itflags |= OpItFlags::BUFNEVER;
            }
            any_buffer |= buffered;
        }
        // Fill buffers with whole cores.
        if (any_buffer || !grow_inner) && max_size < best_size {
            best_size = core_size * (max_size / core_size);
        }
        self.buffers = Some(Box::new(Buffers {
            capacity: best_size,
            zeroed,
            size: 0,
            iterend: 0,
            reduce_pos: 0,
            outer_size: 0,
            core_size,
            core_offset: 0,
            outer_axis: best_axis,
            outer_shape: self.axes.shape(best_axis),
            strides,
            user_ptrs: filled(std::ptr::null_mut(), nop + 1),
            ops,
        }));
    }

    /// Finds the functions that fill the buffers and write them back
    /// (`npyiter_allocate_transfer_functions`).
    pub(super) fn find_transfers(&mut self) -> Result<()> {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return Ok(());
        };
        let mut flags = LoopFlags::NO_FP_ERRORS;
        let mut needs_api = false;
        for iop in 0..self.nop {
            let itflags = self.op_itflags[iop];
            let (false, Some(operand)) =
                (itflags.contains(OpItFlags::BUFNEVER), &self.operands[iop])
            else {
                continue;
            };
            let (array, dtype) = (&operand.array, &self.dtypes[iop]);
            // An array that was made for subarrays has their axes. Its elements are only parts of
            // those that the iterator is for. NumPy leaves the others uninitialised.
            let is_ours = !matches!(operand.backing, Backing::Original);
            let element = match is_ours && dtype.has_subarray() {
                true => dtype,
                false => &array.dtype,
            };
            let outer_stride = self.axes.strides(buffers.outer_axis)[iop];
            let stride = if itflags.contains(OpItFlags::REDUCE) && outer_stride != 0 {
                Some(outer_stride)
            } else {
                Some(self.axes.strides(0)[iop])
            };
            // Merging axes after removing the multi-index can replace this one.
            let may_change = self.itflags.contains(ItFlags::HASMULTIINDEX)
                && self.axes.shape(0) == 1
                && stride == Some(0);
            let to_buffer = Request {
                aligned: array.is_copy_aligned(),
                src_stride: stride.filter(|_| !may_change),
                dst_stride: Some(dtype.itemsize() as isize),
                ..Request::new(element, dtype)
            };
            let mut found = |request: &Request<'_>| -> Result<Arc<dyn Transfer>> {
                let transfer = transfer::find(request)?;
                flags = combine(flags, transfer.flags());
                Ok(transfer.into())
            };
            let op = &mut buffers.ops[iop];
            if itflags.contains(OpItFlags::READ) {
                op.read = Some(found(&to_buffer)?);
                needs_api |= needs_api_in_numpy(element, dtype);
            }
            if itflags.contains(OpItFlags::WRITE) {
                if itflags.contains(OpItFlags::WRITEMASKED) {
                    let mask = self
                        .maskop
                        .and_then(|maskop| self.operands[maskop].as_ref());
                    if !mask.is_some_and(|mask| {
                        matches!(mask.array.dtype.num(), TypeNum::Bool | TypeNum::UByte)
                    }) {
                        return Err(Error::type_("Only bool and uint8 masks are supported."));
                    }
                }
                let from_buffer = Request {
                    src: to_buffer.dst,
                    dst: to_buffer.src,
                    src_stride: to_buffer.dst_stride,
                    dst_stride: to_buffer.src_stride,
                    ..to_buffer
                };
                op.write = Some(found(&from_buffer)?);
                needs_api |= needs_api_in_numpy(dtype, element);
            }
            if dtype.needs_api() {
                flags |= LoopFlags::NEEDS_HOST;
            }
        }
        self.transfer_flags = flags;
        self.needs_api_in_numpy = needs_api;
        Ok(())
    }

    /// Allocates memory for the operands that need a buffer
    /// (`npyiter_allocate_buffers`).
    pub(super) fn allocate_buffers(&mut self) -> Result<()> {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return Ok(());
        };
        let mut allocate = || -> Result<()> {
            for (iop, op) in buffers.ops.iter_mut().enumerate() {
                if !self.op_itflags[iop].contains(OpItFlags::BUFNEVER) {
                    let (count, zeroed) = (buffers.capacity, buffers.zeroed);
                    op.memory = Some(new_buffer(&self.dtypes[iop], count, zeroed)?);
                }
            }
            Ok(())
        };
        let result = allocate();
        match result {
            Ok(()) => self.rewind_buffers(),
            Err(_) => buffers.ops.iter_mut().for_each(|op| op.memory = None),
        }
        result
    }

    /// Writes the buffers back into the operands
    /// (`npyiter_copy_from_buffers`). The iterator must be positioned at the
    /// start of the buffers. They no longer hold references to objects afterwards.
    ///
    /// The strings of a `StringDType` that is written back stay there as in NumPy, so that
    /// whoever still looks at an element after the last step sees its value.
    ///
    /// # Safety
    /// The operands must be valid as described for [`NdIter::new`](super::NdIter::new).
    pub(super) unsafe fn flush_buffers(&mut self) -> Result<()> {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return Ok(());
        };
        if buffers.size == 0 {
            return Ok(());
        }
        let mut count = buffers.size;
        if self.itflags.contains(ItFlags::REDUCE) {
            count *= buffers.outer_size;
        }
        for iop in 0..self.nop {
            let itflags = self.op_itflags[iop];
            if itflags.contains(OpItFlags::BUFNEVER) {
                continue;
            }
            let dtype = &self.dtypes[iop];
            let has_refs = dtype.has_refs();
            if has_refs {
                self.op_itflags[iop].set(OpItFlags::BUF_REUSABLE, false);
            }
            let buffer = buffers.ops[iop].buffer();
            let mut keeps_elements = false;
            if let Some(write) = &buffers.ops[iop].write {
                keeps_elements = self.dtypes[iop].num() == TypeNum::VString;
                let layout = Layout::new(buffers, &self.axes, itflags, iop, count);
                let stride = layout.buffer_stride;
                let mask = match self.maskop {
                    Some(maskop) if itflags.contains(OpItFlags::WRITEMASKED) => {
                        let is_buffered = !self.op_itflags[maskop].contains(OpItFlags::BUFNEVER);
                        let op = &buffers.ops[maskop];
                        Some(Mask {
                            start: if is_buffered {
                                op.buffer()
                            } else {
                                self.data_ptrs[maskop]
                            },
                            stride: buffers.strides[maskop],
                            outer_stride: op.outer_stride,
                            per_step: layout.per_step,
                        })
                    }
                    _ => None,
                };
                layout.for_each_run(
                    &self.axes,
                    self.ndim,
                    iop,
                    self.data_ptrs[iop],
                    |ptr, op_stride, done, n| {
                        let src = buffer.wrapping_offset(done * stride);
                        // SAFETY: the caller vouches for the operand. The buffer has
                        // at least `count` elements, and so has the mask.
                        unsafe {
                            match &mask {
                                None => write.run(src, stride, ptr, op_stride, n),
                                Some(mask) => mask.for_each_run(done, n, |i, n, is_written| {
                                    let src = src.wrapping_offset(i * stride);
                                    let ptr = ptr.wrapping_offset(i * op_stride);
                                    if is_written {
                                        write.run(src, stride, ptr, op_stride, n)?;
                                    } else if is_string(dtype) {
                                        refs::clear_strided(dtype, src, stride, n);
                                    }
                                    Ok(())
                                }),
                            }
                        }
                    },
                )?;
            }
            if has_refs && !keeps_elements {
                // SAFETY: all elements of a buffer are valid or zeroed.
                unsafe {
                    refs::clear_strided(dtype, buffer, dtype.itemsize() as isize, count as usize)
                };
            }
        }
        Ok(())
    }

    /// Starts an inner loop at the current position, filling the buffers
    /// (`npyiter_copy_to_buffers`). With `reuse`, `user_ptrs` has the positions of
    /// the operands at the start of the previous buffers, so that buffers of
    /// operands that have not moved can be left as they are.
    ///
    /// On failure the buffers are cleared.
    ///
    /// # Safety
    /// The operands must be valid as described for [`NdIter::new`](super::NdIter::new), and the
    /// buffers allocated.
    pub(super) unsafe fn fill_buffers(&mut self, reuse: bool) -> Result<()> {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return Ok(());
        };
        let reuse = reuse && buffers.core_offset == 0;
        let mut count = buffers.capacity;
        if buffers.core_offset != 0 {
            count = buffers.core_size - buffers.core_offset;
        } else {
            count =
                count.min(buffers.core_size * buffers.remaining_cores(&self.axes, self.iterindex));
        }
        count = count.min(self.iterend - self.iterindex).max(0);
        buffers.size = count;
        if count == 0 {
            // The pointers stay where they are. After a reset, `np.nditer` offers the elements
            // that were there before even if the range is empty.
            buffers.iterend = self.iterindex;
            return Ok(());
        }
        if self.itflags.contains(ItFlags::REDUCE) {
            // The double loop needs whole cores. At the start and the end of a range
            // there can be parts of one, which are done on their own. NumPy divides
            // without a look at the remainder, and then neither fills nor writes back
            // the buffer of a result, or runs across the end of a core.
            buffers.outer_size = 1;
            if buffers.core_offset == 0 && count >= buffers.core_size {
                buffers.outer_size = count / buffers.core_size;
                buffers.size = buffers.core_size;
                count = buffers.outer_size * buffers.core_size;
            }
            buffers.reduce_pos = 0;
        }
        buffers.iterend = self.iterindex + buffers.size;
        // There is one index for all of the buffer, that of its first element.
        buffers.user_ptrs[self.nop] = self.data_ptrs[self.nop];

        for iop in 0..self.nop {
            let itflags = self.op_itflags[iop];
            let start = self.data_ptrs[iop];
            let op = &mut buffers.ops[iop];
            if itflags.contains(OpItFlags::BUFNEVER) {
                buffers.user_ptrs[iop] = start;
                op.outer_ptr = start;
                continue;
            }
            let unchanged = reuse && buffers.user_ptrs[iop] == start;
            let buffer = op.buffer();
            buffers.user_ptrs[iop] = buffer;
            op.outer_ptr = buffer;
            let op = &buffers.ops[iop];
            let Some(read) = &op.read else {
                continue;
            };
            if unchanged && itflags.contains(OpItFlags::BUF_REUSABLE) {
                continue;
            }
            let is_full = count == buffers.capacity
                || count >= buffers.core_size
                    && itflags.contains(OpItFlags::REDUCE)
                    && op.axis_stride == 0;
            self.op_itflags[iop].set(OpItFlags::BUF_REUSABLE, is_full);

            let layout = Layout::new(buffers, &self.axes, itflags, iop, count);
            let stride = layout.buffer_stride;
            let result = layout.for_each_run(
                &self.axes,
                self.ndim,
                iop,
                start,
                |ptr, op_stride, done, n| {
                    // SAFETY: the caller vouches for the operand, and the buffer has
                    // room for `count` elements. They are valid or zeroed.
                    unsafe {
                        read.run(
                            ptr,
                            op_stride,
                            buffer.wrapping_offset(done * stride),
                            stride,
                            n,
                        )
                    }
                },
            );
            if result.is_err() {
                self.clear_buffers();
                return result;
            }
        }
        Ok(())
    }

    /// Empties the buffers without writing anything back (`npyiter_clear_buffers`), after an
    /// error or in the end. Unlike NumPy, this also looks for references if the buffers have
    /// been written back, because [`flush_buffers`](Self::flush_buffers) leaves strings, and
    /// the elements of `np.nditer` can still be assigned to.
    pub(super) fn clear_buffers(&mut self) {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return;
        };
        if buffers.size == 0 {
            return;
        }
        buffers.release(&self.dtypes);
        for itflags in &mut self.op_itflags {
            itflags.set(OpItFlags::BUF_REUSABLE, false);
        }
        self.rewind_buffers();
    }

    /// Makes the data pointers those of the first elements in the buffers, which
    /// need not hold anything. It is possible to go on with an iterator in spite of
    /// an error, and then all pointers must lead to memory that is there. In NumPy
    /// some of them are left over from the buffers before.
    pub(super) fn rewind_buffers(&mut self) {
        let Some(buffers) = self.buffers.as_deref_mut() else {
            return;
        };
        for (iop, op) in buffers.ops.iter_mut().enumerate() {
            let start = match self.op_itflags[iop].contains(OpItFlags::BUFNEVER) {
                true => self.data_ptrs[iop],
                false => op.buffer(),
            };
            buffers.user_ptrs[iop] = start;
            op.outer_ptr = start;
        }
    }
}

/// Memory for `count` elements, zeroed if that is wanted or they can hold references.
fn new_buffer(dtype: &DType, count: isize, zeroed: bool) -> Result<Buffer> {
    let size = dtype
        .itemsize()
        .checked_mul(count as usize)
        .filter(|&size| size <= isize::MAX as usize);
    let buffer = match size {
        Some(size) if zeroed || dtype.needs_init() || dtype.has_refs() => Buffer::zeroed(size),
        Some(size) => Buffer::uninit(size),
        None => return Err(Error::memory("")),
    };
    // NumPy raises a plain `MemoryError` here.
    buffer.map_err(|_| Error::memory(""))
}

/// Whether NumPy needs the Python API to cast between two dtypes, according to the
/// flags of its casts. Most of those from and to strings create Python objects.
fn needs_api_in_numpy(from: &DType, to: &DType) -> bool {
    fn base(dtype: &DType) -> &DType {
        dtype.subarray_info().map_or(dtype, |(base, _)| base)
    }
    match (from.fields(), to.fields()) {
        (Some(from), Some(to)) => {
            let mut fields = from.iter().zip(to);
            return fields.any(|(from, to)| needs_api_in_numpy(&from.dtype, &to.dtype));
        }
        (Some(from), None) => return from.iter().any(|from| needs_api_in_numpy(&from.dtype, to)),
        (None, Some(to)) => return to.iter().any(|to| needs_api_in_numpy(from, &to.dtype)),
        (None, None) => {}
    }
    if from.has_subarray() || to.has_subarray() {
        return needs_api_in_numpy(base(from), base(to));
    }
    match (from.num(), to.num()) {
        (TypeNum::Object, _) | (_, TypeNum::Object) => true,
        (TypeNum::VString, other) | (other, TypeNum::VString) => match other {
            TypeNum::VString | TypeNum::Bool | TypeNum::String | TypeNum::Void => false,
            // Takes a second step with a cast between fixed-width strings.
            TypeNum::Unicode => from.is_swapped() || to.is_swapped(),
            _ => true,
        },
        (TypeNum::User(_), _) | (_, TypeNum::User(_)) => from.needs_api() || to.needs_api(),
        (TypeNum::String, TypeNum::Datetime) | (TypeNum::Void, TypeNum::Void) => false,
        (from, to) => from.is_flexible() || to.is_flexible(),
    }
}

/// Combines what two transfers need (`PyArrayMethod_COMBINED_FLAGS`).
fn combine(a: LoopFlags, b: LoopFlags) -> LoopFlags {
    (a | b) & LoopFlags::NEEDS_HOST | a & b & LoopFlags::NO_FP_ERRORS
}
