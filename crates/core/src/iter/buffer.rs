//! Buffers of an iterator: operands are converted, or made contiguous, in chunks
//! (`npyiter_find_buffering_setup` and `npyiter_allocate_transfer_functions` of
//! `nditer_constr.c`, `npyiter_copy_to_buffers` and `npyiter_copy_from_buffers` of
//! `nditer_api.c`, the buffered functions of `nditer_templ.c.src`).

use smallvec::SmallVec;

use super::core::{Core, Offsets, Ptrs};
use super::flags::{ItFlags, OpItFlags};
use crate::cast::{CastLoop, CastOpts, get_cast};
use crate::dtype::{ByteOrder, DType, TypeNum};
use crate::error::Result;
use crate::loops::kernel::{Mask, run_masked};
use crate::object::release_elements;
use crate::storage::Storage;
use crate::{bail, err};

/// Elements per buffer if the caller does not say (`NPY_BUFSIZE`).
const BUFSIZE: isize = 8192;

/// The buffer of an operand.
#[derive(Clone, Default)]
pub(super) struct OpBuffer {
    /// Kernels that fill the buffer and that write it back.
    pub read: Option<CastLoop>,
    pub write: Option<CastLoop>,
    pub storage: Option<Storage>,
}

/// How a buffered iterator goes through its elements (`NpyIter_BufferData`).
///
/// Chunks cover a number of whole cores: all axes inside of the outer one. They never go
/// beyond the outer axis, so that all of them look alike. In the double loop of reductions
/// (`ItFlags::REDUCE`) the core is one step, and an operand that is repeated along the
/// core or along the outer axis has only as many elements in its buffer as there are
/// different ones.
#[derive(Clone)]
pub(super) struct Buffers {
    /// Elements per buffer.
    pub capacity: isize,
    /// Elements of the current step of an external loop; zero if the buffers are empty.
    pub size: isize,
    /// Position after the current step.
    pub end: isize,
    /// Step of the outer loop of a reduction, and how many of them the buffers hold.
    pub reduce_pos: isize,
    pub outer_size: isize,
    pub core_size: isize,
    /// Position inside of the core where the buffers start.
    pub core_offset: isize,
    pub outer_dim: usize,
    /// Length and strides of the axis `outer_dim`, and strides of the first one. Axes may be
    /// merged later, but the chunks stay as they are.
    outer_len: isize,
    outer_axis: Offsets,
    first_axis: Offsets,
    /// Steps between the values that the caller sees.
    pub strides: Offsets,
    pub outer_strides: Offsets,
    pub outer_ptrs: Ptrs,
    pub ops: SmallVec<[OpBuffer; 2]>,
}

/// How a chunk of one operand is copied (`npyiter_fill_buffercopy_params`).
enum Transfer {
    /// `n` elements with one stride in the operand and one in the buffer.
    Line { stride: isize, buffer_stride: isize, n: isize },
    /// `n` elements over several axes, contiguous in the buffer.
    Axes { buffer_stride: isize, n: isize },
}

/// Choose how many axes make up a chunk (`npyiter_find_buffering_setup`).
///
/// An operand needs a buffer if it has to be converted or if a single stride does not reach
/// all elements of the chunk. More axes per chunk mean fewer steps, but maybe more
/// buffers.
pub(super) fn plan(core: &mut Core, buffersize: isize) {
    let nop = core.nop();
    let max_size = if buffersize <= 0 { BUFSIZE } else { buffersize };
    let grow_inner = core.flags.contains(ItFlags::GROWINNER);
    let casts = |op: usize| core.ops[op].flags.contains(OpItFlags::CAST);
    // Number of axes that one stride covers, and the axis where a reduction starts or
    // stops repeating the operand.
    let mut covered: SmallVec<[usize; 8]> = SmallVec::from_elem(1, nop);
    let mut turns_at: SmallVec<[usize; 8]> = SmallVec::from_elem(0, nop);
    let mut cost = 1 + (0..nop).filter(|&op| casts(op)).count();
    let mut reduce_dim = 0;

    let mut size = core.axes[0].len;
    let (mut best_dim, mut best_cost, mut best_size, mut core_size) = (0, cost, size, 1);
    for d in 1..core.ndim {
        if reduce_dim != 0 || size >= max_size && (cost > 1 || !grow_inner) {
            break;
        }
        for op in 0..nop {
            let (inner, outer) = (core.stride(d - 1, op), core.stride(d, op));
            if covered[op] == d {
                if inner.wrapping_mul(core.axes[d - 1].len) == outer {
                    covered[op] += 1;
                    continue;
                }
                cost += !casts(op) as usize;
            }
            let reduces = core.ops[op].flags.contains(OpItFlags::REDUCE);
            if reduces && (inner == 0 || outer == 0) {
                turns_at[op] = d;
                reduce_dim = d;
            }
        }
        let inside = size;
        size *= core.axes[d].len;
        if size == 0 {
            break;
        }
        let limited = cost > 1 || !grow_inner;
        let usable = if limited { size.min(max_size) } else { size };
        if cost as f64 * best_size as f64 <= best_cost as f64 * usable as f64 {
            (best_dim, best_cost, best_size, core_size) = (d, cost, size, inside);
        }
    }
    let reduce = reduce_dim != 0 && best_dim == reduce_dim;
    core.flags.set(ItFlags::REDUCE, reduce);

    let mut b = Box::new(Buffers {
        capacity: 0,
        size: 0,
        end: 0,
        reduce_pos: 0,
        outer_size: 1,
        core_size,
        core_offset: 0,
        outer_dim: best_dim,
        outer_len: core.axes[best_dim].len,
        outer_axis: Offsets::from_slice(&core.axis_strides(best_dim)[..nop]),
        first_axis: Offsets::from_slice(&core.axis_strides(0)[..nop]),
        strides: Offsets::with_capacity(nop),
        outer_strides: Offsets::with_capacity(nop),
        outer_ptrs: Ptrs::from_elem(std::ptr::null_mut(), nop),
        ops: SmallVec::from_elem(OpBuffer::default(), nop),
    });
    let mut any_buffer = false;
    for op in 0..nop {
        let (first, outer) = (core.stride(0, op), core.stride(reduce_dim, op));
        let itemsize = core.ops[op].dtype().itemsize() as isize;
        let flags = &mut core.ops[op].flags;
        let mut buffered = flags.contains(OpItFlags::CAST);
        // Repeated values are not contiguous.
        let avoid_zero = flags.contains(OpItFlags::CONTIG) && !flags.contains(OpItFlags::WRITE);
        // Operands that need not be reduced may still take part in the double loop, which
        // saves copies.
        let is_reduce = reduce
            && (turns_at[op] == best_dim
                || covered[op] == best_dim && !buffered
                || outer == 0 && covered[op] <= best_dim && !avoid_zero);
        let single_stride = covered[op] + is_reduce as usize > best_dim;
        buffered |= !single_stride;
        let (inner, mut outer) = if !buffered {
            (first, outer)
        } else if is_reduce {
            if outer == 0 { (itemsize, 0) } else { (0, itemsize) }
        } else if single_stride && first == 0 && !avoid_zero {
            (0, 0)
        } else {
            (itemsize, itemsize.wrapping_mul(core_size))
        };
        if !reduce {
            outer = isize::MIN;
        }
        b.strides.push(inner);
        b.outer_strides.push(outer);
        flags.set(OpItFlags::REDUCE, is_reduce);
        flags.set(OpItFlags::BUF_SINGLESTRIDE, single_stride);
        flags.set(OpItFlags::BUFNEVER, !buffered);
        any_buffer |= buffered;
    }
    if (any_buffer || !grow_inner) && max_size < best_size {
        best_size = core_size * (max_size / core_size);
    }
    b.capacity = best_size;
    core.buffers = Some(b);
}

/// Get the conversions of the operands that need buffers
/// (`npyiter_allocate_transfer_functions`).
pub(super) fn find_casts(core: &mut Core) -> Result<()> {
    let mask = core.mask.map(|m| core.ops[m].array().dtype().num());
    let b = core.buffers.as_mut().expect("a buffered iterator");
    for (op, buffer) in core.ops.iter().zip(&mut b.ops) {
        if op.flags.contains(OpItFlags::BUFNEVER) {
            continue;
        }
        let (outside, inside) = (op.array().dtype(), op.dtype());
        if op.flags.contains(OpItFlags::READ) {
            buffer.read = Some(get_cast(outside, inside, CastOpts::default())?);
        }
        if op.flags.contains(OpItFlags::WRITE) {
            if op.flags.contains(OpItFlags::WRITEMASKED)
                && !matches!(mask, Some(TypeNum::Bool | TypeNum::UByte))
            {
                bail!(Type, "Only bool and uint8 masks are supported.");
            }
            buffer.write = Some(get_cast(inside, outside, CastOpts::default())?);
        }
    }
    Ok(())
}

/// Memory for one operand.
fn new_buffer(dtype: &DType, count: isize, zero: bool) -> Result<Storage> {
    let nbytes = dtype.itemsize().checked_mul(count as usize).filter(|&n| n <= isize::MAX as usize);
    // Callers may look at values before they write them. Buffers of operands that are read
    // are filled first, but not the padding of structures.
    let zero = zero || dtype.is_refcounted() || dtype.is_structured();
    let storage = nbytes.and_then(|n| {
        // SAFETY: only those parts are read that were filled.
        if zero { Storage::zeroed(n) } else { unsafe { Storage::uninit(n) } }
    });
    let mut storage = storage.ok_or_else(|| err!(Memory, "out of memory"))?;
    storage.set_items(dtype, count as usize);
    Ok(storage)
}

impl Buffers {
    /// Elements left along the outer axis, from this position on.
    fn left(&self, index: isize) -> isize {
        self.outer_len - index / self.core_size % self.outer_len
    }

    /// How `total` elements of an operand are copied.
    fn transfer(&self, op: usize, flags: OpItFlags, total: isize) -> Transfer {
        let is_reduce = flags.contains(OpItFlags::REDUCE);
        if is_reduce && self.outer_axis[op] != 0 {
            // Repeated along the core: one element per step of the outer axis.
            return Transfer::Line {
                stride: self.outer_axis[op],
                buffer_stride: self.outer_strides[op],
                n: self.outer_size,
            };
        }
        let n = if is_reduce { total.min(self.core_size) } else { total };
        let buffer_stride = self.strides[op];
        if !flags.contains(OpItFlags::BUF_SINGLESTRIDE) {
            return Transfer::Axes { buffer_stride, n };
        }
        let stride = self.first_axis[op];
        if stride == 0 && (!flags.contains(OpItFlags::CONTIG) || flags.contains(OpItFlags::WRITE)) {
            return Transfer::Line { stride, buffer_stride: 0, n: 1 };
        }
        Transfer::Line { stride, buffer_stride, n }
    }
}

impl Core {
    /// Fails if the buffers are needed but still missing.
    pub fn require_buffers(&self) -> Result<()> {
        let missing = self.flags.contains(ItFlags::DELAYBUF)
            && self.ops.iter().any(|op| !op.flags.contains(OpItFlags::BUFNEVER));
        if missing { Err(delayed()) } else { Ok(()) }
    }

    /// `npyiter_allocate_buffers`
    pub fn allocate_buffers(&mut self) -> Result<()> {
        self.new_buffers(false)
    }

    /// Buffers full of zeros where nothing else fills them.
    fn new_buffers(&mut self, zero: bool) -> Result<()> {
        let b = self.buffers.as_mut().expect("a buffered iterator");
        for (op, buffer) in self.ops.iter().zip(&mut b.ops) {
            if !op.flags.contains(OpItFlags::BUFNEVER) {
                let zero = zero || !op.flags.contains(OpItFlags::READ);
                buffer.storage = Some(new_buffer(op.dtype(), b.capacity, zero)?);
            }
        }
        Ok(())
    }

    /// Calls `copy(memory, stride, i, n)` for every straight piece of `total` elements from
    /// the current position on, of which the first is number `i`.
    fn pieces(
        &self,
        op: usize,
        total: isize,
        mut copy: impl FnMut(*mut u8, isize, isize, isize) -> Result<()>,
    ) -> Result<()> {
        let mut index: SmallVec<[isize; 4]> = self.axes.iter().map(|a| a.index).collect();
        let (mut p, mut done) = (self.ptrs[op], 0);
        let first = self.stride(0, op);
        loop {
            let n = (self.axes[0].len - index[0]).min(total - done);
            copy(p, first, done, n)?;
            done += n;
            if done >= total {
                return Ok(());
            }
            p = p.wrapping_offset(-first * index[0]);
            index[0] = 0;
            for d in 1..self.axes.len() {
                index[d] += 1;
                p = p.wrapping_offset(self.stride(d, op));
                if index[d] < self.axes[d].len {
                    break;
                }
                p = p.wrapping_offset(-self.stride(d, op) * index[d]);
                index[d] = 0;
            }
        }
    }

    /// Fill the buffers from the current position on (`npyiter_copy_to_buffers`). `before` is
    /// where the elements in them came from, if they may be used again.
    pub fn fill_buffers(&mut self, before: Option<&[*mut u8]>) -> Result<()> {
        let result = self.try_fill(before);
        if result.is_err() {
            self.clear_buffers();
        }
        result
    }

    fn try_fill(&mut self, mut before: Option<&[*mut u8]>) -> Result<()> {
        let nop = self.nop();
        let b = self.buffers.as_mut().expect("a buffered iterator");
        b.size = 0;
        b.end = self.index;
        if self.index >= self.end {
            self.point_to_buffers();
            return Ok(());
        }
        // Chunks end with the outer axis, and with the core if they do not start with one.
        let mut total = if b.core_offset != 0 {
            before = None;
            b.core_size - b.core_offset
        } else {
            b.capacity.min(b.core_size.saturating_mul(b.left(self.index)))
        };
        total = total.min(self.end - self.index);
        let mut size = total;
        if self.flags.contains(ItFlags::REDUCE) {
            // A range may start or end inside of a core. NumPy then loses the elements of the
            // first one, and takes uninitialised values after the last whole one.
            b.outer_size = (total / b.core_size).max(1);
            if total > b.core_size {
                total = b.outer_size * b.core_size;
            }
            size = total / b.outer_size;
            b.reduce_pos = 0;
        }

        for i in 0..nop {
            let b = self.buffers.as_mut().expect("a buffered iterator");
            let Some(storage) = &b.ops[i].storage else {
                debug_assert!(self.ops[i].flags.contains(OpItFlags::BUFNEVER));
                self.user_ptrs[i] = self.ptrs[i];
                b.outer_ptrs[i] = self.ptrs[i];
                continue;
            };
            let buffer = storage.as_ptr();
            let unmoved = before.is_some_and(|p| p[i] == self.ptrs[i]);
            self.user_ptrs[i] = buffer;
            b.outer_ptrs[i] = buffer;
            let flags = self.ops[i].flags;
            if !flags.contains(OpItFlags::READ)
                || unmoved && flags.contains(OpItFlags::BUF_REUSABLE)
            {
                continue;
            }
            let whole = total == b.capacity
                || total >= b.core_size
                    && flags.contains(OpItFlags::REDUCE)
                    && b.outer_axis[i] == 0;
            self.ops[i].flags.set(OpItFlags::BUF_REUSABLE, whole);
            let b = self.buffers.as_ref().expect("a buffered iterator");
            let cast = b.ops[i].read.as_ref().expect("a conversion for each operand that is read");
            // SAFETY: the buffer has room for a chunk, and the elements lie inside of the
            // operand because the position is that of an element of the iterator.
            let result = match b.transfer(i, flags, total) {
                Transfer::Line { stride, buffer_stride, n } => unsafe {
                    cast.call(self.ptrs[i], stride, buffer, buffer_stride, n as usize)
                },
                Transfer::Axes { buffer_stride, n } => self.pieces(i, n, |p, stride, at, n| {
                    let to = buffer.wrapping_offset(at * buffer_stride);
                    unsafe { cast.call(p, stride, to, buffer_stride, n as usize) }
                }),
            };
            if let Err(e) = result {
                // The remaining buffers may never have been written, but the caller can still
                // ask for their values.
                for (op, buffer) in self.ops.iter().zip(&b.ops).skip(i) {
                    if let Some(storage) = &buffer.storage
                        && !op.dtype().is_refcounted()
                    {
                        // SAFETY: the storage has this size, and zeros are valid elements.
                        unsafe { storage.as_ptr().write_bytes(0, storage.nbytes()) };
                    }
                }
                return Err(e);
            }
        }
        let b = self.buffers.as_mut().expect("a buffered iterator");
        b.size = size;
        b.end = self.index + size;
        Ok(())
    }

    /// Store what the caller wrote to the buffers (`npyiter_copy_from_buffers`). The
    /// position must still be the one that they were filled from. After an error the buffers
    /// are still full, so that the next attempt to leave them fails as well.
    pub fn store_buffers(&mut self) -> Result<()> {
        let b = self.buffers.as_ref().expect("a buffered iterator");
        if b.size == 0 {
            return Ok(());
        }
        let mut total = b.size;
        if self.flags.contains(ItFlags::REDUCE) {
            total *= b.outer_size;
        }
        for i in 0..self.nop() {
            let b = self.buffers.as_ref().expect("a buffered iterator");
            let Some(storage) = &b.ops[i].storage else { continue };
            let buffer = storage.as_ptr();
            let flags = self.ops[i].flags;
            if let Some(cast) = &b.ops[i].write {
                let mask = self.mask.filter(|_| flags.contains(OpItFlags::WRITEMASKED));
                let copy =
                    |p: *mut u8, stride: isize, at: isize, buffer_stride: isize, n: isize| {
                        let from = buffer.wrapping_offset(at * buffer_stride);
                        // SAFETY: as in `try_fill`.
                        let run = |from: *mut u8, p: *mut u8, n: usize| unsafe {
                            cast.call(from, buffer_stride, p, stride, n)
                        };
                        match mask {
                            None => run(from, p, n as usize),
                            Some(m) => self.mask_pieces(b, m, i, at, n, |mask, i, n| {
                                let ptrs = [
                                    from.wrapping_offset(i * buffer_stride),
                                    p.wrapping_offset(i * stride),
                                ];
                                // SAFETY: the mask has a value for each element of the chunk.
                                unsafe {
                                    run_masked(mask, &ptrs, &[buffer_stride, stride], n, |p, n| {
                                        run(p[0], p[1], n)
                                    })
                                }
                            }),
                        }
                    };
                match b.transfer(i, flags, total) {
                    Transfer::Line { stride, buffer_stride, n } => {
                        copy(self.ptrs[i], stride, 0, buffer_stride, n)?;
                    }
                    Transfer::Axes { buffer_stride, n } => {
                        self.pieces(i, n, |p, stride, at, n| {
                            copy(p, stride, at, buffer_stride, n)
                        })?;
                    }
                }
            }
            if self.ops[i].dtype().is_refcounted() {
                // NumPy moves references out of the buffers.
                self.release_buffer(i);
            }
        }
        Ok(())
    }

    /// Calls `f(mask, i, n)` for pieces of the elements `at..at + n` in the buffer of an operand, of
    /// which the mask values lie on a line. `i` counts from `at`.
    ///
    /// NumPy always takes the step of the inner loop for the mask. In the double loop of a
    /// reduction that gives values of other elements, or none at all.
    fn mask_pieces(
        &self,
        b: &Buffers,
        mask: usize,
        op: usize,
        at: isize,
        n: isize,
        mut f: impl FnMut(Mask, isize, usize) -> Result<()>,
    ) -> Result<()> {
        let ptr = b.ops[mask].storage.as_ref().map_or(self.ptrs[mask], Storage::as_ptr);
        let (inner, outer) = (b.strides[mask], b.outer_strides[mask]);
        let repeats = self.ops[op].flags.contains(OpItFlags::REDUCE);
        let step = if repeats && b.outer_axis[op] != 0 {
            // One element for each step of the outer loop.
            outer
        } else if repeats
            || !self.flags.contains(ItFlags::REDUCE)
            || outer == inner.wrapping_mul(b.core_size)
        {
            inner
        } else {
            let mut i = 0;
            while i < n {
                let (outside, inside) = ((at + i) / b.core_size, (at + i) % b.core_size);
                let count = (b.core_size - inside).min(n - i);
                let ptr = ptr.wrapping_offset(outside * outer + inside * inner);
                f(Mask { ptr, step: inner }, i, count as usize)?;
                i += count;
            }
            return Ok(());
        };
        f(Mask { ptr: ptr.wrapping_offset(at * step), step }, 0, n as usize)
    }

    /// Drop the references in a buffer. This can run arbitrary code.
    fn release_buffer(&mut self, op: usize) {
        self.ops[op].flags.remove(OpItFlags::BUF_REUSABLE);
        let b = self.buffers.as_ref().expect("a buffered iterator");
        if let Some(storage) = &b.ops[op].storage {
            let dtype = self.ops[op].dtype();
            // SAFETY: all elements of the buffer are initialised, and zeros afterwards.
            unsafe { release_elements(storage.as_ptr(), dtype, b.capacity as usize) };
        }
    }

    /// Forget what is in the buffers, after an error (`npyiter_clear_buffers`).
    pub fn clear_buffers(&mut self) {
        for i in 0..self.nop() {
            self.release_buffer(i);
            self.ops[i].flags.remove(OpItFlags::BUF_REUSABLE);
        }
        self.point_to_buffers();
        let b = self.buffers.as_mut().expect("a buffered iterator");
        b.size = 0;
        b.end = self.index;
        b.outer_size = 1;
        b.reduce_pos = 0;
    }

    /// Take the values from the start of the buffers. Whatever the caller does with an iterator
    /// that is at its end or has failed, it finds valid elements.
    fn point_to_buffers(&mut self) {
        let b = self.buffers.as_mut().expect("a buffered iterator");
        for (i, (user, p)) in
            self.user_ptrs.iter_mut().zip(&self.ptrs).take(b.ops.len()).enumerate()
        {
            *user = b.ops[i].storage.as_ref().map_or(*p, Storage::as_ptr);
            b.outer_ptrs[i] = *user;
        }
    }

    /// The next step of a buffered iterator (`npyiter_buffered_iternext`,
    /// `npyiter_buffered_reduce_iternext`).
    #[inline]
    pub fn next_buffered(&mut self) -> Result<bool> {
        let nop = self.nop();
        let b = self.buffers.as_mut().expect("a buffered iterator");
        if self.flags.contains(ItFlags::EXLOOP) {
            self.index += b.size;
        } else {
            self.index += 1;
            if self.index < b.end {
                for (p, s) in self.user_ptrs.iter_mut().zip(&b.strides) {
                    *p = p.wrapping_offset(*s);
                }
                return Ok(true);
            }
        }
        let reduce = self.flags.contains(ItFlags::REDUCE);
        if reduce {
            b.reduce_pos += 1;
            if b.reduce_pos < b.outer_size {
                for ((user, p), s) in
                    self.user_ptrs.iter_mut().zip(&mut b.outer_ptrs).zip(&b.outer_strides)
                {
                    *p = p.wrapping_offset(*s);
                    *user = *p;
                }
                b.end = self.index + b.size;
                return Ok(true);
            }
        }
        self.next_chunk(nop, reduce)
    }

    #[inline(never)]
    fn next_chunk(&mut self, nop: usize, reduce: bool) -> Result<bool> {
        if self.flags.contains(ItFlags::DELAYBUF) {
            // NumPy has no buffers and crashes.
            self.index = self.start;
            return Err(delayed());
        }
        let before = Ptrs::from_slice(&self.ptrs[..nop]);
        if let Err(e) = self.store_buffers() {
            self.clear_buffers();
            return Err(e);
        }
        if self.index >= self.end {
            self.buffers.as_mut().expect("a buffered iterator").size = 0;
            return Ok(false);
        }
        self.goto(self.index);
        self.fill_buffers(reduce.then_some(&before[..]))?;
        Ok(true)
    }

    /// A copy with buffers of its own, filled from the current position on (`NpyIter_Copy`).
    pub fn duplicate(&self) -> Result<Core> {
        let mut new = self.clone();
        let Some(b) = &mut new.buffers else { return Ok(new) };
        let filled = b.size > 0;
        b.size = 0;
        for buffer in &mut b.ops {
            buffer.storage = None;
        }
        if !self.flags.contains(ItFlags::DELAYBUF) {
            // The iterator may have failed, and still show its first values.
            new.new_buffers(!filled)?;
            new.point_to_buffers();
        }
        if filled {
            new.goto(new.index);
            new.fill_buffers(None)?;
        }
        Ok(new)
    }
}

/// Must a conversion between dtypes hold on to the interpreter in NumPy
/// (`NPY_METH_REQUIRES_PYAPI`)?
fn needs_api(from: &DType, to: &DType) -> bool {
    let (from, to) = (from.array_parts().0, to.array_parts().0);
    // A value for all fields, or the value of the only one.
    match (from.fields(), to.fields()) {
        (None, Some(fields)) => return fields.iter().any(|field| needs_api(from, &field.dtype)),
        (Some([field]), None) => return needs_api(&field.dtype, to),
        _ => {}
    }
    let (f, t) = (from.num(), to.num());
    let is_text = |n: TypeNum| matches!(n, TypeNum::String | TypeNum::Unicode);
    let plain = |d: &DType| d.num() != TypeNum::Void || !d.is_structured();
    let swapped = |d: &DType| d.byteorder() == ByteOrder::Swapped;
    let easy =
        |d: &DType| d.num() == TypeNum::Bool || plain(d) && d.num().is_flexible() && !swapped(d);
    if f == TypeNum::VString || t == TypeNum::VString {
        return !easy(if f == TypeNum::VString { to } else { from });
    }
    if from.is_refcounted() || to.is_refcounted() || t == TypeNum::Void && !plain(to) {
        return true;
    }
    match (f, t) {
        (TypeNum::String, TypeNum::DateTime) => false,
        _ if is_text(f) || is_text(t) => true,
        (TypeNum::Void, _) if plain(from) => t != TypeNum::Void,
        (_, TypeNum::Void) => true,
        _ => false,
    }
}

impl Core {
    /// `NpyIter_IterationNeedsAPI`
    pub fn needs_api(&self) -> bool {
        self.ops.iter().enumerate().any(|(i, op)| {
            let (outside, inside) = (op.array().dtype(), op.dtype());
            // Structured dtypes might have fields that need it (`NPY_NEEDS_PYAPI`).
            inside.is_refcounted()
                || inside.has_fields()
                || self.buffers.as_ref().is_some_and(|b| {
                    b.ops[i].read.is_some() && needs_api(outside, inside)
                        || b.ops[i].write.is_some() && needs_api(inside, outside)
                })
        })
    }
}

/// The error for everything that needs the buffers before the first reset.
pub(super) fn delayed() -> crate::error::Error {
    err!(
        Value,
        "Iterator construction used delayed buffer allocation, and no reset has been done yet"
    )
}
