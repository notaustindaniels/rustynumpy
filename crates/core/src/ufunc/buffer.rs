//! Buffered execution: operands are converted to and from the dtypes of the loop in
//! chunks of `bufsize` elements (`nditer_constr.c`: `npyiter_find_buffering_setup`,
//! `nditer_api.c`: `npyiter_copy_to_buffers`, `npyiter_copy_from_buffers`).
//!
//! The chunks are exactly those of NumPy's iterator: rounded sums and the contents of
//! an output after an error depend on them.

use std::borrow::Cow;

use smallvec::SmallVec;

use super::super::loops::kernel::{Mask, run_masked};
use crate::cast::{CastFlags, CastLoop, CastOpts, equiv_types, get_cast};
use crate::dtype::{DType, DateTimeUnit, TypeNum};
use crate::err;
use crate::error::Result;
use crate::storage::Storage;
use crate::strided::{LoopNest, NestOrder};

/// What the loop does with an operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    Read,
    Write,
    ReadWrite,
}

/// One operand of a [`BufferedNest`].
pub(crate) struct BufferedOp<'a> {
    pub ptr: *mut u8,
    /// Byte step per axis of the common shape; 0 where the operand is repeated.
    pub strides: &'a [isize],
    /// Is every element aligned for its dtype?
    pub aligned: bool,
    /// Dtype in memory.
    pub dtype: &'a DType,
    /// Dtype that the loop wants.
    pub loop_dtype: &'a DType,
    pub access: Access,
    /// Written back only where the mask is true.
    pub masked: bool,
    /// The operand is written and repeated along some axis: a reduction.
    pub reduces: bool,
}

/// Dtype in the buffer for an operand of a ufunc whose loop asks for `wanted`: loops that work on
/// times without a unit take every unit (`npyiter_prepare_one_operand`, where such a dtype adapts
/// to the array).
pub(crate) fn buffer_dtype<'a>(own: &DType, wanted: &'a DType) -> Cow<'a, DType> {
    if wanted.num().is_datetime()
        && own.num() == wanted.num()
        && wanted.datetime_meta().base == DateTimeUnit::Generic
    {
        return Cow::Owned(own.to_native());
    }
    Cow::Borrowed(wanted)
}

/// Choices that are not about a single operand.
#[derive(Clone, Copy)]
pub(crate) struct BufferedOpts {
    pub order: NestOrder,
    /// Elements per buffer.
    pub bufsize: usize,
    /// Let runs be longer than that if no operand needs a buffer.
    pub grow_inner: bool,
    /// Which operand is the boolean mask of the `masked` ones.
    pub mask: Option<usize>,
}

struct State {
    /// Kernels that fill the buffer and that write it back.
    read: Option<CastLoop>,
    write: Option<CastLoop>,
    /// Null for operands that are used in place.
    buffer: *mut u8,
    /// One stride serves all elements of a chunk.
    single_stride: bool,
    /// Runs along the core of the chunk and is repeated along the outer axis, or the
    /// other way round.
    is_reduce: bool,
    needs_cast: bool,
    masked: bool,
    refcounted: bool,
    /// Size of an element in the buffer.
    itemsize: isize,
    /// Position in memory that the buffer holds, if it still does.
    holds: Option<*mut u8>,
    #[allow(dead_code)] // keeps `buffer` alive
    storage: Option<Storage>,
}

impl State {
    fn is_buffered(&self) -> bool {
        !self.buffer.is_null()
    }
}

/// A loop nest whose runs go through buffers where operands need a conversion.
pub(crate) struct BufferedNest {
    nop: usize,
    size: usize,
    /// Extents, innermost first; at least one.
    dims: SmallVec<[usize; 4]>,
    /// `strides[d * nop + op]`
    strides: SmallVec<[isize; 16]>,
    ptrs: SmallVec<[*mut u8; 4]>,
    ops: SmallVec<[State; 4]>,
    /// Elements in the axes inside of the outer one, and that axis.
    coresize: usize,
    outer_dim: usize,
    /// Elements per chunk.
    chunk: usize,
    /// Chunks are run as a double loop with the outer axis outside.
    reduce: bool,
    inner_strides: SmallVec<[isize; 4]>,
    outer_strides: SmallVec<[isize; 4]>,
    mask: Option<usize>,
    flags: CastFlags,
}

/// One run of a [`BufferedNest`].
pub(crate) struct Run<'a> {
    pub ptrs: &'a [*mut u8],
    pub steps: &'a [isize],
    pub n: usize,
    nest: &'a BufferedNest,
    coords: &'a [usize],
    outer: usize,
}

impl Run<'_> {
    /// Is this the first time that the loop sees these elements of operand `op`
    /// (`NpyIter_IsFirstVisit`)? Later runs go on with a reduction.
    pub fn is_first_visit(&self, op: usize) -> bool {
        let nest = self.nest;
        let repeated = |d: usize| nest.strides[d * nest.nop + op] == 0;
        (0..nest.dims.len()).all(|d| self.coords[d] == 0 || !repeated(d))
            && (self.outer == 0 || nest.outer_strides[op] != 0)
    }
}

/// How a chunk of one operand is copied (`npyiter_fill_buffercopy_params`).
enum Transfer {
    /// `n` elements with one stride in memory and one in the buffer.
    Line { stride: isize, buffer_stride: isize, n: usize },
    /// `n` elements over the axes inside of `ndim`, contiguous in the buffer.
    Axes { ndim: usize, buffer_stride: isize, n: usize },
}

/// What NumPy knows about a conversion: it looks for errors after all conversions between
/// numbers, even those that cannot raise any. These may be left from an earlier step.
fn flags_of(cast: &CastLoop, op: &BufferedOp) -> CastFlags {
    let (a, b) = (op.dtype.num(), op.loop_dtype.num());
    let number = |num: TypeNum| num.is_number() || num.is_bool();
    let copies = a.kind() == b.kind() && op.dtype.itemsize() == op.loop_dtype.itemsize();
    if number(a) && number(b) && !copies {
        return cast.flags - CastFlags::NO_FPE;
    }
    cast.flags
}

impl BufferedNest {
    pub fn new(shape: &[usize], ops: &[BufferedOp], opts: BufferedOpts) -> Result<BufferedNest> {
        let nop = ops.len();
        let raw: SmallVec<[(*mut u8, &[isize]); 4]> =
            ops.iter().map(|o| (o.ptr, o.strides)).collect();
        let merged = LoopNest::new(shape, &raw, opts.order);
        let (dims, strides, ptrs) = merged.layout();
        let mut nest = BufferedNest {
            nop,
            size: merged.size(),
            dims: SmallVec::from_slice(dims),
            strides: SmallVec::from_slice(strides),
            ptrs: SmallVec::from_slice(ptrs),
            ops: SmallVec::new(),
            coresize: 1,
            outer_dim: 0,
            chunk: 0,
            reduce: false,
            inner_strides: SmallVec::from_elem(0, nop),
            outer_strides: SmallVec::from_elem(0, nop),
            mask: opts.mask,
            flags: CastFlags::NO_FPE,
        };
        if nest.dims.is_empty() {
            nest.dims.push(1);
            nest.strides = SmallVec::from_elem(0, nop);
        }
        for op in ops {
            nest.ops.push(State {
                read: None,
                write: None,
                buffer: std::ptr::null_mut(),
                single_stride: false,
                is_reduce: op.reduces,
                needs_cast: !op.aligned || !equiv_types(op.dtype, op.loop_dtype),
                masked: op.masked,
                refcounted: op.loop_dtype.is_refcounted(),
                itemsize: op.loop_dtype.itemsize() as isize,
                holds: None,
                storage: None,
            });
        }
        if nest.size > 0 {
            nest.plan(opts.bufsize.max(1), opts.grow_inner);
        }
        // NumPy asks for the conversions, which may warn, even if there are no elements.
        nest.allocate(ops)?;
        Ok(nest)
    }

    /// Choose how many axes make up a chunk. An operand needs a buffer if it has to be
    /// cast or if one stride does not reach all elements of the chunk; more axes per
    /// chunk mean fewer runs, but maybe more buffers.
    fn plan(&mut self, max_size: usize, grow_inner: bool) {
        let nop = self.nop;
        let stride = |d: usize, op: usize| self.strides[d * nop + op];
        // Number of axes that one stride covers, and the axis where a reduction starts
        // or stops repeating the operand.
        let mut covered: SmallVec<[usize; 8]> = SmallVec::from_elem(1, nop);
        let mut turns_at: SmallVec<[usize; 8]> = SmallVec::from_elem(0, nop);
        let mut cost = 1 + self.ops.iter().filter(|o| o.needs_cast).count();
        let mut reduce_dim = 0;

        let mut size = self.dims[0];
        let (mut best_dim, mut best_cost, mut best_size, mut coresize) = (0, cost, size, 1);
        for d in 1..self.dims.len() {
            let limited = cost > 1 || !grow_inner;
            if reduce_dim != 0 || size >= max_size && limited {
                break;
            }
            for (op, state) in self.ops.iter().enumerate() {
                let (inner, outer) = (stride(d - 1, op), stride(d, op));
                if covered[op] == d {
                    if inner.wrapping_mul(self.dims[d - 1] as isize) == outer {
                        covered[op] += 1;
                        continue;
                    }
                    cost += !state.needs_cast as usize;
                }
                if state.is_reduce && (inner == 0 || outer == 0) {
                    turns_at[op] = d;
                    reduce_dim = d;
                }
            }
            let core = size;
            size *= self.dims[d];
            let limited = cost > 1 || !grow_inner;
            let usable = if limited { size.min(max_size) } else { size };
            if cost as f64 * best_size as f64 <= best_cost as f64 * usable as f64 {
                (best_dim, best_cost, best_size, coresize) = (d, cost, size, core);
            }
        }
        self.reduce = reduce_dim != 0 && best_dim == reduce_dim;
        (self.coresize, self.outer_dim) = (coresize, best_dim);

        let mut any_buffer = false;
        for op in 0..nop {
            let outer = stride(reduce_dim, op);
            let state = &mut self.ops[op];
            let mut buffered = state.needs_cast;
            state.is_reduce = self.reduce
                && (turns_at[op] == best_dim
                    || covered[op] == best_dim && !buffered
                    || outer == 0 && covered[op] <= best_dim);
            state.single_stride = covered[op] + state.is_reduce as usize > best_dim;
            buffered |= !state.single_stride;
            let item = state.itemsize;
            (self.inner_strides[op], self.outer_strides[op]) = if !buffered {
                (self.strides[op], outer)
            } else if state.is_reduce {
                if outer == 0 { (item, 0) } else { (0, item) }
            } else if state.single_stride && self.strides[op] == 0 {
                (0, 0)
            } else {
                (item, item * coresize as isize)
            };
            state.needs_cast = buffered;
            any_buffer |= buffered;
        }
        if (any_buffer || !grow_inner) && max_size < best_size {
            best_size = coresize * (max_size / coresize);
        }
        self.chunk = best_size;
    }

    /// Get buffers and conversions for the operands that need them.
    fn allocate(&mut self, ops: &[BufferedOp]) -> Result<()> {
        for (state, op) in self.ops.iter_mut().zip(ops) {
            if !state.needs_cast {
                continue;
            }
            let dtype = op.loop_dtype;
            if op.access != Access::Write {
                let cast = get_cast(op.dtype, dtype, CastOpts::default())?;
                self.flags &= flags_of(&cast, op);
                state.read = Some(cast);
            }
            if op.access != Access::Read {
                let cast = get_cast(dtype, op.dtype, CastOpts::default())?;
                self.flags &= flags_of(&cast, op);
                state.write = Some(cast);
            }
            let bytes = self.chunk.checked_mul(dtype.itemsize());
            // Zeroed if there are parts that no cast may write: references, padding.
            let zero = state.refcounted || dtype.is_structured();
            let storage = bytes.and_then(|n| {
                // SAFETY: a buffer is only read where a cast or the loop wrote to it.
                if zero { Storage::zeroed(n) } else { unsafe { Storage::uninit(n) } }
            });
            let mut storage = storage.ok_or_else(|| err!(Memory, "no memory for a buffer"))?;
            storage.set_items(dtype, self.chunk);
            state.buffer = storage.as_ptr();
            state.storage = Some(storage);
        }
        Ok(())
    }

    /// Flags that all conversions have in common, where only copies of numbers count as
    /// [`CastFlags::NO_FPE`].
    pub fn flags(&self) -> CastFlags {
        self.flags
    }

    /// Call `inner` for every run.
    ///
    /// # Safety
    /// The operands must be valid as described at construction, and `inner` may only
    /// access `n` elements at the given steps.
    pub unsafe fn run(&mut self, mut inner: impl FnMut(Run) -> Result<()>) -> Result<()> {
        let nop = self.nop;
        let mut index = 0;
        let mut coords: SmallVec<[usize; 4]> = SmallVec::from_elem(0, self.dims.len());
        while index < self.size {
            // Position of the chunk.
            let mut at: SmallVec<[*mut u8; 4]> = SmallVec::from_slice(&self.ptrs);
            let mut rest = index;
            for (d, coord) in coords.iter_mut().enumerate() {
                *coord = rest % self.dims[d];
                rest /= self.dims[d];
                for (p, s) in at.iter_mut().zip(&self.strides[d * nop..]) {
                    *p = p.wrapping_offset(s * *coord as isize);
                }
            }
            let left = self.dims[self.outer_dim] - coords[self.outer_dim];
            // Chunks start at multiples of the core size, and end with the outer axis.
            let total = self.chunk.min(self.coresize * left).min(self.size - index);
            let repeat = if self.reduce { total / self.coresize } else { 1 };
            let n = total / repeat;

            // SAFETY (all blocks below): buffers hold a whole chunk, and the coordinates
            // stay inside of the shape.
            unsafe { self.fill(&at, &coords, total, repeat)? };
            let mut ptrs: SmallVec<[*mut u8; 4]> = SmallVec::from_slice(&at);
            for (p, state) in ptrs.iter_mut().zip(&self.ops) {
                if state.is_buffered() {
                    *p = state.buffer;
                }
            }
            for outer in 0..repeat {
                inner(Run {
                    ptrs: &ptrs,
                    steps: &self.inner_strides,
                    n,
                    nest: self,
                    coords: &coords,
                    outer,
                })?;
                if outer + 1 < repeat {
                    for (p, s) in ptrs.iter_mut().zip(&self.outer_strides) {
                        *p = p.wrapping_offset(*s);
                    }
                }
            }
            unsafe { self.write_back(&at, &coords, total, repeat)? };
            index += total;
        }
        Ok(())
    }

    fn transfer(&self, op: usize, total: usize, repeat: usize) -> Transfer {
        let state = &self.ops[op];
        let outer = self.strides[self.outer_dim * self.nop + op];
        if state.is_reduce && outer != 0 {
            // Repeated along the core: one element per step of the outer axis.
            return Transfer::Line {
                stride: outer,
                buffer_stride: self.outer_strides[op],
                n: repeat,
            };
        }
        let n = if state.is_reduce { total.min(self.coresize) } else { total };
        let (stride, buffer_stride) = (self.strides[op], self.inner_strides[op]);
        if state.single_stride {
            if stride == 0 {
                return Transfer::Line { stride, buffer_stride: 0, n: 1 };
            }
            return Transfer::Line { stride, buffer_stride, n };
        }
        let ndim = self.dims.len() - state.is_reduce as usize;
        Transfer::Axes { ndim, buffer_stride, n }
    }

    /// Calls `copy(memory, stride, index, n)` for every straight piece of a chunk.
    fn pieces(
        &self,
        op: usize,
        coords: &[usize],
        ndim: usize,
        at: *mut u8,
        n: usize,
        mut copy: impl FnMut(*mut u8, isize, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let stride = |d: usize| self.strides[d * self.nop + op];
        let mut coords: SmallVec<[usize; 4]> = SmallVec::from_slice(coords);
        let (mut p, mut done) = (at, 0);
        loop {
            let len = (self.dims[0] - coords[0]).min(n - done);
            copy(p, stride(0), done, len)?;
            done += len;
            if done == n {
                return Ok(());
            }
            p = p.wrapping_offset(-stride(0) * coords[0] as isize);
            coords[0] = 0;
            for d in 1..ndim {
                coords[d] += 1;
                p = p.wrapping_offset(stride(d));
                if coords[d] < self.dims[d] {
                    break;
                }
                p = p.wrapping_offset(-stride(d) * coords[d] as isize);
                coords[d] = 0;
            }
        }
    }

    /// Convert a chunk of all operands that the loop reads.
    unsafe fn fill(
        &mut self,
        at: &[*mut u8],
        coords: &[usize],
        total: usize,
        repeat: usize,
    ) -> Result<()> {
        for (op, &p) in at.iter().enumerate() {
            let state = &self.ops[op];
            let Some(cast) = &state.read else { continue };
            // The same elements come again if the operand is repeated. A sum in a buffer
            // is then more precise than what was written back. Without the double loop of
            // reductions, NumPy's iterator always reads them again.
            if self.reduce && state.holds == Some(p) {
                continue;
            }
            let whole = total == self.chunk
                || state.is_reduce
                    && total >= self.coresize
                    && self.strides[self.outer_dim * self.nop + op] == 0;
            let holds = (whole && !state.refcounted).then_some(p);
            let buffer = state.buffer;
            match self.transfer(op, total, repeat) {
                Transfer::Line { stride, buffer_stride, n } => unsafe {
                    cast.call(p, stride, buffer, buffer_stride, n)?;
                },
                Transfer::Axes { ndim, buffer_stride, n } => {
                    self.pieces(op, coords, ndim, p, n, |p, stride, i, n| unsafe {
                        let to = buffer.wrapping_offset(i as isize * buffer_stride);
                        cast.call(p, stride, to, buffer_stride, n)
                    })?;
                }
            }
            self.ops[op].holds = holds;
        }
        Ok(())
    }

    /// Store a chunk of all operands that the loop wrote.
    unsafe fn write_back(
        &self,
        at: &[*mut u8],
        coords: &[usize],
        total: usize,
        repeat: usize,
    ) -> Result<()> {
        for (op, &p) in at.iter().enumerate() {
            let state = &self.ops[op];
            let Some(cast) = &state.write else { continue };
            let mask = self.mask.filter(|_| state.masked).map(|m| {
                let buffer = self.ops[m].buffer;
                let ptr = if buffer.is_null() { at[m] } else { buffer };
                Mask { ptr, step: self.inner_strides[m] }
            });
            let copy = |p: *mut u8, stride: isize, i: usize, buffer_stride: isize, n: usize| {
                let from = state.buffer.wrapping_offset(i as isize * buffer_stride);
                let Some(mut mask) = mask else {
                    return unsafe { cast.call(from, buffer_stride, p, stride, n) };
                };
                mask.ptr = mask.ptr.wrapping_offset(i as isize * mask.step);
                unsafe {
                    run_masked(mask, &[from, p], &[buffer_stride, stride], n, |p, n| {
                        cast.call(p[0], buffer_stride, p[1], stride, n)
                    })
                }
            };
            match self.transfer(op, total, repeat) {
                Transfer::Line { stride, buffer_stride, n } => {
                    copy(p, stride, 0, buffer_stride, n)?;
                }
                Transfer::Axes { ndim, buffer_stride, n } => {
                    self.pieces(op, coords, ndim, p, n, |p, stride, i, n| {
                        copy(p, stride, i, buffer_stride, n)
                    })?;
                }
            }
        }
        Ok(())
    }
}
