//! The arrays behind the operands: allocating missing ones in the memory order of
//! the iterator, copying those that cannot be used as they are, and writing
//! copies back (`nditer_constr.c`).

use super::axes::{original_axis, split_op_axis};
use super::state::{ItFlags, OpItFlags, State};
use super::{IterFlags, IterOperand, IterOptions, OpFlags};
use crate::alloc::Allocated;
use crate::dims::{Dims, MAXDIMS, c_strides};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::overlap::{Overlap, solve_may_have_internal_overlap, solve_may_share_memory};
use crate::raw::RawArray;
use crate::transfer::{assign_array, copy_as_flat};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// An array being iterated.
#[derive(Clone)]
pub(super) struct Operand {
    pub array: RawArray,
    pub backing: Backing,
    /// A single element that stands in for an array without elements, see
    /// [`State::replace_empty_operands`].
    pub placeholder: Option<Arc<Allocated>>,
}

/// Where the memory of an operand comes from. Copies of an iterator share it.
#[derive(Clone)]
pub(super) enum Backing {
    /// The caller's array.
    Original,
    /// Allocated for an operand that was missing. The memory is `None` once the
    /// caller has taken it.
    Allocated(Option<Arc<Allocated>>),
    /// A temporary copy of the caller's array.
    Copied {
        memory: Option<Arc<Allocated>>,
        write_back: Option<Arc<WriteBack>>,
    },
}

/// A copy whose contents belong into the array it was made from
/// (`NPY_ARRAY_WRITEBACKIFCOPY`).
pub(super) struct WriteBack {
    original: RawArray,
    /// Cleared by the first iterator that is closed, the others must not write
    /// again.
    pending: AtomicBool,
}

// SAFETY: The original is only accessed through unsafe functions. `NdIter::new`
// requires it to be valid on all threads that use the iterator.
unsafe impl Send for WriteBack {}
// SAFETY: as above.
unsafe impl Sync for WriteBack {}

impl WriteBack {
    /// Copies the elements back unless that was done or given up already
    /// (`PyArray_ResolveWritebackIfCopy`).
    ///
    /// # Safety
    /// Both the copy and the original must still be there.
    pub unsafe fn resolve(&self, copy: &RawArray) -> Result<()> {
        if !self.pending.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        // The shapes differ if the elements of the copy are subarrays.
        // SAFETY: `NdIter::new` requires the original to be writable.
        unsafe { copy_as_flat(&self.original, copy, Order::C) }
    }

    /// Makes sure that nothing is copied back
    /// (`PyArray_DiscardWritebackIfCopy`).
    pub fn discard(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

/// Allocates an array with given strides like `PyArray_NewFromDescr`: the
/// dimensions of a subarray dtype are added to those of the array, and empty
/// strings get room for one character.
fn new_array(shape: &[isize], strides: &[isize], dtype: &DType) -> Result<Allocated> {
    if let Some((base, inner)) = dtype.subarray_info() {
        let shape: Dims = shape.iter().chain(inner).copied().collect();
        if shape.len() > MAXDIMS {
            return Err(Error::value(format!(
                "number of dimensions must be within [0, {MAXDIMS}]"
            )));
        }
        let mut strides = Dims::from_slice(strides);
        strides.extend(c_strides(inner, base.itemsize() as isize));
        return new_array(&shape, &strides, base);
    }
    let dtype = match dtype.num() {
        TypeNum::String if dtype.itemsize() == 0 => dtype.with_itemsize(1),
        TypeNum::Unicode if dtype.itemsize() == 0 => dtype.with_itemsize(4),
        _ => dtype.clone(),
    };
    Allocated::with_strides(shape, strides, dtype, false)
}

impl State {
    /// All operands' arrays, without those still missing.
    pub(super) fn arrays(&self) -> impl Iterator<Item = &RawArray> {
        self.operands.iter().flatten().map(|operand| &operand.array)
    }

    pub(super) fn array(&self, iop: usize) -> Option<&RawArray> {
        self.operands[iop].as_ref().map(|operand| &operand.array)
    }

    /// Allocates an array whose memory is in the order of iteration
    /// (`npyiter_new_temp_array`). Its shape is `shape` or that of the iterator.
    /// Must run before axes are merged.
    fn new_temp_array(
        &self,
        ndim: usize,
        shape: Option<&[isize]>,
        dtype: &DType,
        op_axes: Option<&[i32]>,
    ) -> Result<Allocated> {
        if ndim == 0 {
            return new_array(&[], &[], dtype);
        }
        let itemsize = dtype.itemsize() as isize;
        let mut stride = itemsize;
        let mut strides = Dims::from_elem(0, ndim);
        let mut new_shape = Dims::from_elem(0, ndim);
        // One bit for every axis that has got its stride.
        let mut done = 0u64;
        for axis in 0..self.ndim {
            let (i, is_reduced) = match op_axes {
                Some(op_axes) => {
                    let (i, _) = original_axis(&self.perm, axis, self.ndim);
                    let (i, is_reduced) = split_op_axis(op_axes[i as usize]);
                    (i as isize, is_reduced)
                }
                None => (original_axis(&self.perm, axis, ndim).0, false),
            };
            // Not an axis of the operand. Whether that is a problem was checked
            // when the axes were set up.
            if i < 0 {
                continue;
            }
            let i = i as usize;
            let len = match shape {
                Some(shape) => shape[i],
                None if i >= ndim => {
                    return Err(Error::value(format!(
                        "automatically allocated output array specified with an inconsistent axis \
                         mapping; the axis mapping cannot include dimension {i} which is too large \
                         for the iterator dimension of {ndim}."
                    )));
                }
                None if is_reduced => 1,
                None => self.axes.shape(axis),
            };
            done |= 1 << i;
            strides[i] = stride;
            new_shape[i] = len;
            stride = stride.wrapping_mul(len);
        }

        let Some(shape) = shape else {
            let used = done.count_ones() as usize;
            let missing = done.trailing_ones() as usize;
            if missing < used {
                return Err(Error::value(format!(
                    "automatically allocated output array specified with an inconsistent axis \
                     mapping; the axis mapping is missing an entry for dimension {missing}."
                )));
            }
            return new_array(&new_shape[..used], &strides[..used], dtype);
        };
        // With custom axes there may be some the iterator does not walk. They go
        // innermost, in C order, which suits loops nested in this one.
        if (done.count_ones() as usize) < ndim {
            let mut factor = 1isize;
            for i in (0..ndim).rev().filter(|&i| done & 1 << i == 0) {
                strides[i] = factor.wrapping_mul(itemsize);
                factor = factor.wrapping_mul(shape[i]);
            }
            for i in (0..ndim).filter(|&i| done & 1 << i != 0) {
                strides[i] = strides[i].wrapping_mul(factor);
            }
        }
        new_array(shape, &strides, dtype)
    }

    /// Marks operands for copying that are written while an overlapping one is
    /// read. Two operands that are the same view of the same memory are fine if
    /// the caller handles them element by element.
    fn find_overlaps(&mut self, ops: &[IterOperand]) {
        for iop in 0..self.nop {
            if !self.op_itflags[iop].contains(OpItFlags::WRITE) {
                continue;
            }
            let Some(array) = self.array(iop) else {
                continue;
            };
            let must_copy = (0..self.nop).any(|other| {
                let itflags = self.op_itflags[other];
                if other == iop
                    || !itflags.contains(OpItFlags::READ)
                    || itflags.contains(OpItFlags::FORCECOPY)
                {
                    return false;
                }
                let Some(read) = self.array(other) else {
                    return false;
                };
                let is_elementwise =
                    |i: usize| ops[i].flags.contains(OpFlags::OVERLAP_ASSUME_ELEMENTWISE);
                if is_elementwise(iop)
                    && is_elementwise(other)
                    && array.data == read.data
                    && array.shape == read.shape
                    && array.strides == read.strides
                    && array.dtype.ptr_eq(&read.dtype)
                    && solve_may_have_internal_overlap(array, 1) == Overlap::No
                {
                    return false;
                }
                // A copy costs less than searching for long.
                solve_may_share_memory(array, read, 1) != Overlap::No
            });
            if must_copy {
                self.op_itflags[iop] |= OpItFlags::FORCECOPY;
            }
        }
    }

    /// Replaces an operand by new memory, which needs no cast, and lets the
    /// iterator walk it.
    fn install(
        &mut self,
        iop: usize,
        memory: Allocated,
        backing: impl FnOnce(Arc<Allocated>) -> Backing,
        ndim: usize,
        op_axes: Option<&[i32]>,
    ) {
        let array = memory.raw().clone();
        if array.dtype.num() == TypeNum::VString {
            // Each array has a dtype of its own, which owns the memory of the strings
            // (`npyiter_sync_finalized_op_dtype`).
            self.dtypes[iop] = array.dtype.clone();
        }
        self.replace_axes(iop, &array, ndim, op_axes);
        self.operands[iop] = Some(Operand {
            array,
            backing: backing(Arc::new(memory)),
            placeholder: None,
        });
        self.op_itflags[iop].set(OpItFlags::CAST, false);
    }

    /// Allocates missing operands, and copies operands that need a cast or that
    /// overlap others (`npyiter_allocate_arrays`). The order of the axes must be
    /// final, but they must not be merged yet.
    ///
    /// # Safety
    /// As for [`NdIter::new`](super::NdIter::new).
    pub(super) unsafe fn allocate_arrays(
        &mut self,
        ops: &[IterOperand],
        flags: IterFlags,
        options: &IterOptions<'_>,
    ) -> Result<()> {
        if flags.contains(IterFlags::COPY_IF_OVERLAP) {
            self.find_overlaps(ops);
        }
        let mut check_masks = false;
        for iop in 0..self.nop {
            let itflags = self.op_itflags[iop];
            check_masks |= itflags.contains(OpItFlags::WRITEMASKED | OpItFlags::REDUCE);
            let reasons = OpItFlags::CAST | OpItFlags::FORCECOPY | OpItFlags::CONTIG;
            if self.operands[iop].is_some() && !itflags.intersects(reasons) {
                continue;
            }
            let op_flags = ops[iop].flags;
            let axes = options.op_axes.and_then(|op_axes| op_axes[iop]);
            let needs_cast = itflags.contains(OpItFlags::CAST);

            match self.array(iop) {
                None => {
                    let ndim = self.ndim;
                    let memory = self.new_temp_array(ndim, None, &self.dtypes[iop], axes)?;
                    self.install(
                        iop,
                        memory,
                        |memory| Backing::Allocated(Some(memory)),
                        ndim,
                        axes,
                    );
                }
                // A single value that is only read is always converted up front.
                Some(array)
                    if needs_cast && !itflags.contains(OpItFlags::WRITE) && array.ndim() == 0 =>
                {
                    let memory = new_array(&[], &[], &self.dtypes[iop])?;
                    // SAFETY: the caller vouches for the operand.
                    unsafe { assign_array(&memory, array, None, Casting::Unsafe)? };
                    let backing = |memory| Backing::Copied {
                        memory: Some(memory),
                        write_back: None,
                    };
                    self.install(iop, memory, backing, 0, None);
                }
                Some(array)
                    if itflags.contains(OpItFlags::FORCECOPY)
                        || needs_cast
                            && op_flags.intersects(OpFlags::COPY | OpFlags::UPDATEIFCOPY) =>
                {
                    let ndim = array.ndim();
                    let memory =
                        self.new_temp_array(ndim, Some(&array.shape), &self.dtypes[iop], axes)?;
                    if itflags.contains(OpItFlags::READ) {
                        // SAFETY: as above.
                        unsafe { assign_array(&memory, array, None, Casting::Unsafe)? };
                    }
                    // Python arrays are read-only while something will be copied back
                    // into them.
                    let is_target =
                        |i: usize| self.op_itflags[i].contains(OpItFlags::HAS_WRITEBACK);
                    if let Some(objects) = options.objects
                        && itflags.contains(OpItFlags::WRITE)
                        && (0..iop).any(|i| objects[i] == objects[iop] && is_target(i))
                    {
                        return Err(Error::value("WRITEBACKIFCOPY base is read-only"));
                    }
                    let write_back = itflags.contains(OpItFlags::WRITE).then(|| {
                        Arc::new(WriteBack {
                            original: array.clone(),
                            pending: AtomicBool::new(true),
                        })
                    });
                    self.op_itflags[iop].set(OpItFlags::HAS_WRITEBACK, write_back.is_some());
                    let backing = |memory| Backing::Copied {
                        memory: Some(memory),
                        write_back,
                    };
                    self.install(iop, memory, backing, ndim, axes);
                }
                Some(_) if needs_cast && !self.itflags.contains(ItFlags::BUFFER) => {
                    return Err(Error::type_(
                        "Iterator operand required copying or buffering, but neither copying nor \
                         buffering was enabled",
                    ));
                }
                Some(_) => {}
            }

            if itflags.contains(OpItFlags::CONTIG)
                && self.axes.strides(0)[iop] != self.dtypes[iop].itemsize() as isize
            {
                self.op_itflags[iop] |= OpItFlags::CAST;
                if !self.itflags.contains(ItFlags::BUFFER) {
                    return Err(Error::type_(
                        "Iterator operand required buffering, to be contiguous as requested, but \
                         buffering is not enabled",
                    ));
                }
            }
        }
        if check_masks {
            self.check_masked_reductions()
        } else {
            Ok(())
        }
    }

    /// Keeps the iterator from walking memory that does not exist.
    ///
    /// If an axis of length 0 was left out of `op_axes` or removed, there can be
    /// something to iterate over although an operand has no elements. This happens
    /// when loops are nested, and does no harm as long as an outer loop is empty.
    /// NumPy lets the pointers go wherever the strides lead. Here such operands
    /// have a single element, which is zero.
    pub(super) fn replace_empty_operands(&mut self) -> Result<()> {
        if self.itersize == 0 {
            return Ok(());
        }
        for iop in 0..self.nop {
            let Some(operand) = &mut self.operands[iop] else {
                continue;
            };
            if operand.placeholder.is_some() || !operand.array.shape.contains(&0) {
                continue;
            }
            let element = Allocated::zeros(&[], operand.array.dtype.clone(), Order::C)?;
            self.reset_ptrs[iop] = element.raw().data;
            self.data_ptrs[iop] = element.raw().data;
            self.base_offsets[iop] = 0;
            operand.placeholder = Some(Arc::new(element));
            for axis in 0..self.ndim {
                self.axes.strides_mut(axis)[iop] = 0;
            }
        }
        Ok(())
    }

    /// Whether a single element stands in for an operand without elements, see
    /// [`replace_empty_operands`](Self::replace_empty_operands).
    pub(super) fn is_replaced(&self, iop: usize) -> bool {
        let operand = self.operands[iop].as_ref();
        operand.is_some_and(|operand| operand.placeholder.is_some())
    }

    /// Fails if a reduction would have several mask values for one element
    /// (`check_mask_for_writemasked_reduction`).
    fn check_masked_reductions(&self) -> Result<()> {
        let Some(maskop) = self.maskop else {
            return Ok(());
        };
        for iop in 0..self.nop {
            if !self.op_itflags[iop].contains(OpItFlags::WRITEMASKED | OpItFlags::REDUCE) {
                continue;
            }
            for axis in 0..self.ndim {
                let strides = self.axes.strides(axis);
                if strides[maskop] != 0 && strides[iop] == 0 {
                    return Err(Error::value(
                        "Iterator reduction operand is WRITEMASKED, but also broadcasts to multiple \
                         mask values. There can be only one mask value per WRITEMASKED element.",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Copies temporary arrays back into the arrays they stand for. After the
    /// first failure the remaining ones are given up.
    ///
    /// # Safety
    /// The memory of the operands must still be there.
    pub(super) unsafe fn resolve_write_backs(&self) -> Result<()> {
        let mut result = Ok(());
        for operand in self.operands.iter().flatten() {
            if let Backing::Copied {
                write_back: Some(write_back),
                ..
            } = &operand.backing
            {
                if result.is_ok() {
                    // SAFETY: forwarded.
                    result = unsafe { write_back.resolve(&operand.array) };
                } else {
                    write_back.discard();
                }
            }
        }
        result
    }

    /// Gives up the contents of temporary arrays.
    pub(super) fn discard_write_backs(&self) {
        for operand in self.operands.iter().flatten() {
            if let Backing::Copied {
                write_back: Some(write_back),
                ..
            } = &operand.backing
            {
                write_back.discard();
            }
        }
    }
}
