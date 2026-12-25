//! The multi-operand iterator behind ufuncs and `np.nditer`: broadcasting, axis
//! reordering and merging, casting through buffers, reductions, overlap
//! detection and allocation of missing operands.
//!
//! A port of `nditer_constr.c`, `nditer_api.c` and `nditer_templ.c.src`. Methods
//! are named after the `NpyIter_*` functions.

use crate::alloc::Allocated;
use crate::dtype::DType;
use crate::error::Result;
use crate::flags::{Casting, Order, bit_flags};
use crate::raw::RawArray;
use crate::transfer::LoopFlags;

bit_flags! {
    /// Global iterator flags, with the values of `NPY_ITER_*`.
    IterFlags: u32 {
        C_INDEX = 0x0001;
        F_INDEX = 0x0002;
        MULTI_INDEX = 0x0004;
        EXTERNAL_LOOP = 0x0008;
        COMMON_DTYPE = 0x0010;
        REFS_OK = 0x0020;
        ZEROSIZE_OK = 0x0040;
        REDUCE_OK = 0x0080;
        RANGED = 0x0100;
        BUFFERED = 0x0200;
        GROWINNER = 0x0400;
        DELAY_BUFALLOC = 0x0800;
        DONT_NEGATE_STRIDES = 0x1000;
        COPY_IF_OVERLAP = 0x2000;
    }
}

bit_flags! {
    /// Per-operand flags, with the values of `NPY_ITER_*`.
    OpFlags: u32 {
        READWRITE = 0x0001_0000;
        READONLY = 0x0002_0000;
        WRITEONLY = 0x0004_0000;
        /// Native byte order.
        NBO = 0x0008_0000;
        ALIGNED = 0x0010_0000;
        CONTIG = 0x0020_0000;
        COPY = 0x0040_0000;
        UPDATEIFCOPY = 0x0080_0000;
        ALLOCATE = 0x0100_0000;
        NO_SUBTYPE = 0x0200_0000;
        VIRTUAL = 0x0400_0000;
        NO_BROADCAST = 0x0800_0000;
        WRITEMASKED = 0x1000_0000;
        ARRAYMASK = 0x2000_0000;
        OVERLAP_ASSUME_ELEMENTWISE = 0x4000_0000;
    }
}

/// One operand passed to [`NdIter::new`].
#[derive(Clone)]
pub struct IterOperand {
    /// `None` for operands to allocate and virtual operands.
    pub array: Option<RawArray>,
    pub flags: OpFlags,
    /// The dtype to present elements in; `None` for the array's own.
    pub dtype: Option<DType>,
}

/// The rarely needed arguments of `NpyIter_AdvancedNew`.
#[derive(Clone, Copy, Default)]
pub struct IterOptions<'a> {
    /// For each operand, which of its axes each iterator axis walks: an axis
    /// number, -1 for a new axis, or [`reduction_axis`]`(n)`. `None` for default
    /// broadcasting.
    pub op_axes: Option<&'a [Option<&'a [i32]>]>,
    /// Shape of the iterator, with -1 for axes to infer. Needs `op_axes`.
    pub itershape: Option<&'a [isize]>,
    /// Number of elements per buffer; 0 for the default.
    pub buffer_size: usize,
    /// How each operand is accessed inside a buffered reduction's core loop and
    /// similar special cases belong to the implementation, not here.
    pub oa_ndim: Option<usize>,
}

/// Marks an axis an output is explicitly reduced over (`NPY_ITER_REDUCTION_AXIS`).
pub const fn reduction_axis(axis: i32) -> i32 {
    axis + (1 << 30)
}

/// The default size of ufunc and iterator buffers, in elements.
pub const DEFAULT_BUFFER_SIZE: usize = 8192;

/// Where an operand of a finished iterator construction lives.
pub enum OperandKind {
    /// The array that was passed in.
    Original,
    /// A new array for a missing operand.
    Allocated,
    /// A temporary copy of the array that was passed in. If `write_back` is set
    /// its contents are copied back when the iterator is closed.
    Copied { write_back: bool },
    /// No array at all.
    Virtual,
}

/// See the [module documentation](self).
///
/// Iterating looks like this, with an inner loop that handles
/// `inner_size()` elements at a time when `EXTERNAL_LOOP` is set:
///
/// ```ignore
/// let mut iter = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Safe, IterOptions::default())? };
/// if iter.iter_size() > 0 {
///     loop {
///         inner(iter.data_ptrs(), iter.inner_size(), iter.inner_strides())?;
///         if !iter.iternext()? { break; }
///     }
/// }
/// iter.close()?;
/// ```
pub struct NdIter {
    _private: (),
}

#[allow(unused_variables)]
impl NdIter {
    /// `NpyIter_AdvancedNew`
    ///
    /// # Safety
    /// The operands must be valid for the accesses their flags announce until
    /// the iterator is closed.
    pub unsafe fn new(
        ops: &[IterOperand],
        flags: IterFlags,
        order: Order,
        casting: Casting,
        options: IterOptions<'_>,
    ) -> Result<NdIter> {
        todo!()
    }

    /// Advances to the next element or inner loop. False when finished. Can fail
    /// because buffers are filled and flushed here.
    pub fn iternext(&mut self) -> Result<bool> {
        todo!()
    }

    /// Pointers to the current elements (`NpyIter_GetDataPtrArray`).
    pub fn data_ptrs(&self) -> &[*mut u8] {
        todo!()
    }

    /// Number of elements the inner loop has to process
    /// (`*NpyIter_GetInnerLoopSizePtr`).
    pub fn inner_size(&self) -> isize {
        todo!()
    }

    /// `NpyIter_GetInnerStrideArray`
    pub fn inner_strides(&self) -> &[isize] {
        todo!()
    }

    /// The inner strides that are the same for every inner loop, `None` for the
    /// others (`NpyIter_GetInnerFixedStrideArray`).
    pub fn inner_fixed_strides(&self) -> smallvec::SmallVec<[Option<isize>; 4]> {
        todo!()
    }

    pub fn iter_size(&self) -> isize {
        todo!()
    }

    pub fn ndim(&self) -> usize {
        todo!()
    }

    pub fn nop(&self) -> usize {
        todo!()
    }

    /// The iteration shape, in C order of the original axes.
    pub fn shape(&self) -> Result<crate::dims::Dims> {
        todo!()
    }

    /// The dtypes elements are presented in.
    pub fn dtypes(&self) -> &[DType] {
        todo!()
    }

    /// The array behind an operand: the one passed in, or its replacement.
    pub fn operand(&self, i: usize) -> Option<&RawArray> {
        todo!()
    }

    pub fn operand_kind(&self, i: usize) -> OperandKind {
        todo!()
    }

    /// Hands over an operand the iterator allocated.
    pub fn take_allocated(&mut self, i: usize) -> Option<Allocated> {
        todo!()
    }

    /// Whether running the iterator needs the host interpreter
    /// (`NpyIter_IterationNeedsAPI`).
    pub fn needs_host(&self) -> bool {
        todo!()
    }

    /// Combined flags of all casts (`NpyIter_GetTransferFlags`).
    pub fn transfer_flags(&self) -> LoopFlags {
        todo!()
    }

    /// Whether a reduction operand is seen for the first time, so that it must
    /// be initialised (`NpyIter_IsFirstVisit`).
    pub fn is_first_visit(&self, i: usize) -> bool {
        todo!()
    }

    pub fn reset(&mut self) -> Result<()> {
        todo!()
    }

    /// `NpyIter_ResetBasePointers`
    ///
    /// # Safety
    /// The new pointers must be valid like the operands of [`NdIter::new`].
    pub unsafe fn reset_base_pointers(&mut self, pointers: &[*mut u8]) -> Result<()> {
        todo!()
    }

    pub fn reset_to_iter_index_range(&mut self, start: isize, end: isize) -> Result<()> {
        todo!()
    }

    pub fn remove_axis(&mut self, axis: usize) -> Result<()> {
        todo!()
    }

    pub fn remove_multi_index(&mut self) -> Result<()> {
        todo!()
    }

    pub fn enable_external_loop(&mut self) -> Result<()> {
        todo!()
    }

    /// Flushes buffers and writes temporary copies back
    /// (`NpyIter_Deallocate`). Dropping the iterator does the same but cannot
    /// report errors.
    pub fn close(self) -> Result<()> {
        todo!()
    }
}
