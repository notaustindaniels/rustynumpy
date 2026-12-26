//! The multi-operand iterator behind ufuncs and `np.nditer`: broadcasting, axis
//! reordering and merging, casting through buffers, reductions, overlap
//! detection and allocation of missing operands.
//!
//! A port of `nditer_impl.h`, `nditer_constr.c`, `nditer_api.c`,
//! `nditer_templ.c.src` and the parts of `nditer_pywrap.c` that do not depend on
//! Python. Methods are named after the `NpyIter_*` functions.
//!
//! * `construct`: checking the arguments, broadcasting, choosing dtypes.
//! * `operands`: allocating and copying arrays, and writing copies back.
//! * `axes`: order and direction of the axes, and merging them.
//! * `buffers`: buffered iteration.
//! * `next`: advancing.
//! * `control`: moving the iterator, and changes after its construction.
//! * `nested`: iterators for nested loops, and names of flags.

mod axes;
mod buffers;
mod construct;
mod control;
mod debug;
mod nested;
mod next;
mod operands;
mod state;
#[cfg(test)]
mod tests;

pub(crate) use construct::{input_cast_error, output_cast_error};
pub use nested::{NestedAxes, nested_iters};

use crate::alloc::{Allocated, allocation_size};
use crate::dims::Dims;
use crate::dtype::{DType, ItemFlags, TypeNum};
use crate::error::{Error, Result};
use crate::flags::bit_flags;
use crate::object::ObjPtr;
use crate::raw::RawArray;
use crate::transfer::LoopFlags;
use axes::original_axis;
use operands::Backing;
use smallvec::SmallVec;
use state::{ItFlags, OpItFlags, State};
use std::sync::Arc;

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

/// Finds the instance of a class of dtypes that an object needs, which only the host
/// can know. For `TypeNum::String` that is one with room for `str(object)`, for
/// example.
pub type DiscoverDType<'a> = dyn Fn(ObjPtr, TypeNum) -> Result<DType> + 'a;

/// The rarely needed arguments of `NpyIter_AdvancedNew`.
#[derive(Clone, Copy, Default)]
pub struct IterOptions<'a> {
    /// For each operand, which of its axes each iterator axis walks: an axis
    /// number, -1 for a new axis, or [`reduction_axis`]`(n)`. `None` for default
    /// broadcasting. Needs `oa_ndim`.
    pub op_axes: Option<&'a [Option<&'a [i32]>]>,
    /// Shape of the iterator, with -1 for axes to infer. Needs `op_axes`.
    pub itershape: Option<&'a [isize]>,
    /// Number of elements per buffer; 0 for the default.
    pub buffer_size: usize,
    /// Whether the buffers are filled with zeros at the start. This is for loops that may
    /// leave out elements of an output, whose buffer is written back nevertheless.
    pub zero_buffers: bool,
    /// The number of iterator axes, which is the length of each entry of
    /// `op_axes` and of `itershape`. `None` (-1 in C) if neither is given: then it
    /// is that of the operand with the most dimensions.
    pub oa_ndim: Option<usize>,
    /// Needed to iterate over arrays of objects with a requested dtype that leaves
    /// something open, such as `'S'` (`PyArray_AdaptDescriptorToArray`).
    pub discover_dtype: Option<&'a DiscoverDType<'a>>,
    /// Something that identifies the array object of each operand, such as its
    /// address, if several operands may be the same object. The values for missing
    /// operands do not matter. An object can be the target of only one temporary
    /// copy.
    pub objects: Option<&'a [usize]>,
}

/// Marks an axis an output is explicitly reduced over (`NPY_ITER_REDUCTION_AXIS`).
pub const fn reduction_axis(axis: i32) -> i32 {
    axis + (1 << 30)
}

/// The default size of ufunc and iterator buffers, in elements.
pub const DEFAULT_BUFFER_SIZE: usize = 8192;

/// Where an operand of a finished iterator construction lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandKind {
    /// The array that was passed in.
    Original,
    /// A new array for a missing operand, also for a virtual one.
    Allocated,
    /// A temporary copy of the array that was passed in. If `write_back` is set
    /// its contents are copied back when the iterator is closed.
    Copied { write_back: bool },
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
///
/// The last line is what writes the remaining buffers and temporary copies back.
/// Without it, when an error made the caller return early, they are discarded.
pub struct NdIter {
    /// Boxed, so that an iterator is cheap to move.
    state: Box<State>,
}

// SAFETY: The contract of `new` covers all threads that use the iterator. What it
// owns can be sent to other threads, and it is only changed through `&mut self`.
unsafe impl Send for NdIter {}
// SAFETY: as above.
unsafe impl Sync for NdIter {}

impl NdIter {
    /// Advances to the next element, or to the next inner loop with an external
    /// loop. False when finished; the iterator must be reset then. Can fail
    /// because buffers are written back and filled here, which casts elements.
    /// Going on after an error is possible, but the current elements have
    /// unspecified values until the buffers are filled again.
    #[inline]
    pub fn iternext(&mut self) -> Result<bool> {
        // SAFETY: `choose_advance` was called after the last change, and `new`
        // requires the operands to be valid.
        unsafe { (self.state.advance)(&mut self.state) }
    }

    /// Pointers to the current elements (`NpyIter_GetDataPtrArray`). They can point
    /// into buffers. Not valid before the first [`reset`](Self::reset) if the
    /// allocation of buffers was delayed.
    #[inline]
    pub fn data_ptrs(&self) -> &[*mut u8] {
        &self.state.user_ptrs()[..self.state.nop]
    }

    /// Pointers to the first elements in the order of iteration, always in the
    /// operands (`NpyIter_GetInitialDataPtrArray`).
    pub fn initial_data_ptrs(&self) -> &[*mut u8] {
        &self.state.reset_ptrs[..self.state.nop]
    }

    /// Number of elements the inner loop has to process
    /// (`*NpyIter_GetInnerLoopSizePtr`). For external loops only.
    #[inline]
    pub fn inner_size(&self) -> isize {
        let iter = &*self.state;
        match &iter.buffers {
            Some(buffers) => buffers.size,
            None if iter.itflags.contains(ItFlags::RANGE) => iter.rest_of_axis(),
            None => iter.axes.shape(0),
        }
    }

    /// Distance between the elements in the inner loop
    /// (`NpyIter_GetInnerStrideArray`).
    #[inline]
    pub fn inner_strides(&self) -> &[isize] {
        match &self.state.buffers {
            Some(buffers) => &buffers.strides,
            None => &self.state.axes.strides(0)[..self.state.nop],
        }
    }

    /// The inner strides that are the same for every inner loop, `None` for the
    /// others (`NpyIter_GetInnerFixedStrideArray`). Since NumPy 2.3 all of them
    /// are.
    pub fn inner_fixed_strides(&self) -> SmallVec<[Option<isize>; 4]> {
        self.inner_strides().iter().copied().map(Some).collect()
    }

    /// The number of elements, or -1 if it does not fit into an `isize`
    /// (`NpyIter_GetIterSize`). The latter is possible with a multi-index, as long
    /// as axes may still be removed.
    pub fn iter_size(&self) -> isize {
        self.state.itersize
    }

    pub fn ndim(&self) -> usize {
        self.state.ndim
    }

    pub fn nop(&self) -> usize {
        self.state.nop
    }

    /// The shape of the iteration (`NpyIter_GetShape`): with a multi-index in the
    /// order of the original axes. Without one the original axes are unknown, and
    /// these are the axes of the iterator, fastest first.
    pub fn shape(&self) -> Dims {
        let iter = &*self.state;
        let mut shape = Dims::from_elem(0, iter.ndim);
        for axis in 0..iter.ndim {
            let to = if self.has_multi_index() {
                original_axis(&iter.perm, axis, iter.ndim).0 as usize
            } else {
                axis
            };
            shape[to] = iter.axes.shape(axis);
        }
        shape
    }

    /// The position along each of the original axes
    /// (`NpyIter_GetGetMultiIndex`). With buffers it is the position of the
    /// buffers' first element.
    pub fn multi_index(&self) -> Result<Dims> {
        let iter = &*self.state;
        if !self.has_multi_index() {
            return Err(Error::value(
                "Cannot retrieve a GetMultiIndex function for an iterator that doesn't track a \
                 multi-index.",
            ));
        }
        if self.has_delayed_buffers() {
            return Err(Error::value(
                "Cannot retrieve a GetMultiIndex function for an iterator that used DELAY_BUFALLOC \
                 before a Reset call",
            ));
        }
        let mut index = Dims::from_elem(0, iter.ndim);
        iter.current_multi_index(&mut index);
        Ok(index)
    }

    /// The flat index of the current element, if one is tracked
    /// (`*NpyIter_GetIndexPtr`). With buffers it is the index of the buffers' first
    /// element.
    pub fn index(&self) -> Option<isize> {
        self.has_index()
            .then(|| self.state.user_ptrs()[self.state.nop] as isize)
    }

    /// The dtypes elements are presented in (`NpyIter_GetDescrArray`).
    pub fn dtypes(&self) -> &[DType] {
        &self.state.dtypes
    }

    /// The array behind an operand: the one passed in, or its replacement
    /// (`NpyIter_GetOperandArray`).
    pub fn operand(&self, i: usize) -> Option<&RawArray> {
        self.state.array(i)
    }

    pub fn operand_kind(&self, i: usize) -> OperandKind {
        match self.state.operands[i]
            .as_ref()
            .map(|operand| &operand.backing)
        {
            Some(Backing::Allocated(_)) => OperandKind::Allocated,
            Some(Backing::Copied { write_back, .. }) => OperandKind::Copied {
                write_back: write_back.is_some(),
            },
            Some(Backing::Original) | None => OperandKind::Original,
        }
    }

    /// Hands over the memory of an operand that the iterator allocated, either for
    /// a missing one or for a temporary copy. `None` for the caller's own arrays,
    /// if it was handed over already, or if a copy of the iterator shares it.
    ///
    /// The iterator goes on using the memory, see the contract of
    /// [`new`](Self::new). It does not write a copy back any more, which is up to the
    /// caller then.
    pub fn take_allocated(&mut self, i: usize) -> Option<Allocated> {
        let backing = &mut self.state.operands[i].as_mut()?.backing;
        let memory = match backing {
            Backing::Original => return None,
            Backing::Allocated(memory) | Backing::Copied { memory, .. } => memory,
        };
        match Arc::try_unwrap(memory.take()?) {
            Ok(allocated) => {
                if let Backing::Copied { write_back, .. } = backing {
                    *write_back = None;
                }
                Some(allocated)
            }
            Err(shared) => {
                *memory = Some(shared);
                None
            }
        }
    }

    /// Whether an operand has no elements although there is something to iterate
    /// over. It looks as if all of its elements were zero then, and what is written
    /// to it is lost.
    pub fn is_stand_in(&self, i: usize) -> bool {
        self.state.is_replaced(i)
    }

    /// An array with the elements of an operand and the axes of the iterator,
    /// slowest first (`NpyIter_GetIterView`). The memory is that of the operand, or
    /// that of the iterator if it is [a stand-in](Self::is_stand_in).
    pub fn iter_view(&self, i: usize) -> Result<RawArray> {
        let iter = &*self.state;
        let Some(Some(operand)) = iter.operands.get(i) else {
            return Err(Error::index(
                "index provided for an iterator view was out of bounds",
            ));
        };
        if self.is_buffered() {
            return Err(Error::value(
                "cannot provide an iterator view when buffering is enabled",
            ));
        }
        let axes = (0..iter.ndim).rev();
        let shape: Dims = axes.clone().map(|axis| iter.axes.shape(axis)).collect();
        let strides: Dims = axes.map(|axis| iter.axes.strides(axis)[i]).collect();
        let dtype = operand.array.dtype.clone();
        // The elements of an operand can come again and again.
        allocation_size(&shape, dtype.itemsize())?;
        Ok(RawArray::new(
            iter.reset_ptrs[i],
            &shape,
            &strides,
            dtype,
            self.is_written(i),
        ))
    }

    /// The strides of all operands along an axis (`NpyIter_GetAxisStrideArray`),
    /// which is one of the original axes with a multi-index, and one of the
    /// iterator's otherwise, fastest first.
    pub fn axis_strides(&self, axis: usize) -> Result<&[isize]> {
        let iter = &*self.state;
        if axis >= iter.ndim {
            return Err(Error::value(
                "axis out of bounds in iterator GetStrideAxisArray",
            ));
        }
        let position = if self.has_multi_index() {
            (0..iter.ndim).find(|&i| original_axis(&iter.perm, i, iter.ndim).0 == axis as isize)
        } else {
            Some(axis)
        };
        match position {
            Some(position) => Ok(&iter.axes.strides(position)[..iter.nop]),
            None => Err(Error::runtime("internal error in iterator perm")),
        }
    }

    /// Strides for an array of the iterator's shape that is laid out in the order
    /// of iteration, with `itemsize` bytes per element
    /// (`NpyIter_CreateCompatibleStrides`).
    pub fn create_compatible_strides(&self, itemsize: isize) -> Result<Dims> {
        let iter = &*self.state;
        if !self.has_multi_index() {
            return Err(Error::runtime(
                "Iterator CreateCompatibleStrides may only be called if a multi-index is being tracked",
            ));
        }
        let mut stride = itemsize;
        let mut strides = Dims::from_elem(0, iter.ndim);
        for axis in 0..iter.ndim {
            let (original, flipped) = original_axis(&iter.perm, axis, iter.ndim);
            if flipped {
                return Err(Error::runtime(
                    "Iterator CreateCompatibleStrides may only be called if DONT_NEGATE_STRIDES was used \
                     to prevent reverse iteration of an axis",
                ));
            }
            strides[original as usize] = stride;
            stride = stride.wrapping_mul(iter.axes.shape(axis));
        }
        Ok(strides)
    }

    /// Whether iterating needs the host interpreter.
    pub fn needs_host(&self) -> bool {
        self.state.transfer_flags.contains(LoopFlags::NEEDS_HOST) || self.has_host_dtypes()
    }

    /// Whether iterating needs the Python API in NumPy
    /// (`NpyIter_IterationNeedsAPI`), which is what `np.nditer.iterationneedsapi`
    /// tells. NumPy's casts need it more often than those here: only
    /// [`needs_host`](Self::needs_host) counts for what may be done without the
    /// interpreter lock.
    pub fn iteration_needs_api(&self) -> bool {
        self.state.needs_api_in_numpy || self.has_host_dtypes()
    }

    fn has_host_dtypes(&self) -> bool {
        let host_flags = ItemFlags::REFCOUNT | ItemFlags::IS_POINTER | ItemFlags::NEEDS_PYAPI;
        self.state
            .dtypes
            .iter()
            .any(|dtype| dtype.flags().intersects(host_flags))
    }

    /// Combined flags of all casts (`NpyIter_GetTransferFlags`). Floating point
    /// errors in casts are not checked for here: callers that report them must do
    /// it unless [`LoopFlags::NO_FP_ERRORS`] is set.
    pub fn transfer_flags(&self) -> LoopFlags {
        self.state.transfer_flags
    }

    /// Whether a reduction operand is seen for the first time, so that it must
    /// be initialised (`NpyIter_IsFirstVisit`). For external loops only. If the
    /// inner stride of the operand is 0, that is true for the first element of the
    /// inner loop only.
    pub fn is_first_visit(&self, i: usize) -> bool {
        let iter = &*self.state;
        let seen_before =
            |axis: usize| iter.axes.strides(axis)[i] == 0 && iter.axes.index(axis) != 0;
        if (0..iter.ndim).any(seen_before) {
            return false;
        }
        match &iter.buffers {
            Some(buffers) => buffers.reduce_pos == 0 || buffers.ops[i].outer_stride != 0,
            None => true,
        }
    }

    pub fn is_buffered(&self) -> bool {
        self.state.itflags.contains(ItFlags::BUFFER)
    }

    /// Whether some operand needs a cast (`NpyIter_RequiresBuffering`). Buffers
    /// can be used without that, for longer inner loops.
    pub fn requires_buffering(&self) -> bool {
        self.is_buffered()
            && self
                .state
                .op_itflags
                .iter()
                .any(|itflags| itflags.contains(OpItFlags::CAST))
    }

    /// Whether inner loops can be longer than the buffer size if there are no
    /// buffers.
    pub fn is_grow_inner(&self) -> bool {
        self.state.itflags.contains(ItFlags::GROWINNER)
    }

    /// The number of elements per buffer, 0 without buffering
    /// (`NpyIter_GetBufferSize`).
    pub fn buffer_size(&self) -> isize {
        self.state
            .buffers
            .as_ref()
            .map_or(0, |buffers| buffers.capacity)
    }

    /// Whether the iterator must be reset before it can be used
    /// (`NpyIter_HasDelayedBufAlloc`).
    pub fn has_delayed_buffers(&self) -> bool {
        self.state.itflags.contains(ItFlags::DELAYBUF)
    }

    pub fn has_external_loop(&self) -> bool {
        self.state.itflags.contains(ItFlags::EXLOOP)
    }

    pub fn has_multi_index(&self) -> bool {
        self.state.itflags.contains(ItFlags::HASMULTIINDEX)
    }

    pub fn has_index(&self) -> bool {
        self.state.itflags.contains(ItFlags::HASINDEX)
    }

    /// Whether an operand was flagged for reading (`NpyIter_GetReadFlags`).
    pub fn is_read(&self, i: usize) -> bool {
        self.state.op_itflags[i].contains(OpItFlags::READ)
    }

    /// Whether an operand was flagged for writing (`NpyIter_GetWriteFlags`).
    pub fn is_written(&self, i: usize) -> bool {
        self.state.op_itflags[i].contains(OpItFlags::WRITE)
    }
}
