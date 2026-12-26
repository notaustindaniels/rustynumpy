//! What an iterator consists of (`nditer_impl.h`).

use super::buffers::Buffers;
use super::next::{AdvanceFn, advance_single};
use super::operands::Operand;
use crate::dtype::DType;
use crate::flags::bit_flags;
use crate::transfer::LoopFlags;
use smallvec::SmallVec;

/// One value per operand.
pub(super) type PerOp<T> = SmallVec<[T; 4]>;
/// One value per operand and one for the flat index, which is advanced along
/// with the data pointers.
pub(super) type PerStride<T> = SmallVec<[T; 5]>;
/// One value per axis.
pub(super) type PerAxis<T> = SmallVec<[T; 8]>;

/// `n` times the same value. Filling all of the space in the vector itself is
/// faster than a loop.
#[inline]
pub(super) fn filled<T: Copy, const N: usize>(value: T, n: usize) -> SmallVec<[T; N]>
where
    [T; N]: smallvec::Array<Item = T>,
{
    if n <= N {
        SmallVec::from_buf_and_len([value; N], n)
    } else {
        SmallVec::from_elem(value, n)
    }
}

bit_flags! {
    /// What kind of iterator this is (`NPY_ITFLAG_*`). The values are visible in
    /// an error message.
    ItFlags: u32 {
        /// The axis permutation is the identity.
        IDENTPERM = 1 << 0;
        /// The permutation has negative entries, for axes walked backwards.
        NEGPERM = 1 << 1;
        /// A flat index is tracked.
        HASINDEX = 1 << 2;
        /// A multi-index is tracked.
        HASMULTIINDEX = 1 << 3;
        /// The caller chose the order of iteration.
        FORCEDORDER = 1 << 4;
        /// The caller runs the inner loop.
        EXLOOP = 1 << 5;
        /// Only a range of the iteration may be asked for.
        RANGE = 1 << 6;
        BUFFER = 1 << 7;
        /// The inner loop may exceed the buffer size if nothing needs a buffer.
        GROWINNER = 1 << 8;
        /// There is nothing to advance to.
        ONEITERATION = 1 << 9;
        /// Buffers will be allocated by the first reset.
        DELAYBUF = 1 << 10;
        /// Some operand is reduced. After the buffering setup: iterate buffers in
        /// a double loop.
        REDUCE = 1 << 11;
    }
}

bit_flags! {
    /// What is known about an operand (`NPY_OP_ITFLAG_*`).
    OpItFlags: u16 {
        WRITE = 0x0001;
        READ = 0x0002;
        /// Elements must be converted, swapped or moved to aligned memory.
        CAST = 0x0004;
        /// The operand is never buffered.
        BUFNEVER = 0x0008;
        /// The buffer can be filled with a single stride (not counting the outer
        /// loop of a reduction).
        BUF_SINGLESTRIDE = 0x0010;
        REDUCE = 0x0020;
        /// The operand is for temporary use.
        VIRTUAL = 0x0040;
        /// Only elements selected by the mask operand are written back.
        WRITEMASKED = 0x0080;
        /// The buffer was filled completely, so that it can be used again if the
        /// operand has not moved.
        BUF_REUSABLE = 0x0100;
        /// The operand must be copied because it overlaps another.
        FORCECOPY = 0x0200;
        /// The copy must be written back in the end.
        HAS_WRITEBACK = 0x0400;
        /// The caller wants contiguous memory.
        CONTIG = 0x0800;
    }
}

/// The state of an iterator (`NpyIter`).
///
/// Its size is chosen with care: up to about a kilobyte, the C library hands out
/// memory a lot faster.
pub(super) struct State {
    pub itflags: ItFlags,
    /// Combined flags of all functions that fill or write back buffers.
    pub transfer_flags: LoopFlags,
    /// Whether some of NumPy's functions for the same casts need the Python API.
    pub needs_api_in_numpy: bool,
    pub advance: AdvanceFn,
    pub ndim: usize,
    pub nop: usize,
    /// The operand with the mask for all `WRITEMASKED` ones.
    pub maskop: Option<usize>,
    /// The number of elements, or -1 if it is too large for an `isize`.
    pub itersize: isize,
    /// The range to iterate over.
    pub iterstart: isize,
    pub iterend: isize,
    /// The current position. Only kept up to date with a range or buffers.
    pub iterindex: isize,
    /// Pointers to the current elements, or to those at the start of the buffers.
    /// The last entry is for the flat index, which is an integer.
    pub data_ptrs: PerStride<*mut u8>,
    pub axes: Axes,
    /// Only for buffered iterators.
    pub buffers: Option<Box<Buffers>>,
    /// Data pointers for the first element, and the distance to the arrays' own
    /// data pointers.
    pub reset_ptrs: PerStride<*mut u8>,
    pub base_offsets: PerStride<isize>,
    /// Which axis of the caller's, counted from the last one, each axis of the
    /// iterator is. `-1 - n` for axis `n` if it is walked backwards.
    pub perm: PerAxis<i8>,
    pub op_itflags: PerOp<OpItFlags>,
    /// The dtypes that elements are presented in.
    pub dtypes: PerOp<DType>,
    /// `None` only during the construction.
    pub operands: SmallVec<[Option<Operand>; 3]>,
}

impl State {
    /// An iterator over `ndim` axes for `nop` operands that are still to be added.
    pub fn new(itflags: ItFlags, ndim: usize, nop: usize) -> Box<State> {
        // The memory comes first, so that the state can be built in place.
        let memory = Box::new_uninit();
        let state = State {
            itflags,
            transfer_flags: LoopFlags::NONE,
            needs_api_in_numpy: false,
            advance: advance_single,
            ndim,
            nop,
            maskop: None,
            itersize: 0,
            iterstart: 0,
            iterend: 0,
            iterindex: 0,
            data_ptrs: filled(std::ptr::null_mut(), nop + 1),
            axes: Axes::new(ndim, nop),
            buffers: None,
            reset_ptrs: filled(std::ptr::null_mut(), nop + 1),
            base_offsets: filled(0, nop + 1),
            perm: identity(ndim),
            op_itflags: SmallVec::new(),
            dtypes: SmallVec::new(),
            operands: SmallVec::new(),
        };
        Box::write(memory, state)
    }

    /// Pointers to the current elements, in the arrays or in buffers, followed by
    /// the flat index.
    #[inline]
    pub fn user_ptrs(&self) -> &[*mut u8] {
        match &self.buffers {
            Some(buffers) => &buffers.user_ptrs,
            None => &self.data_ptrs,
        }
    }

    /// How many strides are in use per axis: the operands' and the flat index'.
    #[inline]
    pub fn nstrides(&self) -> usize {
        self.nop + self.itflags.contains(ItFlags::HASINDEX) as usize
    }
}

/// The permutation that leaves axes where they are.
pub(super) fn identity(ndim: usize) -> PerAxis<i8> {
    if ndim <= 8 {
        PerAxis::from_buf_and_len([0, 1, 2, 3, 4, 5, 6, 7], ndim)
    } else {
        (0..ndim as i8).collect()
    }
}

/// Length, position and strides of every iterator axis, fastest axis first
/// (`NpyIter_AxisData`).
///
/// They are kept in one block: for each axis the length, the position, one
/// stride per operand and one for the flat index. There is always at least one
/// axis; the iteration over nothing but 0-d operands has one of length 1.
#[derive(Clone)]
pub(super) struct Axes {
    words: SmallVec<[isize; 32]>,
    step: usize,
}

/// Where the length and the position are in an axis' words.
pub(super) const SHAPE: usize = 0;
pub(super) const INDEX: usize = 1;
pub(super) const STRIDES: usize = 2;

/// Words per axis for `nop` operands.
pub(super) const fn axis_words(nop: usize) -> usize {
    STRIDES + nop + 1
}

impl Axes {
    fn new(ndim: usize, nop: usize) -> Axes {
        let step = axis_words(nop);
        let mut words = filled(0, ndim.max(1) * step);
        words[SHAPE] = 1;
        Axes { words, step }
    }

    #[inline]
    pub fn shape(&self, axis: usize) -> isize {
        self.words[axis * self.step + SHAPE]
    }

    #[inline]
    pub fn set_shape(&mut self, axis: usize, shape: isize) {
        self.words[axis * self.step + SHAPE] = shape;
    }

    #[inline]
    pub fn index(&self, axis: usize) -> isize {
        self.words[axis * self.step + INDEX]
    }

    #[inline]
    pub fn set_index(&mut self, axis: usize, index: isize) {
        self.words[axis * self.step + INDEX] = index;
    }

    /// The strides of all operands and of the flat index along an axis.
    #[inline]
    pub fn strides(&self, axis: usize) -> &[isize] {
        let start = axis * self.step;
        &self.words[start + STRIDES..start + self.step]
    }

    #[inline]
    pub fn strides_mut(&mut self, axis: usize) -> &mut [isize] {
        let start = axis * self.step;
        &mut self.words[start + STRIDES..start + self.step]
    }

    /// The words of the first axis.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut isize {
        self.words.as_mut_ptr()
    }

    /// Moves the axes `from..end` so that the first one ends up at `to`. What
    /// follows them stays as it is.
    pub fn move_axes(&mut self, from: usize, end: usize, to: usize) {
        self.words
            .copy_within(from * self.step..end * self.step, to * self.step);
    }

    /// Exchanges two axes.
    pub fn swap(&mut self, a: usize, b: usize) {
        for word in 0..self.step {
            self.words.swap(a * self.step + word, b * self.step + word);
        }
    }

    /// Puts axis `order[i]` at position `i`.
    pub fn permute(&mut self, order: &[i8]) {
        let old = self.words.clone();
        for (new, &axis) in order.iter().enumerate() {
            let from = axis as usize * self.step;
            self.words[new * self.step..][..self.step]
                .copy_from_slice(&old[from..from + self.step]);
        }
    }
}
