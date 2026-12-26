//! The options of `nditer` and their names (`NPY_ITER_*` in `ndarraytypes.h`, the flag
//! converters of `nditer_pywrap.c`, `NPY_ITFLAG_*` and `NPY_OP_ITFLAG_*` in `nditer_impl.h`).

use std::str::FromStr;

use bitflags::bitflags;

use crate::args::{Casting, Order};
use crate::array::NdArray;
use crate::dtype::DType;
use crate::error::{Error, Result};

bitflags! {
    /// Options for the whole iterator (`flags=`), with the bit values of NumPy's C API.
    ///
    /// ```
    /// use rustynumpy_core::iter::IterFlags;
    /// let f = IterFlags::from_names(["buffered", "external_loop"])?;
    /// assert_eq!(f, IterFlags::BUFFERED | IterFlags::EXTERNAL_LOOP);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
    pub struct IterFlags: u32 {
        /// Track the position in C order.
        const C_INDEX = 0x0001;
        /// Track the position in Fortran order.
        const F_INDEX = 0x0002;
        /// Track one index for every axis.
        const MULTI_INDEX = 0x0004;
        /// Values are the longest possible one-dimensional pieces instead of single elements.
        const EXTERNAL_LOOP = 0x0008;
        /// Convert all operands to one dtype that holds the values of all of them.
        const COMMON_DTYPE = 0x0010;
        /// Allow dtypes with references, such as `object`.
        const REFS_OK = 0x0020;
        /// Allow operands without elements.
        const ZEROSIZE_OK = 0x0040;
        /// Allow written operands to be broadcast, which means a reduction.
        const REDUCE_OK = 0x0080;
        /// Allow a restriction to a part of the iteration, see
        /// [`NdIter::set_iterrange`](super::NdIter::set_iterrange).
        const RANGED = 0x0100;
        /// Copy operands to buffers where they need a conversion.
        const BUFFERED = 0x0200;
        /// Let the pieces grow beyond the size of a buffer if no operand needs one.
        const GROWINNER = 0x0400;
        /// Do not fill the buffers before the first call of
        /// [`NdIter::reset`](super::NdIter::reset).
        const DELAY_BUFALLOC = 0x0800;
        /// Never go backwards along an axis (only in the C API).
        const DONT_NEGATE_STRIDES = 0x1000;
        /// Make temporary copies of written operands that share memory with read ones.
        const COPY_IF_OVERLAP = 0x2000;
        /// Bits that are no global flags are kept, so that the constructor can refuse them.
        const _ = !0;
    }
}

bitflags! {
    /// Options for one operand (an entry of `op_flags=`), with the bit values of NumPy's C API.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
    pub struct OpFlags: u32 {
        /// The operand is read and written.
        const READWRITE = 0x0001_0000;
        /// The operand is only read.
        const READONLY = 0x0002_0000;
        /// The operand is only written.
        const WRITEONLY = 0x0004_0000;
        /// Values are in native byte order.
        const NBO = 0x0008_0000;
        /// Values are aligned.
        const ALIGNED = 0x0010_0000;
        /// Values are contiguous.
        const CONTIG = 0x0020_0000;
        /// Allow a temporary copy of an operand that is read.
        const COPY = 0x0040_0000;
        /// Allow a temporary copy that is written back by
        /// [`NdIter::close`](super::NdIter::close).
        const UPDATEIFCOPY = 0x0080_0000;
        /// Allocate the operand if it is missing.
        const ALLOCATE = 0x0100_0000;
        /// Allocate a plain array, not one of the subclass of the inputs. Has no effect in
        /// Rust, where there are no subclasses.
        const NO_SUBTYPE = 0x0200_0000;
        /// The operand is for temporary use.
        const VIRTUAL = 0x0400_0000;
        /// The operand must not be broadcast.
        const NO_BROADCAST = 0x0800_0000;
        /// Write back buffers only where the `ARRAYMASK` operand is true.
        const WRITEMASKED = 0x1000_0000;
        /// The operand is the mask of the `WRITEMASKED` ones.
        const ARRAYMASK = 0x2000_0000;
        /// The caller goes through the elements in the order of the iterator, so that
        /// identical operands need no copy with [`IterFlags::COPY_IF_OVERLAP`].
        const OVERLAP_ASSUME_ELEMENTWISE = 0x4000_0000;
        /// Bits that are no flags of an operand are kept, so that the constructor can refuse them.
        const _ = !0;
    }
}

impl FromStr for IterFlags {
    type Err = Error;
    fn from_str(name: &str) -> Result<IterFlags> {
        Ok(match name {
            "buffered" => IterFlags::BUFFERED,
            "c_index" => IterFlags::C_INDEX,
            "copy_if_overlap" => IterFlags::COPY_IF_OVERLAP,
            "common_dtype" => IterFlags::COMMON_DTYPE,
            "delay_bufalloc" => IterFlags::DELAY_BUFALLOC,
            "external_loop" => IterFlags::EXTERNAL_LOOP,
            "f_index" => IterFlags::F_INDEX,
            "grow_inner" | "growinner" => IterFlags::GROWINNER,
            "multi_index" => IterFlags::MULTI_INDEX,
            "ranged" => IterFlags::RANGED,
            "refs_ok" => IterFlags::REFS_OK,
            "reduce_ok" => IterFlags::REDUCE_OK,
            "zerosize_ok" => IterFlags::ZEROSIZE_OK,
            _ => crate::bail!(Value, "Unexpected iterator global flag \"{name}\""),
        })
    }
}

impl FromStr for OpFlags {
    type Err = Error;
    fn from_str(name: &str) -> Result<OpFlags> {
        Ok(match name {
            "aligned" => OpFlags::ALIGNED,
            "allocate" => OpFlags::ALLOCATE,
            "arraymask" => OpFlags::ARRAYMASK,
            "copy" => OpFlags::COPY,
            "contig" => OpFlags::CONTIG,
            "nbo" => OpFlags::NBO,
            "no_subtype" => OpFlags::NO_SUBTYPE,
            "no_broadcast" => OpFlags::NO_BROADCAST,
            "overlap_assume_elementwise" => OpFlags::OVERLAP_ASSUME_ELEMENTWISE,
            "readonly" => OpFlags::READONLY,
            "readwrite" => OpFlags::READWRITE,
            "updateifcopy" => OpFlags::UPDATEIFCOPY,
            "virtual" => OpFlags::VIRTUAL,
            "writeonly" => OpFlags::WRITEONLY,
            "writemasked" => OpFlags::WRITEMASKED,
            _ => crate::bail!(Value, "Unexpected per-op iterator flag \"{name}\""),
        })
    }
}

impl IterFlags {
    /// Combination of the flags with these names (`flags=["buffered", ...]`).
    pub fn from_names<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Result<IterFlags> {
        names.into_iter().try_fold(IterFlags::empty(), |f, name| Ok(f | name.as_ref().parse()?))
    }
}

impl OpFlags {
    /// Combination of the flags with these names (`["readonly", "copy"]`).
    pub fn from_names<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Result<OpFlags> {
        names.into_iter().try_fold(OpFlags::empty(), |f, name| Ok(f | name.as_ref().parse()?))
    }
}

/// Entry of [`NdIterOpts::op_axes`] for an axis that the operand does not have
/// (`np.newaxis` or -1).
pub const NEW_AXIS: i32 = -1;

/// Entry of [`NdIterOpts::op_axes`] that reduces the operand along this axis, which must have
/// length one (`NPY_ITER_REDUCTION_AXIS`). `reduction_axis(-1)` reduces along an axis that the
/// operand does not have. In contrast to other axes these need no
/// [`IterFlags::REDUCE_OK`].
pub const fn reduction_axis(axis: i32) -> i32 {
    axis.wrapping_add(1 << 30)
}

/// Splits an entry of `op_axes` into the axis and whether it is a reduction
/// (`npyiter_get_op_axis`).
#[inline]
pub(super) fn split_op_axis(axis: i32) -> (i32, bool) {
    if axis >= reduction_axis(-1) { (axis - reduction_axis(0), true) } else { (axis, false) }
}

/// Optional arguments of [`NdIter::with`](super::NdIter::with) and
/// [`nested_iters`](super::nested_iters).
#[derive(Clone, Debug)]
pub struct NdIterOpts {
    pub flags: IterFlags,
    /// Nothing for the defaults (missing operands are allocated, all others are only read),
    /// one entry for all operands, or one for each.
    pub op_flags: Vec<OpFlags>,
    /// Dtypes of the values: nothing, one entry for all operands, or one for each. `None`
    /// keeps the dtype of the operand, or finds one for an operand that is allocated.
    pub op_dtypes: Vec<Option<DType>>,
    /// Order of the elements. The default `K` follows the memory as closely as possible.
    pub order: Order,
    /// Which conversions between the operands and `op_dtypes` are permitted, by default
    /// only safe ones.
    pub casting: Casting,
    /// For every operand the axis that belongs to each axis of the iterator. `None` stands
    /// for normal broadcasting. See [`NEW_AXIS`] and [`reduction_axis`]. Not used by
    /// `nested_iters`.
    pub op_axes: Option<Vec<Option<Vec<i32>>>>,
    /// Shape of the iterator. Negative entries are taken from the operands. Not used by
    /// `nested_iters`.
    pub itershape: Option<Vec<isize>>,
    /// Elements per buffer; zero for the default of 8192.
    pub buffersize: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for NdIterOpts {
    fn default() -> Self {
        NdIterOpts {
            flags: IterFlags::empty(),
            op_flags: Vec::new(),
            op_dtypes: Vec::new(),
            order: Order::K,
            casting: Casting::Safe,
            op_axes: None,
            itershape: None,
            buffersize: 0,
            __more: (),
        }
    }
}

/// One operand of an iterator: an array, or nothing for an output that the iterator allocates.
///
/// An array that waits for the content of a temporary copy cannot get a second one, so it
/// matters whether two operands are the same object. For references their addresses tell,
/// arrays given by value are all different.
#[derive(Clone, Debug, Default)]
pub struct IterOperand {
    pub(super) array: Option<NdArray>,
    /// Zero for an object that is no other operand.
    pub(super) identity: usize,
}

impl IterOperand {
    /// An array that is the same object as others with this number, unless it is zero.
    pub fn with_identity(array: NdArray, identity: usize) -> IterOperand {
        IterOperand { array: Some(array), identity }
    }

    /// Are these two handles of one object? The arrays have to be alike, too, because an
    /// address can be used again after a conversion.
    pub(super) fn is_same(&self, other: &IterOperand) -> bool {
        other.array.as_ref().is_some_and(|b| self.is_array(b, other.identity))
    }
    pub(super) fn is_array(&self, other: &NdArray, identity: usize) -> bool {
        self.identity != 0
            && self.identity == identity
            && self
                .array
                .as_ref()
                .is_some_and(|a| a.storage().ptr_eq(other.storage()) && identical(a, other))
    }
}

/// Do two arrays have the same elements at the same places?
pub(super) fn identical(a: &NdArray, b: &NdArray) -> bool {
    a.data_ptr() == b.data_ptr()
        && a.shape() == b.shape()
        && a.strides() == b.strides()
        && a.dtype().is_same(b.dtype())
}

impl From<NdArray> for IterOperand {
    fn from(a: NdArray) -> Self {
        IterOperand { array: Some(a), identity: 0 }
    }
}
impl From<&NdArray> for IterOperand {
    fn from(a: &NdArray) -> Self {
        IterOperand::with_identity(a.clone(), std::ptr::from_ref(a).addr())
    }
}
impl From<Option<NdArray>> for IterOperand {
    fn from(a: Option<NdArray>) -> Self {
        a.map(IterOperand::from).unwrap_or_default()
    }
}
impl From<Option<&NdArray>> for IterOperand {
    fn from(a: Option<&NdArray>) -> Self {
        a.map(IterOperand::from).unwrap_or_default()
    }
}
impl From<&Option<NdArray>> for IterOperand {
    fn from(a: &Option<NdArray>) -> Self {
        a.as_ref().into()
    }
}

/// The operands of an iterator: one array, or an array, slice or `Vec` of
/// `NdArray`, `&NdArray` or `Option`s of them.
pub trait IntoIterOperands {
    /// The operands one by one.
    fn into_operands(self) -> Vec<IterOperand>;
}
impl IntoIterOperands for &NdArray {
    fn into_operands(self) -> Vec<IterOperand> {
        vec![self.into()]
    }
}
impl IntoIterOperands for NdArray {
    fn into_operands(self) -> Vec<IterOperand> {
        vec![self.into()]
    }
}
impl<T: Into<IterOperand>, const N: usize> IntoIterOperands for [T; N] {
    fn into_operands(self) -> Vec<IterOperand> {
        self.into_iter().map(Into::into).collect()
    }
}
impl<T: Into<IterOperand>> IntoIterOperands for Vec<T> {
    fn into_operands(self) -> Vec<IterOperand> {
        self.into_iter().map(Into::into).collect()
    }
}
impl<'a, T> IntoIterOperands for &'a [T]
where
    &'a T: Into<IterOperand>,
{
    fn into_operands(self) -> Vec<IterOperand> {
        self.iter().map(Into::into).collect()
    }
}

bitflags! {
    /// What an iterator has found out about itself (`NPY_ITFLAG_*`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub(super) struct ItFlags: u32 {
        /// Axes are in C order.
        const IDENTPERM = 1 << 0;
        /// Some axes run backwards.
        const NEGPERM = 1 << 1;
        const HASINDEX = 1 << 2;
        const HASMULTIINDEX = 1 << 3;
        /// The caller chose the order.
        const FORCEDORDER = 1 << 4;
        const EXLOOP = 1 << 5;
        const RANGE = 1 << 6;
        const BUFFER = 1 << 7;
        const GROWINNER = 1 << 8;
        /// There is one step only.
        const ONEITERATION = 1 << 9;
        /// Buffers wait for the first reset.
        const DELAYBUF = 1 << 10;
        /// Buffers are gone through in a double loop.
        const REDUCE = 1 << 11;
    }
}

bitflags! {
    /// What an iterator has found out about an operand (`NPY_OP_ITFLAG_*`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub(super) struct OpItFlags: u16 {
        const WRITE = 0x0001;
        const READ = 0x0002;
        /// Needs a conversion.
        const CAST = 0x0004;
        /// Is never copied to a buffer.
        const BUFNEVER = 0x0008;
        /// One stride reaches all elements of a buffer.
        const BUF_SINGLESTRIDE = 0x0010;
        /// Is reduced.
        const REDUCE = 0x0020;
        const VIRTUAL = 0x0040;
        const WRITEMASKED = 0x0080;
        /// The buffer still holds the elements at the position that it was filled from.
        const BUF_REUSABLE = 0x0100;
        /// Must be copied because it overlaps with another operand.
        const FORCECOPY = 0x0200;
        const CONTIG = 0x0800;
    }
}
