//! The N-dimensional array.

mod access;
mod assign;
mod broadcast;
mod flags;
mod fmt;
#[cfg(test)]
mod layout_tests;
mod ndindex;
mod ops;
pub mod overlap;
mod shape;
pub mod stride_tricks;
mod view;

use std::cell::Cell;

use bitflags::bitflags;
use smallvec::SmallVec;

pub use access::{AstypeOpts, Iter, NestedList};
pub(crate) use access::{as_type_arg, same_layout, sized};
pub(crate) use assign::{assign_with, can_cast, may_overlap, require_cast, require_common_cast};
pub use broadcast::{
    broadcast, broadcast_arrays, broadcast_operands, broadcast_shapes, broadcast_to,
};
pub use flags::isfortran;
pub use ndindex::{
    NdEnumerate, NdIndex, isscalar, iterable, ndenumerate, ndim, ndindex, shape, size,
};
pub use overlap::{byte_bounds, may_share_memory, shares_memory};
pub use shape::{
    ReshapeOpts, atleast_1d, atleast_2d, atleast_3d, expand_dims, matrix_transpose, moveaxis,
    permute_dims, ravel, reshape, rollaxis, squeeze, swapaxes, transpose,
};
pub use view::{imag, real};

pub use crate::args::{normalize_axis_index, normalize_axis_tuple};

use crate::args::{
    Dims, IntoShape, MAXDIMS, Order, Strides, c_strides, checked_nbytes, checked_size, f_strides,
    fmt_shape, fmt_tuple,
};
use crate::dtype::{DType, IntoDType, TypeNum};
use crate::element::Element;
use crate::error::{Detail, Error, ErrorKind, Result};
use crate::object::ObjectRef;
use crate::pytext;
use crate::scalar::Scalar;
use crate::storage::Storage;
use crate::strided::best_axis_order;
use crate::strings::vstring;

bitflags! {
    /// Array flags with the bit values of NumPy's C API.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct ArrayFlags: u32 {
        const C_CONTIGUOUS = 0x0001;
        const F_CONTIGUOUS = 0x0002;
        const OWNDATA = 0x0004;
        const ALIGNED = 0x0100;
        const WRITEABLE = 0x0400;
        const WRITEBACKIFCOPY = 0x2000;
        /// Writing issues a warning first (results of `broadcast_arrays`).
        const WARN_ON_WRITE = 0x8000_0000;
    }
}

/// An N-dimensional, strided, dynamically typed array.
///
/// `NdArray` is a *handle*: like assigning a NumPy array to a new name,
/// `clone()` shares the elements, and so do views made by slicing, `reshape`
/// or `transpose`. Writing through one handle is visible through all others.
/// Use [`NdArray::copy`] for an independent array.
///
/// # Thread safety
///
/// Because handles alias mutable memory, `NdArray` is neither `Send` nor
/// `Sync`. All element access goes through raw pointer reads and writes, never
/// through long-lived `&[T]`/`&mut [T]`, which is what makes aliasing handles
/// sound within one thread.
pub struct NdArray {
    data: *mut u8,
    dtype: DType,
    shape: Dims,
    strides: Strides,
    /// Without `WARN_ON_WRITE`, which `warn_on_write` holds.
    flags: ArrayFlags,
    /// The next write issues a warning, which takes the mark away again even
    /// though writing needs `&self` only.
    warn_on_write: Cell<bool>,
    storage: Storage,
}

/// Copy of a shape or strides. Every call of a ufunc makes handles to arrays, and most
/// arrays have few axes, for which this is much faster than `SmallVec::clone`.
#[inline]
fn short_vec<T: Copy + Default>(s: &[T]) -> SmallVec<[T; 4]> {
    let o = T::default();
    match *s {
        [] => SmallVec::new(),
        [a] => SmallVec::from_buf_and_len([a, o, o, o], 1),
        [a, b] => SmallVec::from_buf_and_len([a, b, o, o], 2),
        [a, b, c] => SmallVec::from_buf_and_len([a, b, c, o], 3),
        _ => SmallVec::from_slice(s),
    }
}

impl Clone for NdArray {
    /// Another handle to the same elements.
    #[inline]
    fn clone(&self) -> NdArray {
        NdArray {
            data: self.data,
            dtype: self.dtype.clone(),
            shape: short_vec(&self.shape),
            strides: short_vec(&self.strides),
            flags: self.flags,
            warn_on_write: self.warn_on_write.clone(),
            storage: self.storage.clone(),
        }
    }
}

impl NdArray {
    // ----------------------------------------------------------------- //
    // Construction
    // ----------------------------------------------------------------- //

    /// Assemble an array from raw parts and compute its flags.
    ///
    /// # Safety
    /// * Every element reachable through `data`, `shape` and `strides` must lie
    ///   inside `storage` and hold an initialised value of `dtype`.
    /// * `shape` must pass [`checked_nbytes`], so that `size()` and `nbytes()`
    ///   cannot overflow.
    /// * `writeable` implies `storage.is_writeable()`.
    /// * If `storage` holds references (object, `StringDType`), they may only be
    ///   seen as what they are: no byte or integer view over them.
    pub unsafe fn from_raw_parts(
        storage: Storage,
        data: *mut u8,
        dtype: DType,
        shape: Dims,
        strides: Strides,
        writeable: bool,
    ) -> NdArray {
        debug_assert_eq!(shape.len(), strides.len());
        debug_assert!(
            layout_fits(&storage, data, dtype.itemsize(), &shape, &strides),
            "array layout leaves its storage"
        );
        debug_assert!(!writeable || storage.is_writeable());
        let flags = ArrayFlags::empty();
        let warn_on_write = Cell::new(false);
        let mut a = NdArray { data, dtype, shape, strides, flags, warn_on_write, storage };
        a.flags.set(ArrayFlags::WRITEABLE, writeable);
        a.update_flags();
        a
    }

    /// New array with contiguous elements in the order that `strides` say.
    pub(crate) fn allocate(
        shape: Dims,
        dtype: DType,
        mut strides: Strides,
        zero: bool,
    ) -> Result<NdArray> {
        // Subarray dtypes add their dimensions to the array's.
        if let Some((base, sub)) = dtype.subarray_parts() {
            let fortran = matches!(&strides[..], [a, .., b] if a.unsigned_abs() < b.unsigned_abs());
            let full: Dims = shape.iter().chain(sub).copied().collect();
            if full.len() > MAXDIMS {
                let message = format!("number of dimensions must be within [0, {MAXDIMS}]");
                return Err(Error::value(message));
            }
            let order = if fortran { Order::F } else { Order::C };
            let (base, st) = (base.clone(), strides_for(&full, base.itemsize(), order));
            return Self::allocate(full, base, st, zero);
        }
        if shape.len() > MAXDIMS {
            return Err(Error::value(format!(
                "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
                shape.len()
            )));
        }
        let nbytes = checked_nbytes(&shape, dtype.itemsize())?;
        if nbytes == 0 {
            strides.fill(0); // as NumPy does
        }
        // Structured elements may have padding that no write by field reaches.
        let storage = if zero || dtype.is_refcounted() || dtype.is_structured() {
            Storage::zeroed(nbytes)
        } else {
            unsafe { Storage::uninit(nbytes) }
        };
        let Some(mut storage) = storage else {
            return Err(memory_error(&shape, &dtype, nbytes));
        };
        storage.set_items(&dtype, shape.iter().product());
        let data = storage.as_ptr();
        let mut a = unsafe { Self::from_raw_parts(storage, data, dtype, shape, strides, true) };
        a.flags.insert(ArrayFlags::OWNDATA);
        Ok(a)
    }

    /// New zero-filled array (`np.zeros`). Zero bytes are the zero value of
    /// every dtype except `object`, whose elements become `None` here; `np.zeros`
    /// of the facade fills them with the integer 0.
    pub fn zeros(shape: impl IntoShape, dtype: impl IntoDType) -> Result<NdArray> {
        Self::zeros_order(shape, dtype, Order::C)
    }

    /// [`NdArray::zeros`] with a memory order (`F`, or C for everything else).
    pub fn zeros_order(
        shape: impl IntoShape,
        dtype: impl IntoDType,
        order: Order,
    ) -> Result<NdArray> {
        Self::with_order(&shape.into_shape(), dtype.into_dtype()?, order, true)
    }

    /// New array without initialised contents, for outputs that are about to
    /// be overwritten completely.
    ///
    /// # Safety
    /// Every element must be written before it is read. (Refcounted and
    /// structured dtypes are zeroed, so they are always safe.)
    pub unsafe fn uninit(
        shape: impl IntoShape,
        dtype: impl IntoDType,
        order: Order,
    ) -> Result<NdArray> {
        Self::with_order(&shape.into_shape(), dtype.into_dtype()?, order, false)
    }

    /// [`NdArray::uninit`] for the results of loops on numbers and booleans: single
    /// elements and vectors skip what only other arrays need.
    ///
    /// # Safety
    /// See [`NdArray::uninit`].
    #[inline]
    pub(crate) unsafe fn uninit_numbers(
        shape: &[usize],
        dtype: &DType,
        order: Order,
    ) -> Result<NdArray> {
        debug_assert!(dtype.num().is_number() || dtype.num().is_bool());
        let n = match *shape {
            [] => 1,
            [n] => n,
            _ => return unsafe { Self::uninit(Dims::from_slice(shape), dtype, order) },
        };
        let item = dtype.itemsize();
        let storage = match n.checked_mul(item) {
            Some(nbytes) if nbytes <= isize::MAX as usize => unsafe { Storage::uninit(nbytes) },
            _ => None,
        };
        let Some(storage) = storage else {
            // For the error message.
            return unsafe { Self::uninit(Dims::from_slice(shape), dtype, order) };
        };
        let step = if n == 0 { 0 } else { item as isize };
        Ok(NdArray {
            data: storage.as_ptr(),
            dtype: dtype.clone(),
            shape: short_vec(shape),
            strides: short_vec(&[step][..shape.len()]),
            flags: ArrayFlags::C_CONTIGUOUS
                | ArrayFlags::F_CONTIGUOUS
                | ArrayFlags::OWNDATA
                | ArrayFlags::ALIGNED
                | ArrayFlags::WRITEABLE,
            warn_on_write: Cell::new(false),
            storage,
        })
    }

    /// Like [`NdArray::uninit`], laid out so that iterating it matches the
    /// combined memory order of `like` (the `order='K'` rule).
    ///
    /// # Safety
    /// See [`NdArray::uninit`]. All stride lists must have one entry per axis.
    pub unsafe fn uninit_k_order(
        shape: &[usize],
        dtype: impl IntoDType,
        like: &[&[isize]],
    ) -> Result<NdArray> {
        // SAFETY: the same rules.
        unsafe { Self::uninit_axis_order(shape, dtype, &best_axis_order(shape, like)) }
    }

    /// Like [`NdArray::uninit`], with the axes from the slowest to the fastest one in the
    /// order `axes`.
    ///
    /// # Safety
    /// See [`NdArray::uninit`]. `axes` must be a permutation of the axes.
    pub(crate) unsafe fn uninit_axis_order(
        shape: &[usize],
        dtype: impl IntoDType,
        axes: &[usize],
    ) -> Result<NdArray> {
        let dtype = dtype.into_dtype()?;
        checked_nbytes(shape, dtype.itemsize())?;
        let mut st: Strides = SmallVec::from_elem(0, shape.len());
        let mut acc = dtype.itemsize() as isize;
        for &ax in axes.iter().rev() {
            st[ax] = acc;
            acc *= shape[ax].max(1) as isize;
        }
        Self::allocate(SmallVec::from_slice(shape), dtype, st, false)
    }

    /// One-dimensional array taking ownership of `v` without copying.
    pub fn from_vec<T: Element>(v: Vec<T>) -> NdArray {
        let n = v.len();
        let storage = Storage::from_vec(v);
        let data = storage.as_ptr();
        let step = if n == 0 { 0 } else { size_of::<T>() as isize };
        let mut a = unsafe {
            Self::from_raw_parts(
                storage,
                data,
                T::DTYPE,
                SmallVec::from_slice(&[n]),
                SmallVec::from_slice(&[step]),
                true,
            )
        };
        a.flags.insert(ArrayFlags::OWNDATA);
        a
    }

    /// Array of the given shape taking ownership of C-ordered data.
    pub fn from_shape_vec<T: Element>(shape: impl IntoShape, v: Vec<T>) -> Result<NdArray> {
        let shape = shape.into_shape();
        checked_nbytes(&shape, size_of::<T>())?;
        if checked_size(&shape) != Some(v.len()) {
            return Err(Error::value(format!(
                "cannot reshape array of size {} into shape {}",
                v.len(),
                fmt_shape(&shape)
            )));
        }
        let mut a = Self::from_vec(v);
        if a.size() > 0 {
            a.strides = c_strides(&shape, a.dtype.itemsize());
        } else {
            a.strides = SmallVec::from_elem(0, shape.len());
        }
        a.shape = shape;
        a.update_flags();
        Ok(a)
    }

    /// One-dimensional array copying `s`.
    pub fn from_slice<T: Element>(s: &[T]) -> NdArray {
        Self::from_vec(s.to_vec())
    }

    /// Zero-dimensional array holding `v`.
    pub fn from_elem<T: Element>(v: T) -> NdArray {
        let a = Self::scalar_block(T::DTYPE);
        unsafe { T::write(a.data, v) };
        a
    }

    /// Zero-dimensional array of zeros.
    fn scalar_block(dtype: DType) -> NdArray {
        Self::allocate(SmallVec::new(), dtype, SmallVec::new(), true)
            .expect("memory for a single element")
    }

    /// Zero-dimensional array holding `v`, which keeps its dtype. The array of a
    /// `Void` scalar shares memory with it.
    pub fn from_scalar(v: &Scalar) -> NdArray {
        if let Some(a) = v.number_to_array() {
            return a;
        }
        if let Scalar::Void(a) = v {
            return (**a).clone();
        }
        let a = Self::scalar_block(v.dtype());
        unsafe {
            match v {
                Scalar::Bytes(b) => a.data.copy_from_nonoverlapping(b.as_ptr(), b.len()),
                Scalar::Str(s) => {
                    a.data.copy_from_nonoverlapping(s.as_ptr() as *const u8, size_of_val(&s[..]));
                }
                Scalar::VString(s) => vstring::set(a.data, s.as_deref()),
                Scalar::DateTime(t, _) | Scalar::TimeDelta(t, _) => i64::write(a.data, *t),
                Scalar::Object(o) => ObjectRef::store(o.clone(), a.data),
                _ => unreachable!("numbers and void were handled"),
            }
        }
        a
    }

    // ----------------------------------------------------------------- //
    // Attributes
    // ----------------------------------------------------------------- //

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Byte step along each axis.
    #[inline]
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    /// Number of elements.
    #[inline]
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    #[inline]
    pub fn itemsize(&self) -> usize {
        self.dtype.itemsize()
    }
    /// `size * itemsize`, not counting gaps between elements.
    pub fn nbytes(&self) -> usize {
        self.size() * self.itemsize()
    }
    #[inline]
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }
    #[inline]
    pub fn flags(&self) -> ArrayFlags {
        if self.warn_on_write.get() { self.flags | ArrayFlags::WARN_ON_WRITE } else { self.flags }
    }
    /// Address of the first element.
    #[inline]
    pub fn data_ptr(&self) -> *mut u8 {
        self.data
    }
    /// The memory block this array keeps alive.
    #[inline]
    pub fn storage(&self) -> &Storage {
        &self.storage
    }
    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::C_CONTIGUOUS)
    }
    #[inline]
    pub fn is_f_contiguous(&self) -> bool {
        self.flags.contains(ArrayFlags::F_CONTIGUOUS)
    }
    #[inline]
    pub fn is_aligned(&self) -> bool {
        self.flags.contains(ArrayFlags::ALIGNED)
    }
    #[inline]
    pub fn is_writeable(&self) -> bool {
        self.flags.contains(ArrayFlags::WRITEABLE)
    }
    /// Can kernels use the memory directly: aligned and in native byte order?
    #[inline]
    pub fn is_behaved(&self) -> bool {
        self.is_aligned() && self.dtype.is_native()
    }

    /// Error for writes to read-only arrays. `what` is the subject of the
    /// message: "assignment destination", "output array", ...
    #[inline]
    pub fn require_writeable(&self, what: &str) -> Result<()> {
        if self.is_writeable() && !self.warn_on_write.get() {
            return Ok(());
        }
        self.unusual_write(what)
    }

    #[cold]
    fn unusual_write(&self, what: &str) -> Result<()> {
        if !self.is_writeable() {
            return Err(Error::value(format!("{what} is read-only")));
        }
        broadcast::warn_on_write()?;
        self.warn_on_write.set(false);
        Ok(())
    }

    /// Set the writeable flag of *this handle* (views keep theirs). As long as
    /// the array that owns the memory is read-only, its views cannot be made
    /// writeable.
    pub fn set_writeable(&mut self, writeable: bool) -> Result<()> {
        let owner = self.flags.contains(ArrayFlags::OWNDATA);
        if writeable
            && !(self.storage.is_writeable() && (owner || !self.storage.is_owner_read_only()))
        {
            return Err(Error::value("cannot set WRITEABLE flag to True of this array"));
        }
        if owner {
            self.storage.set_owner_read_only(!writeable);
        }
        self.flags.set(ArrayFlags::WRITEABLE, writeable);
        self.warn_on_write.set(false);
        Ok(())
    }

    /// Set the writeable flag of this handle without asking the array that owns the
    /// memory, for callers that know who may write. Returns false, and changes nothing,
    /// if the memory cannot be written at all.
    #[must_use]
    pub fn force_writeable(&mut self, writeable: bool) -> bool {
        if writeable && !self.storage.is_writeable() {
            return false;
        }
        self.flags.set(ArrayFlags::WRITEABLE, writeable);
        if !writeable {
            self.warn_on_write.set(false);
        }
        true
    }

    /// Set `ALIGNED`, as `setflags(align=...)` does. Aligned arrays may be marked as misaligned, which
    /// only makes loops more careful. Returns `false` and changes nothing if a misaligned array
    /// should be marked as aligned.
    #[must_use]
    pub fn force_aligned(&mut self, aligned: bool) -> bool {
        if aligned && !self.has_aligned_layout() {
            return false;
        }
        self.flags.set(ArrayFlags::ALIGNED, aligned);
        true
    }

    /// Set `OWNDATA`, `WRITEBACKIFCOPY` or `WARN_ON_WRITE`, which have no
    /// meaning for the memory safety of this crate.
    pub fn set_flag(&mut self, flag: ArrayFlags, value: bool) {
        let computed = ArrayFlags::C_CONTIGUOUS
            | ArrayFlags::F_CONTIGUOUS
            | ArrayFlags::ALIGNED
            | ArrayFlags::WRITEABLE;
        debug_assert!(!flag.intersects(computed));
        if flag.contains(ArrayFlags::WARN_ON_WRITE) {
            self.warn_on_write.set(value);
        }
        self.flags.set(flag - computed - ArrayFlags::WARN_ON_WRITE, value);
    }

    /// Recompute the contiguity and alignment flags from the layout.
    pub(crate) fn update_flags(&mut self) {
        let item = self.dtype.itemsize() as isize;
        let (mut c, mut f) = (true, true);
        if !self.shape.contains(&0) {
            let mut sd = item;
            for (&n, &s) in self.shape.iter().zip(&self.strides).rev() {
                if n != 1 {
                    c &= s == sd;
                    sd = sd.wrapping_mul(n as isize);
                }
            }
            let mut sd = item;
            for (&n, &s) in self.shape.iter().zip(&self.strides) {
                if n != 1 {
                    f &= s == sd;
                    sd = sd.wrapping_mul(n as isize);
                }
            }
        }
        self.flags.set(ArrayFlags::C_CONTIGUOUS, c);
        self.flags.set(ArrayFlags::F_CONTIGUOUS, f);
        let aligned = self.has_aligned_layout();
        self.flags.set(ArrayFlags::ALIGNED, aligned);
    }

    /// Is every element at a multiple of the alignment of the dtype?
    fn has_aligned_layout(&self) -> bool {
        let align = self.dtype.alignment().max(1);
        self.shape.contains(&0) || {
            let mut bits = self.data as usize;
            for (&n, &s) in self.shape.iter().zip(&self.strides) {
                if n > 1 {
                    bits |= s as usize;
                }
            }
            bits.is_multiple_of(align)
        }
    }

    // ----------------------------------------------------------------- //
    // Views
    // ----------------------------------------------------------------- //

    /// New handle to the same storage with another dtype or layout. The view is
    /// as writeable as `self` and never owns its data. Prefer
    /// [`NdArray::view_layout`] unless the dtype changes.
    ///
    /// # Safety
    /// Same contract as [`NdArray::from_raw_parts`].
    pub unsafe fn view_raw(
        &self,
        data: *mut u8,
        dtype: DType,
        shape: Dims,
        strides: Strides,
    ) -> NdArray {
        let mut v = unsafe {
            Self::from_raw_parts(
                self.storage.clone(),
                data,
                dtype,
                shape,
                strides,
                self.is_writeable(),
            )
        };
        v.warn_on_write = self.warn_on_write.clone();
        v
    }

    /// View of the same elements with another layout: the first element moves by
    /// `offset` bytes. Fails unless every element lies inside the storage.
    pub fn view_layout(&self, offset: isize, shape: Dims, strides: Strides) -> Result<NdArray> {
        checked_nbytes(&shape, self.itemsize())?;
        let data = self.data.wrapping_offset(offset);
        if shape.len() != strides.len()
            || !layout_fits(&self.storage, data, self.itemsize(), &shape, &strides)
        {
            return Err(Error::value("Given shape and strides would access memory out of bounds."));
        }
        if !references_fit(self, data, &self.dtype, &shape, &strides) {
            return Err(Error::value("strides of an array of references must be whole elements"));
        }
        Ok(unsafe { self.view_raw(data, self.dtype.clone(), shape, strides) })
    }

    /// `a.view()`: another handle to the same elements.
    pub fn view(&self) -> NdArray {
        let mut v = self.clone();
        v.flags.remove(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY);
        if !v.is_aligned() || v.shape.is_empty() {
            // `set_flags` and `resize_in_place` leave flags behind that are not right.
            v.update_flags();
        }
        v
    }

    /// The same handle with an equivalent dtype, e.g. `longlong` for `int64`. Fields may have other
    /// names.
    pub fn with_dtype(mut self, dtype: DType) -> NdArray {
        let is_renamed = || {
            let renamed = dtype.names().and_then(|names| {
                let names: Vec<_> = names.map(str::to_owned).collect();
                self.dtype.with_names(&names).ok()
            });
            renamed.is_some_and(|renamed| renamed.is_equivalent(&dtype))
        };
        let is_same = self.dtype.is_equivalent(&dtype) || is_renamed();
        assert!(is_same, "{:?} is not {dtype:?}", self.dtype);
        self.dtype = dtype;
        self.update_flags();
        self
    }

    /// Give this handle the layout of `other`, a view of the same elements
    /// (assignment to `a.shape` or `a.strides`).
    pub fn set_layout(&mut self, other: &NdArray) {
        assert!(self.storage.ptr_eq(&other.storage) && self.dtype.is_equivalent(&other.dtype));
        self.data = other.data;
        self.shape = other.shape.clone();
        self.strides = other.strides.clone();
        self.update_flags();
    }

    /// Is this the only handle to memory that nobody else can see? Then an
    /// operation that consumes `self` may write its result into it.
    pub fn is_temporary(&self) -> bool {
        self.is_writeable()
            && self.flags.contains(ArrayFlags::OWNDATA)
            && self.storage.is_unique()
            && self.storage.is_exclusive()
    }
}

impl<T: Element> From<Vec<T>> for NdArray {
    fn from(v: Vec<T>) -> Self {
        Self::from_vec(v)
    }
}
impl<T: Element> From<&[T]> for NdArray {
    fn from(v: &[T]) -> Self {
        Self::from_slice(v)
    }
}
impl<T: Element, const N: usize> From<[T; N]> for NdArray {
    fn from(v: [T; N]) -> Self {
        Self::from_slice(&v)
    }
}

/// Does every element of this layout lie inside `storage`?
fn layout_fits(
    storage: &Storage,
    data: *const u8,
    itemsize: usize,
    shape: &[usize],
    strides: &[isize],
) -> bool {
    if itemsize == 0 || shape.contains(&0) {
        return true;
    }
    let start = (data as usize).wrapping_sub(storage.as_ptr() as usize) as isize;
    let (mut lo, mut hi) = (start as i128, start as i128 + itemsize as i128);
    for (&n, &s) in shape.iter().zip(strides) {
        let reach = (n as i128 - 1) * s as i128;
        if reach < 0 {
            lo += reach;
        } else {
            hi += reach;
        }
    }
    lo >= 0 && hi <= storage.nbytes() as i128
}

/// Is the view of `a` with this layout sound with regard to references: does it
/// see references where the memory has some of the same kind, and nothing else
/// there? Always true for plain memory. The layout must lie inside the storage.
///
/// References that lie between the fields of `dtype` do no harm: nothing touches them.
/// That is what `a[['b', 'c']]` leaves of an array with other fields.
fn references_fit(
    a: &NdArray,
    data: *const u8,
    dtype: &DType,
    shape: &[usize],
    strides: &[isize],
) -> bool {
    // Foreign memory does not say what it holds, but `a` is known to be right.
    let (item, origin) = match a.storage.items_dtype() {
        Some(item) => (item, a.storage.as_ptr()),
        None if a.dtype.is_refcounted() => (&a.dtype, a.data),
        None => return !dtype.is_refcounted(),
    };
    if shape.contains(&0) || dtype.itemsize() == 0 {
        return true;
    }
    let unit = item.itemsize();
    let start = (data as isize).wrapping_sub(origin as isize).rem_euclid(unit as isize) as usize;
    if start == 0
        && item.is_same(dtype)
        && shape.iter().zip(strides).all(|(&n, &s)| n <= 1 || s % unit as isize == 0)
    {
        return true;
    }
    // Where elements begin relative to the item of the storage they are in.
    let mut places: SmallVec<[usize; 8]> = SmallVec::from_elem(start, 1);
    let mut seen: SmallVec<[bool; 64]> = SmallVec::from_elem(false, unit);
    seen[start] = true;
    for (&n, &s) in shape.iter().zip(strides) {
        let step = s.rem_euclid(unit as isize) as usize;
        for i in 0..if step == 0 { 0 } else { places.len() } {
            let mut p = places[i];
            for _ in 1..n.min(unit) {
                p = (p + step) % unit;
                if !std::mem::replace(&mut seen[p], true) {
                    places.push(p);
                }
            }
        }
    }
    let (mut have, mut want) = (References::new(), References::new());
    push_references(item, 0, &mut have);
    push_references(dtype, 0, &mut want);
    let size = dtype.itemsize();
    places.iter().all(|&p| {
        // An element may continue in the next items.
        let below = (0..=(p + size) / unit)
            .flat_map(|k| have.iter().map(move |r| Reference { at: r.at + k * unit, ..*r }))
            .filter(|r| r.at + r.size > p && r.at < p + size);
        let mut seen = want.iter().map(|r| Reference { at: r.at + p, ..*r }).peekable();
        let mut hidden = below.filter(|r| seen.next_if_eq(r).is_none());
        let from = |at: usize| at as isize - p as isize;
        !hidden.any(|r| touches(dtype, from(r.at), from(r.at + r.size))) && seen.next().is_none()
    })
}

/// Reference inside of an element.
#[derive(Clone, Copy, PartialEq)]
struct Reference {
    at: usize,
    size: usize,
    kind: TypeNum,
}
type References = SmallVec<[Reference; 4]>;

/// Do the elements of `dtype` use any of the bytes from `lo` to `hi`, which can lie outside?
/// Bytes between its fields are not used.
fn touches(dtype: &DType, lo: isize, hi: isize) -> bool {
    let size = dtype.itemsize() as isize;
    let (lo, hi) = (lo.max(0), hi.min(size));
    if lo >= hi {
        return false;
    }
    if let (TypeNum::Void, Some(fields)) = (dtype.num(), dtype.fields()) {
        return fields
            .iter()
            .any(|f| touches(&f.dtype, lo - f.offset as isize, hi - f.offset as isize));
    }
    if let Some((base, _)) = dtype.subarray_parts() {
        let item = base.itemsize() as isize;
        return (lo / item..=(hi - 1) / item).any(|i| touches(base, lo - i * item, hi - i * item));
    }
    true
}

/// Add the references of `dtype`, which starts at `at`, in the order of memory.
fn push_references(dtype: &DType, at: usize, out: &mut References) {
    if !dtype.is_refcounted() {
        return;
    }
    if let Some(fields) = dtype.fields() {
        let first = out.len();
        for f in fields {
            push_references(&f.dtype, at + f.offset, out);
        }
        out[first..].sort_unstable_by_key(|r| r.at);
    } else if let Some((base, shape)) = dtype.subarray_parts() {
        for i in 0..shape.iter().product() {
            push_references(base, at + i * base.itemsize(), out);
        }
    } else {
        out.push(Reference { at, size: dtype.itemsize(), kind: dtype.num() });
    }
}

fn strides_for(shape: &[usize], itemsize: usize, order: Order) -> Strides {
    match order {
        Order::F => f_strides(shape, itemsize),
        _ => c_strides(shape, itemsize),
    }
}

/// `_ArrayMemoryError._size_to_string` of `_core/_exceptions.py`
fn size_text(nbytes: usize) -> String {
    const UNITS: [&str; 7] = ["bytes", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let mut unit = (nbytes.max(1).ilog2() / 10) as usize;
    if unit == 0 {
        return format!("{nbytes} bytes");
    }
    let mut value = nbytes as f64 / 1024f64.powi(unit as i32);
    // Choose the unit that is right after rounding.
    if value.round_ties_even() == 1024.0 && unit < 6 {
        unit += 1;
        value /= 1024.0;
    }
    // Three digits, or all that are in front of the point.
    let format = if value.round_ties_even() < 1000.0 { "%#.3g" } else { "%#.0f" };
    let value = pytext::percent_format(format, &[value.into()]);
    format!("{} {}", value.unwrap_or_default(), UNITS[unit])
}

/// `numpy._core._exceptions._ArrayMemoryError`
#[cold]
fn memory_error(shape: &[usize], dtype: &DType, nbytes: usize) -> Error {
    let amount = size_text(nbytes);
    let shape_text = fmt_tuple(shape);
    Error::with_detail(
        ErrorKind::Memory,
        format!(
            "Unable to allocate {amount} for an array with shape {shape_text} and data type {dtype}"
        ),
        Detail::Memory { shape: shape.to_vec(), dtype: dtype.clone() },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(v: &[usize]) -> Dims {
        SmallVec::from_slice(v)
    }
    fn steps(v: &[isize]) -> Strides {
        SmallVec::from_slice(v)
    }

    #[test]
    fn views_share_memory() {
        let a = NdArray::from_shape_vec([2, 3], vec![1i64, 2, 3, 4, 5, 6]).unwrap();
        let t = a.t();
        assert_eq!(t.shape(), &[3, 2]);
        assert!(t.is_f_contiguous() && !t.is_c_contiguous());
        assert_eq!(t.to_vec::<i64>().unwrap(), [1, 4, 2, 5, 3, 6]);
        t.set(&[2, 0], 30).unwrap();
        assert_eq!(a.get::<i64>(&[0, 2]).unwrap(), 30);
        assert_eq!(a.iter::<i64>().unwrap().collect::<Vec<_>>(), [1, 2, 30, 4, 5, 6]);
    }

    #[test]
    fn conversion_and_broadcast_assign() {
        let a = NdArray::from_vec(vec![1.9f64, -1.9, f64::NAN]);
        let b = a.astype(DType::I32).unwrap();
        assert_eq!(b.to_vec::<i32>().unwrap(), [1, -1, i32::MIN]);
        let z = NdArray::zeros([2, 3], DType::F32).unwrap();
        z.assign(&b).unwrap();
        assert_eq!(z.get::<f64>(&[1, 1]).unwrap(), -1.0);
        assert!(z.assign(&NdArray::zeros(4, DType::F32).unwrap()).is_err());
    }

    #[test]
    fn typed_reads_are_exact_or_fail() {
        let a = NdArray::from_vec(vec![1.0f64, 2.0]);
        assert_eq!(a.to_vec::<i8>().unwrap(), [1, 2]);
        a.set(&[1], 2.5).unwrap();
        assert_eq!(a.to_vec::<i8>().unwrap_err().kind(), ErrorKind::Value);
        assert_eq!(a.get::<f32>(&[1]).unwrap(), 2.5);
        assert_eq!(NdArray::from_elem(7u8).item::<f64>().unwrap(), 7.0);
        assert!(a.item::<f64>().is_err());
        assert!(matches!(NdArray::from_elem(7u8).to_scalar().unwrap(), Scalar::U8(7)));
    }

    #[test]
    fn read_only_arrays() {
        let mut a = NdArray::zeros(3, DType::U8).unwrap();
        a.set_writeable(false).unwrap();
        assert_eq!(a.fill(1).unwrap_err().message(), "assignment destination is read-only");
        static DATA: [f64; 2] = [1.0, 2.0];
        let mut a = unsafe {
            let s = Storage::foreign(DATA.as_ptr() as *mut u8, 16, false, Box::new(()));
            let p = s.as_ptr();
            NdArray::from_raw_parts(s, p, DType::F64, dims(&[2]), steps(&[8]), false)
        };
        let e = a.set_writeable(true).unwrap_err();
        assert_eq!(e.message(), "cannot set WRITEABLE flag to True of this array");
    }

    #[test]
    #[cfg_attr(miri, ignore)] // asks the allocator for 8 PiB
    fn memory_errors() {
        let e = NdArray::zeros([1 << 40, 1 << 10], DType::F64).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Memory);
        assert_eq!(
            e.message(),
            "Unable to allocate 8.00 PiB for an array with shape (1099511627776, 1024) and data type float64"
        );
    }

    /// The results of NumPy's `_size_to_string`.
    #[test]
    fn sizes_in_messages() {
        for (nbytes, text) in [
            (0, "0 bytes"),
            (1023, "1023 bytes"),
            (1024, "1.00 KiB"),
            (10 * 1024 - 1, "10.0 KiB"),
            (256 << 40, "256. TiB"),
            (1000 << 20, "1000. MiB"),
            (1024 * 1024 - 1, "1.00 MiB"),
            (1 << 62, "4.00 EiB"),
        ] {
            assert_eq!(size_text(nbytes), text);
        }
    }

    #[test]
    fn oversized_shapes_are_errors() {
        // The messages of real NumPy.
        const TOO_BIG: &str = "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.";
        let message = |r: Result<NdArray>| r.unwrap_err().message().into_owned();
        assert_eq!(message(NdArray::zeros([1 << 40, 1 << 40], DType::F64)), TOO_BIG);
        assert_eq!(message(NdArray::zeros([0, 1 << 62, 8], DType::F64)), TOO_BIG);
        let a = NdArray::from_vec(vec![1u8, 2, 3]);
        // 3 * 6148914691236517206 = 2**64 + 2
        let e = message(a.broadcast_to([6148914691236517206usize, 3]));
        assert_eq!(e, "iterator is too large");
    }

    #[test]
    fn view_layout_checks_bounds() {
        let a = NdArray::from_vec(vec![1i32, 2, 3, 4]);
        let v = |off, n: usize, st| a.view_layout(off, dims(&[n]), steps(&[st]));
        assert_eq!(v(12, 4, -4).unwrap().to_vec::<i32>().unwrap(), [4, 3, 2, 1]);
        assert!(v(0, 5, 4).is_err() && v(-4, 1, 4).is_err() && v(8, 4, -4).is_err());
        assert!(v(14, 1, 4).is_err() && v(0, 1 << 60, isize::MAX).is_err());
        assert_eq!(v(1 << 40, 0, 4).unwrap().size(), 0);
        // Arrays of references move in whole elements.
        let o = NdArray::zeros(4, DType::OBJECT).unwrap();
        let v = |off, st| o.view_layout(off, dims(&[2]), steps(&[st]));
        assert!(v(8, 16).is_ok() && v(4, 8).is_err() && v(0, 4).is_err());
    }

    #[test]
    fn empty_arrays_have_zero_strides() {
        assert_eq!(NdArray::zeros([2, 0, 3], DType::F64).unwrap().strides(), &[0, 0, 0]);
        assert_eq!(NdArray::from_vec(Vec::<f64>::new()).strides(), &[0]);
    }

    #[test]
    fn k_order_copy_keeps_layout() {
        let a = NdArray::zeros([2, 3, 4], DType::F64).unwrap();
        let t = a.t().copy_order(Order::K).unwrap();
        assert_eq!(t.strides(), a.t().strides());
        assert_eq!(a.t().copy().unwrap().strides(), &[48, 16, 8]);
        assert_eq!(a.t().copy_order(Order::A).unwrap().strides(), a.t().strides());
    }

    #[test]
    fn subarray_dtypes_add_dimensions() {
        let d = DType::subarray(DType::I16, &[2, 3]).unwrap();
        let a = NdArray::zeros(4, &d).unwrap();
        assert_eq!((a.shape(), a.strides()), (&[4, 2, 3][..], &[12, 6, 2][..]));
    }

    #[test]
    fn nested_subarrays_add_all_their_dimensions() {
        let pair = DType::subarray(DType::I16, &[2]).unwrap();
        let d = DType::subarray(pair, &[3]).unwrap();
        let bytes = NdArray::zeros(4, "V12").unwrap();
        for a in [NdArray::zeros(4, &d).unwrap(), bytes.view_dtype(&d).unwrap()] {
            assert_eq!((a.shape(), a.strides()), (&[4, 3, 2][..], &[12, 4, 2][..]));
            assert_eq!(a.dtype(), &DType::I16);
        }
        let too_many = DType::subarray(d, &[1; MAXDIMS - 1]).unwrap();
        assert!(NdArray::zeros((), &too_many).is_err());
        assert!(NdArray::zeros((), "V12").unwrap().view_dtype(&too_many).is_err());
    }

    #[test]
    fn assignment_keeps_what_the_dtype_leaves_out() {
        let whole = "u1,u1,u1".into_dtype().unwrap();
        let ends = whole.select_fields(&["f0", "f2"]).unwrap();
        let a = NdArray::from_vec(vec![1u8; 6]);
        let b = NdArray::from_vec(vec![2u8; 6]);
        let [to, from] = [&a, &b].map(|a| a.view_dtype(&whole).unwrap().view_dtype(&ends).unwrap());
        to.assign(&from).unwrap();
        assert_eq!(a.to_vec::<u8>().unwrap(), [2, 1, 2, 2, 1, 2]);
    }

    #[test]
    fn scalars_become_arrays_and_back() {
        let text: Scalar = "abc".into();
        let a = NdArray::from_scalar(&text);
        assert_eq!(a.dtype(), &DType::str_(3));
        assert_eq!(a.to_scalar().unwrap().as_text().unwrap(), "abc");
        let long = "a text of more than fifteen bytes".to_owned();
        let a = NdArray::from_scalar(&Scalar::VString(Some(long.clone())));
        assert_eq!(a.to_scalar().unwrap().as_text(), Some(long));
        let a = NdArray::from_scalar(&Scalar::LongDouble(1.5));
        assert!(a.dtype().is_same(&DType::LONGDOUBLE));
        assert!(matches!(a.to_scalar().unwrap(), Scalar::LongDouble(1.5)));
    }

    #[test]
    fn temporaries() {
        let a = NdArray::from_vec(vec![1.0f64]);
        assert!(a.is_temporary());
        let b = a.clone();
        assert!(!a.is_temporary());
        drop(b);
        assert!(a.is_temporary() && !a.view().is_temporary());
    }
}
