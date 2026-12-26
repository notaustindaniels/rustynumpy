//! The array types.

#![allow(unsafe_code)]

mod convert;
pub(crate) mod fmt;
mod index;
mod layout;
mod memory;
mod operators;
mod owned;
mod shape;
mod typed;
mod view_mut;

pub(crate) use convert::Elements as ElementIter;
pub use convert::{IntoIter, Iter, Unpack};
pub(crate) use fmt::Printer;
pub use index::Brackets;
pub use layout::Flags;
pub use owned::Array;
pub use typed::{TypedIter, TypedIterMut, TypedView, TypedViewMut};
pub use view_mut::{ArrayViewMut, Elements, NotBool, PartsMut};

use crate::args::{IntoShape, IntoView};
use crate::error::Result;
use crate::{ArrayLike, DType, Element, IntoDType, calls};
use memory::Memory;
use rustynumpy_core as engine;
use rustynumpy_core::dims::{self, Dims};
use rustynumpy_core::overlap::{Overlap, solve_may_have_internal_overlap};
use rustynumpy_core::{Order, RawArray, TypeNum};
use smallvec::SmallVec;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

/// `np.ndarray` as something to read from: any number of dimensions, and a dtype that is known
/// at run time.
///
/// This is what [`get`](Self::get), [`reshape`](Self::reshape) and [`t`](Self::t) return. It
/// shares the memory with the [`Array`] that it was made from, and keeps that memory alive. Or
/// it borrows the elements of a slice, for the lifetime `'a`.
///
/// ```
/// use rustynumpy as np;
///
/// fn mean_of_first_row(matrix: &np::ArrayView<'_>) -> np::Result<f64> {
///     matrix.get(0)?.mean(())?.item()
/// }
///
/// let a = np::array([[1.0, 2.0], [3.0, 4.0]]);
/// let data = [1.0, 2.0, 3.0, 4.0];
/// assert_eq!(mean_of_first_row(&a)?, 1.5);
/// assert_eq!(mean_of_first_row(&a.t())?, 2.0);
/// assert_eq!(mean_of_first_row(&np::ArrayView::new(&data, (1, 4))?)?, 2.5);
/// # Ok::<(), np::Error>(())
/// ```
///
/// An [`Array`] is a view, too: all methods of this type work with it. Only arrays have methods
/// that change elements; a view becomes one by [`into_owned`](Self::into_owned).
///
/// # A view never changes
///
/// This is the one great difference to Python, where views see the changes of the array and
/// the array those of the view. Here, a view shows what there was when it was made:
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([1, 2, 3]);
/// let view = a.get(1..)?;
/// a.set(1, 20)?;
/// assert_eq!(a, [1, 20, 3]);
/// assert_eq!(view, [2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// To write into a part of an array, borrow the part with [`slice_mut`](Array::slice_mut), or
/// use [`set`](Array::set) and [`update`](Array::update).
///
/// # Elements
///
/// | | |
/// |---|---|
/// | [`a.item::<f64>()?`](Self::item) | the only element |
/// | [`a.at::<f64>((i, j))?`](Self::at) | one element |
/// | [`a.unpack::<f64, 3>()?`](Self::unpack) | `x, y, z = a` |
/// | [`a.to_vec::<f64>()?`](Self::to_vec) | all, in C order |
/// | [`a.iter::<f64>()?`](Self::iter) | one after the other |
/// | [`a.typed::<f64>()?`](Self::typed) | borrowed, for fast loops: `view[(i, j)]` |
///
/// All but the last convert the elements if no information gets lost.
pub struct ArrayView<'a> {
    /// Never flagged as writeable, since functions of the engine take that for a permission.
    raw: RawArray,
    memory: Memory<'a>,
}

// Everything `unsafe` in this crate rests on these invariants of `ArrayView`, and of `Array`,
// which contains one:
//
// 1. Every element lies in the block, or in what is borrowed for `'a`, and `raw.data` was
//    derived from a pointer to all of that. The size of the shape fits into an `isize`, also
//    for elements without bytes, and no dimension is negative. An array without elements may
//    have any pointer.
// 2. All these bytes are initialised, also those between the fields of a struct. They can have
//    any value, also those of booleans, like in NumPy: whoever makes a `bool` out of one has to
//    look at it first.
// 3. The dtype was checked when its `DType` was made: no element needs Python. It is not a
//    subarray, whose axes belong to the array (see `with_axes_of`): the engine counts elements
//    by the shape alone, and would leave out the others or write beyond the end.
// 4. While an array exists, nobody writes to its elements, except through this array, if
//    `make_mut` said that it may.
// 5. Elements that own memory (strings of any length) are those of the block, which releases
//    all of them once.
//
// Whether elements overlap is unknown: `make_mut` finds out.
//
// `ArrayView` must not implement `Drop`, or else a view that is not used anymore would still
// borrow the array until it goes out of scope.

// SAFETY: the memory is only read through a shared reference, from any thread (4). Nothing
// belongs to a thread (3).
unsafe impl Send for ArrayView<'_> {}
// SAFETY: as above.
unsafe impl Sync for ArrayView<'_> {}
// Arrays are changed as a whole. One that a panic interrupted may have some new and some old
// elements, but all of them are valid.
impl std::panic::UnwindSafe for ArrayView<'_> {}
impl std::panic::RefUnwindSafe for ArrayView<'_> {}

/// Shares the memory, which takes no time.
impl Clone for ArrayView<'_> {
    #[inline]
    fn clone(&self) -> Self {
        ArrayView {
            raw: self.raw.clone(),
            memory: self.memory.clone(),
        }
    }
}

/// `np.array([])`
impl Default for ArrayView<'_> {
    #[inline]
    fn default() -> Self {
        let nowhere = NonNull::<f64>::dangling().as_ptr().cast();
        let dtype = engine::DType::builtin(TypeNum::FLOAT64);
        ArrayView {
            raw: RawArray::contiguous(nowhere, &[0], dtype, false),
            memory: Memory::Borrowed(PhantomData),
        }
    }
}

/// Checks a shape, and returns the number of elements.
pub(crate) fn check_shape(shape: &[isize], itemsize: usize) -> engine::Result<usize> {
    // Also refuses negative dimensions, and more than 64 of them. Arrays of elements without
    // bytes must have a size that fits into an `isize`, too.
    engine::alloc::allocation_size(shape, itemsize.max(1))?;
    Ok(dims::product(shape) as usize)
}

/// Whether no two elements have a byte in common. `false` if that is not easy to see.
pub(crate) fn has_separate_elements(raw: &RawArray) -> bool {
    is_nested(raw) || solve_may_have_internal_overlap(raw, 1) == Overlap::No
}

/// Whether the parts along each axis lie farther apart than all that the axes with smaller strides
/// reach. This is so for whatever slices, fields, diagonals and transposes show of a contiguous
/// array. The solver gives up on some fields that are arrays, which would be copied for nothing.
fn is_nested(raw: &RawArray) -> bool {
    if raw.is_c_contiguous() || raw.shape.contains(&0) {
        return true;
    }
    let mut axes: SmallVec<[(usize, usize); 8]> = (raw.strides.iter().zip(&raw.shape))
        .filter(|&(_, &dim)| dim > 1)
        .map(|(stride, &dim)| (stride.unsigned_abs(), dim as usize))
        .collect();
    axes.sort_unstable();
    let mut reach = raw.itemsize();
    axes.iter().all(|&(stride, dim)| {
        let is_outside = stride >= reach;
        reach = stride.saturating_mul(dim - 1).saturating_add(reach);
        is_outside
    })
}

/// Whether two elements are known to have a byte in common. For assertions: this looks harder than
/// [`has_separate_elements`], and in doubt it says `false`.
pub(crate) fn has_shared_elements(raw: &RawArray) -> bool {
    solve_may_have_internal_overlap(raw, 1000) == Overlap::Yes
}

/// The elements of a dtype like `(2,)f8` are arrays. NumPy adds their axes to those of the array,
/// so that no array ever has such a dtype. This is the shape and dtype it has instead.
pub(crate) fn with_axes_of(shape: &[isize], dtype: &engine::DType) -> (Dims, engine::DType) {
    let (mut shape, mut dtype) = (Dims::from_slice(shape), dtype);
    while let Some((base, axes)) = dtype.subarray_info() {
        shape.extend_from_slice(axes);
        dtype = base;
    }
    (shape, dtype.clone())
}

fn shape_mismatch(len: usize, shape: &[isize]) -> engine::Error {
    engine::Error::value(format!(
        "cannot reshape array of size {len} into shape {}",
        dims::shape_string(shape)
    ))
}

impl<'a> ArrayView<'a> {
    pub(crate) fn of_slice<T: Element>(data: &'a [T]) -> ArrayView<'a> {
        let raw = RawArray::contiguous(
            data.as_ptr().cast_mut().cast(),
            &[data.len() as isize],
            engine::DType::builtin(T::NUM),
            false,
        );
        ArrayView {
            raw,
            memory: Memory::Borrowed(PhantomData),
        }
    }

    /// Sizes and indices, which NumPy has as signed integers.
    pub(crate) fn of_sizes(data: &'a [usize]) -> ArrayView<'a> {
        let mut array = ArrayView::of_slice(data);
        if data.iter().all(|&size| isize::try_from(size).is_ok()) {
            array.raw.dtype = engine::DType::builtin(TypeNum::INTP);
        }
        array
    }

    /// An array without dimensions.
    pub(crate) fn of_ref<T: Element>(number: &'a T) -> ArrayView<'a> {
        let mut array = ArrayView::of_slice(std::slice::from_ref(number));
        array.raw = array.raw.with_layout(&[], &[]);
        array
    }

    /// Another layout of the same memory.
    ///
    /// # Safety
    /// `raw` must fulfil the invariants. Its elements must be elements of `self`, or bytes in
    /// between.
    pub(crate) unsafe fn with_raw(&self, mut raw: RawArray) -> ArrayView<'a> {
        raw.flags = raw.flags.without(engine::ArrayFlags::WRITEABLE);
        ArrayView {
            raw,
            memory: self.memory.clone(),
        }
    }

    /// The layout, for the engine. The elements can be read for as long as `self` is borrowed.
    #[inline]
    pub(crate) fn raw(&self) -> &RawArray {
        debug_assert!(!self.raw.is_writeable());
        &self.raw
    }

    /// Borrows this array. Unlike a clone, this does not count as another owner of the memory:
    /// the compiler makes sure that the array does not change while the view exists.
    #[inline]
    pub fn view(&self) -> ArrayView<'_> {
        ArrayView {
            raw: self.raw.clone(),
            memory: Memory::Borrowed(PhantomData),
        }
    }

    /// Calls a function with a pointer to each element in C order.
    pub(crate) fn for_each_element(&self, mut f: impl FnMut(*mut u8)) {
        let ops = [(self.raw.data, &self.raw.strides[..])];
        let elements = engine::raw::StridedLoop::new_c_order(&self.raw.shape, ops);
        let result = elements.for_each(|[data], [stride], n| {
            for i in 0..n as isize {
                f(data.wrapping_offset(i * stride));
            }
            Ok(())
        });
        debug_assert!(result.is_ok());
    }

    /// Calls a function with the bytes of each element in C order.
    pub(crate) fn for_each_bytes(&self, mut f: impl FnMut(&[u8])) {
        let size = self.raw.itemsize();
        // SAFETY: the bytes are initialised (2), and nobody writes to them while `self` is
        // borrowed (4).
        self.for_each_element(|data| f(unsafe { std::slice::from_raw_parts(data, size) }));
    }

    /// The bytes of one element.
    ///
    /// # Panics
    /// If there is no such element.
    pub(crate) fn element_bytes(&self, index: &[usize]) -> &[u8] {
        let raw = &self.raw;
        let is_inside = index.iter().zip(shape_of(raw)).all(|(i, len)| i < len);
        assert!(
            index.len() == raw.ndim() && is_inside,
            "{index:?} is out of bounds"
        );
        let offsets = index
            .iter()
            .zip(&raw.strides)
            .map(|(&i, stride)| i as isize * stride);
        // SAFETY: as above. The index is inside of the array.
        unsafe { std::slice::from_raw_parts(raw.data.offset(offsets.sum()), raw.itemsize()) }
    }

    /// An element of an array of strings of any length. If it is missing, this is an error with
    /// the text of the missing value.
    pub(super) fn string_at(&self, index: &[usize]) -> std::result::Result<String, String> {
        let info = self
            .raw
            .dtype
            .vstring_info()
            .expect("strings of any length");
        // SAFETY: a valid element, that nobody changes while `self` is borrowed.
        let text = unsafe { engine::vstring::get(self.element_bytes(index).as_ptr()) };
        match text {
            Some(text) => Ok(text.to_owned()),
            None => Err(info.missing_repr().to_owned()),
        }
    }

    /// Whether the result of a function may be written to this array, which was given away.
    ///
    /// Not if it is small, since it takes longer to find out whether the dtype fits than to
    /// make a new array. And not if it only is a part of something larger, whose memory would
    /// live as long as the result.
    pub(crate) fn is_reusable(&mut self) -> bool {
        let size = self.nbytes();
        size >= 4096
            && (self.raw.is_c_contiguous() || self.raw.is_f_contiguous())
            && match &mut self.memory {
                Memory::Shared(block) => Arc::get_mut(block).is_some_and(|block| {
                    block.is_writable() && block.size().is_some_and(|whole| size >= whole / 2)
                }),
                Memory::Borrowed(_) => false,
            }
    }

    /// A copy, if this is a small part of a large array. Otherwise the next change of the
    /// array would have to copy all of it because of this part.
    fn without_ties(self) -> engine::Result<ArrayView<'a>> {
        let size = self.raw.nbytes();
        let is_small_part = size <= 1 << 16
            && matches!(&self.memory, Memory::Shared(block) if block.is_writable()
                && block.size().is_some_and(|whole| size <= whole / 8));
        match is_small_part {
            true => Ok(self.duplicate()?.0),
            false => Ok(self),
        }
    }

    /// Whether this is the only array that uses its memory, so that it may write to it.
    fn is_unique(&mut self) -> bool {
        match &mut self.memory {
            // Not `strong_count() == 1`: that does not wait for what other threads did before
            // they dropped their array.
            Memory::Shared(block) => Arc::get_mut(block).is_some_and(|block| block.is_writable()),
            Memory::Borrowed(_) => false,
        }
    }

    /// Makes sure that this array may be written to: that nobody else has its memory, and that
    /// no two of its elements share a byte. Otherwise it moves to a copy.
    ///
    /// Every view of it that keeps to basic indexing then consists of separate elements, too.
    fn make_mut(&mut self) -> engine::Result<()> {
        if !self.is_unique() || !has_separate_elements(&self.raw) {
            *self = self.duplicate()?.0;
        }
        Ok(())
    }

    /// The same as [`make_mut`](Self::make_mut) for an array whose elements will all be
    /// replaced. They are zero if there had to be a copy.
    fn make_mut_without_elements(&mut self) -> engine::Result<()> {
        if !self.is_unique() || !has_separate_elements(&self.raw) {
            *self = self.zeroed_like()?.0;
        }
        Ok(())
    }

    /// The elements for changes, in memory that nobody else uses.
    pub(crate) fn elements_mut(&mut self) -> engine::Result<ArrayViewMut<'_>> {
        self.make_mut()?;
        // SAFETY: just checked, and `self` stays borrowed.
        Ok(unsafe { ArrayViewMut::from_raw(self.raw.clone()) })
    }

    /// The same for a function that replaces all elements. They are lost if there would have to
    /// be a copy.
    pub(crate) fn elements_to_replace(&mut self) -> engine::Result<ArrayViewMut<'_>> {
        self.make_mut_without_elements()?;
        // SAFETY: just checked, and `self` stays borrowed.
        Ok(unsafe { ArrayViewMut::from_raw(self.raw.clone()) })
    }

    /// An array of zeros with the same shape, dtype and order of the axes in memory.
    pub(crate) fn zeroed_like(&self) -> engine::Result<Array> {
        self.zeroed_as(&self.dtype(), Order::Keep)
    }

    /// An array of zeros with the same shape and another dtype.
    pub(crate) fn zeroed_as(&self, dtype: &DType, order: Order) -> engine::Result<Array> {
        let (raw, dtype) = (&self.raw, dtype.engine());
        let (shape, dtype) = with_axes_of(&raw.shape, dtype);
        if shape.len() != raw.ndim() || !matches!(order, Order::Keep) {
            let order = match order {
                Order::F => Order::F,
                Order::Any if raw.is_f_contiguous() && !raw.is_c_contiguous() => Order::F,
                _ => Order::C,
            };
            return Array::zeroed_in(&shape, &DType::new(dtype)?, order);
        }
        let strides = engine::alloc::strides_like(raw, order, dtype.itemsize(), &shape);
        let array = engine::alloc::Allocated::with_strides(&shape, &strides, dtype, true)?;
        // SAFETY: every byte is zero.
        Ok(unsafe { Array::from_engine(array) })
    }

    /// A copy in memory of its own, without gaps and overlaps, laid out as similarly as
    /// possible.
    pub(crate) fn duplicate(&self) -> engine::Result<Array> {
        calls::copy(self, None, Order::Keep)
    }

    /// `a.astype(dtype)`, always as a copy.
    pub(crate) fn cast_to(&self, dtype: &engine::DType) -> engine::Result<Array> {
        calls::copy(self, Some(&DType::new(dtype.clone())?), Order::Keep)
    }
}

/// # Properties
impl<'a> ArrayView<'a> {
    /// Borrows a slice as an array with this shape.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let data = [1.0, 2.0, 3.0, 4.0];
    /// let a = np::ArrayView::new(&data, (2, 2))?;
    /// assert_eq!(a.sum(0)?, [4.0, 6.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the slice has not as many elements as the shape. `-1` is not possible here; use
    /// `np::reshape(&data, (2, -1))?`.
    #[track_caller]
    pub fn new<T: Element>(data: &'a [T], shape: impl IntoShape) -> Result<ArrayView<'a>> {
        let shape = shape.into_shape().0;
        if check_shape(&shape, size_of::<T>())? != data.len() {
            return Err(shape_mismatch(data.len(), &shape))?;
        }
        let array = ArrayView::of_slice(data);
        Ok(array.reshaped(&shape)?)
    }

    /// `a.shape`
    pub fn shape(&self) -> &[usize] {
        shape_of(&self.raw)
    }

    /// `a.ndim`: the number of dimensions.
    pub fn ndim(&self) -> usize {
        self.raw.ndim()
    }

    /// `a.size`: the number of elements.
    ///
    /// There is no `len`, since that of an array in Python is the length of the first axis:
    /// `a.shape()[0]`.
    pub fn size(&self) -> usize {
        self.raw.size()
    }

    /// `a.dtype`
    pub fn dtype(&self) -> DType {
        DType::of_raw(&self.raw)
    }

    /// `a.itemsize`: the size of an element in bytes.
    pub fn itemsize(&self) -> usize {
        self.raw.itemsize()
    }

    /// `a.nbytes`: the size of all elements in bytes.
    pub fn nbytes(&self) -> usize {
        self.raw.nbytes()
    }

    /// `a.strides`: how many bytes there are from one element to the next, along each axis.
    pub fn strides(&self) -> &[isize] {
        &self.raw.strides
    }

    /// `a.flags.c_contiguous`: whether the elements lie in memory one after the other in C
    /// order.
    pub fn is_c_contiguous(&self) -> bool {
        self.raw.is_c_contiguous()
    }

    /// `a.flags.f_contiguous`: whether the elements lie in memory one after the other in
    /// Fortran order.
    pub fn is_f_contiguous(&self) -> bool {
        self.raw.is_f_contiguous()
    }

    /// Where the first element is, for other languages. The elements must not be changed. The
    /// pointer is valid as long as this view, or the array that it borrows from, exists and is
    /// not changed.
    pub fn as_ptr(&self) -> *const u8 {
        self.raw.data
    }

    /// The dimensions of an array whose number of dimensions is known: `h, w = a.shape` in
    /// Python.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::zeros((2, 3), ())?;
    /// let [h, w] = a.dims()?;
    /// assert_eq!((h, w), (2, 3));
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there are more or fewer.
    #[track_caller]
    pub fn dims<const N: usize>(&self) -> Result<[usize; N]> {
        match self.shape().try_into() {
            Ok(dims) => Ok(dims),
            Err(_) => Err(crate::arrays::unpack_error(self.ndim(), N))?,
        }
    }
}

/// # Copies
impl<'a> ArrayView<'a> {
    /// `a.copy()`: an array that shares its memory with no other one.
    ///
    /// This is rarely necessary, since arrays never see changes of others. A
    /// [`clone`](Clone::clone) takes no time.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[track_caller]
    pub fn copy(&self) -> Result<Array> {
        Ok(calls::copy(self, None, Order::C)?)
    }

    /// `a.astype(dtype)`: converts the elements.
    ///
    /// This uses the most permissive rules, like NumPy: floats lose their fractional part when
    /// they are converted to integers. If the array has the dtype already, it is not copied,
    /// unless it is borrowed.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1.5, -2.7]);
    /// assert_eq!(a.astype(np::int64)?, [1, -2]);
    /// assert_eq!(a.astype("U4")?, ["1.5", "-2.7"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such conversion, or an element cannot be converted: `"abc"` to a number.
    #[track_caller]
    pub fn astype(&self, dtype: impl IntoDType) -> Result<Array> {
        let dtype = dtype.into_dtype()?.unwrap_or(crate::float64);
        if dtype.engine().ptr_eq(&self.raw.dtype) {
            return Ok(self.to_owned());
        }
        Ok(calls::copy(self, Some(&dtype), Order::Keep)?)
    }

    /// An [`Array`] with these elements, which can be changed.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::arange(6)?.reshape((2, 3))?.into_owned();
    /// a.set((0, 0), 10)?;
    /// assert_eq!(a, [[10, 1, 2], [3, 4, 5]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// This only copies the elements if they are borrowed. If they are shared, they will be
    /// copied when they are changed.
    ///
    /// # Panics
    /// If there is not enough memory.
    #[track_caller]
    pub fn into_owned(self) -> Array {
        match self.memory {
            Memory::Shared(block) => Array(ArrayView {
                raw: self.raw,
                memory: Memory::Shared(block),
            }),
            Memory::Borrowed(_) => crate::error::unwrap(self.duplicate()),
        }
    }

    /// The same as `a.clone().into_owned()`.
    ///
    /// # Panics
    /// If there is not enough memory.
    #[track_caller]
    #[allow(clippy::should_implement_trait)]
    pub fn to_owned(&self) -> Array {
        self.clone().into_owned()
    }
}

/// The dimensions as they are in Rust. None of them is negative.
pub(crate) fn shape_of(raw: &RawArray) -> &[usize] {
    let shape: &[isize] = &raw.shape;
    debug_assert!(shape.iter().all(|&dim| dim >= 0));
    // SAFETY: both types have the same layout, and all values are valid.
    unsafe { std::slice::from_raw_parts(shape.as_ptr().cast(), shape.len()) }
}

/// `np.array(x)`: an array of numbers or strings.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 2.0], [3.0, 4.0]]);
/// let b = np::array(["apple", "pear"]);
/// let c = np::array(vec![0u8; 10]);
/// # assert_eq!((a.shape(), b.shape(), c.shape()), (&[2, 2][..], &[2][..], &[10][..]));
/// ```
///
/// The elements have the dtype of their Rust type, with two exceptions, which make sure that
/// calculations have the same results as in Python:
///
/// * `np::array([1, 2, 3])` has the dtype `np::int64`, although Rust takes the numbers for
///   `i32`. This is so for every `[i32; N]`, also in expressions like `&a + [1, 2, 3]`, and
///   for a single number. The elements of a `Vec<i32>` or `&[i32]` stay `np::int32`.
/// * Sizes and indices of the type `usize` become `np::int64`, unless one is too large.
///
/// The memory of a `Vec` is taken over. What is borrowed is copied, except for arrays, which
/// share their memory with their clones; [`np::asarray`](asarray) does not copy anything.
///
/// # Panics
/// If there is not enough memory.
#[track_caller]
pub fn array<'a>(x: impl IntoView<'a>) -> Array {
    x.into_view().into_owned()
}

/// `np.asarray(x)`: makes an array without copying the elements, if possible. It borrows the
/// elements of a slice, and shares the memory of an array.
pub fn asarray<'a>(x: impl IntoView<'a>) -> ArrayView<'a> {
    x.into_view()
}

/// A shape or strides, for messages and results.
pub(crate) fn dims_of(shape: &[usize]) -> Dims {
    shape.iter().map(|&n| n as isize).collect()
}

/// `np.shares_memory(a, b)`: whether two arrays have an element in common.
///
/// If this is true, the next change of one of them copies its elements.
#[track_caller]
pub fn shares_memory(a: impl ArrayLike, b: impl ArrayLike) -> Result<bool> {
    let (a, b) = (a.asarray(), b.asarray());
    Ok(engine::overlap::shares_memory(&a.raw, &b.raw, -1)?)
}

/// `np.may_share_memory(a, b)`: whether two arrays use memory in the same range. This takes no
/// time, but they may have no element in common.
#[track_caller]
pub fn may_share_memory(a: impl ArrayLike, b: impl ArrayLike) -> Result<bool> {
    let (a, b) = (a.asarray(), b.asarray());
    Ok(engine::overlap::may_share_memory(&a.raw, &b.raw, 0)?)
}
