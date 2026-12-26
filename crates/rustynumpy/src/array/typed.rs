//! Elements as Rust values, for loops.

use super::convert::opaque;
use super::{ArrayView, shape_of};
use crate::Element;
use crate::error::Result;
use rustynumpy_core as engine;
use rustynumpy_core::RawArray;
use rustynumpy_core::dims::Dims;
use rustynumpy_core::raw::is_aligned_for;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Index, IndexMut};
use std::ptr::NonNull;

/// Checks whether there can be references to the elements as values of `T`, except that those of
/// `bool` can be any byte.
pub(super) fn check<T: Element>(raw: &RawArray) -> engine::Result<()> {
    if raw.dtype.num() != T::NUM && !engine::DType::builtin_ref(T::NUM).equiv(&raw.dtype) {
        return Err(engine::Error::type_(format!(
            "the elements are {:?}, not {:?}; use `astype` to convert them",
            raw.dtype,
            engine::DType::builtin_ref(T::NUM)
        )));
    }
    if raw.dtype.is_swapped() {
        return Err(engine::Error::type_(format!(
            "the elements do not have the byte order of the machine; use `astype({:?})` to convert them",
            engine::DType::builtin_ref(T::NUM)
        )));
    }
    // The flag of the array is about the alignment that its dtype claims to have.
    if !is_aligned_for(raw.data, &raw.shape, &raw.strides, align_of::<T>()) {
        return Err(engine::Error::value(
            "the elements are not aligned; use `copy` to get an array whose elements are",
        ));
    }
    Ok(())
}

/// A layout for elements of type `T`.
struct Grid<T> {
    /// Aligned, also if there are no elements.
    data: NonNull<T>,
    layout: RawArray,
}

impl<T: Element> Grid<T> {
    /// The array must have passed [`check`].
    fn new(raw: &RawArray) -> Grid<T> {
        debug_assert!(is_aligned_for(
            raw.data,
            &raw.shape,
            &raw.strides,
            align_of::<T>()
        ));
        // An empty array may point anywhere, but `&[T]` must be aligned.
        let data = match raw.size() {
            0 => NonNull::dangling(),
            _ => NonNull::new(raw.data.cast()).expect("arrays with elements have memory"),
        };
        Grid {
            data,
            layout: raw.clone(),
        }
    }
}

impl<T> Grid<T> {
    fn copy(&self) -> Grid<T> {
        Grid {
            data: self.data,
            layout: self.layout.clone(),
        }
    }

    /// A pointer to an element that exists.
    #[inline]
    #[track_caller]
    fn at<const N: usize>(&self, index: [usize; N]) -> NonNull<T> {
        let (shape, strides) = (&self.layout.shape[..], &self.layout.strides[..]);
        if shape.len() != N {
            wrong_dimensions(N, shape.len());
        }
        let mut offset = 0;
        for axis in 0..N {
            let (i, len) = (index[axis], shape[axis] as usize);
            if i >= len {
                out_of_bounds(i, axis, len);
            }
            offset += i as isize * strides[axis];
        }
        // SAFETY: inside of the array, whose offsets fit into an `isize`.
        unsafe { self.data.byte_offset(offset) }
    }

    fn elements(self) -> Pointers<T> {
        let shape = &self.layout.shape;
        Pointers {
            left: self.layout.size(),
            // Without dimensions there is one element, and nowhere to go from there.
            step: self.layout.strides.last().copied().unwrap_or(0),
            left_in_row: shape.last().map_or(1, |&len| len as usize),
            index: Dims::from_elem(0, shape.len().saturating_sub(1)),
            next: self.data,
            grid: self,
        }
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn wrong_dimensions(given: usize, ndim: usize) -> ! {
    panic!("IndexError: {given} indices for an array with {ndim} dimensions")
}

#[cold]
#[inline(never)]
#[track_caller]
fn out_of_bounds(index: usize, axis: usize, len: usize) -> ! {
    panic!("IndexError: index {index} is out of bounds for axis {axis} with size {len}")
}

/// Goes over pointers to the elements in C order.
struct Pointers<T> {
    grid: Grid<T>,
    /// The position along all axes but the last one.
    index: Dims,
    next: NonNull<T>,
    /// From one element to the next along the last axis, in bytes.
    step: isize,
    left_in_row: usize,
    left: usize,
}

impl<T> Pointers<T> {
    fn copy(&self) -> Pointers<T> {
        Pointers {
            grid: self.grid.copy(),
            index: self.index.clone(),
            ..*self
        }
    }

    /// Goes to the first element of the next row, which must exist.
    #[cold]
    fn next_row(&mut self) {
        let (shape, strides) = (&self.grid.layout.shape, &self.grid.layout.strides);
        let last = shape.len() - 1;
        self.left_in_row = shape[last] as usize;
        // SAFETY: from the last to the first element of the row.
        self.next = unsafe { self.next.byte_offset(-(shape[last] - 1) * strides[last]) };
        for axis in (0..last).rev() {
            self.index[axis] += 1;
            if self.index[axis] < shape[axis] {
                // SAFETY: the next element along this axis.
                self.next = unsafe { self.next.byte_offset(strides[axis]) };
                return;
            }
            self.index[axis] = 0;
            // SAFETY: back to the first element along this axis.
            self.next = unsafe { self.next.byte_offset(-(shape[axis] - 1) * strides[axis]) };
        }
    }
}

impl<T> Iterator for Pointers<T> {
    type Item = NonNull<T>;

    #[inline]
    fn next(&mut self) -> Option<NonNull<T>> {
        self.left = self.left.checked_sub(1)?;
        let current = self.next;
        if self.left > 0 {
            self.left_in_row -= 1;
            if self.left_in_row > 0 {
                // SAFETY: the next element of the row.
                self.next = unsafe { self.next.byte_offset(self.step) };
            } else {
                self.next_row();
            }
        }
        Some(current)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

/// The elements of an array, borrowed as values of a Rust type. From
/// [`ArrayView::typed`].
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 2.0], [3.0, 4.0]]);
/// let view = a.typed::<f64>()?;
/// assert_eq!(view[(1, 0)], 3.0);
/// assert_eq!(view.iter().sum::<f64>(), 10.0);
/// assert_eq!(view.as_slice(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
/// # Ok::<(), np::Error>(())
/// ```
///
/// The indices are a tuple of `usize`, or one `usize` for an array with one dimension. An index
/// that is out of bounds panics, like that of a slice.
pub struct TypedView<'a, T> {
    grid: Grid<T>,
    lifetime: PhantomData<&'a [T]>,
}

/// The elements of an array, borrowed as values of a Rust type that can be changed. From
/// [`Array::typed_mut`](super::Array::typed_mut).
pub struct TypedViewMut<'a, T> {
    grid: Grid<T>,
    lifetime: PhantomData<&'a mut [T]>,
}

/// The elements of a [`TypedView`] in C order.
pub struct TypedIter<'a, T> {
    pointers: Pointers<T>,
    lifetime: PhantomData<&'a [T]>,
}

/// The elements of a [`TypedViewMut`] in C order.
pub struct TypedIterMut<'a, T> {
    pointers: Pointers<T>,
    lifetime: PhantomData<&'a mut [T]>,
}

// SAFETY: like `&[T]`.
unsafe impl<T: Sync> Send for TypedView<'_, T> {}
// SAFETY: like `&[T]`.
unsafe impl<T: Sync> Sync for TypedView<'_, T> {}
// SAFETY: like `&[T]`.
unsafe impl<T: Sync> Send for TypedIter<'_, T> {}
// SAFETY: like `&[T]`.
unsafe impl<T: Sync> Sync for TypedIter<'_, T> {}
// SAFETY: like `&mut [T]`.
unsafe impl<T: Send> Send for TypedViewMut<'_, T> {}
// SAFETY: like `&mut [T]`.
unsafe impl<T: Sync> Sync for TypedViewMut<'_, T> {}
// SAFETY: like `&mut [T]`.
unsafe impl<T: Send> Send for TypedIterMut<'_, T> {}
// SAFETY: like `&mut [T]`.
unsafe impl<T: Sync> Sync for TypedIterMut<'_, T> {}

impl<T> Clone for TypedView<'_, T> {
    fn clone(&self) -> Self {
        TypedView {
            grid: self.grid.copy(),
            lifetime: PhantomData,
        }
    }
}

impl<'a, T: Element> TypedView<'a, T> {
    /// # Safety
    /// The elements must be valid and aligned values of `T`, that nobody writes to for `'a`.
    pub(super) unsafe fn from_raw(raw: &RawArray) -> TypedView<'a, T> {
        TypedView {
            grid: Grid::new(raw),
            lifetime: PhantomData,
        }
    }

    /// `a.shape`
    pub fn shape(&self) -> &[usize] {
        shape_of(&self.grid.layout)
    }

    /// The elements in C order.
    pub fn iter(&self) -> TypedIter<'a, T> {
        TypedIter {
            pointers: self.grid.copy().elements(),
            lifetime: PhantomData,
        }
    }

    /// All elements in C order, if they lie in memory like that.
    pub fn as_slice(&self) -> Option<&'a [T]> {
        let is_contiguous = self.grid.layout.is_c_contiguous();
        // SAFETY: contiguous, valid, and not written to for `'a`.
        is_contiguous.then(|| unsafe {
            std::slice::from_raw_parts(self.grid.data.as_ptr(), self.grid.layout.size())
        })
    }

    /// An element, or `None` if the index is out of bounds.
    pub fn get<const N: usize>(&self, index: [usize; N]) -> Option<&'a T> {
        let shape = self.shape();
        let is_inside = shape.len() == N && index.iter().zip(shape).all(|(i, len)| i < len);
        // SAFETY: a valid element, that nobody writes to for `'a`.
        is_inside.then(|| unsafe { self.grid.at(index).as_ref() })
    }
}

impl<'a, T: Element> TypedViewMut<'a, T> {
    /// # Safety
    /// The elements must be valid and aligned values of `T` that do not overlap each other, and
    /// that nobody else uses for `'a`.
    pub(super) unsafe fn from_raw(raw: &RawArray) -> TypedViewMut<'a, T> {
        TypedViewMut {
            grid: Grid::new(raw),
            lifetime: PhantomData,
        }
    }

    /// `a.shape`
    pub fn shape(&self) -> &[usize] {
        shape_of(&self.grid.layout)
    }

    /// Borrows the elements for reading.
    pub fn view(&self) -> TypedView<'_, T> {
        TypedView {
            grid: self.grid.copy(),
            lifetime: PhantomData,
        }
    }

    /// The elements in C order.
    pub fn iter(&self) -> TypedIter<'_, T> {
        self.view().iter()
    }

    /// The elements in C order.
    pub fn iter_mut(&mut self) -> TypedIterMut<'_, T> {
        TypedIterMut {
            pointers: self.grid.copy().elements(),
            lifetime: PhantomData,
        }
    }

    /// All elements in C order, if they lie in memory like that.
    pub fn as_slice(&self) -> Option<&[T]> {
        self.view().as_slice()
    }

    /// All elements in C order, if they lie in memory like that.
    pub fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        let is_contiguous = self.grid.layout.is_c_contiguous();
        // SAFETY: contiguous, valid, and only used by `self`, which is borrowed.
        is_contiguous.then(|| unsafe {
            std::slice::from_raw_parts_mut(self.grid.data.as_ptr(), self.grid.layout.size())
        })
    }
}

macro_rules! indices {
    ($($N:literal: ($($i:tt)*) $Tuple:ty;)*) => {$(
        #[allow(unused_variables, reason = "nothing is to be done with `()`")]
        impl<T> Index<$Tuple> for TypedView<'_, T> {
            type Output = T;

            #[inline]
            #[track_caller]
            fn index(&self, index: $Tuple) -> &T {
                // SAFETY: a valid element, that nobody writes to.
                unsafe { self.grid.at([$(index.$i),*]).as_ref() }
            }
        }

        #[allow(unused_variables, reason = "nothing is to be done with `()`")]
        impl<T> Index<$Tuple> for TypedViewMut<'_, T> {
            type Output = T;

            #[inline]
            #[track_caller]
            fn index(&self, index: $Tuple) -> &T {
                // SAFETY: a valid element. To write to it, one has to borrow `self` mutably.
                unsafe { self.grid.at([$(index.$i),*]).as_ref() }
            }
        }

        #[allow(unused_variables, reason = "nothing is to be done with `()`")]
        impl<T> IndexMut<$Tuple> for TypedViewMut<'_, T> {
            #[inline]
            #[track_caller]
            fn index_mut(&mut self, index: $Tuple) -> &mut T {
                // SAFETY: a valid element, only used by `self`, which is borrowed mutably.
                unsafe { self.grid.at([$(index.$i),*]).as_mut() }
            }
        }
    )*};
}

indices! {
    0: () ();
    1: (0) (usize,);
    2: (0 1) (usize, usize);
    3: (0 1 2) (usize, usize, usize);
    4: (0 1 2 3) (usize, usize, usize, usize);
    5: (0 1 2 3 4) (usize, usize, usize, usize, usize);
    6: (0 1 2 3 4 5) (usize, usize, usize, usize, usize, usize);
    7: (0 1 2 3 4 5 6) (usize, usize, usize, usize, usize, usize, usize);
    8: (0 1 2 3 4 5 6 7) (usize, usize, usize, usize, usize, usize, usize, usize);
}

impl<T> Index<usize> for TypedView<'_, T> {
    type Output = T;

    #[inline]
    #[track_caller]
    fn index(&self, index: usize) -> &T {
        &self[(index,)]
    }
}

impl<T> Index<usize> for TypedViewMut<'_, T> {
    type Output = T;

    #[inline]
    #[track_caller]
    fn index(&self, index: usize) -> &T {
        &self[(index,)]
    }
}

impl<T> IndexMut<usize> for TypedViewMut<'_, T> {
    #[inline]
    #[track_caller]
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self[(index,)]
    }
}

impl<'a, T> Iterator for TypedIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<&'a T> {
        // SAFETY: a valid element, that nobody writes to for `'a`.
        self.pointers.next().map(|item| unsafe { item.as_ref() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.pointers.size_hint()
    }
}

impl<'a, T> Iterator for TypedIterMut<'a, T> {
    type Item = &'a mut T;

    #[inline]
    fn next(&mut self) -> Option<&'a mut T> {
        // SAFETY: a valid element, that nobody else uses for `'a`. Every element comes once, and
        // they do not overlap.
        self.pointers
            .next()
            .map(|mut item| unsafe { item.as_mut() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.pointers.size_hint()
    }
}

impl<T> ExactSizeIterator for TypedIter<'_, T> {}
impl<T> ExactSizeIterator for TypedIterMut<'_, T> {}

impl<T> fmt::Debug for TypedIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        opaque(f, "TypedIter", self.len())
    }
}

impl<T> fmt::Debug for TypedIterMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        opaque(f, "TypedIterMut", self.len())
    }
}

impl<T> Clone for TypedIter<'_, T> {
    fn clone(&self) -> Self {
        TypedIter {
            pointers: self.pointers.copy(),
            lifetime: PhantomData,
        }
    }
}

impl<'a, T: Element> IntoIterator for &TypedView<'a, T> {
    type Item = &'a T;
    type IntoIter = TypedIter<'a, T>;

    fn into_iter(self) -> TypedIter<'a, T> {
        self.iter()
    }
}

impl<'a, T: Element> IntoIterator for TypedView<'a, T> {
    type Item = &'a T;
    type IntoIter = TypedIter<'a, T>;

    fn into_iter(self) -> TypedIter<'a, T> {
        self.iter()
    }
}

impl<'v, T: Element> IntoIterator for &'v mut TypedViewMut<'_, T> {
    type Item = &'v mut T;
    type IntoIter = TypedIterMut<'v, T>;

    fn into_iter(self) -> TypedIterMut<'v, T> {
        self.iter_mut()
    }
}

/// The references live as long as the array is borrowed, unlike those of `iter_mut`.
impl<'a, T: Element> IntoIterator for TypedViewMut<'a, T> {
    type Item = &'a mut T;
    type IntoIter = TypedIterMut<'a, T>;

    fn into_iter(self) -> TypedIterMut<'a, T> {
        TypedIterMut {
            pointers: self.grid.elements(),
            lifetime: PhantomData,
        }
    }
}

impl<T: Element> fmt::Debug for TypedView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedView")
            .field("shape", &self.shape())
            .finish_non_exhaustive()
    }
}

impl<T: Element> fmt::Debug for TypedViewMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedViewMut")
            .field("shape", &self.shape())
            .finish_non_exhaustive()
    }
}

impl ArrayView<'_> {
    /// Borrows the elements as a Rust type, for fast loops. This takes no time, except that
    /// booleans have to be looked at.
    ///
    /// # Errors
    /// If the elements are not of exactly this type, in the byte order of the machine, and
    /// aligned. New arrays always fulfil the last two.
    #[track_caller]
    pub fn typed<T: Element>(&self) -> Result<TypedView<'_, T>> {
        Ok(self.typed_view()?)
    }

    pub(crate) fn typed_view<T: Element>(&self) -> engine::Result<TypedView<'_, T>> {
        check::<T>(&self.raw)?;
        if T::NUM.is_bool() {
            // SAFETY: bytes that are initialised, and not written to while `self` is borrowed.
            let bytes = unsafe { TypedView::<u8>::from_raw(&self.raw) };
            if !bytes.iter().all(|&byte| byte <= 1) {
                return Err(engine::Error::value(
                    "the array holds booleans that are neither 0 nor 1; `typed_mut` corrects them",
                ));
            }
        }
        // SAFETY: the elements are values of this type, and are not written to while `self` is
        // borrowed.
        Ok(unsafe { TypedView::from_raw(&self.raw) })
    }
}
