//! Borrowing (a part of) an array for changes.

use super::convert::opaque;
use super::memory::Memory;
use super::typed::TypedViewMut;
use super::{Array, ArrayView, check_shape, has_shared_elements, shape_mismatch, shape_of};
use crate::args::{Integer, IntoAxes, IntoIndex, IntoShape, IntoValue, Trusted, Value};
use crate::error::Result;
use crate::{DType, Element, calls};
use rustynumpy_core as engine;
use rustynumpy_core::dims;
use rustynumpy_core::{RawArray, index};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

/// (A part of) an array that is borrowed for changes, by
/// [`slice_mut`](Array::slice_mut) for example. What one can do with it are the methods of
/// [`Elements`].
///
/// ```
/// # use rustynumpy as np;
/// let mut data = [0.0; 6];
/// let mut a = np::ArrayViewMut::new(&mut data, (2, 3))?;
/// a.slice_mut(1)?.assign([1, 2, 3])?;
/// *a.slice_mut((.., 0))? += 0.5;
/// assert_eq!(data, [0.5, 0.0, 0.0, 1.5, 2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The star in front of `a.slice_mut(..)? += 1` is necessary, since the left side of an
/// assignment has to be a place. Variables do not need it: `let mut part = a.slice_mut(..)?;
/// part += 1;`.
pub struct ArrayViewMut<'a> {
    elements: Elements<'a>,
}

/// Elements that are borrowed for changes: what an [`ArrayViewMut`] refers to.
pub struct Elements<'a> {
    raw: RawArray,
    memory: PhantomData<&'a mut [u8]>,
}

// Everything `unsafe` about these two rests on these invariants, besides those that `ArrayView`
// has about memory (1), bytes (2) and dtypes (3):
//
// 1. For `'a`, nobody else reads or writes the bytes of the elements.
// 2. No two elements have a byte in common.
// 3. The memory may be written to, and `raw` is flagged as writeable.
// 4. Everything that gets the elements out of `&self` only borrows them for as long as `self`,
//    and is a view that does not own any memory. (An array that kept it alive could be read
//    while this writes.)
//
// They are not `Clone`: `slice_mut` needs `&mut self`. Nothing happens when they are dropped,
// so that it does no harm to forget them.

// SAFETY: like `&mut [T]` for elements that are `Send` and `Sync`.
unsafe impl Send for Elements<'_> {}
// SAFETY: as above.
unsafe impl Sync for Elements<'_> {}

impl<'a> Deref for ArrayViewMut<'a> {
    type Target = Elements<'a>;

    #[inline]
    fn deref(&self) -> &Elements<'a> {
        &self.elements
    }
}

impl<'a> DerefMut for ArrayViewMut<'a> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Elements<'a> {
        &mut self.elements
    }
}

impl<'a> ArrayViewMut<'a> {
    /// # Safety
    /// See the invariants, except for the flag.
    pub(super) unsafe fn from_raw(raw: RawArray) -> ArrayViewMut<'a> {
        debug_assert!(!has_shared_elements(&raw));
        let mut elements = Elements {
            raw,
            memory: PhantomData,
        };
        elements.raw.flags |= engine::ArrayFlags::WRITEABLE;
        ArrayViewMut { elements }
    }

    /// Borrows a slice as an array with this shape.
    ///
    /// There is no such view of a slice of `bool`, since the elements of boolean arrays can
    /// have other bytes than 0 and 1.
    ///
    /// # Errors
    /// If the slice has not as many elements as the shape.
    #[track_caller]
    pub fn new<T: Element + NotBool>(
        data: &'a mut [T],
        shape: impl IntoShape,
    ) -> Result<ArrayViewMut<'a>> {
        let shape = shape.into_shape().0;
        if check_shape(&shape, size_of::<T>())? != data.len() {
            return Err(shape_mismatch(data.len(), &shape))?;
        }
        let dtype = engine::DType::builtin(T::NUM);
        let raw = RawArray::contiguous(data.as_mut_ptr().cast(), &shape, dtype, true);
        // SAFETY: a contiguous array in memory that is borrowed for `'a`. Every pattern of bits
        // is a value of `T`, so that the engine can write whatever it wants.
        Ok(unsafe { ArrayViewMut::from_raw(raw) })
    }

    /// Another layout of (a part of) the same elements.
    ///
    /// # Safety
    /// Every element must be (a part of) another one of `self`.
    unsafe fn part(self, raw: RawArray) -> ArrayViewMut<'a> {
        // SAFETY: `self`, which was the only one to use the elements, is gone.
        unsafe { ArrayViewMut::from_raw(raw) }
    }

    /// The same as [`slice_mut`](Elements::slice_mut), but the part is borrowed for as long as
    /// this was.
    #[track_caller]
    pub fn into_slice<'i>(self, index: impl IntoIndex<'i>) -> Result<ArrayViewMut<'a>> {
        let raw = calls::basic_index(&self.raw, &index.into_index())?;
        // SAFETY: what an index selects without copying consists of different elements.
        Ok(unsafe { self.part(raw) })
    }

    /// The array with its axes in another order. `()` reverses them.
    ///
    /// # Errors
    /// If these are not the axes of the array, each of them once.
    #[track_caller]
    pub fn into_transposed(self, axes: impl IntoAxes) -> Result<ArrayViewMut<'a>> {
        let raw = engine::shape::transpose(&self.raw, axes.into_axes().list())?;
        // SAFETY: the same elements.
        Ok(unsafe { self.part(raw) })
    }

    /// The diagonal of a matrix. Those with positive numbers are above the main one.
    ///
    /// # Errors
    /// If the array does not have two dimensions.
    #[track_caller]
    pub fn into_diagonal(self, k: impl Integer) -> Result<ArrayViewMut<'a>> {
        if self.raw.ndim() != 2 {
            return Err(engine::Error::value("a matrix has two dimensions"))?;
        }
        let raw = index::diagonal(&self.raw, k.to_isize(), 0, 1)?;
        // SAFETY: these are different elements.
        Ok(unsafe { self.part(raw) })
    }

    /// The elements before a position along an axis, and the others.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::array([1, 2, 3, 4]);
    /// let (left, mut right) = a.view_mut()?.split_at(2, 0)?;
    /// right.assign(&left)?;
    /// assert_eq!(a, [1, 2, 1, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis.
    #[track_caller]
    pub fn split_at(
        self,
        position: usize,
        axis: impl Integer,
    ) -> Result<(ArrayViewMut<'a>, ArrayViewMut<'a>)> {
        let axis = dims::normalize_axis(axis.to_isize(), self.raw.ndim())?;
        let len = self.raw.shape[axis];
        let position = isize::try_from(position).unwrap_or(len).min(len);
        let part = |start: isize, len: isize| {
            let mut shape = self.raw.shape.clone();
            shape[axis] = len;
            let mut raw = self.raw.with_layout(&shape, &self.raw.strides);
            if len > 0 {
                raw.data = raw.data.wrapping_offset(start * raw.strides[axis]);
            }
            raw.update_flags();
            raw
        };
        let (before, after) = (part(0, position), part(position, len - position));
        // SAFETY: each element is in one of them, and `self` is gone.
        Ok(unsafe {
            (
                ArrayViewMut::from_raw(before),
                ArrayViewMut::from_raw(after),
            )
        })
    }

    /// The parts along an axis, for example the rows of a matrix for axis 0. They can be used
    /// at the same time, also by different threads.
    ///
    /// # Errors
    /// If there is no such axis.
    #[track_caller]
    pub fn into_parts(self, axis: impl Integer) -> Result<PartsMut<'a>> {
        let axis = dims::normalize_axis(axis.to_isize(), self.raw.ndim())?;
        Ok(PartsMut {
            rest: 0..self.raw.shape[axis],
            axis,
            array: self.elements,
        })
    }

    /// The same as [`real_mut`](Elements::real_mut), but borrowed for as long as this was.
    #[track_caller]
    pub fn into_real(self) -> Result<ArrayViewMut<'a>> {
        match self
            .view()
            .part_of_complex(0)?
            .map(|part| part.raw().clone())
        {
            // SAFETY: a part of each element.
            Some(raw) => Ok(unsafe { self.part(raw) }),
            None => Ok(self),
        }
    }

    /// The same as [`imag_mut`](Elements::imag_mut), but borrowed for as long as this was.
    #[track_caller]
    pub fn into_imag(self) -> Result<ArrayViewMut<'a>> {
        match self
            .view()
            .part_of_complex(1)?
            .map(|part| part.raw().clone())
        {
            // SAFETY: a part of each element.
            Some(raw) => Ok(unsafe { self.part(raw) }),
            None => Err(engine::Error::type_(
                "array does not have imaginary part to set",
            ))?,
        }
    }

    /// Several fields of a structured array at once.
    ///
    /// # Errors
    /// If there is no field with one of the names, or two of the fields overlap.
    #[track_caller]
    pub fn into_fields<const N: usize>(self, names: [&str; N]) -> Result<[ArrayViewMut<'a>; N]> {
        let mut ranges = Vec::with_capacity(N);
        let mut parts = Vec::with_capacity(N);
        for name in names {
            parts.push(index::field(&self.raw, name)?);
            // An element of `part` is only a part of the field if that is an array.
            let field = self.raw.dtype.field(name).expect("it was just found");
            ranges.push(field.offset..field.offset + field.dtype.itemsize());
        }
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(engine::Error::value("the fields overlap"))?;
        }
        let mut parts = parts.into_iter();
        Ok(std::array::from_fn(|_| {
            let part = parts.next().expect("there is one for each name");
            // SAFETY: the fields do not overlap, nor do the elements they belong to, and `self`
            // is gone.
            unsafe { ArrayViewMut::from_raw(part) }
        }))
    }

    /// Borrows the elements as a Rust type for as long as this was borrowed. See
    /// [`typed_mut`](Elements::typed_mut).
    #[track_caller]
    pub fn into_typed<T: Element>(mut self) -> Result<TypedViewMut<'a, T>> {
        // SAFETY: `self` is gone after this.
        Ok(unsafe { self.elements.typed_as() }?)
    }
}

/// The element types whose slices can be changed as an array: all but `bool`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "a slice of `{Self}` cannot be borrowed for changes as an array",
    label = "arrays of booleans can hold other bytes than 0 and 1",
    note = "make an array with `np::array(&slice)`, and copy the result back with `to_vec`"
)]
pub trait NotBool {}
macro_rules! not_bool {
    ($($t:ty)*) => {
        $(impl NotBool for $t {})*
    };
}
not_bool!(i8 i16 i32 i64 isize u8 u16 u32 u64 usize);
not_bool!(crate::float16 f32 f64 crate::complex64 crate::complex128);
#[cfg(feature = "half2")]
impl NotBool for half::f16 {}
#[cfg(feature = "num-complex04")]
impl<T> NotBool for num_complex::Complex<T> {}

/// The parts of an array along an axis; see [`into_parts`](ArrayViewMut::into_parts).
pub struct PartsMut<'a> {
    array: Elements<'a>,
    axis: usize,
    /// Those that nobody has got yet.
    rest: std::ops::Range<isize>,
}

impl<'a> PartsMut<'a> {
    fn part(&self, i: isize) -> ArrayViewMut<'a> {
        // SAFETY: every element is in one part, each part comes once, and `self` owns the
        // array.
        unsafe { ArrayViewMut::from_raw(self.array.raw.index_axis(self.axis, i)) }
    }
}

impl<'a> Iterator for PartsMut<'a> {
    type Item = ArrayViewMut<'a>;

    fn next(&mut self) -> Option<ArrayViewMut<'a>> {
        self.rest.next().map(|i| self.part(i))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.rest.size_hint()
    }
}

impl fmt::Debug for PartsMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        opaque(f, "PartsMut", self.rest.len())
    }
}

impl DoubleEndedIterator for PartsMut<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.rest.next_back().map(|i| self.part(i))
    }
}

impl ExactSizeIterator for PartsMut<'_> {}

/// `for mut row in &mut a`: the parts along the first axis.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([[1.0, 3.0], [2.0, 2.0]]);
/// for mut row in &mut a {
///     let sum = row.view().sum(())?;
///     row /= sum;
/// }
/// assert_eq!(a, [[0.25, 0.75], [0.5, 0.5]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the array has no dimensions, or there is not enough memory for a copy.
impl<'a> IntoIterator for &'a mut Array {
    type Item = ArrayViewMut<'a>;
    type IntoIter = PartsMut<'a>;

    #[track_caller]
    fn into_iter(self) -> PartsMut<'a> {
        crate::error::unwrap(self.0.elements_mut()).into_iter()
    }
}

/// The parts along the first axis.
///
/// # Panics
/// If the array has no dimensions.
impl<'a> IntoIterator for ArrayViewMut<'a> {
    type Item = ArrayViewMut<'a>;
    type IntoIter = PartsMut<'a>;

    #[track_caller]
    fn into_iter(self) -> PartsMut<'a> {
        if self.ndim() == 0 {
            panic!("TypeError: iteration over a 0-d array");
        }
        PartsMut {
            rest: 0..self.raw.shape[0],
            axis: 0,
            array: self.elements,
        }
    }
}

impl Elements<'_> {
    /// The layout, for the engine. Only this may be used to write to the elements.
    pub(crate) fn raw_mut(&mut self) -> &RawArray {
        &self.raw
    }

    /// `a.shape`
    pub fn shape(&self) -> &[usize] {
        shape_of(&self.raw)
    }

    /// `a.ndim`
    pub fn ndim(&self) -> usize {
        self.raw.ndim()
    }

    /// `a.size`
    pub fn size(&self) -> usize {
        self.raw.size()
    }

    /// `a.dtype`
    pub fn dtype(&self) -> DType {
        DType::of_raw(&self.raw)
    }

    /// Borrows the elements for reading.
    #[inline]
    pub fn view(&self) -> ArrayView<'_> {
        let mut raw = self.raw.clone();
        raw.flags = raw.flags.without(engine::ArrayFlags::WRITEABLE);
        ArrayView {
            raw,
            memory: Memory::Borrowed(PhantomData),
        }
    }

    /// Borrows all elements again, for a shorter time.
    pub fn view_mut(&mut self) -> ArrayViewMut<'_> {
        // SAFETY: the same elements, and `self` is borrowed.
        unsafe { ArrayViewMut::from_raw(self.raw.clone()) }
    }

    /// Borrows a part, which can be selected with integers and ranges.
    ///
    /// # Errors
    /// If the index does not fit the array, or consists of lists or masks. For those there are
    /// [`set`](Self::set) and [`update`](Self::update).
    #[track_caller]
    pub fn slice_mut<'i>(&mut self, index: impl IntoIndex<'i>) -> Result<ArrayViewMut<'_>> {
        self.view_mut().into_slice(index)
    }

    /// Borrows a field of a structured array.
    #[track_caller]
    pub fn field_mut(&mut self, name: &str) -> Result<ArrayViewMut<'_>> {
        let raw = index::field(&self.raw, name)?;
        // SAFETY: a part of each element.
        Ok(unsafe { self.view_mut().part(raw) })
    }

    /// Borrows the array with its axes in another order; see
    /// [`transpose`](ArrayView::transpose).
    #[track_caller]
    pub fn transpose_mut(&mut self, axes: impl IntoAxes) -> Result<ArrayViewMut<'_>> {
        self.view_mut().into_transposed(axes)
    }

    /// Borrows the real parts of complex numbers, or the elements themselves of other arrays.
    #[track_caller]
    pub fn real_mut(&mut self) -> Result<ArrayViewMut<'_>> {
        self.view_mut().into_real()
    }

    /// Borrows the imaginary parts of complex numbers.
    ///
    /// # Errors
    /// If these are no complex numbers.
    #[track_caller]
    pub fn imag_mut(&mut self) -> Result<ArrayViewMut<'_>> {
        self.view_mut().into_imag()
    }

    /// `a[index] = value`, with any index.
    ///
    /// # Errors
    /// If the index does not fit the array, or the value does not fit what it selects.
    #[track_caller]
    pub fn set<'i>(&mut self, index: impl IntoIndex<'i>, value: impl Value) -> Result<()> {
        if let Some(offset) = index.offset(&self.raw.shape, &self.raw.strides, Trusted) {
            return Ok(calls::set_element(self, offset, &value.value())?);
        }
        Ok(calls::set_index(self, &index.into_index(), &value.value())?)
    }

    /// `a[index] = f(a[index])`, for any index: see [`Array::update`].
    #[track_caller]
    pub fn update<'i, V: IntoValue>(
        &mut self,
        index: impl IntoIndex<'i>,
        f: impl FnOnce(Array) -> V,
    ) -> Result<()> {
        let index = index.into_index();
        let selected = calls::get(&self.view(), &index)?.into_owned();
        let value = f(selected).into_value()?;
        self.set(index, value)
    }

    /// `a[...] = value`: assigns a value to all elements, or one array to another. The value is
    /// broadcast to the shape of the elements, and converted to their dtype.
    ///
    /// # Errors
    /// If the shapes do not fit, or a number cannot be converted to the dtype.
    #[track_caller]
    pub fn assign(&mut self, value: impl Value) -> Result<()> {
        Ok(calls::assign(self, &value.value())?)
    }

    /// `a.fill(value)`: another name of [`assign`](Self::assign).
    #[track_caller]
    pub fn fill(&mut self, value: impl Value) -> Result<()> {
        Ok(calls::assign(self, &value.value())?)
    }

    /// Borrows the elements as a Rust type, to change them in fast loops.
    ///
    /// Booleans that are neither 0 nor 1 become 1.
    ///
    /// # Errors
    /// If the elements are not of exactly this type, in the byte order of the machine, and
    /// aligned.
    #[track_caller]
    pub fn typed_mut<T: Element>(&mut self) -> Result<TypedViewMut<'_, T>> {
        // SAFETY: the view borrows `self`.
        Ok(unsafe { self.typed_as() }?)
    }

    /// See [`typed_mut`](Self::typed_mut).
    ///
    /// # Safety
    /// Nobody may use `self` during `'b`.
    unsafe fn typed_as<'b, T: Element>(&mut self) -> engine::Result<TypedViewMut<'b, T>> {
        super::typed::check::<T>(&self.raw)?;
        if T::NUM.is_bool() {
            // SAFETY: these are bytes that are initialised, do not overlap, and are only used
            // by `self`.
            let mut bytes = unsafe { TypedViewMut::<u8>::from_raw(&self.raw) };
            for byte in &mut bytes {
                *byte = u8::from(*byte != 0);
            }
        }
        // SAFETY: values of this type, which do not overlap, and are only used by `self`.
        Ok(unsafe { TypedViewMut::from_raw(&self.raw) })
    }
}

#[cfg(test)]
mod tests {
    use rustynumpy_core::dtype::{DType, StructBuilder};

    /// Two fields on the same bytes, one of which is an array.
    #[test]
    fn fields_that_overlap() {
        let mut builder = StructBuilder::new(false);
        let number = DType::of::<f64>();
        let triple = DType::subarray(number.clone(), &[3]).unwrap();
        for (name, dtype, offset) in [
            ("all", triple, 0),
            ("middle", number.clone(), 8),
            ("last", number, 24),
        ] {
            let name = || Ok(name.into());
            builder.place(None, dtype, Some(offset), name).unwrap();
        }
        let dtype = crate::DType::new(builder.finish().unwrap()).unwrap();
        let mut a = crate::zeros(2, dtype).unwrap();
        let fields = |names| a.view_mut().unwrap().into_fields(names).is_ok();
        assert_eq!(
            [["all", "last"], ["all", "middle"], ["middle", "all"]].map(fields),
            [true, false, false]
        );
    }
}
