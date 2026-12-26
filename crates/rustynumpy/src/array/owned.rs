//! [`Array`], the type whose elements can be changed.

use super::memory::{Block, Memory, Owner, VecMemory};
use super::typed::TypedViewMut;
use super::{ArrayView, ArrayViewMut, check_shape, with_axes_of};
use crate::args::{IntoAxes, IntoIndex, IntoShape, IntoValue, Operand, Trusted, Value};
use crate::error::Result;
use crate::{DType, Element, calls};
use rustynumpy_core as engine;
use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::{Order, RawArray, TypeNum};
use std::ops::Deref;
use std::sync::Arc;

/// `np.ndarray`: an array with any number of dimensions, and a dtype that is known at run time.
///
/// ```
/// use rustynumpy as np;
///
/// let mut a = np::zeros((2, 3), ())?;
/// a.set((0, 0), 1.5)?;
/// a.slice_mut((1, 1..))?.fill(7)?;
/// assert_eq!(a, [[1.5, 0.0, 0.0], [0.0, 7.0, 7.0]]);
/// assert_eq!(a.sum(0)?, [1.5, 7.0, 7.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Everything that only reads elements is a method of [`ArrayView`], which this derefs to. In
/// the same way, functions that take a `&ArrayView<'_>` accept a `&Array`.
///
/// # Arrays are values
///
/// A change of one array never shows in another one, nor in a view. Nevertheless they share
/// their memory as long as possible: to clone an array takes no time, and neither do
/// `reshape`, `t`, and `get` with ranges. An array gets its own copy of the elements before it
/// is changed, if it shares them with something that still exists:
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([1, 2, 3]);
/// let b = a.clone();
/// a.set(0, 10)?;
/// assert_eq!(a, [10, 2, 3]);
/// assert_eq!(b, [1, 2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Therefore, a loop that changes a large array should not keep other large views of it. It
/// may keep small ones, which `get` copies. [`is_shared`](Self::is_shared) tells whether the
/// next change will copy the array.
///
/// # Changing a part of an array
///
/// | Python | here |
/// |---|---|
/// | `a[i, 0] = 5` | [`a.set((i, 0), 5)?`](Self::set) |
/// | `a[mask] = 0` | `a.set(&mask, 0)?` |
/// | `a[1:3] += b` | [`*a.slice_mut(1..3)? += &b;`](Self::slice_mut) |
/// | `a[mask] *= 0.5` | [`a.update(&mask, \|x\| x * 0.5)?`](Self::update) |
/// | `a[:, 0].sort()` | `a.slice_mut((.., 0))?.sort(())?` |
/// | `row = a[0]; row[:] = 1` | `let mut row = a.slice_mut(0)?; row.fill(1)?;` |
///
/// The result of `get` cannot be changed. The compiler refuses what would change a view that is
/// gone at the end of the line:
///
/// ```compile_fail,E0599
/// # use rustynumpy as np;
/// let mut a = np::zeros((2, 3), ())?;
/// a.get(0)?.set(1, 5)?;
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Default)]
pub struct Array(pub(crate) ArrayView<'static>);

impl Deref for Array {
    type Target = ArrayView<'static>;

    #[inline]
    fn deref(&self) -> &ArrayView<'static> {
        &self.0
    }
}

/// Constructors for this crate.
impl Array {
    /// Wraps a new array of the engine.
    ///
    /// # Safety
    /// All of its bytes must be initialised, and its dtype must have been checked.
    pub(crate) unsafe fn from_engine(array: Allocated) -> Array {
        let raw = RawArray::new(
            array.data,
            &array.shape,
            &array.strides,
            array.dtype.clone(),
            false,
        );
        Array(ArrayView {
            raw,
            memory: Memory::Shared(Arc::new(Block::Engine(array))),
        })
    }

    /// An array of zeros in C order. There is no function for memory without a meaning:
    /// reading it would be undefined behaviour, and fresh pages of the system are zero anyway.
    pub(crate) fn zeroed(shape: &[isize], dtype: &DType) -> engine::Result<Array> {
        Array::zeroed_in(shape, dtype, Order::C)
    }

    pub(crate) fn zeroed_in(shape: &[isize], dtype: &DType, order: Order) -> engine::Result<Array> {
        let (shape, dtype) = with_axes_of(shape, dtype.engine());
        check_shape(&shape, dtype.itemsize())?;
        let array = Allocated::zeros(&shape, dtype, order)?;
        // SAFETY: every byte is zero, and `DType`s were checked.
        Ok(unsafe { Array::from_engine(array) })
    }

    pub(crate) fn of_vec<T: Element>(vec: Vec<T>) -> Array {
        let shape = [vec.len() as isize];
        let memory = VecMemory::new(vec);
        let raw = RawArray::contiguous(
            memory.start(),
            &shape,
            engine::DType::builtin(T::NUM),
            false,
        );
        Array(ArrayView {
            raw,
            memory: Memory::Shared(Arc::new(Block::Vec(memory))),
        })
    }

    /// These values, or an error if they do not fit into the memory. To be used instead of
    /// [`of_vec`](Array::of_vec) where the caller chooses their number.
    pub(crate) fn of_values<T: Element>(
        values: impl ExactSizeIterator<Item = T>,
    ) -> engine::Result<Array> {
        let shape = [values.len().try_into().unwrap_or(isize::MAX)];
        let nbytes = engine::alloc::allocation_size(&shape, size_of::<T>())?;
        let mut vec = Vec::new();
        vec.try_reserve_exact(values.len()).map_err(|_| {
            engine::Error::array_memory(nbytes, &shape, &engine::DType::builtin(T::NUM))
        })?;
        vec.extend(values);
        Ok(Array::of_vec(vec))
    }

    /// Sizes and indices, which NumPy has as signed integers.
    pub(crate) fn of_sizes(vec: Vec<usize>) -> Array {
        let is_signed = vec.iter().all(|&size| isize::try_from(size).is_ok());
        let mut array = Array::of_vec(vec);
        if is_signed {
            array.0.raw.dtype = engine::DType::builtin(TypeNum::INTP);
        }
        array
    }

    /// An array without dimensions.
    pub(crate) fn of_number<T: Element>(number: T) -> Array {
        let mut array = Array::of_vec(vec![number]);
        array.0.raw = array.0.raw.with_layout(&[], &[]);
        array
    }

    /// Strings of the same length, padded with zeros.
    pub(crate) fn of_strings<S: AsRef<str>>(list: &[S]) -> Array {
        let longest = list.iter().map(|text| text.as_ref().chars().count()).max();
        let longest = longest.unwrap_or(0).max(1);
        let mut chars = vec![0u32; longest * list.len()];
        for (item, text) in chars.chunks_exact_mut(longest).zip(list) {
            for (place, char) in item.iter_mut().zip(text.as_ref().chars()) {
                *place = char.into();
            }
        }
        let memory = VecMemory::new(chars);
        let dtype = engine::DType::unicode(longest);
        let raw = RawArray::contiguous(memory.start(), &[list.len() as isize], dtype, false);
        Array(ArrayView {
            raw,
            memory: Memory::Shared(Arc::new(Block::Vec(memory))),
        })
    }

    /// A string without dimensions.
    pub(crate) fn of_string(text: &str) -> Array {
        let mut array = Array::of_strings(&[text]);
        array.0.raw = array.0.raw.with_layout(&[], &[]);
        array
    }
}

/// Memory that comes from elsewhere.
impl Array {
    /// Uses the memory of something that lends a slice, such as an `Arc<[f64]>` or a file that
    /// is mapped into memory. The owner is dropped together with the last array that uses it.
    ///
    /// The array has one dimension. It is copied before it is changed, since the owner may have
    /// given the slice to others, too.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// # use std::sync::Arc;
    /// let data: Arc<[f64]> = Arc::new([1.0, 2.0, 3.0, 4.0]);
    /// let a = np::Array::from_owner(data.clone());
    /// assert_eq!(a.as_ptr(), data.as_ptr().cast());
    /// assert_eq!(a.reshape((2, 2))?, [[1.0, 2.0], [3.0, 4.0]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn from_owner<T: Element, O>(owner: O) -> Array
    where
        O: AsRef<[T]> + Send + Sync + 'static,
    {
        // `as_ref` is somebody else's code: it is called once, and what it says is final.
        let (owner, slice) = Owner::lend(owner);
        let raw = RawArray::contiguous(
            slice.cast_mut().cast(),
            &[slice.len() as isize],
            engine::DType::builtin(T::NUM),
            false,
        );
        Array(ArrayView {
            raw,
            memory: Memory::Shared(Arc::new(Block::Owner(owner))),
        })
    }

    /// An array in memory that something else owns, for example a library in another language.
    /// The strides are in bytes.
    ///
    /// If `is_writable`, changes of the array are written to this memory, unless another array
    /// shares it. Otherwise the array is copied before it is changed.
    ///
    /// # Errors
    /// If `shape` and `strides` have different lengths, or the array is too large.
    ///
    /// # Safety
    /// As long as `owner` exists, on whatever thread it is used and dropped:
    ///
    /// * All elements must lie in the same allocation, which `data` must be derived from. All
    ///   of their bytes must be initialised.
    /// * Nobody may write to them, except this array.
    /// * If `is_writable`, the memory must be writable, and nobody else may read it.
    /// * The pointer must stay valid when `owner` is moved. (That to the elements of a `Box`
    ///   does not: put it into another box, and then ask it for the pointer.)
    #[track_caller]
    pub unsafe fn from_raw_parts(
        data: *mut u8,
        shape: impl IntoShape,
        strides: impl IntoShape,
        dtype: &DType,
        is_writable: bool,
        owner: Box<dyn std::any::Any + Send + Sync>,
    ) -> Result<Array> {
        let (shape, strides) = (shape.into_shape().0, strides.into_shape().0);
        if shape.len() != strides.len() {
            return Err(engine::Error::value(
                "shape and strides must have the same length",
            ))?;
        }
        if dtype.engine().has_refs() || dtype.engine().has_subarray() {
            return Err(engine::Error::type_(
                "elements that own memory or are arrays cannot come from elsewhere",
            ))?;
        }
        check_shape(&shape, dtype.itemsize())?;
        let owner = Owner::new(owner, !is_writable);
        let raw = RawArray::new(data, &shape, &strides, dtype.engine().clone(), false);
        Ok(Array(ArrayView {
            raw,
            memory: Memory::Shared(Arc::new(Block::Owner(owner))),
        }))
    }
}

impl Array {
    /// The array itself. What this is good for is a [view](ArrayView::into_owned), but it is
    /// not always obvious which of the two a function returns.
    pub fn into_owned(self) -> Array {
        self
    }
}

/// # Changes
///
/// These copy the array first if it shares its memory; see [above](Self#arrays-are-values). In a
/// loop, a view of one row that is still alive makes each change copy the whole array: drop it
/// before, or work with [`slice_mut`](Self::slice_mut).
impl Array {
    /// Whether the next change copies the elements, since something else uses them: a clone, a
    /// view, or their owner. An array that shows elements several times, like the result of
    /// [`broadcast_to`](crate::broadcast_to), is copied in any case.
    pub fn is_shared(&self) -> bool {
        match &self.0.memory {
            Memory::Shared(block) => Arc::strong_count(block) > 1 || !block.is_writable(),
            Memory::Borrowed(_) => true,
        }
    }

    /// `a[index] = value`
    ///
    /// The value is broadcast to the shape of what is selected, and converted to the dtype of
    /// the array.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::arange(6)?;
    /// a.set(0, -1)?;
    /// a.set(4.., [40, 50])?;
    /// a.set([1, 3], 0)?;
    /// assert_eq!(a, [-1, 0, 2, 0, 40, 50]);
    /// a.set(a.less(1), 7)?;
    /// assert_eq!(a, [7, 7, 2, 7, 40, 50]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The value can be a view of the same array: in `a.set(i, a.get(j)?)?`, only the view is
    /// copied.
    ///
    /// # Errors
    /// If the index does not fit the array, the value does not fit what it selects, or a number
    /// cannot be converted to the dtype.
    #[track_caller]
    pub fn set<'i>(&mut self, index: impl IntoIndex<'i>, mut value: impl Value) -> Result<()> {
        let mut value = value.take_value();
        self.detach(&mut value)?;
        self.0.make_mut()?;
        let offset = index.offset(&self.0.raw.shape, &self.0.raw.strides, Trusted);
        let mut elements = self.elements_mut()?;
        match offset {
            Some(offset) => calls::set_element(&mut elements, offset, &value)?,
            None => calls::set_index(&mut elements, &index.into_index(), &value)?,
        }
        Ok(())
    }

    /// `a[...] = value`: assigns a value to all elements, or an array to another. The value is
    /// broadcast to the shape of this array, and converted to its dtype.
    ///
    /// # Errors
    /// If the shapes do not fit, or a number cannot be converted to the dtype.
    #[track_caller]
    pub fn assign(&mut self, mut value: impl Value) -> Result<()> {
        let mut value = value.take_value();
        self.detach(&mut value)?;
        Ok(calls::assign(&mut *self.elements_mut()?, &value)?)
    }

    /// `a.fill(value)`: another name of [`assign`](Self::assign).
    #[track_caller]
    pub fn fill(&mut self, value: impl Value) -> Result<()> {
        self.assign(value)
    }

    /// `a[index] = f(a[index])`, for any index: also for lists and masks, unlike
    /// [`slice_mut`](Self::slice_mut).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::array([1.0, -2.0, 3.0, -4.0]);
    /// a.update(a.less(0), |x| x * 10)?;
    /// a.update(0, np::exp)?;
    /// assert_eq!(a, [std::f64::consts::E, -20.0, 3.0, -40.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// If an index selects an element several times, it is changed once, as in Python. The
    /// method [`at`](crate::UFunc::at) of ufuncs changes it several times.
    ///
    /// # Errors
    /// If the index does not fit the array, if the function fails, or if its result does not
    /// fit.
    #[track_caller]
    pub fn update<'i, V: IntoValue>(
        &mut self,
        index: impl IntoIndex<'i>,
        f: impl FnOnce(Array) -> V,
    ) -> Result<()> {
        let index = index.into_index();
        let selected = calls::get(self, &index)?.into_owned();
        let value = f(selected).into_value()?;
        self.set(index, value)
    }

    /// The elements for changes, in memory that nobody else uses.
    pub(crate) fn elements_mut(&mut self) -> engine::Result<ArrayViewMut<'_>> {
        self.0.elements_mut()
    }

    /// If a value was given away and shares the memory of this array, only the value is copied,
    /// so that the array does not have to be.
    pub(crate) fn detach(&self, value: &mut Operand<'_>) -> engine::Result<()> {
        if let Operand::Owned(value) = value
            && self.0.memory.is_same_block(&value.memory)
        {
            *value = value.duplicate()?.0;
        }
        Ok(())
    }

    /// Borrows the whole array for changes.
    ///
    /// # Errors
    /// If there is not enough memory for a copy.
    #[track_caller]
    pub fn view_mut(&mut self) -> Result<ArrayViewMut<'_>> {
        Ok(self.elements_mut()?)
    }

    /// Borrows a part of the array for changes. It can be selected with integers and ranges.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use rustynumpy::s;
    /// let mut a = np::zeros((2, 4), ())?;
    /// a.slice_mut((0, 1..3))?.fill(7)?;
    /// *a.slice_mut(s![:, ::2])? += 0.5;
    /// assert_eq!(a, [[0.5, 7.0, 7.5, 0.0], [0.5, 0.0, 0.5, 0.0]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the index does not fit the array, or consists of lists or masks. For those there are
    /// [`set`](Self::set) and [`update`](Self::update).
    #[track_caller]
    pub fn slice_mut<'i>(&mut self, index: impl IntoIndex<'i>) -> Result<ArrayViewMut<'_>> {
        self.view_mut()?.into_slice(index)
    }

    /// Borrows a field of a structured array for changes.
    ///
    /// # Errors
    /// If there is no such field.
    #[track_caller]
    pub fn field_mut(&mut self, name: &str) -> Result<ArrayViewMut<'_>> {
        let [field] = self.view_mut()?.into_fields([name])?;
        Ok(field)
    }

    /// Borrows the array for changes with its axes in another order. `()` reverses them.
    ///
    /// # Errors
    /// If these are not the axes of the array, each of them once.
    #[track_caller]
    pub fn transpose_mut(&mut self, axes: impl IntoAxes) -> Result<ArrayViewMut<'_>> {
        self.view_mut()?.into_transposed(axes)
    }

    /// Borrows the real parts of complex numbers for changes. `a.real = 5` in Python is:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::array([np::complex128::new(1.0, 2.0)]);
    /// a.real_mut()?.fill(5)?;
    /// assert_eq!(a, [np::complex128::new(5.0, 2.0)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// For other arrays, these are the elements themselves.
    ///
    /// # Errors
    /// If there is not enough memory for a copy that nobody else uses.
    #[track_caller]
    pub fn real_mut(&mut self) -> Result<ArrayViewMut<'_>> {
        self.view_mut()?.into_real()
    }

    /// Borrows the imaginary parts of complex numbers for changes, like
    /// [`real_mut`](Self::real_mut).
    ///
    /// # Errors
    /// If these are no complex numbers.
    #[track_caller]
    pub fn imag_mut(&mut self) -> Result<ArrayViewMut<'_>> {
        self.view_mut()?.into_imag()
    }

    /// Borrows the elements as a Rust type, to change them in fast loops:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::zeros((3, 3), np::float64)?;
    /// let mut view = a.typed_mut::<f64>()?;
    /// for i in 0..3 {
    ///     view[(i, i)] = 1.0;
    /// }
    /// assert_eq!(a, np::eye(3, ())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// Booleans that are neither 0 nor 1 become 1.
    ///
    /// # Errors
    /// If the elements are not of exactly this type, in the byte order of the machine, and
    /// aligned.
    #[track_caller]
    pub fn typed_mut<T: Element>(&mut self) -> Result<TypedViewMut<'_, T>> {
        self.view_mut()?.into_typed()
    }

    /// All elements in C order, in the memory of the array if possible: if it was made from a
    /// `Vec` of this type, and no other array shares the memory.
    ///
    /// # Errors
    /// Those of [`to_vec`](ArrayView::to_vec).
    #[track_caller]
    pub fn into_vec<T: Element>(mut self) -> Result<Vec<T>> {
        let raw = &self.0.raw;
        let is_simple = raw.is_c_contiguous()
            && !raw.dtype.is_swapped()
            && engine::DType::builtin_ref(T::NUM).equiv(&raw.dtype);
        if !is_simple || !self.0.is_unique() {
            return self.to_vec();
        }
        if T::NUM.is_bool() {
            // Makes sure that they are 0 or 1.
            self.typed_mut::<T>()?;
        }
        let ArrayView { raw, memory } = self.0;
        let Memory::Shared(block) = memory else {
            unreachable!("only shared memory can be unique");
        };
        let block = match Arc::try_unwrap(block) {
            Ok(Block::Vec(memory)) => {
                // SAFETY: these are `len` valid values of `T`.
                match unsafe { memory.into_vec::<T>(raw.data, raw.size()) } {
                    Ok(vec) => return Ok(vec),
                    Err(memory) => Arc::new(Block::Vec(memory)),
                }
            }
            Ok(block) => Arc::new(block),
            Err(block) => block,
        };
        let memory = Memory::Shared(block);
        ArrayView { raw, memory }.to_vec()
    }
}
