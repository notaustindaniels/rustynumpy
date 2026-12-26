//! `a.flat` (`PyArrayIter_Type` in `iterators.c`, `array_flat_set` in `getset.c`).

use std::cell::Cell;
use std::sync::Arc;

use smallvec::{SmallVec, smallvec};

use crate::args::{Dims, Order, Strides, c_strides};
use crate::array::{NdArray, may_overlap};
use crate::cast::{CastLoop, CastOpts, get_cast};
use crate::create::{self, AsarrayOpts, IntoArray, asarray_with, assign_element};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::index::{Index, IntoIndex, Slice};
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// Iterators of this kind have not grown with [`MAXDIMS`](crate::args::MAXDIMS).
const MAXDIMS_LEGACY: usize = 32;

const INVALID_INDEX: &str = "only integers, slices (`:`), ellipsis (`...`) and integer or boolean \
                             arrays are valid indices";

/// An array as one long row of elements in C order (`np.flatiter`, what `a.flat` returns).
///
/// It can be indexed like an array with one dimension, and iterated over. Reading gives copies;
/// [`FlatIter::set`] changes the array.
///
/// ```
/// use rustynumpy_core::create::arange;
/// use rustynumpy_core::s;
///
/// let a = arange(0i64, 6, 1)?.reshape([2, 3])?;
/// let t = a.transpose(None)?;
/// assert_eq!(t.flat()?.get(1..4)?.to_vec::<i64>()?, [3, 1, 4]);
/// t.flat()?.set([0, 5], [10i64, 50])?;
/// assert_eq!(a.to_vec::<i64>()?, [10, 1, 2, 3, 4, 50]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// The type is a handle: see [`FlatIter::clone_handle`].
pub struct FlatIter(Arc<Flat>);

struct Flat {
    array: NdArray,
    /// Shape and strides after broadcasting.
    shape: Dims,
    strides: Strides,
    /// Number of elements between neighbours along each axis.
    factors: SmallVec<[isize; 4]>,
    size: isize,
    contiguous: Cell<bool>,
    /// Position; all the rest follows from it.
    index: Cell<isize>,
}

/// What an index of a flat iterator selects (`prepare_index_noarray`).
enum Selection {
    Element(isize),
    Slice(Slice),
    /// `...` or nothing at all.
    All {
        empty: bool,
    },
    Truth(bool),
    /// A mask with as many values as there are elements.
    Mask(NdArray),
    /// Positions, of dtype `intp`.
    Positions(NdArray),
    /// Several entries of which each is valid.
    Invalid,
}

impl NdArray {
    /// Iterator over all elements that can be indexed (`a.flat`).
    pub fn flat(&self) -> Result<FlatIter> {
        FlatIter::new(self)
    }

    /// Set all elements in C order to the given ones, over and over again if there are not
    /// enough of them (`a.flat = values`).
    pub fn set_flat(&self, values: impl IntoArray) -> Result<()> {
        self.require_writeable("array")?;
        // Which makes a copy of values that share memory with an array of one dimension.
        let order = if self.is_f_contiguous() { Order::F } else { Order::K };
        let dtype = Some(self.dtype().clone());
        let values = asarray_with(values, &AsarrayOpts { dtype, order, ..Default::default() })?;
        let (values, it) = (FlatIter::new(&values)?, FlatIter::new(self)?);
        if values.0.size == 0 {
            return Ok(());
        }
        it.0.write(&values.0, it.0.size, 0, 1)
    }
}

impl Flat {
    fn new(array: &NdArray, shape: Dims) -> Result<Flat> {
        if array.ndim() > MAXDIMS_LEGACY {
            bail!(
                Runtime,
                "this function only supports up to {MAXDIMS_LEGACY} dimensions but \
                 the array has {}.",
                array.ndim()
            );
        }
        let new_axes = shape.len() - array.ndim();
        let strides = shape.iter().enumerate().map(|(i, &n)| match i.checked_sub(new_axes) {
            Some(k) if array.shape()[k] == n => array.strides()[k],
            _ => 0,
        });
        Ok(Flat {
            strides: strides.collect(),
            factors: c_strides(&shape, 1).into_iter().collect(),
            size: shape.iter().product::<usize>() as isize,
            contiguous: Cell::new(array.is_c_contiguous() && array.shape() == &shape[..]),
            index: Cell::new(0),
            array: array.clone(),
            shape,
        })
    }

    /// Address of an element, which must exist.
    #[inline]
    fn ptr(&self, index: isize) -> *mut u8 {
        debug_assert!(index >= 0 && index < self.size);
        let data = self.array.data_ptr();
        if self.contiguous.get() {
            return data.wrapping_offset(index * self.array.itemsize() as isize);
        }
        // The last axis is what remains, and needs no division.
        let (Some((_, factors)), Some((last, strides))) =
            (self.factors.split_last(), self.strides.split_last())
        else {
            return data;
        };
        let (mut rest, mut offset) = (index, 0);
        for (&f, &s) in factors.iter().zip(strides) {
            offset += rest / f * s;
            rest %= f;
        }
        data.wrapping_offset(offset + rest * last)
    }

    /// One stride that leads from each element to the next one, if there is one.
    fn single_stride(&self) -> Option<isize> {
        match self.strides[..] {
            _ if self.contiguous.get() => Some(self.array.itemsize() as isize),
            [] => Some(0),
            [s] => Some(s),
            _ => None,
        }
    }

    /// `check_and_adjust_index`
    fn check(&self, index: isize) -> Result<isize> {
        let size = self.size;
        if index < -size || index >= size {
            bail!(Index, "index {index} is out of bounds for size {size}");
        }
        Ok(if index < 0 { index + size } else { index })
    }

    fn scalar(&self, index: isize) -> Result<Scalar> {
        // SAFETY: the address of an element.
        unsafe { self.array.scalar_at(self.ptr(index)) }
    }

    fn select(&self, index: impl IntoIndex) -> Result<Selection> {
        let index = index.into_index();
        // `array.index()` gives up after twice as many entries as there can be dimensions.
        if index.len() > 2 * crate::args::MAXDIMS {
            bail!(Index, "too many indices for array");
        }
        let mut found: Option<Selection> = None;
        let (mut axes, mut ellipsis, mut new_axis_first) = (0, false, false);
        let mut invalid = false;
        let mut add = |s: Selection| {
            // Only an index with a single entry is valid, but other errors come first, and a
            // truth value in front hides what follows.
            match &found {
                None => found = Some(s),
                Some(Selection::Truth(_)) => {}
                Some(_) => invalid = true,
            }
        };
        let single = index.len() == 1;
        for entry in &index {
            let converted;
            let entry = match entry {
                Index::Field(name) => {
                    converted = FlatIter::index_from_list(create::array(name.as_str())?)?;
                    &converted
                }
                Index::Fields(names) => {
                    converted = FlatIter::index_from_list(create::array(names.clone())?)?;
                    &converted
                }
                entry => entry,
            };
            match entry {
                Index::Ellipsis => {
                    if ellipsis {
                        bail!(Index, "an index can only have a single ellipsis ('...')");
                    }
                    ellipsis = true;
                    add(Selection::All { empty: false });
                }
                Index::NewAxis => {
                    new_axis_first |= std::ptr::eq(entry, &index[0]);
                    add(Selection::Invalid);
                }
                Index::Slice(s) => {
                    axes += 1;
                    add(Selection::Slice(*s));
                }
                Index::Int(i) => {
                    axes += 1;
                    add(Selection::Element(*i));
                }
                Index::Array(a) if a.dtype().num() == TypeNum::Bool => {
                    if single && a.shape() == [self.size as usize] {
                        return Ok(Selection::Mask(a.clone()));
                    }
                    if a.ndim() == 0 {
                        add(Selection::Truth(a.item::<bool>()?));
                        continue;
                    }
                    axes += a.ndim();
                    if a.ndim() == 1 {
                        add(Selection::Mask(a.clone()));
                    }
                }
                Index::Array(a) if a.dtype().num().is_integer() => {
                    axes += 1;
                    if a.ndim() > 0 {
                        add(Selection::Positions(a.clone()));
                        continue;
                    }
                    let i = match a.dtype().num().is_unsigned() {
                        true => isize::try_from(a.item::<u64>()?).ok(),
                        false => Some(a.item::<i64>()? as isize),
                    };
                    let Some(i) = i else {
                        bail!(Overflow, "Python int too large to convert to C long");
                    };
                    add(Selection::Element(i));
                }
                Index::Array(_) => {
                    bail!(Index, "arrays used as indices must be of integer (or boolean) type")
                }
                Index::Field(_) | Index::Fields(_) => {
                    unreachable!("names have been converted to an array")
                }
            }
        }
        if axes > 1 {
            bail!(
                Index,
                "too many indices for flat iterator: \
                 flat iterator is 1-dimensional, but {axes} were indexed"
            );
        }
        for entry in &index {
            // The mask of the right length has returned already, unless it is one of several
            // entries.
            if let Index::Array(a) = entry
                && a.dtype().num() == TypeNum::Bool
                && let &[n] = a.shape()
                && n > 0
                && n as isize != self.size
            {
                bail!(
                    Index,
                    "boolean index did not match indexed flat iterator along axis 0; \
                     size of axis is {} but size of corresponding boolean axis is {n}",
                    self.size
                );
            }
        }
        match found {
            _ if new_axis_first => bail!(Index, "{INVALID_INDEX}"),
            _ if invalid => Ok(Selection::Invalid),
            None => Ok(Selection::All { empty: true }),
            // The array itself, which may share memory with this one, if it has the right dtype.
            Some(Selection::Positions(a)) if a.dtype() == &DType::INTP => {
                Ok(Selection::Positions(a))
            }
            Some(Selection::Positions(a)) => Ok(Selection::Positions(a.astype(DType::INTP)?)),
            Some(selection) => Ok(selection),
        }
    }

    /// Elements that follow each other at the same distance, starting with number `start` and
    /// going on with `start + step`: the first address, the distance, and how many of `count`.
    fn line(&self, start: isize, step: isize, count: isize) -> (*mut u8, isize, isize) {
        let p = self.ptr(start);
        if let Some(stride) = self.single_stride() {
            return (p, stride.wrapping_mul(step), count);
        }
        let last = self.shape.len() - 1;
        let (len, at) = (self.shape[last] as isize, start % self.shape[last] as isize);
        let n = match step {
            1.. => (len - 1 - at) / step + 1,
            0 => count,
            _ => at / step.unsigned_abs() as isize + 1,
        };
        (p, self.strides[last].wrapping_mul(step), n.min(count))
    }

    /// Are the lines too short to be worth a call?
    fn is_narrow(&self) -> bool {
        self.single_stride().is_none() && self.shape.last().is_some_and(|&n| n < 8)
    }

    /// Copy elements to a new array. The numbers of the elements must be valid.
    fn read(&self, shape: Dims, from: impl Iterator<Item = Result<isize>>) -> Result<NdArray> {
        self.read_ptrs(shape, from.map(|i| i.map(|i| self.ptr(i))))
    }

    fn read_ptrs(
        &self,
        shape: Dims,
        from: impl Iterator<Item = Result<*mut u8>>,
    ) -> Result<NdArray> {
        // SAFETY: every element is written below, or the array is dropped.
        let out = unsafe { new_array(shape, self.array.dtype())? };
        let (itemsize, data, size) = (out.itemsize(), out.data_ptr(), out.size());
        let to = (0..size).map(|i| data.wrapping_add(i * itemsize));
        // SAFETY: addresses of elements.
        unsafe { Copier::new(&self.array, &out)?.run(to.zip(from).map(|(t, f)| Ok((f?, t))))? };
        Ok(out)
    }

    fn read_slice(&self, start: isize, step: isize, count: usize) -> Result<NdArray> {
        if self.is_narrow() {
            return self.read(smallvec![count], (0..count as isize).map(|i| Ok(start + i * step)));
        }
        let dtype = self.array.dtype();
        // SAFETY: every element is written below, or the array is dropped.
        let out = unsafe { new_array(smallvec![count], dtype)? };
        let cast = get_cast(dtype, dtype, CastOpts::default())?;
        let (itemsize, count) = (out.itemsize() as isize, count as isize);
        let mut done = 0;
        while done < count {
            let (from, stride, n) = self.line(start + done * step, step, count - done);
            let to = out.data_ptr().wrapping_offset(done * itemsize);
            // SAFETY: all of the line lies inside of the array, and the new one is long enough.
            unsafe { cast.call(from, stride, to, itemsize, n as usize)? };
            done += n;
        }
        Ok(out)
    }

    /// Set `count` elements `start + i * step` to the elements `i % size` of `values`, one after
    /// the other: a value may be an element that was set before.
    fn write(&self, values: &Flat, count: isize, start: isize, step: isize) -> Result<()> {
        let copy = Copier::new(&values.array, &self.array)?;
        if copy.overlaps || self.is_narrow() || values.is_narrow() {
            let mut from = Walk::new(values);
            let pairs = (0..count).map(|i| Ok((from.next(), self.ptr(start + i * step))));
            // SAFETY: addresses of elements.
            return unsafe { copy.run(pairs) };
        }
        let mut i = 0;
        while i < count {
            let (to, to_stride, n) = self.line(start + i * step, step, count - i);
            let first = i % values.size;
            let (from, from_stride, n) = values.line(first, 1, n.min(values.size - first));
            // SAFETY: both lines lie inside of their arrays, which do not overlap.
            unsafe { copy.cast.call(from, from_stride, to, to_stride, n as usize)? };
            i += n;
        }
        Ok(())
    }
}

/// Addresses of all elements in C order, over and over again. There must be at least one.
struct Walk<'a> {
    flat: &'a Flat,
    index: Dims,
    ptr: *mut u8,
    /// Elements left on the current line, and their distance.
    left: usize,
    stride: isize,
}

impl<'a> Walk<'a> {
    fn new(flat: &'a Flat) -> Walk<'a> {
        let (left, stride) = match flat.single_stride() {
            Some(stride) => (flat.size as usize, stride),
            None => (flat.shape[flat.shape.len() - 1], flat.strides[flat.shape.len() - 1]),
        };
        let index = smallvec![0; flat.shape.len()];
        Walk { flat, index, ptr: flat.array.data_ptr(), left, stride }
    }

    #[inline]
    fn next(&mut self) -> *mut u8 {
        if self.left == 0 {
            self.next_line();
        }
        let p = self.ptr;
        self.left -= 1;
        self.ptr = p.wrapping_offset(self.stride);
        p
    }

    fn next_line(&mut self) {
        let it = self.flat;
        self.ptr = it.array.data_ptr();
        if it.single_stride().is_some() {
            self.left = it.size as usize;
            return;
        }
        let last = it.shape.len() - 1;
        self.left = it.shape[last];
        for d in (0..last).rev() {
            self.index[d] += 1;
            if self.index[d] < it.shape[d] {
                break;
            }
            self.index[d] = 0;
        }
        for (&i, &s) in self.index[..last].iter().zip(&it.strides) {
            self.ptr = self.ptr.wrapping_offset(i as isize * s);
        }
    }
}

/// Copies single elements between two arrays of equivalent dtypes that may share memory.
struct Copier {
    cast: CastLoop,
    overlaps: bool,
    itemsize: usize,
    /// Is an element nothing but its bytes?
    plain: bool,
    /// Room for an element that overlaps with its target.
    element: Option<NdArray>,
}

impl Copier {
    fn new(from: &NdArray, to: &NdArray) -> Result<Copier> {
        let dtype = to.dtype();
        let overlaps = may_overlap(to, from);
        Ok(Copier {
            cast: get_cast(from.dtype(), dtype, CastOpts::default())?,
            overlaps,
            itemsize: dtype.itemsize().max(from.itemsize()),
            plain: from.dtype() == dtype && !dtype.is_refcounted() && !dtype.is_structured(),
            element: overlaps.then(|| NdArray::zeros((), dtype)).transpose()?,
        })
    }

    /// `*to = *from` for all pairs, one after the other.
    ///
    /// # Safety
    /// These are addresses of elements of the two arrays.
    unsafe fn run(&self, pairs: impl Iterator<Item = Result<(*mut u8, *mut u8)>>) -> Result<()> {
        /// # Safety
        /// Elements of `N` bytes.
        unsafe fn copy<const N: usize>(
            mut pairs: impl Iterator<Item = Result<(*mut u8, *mut u8)>>,
        ) -> Result<()> {
            pairs.try_for_each(|pair| {
                let (from, to) = pair?;
                // SAFETY: that of the caller. Arrays of bytes need no alignment.
                unsafe { to.cast::<[u8; N]>().write(from.cast::<[u8; N]>().read()) };
                Ok(())
            })
        }
        // SAFETY: numbers of this size.
        unsafe {
            match self.itemsize {
                1 if self.plain => return copy::<1>(pairs),
                2 if self.plain => return copy::<2>(pairs),
                4 if self.plain => return copy::<4>(pairs),
                8 if self.plain => return copy::<8>(pairs),
                16 if self.plain => return copy::<16>(pairs),
                _ => {}
            }
        }
        for pair in pairs {
            let (mut from, to) = pair?;
            if let Some(element) = &self.element
                && to != from
                && to.addr().abs_diff(from.addr()) < self.itemsize
            {
                // SAFETY: addresses of elements, and an array for one of them.
                unsafe { self.cast.call(from, 0, element.data_ptr(), 0, 1)? };
                from = element.data_ptr();
            }
            // SAFETY: addresses of elements that are the same or do not overlap.
            unsafe { self.cast.call(from, 0, to, 0, 1)? };
        }
        Ok(())
    }
}

/// Array for `count` elements in C order.
///
/// # Safety
/// See [`NdArray::uninit`].
unsafe fn new_array(shape: Dims, dtype: &DType) -> Result<NdArray> {
    let strides = c_strides(&shape, dtype.itemsize());
    NdArray::allocate(shape, dtype.clone(), strides, false)
}

impl FlatIter {
    /// Iterator over the elements of an array of at most 32 dimensions.
    #[allow(clippy::arc_with_non_send_sync)] // as for `NdIter`
    pub fn new(array: &NdArray) -> Result<FlatIter> {
        let shape = Dims::from_slice(array.shape());
        Ok(FlatIter(Arc::new(Flat::new(array, shape)?)))
    }

    /// Iterator over the elements after broadcasting to a shape that must fit.
    #[allow(clippy::arc_with_non_send_sync)] // as for `NdIter`
    pub(super) fn broadcast(array: &NdArray, shape: &[usize]) -> Result<FlatIter> {
        Ok(FlatIter(Arc::new(Flat::new(array, Dims::from_slice(shape))?)))
    }

    /// Another handle of the same iterator: both share their position.
    pub fn clone_handle(&self) -> FlatIter {
        FlatIter(self.0.clone())
    }

    /// The array that is iterated over (`it.base`).
    pub fn base(&self) -> &NdArray {
        &self.0.array
    }

    /// Number of elements (`len(it)`).
    pub fn len(&self) -> usize {
        self.0.size as usize
    }
    /// Are there no elements at all?
    pub fn is_empty(&self) -> bool {
        self.0.size == 0
    }

    /// Position of the next element (`it.index`).
    pub fn index(&self) -> isize {
        self.0.index.get()
    }

    /// Position of the next element as an index of the array (`it.coords`).
    pub fn coords(&self) -> SmallVec<[isize; 4]> {
        let (it, ndim) = (&*self.0, self.0.array.ndim());
        let mut out: SmallVec<[isize; 4]> = smallvec![0; it.shape.len()];
        let index = it.index.get();
        // At the end NumPy's iterator is back at zero, except where it does not count the axes
        // or has short code for it.
        if index < it.size || it.contiguous.get() || it.shape.len() <= 2 {
            let mut rest = index;
            for (i, &f) in out.iter_mut().zip(&it.factors) {
                if f != 0 {
                    *i = rest / f;
                    rest %= f;
                }
            }
        }
        // This is wrong for an operand of a broadcast that has fewer dimensions, as in NumPy.
        out.truncate(ndim);
        out
    }

    /// Go to an element (`PyArray_ITER_GOTO1D`). Negative positions count from the end, and that
    /// after the last element is the end.
    pub fn goto(&self, index: isize) -> Result<()> {
        let index = if index == self.0.size { index } else { self.0.check(index)? };
        self.0.index.set(index);
        Ok(())
    }

    /// Go back to the first element.
    pub fn reset(&self) {
        self.0.index.set(0);
    }

    /// The next element, or `None` at the end (`next(it)`).
    pub fn next_value(&self) -> Option<Result<Scalar>> {
        let index = self.0.index.get();
        if index >= self.0.size {
            return None;
        }
        self.0.index.set(index + 1);
        Some(self.0.scalar(index))
    }

    /// Address of the next element, for those who have scalars of their own; moves on like
    /// [`FlatIter::next_value`].
    pub fn next_ptr(&self) -> Option<*mut u8> {
        let index = self.0.index.get();
        if index >= self.0.size {
            return None;
        }
        self.0.index.set(index + 1);
        Some(self.0.ptr(index))
    }

    /// Address of the element at `i`, which may be negative.
    pub fn element_ptr(&self, i: isize) -> Result<*mut u8> {
        self.0.check(i).map(|i| self.0.ptr(i))
    }

    /// Elements by position (`it[index]`): a new array, without dimensions for an integer.
    /// The index has one entry: an integer, a slice, `...`, an array of integers or a mask.
    /// Moves the iterator back to the start.
    pub fn get(&self, index: impl IntoIndex) -> Result<NdArray> {
        let it = &*self.0;
        let selection = it.select(index)?;
        if let Selection::Truth(value) = selection {
            warn_truth()?;
            return match value {
                false => it.read(smallvec![0], std::iter::empty()),
                true => it.read(Dims::new(), std::iter::once(self.current())),
            };
        }
        self.reset();
        match selection {
            Selection::Element(i) => it.read(Dims::new(), std::iter::once(it.check(i))),
            Selection::All { .. } => it.read_slice(0, 1, self.len()),
            Selection::Slice(s) => {
                let (start, step, count) = s.indices(self.len())?;
                it.read_slice(start, step, count)
            }
            Selection::Mask(mask) => {
                let mask = mask.to_vec::<bool>()?;
                let count = mask.iter().filter(|&&m| m).count();
                let mut elements = Walk::new(it);
                let elements = mask.into_iter().map(|m| (m, elements.next()));
                it.read_ptrs(smallvec![count], elements.filter(|e| e.0).map(|e| Ok(e.1)))
            }
            Selection::Positions(a) => {
                let (shape, list) = (Dims::from_slice(a.shape()), FlatIter::new(&a)?);
                let mut positions = Walk::new(&list.0);
                // SAFETY: the address of an element of dtype `intp`.
                let mut next = || unsafe { positions.next().cast::<isize>().read_unaligned() };
                it.read(shape, (0..list.0.size).map(|_| it.check(next())))
            }
            Selection::Invalid => bail!(Index, "{INVALID_INDEX}"),
            Selection::Truth(_) => unreachable!("done above"),
        }
    }

    /// Element at `i`, which may be negative (`it[i]`), as a scalar.
    pub fn get_scalar(&self, i: isize) -> Result<Scalar> {
        self.reset();
        self.0.check(i).and_then(|i| self.0.scalar(i))
    }

    /// Change elements by position (`it[index] = values`), see [`FlatIter::get`]. If there are
    /// not enough values they are used again from the start.
    ///
    /// Python tells `it[...]` from `it[...,]`, which is an error like `it[()]` when elements are
    /// set. The tuple has to be passed as `()`, which is the same for [`FlatIter::get`].
    pub fn set(&self, index: impl IntoIndex, values: impl IntoArray) -> Result<()> {
        let it = &*self.0;
        it.array.require_writeable("underlying array")?;
        let selection = it.select(index)?;
        let set = |i: isize, value: &create::Nested| {
            // SAFETY: the address of an element.
            let element = unsafe {
                let dtype = it.array.dtype().clone();
                it.array.view_raw(it.ptr(i), dtype, Dims::new(), Strides::new())
            };
            assign_element(&element, value)
        };
        match selection {
            Selection::All { empty: true } => {
                bail!(Index, "Assigning to a flat iterator with a 0-D index is not supported")
            }
            Selection::Truth(value) => {
                warn_truth()?;
                return if value { set(self.current()?, &values.into_nested()) } else { Ok(()) };
            }
            _ => self.reset(),
        }
        if let Selection::Element(i) = selection {
            let i = it.check(i)?;
            return set(i, &values.into_nested())
                .map_err(|_| err!(Value, "Error setting single item of array."));
        }
        let dtype = Some(it.array.dtype().clone());
        let values = asarray_with(values, &AsarrayOpts { dtype, ..Default::default() })?;
        let values = Flat::new(&values, Dims::from_slice(values.shape()))?;
        if values.size == 0 {
            return Ok(());
        }
        match selection {
            Selection::All { .. } => it.write(&values, it.size, 0, 1),
            Selection::Slice(s) => {
                let (start, step, count) = s.indices(self.len())?;
                it.write(&values, count as isize, start, step)
            }
            Selection::Mask(mask) => {
                let copy = Copier::new(&values.array, &it.array)?;
                let mask = FlatIter::new(&mask)?;
                let (mut elements, mut masks) = (Walk::new(it), Walk::new(&mask.0));
                let mut from = Walk::new(&values);
                let pairs = (0..mask.0.size).filter_map(|_| {
                    let (to, m) = (elements.next(), masks.next());
                    // Not read before the loop: the mask may be the array itself.
                    // SAFETY: the address of an element.
                    (unsafe { m.read() } != 0).then(|| Ok((from.next(), to)))
                });
                // SAFETY: addresses of elements.
                unsafe { copy.run(pairs) }
            }
            Selection::Positions(a) => {
                let copy = Copier::new(&values.array, &it.array)?;
                let list = FlatIter::new(&a)?;
                let (mut positions, mut from) = (Walk::new(&list.0), Walk::new(&values));
                let pairs = (0..list.0.size).map(|_| {
                    // SAFETY: the address of an element of dtype `intp`.
                    let i = unsafe { positions.next().cast::<isize>().read_unaligned() };
                    let i = it.check(i)?;
                    // The iterator stays where the last element was set.
                    it.index.set(i);
                    Ok((from.next(), it.ptr(i)))
                });
                // SAFETY: addresses of elements.
                unsafe { copy.run(pairs) }
            }
            Selection::Invalid => bail!(Index, "{INVALID_INDEX}"),
            Selection::Truth(_) | Selection::Element(_) => unreachable!("done above"),
        }
    }

    /// Position of the current element, which a truth value as an index selects. At the end
    /// there is none, but NumPy reads what lies behind the array.
    fn current(&self) -> Result<isize> {
        self.0.check(self.index())
    }

    /// The elements as an array with one dimension (`it.__array__()`): a view if they are
    /// contiguous, otherwise a read-only copy. Comparisons of iterators use it.
    pub fn to_array(&self) -> Result<NdArray> {
        let a = &self.0.array;
        let shape: Dims = smallvec![a.size()];
        if a.is_c_contiguous() {
            let strides = c_strides(&shape, a.itemsize());
            return a.view_layout(0, shape, strides);
        }
        let mut out = self.copy()?;
        out.set_flags(Some(false), None, None)?;
        Ok(out)
    }

    /// The elements as a new array with one dimension (`it.copy()`).
    pub fn copy(&self) -> Result<NdArray> {
        let a = &self.0.array;
        let shape = Dims::from_slice(a.shape());
        let strides = c_strides(&shape, a.itemsize());
        // SAFETY: the assignment writes every element.
        let out = unsafe { new_array(smallvec![a.size()], a.dtype())? };
        out.view_layout(0, shape, strides)?.assign(a)?;
        Ok(out)
    }

    /// The index that a list or another object that is no array stands for, given what
    /// `np.asarray` makes of it. This includes `True` in a tuple and NumPy's `bool` scalars, but
    /// not `True` alone. Flat iterators are stricter than arrays about truth values, but
    /// still take numbers and strings that can be converted to integers.
    pub fn index_from_list(list: NdArray) -> Result<Index> {
        let num = list.dtype().num();
        if num == TypeNum::Bool {
            bail!(
                Index,
                "boolean indices for iterators are not supported because \
                 of previous behavior that was confusing (valid boolean \
                 indices are expected to work in the future)"
            );
        }
        if num.is_integer() && list.size() != 0 {
            return Ok(Index::Array(list));
        }
        let converted = match list.astype(DType::INTP) {
            Ok(a) => a,
            Err(e) if e.kind() == crate::error::ErrorKind::Value => {
                bail!(Index, "{INVALID_INDEX}")
            }
            Err(e) => return Err(e),
        };
        if list.size() != 0 {
            warnings::warn(
                Category::Deprecation,
                "Invalid non-array indices for iterator objects are deprecated and will be \
                 removed in a future version. (Deprecated NumPy 2.4)",
            )?;
        }
        Ok(Index::Array(converted))
    }

    /// The iterator keeps track of its coordinates from now on, which shows at the end.
    pub(super) fn count_axes(&self) {
        self.0.contiguous.set(false);
    }
}

fn warn_truth() -> Result<()> {
    warnings::warn(
        Category::Deprecation,
        "Indexing flat iterators with a 0-dimensional boolean index is deprecated \
         and may be removed in a future version. (Deprecated NumPy 2.4)",
    )
}

impl Iterator for FlatIter {
    type Item = Result<Scalar>;
    fn next(&mut self) -> Option<Result<Scalar>> {
        self.next_value()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = (self.0.size - self.index()).max(0) as usize;
        (left, Some(left))
    }
}

impl std::fmt::Debug for FlatIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatIter")
            .field("base", &self.0.array)
            .field("index", &self.index())
            .finish()
    }
}
