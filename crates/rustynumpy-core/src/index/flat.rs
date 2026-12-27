//! Treating arrays of any shape as one-dimensional: `arr.flat` and its subscripts
//! (`PyArrayIterObject` and `PyArray_Broadcast` in `iterators.c`,
//! `array_flat_set` in `getset.c`).

use super::IndexKind;
use super::argument::{Argument, Layout, convert};
use super::boolean::Masked;
use super::copy::{CopyItem, Mover, with_mover};
use super::indices::{Axis, INTP, Line, Raise, copy_indexed};
use super::prepare::{Entry, Index, Indexed};
use super::subscript::Subscript;
use super::{MAXARGS, size_in_order};
use crate::alloc::Allocated;
use crate::dims::{Dims, c_strides, check_flat_ndim, normalize_index, python_tuple};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::overlap::arrays_overlap;
use crate::raw::{RawArray, broadcast_strides};
use crate::warn::{WarningKind, warn};

/// The common shape of several arrays, with the errors of `np.broadcast`.
/// [`FlatIter::broadcast`] iterates over one of them in this shape.
pub fn broadcast(arrays: &[&RawArray]) -> Result<Dims> {
    if arrays.len() > MAXARGS {
        return Err(Error::value(format!(
            "Need at least 0 and at most {MAXARGS} array objects."
        )));
    }
    for array in arrays {
        check_flat_ndim(array.ndim())?;
    }
    let ndim = arrays.iter().map(|array| array.ndim()).max().unwrap_or(0);
    let mut shape = Dims::from_elem(1, ndim);
    // The last array that decided about a length.
    let mut source = 0;
    for (axis, dim) in shape.iter_mut().enumerate() {
        for (i, array) in arrays.iter().enumerate() {
            let Some(axis) = (axis + array.ndim()).checked_sub(ndim) else {
                continue;
            };
            let len = array.shape[axis];
            if len == 1 || len == *dim {
                continue;
            }
            if *dim != 1 {
                return Err(Error::value(format!(
                    "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between \
                     arg {source} with shape {} and arg {i} with shape {}.",
                    python_tuple(&arrays[source].shape),
                    python_tuple(&array.shape)
                )));
            }
            *dim = len;
            source = i;
        }
    }
    if size_in_order(&shape).is_none() {
        return Err(Error::value("broadcast dimensions too large."));
    }
    Ok(shape)
}

/// An iterator over the addresses of an array's elements in C order. It stands at
/// a position, which NumPy shows as attributes of `arr.flat`.
#[derive(Clone, Debug)]
pub struct FlatIter {
    pub(super) array: RawArray,
    /// The shape that the array is iterated over in, and its strides then.
    pub(super) shape: Dims,
    pub(super) strides: Dims,
    /// Number of elements.
    size: isize,
    is_contiguous: bool,
    index: isize,
    coordinates: Dims,
    data: *mut u8,
}

impl FlatIter {
    /// Starts at the first element of `array`.
    pub fn new(array: &RawArray) -> Result<FlatIter> {
        check_flat_ndim(array.ndim())?;
        Ok(FlatIter {
            array: array.clone(),
            shape: array.shape.clone(),
            strides: array.strides.clone(),
            size: array.size() as isize,
            is_contiguous: array.is_c_contiguous(),
            index: 0,
            coordinates: Dims::from_elem(0, array.ndim()),
            data: array.data,
        })
    }

    /// Iterates over `array` as if it had been broadcast to `shape`
    /// (`PyArray_BroadcastToShape`).
    pub fn broadcast(array: &RawArray, shape: &[isize]) -> Result<FlatIter> {
        let strides = broadcast_strides(shape, &array.shape, &array.strides, "input array")
            .map_err(|_| Error::value("array is not broadcastable to correct shape"))?;
        let size =
            size_in_order(shape).ok_or_else(|| Error::value("broadcast dimensions too large."))?;
        Ok(FlatIter {
            shape: Dims::from_slice(shape),
            strides,
            size,
            is_contiguous: array.is_c_contiguous() && array.shape[..] == *shape,
            coordinates: Dims::from_elem(0, shape.len()),
            ..FlatIter::new(array)?
        })
    }

    /// Collapse one axis to the start of each line, as in PyArray_RemoveSmallest.
    /// Keep its stride so the caller can run the inner loop itself.
    pub fn remove_axis(&mut self, axis: usize) {
        self.is_contiguous = false;
        if self.size != 0 {
            self.size /= self.shape[axis];
        }
        self.shape[axis] = 1;
    }

    /// Number of elements in all (`len(iter)`).
    pub fn size(&self) -> isize {
        self.size
    }

    /// How many elements come before the current one.
    pub fn index(&self) -> isize {
        self.index
    }

    /// The effective shape, strides and C-contiguity after broadcasting.
    pub fn layout(&self) -> (&[isize], &[isize], bool) {
        (&self.shape, &self.strides, self.is_contiguous)
    }

    /// Raw iteration state for the legacy C iterator macros. Unlike the Python
    /// coordinates, these cover broadcast dimensions and can be stale when
    /// a contiguous iterator advances by item size alone.
    pub fn cursor(&self) -> (*mut u8, &[isize]) {
        (self.data, &self.coordinates)
    }

    /// Reflect an advance, reset or seek by a C client. Reconstruct the address
    /// from the saved layout, so a resize in between cannot substitute a new
    /// allocation for the one pinned by the iterator.
    pub fn sync_index(&mut self, index: isize) {
        if self.index == index {
            return;
        }
        self.reset();
        if index <= 0 || self.size == 0 {
            return;
        }
        let i = index.min(self.size - 1);
        self.move_to(i);
        if self.shape.len() == 1 {
            self.coordinates[0] = i;
        }
        if index >= self.size {
            self.advance();
        }
    }

    /// The indices of the current element along the axes of the array. NumPy does
    /// not always keep track of them after the end, or after seeking in a 1-d
    /// array with gaps. If the array is broadcast, these are those along the first
    /// axes.
    pub fn coordinates(&self) -> Dims {
        if !self.is_contiguous {
            return Dims::from_slice(&self.coordinates[..self.array.ndim()]);
        }
        self.position()
    }

    /// The indices of the current element along the axes of the shape that is
    /// iterated over. At the end the first one is as large as that axis is long.
    pub(super) fn position(&self) -> Dims {
        let mut rest = self.index;
        let mut factor = self.size();
        let shape = self.shape.iter();
        shape
            .map(|&len| {
                if factor == 0 {
                    return 0;
                }
                factor /= len;
                let coordinate = rest / factor;
                rest %= factor;
                coordinate
            })
            .collect()
    }

    /// Goes back to the first element.
    pub fn reset(&mut self) {
        self.index = 0;
        self.data = self.array.data;
        self.coordinates.fill(0);
    }

    /// Goes to the next element.
    #[inline]
    pub fn advance(&mut self) {
        self.index += 1;
        let ndim = self.shape.len();
        if ndim == 1 {
            self.coordinates[0] += 1;
            self.data = self.data.wrapping_offset(self.strides[0]);
        } else if self.is_contiguous {
            self.data = self.data.wrapping_add(self.array.itemsize());
        } else {
            for axis in (0..ndim).rev() {
                let (last, stride) = (self.shape[axis] - 1, self.strides[axis]);
                let is_past_end = axis == 0 && ndim == 2;
                if self.coordinates[axis] < last || is_past_end {
                    self.coordinates[axis] += 1;
                    self.data = self.data.wrapping_offset(stride);
                    break;
                }
                self.coordinates[axis] = 0;
                self.data = self.data.wrapping_offset(-stride.wrapping_mul(last));
            }
        }
    }

    /// Goes to the element at `index`, counted from the end if it is negative
    /// (`PyArray_ITER_GOTO1D`).
    pub fn seek(&mut self, index: isize) -> Result<()> {
        self.move_to(normalize_index(index, self.size(), None)?);
        Ok(())
    }

    /// Goes to an element that exists.
    fn move_to(&mut self, index: isize) {
        self.index = index;
        self.data = self.item(index);
        if self.line().is_none() {
            let mut rest = index;
            for (coordinate, &len) in self.coordinates.iter_mut().zip(&self.shape).rev() {
                (*coordinate, rest) = (rest % len, rest / len);
            }
        }
    }

    /// The distance between elements if it is always the same.
    #[inline]
    fn line(&self) -> Option<isize> {
        if self.is_contiguous {
            Some(self.array.itemsize() as isize)
        } else if let [stride] = self.strides[..] {
            Some(stride)
        } else {
            None
        }
    }

    /// The address of an element that exists.
    #[inline]
    fn item(&self, index: isize) -> *mut u8 {
        if let Some(stride) = self.line() {
            return self.array.data.wrapping_offset(index * stride);
        }
        let mut data = self.array.data;
        let mut rest = index;
        for (&len, &stride) in self.shape.iter().zip(&self.strides).rev() {
            data = data.wrapping_offset(rest % len * stride);
            rest /= len;
        }
        data
    }

    /// Calls `f` with the address, stride and number of elements of one run after
    /// the other, which together make up the slice.
    fn for_each_run(
        &self,
        slice: (isize, isize, isize),
        mut f: impl FnMut(*mut u8, isize, usize) -> Result<()>,
    ) -> Result<()> {
        let (mut index, mut count, step) = slice;
        if count == 0 {
            return Ok(());
        }
        if let Some(stride) = self.line() {
            return f(self.item(index), step.wrapping_mul(stride), count as usize);
        }
        let axis = self.shape.len() - 1;
        let (len, stride) = (self.shape[axis], self.strides[axis]);
        while count > 0 {
            // As far as the innermost axis reaches.
            let position = index % len;
            let more = if step > 0 {
                (len - 1 - position) / step
            } else {
                position / -step
            };
            let run = count.min(more + 1);
            f(self.item(index), step.wrapping_mul(stride), run as usize)?;
            index = index.wrapping_add(run.wrapping_mul(step));
            count -= run;
        }
        Ok(())
    }

    /// The array in one dimension: a view if that is possible, or else a copy,
    /// which NumPy marks as read-only (`iter.__array__()`). It does not matter
    /// whether the iterator broadcasts the array.
    ///
    /// # Safety
    /// The array must be readable. Copying arrays that hold objects requires the
    /// host's interpreter lock.
    pub unsafe fn to_array(&self) -> Result<Subscript> {
        let array = &self.array;
        if array.is_c_contiguous() {
            return Ok(Subscript::View(RawArray::new(
                array.data,
                &[array.size() as isize],
                &[array.itemsize() as isize],
                array.dtype.clone(),
                array.is_writeable(),
            )));
        }
        let iter = FlatIter::new(array)?;
        // SAFETY: forwarded.
        Ok(Subscript::New(unsafe {
            iter.read_slice((0, iter.size(), 1))?
        }))
    }

    /// The address of the current element, or an error at the end.
    pub fn current(&self) -> Result<*mut u8> {
        normalize_index(self.index, self.size(), None)?;
        Ok(self.data)
    }

    /// `iter[index]`, which is a new array unless it is a single element. The
    /// iterator goes back to the start.
    ///
    /// # Safety
    /// The iterated array and the index arrays must be readable. Arrays holding
    /// objects require the host's interpreter lock.
    pub unsafe fn get(&mut self, index: Index) -> Result<Subscript> {
        let entry = FlatEntry::new(&index)?;
        if let FlatEntry::Current(selected) = entry {
            return Ok(if selected {
                Subscript::Element(self.current()?)
            } else {
                Subscript::New(Allocated::uninit(
                    &[0],
                    self.array.dtype.of_new_array(),
                    Order::C,
                )?)
            });
        }
        self.reset();
        let dtype = &self.array.dtype;
        // SAFETY: forwarded.
        Ok(Subscript::New(unsafe {
            match entry {
                FlatEntry::Current(_) => unreachable!("handled above"),
                FlatEntry::Unsupported => return Err(FlatEntry::unsupported()),
                FlatEntry::Item(i) => {
                    let i = normalize_index(i, self.size(), None)?;
                    return Ok(Subscript::Element(self.item(i)));
                }
                FlatEntry::All => self.read_slice((0, self.size(), 1))?,
                FlatEntry::Slice => self.read_slice(self.evaluate_slice(&index)?)?,
                FlatEntry::Mask => {
                    let mask = &index.arrays[0];
                    let mask_strides = c_strides(&self.shape, mask.strides[0]);
                    let in_shape = |array: &RawArray, strides: &[isize]| {
                        RawArray::new(array.data, &self.shape, strides, array.dtype.clone(), false)
                    };
                    let array = in_shape(&self.array, &self.strides);
                    Masked::new(&array, &in_shape(mask, &mask_strides)).get()?
                }
                FlatEntry::Indices => {
                    let indices = &index.arrays[0];
                    let out = Allocated::uninit(&indices.shape, dtype.of_new_array(), Order::C)?;
                    check_flat_ndim(indices.ndim())?;
                    let indices =
                        convert(&**indices, &DType::intp(), Casting::Unsafe, Layout::CArray)?;
                    let mover = Mover::new(dtype, &out.dtype, self.array.is_aligned(), true)?;
                    with_mover!(&mover, item => self.gather(item, &indices, &out)?);
                    out
                }
            }
        }))
    }

    /// Evaluates the slice that is the first entry of the index.
    fn evaluate_slice(&self, index: &Index) -> Result<(isize, isize, isize)> {
        match &index.entries[0] {
            Entry::Slice(slice) => slice.evaluate(self.size()),
            _ => unreachable!("the index is a slice"),
        }
    }

    /// # Safety
    /// The iterated array must be readable.
    unsafe fn read_slice(&self, slice: (isize, isize, isize)) -> Result<Allocated> {
        let dtype = &self.array.dtype;
        let out = Allocated::uninit(&[slice.1], dtype.of_new_array(), Order::C)?;
        let itemsize = out.itemsize();
        let mover = Mover::new(dtype, &out.dtype, self.array.is_aligned(), true)?;
        let mut to = out.data;
        with_mover!(&mover, item => self.for_each_run(slice, |from, stride, count| {
            // SAFETY: the slices select existing elements, and there is room for
            // each of them.
            unsafe { item.run(from, stride, to, itemsize as isize, count)? };
            to = to.wrapping_add(count * itemsize);
            Ok(())
        })?);
        Ok(out)
    }

    /// Copies the elements at `indices` to `out`, both contiguous.
    ///
    /// # Safety
    /// The iterated array and the indices must be readable, `out` have room for
    /// the elements.
    unsafe fn gather<I: CopyItem>(
        &self,
        item: &I,
        indices: &RawArray,
        out: &RawArray,
    ) -> Result<()> {
        let itemsize = out.itemsize() as isize;
        let count = indices.size();
        let indices = Line {
            data: indices.data,
            stride: INTP,
        };
        let to = Line {
            data: out.data,
            stride: itemsize,
        };
        // SAFETY: the positions are those of existing elements.
        unsafe {
            if let Some(stride) = self.line() {
                let data = self.array.data;
                let axis = Axis {
                    items: Line { data, stride },
                    len: self.size(),
                    number: None,
                };
                return copy_indexed::<_, false>(
                    Raise,
                    indices,
                    count,
                    axis,
                    to,
                    I::SIZE,
                    |from, to| item.copy(from, to),
                );
            }
            for i in 0..count as isize {
                let index = indices.data.cast::<isize>().offset(i).read();
                let position = normalize_index(index, self.size(), None)?;
                item.copy(self.item(position), to.data.offset(i * itemsize))?;
            }
        }
        Ok(())
    }

    /// Prepares `iter[index] = value`. `is_tuple` tells whether the index was a
    /// tuple. The iterator goes back to the start.
    ///
    /// NumPy makes sure that the array can be changed before it looks at the
    /// index: "underlying array is read-only".
    pub fn select(&mut self, index: Index, is_tuple: bool) -> Result<FlatSelection<'_>> {
        let entry = FlatEntry::new(&index)?;
        if let FlatEntry::Current(selected) = entry {
            return Ok(if selected {
                FlatSelection::Current(self.current()?)
            } else {
                FlatSelection::Nothing
            });
        }
        if matches!(entry, FlatEntry::All) && is_tuple {
            return Err(Error::index(
                "Assigning to a flat iterator with a 0-D index is not supported",
            ));
        }
        self.reset();
        if let FlatEntry::Item(i) = entry {
            let index = normalize_index(i, self.size(), None)?;
            let item = self.item(index);
            return Ok(FlatSelection::Element { index, item });
        }
        Ok(FlatSelection::Several(FlatElements {
            iter: self,
            entry,
            index,
        }))
    }
}

impl Iterator for FlatIter {
    type Item = *mut u8;

    fn next(&mut self) -> Option<*mut u8> {
        if self.index >= self.size() {
            return None;
        }
        let item = self.data;
        self.advance();
        Some(item)
    }
}

/// What the subscripts of flat iterators understand. Of an index that starts with
/// a single boolean, or with an index array followed by single booleans, they only
/// look at the first entry.
#[derive(Clone, Copy)]
enum FlatEntry {
    All,
    /// A single boolean: the current element or nothing.
    Current(bool),
    Item(isize),
    Slice,
    Mask,
    Indices,
    /// Any other combination. This is an error, but not the first that NumPy
    /// looks for.
    Unsupported,
}

impl FlatEntry {
    fn new(index: &Index) -> Result<FlatEntry> {
        let first = index.entries.first();
        if let Some(Entry::Bool { count, .. }) = first {
            warn(
                WarningKind::Deprecation,
                "Indexing flat iterators with a 0-dimensional boolean index is deprecated and may be removed \
                 in a future version. (Deprecated NumPy 2.4)",
            )?;
            return Ok(FlatEntry::Current(*count != 0));
        }
        Ok(match (index.kind, first) {
            (_, Some(Entry::NewAxis)) => return Err(FlatEntry::unsupported()),
            (IndexKind::ELLIPSIS, _) => FlatEntry::All,
            (IndexKind::INTEGER, Some(Entry::Integer(i))) => FlatEntry::Item(*i),
            (IndexKind::SLICE, _) => FlatEntry::Slice,
            (IndexKind::BOOL, _) => FlatEntry::Mask,
            (IndexKind::FANCY, _) => FlatEntry::Indices,
            _ => FlatEntry::Unsupported,
        })
    }

    fn unsupported() -> Error {
        Indexed::FlatIter.invalid_index(false)
    }
}

/// What `iter[index] = value` changes, from [`FlatIter::select`].
#[expect(
    clippy::large_enum_variant,
    reason = "there is one for each assignment, on the stack"
)]
pub enum FlatSelection<'a> {
    Nothing,
    /// The element at the iterator's position. NumPy assigns to it with the rules
    /// for scalars (`PyArray_Pack`).
    Current(*mut u8),
    /// A single element and its index. NumPy goes there, assigns to it like to
    /// `Current`, but replaces any error by [`flat_item_error`], and goes back to the
    /// start.
    Element {
        index: isize,
        item: *mut u8,
    },
    Several(FlatElements<'a>),
}

/// The error for a value that a single element cannot be set to.
pub fn flat_item_error() -> Error {
    Error::value("Error setting single item of array.")
}

/// Several elements that a flat iterator goes through.
pub struct FlatElements<'a> {
    iter: &'a mut FlatIter,
    entry: FlatEntry,
    index: Index,
}

impl FlatElements<'_> {
    /// Assigns the values one after the other, starting again with the first when
    /// there are none left. Without any this does nothing.
    ///
    /// Index arrays are checked while values are written, so that those before a
    /// bad index have an effect.
    ///
    /// # Safety
    /// The iterated array must be writable, the value and the index arrays
    /// readable. Arrays holding objects require the host's interpreter lock.
    pub unsafe fn set(mut self, value: impl Argument) -> Result<()> {
        // SAFETY: forwarded.
        unsafe {
            let dtype = &self.iter.array.dtype;
            let value = value.into_array(dtype, Casting::Unsafe)?;
            let value = convert(value, dtype, Casting::Unsafe, Layout::Any)?;
            check_flat_ndim(value.ndim())?;
            if value.size() == 0 {
                return Ok(());
            }
            let slice = match self.entry {
                FlatEntry::Slice => self.iter.evaluate_slice(&self.index)?,
                _ => (0, self.iter.size(), 1),
            };
            let mover = self.iter.mover(&value.dtype, &value)?;
            match self.entry {
                FlatEntry::Indices => self.scatter(&mover, &value),
                FlatEntry::Mask => self.write_masked(&mover, &value),
                FlatEntry::Slice | FlatEntry::All => self.iter.write_slice(slice, &mover, &value),
                _ => Err(FlatEntry::unsupported()),
            }
        }
    }

    /// # Safety
    /// As for [`set`](Self::set); the mover is one from the value to the array, and the
    /// value not empty.
    unsafe fn scatter(&mut self, mover: &Mover, value: &RawArray) -> Result<()> {
        // SAFETY: forwarded.
        let indices = unsafe {
            convert(
                &*self.index.arrays[0],
                &DType::intp(),
                Casting::Unsafe,
                Layout::Any,
            )?
        };
        let iter = &mut *self.iter;
        let mut values = Values::new(value)?;
        let mut last = None;
        let mut write = || {
            with_mover!(mover, item => for index in FlatIter::new(&indices)? {
                // SAFETY: forwarded. The index may be an element that has just
                // been written.
                unsafe {
                    let index = index.cast::<isize>().read_unaligned();
                    let index = normalize_index(index, iter.size(), None)?;
                    last = Some(index);
                    item.copy(values.item(), iter.item(index))?;
                }
                values.advance();
            });
            Ok(())
        };
        let result = write();
        // Unlike the others this leaves the iterator where it was last used.
        if let Some(index) = last {
            iter.move_to(index);
        }
        result
    }

    /// # Safety
    /// As for [`scatter`](Self::scatter).
    unsafe fn write_masked(&self, mover: &Mover, value: &RawArray) -> Result<()> {
        let mask = &self.index.arrays[0];
        let mut values = Values::new(value)?;
        let mut from = mask.data as *const u8;
        let step = mask.strides[0];
        with_mover!(mover, item => self.iter.for_each_run((0, self.iter.size(), 1), |to, stride, count| {
            for i in 0..count as isize {
                // SAFETY: within the mask, which has as many elements as the array.
                unsafe {
                    if *from.offset(i * step) != 0 {
                        item.copy(values.item(), to.offset(i * stride))?;
                        values.advance();
                    }
                }
            }
            from = from.wrapping_offset(count as isize * step);
            Ok(())
        }))
    }
}

impl FlatIter {
    /// How elements of `value` get into the array if they are read as `dtype`.
    fn mover(&self, dtype: &DType, value: &RawArray) -> Result<Mover> {
        let aligned = self.array.is_aligned() && value.is_aligned();
        Mover::new(dtype, &self.array.dtype, aligned, false)
    }

    /// # Safety
    /// The slice must be writable, and the value readable and not empty. The mover is
    /// one from the value to the array.
    unsafe fn write_slice(
        &self,
        slice: (isize, isize, isize),
        mover: &Mover,
        value: &RawArray,
    ) -> Result<()> {
        let mut values = Values::new(value)?;
        // One by one, values can be overwritten before they are used.
        let in_runs = !arrays_overlap(&self.array, value);
        with_mover!(mover, item => self.for_each_run(slice, |mut to, stride, mut count| {
            // SAFETY: forwarded.
            unsafe {
                while in_runs && count > 0 && let Some((from, from_stride, left)) = values.run() {
                    let run = count.min(left);
                    item.run(from, from_stride, to, stride, run)?;
                    values.skip(run);
                    to = to.wrapping_offset(run as isize * stride);
                    count -= run;
                }
                for i in 0..count as isize {
                    item.copy(values.item(), to.offset(i * stride))?;
                    values.advance();
                }
            }
            Ok(())
        }))
    }
}

/// Goes through the elements of an array again and again.
struct Values(FlatIter);

impl Values {
    /// `array` must have at least one element.
    fn new(array: &RawArray) -> Result<Values> {
        FlatIter::new(array).map(Values)
    }

    #[inline]
    fn item(&self) -> *const u8 {
        self.0.data
    }

    #[inline]
    fn advance(&mut self) {
        self.0.advance();
        if self.0.index == self.0.size() {
            self.0.reset();
        }
    }

    /// If elements are at regular distances: the current one, the distance, and
    /// how many there are before starting again. A single element never ends.
    fn run(&self) -> Option<(*const u8, isize, usize)> {
        let size = self.0.size();
        if size == 1 {
            return Some((self.0.data, 0, usize::MAX));
        }
        let stride = self.0.line()?;
        Some((self.0.data, stride, (size - self.0.index) as usize))
    }

    /// Goes on by at most as many elements as the current [`run`](Self::run) has.
    fn skip(&mut self, count: usize) {
        if self.0.size() == 1 {
            return;
        }
        match self.0.index + count as isize {
            index if index == self.0.size() => self.0.reset(),
            index => self.0.move_to(index),
        }
    }
}

/// `array.flat = value`, which assigns the values one after the other in C order,
/// starting again with the first when there are none left.
///
/// # Safety
/// The array must be writable unless it says that it is not, and `value` be
/// readable. Arrays holding objects require the host's interpreter lock.
pub unsafe fn set_flat(array: &RawArray, value: impl Argument) -> Result<()> {
    if !array.is_writeable() {
        return Err(Error::value("array is read-only"));
    }
    let value = value.into_array(&array.dtype, Casting::Unsafe)?;
    // SAFETY: forwarded.
    unsafe {
        // This decides whether values that overlap with the array are copied.
        let layout = if array.is_f_contiguous() {
            Layout::Fortran
        } else {
            Layout::Any
        };
        let value = convert(value, &array.dtype, Casting::Unsafe, layout)?;
        check_flat_ndim(value.ndim())?;
        let iter = FlatIter::new(array)?;
        if value.size() == 0 {
            return Ok(());
        }
        // Values for datetimes without a unit may have one. Unlike `iter[...] = value`, which
        // refuses them, NumPy ignores the unit here.
        let read_as = match array.dtype.datetime_meta() {
            Some(meta) => value.dtype.with_datetime_meta(meta),
            None => value.dtype.clone(),
        };
        let mover = iter.mover(&read_as, &value)?;
        iter.write_slice((0, iter.size(), 1), &mover, &value)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::super::{IndexBuilder, IndexItem};
    use super::*;
    use crate::error::ErrorKind;
    use IndexItem::{Bool, Converted, Ellipsis, Integer, NewAxis};

    /// `np.arange(12).reshape(3, 4)[:, ::2]`, which has gaps between its elements,
    /// and an iterator over it that is at the fourth one.
    struct Fixture {
        array: RawArray,
        iter: FlatIter,
        _memory: Allocated,
    }

    impl Fixture {
        fn new() -> Fixture {
            let memory = arange(&[3, 4]);
            let dtype = memory.dtype.clone();
            let array = RawArray::new(memory.data, &[3, 2], &[32, 16], dtype, true);
            let mut iter = FlatIter::new(&array).unwrap();
            for _ in 0..3 {
                iter.next().unwrap();
            }
            assert_eq!(iter.coordinates()[..], [1, 1]);
            Fixture {
                array,
                iter,
                _memory: memory,
            }
        }

        fn index(&self, items: Vec<IndexItem>) -> Result<Index> {
            let shape = [self.iter.size()];
            let mut builder = IndexBuilder::with_target(items.len(), Indexed::FlatIter)?;
            for item in items {
                // SAFETY: valid arrays.
                unsafe { builder.push(item, &shape)? };
            }
            builder.finish(&shape)
        }

        fn get(&mut self, items: Vec<IndexItem>) -> Result<Subscript> {
            let index = self.index(items)?;
            // SAFETY: valid arrays.
            unsafe { self.iter.get(index) }
        }

        /// Assigns to several elements.
        fn set(&mut self, items: Vec<IndexItem>, value: &RawArray) -> Result<()> {
            let index = self.index(items)?;
            match self.iter.select(index, false)? {
                // SAFETY: valid arrays.
                FlatSelection::Several(elements) => unsafe { elements.set(value) },
                _ => panic!("not several elements"),
            }
        }
    }

    /// Checks what `iter[items]` returns. This always goes back to the start.
    #[track_caller]
    fn check_get(items: Vec<IndexItem>, shape: &[isize], strides: &[isize], expected: &[i64]) {
        let mut fixture = Fixture::new();
        let Subscript::New(result) = fixture.get(items).unwrap() else {
            panic!("not a new array");
        };
        assert_array(&result, shape, strides, expected.iter().copied());
        assert_eq!(fixture.iter.index(), 0);
        assert_eq!(fixture.iter.coordinates()[..], [0, 0]);
    }

    #[test]
    fn subscripts_are_copies() {
        check_get(vec![all()], &[6], &[8], &[0, 2, 4, 6, 8, 10]);
        check_get(vec![Ellipsis], &[6], &[8], &[0, 2, 4, 6, 8, 10]);
        check_get(vec![], &[6], &[8], &[0, 2, 4, 6, 8, 10]);
        check_get(vec![slice(1, None, 2)], &[3], &[8], &[2, 6, 10]);
        check_get(
            vec![slice(None, None, -1)],
            &[6],
            &[8],
            &[10, 8, 6, 4, 2, 0],
        );
        check_get(vec![slice(5, 0, -2)], &[3], &[8], &[10, 6, 2]);
        check_get(vec![slice(10, None, None)], &[0], &[0], &[]);
        let index = array(&[0isize, -1, 3, 2], &[2, 2]);
        check_get(vec![index], &[2, 2], &[16, 8], &[0, 10, 6, 4]);
        let mask = array(&[true, false, false, true, true, false], &[6]);
        check_get(vec![mask], &[3], &[8], &[0, 6, 8]);
        let empty_list = Converted(view::<f64>(&[], &[0]));
        check_get(vec![empty_list], &[0], &[0], &[]);
        let floats = Converted(view(&[1.5, 3.0], &[2]));
        check_get(vec![floats], &[2], &[8], &[2, 6]);
    }

    #[test]
    fn single_elements() {
        for (i, expected) in [(4, 8), (-1, 10)] {
            let mut fixture = Fixture::new();
            let Subscript::Element(item) = fixture.get(vec![Integer(i)]).unwrap() else {
                panic!();
            };
            assert_eq!(item, fixture.array.data.wrapping_add(expected * 8));
            assert_eq!(fixture.iter.index(), 0);
        }
        // iter[True] is the current element, and iter[False] nothing.
        let mut fixture = Fixture::new();
        let Subscript::Element(item) = fixture.get(vec![Bool(true)]).unwrap() else {
            panic!();
        };
        assert_eq!(item, fixture.array.data.wrapping_add(6 * 8));
        let Subscript::New(nothing) = fixture.get(vec![Bool(false)]).unwrap() else {
            panic!();
        };
        assert_eq!(nothing.shape[..], [0]);
        assert_eq!(fixture.iter.index(), 3);
        fixture.iter.by_ref().for_each(drop);
        // NumPy reads what follows the array.
        assert_eq!(
            message(fixture.get(vec![Bool(true)])).1,
            "index 6 is out of bounds for size 6"
        );
    }

    /// Some errors leave the iterator where it was, others send it back.
    #[test]
    fn errors_of_subscripts() {
        const INVALID: &str = "only integers, slices (`:`), ellipsis (`...`) and integer or boolean arrays are \
                               valid indices";
        const NO_BOOLEANS: &str = "boolean indices for iterators are not supported because of previous \
                                   behavior that was confusing (valid boolean indices are expected to work in \
                                   the future)";
        let check = |items: Vec<IndexItem>, expected: &str, position: isize| {
            let mut fixture = Fixture::new();
            let found = message(fixture.get(items));
            assert_eq!(found, (ErrorKind::Index, expected.into()));
            assert_eq!(fixture.iter.index(), position);
        };
        check(vec![Integer(6)], "index 6 is out of bounds for size 6", 0);
        check(vec![Integer(-7)], "index -7 is out of bounds for size 6", 0);
        check(
            vec![array(&[0isize, 6], &[2])],
            "index 6 is out of bounds for size 6",
            0,
        );
        check(
            vec![array(&[1.5], &[1])],
            "arrays used as indices must be of integer (or boolean) type",
            3,
        );
        check(vec![NewAxis], INVALID, 3);
        check(vec![all(), Bool(true)], INVALID, 0);
        check(
            vec![Integer(1), Integer(2)],
            "too many indices for flat iterator: flat iterator is 1-dimensional, but 2 were indexed",
            3,
        );
        check(
            vec![array(&[true, false], &[2])],
            "boolean index did not match indexed flat iterator along axis 0; size of axis is 6 but size of \
             corresponding boolean axis is 2",
            3,
        );
        let list = Converted(view(&[true], &[1]));
        check(vec![list], NO_BOOLEANS, 3);
        // Text that is not a number
        let text = b"x";
        let dtype = "S1".parse().unwrap();
        let text = RawArray::contiguous(text.as_ptr().cast_mut(), &[1], dtype, false);
        check(vec![Converted(text)], INVALID, 3);
    }

    /// Checks the elements after `iter[items] = value` and where the iterator is.
    #[track_caller]
    fn check_set(items: Vec<IndexItem>, value: &RawArray, expected: [i64; 6], position: isize) {
        let mut fixture = Fixture::new();
        fixture.set(items, value).unwrap();
        assert_eq!(values::<i64>(&fixture.array), expected);
        assert_eq!(fixture.iter.index(), position);
    }

    #[test]
    fn values_are_used_again_and_again() {
        let new = view(&[7i64, 8, 9, 10], &[4]);
        check_set(vec![all()], &new, [7, 8, 9, 10, 7, 8], 0);
        check_set(vec![Ellipsis], &view(&[5i8], &[]), [5; 6], 0);
        let two = view(&[7.9, 8.9], &[2, 1]);
        check_set(vec![slice(1, None, 2)], &two, [0, 7, 4, 8, 8, 7], 0);
        let three = view(&[7i64, 8, 9], &[3]);
        both_ways(&three, |three| {
            check_set(vec![slice(None, None, -1)], three, [9, 8, 7, 9, 8, 7], 0);
        });
        let mask = array(&[true, false, true, true, false, true], &[6]);
        check_set(vec![mask], &two, [7, 2, 8, 7, 8, 8], 0);
        // Index arrays leave the iterator at the last index.
        let index = array(&[5isize, 0, -2], &[3]);
        check_set(vec![index], &two, [8, 2, 4, 6, 7, 7], 4);
        // Without values nothing happens, whatever the index.
        let none = view::<f64>(&[], &[0]);
        let unchanged = [0, 2, 4, 6, 8, 10];
        check_set(vec![array(&[7isize], &[1])], &none, unchanged, 0);
        check_set(vec![all(), Bool(true)], &none, unchanged, 0);
    }

    #[test]
    fn values_before_a_bad_index_are_written() {
        let mut fixture = Fixture::new();
        let index = array(&[1isize, 6, 2], &[3]);
        assert_eq!(
            message(fixture.set(vec![index], &view(&[7i64, 8, 9], &[3]))).1,
            "index 6 is out of bounds for size 6"
        );
        assert_eq!(values::<i64>(&fixture.array), [0, 7, 4, 6, 8, 10]);
        assert_eq!(fixture.iter.index(), 1);
        assert_eq!(fixture.iter.coordinates()[..], [0, 1]);
    }

    #[test]
    fn what_can_be_assigned_to() {
        let mut fixture = Fixture::new();
        let address = fixture.array.data;
        let mut select = |items, is_tuple| {
            let index = fixture.index(items)?;
            let selection = fixture.iter.select(index, is_tuple)?;
            Ok(match selection {
                FlatSelection::Nothing => None,
                FlatSelection::Current(item) => Some((item, true)),
                FlatSelection::Element { item, .. } => Some((item, false)),
                FlatSelection::Several(_) => Some((std::ptr::null_mut(), false)),
            })
        };
        let item = address.wrapping_add(6 * 8);
        assert_eq!(select(vec![Bool(true)], false).unwrap(), Some((item, true)));
        assert_eq!(select(vec![Bool(false)], false).unwrap(), None);
        for index in [vec![], vec![Ellipsis]] {
            assert_eq!(
                message(select(index, true)).1,
                "Assigning to a flat iterator with a 0-D index is not supported"
            );
        }
        let item = address.wrapping_add(4 * 8);
        assert_eq!(
            select(vec![Integer(2)], false).unwrap(),
            Some((item, false))
        );
        assert_eq!(
            message(select(vec![Integer(6)], false)).1,
            "index 6 is out of bounds for size 6"
        );
    }

    #[test]
    fn iteration_keeps_track_of_the_position() {
        let mut iter = Fixture::new().iter;
        iter.reset();
        let mut seen = vec![];
        while iter.next().is_some() {
            seen.push((iter.index(), iter.coordinates().to_vec()));
        }
        let coordinates = [[0, 1], [1, 0], [1, 1], [2, 0], [2, 1], [3, 0]];
        let expected = (1..).zip(coordinates.map(Vec::from));
        assert_eq!(seen, expected.collect::<Vec<_>>());
        // np.arange(8).reshape(2, 2, 2).T
        let memory = arange(&[2, 2, 2]);
        let mut iter = FlatIter::new(&memory.transpose(&[2, 1, 0])).unwrap();
        // SAFETY: valid elements.
        let found = iter.by_ref().map(|item| unsafe { *item.cast::<i64>() });
        assert_eq!(found.collect::<Vec<_>>(), [0, 4, 2, 6, 1, 5, 3, 7]);
        assert_eq!(iter.coordinates()[..], [0, 0, 0]);
        let mut iter = FlatIter::new(&memory).unwrap();
        iter.nth(4);
        assert_eq!(iter.coordinates()[..], [1, 0, 1]);
    }

    #[test]
    fn iterators_as_arrays() {
        let fixture = Fixture::new();
        // SAFETY: valid arrays.
        unsafe {
            let Subscript::New(copy) = fixture.iter.to_array().unwrap() else {
                panic!();
            };
            assert_array(&copy, &[6], &[8], [0, 2, 4, 6, 8, 10]);
            let array = arange(&[2, 3]);
            let iter = FlatIter::new(&array).unwrap();
            let Subscript::View(view) = iter.to_array().unwrap() else {
                panic!();
            };
            assert_array(&view, &[6], &[8], 0..6);
            assert_eq!(view.data, array.data);
        }
    }

    #[test]
    fn assignment_to_all_elements() {
        // SAFETY: valid arrays.
        let set = |array: &RawArray, value: &RawArray| unsafe { set_flat(array, value) };
        both_ways(&zeros(&[2, 3]), |array| {
            set(array, &view(&[1.5, 2.5, 3.5, 4.5], &[4])).unwrap();
            assert_eq!(values::<i64>(array), [1, 2, 3, 4, 1, 2]);
        });
        // a = np.arange(6); a.flat = a[::-1] works because the value is copied.
        let a = arange(&[6]);
        let last = a.data.wrapping_add(40);
        let reversed = RawArray::new(last, &[6], &[-8], a.dtype.clone(), true);
        set(&a, &reversed).unwrap();
        assert_eq!(values::<i64>(&a), [5, 4, 3, 2, 1, 0]);
        assert_eq!(
            message(set(&read_only(&a), &reversed)).1,
            "array is read-only"
        );
    }

    #[test]
    fn broadcasting() {
        let zeros = |shape: &[isize]| {
            view::<u8>(&[0; 4][..shape.iter().product::<isize>() as usize], shape)
        };
        let (row, column) = (arange(&[3]), arange(&[2, 1]));
        let shape = broadcast(&[&row, &column]).unwrap();
        assert_eq!(shape[..], [2, 3]);
        // SAFETY: valid elements.
        let elements = |array| {
            let iter = FlatIter::broadcast(array, &shape).unwrap();
            iter.map(|item| unsafe { *item.cast::<i64>() })
                .collect::<Vec<_>>()
        };
        assert_eq!(elements(&row), [0, 1, 2, 0, 1, 2]);
        assert_eq!(elements(&column), [0, 0, 0, 1, 1, 1]);
        assert_eq!(broadcast(&[]).unwrap().len(), 0);
        assert_eq!(
            message(broadcast(&[
                &zeros(&[2, 1]),
                &zeros(&[3]),
                &zeros(&[3, 1]),
                &zeros(&[4])
            ]))
            .1,
            "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with \
             shape (2, 1) and arg 2 with shape (3, 1)."
        );
        let long =
            |shape: &[isize]| RawArray::new(row.data, shape, &[0, 0], row.dtype.clone(), false);
        assert_eq!(
            message(broadcast(&[&long(&[1 << 40, 1]), &long(&[1, 1 << 40])])).1,
            "broadcast dimensions too large."
        );
        assert_eq!(
            message(broadcast(&[&zeros(&[1; 33])])),
            (
                ErrorKind::Runtime,
                "this function only supports up to 32 dimensions but the array has 33.".into()
            )
        );
        assert_eq!(
            message(broadcast(&vec![&*row; 65])).1,
            "Need at least 0 and at most 64 array objects."
        );
        assert_eq!(
            message(FlatIter::broadcast(&row, &[2, 2])).1,
            "array is not broadcastable to correct shape"
        );
    }
}
