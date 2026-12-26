//! Making sense of an index before looking at the array's memory
//! (`prepare_index_noarray` in `mapping.c`).

use super::IndexKind;
use super::argument::Input;
use super::nonzero::nonzero_arrays;
use super::view::slice_indices;
use crate::alloc::Allocated;
use crate::dims::{MAXDIMS, normalize_index};
use crate::dtype::DType;
use crate::error::{Error, ErrorKind, Result};
use crate::flags::Order;
use crate::raw::RawArray;
use crate::transfer::{cast_element, to_new};
use crate::warn::{WarningKind, warn};
use smallvec::SmallVec;
use std::fmt::Debug;

/// One entry of an index, as parsed by the host language.
///
/// The arrays must stay readable for as long as the item, and the [`Index`]
/// built from it, is used.
#[derive(Debug)]
pub enum IndexItem {
    /// An integer, negative to count from the end.
    Integer(isize),
    /// `start:stop:step` with `None` for what was left out. Bounds that do not
    /// fit are clamped by the host, as Python does.
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    },
    /// A slice whose bounds the host has yet to convert. NumPy does so only when it
    /// evaluates the slice, after other mistakes in the index have been reported.
    LateSlice(Box<dyn LateSlice>),
    /// `...`
    Ellipsis,
    /// `None`
    NewAxis,
    /// `True` or `False`. For a flat iterator this must be all there is, not even
    /// in a tuple; other single booleans are [`Converted`](Self::Converted).
    Bool(bool),
    /// An array, which must hold integers or booleans. An integer array without
    /// dimensions acts like an integer, but the result does not share memory
    /// with the indexed array.
    Array(RawArray),
    /// An array made from some other object, such as a list. Empty ones may have
    /// any dtype. Flat iterators accept whatever can be cast to integers. If the
    /// cast ends in an exception of the host's that counts as a `ValueError`, the
    /// host has to replace it with [`Indexed::invalid_index`].
    Converted(RawArray),
}

/// A slice of the host's with bounds that are not plain integers.
pub trait LateSlice: Debug + Send {
    /// Start, stop and step.
    fn bounds(&self) -> Result<[isize; 3]>;
}

/// What is being indexed; NumPy words some errors differently for `arr.flat`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Indexed {
    Array,
    FlatIter,
}

impl Indexed {
    fn name(self) -> &'static str {
        match self {
            Indexed::Array => "array",
            Indexed::FlatIter => "flat iterator",
        }
    }

    fn too_many_indices(self) -> Error {
        Error::index(format!("too many indices for {}", self.name()))
    }

    /// The error for index arrays that are neither integer nor boolean. Give
    /// `was_array` if the index was an array to begin with rather than a list or
    /// some other object.
    pub fn invalid_index(self, was_array: bool) -> Error {
        if was_array {
            return Error::index("arrays used as indices must be of integer (or boolean) type");
        }
        let newaxis = match self {
            Indexed::Array => format!(", {}.newaxis (`None`)", crate::package::name()),
            _ => String::new(),
        };
        Error::index(format!(
            "only integers, slices (`:`), ellipsis (`...`){newaxis} and integer or boolean arrays are \
             valid indices"
        ))
    }
}

/// An index entry after classification (`npy_index_info`). Arrays are kept
/// apart, so that indices without any stay small.
#[derive(Debug)]
pub(super) enum Entry {
    Integer(isize),
    Slice(Slice),
    /// Stands for this many full slices.
    Ellipsis(usize),
    NewAxis,
    /// The position of an integer array in [`Index::arrays`]. If it was made
    /// from a boolean array, `mask_len` is the length of the boolean axis.
    Fancy {
        array: usize,
        mask_len: Option<isize>,
    },
    /// A single boolean: an index array of `count` zeros for an axis that does
    /// not exist.
    Bool {
        array: usize,
        count: isize,
    },
}

/// The bounds of a slice, see [`IndexItem`].
#[derive(Debug)]
pub(super) enum Slice {
    Known {
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    },
    Late(Box<dyn LateSlice>),
}

impl Slice {
    /// Evaluates the slice for an axis of length `len` (see [`slice_indices`]).
    pub(super) fn evaluate(&self, len: isize) -> Result<(isize, isize, isize)> {
        match self {
            Slice::Known { start, stop, step } => slice_indices(*start, *stop, *step, len),
            Slice::Late(slice) => {
                let [start, stop, step] = slice.bounds()?;
                slice_indices(Some(start), Some(stop), Some(step), len)
            }
        }
    }

    fn convert(&mut self) -> Result<()> {
        if let Slice::Late(slice) = self {
            let [start, stop, step] = slice.bounds()?;
            *self = Slice::Known {
                start: Some(start),
                stop: Some(stop),
                step: Some(step),
            };
        }
        Ok(())
    }
}

/// A classified index, checked against the shape of an array for everything but
/// bounds.
#[derive(Debug)]
pub struct Index {
    pub(super) kind: IndexKind,
    pub(super) entries: SmallVec<[Entry; 4]>,
    pub(super) arrays: SmallVec<[Input; 1]>,
    /// Number of dimensions of the result.
    pub(super) ndim: usize,
    /// Number of dimensions the index arrays broadcast to.
    pub(super) fancy_ndim: usize,
}

impl Index {
    /// Classifies a complete index into an array of the given shape.
    ///
    /// # Safety
    /// Arrays among the items must be readable.
    pub unsafe fn new(
        shape: &[isize],
        items: impl IntoIterator<Item = IndexItem, IntoIter: ExactSizeIterator>,
    ) -> Result<Index> {
        // SAFETY: forwarded.
        unsafe { Index::build(shape, items.into_iter(), true) }
    }

    /// `allow_mask` permits the special treatment of a single boolean array.
    pub(super) unsafe fn build(
        shape: &[isize],
        items: impl ExactSizeIterator<Item = IndexItem>,
        allow_mask: bool,
    ) -> Result<Index> {
        let mut builder = IndexBuilder::new(items.len())?;
        builder.allow_mask = allow_mask;
        for item in items {
            // SAFETY: forwarded.
            unsafe { builder.push(item, shape)? };
        }
        builder.finish(shape)
    }

    /// Asks the host for the bounds of all [late slices](IndexItem::LateSlice). This can run
    /// code that changes the array. The index then belongs to the shape that `shape` returns
    /// afterwards.
    ///
    /// [`select`](Self::select) does it, too, but the array must not change any more by then.
    pub fn convert_slices<'a>(&mut self, shape: impl Fn() -> &'a [isize]) -> Result<()> {
        let is_late = |entry: &Entry| matches!(entry, Entry::Slice(Slice::Late(_)));
        if !self.entries.iter().any(is_late) {
            return Ok(());
        }
        let ndim = shape().len();
        let mut axis = 0;
        for entry in &mut self.entries {
            match entry {
                // Otherwise this error would come after those of the slices.
                Entry::Integer(i) => {
                    normalize_index(*i, shape()[axis], Some(axis))?;
                }
                Entry::Slice(slice) => {
                    slice.convert()?;
                    if shape().len() != ndim {
                        return Err(Error::index(
                            "the number of dimensions was changed by the index",
                        ));
                    }
                }
                Entry::Fancy { .. } => {}
                Entry::Ellipsis(n) => {
                    axis += *n;
                    continue;
                }
                Entry::NewAxis | Entry::Bool { .. } => continue,
            }
            axis += 1;
        }
        Ok(())
    }

    /// Which kinds of entries the index has.
    pub fn kind(&self) -> IndexKind {
        self.kind
    }

    /// Turns a boolean array with the shape of the indexed array into index
    /// arrays, like boolean arrays in any other index.
    ///
    /// # Safety
    /// The array must be readable.
    pub(super) unsafe fn expand_mask(mut self, shape: &[isize]) -> Result<Index> {
        if self.kind != IndexKind::BOOL {
            return Ok(self);
        }
        let mask = std::mem::take(&mut self.arrays);
        let item = IndexItem::Array(RawArray::clone(&mask[0]));
        // SAFETY: `mask` lives until the index is built, which copies it.
        unsafe { Index::build(shape, std::iter::once(item), false) }
    }
}

/// Classifies an index entry by entry, so that a host can convert its objects as
/// it goes and errors come up in the order in which NumPy finds them.
///
/// The conversion of an object can run code that changes the shape of the array. So
/// this does not remember any: the index fits to the shape that is given last.
pub struct IndexBuilder {
    count: usize,
    indexed: Indexed,
    allow_mask: bool,
    index: Index,
    /// Dimensions of the array taken up by the entries so far.
    used: usize,
    /// Dimensions they add to the result, not counting those of index arrays.
    new: usize,
    /// Position of the ellipsis among the entries.
    ellipsis: Option<usize>,
}

impl IndexBuilder {
    /// Starts an index with `count` entries into an array.
    #[inline]
    pub fn new(count: usize) -> Result<IndexBuilder> {
        IndexBuilder::with_target(count, Indexed::Array)
    }

    /// Starts an index with `count` entries into an array or a flat iterator, whose
    /// shape is the number of elements.
    // Inline, so that the index with its room for several entries is made in place.
    #[inline]
    pub fn with_target(count: usize, indexed: Indexed) -> Result<IndexBuilder> {
        if count > 2 * MAXDIMS {
            // Raised while unpacking the tuple, before it matters what is indexed.
            return Err(Indexed::Array.too_many_indices());
        }
        Ok(IndexBuilder {
            count,
            indexed,
            allow_mask: true,
            index: Index {
                kind: IndexKind::NONE,
                entries: SmallVec::new(),
                arrays: SmallVec::new(),
                ndim: 0,
                fancy_ndim: 0,
            },
            used: 0,
            new: 0,
            ellipsis: None,
        })
    }

    /// What the index is for.
    pub fn indexed(&self) -> Indexed {
        self.indexed
    }

    /// Adds the next entry of an index into an array of the given shape.
    ///
    /// # Safety
    /// An array in `item` must be readable.
    pub unsafe fn push(&mut self, item: IndexItem, shape: &[isize]) -> Result<()> {
        let index = &mut self.index;
        if index.entries.len() > 2 * MAXDIMS {
            return Err(self.indexed.too_many_indices());
        }
        match item {
            IndexItem::Ellipsis => {
                if self.ellipsis.is_some() {
                    return Err(Error::index(
                        "an index can only have a single ellipsis ('...')",
                    ));
                }
                self.ellipsis = Some(index.entries.len());
                index.kind |= IndexKind::ELLIPSIS;
                index.entries.push(Entry::Ellipsis(0));
            }
            IndexItem::NewAxis => {
                index.kind |= IndexKind::NEWAXIS;
                index.entries.push(Entry::NewAxis);
                self.new += 1;
            }
            IndexItem::Slice { start, stop, step } => {
                self.push_slice(Slice::Known { start, stop, step });
            }
            IndexItem::LateSlice(slice) => self.push_slice(Slice::Late(slice)),
            IndexItem::Integer(i) => {
                index.kind |= IndexKind::INTEGER;
                index.entries.push(Entry::Integer(i));
                self.used += 1;
            }
            IndexItem::Bool(value) => self.push_bool(value, shape)?,
            // SAFETY: the caller vouches for the array.
            IndexItem::Array(array) => unsafe { self.push_array(array, shape, true)? },
            // SAFETY: the caller vouches for the array.
            IndexItem::Converted(array) => unsafe { self.push_converted(array, shape)? },
        }
        Ok(())
    }

    /// # Safety
    /// `array` must be readable.
    unsafe fn push_array(
        &mut self,
        array: RawArray,
        shape: &[isize],
        was_array: bool,
    ) -> Result<()> {
        let num = array.dtype.num();
        // SAFETY: forwarded.
        unsafe {
            if num.is_bool() {
                self.push_mask(array, shape)
            } else if num.is_integer() {
                self.push_integers(Input::Given(array))
            } else {
                Err(self.indexed.invalid_index(was_array))
            }
        }
    }

    /// # Safety
    /// `array` must be readable.
    unsafe fn push_converted(&mut self, array: RawArray, shape: &[isize]) -> Result<()> {
        let num = array.dtype.num();
        let is_flat = self.indexed == Indexed::FlatIter;
        if is_flat && num.is_bool() {
            return Err(Error::index(
                "boolean indices for iterators are not supported because of previous behavior that was \
                 confusing (valid boolean indices are expected to work in the future)",
            ));
        }
        let is_empty = array.size() == 0;
        if !is_empty && (!is_flat || num.is_integer()) {
            // SAFETY: forwarded.
            return unsafe { self.push_array(array, shape, false) };
        }
        // SAFETY: forwarded.
        let array = unsafe { to_new(&array, &DType::intp(), Order::Keep) };
        let array = array.map_err(|error| match error.kind() {
            ErrorKind::Value => self.indexed.invalid_index(false),
            _ => error,
        })?;
        if !is_empty {
            warn(
                WarningKind::Deprecation,
                "Invalid non-array indices for iterator objects are deprecated and will be removed in a \
                 future version. (Deprecated NumPy 2.4)",
            )?;
        }
        // SAFETY: a new array.
        unsafe { self.push_integers(Input::Made(array)) }
    }

    /// # Safety
    /// `array` must be a readable array of integers.
    unsafe fn push_integers(&mut self, array: Input) -> Result<()> {
        let index = &mut self.index;
        if array.ndim() == 0 {
            // SAFETY: the array has one element.
            let i = unsafe { read_integer(&array)? };
            index.kind |= IndexKind::INTEGER | IndexKind::SCALAR_ARRAY;
            index.entries.push(Entry::Integer(i));
        } else {
            index.kind |= IndexKind::FANCY;
            index.fancy_ndim = index.fancy_ndim.max(array.ndim());
            index.entries.push(Entry::Fancy {
                array: index.arrays.len(),
                mask_len: None,
            });
            index.arrays.push(array);
        }
        self.used += 1;
        Ok(())
    }

    fn push_slice(&mut self, slice: Slice) {
        self.index.entries.push(Entry::Slice(slice));
        self.index.kind |= IndexKind::SLICE;
        self.used += 1;
        self.new += 1;
    }

    /// Whether a boolean entry selects from the array as a whole, which has a
    /// faster path than index arrays.
    fn is_whole_mask(&self, mask_shape: &[isize], shape: &[isize]) -> bool {
        self.count == 1 && self.allow_mask && mask_shape == shape
    }

    fn set_mask(&mut self, mask: Input) {
        let ndim = mask.ndim();
        self.index.kind = IndexKind::BOOL;
        self.index.arrays.push(mask);
        self.index.fancy_ndim = ndim;
        self.used = ndim;
    }

    fn push_bool(&mut self, value: bool, shape: &[isize]) -> Result<()> {
        if self.is_whole_mask(&[], shape) {
            let mask = Allocated::uninit(&[], DType::boolean(), Order::C)?;
            // SAFETY: the array has one element.
            unsafe { mask.data.write(value as u8) };
            self.set_mask(Input::Made(mask));
            return Ok(());
        }
        let count = value as isize;
        let zeros = Allocated::zeros(&[count], DType::intp(), Order::C)?;
        let index = &mut self.index;
        index.kind |= IndexKind::FANCY;
        index.entries.push(Entry::Bool {
            array: index.arrays.len(),
            count,
        });
        index.arrays.push(Input::Made(zeros));
        index.fancy_ndim = index.fancy_ndim.max(1);
        Ok(())
    }

    /// # Safety
    /// `mask` must be a readable array of booleans.
    unsafe fn push_mask(&mut self, mask: RawArray, shape: &[isize]) -> Result<()> {
        if mask.ndim() == 0 {
            // SAFETY: the array has one element.
            return self.push_bool(unsafe { *mask.data } != 0, shape);
        }
        if self.is_whole_mask(&mask.shape, shape) {
            self.set_mask(Input::Given(mask));
            return Ok(());
        }
        // SAFETY: forwarded.
        let arrays = unsafe { nonzero_arrays(&mask)? };
        let index = &mut self.index;
        if index.entries.len() + arrays.len() >= 2 * MAXDIMS {
            return Err(self.indexed.too_many_indices());
        }
        index.kind |= IndexKind::FANCY;
        index.fancy_ndim = index.fancy_ndim.max(1);
        self.used += arrays.len();
        for (array, &len) in arrays.into_iter().zip(&mask.shape) {
            index.entries.push(Entry::Fancy {
                array: index.arrays.len(),
                mask_len: Some(len),
            });
            index.arrays.push(Input::Made(array));
        }
        Ok(())
    }

    /// Completes the index: fills in the ellipsis and compares dimensions with the
    /// shape of the array.
    pub fn finish(mut self, shape: &[isize]) -> Result<Index> {
        self.complete(shape)?;
        Ok(self.index)
    }

    /// Like [`finish`](Self::finish), without moving the index. This must be the last call.
    pub fn complete(&mut self, shape: &[isize]) -> Result<&mut Index> {
        let index = &mut self.index;
        let name = self.indexed.name();
        let ndim = shape.len();
        if self.used < ndim {
            // Unmentioned axes are kept whole, wherever the ellipsis is.
            let rest = ndim - self.used;
            match self.ellipsis {
                Some(position) => index.entries[position] = Entry::Ellipsis(rest),
                None => {
                    index.kind |= IndexKind::ELLIPSIS;
                    index.entries.push(Entry::Ellipsis(rest));
                }
            }
            self.new += rest;
        } else if self.used > ndim {
            return Err(Error::index(format!(
                "too many indices for {name}: {name} is {ndim}-dimensional, but {} were indexed",
                self.used
            )));
        } else if self.count == 0 {
            // `arr[()]` on a 0-d array is a full integer index.
            index.kind = IndexKind::INTEGER;
        }
        if index.kind.contains(IndexKind::SCALAR_ARRAY)
            && (index.kind.contains(IndexKind::FANCY)
                || index.kind == IndexKind::INTEGER | IndexKind::SCALAR_ARRAY)
        {
            // The result is a copy, or an element, in any case.
            index.kind = index.kind.without(IndexKind::SCALAR_ARRAY);
        }
        index.ndim = self.new + index.fancy_ndim;
        if index.kind.intersects(IndexKind::NEWAXIS | IndexKind::FANCY) {
            if index.ndim > MAXDIMS {
                return Err(Error::index(format!(
                    "number of dimensions must be within [0, {MAXDIMS}], indexing result would have {}",
                    index.ndim
                )));
            }
            let mut axis = 0;
            for entry in &index.entries {
                match entry {
                    // Like NumPy, let boolean axes of length 0 pass.
                    Entry::Fancy {
                        mask_len: Some(len),
                        ..
                    } if *len > 0 && *len != shape[axis] => {
                        return Err(Error::index(format!(
                            "boolean index did not match indexed {name} along axis {axis}; \
                             size of axis is {} but size of corresponding boolean axis is {len}",
                            shape[axis]
                        )));
                    }
                    Entry::Ellipsis(n) => axis += n,
                    Entry::NewAxis | Entry::Bool { .. } => {}
                    _ => axis += 1,
                }
            }
        }
        Ok(index)
    }
}

/// The value of a 0-d integer array.
///
/// # Safety
/// `array` must be readable.
unsafe fn read_integer(array: &RawArray) -> Result<isize> {
    let mut value = 0isize;
    // SAFETY: the caller vouches for the element; `value` is a writable intp.
    unsafe {
        cast_element(
            &array.dtype,
            array.data,
            &DType::intp(),
            (&raw mut value).cast(),
        )?
    };
    if value < 0 && array.dtype.num().is_unsigned() {
        return Err(Error::overflow("Python int too large to convert to C long"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    fn slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> IndexItem {
        IndexItem::Slice { start, stop, step }
    }

    const FULL: fn() -> IndexItem = || slice(None, None, None);

    fn error(shape: &[isize], items: Vec<IndexItem>) -> String {
        // SAFETY: the tests pass readable arrays.
        unsafe { Index::new(shape, items) }
            .unwrap_err()
            .message()
            .to_string()
    }

    fn kind(shape: &[isize], items: Vec<IndexItem>) -> IndexKind {
        // SAFETY: the tests pass readable arrays.
        unsafe { Index::new(shape, items) }.unwrap().kind()
    }

    fn bools(data: &[bool], shape: &[isize]) -> IndexItem {
        IndexItem::Array(RawArray::contiguous(
            data.as_ptr() as *mut u8,
            shape,
            DType::boolean(),
            false,
        ))
    }

    /// Changes the shape when it is converted, like an object with `__index__` can.
    #[derive(Debug)]
    struct Shrinking(Arc<AtomicBool>);

    impl LateSlice for Shrinking {
        fn bounds(&self) -> Result<[isize; 3]> {
            self.0.store(true, Relaxed);
            Ok([0, isize::MAX, 1])
        }
    }

    #[test]
    fn late_slices() {
        let has_shrunk = Arc::new(AtomicBool::new(false));
        let shape = || -> &[isize] {
            if has_shrunk.load(Relaxed) {
                &[3, 1]
            } else {
                &[3, 3]
            }
        };
        let index = |first| {
            let late = IndexItem::LateSlice(Box::new(Shrinking(has_shrunk.clone())));
            // SAFETY: there are no arrays.
            unsafe { Index::new(shape(), vec![first, late]) }.unwrap()
        };

        // Integers before the slice are checked first.
        let error = index(IndexItem::Integer(3)).convert_slices(shape);
        assert_eq!(
            error.unwrap_err().message(),
            "index 3 is out of bounds for axis 0 with size 3"
        );
        assert!(!has_shrunk.load(Relaxed));

        let mut index = index(FULL());
        index.convert_slices(shape).unwrap();
        let slices = index.entries.iter().zip(shape());
        let slices = slices.map(|(entry, &len)| match entry {
            Entry::Slice(slice) => slice.evaluate(len).unwrap(),
            _ => panic!("{entry:?}"),
        });
        assert_eq!(slices.collect::<Vec<_>>(), [(0, 3, 1), (0, 1, 1)]);
    }

    #[test]
    fn kinds() {
        use IndexItem::*;
        let ints = [0isize, 1];
        let array = |shape: &[isize]| {
            Array(RawArray::contiguous(
                ints.as_ptr() as *mut u8,
                shape,
                DType::intp(),
                false,
            ))
        };
        assert_eq!(
            kind(&[2, 3], vec![Integer(1), Integer(1)]),
            IndexKind::INTEGER
        );
        assert_eq!(
            kind(&[2, 3], vec![Integer(1), array(&[])]),
            IndexKind::INTEGER
        );
        assert_eq!(
            kind(&[2, 3], vec![array(&[])]),
            IndexKind::INTEGER | IndexKind::ELLIPSIS | IndexKind::SCALAR_ARRAY
        );
        assert_eq!(
            kind(&[2, 3], vec![array(&[]), array(&[2])]),
            IndexKind::INTEGER | IndexKind::FANCY
        );
        assert_eq!(kind(&[], vec![]), IndexKind::INTEGER);
        assert_eq!(kind(&[2], vec![]), IndexKind::ELLIPSIS);
        assert_eq!(kind(&[], vec![Bool(true)]), IndexKind::BOOL);
        assert_eq!(
            kind(&[2], vec![Bool(true)]),
            IndexKind::FANCY | IndexKind::ELLIPSIS
        );
        assert_eq!(
            kind(&[2], vec![bools(&[true, false], &[2])]),
            IndexKind::BOOL
        );
        assert_eq!(
            kind(&[2], vec![bools(&[true, false], &[2]), NewAxis]),
            IndexKind::FANCY | IndexKind::NEWAXIS
        );
    }

    #[test]
    fn errors_are_worded_like_numpys() {
        use IndexItem::*;
        assert_eq!(
            error(&[2, 3], vec![Integer(0), Integer(0), FULL()]),
            "too many indices for array: array is 2-dimensional, but 3 were indexed"
        );
        assert_eq!(
            error(&[2, 3], vec![Ellipsis, Integer(0), Ellipsis]),
            "an index can only have a single ellipsis ('...')"
        );
        assert_eq!(
            error(&[2, 3], vec![Integer(0), bools(&[true, false], &[2])]),
            "boolean index did not match indexed array along axis 1; size of axis is 3 but size of corresponding boolean axis is 2"
        );
        assert_eq!(
            error(&[2], (0..129).map(|_| NewAxis).collect()),
            "too many indices for array"
        );
        assert_eq!(
            error(&[2], (0..64).map(|_| NewAxis).collect()),
            "number of dimensions must be within [0, 64], indexing result would have 65"
        );
    }

    #[test]
    fn boolean_axes_of_length_zero_are_not_compared() {
        // np.zeros((2, 3))[np.zeros((2, 0), bool)] is allowed.
        assert_eq!(kind(&[2, 3], vec![bools(&[], &[2, 0])]), IndexKind::FANCY);
    }

    #[test]
    fn integer_arrays_without_dimensions_must_fit() {
        let item = |value: &u64| {
            IndexItem::Array(RawArray::contiguous(
                value as *const u64 as *mut u8,
                &[],
                DType::of::<u64>(),
                false,
            ))
        };
        assert_eq!(
            error(&[3], vec![item(&(1 << 63))]),
            "Python int too large to convert to C long"
        );
        assert_eq!(kind(&[3], vec![item(&2)]), IndexKind::INTEGER);
    }
}
