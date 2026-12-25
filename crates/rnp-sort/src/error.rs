//! Option and error types shared by all kernels.

use core::fmt;

/// `NPY_SORTKIND`: which algorithm to sort with.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SortKind {
    /// Introsort, or a vectorised quicksort where NumPy uses one. Not stable.
    #[default]
    Quick = 0,
    /// Heapsort. Not stable.
    ///
    /// The array methods of NumPy 2.5 never get here: `np.sort(kind='heapsort')`
    /// clears the flag and runs [`Quick`](SortKind::Quick). Only the legacy C
    /// function table still offers it.
    Heap = 1,
    /// Radix sort for 8 and 16-bit integers, a merge sort otherwise. Stable.
    Stable = 2,
}

/// `NPY_SEARCHSIDE`: which end of a run of equal elements to insert at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Side {
    /// Before the first element that is not less than the key.
    #[default]
    Left = 0,
    /// After the last element that is not greater than the key.
    Right = 1,
}

/// A work buffer could not be allocated. NumPy raises a bare `MemoryError`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NoMemory;

impl fmt::Display for NoMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unable to allocate a work buffer for sorting")
    }
}

impl std::error::Error for NoMemory {}

/// Why a sort with a caller-supplied comparison stopped early.
///
/// The elements are left in an unspecified order, but always as a permutation of
/// the input: none is lost or duplicated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SortError<E> {
    /// A work buffer could not be allocated.
    NoMemory,
    /// The comparison failed. This is the first error it returned; it was not
    /// called again afterwards.
    Compare(E),
}

impl<E> From<NoMemory> for SortError<E> {
    fn from(_: NoMemory) -> SortError<E> {
        SortError::NoMemory
    }
}

impl<E: fmt::Display> fmt::Display for SortError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SortError::NoMemory => NoMemory.fmt(f),
            SortError::Compare(e) => e.fmt(f),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for SortError<E> {}

/// An index array refers to an element that does not exist.
///
/// `searchsorted` reports this for its `sorter`; the message is that of the
/// `ValueError` NumPy raises.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexOutOfRange;

impl fmt::Display for IndexOutOfRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Sorter index out of range.")
    }
}

impl std::error::Error for IndexOutOfRange {}

/// A `kth` argument of a partition lies outside the axis. Displays as the
/// message of NumPy's `ValueError`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KthOutOfBounds {
    /// The offending value. As in NumPy, the length has already been added to it
    /// if it was negative.
    pub kth: isize,
    /// The number of elements along the axis.
    pub len: usize,
}

impl fmt::Display for KthOutOfBounds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kth(={}) out of bounds ({})", self.kth, self.len)
    }
}

impl std::error::Error for KthOutOfBounds {}
