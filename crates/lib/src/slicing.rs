//! Indices with a full slice for every axis but one, as `slice1[axis] = slice(1, None)` in
//! NumPy's Python code.

use rustynumpy_core::{Error, ErrorKind, Index, NdArray, Result, Slice};

/// `(slice(None),) * ndim` with `entry` in the place of `axis`.
pub(crate) fn along(ndim: usize, axis: usize, entry: impl Into<Index>) -> Vec<Index> {
    let mut index = vec![Index::Slice(Slice::default()); ndim];
    index[axis] = entry.into();
    index
}

/// `a[:, .., entry, .., :]`
pub(crate) fn pick(a: &NdArray, axis: usize, entry: impl Into<Index>) -> Result<NdArray> {
    a.index(&along(a.ndim(), axis, entry))
}

/// The position of an axis in a Python list with an entry per axis, for functions that assign
/// to such a list before anything else looks at the axis.
pub(crate) fn list_position(axis: isize, ndim: usize) -> Result<usize> {
    let position = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(position)
        .ok()
        .filter(|&i| i < ndim)
        .ok_or_else(|| Error::new(ErrorKind::Index, "list assignment index out of range"))
}
