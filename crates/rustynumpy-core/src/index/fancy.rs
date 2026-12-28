//! What the index arrays of an index select together: how they broadcast, where
//! their dimensions go in the result, and whether they are in bounds
//! (`mapiter_fill_info`, `_get_transpose` and `PyArray_MapIterCheckIndices` in
//! `mapping.c`).

use super::argument::Input;
use super::indices::{Line, check_run};
use super::nonzero::walk_strides;
use super::prepare::{Entry, Index};
use super::walk::{AxisPerm, Walk};
use crate::alloc::Allocated;
use crate::dims::{Dims, MAXDIMS, product, shape_string};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::overlap::trivially_iterable;
use crate::raw::{RawArray, broadcast_strides};
use crate::transfer::assign_array;
use smallvec::SmallVec;

/// One index array together with the axis it indexes.
pub(super) struct FancyAxis {
    /// The index array as NumPy sees it, broadcast to the common shape. Its
    /// strides decide about the order of iteration.
    pub key: Dims,
    /// The same indices as aligned native `intp`, broadcast likewise.
    pub data: *mut u8,
    pub strides: Dims,
    /// Length and stride of the indexed axis.
    pub len: isize,
    pub stride: isize,
    /// Number of the indexed axis; `None` for a single boolean, which does not
    /// use any.
    pub axis: Option<usize>,
}

impl FancyAxis {
    /// The number of the axis for error messages.
    pub fn number(&self) -> Option<usize> {
        Some(self.axis.unwrap_or(0))
    }
}

impl Index {
    /// Where the arrays for the [axes](FancyAxes::axes) are among those of the index.
    pub(super) fn positions(&self) -> impl Iterator<Item = usize> {
        self.entries.iter().filter_map(|entry| match entry {
            Entry::Fancy { array, .. } | Entry::Bool { array, .. } => Some(*array),
            _ => None,
        })
    }
}

/// The index arrays of an index, broadcast together
/// (`PyArrayMapIterObject` without its iterators).
pub(super) struct FancyAxes {
    pub axes: SmallVec<[FancyAxis; 2]>,
    /// Shape of the iteration: the broadcast shape of the index arrays, followed
    /// by the shape of the subspace.
    pub shape: Dims,
    /// Number of dimensions that belong to the index arrays.
    pub nd_fancy: usize,
    /// [Where](place_of_new_axes) these dimensions go in the result.
    pub consec: usize,
    /// Converted index arrays that `axes` points into.
    _converted: SmallVec<[Allocated; 1]>,
}

impl FancyAxes {
    /// `arrays` replaces the arrays of `index`, whose own may overlap with memory
    /// that is about to change.
    ///
    /// # Safety
    /// `arrays` must be readable and stay so while the result is used.
    pub unsafe fn new(
        index: &Index,
        arrays: &[Input],
        array: &RawArray,
        subspace: Option<&RawArray>,
    ) -> Result<FancyAxes> {
        let nd_fancy = index.fancy_ndim;
        let mut shape = Dims::from_elem(1, nd_fancy);
        let mut axis = 0;
        let mut found: SmallVec<[(usize, Option<usize>); 2]> = SmallVec::new();
        for entry in &index.entries {
            if matches!(entry, Entry::Fancy { .. } | Entry::Bool { .. }) && found.len() >= MAXDIMS {
                return Err(Error::index(format!(
                    "too many advanced (array) indices. This probably means you are indexing with too many \
                     booleans. (more than {MAXDIMS} found)"
                )));
            }
            match *entry {
                Entry::Fancy { array, .. } => {
                    found.push((array, Some(axis)));
                    axis += 1;
                    let dims = shape.iter_mut().rev();
                    for (dim, &len) in dims.zip(arrays[array].shape.iter().rev()) {
                        if len != 1 && len != *dim {
                            if *dim != 1 {
                                return Err(broadcast_error(index, arrays));
                            }
                            *dim = len;
                        }
                    }
                }
                Entry::Bool { array, count } => {
                    found.push((array, None));
                    let dim = shape.last_mut().expect("a boolean index has a dimension");
                    if count == 0 && *dim > 1 {
                        return Err(broadcast_error(index, arrays));
                    }
                    *dim *= count;
                }
                Entry::Integer(_) | Entry::Slice(_) => axis += 1,
                Entry::Ellipsis(n) => axis += n,
                Entry::NewAxis => {}
            }
        }
        let mut converted = SmallVec::new();
        let axes = found
            .iter()
            .map(|&(position, axis)| {
                let source = &*arrays[position];
                let broadcast = |raw: &RawArray| {
                    broadcast_strides(&shape, &raw.shape, &raw.strides, "index array")
                };
                let key = broadcast(source)?;
                // SAFETY: the caller vouches for the arrays.
                let (data, strides) = match unsafe { to_intp(source)? } {
                    None => (source.data, key.clone()),
                    Some(array) => {
                        let parts = (array.data, broadcast(&array)?);
                        converted.push(array);
                        parts
                    }
                };
                let (len, stride) =
                    axis.map_or((1, 0), |axis| (array.shape[axis], array.strides[axis]));
                Ok(FancyAxis {
                    key,
                    data,
                    strides,
                    len,
                    stride,
                    axis,
                })
            })
            .collect::<Result<_>>()?;
        if let Some(subspace) = subspace {
            shape.extend_from_slice(&subspace.shape);
        }
        Ok(FancyAxes {
            axes,
            shape,
            nd_fancy,
            consec: place_of_new_axes(&index.entries),
            _converted: converted,
        })
    }

    /// The broadcast shape of the index arrays.
    pub fn fancy_shape(&self) -> &[isize] {
        &self.shape[..self.nd_fancy]
    }

    /// The shape of the subspace.
    pub fn sub_shape(&self) -> &[isize] {
        &self.shape[self.nd_fancy..]
    }

    /// The permutation of axes between the iteration and the result. `to_result` gives the one
    /// that turns the former into the latter, else its inverse.
    fn transpose(&self, to_result: bool) -> AxisPerm {
        let (n1, n2) = match to_result {
            true => (self.nd_fancy, self.consec),
            false => (self.consec, self.nd_fancy),
        };
        swap_first_axes(n1, n2, self.shape.len())
    }

    /// The shape of the result.
    pub fn result_shape(&self) -> Dims {
        self.transpose(true)
            .iter()
            .map(|&axis| self.shape[axis])
            .collect()
    }

    /// Strides that read an array with the axes of the result in the order of
    /// iteration, repeating axes of length 1 and missing leading ones. `None` if
    /// the shape does not fit.
    pub fn strides_for_operand(&self, shape: &[isize], strides: &[isize]) -> Option<Dims> {
        let missing = self.shape.len().checked_sub(shape.len())?;
        self.transpose(false)
            .iter()
            .zip(&self.shape)
            .map(|(&axis, &len)| match axis.checked_sub(missing) {
                Some(axis) if shape[axis] != 1 => (shape[axis] == len).then(|| strides[axis]),
                _ => Some(0),
            })
            .collect()
    }

    /// Like [`strides_for_operand`](Self::strides_for_operand) for a value to be
    /// assigned, which may have extra leading axes of length 1.
    pub fn strides_for_value(&self, value: &RawArray) -> Option<Dims> {
        let extra = value.ndim().saturating_sub(self.shape.len());
        let (shape, strides) = (&value.shape[extra..], &value.strides[extra..]);
        // NumPy reshapes the value, which works if this keeps its size.
        if product(shape) != product(&value.shape) {
            return None;
        }
        self.strides_for_operand(shape, strides)
    }

    /// Checks that the loops over the index arrays, and over everything, can be
    /// counted.
    pub fn check_size(&self) -> Result<()> {
        // Like NumPy, notice an overflow even if a later dimension is empty.
        let overflows = |dims: &[isize]| {
            dims.iter()
                .try_fold(1isize, |n, &dim| n.checked_mul(dim))
                .is_none()
        };
        if overflows(self.fancy_shape()) {
            return Err(Error::value("iterator is too large"));
        }
        let empty = self
            .shape
            .iter()
            .position(|&dim| dim == 0)
            .unwrap_or(self.shape.len());
        if overflows(&self.shape[..empty]) {
            return Err(Error::value(
                "advanced indexing operation result is too large",
            ));
        }
        Ok(())
    }

    /// Whether nothing is selected.
    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    /// Checks all index arrays, one after the other, unless they broadcast to an
    /// empty shape (`PyArray_MapIterCheckIndices`).
    ///
    /// # Safety
    /// The index arrays given to [`new`](Self::new) must still be readable;
    /// `arrays` must be the same ones.
    pub unsafe fn check_indices(&self, index: &Index, arrays: &[Input]) -> Result<()> {
        if self.fancy_shape().contains(&0) {
            return Ok(());
        }
        for (axis, position) in self.axes.iter().zip(index.positions()) {
            let source = &*arrays[position];
            // Check repeated elements once, retaining the original iteration
            // order since it decides which bad index is reported.
            let skip = self.nd_fancy - source.ndim();
            let strides: Dims = (0..source.ndim()).map(|i| axis.strides[skip + i]).collect();
            let trivial = is_plain_intp(source) && trivially_iterable(source);
            let mut walk = Walk::keep_order(
                &index_shape(source),
                &[&walk_strides(source)],
                trivial,
                &[(axis.data, &strides)],
            );
            if walk.is_empty() {
                continue;
            }
            loop {
                let (ptrs, strides, n) = walk.run();
                let indices = Line {
                    data: ptrs[0],
                    stride: strides[0],
                };
                // SAFETY: the loop stays within the index array.
                unsafe { check_run(indices, n, axis.len, axis.number())? };
                if !walk.advance() {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Where the dimensions of the index arrays go in the result. They take the place
/// of the axes they refer to if these are next to each other, and come first if not.
/// Integers are treated like index arrays.
pub(super) fn place_of_new_axes(entries: &[Entry]) -> usize {
    let dims = |entry: &Entry| match *entry {
        Entry::Fancy { .. } | Entry::Bool { .. } | Entry::Integer(_) => None,
        Entry::Slice(_) | Entry::NewAxis => Some(1),
        Entry::Ellipsis(n) => Some(n),
    };
    let Some(first) = entries.iter().position(|entry| dims(entry).is_none()) else {
        return 0;
    };
    let (before, group) = entries.split_at(first);
    let mut after = group.iter().skip_while(|entry| dims(entry).is_none());
    if after.any(|entry| dims(entry).is_none()) {
        return 0;
    }
    before.iter().filter_map(dims).sum()
}

/// The permutation of `ndim` axes that puts the first `n1` behind the `n2` that follow them
/// (`_get_transpose`).
pub(super) fn swap_first_axes(n1: usize, n2: usize, ndim: usize) -> AxisPerm {
    (n1..n1 + n2).chain(0..n1).chain(n1 + n2..ndim).collect()
}

/// Whether an array holds indices that can be used as they are.
pub(super) fn is_plain_intp(array: &RawArray) -> bool {
    holds_intp(&array.dtype, array.is_aligned())
}

/// Whether elements of a dtype are indices that can be used as they are.
pub(super) fn holds_intp(dtype: &DType, is_aligned: bool) -> bool {
    dtype.itemsize() == size_of::<isize>()
        && dtype.num().is_signed()
        && is_aligned
        && !dtype.is_swapped()
}

/// A zero stride repeats a single index along the entire axis. This only
/// reduces work done to prepare and validate indices. The actual gather or
/// scatter must still visit every element of the broadcast result.
fn index_shape(array: &RawArray) -> Dims {
    array
        .shape
        .iter()
        .zip(&array.strides)
        .map(|(&len, &stride)| if stride == 0 { len.min(1) } else { len })
        .collect()
}

/// Converts an index array, if necessary. Large unsigned numbers wrap around to
/// negative ones, as in NumPy.
///
/// # Safety
/// `array` must be readable.
unsafe fn to_intp(array: &RawArray) -> Result<Option<Allocated>> {
    if is_plain_intp(array) {
        return Ok(None);
    }
    // Expanding a broadcast byte index here could require an impossible
    // allocation before the map iterator has even checked its dimensions.
    let compact;
    let array = if array.strides.contains(&0) {
        compact = array.with_layout(&index_shape(array), &array.strides);
        &compact
    } else {
        array
    };
    let out = Allocated::like(array, Order::Keep, Some(DType::intp()), None)?;
    // SAFETY: a fresh array of the same shape.
    unsafe { assign_array(&out, array, None, Casting::Unsafe)? };
    Ok(Some(out))
}

#[cold]
fn broadcast_error(index: &Index, arrays: &[Input]) -> Error {
    let mut shapes = String::new();
    for entry in &index.entries {
        if let Entry::Fancy { array, .. } | Entry::Bool { array, .. } = entry {
            shapes += &shape_string(&arrays[*array].shape);
            shapes.push(' ');
        }
    }
    Error::index(format!(
        "shape mismatch: indexing arrays could not be broadcast together with shapes {shapes}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::prepare::Slice;

    #[test]
    fn places_of_new_axes() {
        let i = || Entry::Fancy {
            array: 0,
            mask_len: None,
        };
        let all = || {
            Entry::Slice(Slice::Known {
                start: None,
                stop: None,
                step: None,
            })
        };
        let n = Entry::Integer;
        let rest = Entry::Ellipsis;
        // The position of the 7 in np.empty((3,) * 5)[index].shape for an index array
        // of length 7.
        let cases = [
            (vec![i()], 0),
            (vec![all(), i()], 1),
            (vec![rest(3), Entry::NewAxis, i(), i()], 4),
            (vec![all(), n(0), i(), n(1), rest(1)], 1),
            (vec![all(), i(), rest(0), i()], 0),
            (vec![n(0), all(), i()], 0),
            // There are none.
            (vec![all(), Entry::NewAxis], 0),
        ];
        for (entries, expected) in cases {
            assert_eq!(place_of_new_axes(&entries), expected, "{entries:?}");
        }
    }

    #[test]
    fn transposing_and_back() {
        let axes = FancyAxes {
            axes: SmallVec::new(),
            shape: Dims::from_slice(&[7, 8, 2, 3, 4]),
            nd_fancy: 2,
            consec: 1,
            _converted: SmallVec::new(),
        };
        // np.empty((2, 9, 3, 4))[:, np.empty((7, 8), int)].shape
        assert_eq!(axes.result_shape().as_slice(), [2, 7, 8, 3, 4]);
        let (to, from) = (axes.transpose(true), axes.transpose(false));
        assert!((0..5).all(|i| from[to[i]] == i));
    }
}
