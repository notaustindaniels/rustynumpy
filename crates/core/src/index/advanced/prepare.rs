//! From index entries to what they mean for one array (`prepare_index` and
//! `get_view_from_index` in `mapping.c`).

use std::borrow::Cow;

use smallvec::SmallVec;

use crate::args::{Dims, MAXDIMS, Strides};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::index::{Index, Slice, funcs};

/// Most entries that an index can have.
const MAX_ENTRIES: usize = 2 * MAXDIMS;

/// Text of the error for everything that cannot be an index.
pub(crate) const NOT_AN_INDEX: &str = "only integers, slices (`:`), ellipsis (`...`), \
     numpy.newaxis (`None`) and integer or boolean arrays are valid indices";

/// One entry of an index for a given array.
pub(crate) enum Entry<'a> {
    /// `...` for this many axes.
    Ellipsis(usize),
    NewAxis,
    Slice(Slice),
    Int(isize),
    /// Array of integers. If it comes from a mask, `mask_len` is the length of the
    /// mask along its axis.
    Fancy {
        index: Cow<'a, NdArray>,
        mask_len: Option<usize>,
    },
    /// Boolean without axes: selects everything along a new axis, or nothing.
    /// The array holds as many zeros.
    Flag {
        index: NdArray,
        value: bool,
    },
}

impl Entry<'_> {
    /// Does the entry take part in the iteration over index arrays?
    pub fn is_fancy(&self) -> bool {
        matches!(self, Entry::Fancy { .. } | Entry::Flag { .. })
    }
}

/// What kind of indexing an index asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A position for every axis.
    Element,
    /// A view.
    View,
    /// A view that has to be copied, because integers came as arrays without axes.
    Copy,
    /// Index arrays and nothing else.
    Fancy,
    /// Index arrays, and axes that are not indexed by one.
    FancyView,
}

/// An index that fits the array, except that positions may be out of bounds.
pub(crate) struct Prepared<'a> {
    pub entries: SmallVec<[Entry<'a>; 4]>,
    pub kind: Kind,
    /// Dimensions that the index arrays have together.
    pub fancy_ndim: usize,
}

/// The mask, if the index is nothing but a boolean array of the shape of `a`.
pub(super) fn single_mask<'a>(a: &NdArray, index: &'a [Index]) -> Option<&'a NdArray> {
    match index {
        [Index::Array(m)] if m.dtype().num() == TypeNum::Bool && m.shape() == a.shape() => Some(m),
        _ => None,
    }
}

/// Position from an integer array without axes.
fn position(a: &NdArray) -> Result<isize> {
    if a.dtype().num().is_signed() || a.itemsize() < size_of::<isize>() {
        return Ok(a.get::<i64>(&[])? as isize);
    }
    match isize::try_from(a.get::<u64>(&[])?) {
        Ok(v) => Ok(v),
        Err(_) => bail!(Overflow, "Python int too large to convert to C long"),
    }
}

/// Interpret `index` for an array of this shape. Masks become arrays of positions.
pub(super) fn prepare<'a>(shape: &[usize], index: &'a [Index]) -> Result<Prepared<'a>> {
    if index.len() > MAX_ENTRIES {
        bail!(Index, "too many indices for array");
    }
    let mut entries: SmallVec<[Entry<'a>; 4]> = SmallVec::new();
    let mut ellipsis = None;
    let (mut used, mut new, mut fancy_ndim) = (0, 0, 0);
    let (mut any_int, mut any_scalar_array, mut any_fancy, mut any_view) =
        (false, false, false, false);
    for entry in index {
        // Masks become several entries.
        if entries.len() > MAX_ENTRIES {
            bail!(Index, "too many indices for array");
        }
        match entry {
            Index::Ellipsis => {
                if ellipsis.is_some() {
                    bail!(Index, "an index can only have a single ellipsis ('...')");
                }
                ellipsis = Some(entries.len());
                entries.push(Entry::Ellipsis(0));
            }
            Index::NewAxis => {
                (any_view, new) = (true, new + 1);
                entries.push(Entry::NewAxis);
            }
            Index::Slice(s) => {
                (any_view, new, used) = (true, new + 1, used + 1);
                entries.push(Entry::Slice(*s));
            }
            Index::Int(i) => {
                (any_int, used) = (true, used + 1);
                entries.push(Entry::Int(*i));
            }
            Index::Field(_) | Index::Fields(_) => bail!(Index, "{NOT_AN_INDEX}"),
            Index::Array(m) if m.dtype().num() == TypeNum::Bool => {
                any_fancy = true;
                fancy_ndim = fancy_ndim.max(1);
                if m.ndim() == 0 {
                    let value = m.get::<bool>(&[])?;
                    let index = NdArray::zeros(value as usize, DType::INTP)?;
                    entries.push(Entry::Flag { index, value });
                    continue;
                }
                let positions = funcs::nonzero_positions(m)?;
                if entries.len() + positions.len() >= MAX_ENTRIES {
                    bail!(Index, "too many indices for array");
                }
                used += m.ndim();
                for (index, &n) in positions.into_iter().zip(m.shape()) {
                    entries.push(Entry::Fancy { index: Cow::Owned(index), mask_len: Some(n) });
                }
            }
            Index::Array(a) if a.dtype().num().is_integer() => {
                used += 1;
                if a.ndim() == 0 {
                    (any_int, any_scalar_array) = (true, true);
                    entries.push(Entry::Int(position(a)?));
                    continue;
                }
                any_fancy = true;
                fancy_ndim = fancy_ndim.max(a.ndim());
                entries.push(Entry::Fancy { index: Cow::Borrowed(a), mask_len: None });
            }
            Index::Array(_) => {
                bail!(Index, "arrays used as indices must be of integer (or boolean) type")
            }
        }
    }

    let ndim = shape.len();
    if used < ndim {
        let rest = ndim - used;
        new += rest;
        let at = *ellipsis.get_or_insert(entries.len());
        if at == entries.len() {
            entries.push(Entry::Ellipsis(rest));
        } else {
            entries[at] = Entry::Ellipsis(rest);
        }
    } else if used > ndim {
        bail!(
            Index,
            "too many indices for array: array is {ndim}-dimensional, but {used} were indexed"
        );
    }
    any_view |= ellipsis.is_some();
    let kind = match (any_fancy, any_view) {
        (true, false) if !any_int => Kind::Fancy,
        (true, _) => Kind::FancyView,
        (false, false) => Kind::Element,
        (false, true) if any_scalar_array => Kind::Copy,
        (false, true) => Kind::View,
    };
    if new + fancy_ndim > MAXDIMS {
        bail!(
            Index,
            "number of dimensions must be within [0, {MAXDIMS}], indexing result would have {}",
            new + fancy_ndim
        );
    }
    if any_fancy {
        check_masks(shape, &entries)?;
    }
    Ok(Prepared { entries, kind, fancy_ndim })
}

/// Do masks have the lengths of the axes that they apply to? Lengths of 0 are not
/// looked at.
fn check_masks(shape: &[usize], entries: &[Entry]) -> Result<()> {
    let mut axis = 0;
    for entry in entries {
        axis += match entry {
            Entry::Fancy { mask_len: Some(n), .. } if *n > 0 && *n != shape[axis] => bail!(
                Index,
                "boolean index did not match indexed array along axis {axis}; size of axis is {} \
                 but size of corresponding boolean axis is {n}",
                shape[axis]
            ),
            Entry::Ellipsis(n) => *n,
            Entry::NewAxis | Entry::Flag { .. } => 0,
            _ => 1,
        };
    }
    Ok(())
}

/// The error for a position outside of an axis (`check_and_adjust_index`).
#[cold]
pub(crate) fn out_of_bounds(index: isize, axis: Option<usize>, n: usize) -> crate::Error {
    match axis {
        Some(axis) => {
            crate::err!(Index, "index {index} is out of bounds for axis {axis} with size {n}")
        }
        None => crate::err!(Index, "index {index} is out of bounds for size {n}"),
    }
}

/// Part of an array. Not an [`NdArray`], because its elements need not exist: where an
/// index array belongs to an empty axis, position 0 is outside of the array.
pub(crate) struct Layout {
    pub data: *mut u8,
    pub shape: Dims,
    pub strides: Strides,
}

impl Layout {
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// The layout as a view of `a`.
    ///
    /// # Safety
    /// It must come from [`layout`] for `a` and an index without arrays.
    pub unsafe fn into_view(self, a: &NdArray) -> NdArray {
        // SAFETY: slices and positions stay inside of `a`.
        unsafe { a.view_raw(self.data, a.dtype().clone(), self.shape, self.strides) }
    }
}

/// The part of `a` that the entries select, with position 0 for index arrays.
pub(super) fn layout(a: &NdArray, entries: &[Entry]) -> Result<Layout> {
    let (mut shape, mut strides) = (Dims::new(), Strides::new());
    let (mut offset, mut axis) = (0isize, 0);
    for entry in entries {
        match entry {
            Entry::Int(i) => {
                let (n, i) = (a.shape()[axis] as isize, *i);
                if i < -n || i >= n {
                    return Err(out_of_bounds(i, Some(axis), n as usize));
                }
                offset += (if i < 0 { i + n } else { i }) * a.strides()[axis];
                axis += 1;
            }
            Entry::Ellipsis(count) => {
                shape.extend_from_slice(&a.shape()[axis..axis + count]);
                strides.extend_from_slice(&a.strides()[axis..axis + count]);
                axis += count;
            }
            Entry::Slice(s) => {
                let (start, step, count) = s.indices(a.shape()[axis])?;
                let stride = a.strides()[axis];
                shape.push(count);
                if count == 0 {
                    strides.push(stride);
                } else {
                    offset += start * stride;
                    strides.push(stride.wrapping_mul(step));
                }
                axis += 1;
            }
            Entry::NewAxis => {
                shape.push(1);
                strides.push(0);
            }
            Entry::Flag { .. } => {}
            Entry::Fancy { .. } => axis += 1,
        }
    }
    Ok(Layout { data: a.data_ptr().wrapping_offset(offset), shape, strides })
}
