//! Places of masked and unmasked elements (`ndenumerate`, `notmasked_edges`, `clump_masked` and
//! their neighbours in `ma/extras.py`).

use rustynumpy_core::args::Dims;
use rustynumpy_core::array::{NdIndex, ndindex};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::manip::{indices, stack};
use rustynumpy_core::{Axis, Index, NdArray, Result, Slice, bail, s, umath};

use crate::array::asarray;
use crate::functions::args::{any, data_of, not, scalar_type_name, type_name};
use crate::masks::{Mask, getmaskarray, is_structured};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Iterator returned by [`ndenumerate`] and [`ndenumerate_all`].
#[derive(Clone, Debug)]
pub struct MaNdEnumerate {
    data: NdArray,
    mask: NdArray,
    positions: NdIndex,
    compressed: bool,
}

/// All elements that are not masked, with their positions, in C order. A record counts as masked
/// if any of its fields is.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::ndenumerate};
/// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[false, true], [true, false]])?;
/// let mut found = Vec::new();
/// for element in ndenumerate(&x)? {
///     let (position, value) = element?;
///     found.push((position.to_vec(), value.item::<i64>()?));
/// }
/// assert_eq!(found, [(vec![0, 0], Some(1)), (vec![1, 1], Some(4))]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn ndenumerate(a: impl Into<MaArg>) -> Result<MaNdEnumerate> {
    let mut out = ndenumerate_all(a)?;
    out.compressed = true;
    Ok(out)
}

/// `np.ma.ndenumerate(a, compressed=False)`: like [`ndenumerate`], but with
/// [`MASKED`](crate::MASKED) in the place of masked elements.
pub fn ndenumerate_all(a: impl Into<MaArg>) -> Result<MaNdEnumerate> {
    let a = a.into();
    let data = data_of(&a)?;
    let positions = ndindex(Dims::from_slice(data.shape()));
    Ok(MaNdEnumerate { mask: getmaskarray(a)?, data, positions, compressed: false })
}

impl MaNdEnumerate {
    fn element(&self, position: &[usize]) -> Result<Option<MaskedValue>> {
        let index: Vec<Index> = position.iter().map(|&i| Index::Int(i as isize)).collect();
        if !truth_value(&self.mask.index(&index)?)? {
            return Ok(Some(MaskedValue::Value(self.data.index(&index)?.copy()?)));
        }
        Ok((!self.compressed).then_some(MaskedValue::Masked))
    }
}

impl Iterator for MaNdEnumerate {
    type Item = Result<(Dims, MaskedValue)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let position = self.positions.next()?;
            if let Some(value) = self.element(&position).transpose() {
                return Some(value.map(|value| (position, value)));
            }
        }
    }
}

/// `a.size`, which lists and numbers do not have.
fn size_of(a: &MaArg) -> Result<usize> {
    if a.array_dtype().is_none() {
        bail!(Attribute, "'{}' object has no attribute 'size'", type_name(a, false));
    }
    Ok(data_of(a)?.size())
}

/// The positions of the first and the last unmasked element in the flattened array, `None` if all
/// are masked. Without masked elements NumPy does not look at the size: the last position in an
/// empty array is -1.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::flatnotmasked_edges};
/// let x = MaskedArray::with_mask([0, 1, 2, 3], [true, false, false, true])?;
/// assert_eq!(flatnotmasked_edges(&x)?.unwrap().to_vec::<i64>()?, [1, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn flatnotmasked_edges(a: impl Into<MaArg>) -> Result<Option<NdArray>> {
    let a = a.into();
    let mask = match a.mask() {
        Mask::Array(mask) if any(&mask)? => mask,
        _ => return Ok(Some(NdArray::from([0, size_of(&a)? as i64 - 1]))),
    };
    let unmasked = not(&mask)?.ravel()?.nonzero()?.swap_remove(0);
    if unmasked.size() == 0 {
        return Ok(None);
    }
    Ok(Some(unmasked.i([0, -1])?))
}

/// Result of [`notmasked_edges`].
#[derive(Clone, Debug)]
pub enum NotMaskedEdges {
    /// Without an axis, or for a vector: the result of [`flatnotmasked_edges`].
    Flat(Option<NdArray>),
    /// Along an axis: for each dimension of the array, the positions of the first and of the last
    /// unmasked elements. These are to be used together as an index. Parts of the array in which
    /// everything is masked do not occur.
    Axis { first: Vec<NdArray>, last: Vec<NdArray> },
}

/// The positions of the first and last unmasked elements along an axis, or in the flattened
/// array.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::{NotMaskedEdges, notmasked_edges}};
/// let x = MaskedArray::with_mask([[1, 2, 3], [4, 5, 6]], [[true, false, false], [false; 3]])?;
/// let NotMaskedEdges::Axis { first, last } = notmasked_edges(&x, 1)? else { panic!() };
/// assert_eq!((first[0].to_vec::<i64>()?, first[1].to_vec::<i64>()?), (vec![0, 1], vec![1, 0]));
/// assert_eq!(last[1].to_vec::<i64>()?, [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn notmasked_edges(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NotMaskedEdges> {
    let (a, axis) = (asarray(a)?, axis.into());
    if axis.is_none() || a.ndim() == 1 {
        return Ok(NotMaskedEdges::Flat(flatnotmasked_edges(a)?));
    }
    let mask = getmaskarray(&a)?;
    let (mut first, mut last) = (Vec::new(), Vec::new());
    if a.ndim() == 0 {
        return Ok(NotMaskedEdges::Axis { first, last });
    }
    let masks = stack(&vec![mask; a.ndim()], 0)?;
    let positions = MaskedArray::with_mask(indices(a.shape())?, masks)?;
    for i in 0..a.ndim() {
        let along = positions.i(i as isize)?.into_array()?;
        first.push(compressed(along.min(axis.clone())?)?);
        last.push(compressed(along.max(axis.clone())?)?);
    }
    Ok(NotMaskedEdges::Axis { first, last })
}

/// `v.compressed()`, which scalars do not have.
fn compressed(v: MaskedValue) -> Result<NdArray> {
    if let MaskedValue::Value(v) = &v
        && v.ndim() == 0
    {
        bail!(Attribute, "'{}' object has no attribute 'compressed'", scalar_type_name(v.dtype(), true));
    }
    v.into_array()?.compressed()
}

/// `slice(start, stop)`
fn slice(start: usize, stop: usize) -> Slice {
    Slice { start: Some(start as isize), stop: Some(stop as isize), step: None }
}

/// The runs of the wanted value in a mask without fields.
fn runs(mask: &NdArray, wanted: bool) -> Result<Vec<Slice>> {
    let mask = mask.ravel()?.to_vec::<bool>()?;
    let mut out = Vec::new();
    let mut start = 0;
    for run in mask.chunk_by(|a, b| a == b) {
        if run[0] == wanted {
            out.push(slice(start, start + run.len()));
        }
        start += run.len();
    }
    Ok(out)
}

/// The runs of unmasked elements in the flattened array. A record counts as masked if any of its
/// fields is.
///
/// ```
/// use rustynumpy_core::Slice;
/// use rustynumpy_ma::{MaskedArray, extras::flatnotmasked_contiguous};
/// let x = MaskedArray::with_mask([1, 2, 3, 4], [false, true, false, false])?;
/// assert_eq!(flatnotmasked_contiguous(&x)?, [Slice::from(0..1), Slice::from(2..4)]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn flatnotmasked_contiguous(a: impl Into<MaArg>) -> Result<Vec<Slice>> {
    let a = a.into();
    match a.mask() {
        Mask::NoMask => Ok(vec![slice(0, size_of(&a)?)]),
        Mask::Array(mask) if is_structured(mask.dtype()) => {
            let mask = mask.ravel()?;
            let any = (0..mask.size() as isize).map(|i| truth_value(&mask.i(i)?));
            runs(&NdArray::from_vec(any.collect::<Result<Vec<bool>>>()?), false)
        }
        Mask::Array(mask) => runs(&mask, false),
    }
}

/// Result of [`notmasked_contiguous`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotMaskedContiguous {
    /// Without an axis, or for a vector: the result of [`flatnotmasked_contiguous`].
    Flat(Vec<Slice>),
    /// Along an axis of a matrix: the runs in each row or column.
    Axis(Vec<Vec<Slice>>),
}

/// The runs of unmasked elements along an axis of a matrix, or in the flattened array.
pub fn notmasked_contiguous(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
) -> Result<NotMaskedContiguous> {
    let a = asarray(a)?;
    if a.ndim() > 2 {
        bail!(NotImplemented, "Currently limited to at most 2D array.");
    }
    let axis = match axis.into() {
        Axis::One(axis) if a.ndim() != 1 => axis,
        Axis::Many(_) if a.ndim() != 1 => {
            bail!(Type, "can only concatenate tuple (not \"int\") to tuple")
        }
        _ => return Ok(NotMaskedContiguous::Flat(flatnotmasked_contiguous(a)?)),
    };
    if !(-2..2).contains(&axis) {
        bail!(Index, "list assignment index out of range");
    }
    let other = (axis + 1).rem_euclid(2) as usize;
    let Some(&lanes) = a.shape().get(other) else { bail!(Index, "tuple index out of range") };
    let mut out = Vec::with_capacity(lanes);
    for i in 0..lanes {
        let mut index = [Index::Slice(Slice::default()), Index::Slice(Slice::default())];
        index[other] = Index::Int(i as isize);
        out.push(flatnotmasked_contiguous(a.index(&index)?)?);
    }
    Ok(NotMaskedContiguous::Axis(out))
}

/// `_ezclump`: the runs of the wanted value, with the errors for masks that are no list of truth
/// values.
fn clumps(mask: &NdArray, wanted: bool) -> Result<Vec<Slice>> {
    if mask.ndim() == 0 {
        if !wanted {
            // The inverted mask is a scalar.
            bail!(Index, "invalid index to scalar variable.");
        }
        bail!(Index, "too many indices for array: array is 0-dimensional, but 1 were indexed");
    }
    if is_structured(mask.dtype()) {
        if !wanted {
            not(mask)?;
        }
        let mask = mask.ravel()?;
        umath::bitwise_xor(&mask.i(s![1..])?, &mask.i(s![..-1])?)?;
    }
    if mask.size() == 0 {
        bail!(Index, "index 0 is out of bounds for axis 0 with size 0");
    }
    runs(mask, wanted)
}

/// The runs of unmasked elements in the flattened array. Except for errors, which arrays without
/// elements are, this is [`flatnotmasked_contiguous`].
pub fn clump_unmasked(a: impl Into<MaArg>) -> Result<Vec<Slice>> {
    let a = a.into();
    match a.mask() {
        Mask::NoMask => Ok(vec![slice(0, size_of(&a)?)]),
        Mask::Array(mask) => clumps(&mask, false),
    }
}

/// The runs of masked elements in the flattened array. An array without elements is an error if it
/// has a mask.
///
/// ```
/// use rustynumpy_core::Slice;
/// use rustynumpy_ma::{MaskedArray, extras::clump_masked};
/// let x = MaskedArray::with_mask([1, 2, 3, 4], [false, true, false, false])?;
/// assert_eq!(clump_masked(&x)?, [Slice::from(1..2)]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn clump_masked(a: impl Into<MaArg>) -> Result<Vec<Slice>> {
    match a.into().mask() {
        Mask::NoMask => Ok(Vec::new()),
        Mask::Array(mask) => clumps(&mask, true),
    }
}
