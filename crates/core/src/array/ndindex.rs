//! Iterating over indices, and small questions about arrays
//! (`lib/_index_tricks_impl.py`, `fromnumeric.py`, `numeric.py`).

use smallvec::SmallVec;

use super::NdArray;
use crate::args::{Axis, Dims, IntoShape, normalize_axis_tuple};
use crate::error::Result;
use crate::operand::Operand;
use crate::scalar::Scalar;

/// Iterator over all indices of a shape in C order, see [`ndindex`].
#[derive(Clone, Debug)]
pub struct NdIndex {
    shape: Dims,
    /// `None` when all indices have been returned.
    next: Option<Dims>,
}

/// All indices of an array of the given shape in C order (`np.ndindex`). An empty
/// shape has one index, the empty one.
pub fn ndindex(shape: impl IntoShape) -> NdIndex {
    let shape = shape.into_shape();
    let next = (!shape.contains(&0)).then(|| SmallVec::from_elem(0, shape.len()));
    NdIndex { shape, next }
}

impl Iterator for NdIndex {
    type Item = Dims;

    fn next(&mut self) -> Option<Dims> {
        let current = self.next.take()?;
        let mut following = current.clone();
        for (i, &n) in following.iter_mut().zip(&self.shape).rev() {
            *i += 1;
            if *i < n {
                self.next = Some(following);
                break;
            }
            *i = 0;
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let Some(next) = &self.next else {
            return (0, Some(0));
        };
        // Position of the next index, counted from the end.
        let left = next
            .iter()
            .zip(&self.shape)
            .try_fold(0usize, |left, (&i, &n)| left.checked_mul(n)?.checked_add(n - 1 - i))
            .and_then(|left| left.checked_add(1));
        (left.unwrap_or(usize::MAX), left)
    }
}

/// Iterator over indices and elements, see [`ndenumerate`].
#[derive(Clone, Debug)]
pub struct NdEnumerate {
    array: NdArray,
    index: NdIndex,
}

/// The index and value of every element in C order (`np.ndenumerate`). Values are
/// read when the iterator gets to them.
pub fn ndenumerate(a: &NdArray) -> NdEnumerate {
    NdEnumerate { array: a.clone(), index: ndindex(Dims::from_slice(a.shape())) }
}

impl Iterator for NdEnumerate {
    type Item = (Dims, Result<Scalar>);

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.index.next()?;
        let value = self.array.element(&index).to_scalar();
        Some((index, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.index.size_hint()
    }
}

impl NdArray {
    /// Zero-dimensional view of the element at an index that is within bounds.
    fn element(&self, index: &[usize]) -> NdArray {
        let offset = index.iter().zip(&self.strides).map(|(&i, &s)| i as isize * s).sum();
        self.view_layout(offset, SmallVec::new(), SmallVec::new()).expect("index within bounds")
    }
}

/// Number of axes (`np.ndim`).
pub fn ndim(a: &NdArray) -> usize {
    a.ndim()
}

/// Lengths of the axes (`np.shape`).
pub fn shape(a: &NdArray) -> &[usize] {
    a.shape()
}

/// Number of elements, or for some axes the product of their lengths
/// (`np.size(a, axis)`).
pub fn size(a: &NdArray, axis: impl Into<Axis>) -> Result<usize> {
    let axes = match axis.into() {
        Axis::None => return Ok(a.size()),
        Axis::One(i) => normalize_axis_tuple(&[i], a.ndim(), None, false)?,
        Axis::Many(v) => normalize_axis_tuple(&v, a.ndim(), None, false)?,
    };
    Ok(axes.iter().map(|&i| a.shape()[i]).product())
}

/// Is `x` a plain number rather than an array (`np.isscalar`)? Zero-dimensional
/// arrays are not scalars. NumPy scalars, strings and typed Rust numbers become such
/// arrays in an [`Operand`]; use [`Scalar`] to tell them apart.
pub fn isscalar(x: &Operand) -> bool {
    matches!(x, Operand::Weak(_))
}

/// Can one iterate over `a` (`np.iterable`)? Not over zero-dimensional arrays.
pub fn iterable(a: &NdArray) -> bool {
    a.ndim() > 0
}
