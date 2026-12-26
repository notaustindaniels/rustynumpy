//! `a[...]`: what an index can be, and reading and writing with it.

pub mod advanced;
pub mod at;
mod basic;
pub mod funcs;

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use smallvec::{SmallVec, smallvec};

use self::advanced::Target;
use crate::array::NdArray;
use crate::create::{self, ArrayOpts, IntoArray, Nested};
use crate::error::Result;
use crate::operand::Operand;

/// Product of the lengths up to the first 0, or `None` if that is too large
/// (`PyArray_OverflowMultiplyList`).
fn multiply_list(shape: &[usize]) -> Option<usize> {
    let mut product = 1isize;
    for &n in shape {
        if n == 0 {
            return Some(0);
        }
        product = product.checked_mul(isize::try_from(n).ok()?)?;
    }
    Some(product as usize)
}

/// Fail if there are more elements of this shape than an index can count.
fn check_iteration(shape: &[usize]) -> Result<()> {
    match multiply_list(shape) {
        Some(_) => Ok(()),
        None => crate::bail!(Value, "iterator is too large"),
    }
}

/// One entry of an index such as `a[0, 1:3, ..., mask]`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Index {
    /// A position; negative ones count from the end.
    Int(isize),
    Slice(Slice),
    /// `np.newaxis`
    NewAxis,
    /// `...`
    Ellipsis,
    /// Integers select elements, booleans are a mask.
    Array(NdArray),
    /// Field of a structured array.
    Field(String),
    /// Several fields, as a view.
    Fields(Vec<String>),
}

/// `start:stop:step`
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Slice {
    pub start: Option<isize>,
    pub stop: Option<isize>,
    pub step: Option<isize>,
}

impl Slice {
    /// The same slice with another step.
    pub fn by(mut self, step: isize) -> Slice {
        self.step = Some(step);
        self
    }

    /// First position, step and number of elements for an axis of length `n`
    /// (`PySlice_AdjustIndices`).
    pub fn indices(self, n: usize) -> Result<(isize, isize, usize)> {
        let (n, step) = (n as isize, self.step.unwrap_or(1).max(-isize::MAX));
        if step == 0 {
            crate::bail!(Value, "slice step cannot be zero");
        }
        let clip = |v: Option<isize>, default: isize| {
            let Some(v) = v else { return default };
            let v = if v < 0 { v.saturating_add(n) } else { v };
            if step > 0 { v.clamp(0, n) } else { v.clamp(-1, n - 1) }
        };
        let (start, count) = if step > 0 {
            let (start, stop) = (clip(self.start, 0), clip(self.stop, n));
            (start, if start < stop { (stop - start - 1) / step + 1 } else { 0 })
        } else {
            let (start, stop) = (clip(self.start, n - 1), clip(self.stop, -1));
            (start, if stop < start { (start - stop - 1) / -step + 1 } else { 0 })
        };
        Ok((start, step, count as usize))
    }
}

/// `np.newaxis` in an index: a new axis of length one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NewAxis;

/// `...` in an index: all axes that are not mentioned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ellipsis;

impl From<NewAxis> for Index {
    fn from(_: NewAxis) -> Self {
        Index::NewAxis
    }
}
impl From<Ellipsis> for Index {
    fn from(_: Ellipsis) -> Self {
        Index::Ellipsis
    }
}
impl From<Slice> for Index {
    fn from(s: Slice) -> Self {
        Index::Slice(s)
    }
}
impl From<RangeFull> for Slice {
    fn from(_: RangeFull) -> Self {
        Slice::default()
    }
}
impl From<RangeFull> for Index {
    fn from(_: RangeFull) -> Self {
        Index::Slice(Slice::default())
    }
}
impl From<bool> for Index {
    fn from(v: bool) -> Self {
        Index::Array(NdArray::from_elem(v))
    }
}
impl From<NdArray> for Index {
    fn from(a: NdArray) -> Self {
        Index::Array(a)
    }
}
impl From<&NdArray> for Index {
    fn from(a: &NdArray) -> Self {
        Index::Array(a.clone())
    }
}
impl From<&str> for Index {
    fn from(name: &str) -> Self {
        Index::Field(name.into())
    }
}

macro_rules! from_integers {
    ($($t:ty),*) => {$(
        impl From<$t> for Index {
            fn from(v: $t) -> Self {
                Index::Int(v as isize)
            }
        }
        impl From<Range<$t>> for Slice {
            fn from(r: Range<$t>) -> Self {
                Slice { start: Some(r.start as isize), stop: Some(r.end as isize), step: None }
            }
        }
        impl From<RangeFrom<$t>> for Slice {
            fn from(r: RangeFrom<$t>) -> Self {
                Slice { start: Some(r.start as isize), stop: None, step: None }
            }
        }
        impl From<RangeTo<$t>> for Slice {
            fn from(r: RangeTo<$t>) -> Self {
                Slice { start: None, stop: Some(r.end as isize), step: None }
            }
        }
        impl From<Range<$t>> for Index {
            fn from(r: Range<$t>) -> Self {
                Index::Slice(r.into())
            }
        }
        impl From<RangeFrom<$t>> for Index {
            fn from(r: RangeFrom<$t>) -> Self {
                Index::Slice(r.into())
            }
        }
        impl From<RangeTo<$t>> for Index {
            fn from(r: RangeTo<$t>) -> Self {
                Index::Slice(r.into())
            }
        }
        /// A list of positions: `a[[2, 0]]`.
        impl<const N: usize> From<[$t; N]> for Index {
            fn from(v: [$t; N]) -> Self {
                Index::Array(NdArray::from_vec(v.iter().map(|&x| x as i64).collect()))
            }
        }
        /// A list of positions: `a[[2, 0]]`.
        impl From<Vec<$t>> for Index {
            fn from(v: Vec<$t>) -> Self {
                Index::Array(NdArray::from_vec(v.iter().map(|&x| x as i64).collect()))
            }
        }
    )*};
}
from_integers!(i32, i64, isize, usize);

/// Entries of an index, one for each comma-separated part.
pub type Indices = SmallVec<[Index; 4]>;

/// Everything that can stand between the brackets of `a[...]`: a single entry,
/// the result of [`s!`](crate::s), or the arrays returned by `nonzero`.
pub trait IntoIndex {
    fn into_index(self) -> Indices;
}
impl<T: Into<Index>> IntoIndex for T {
    fn into_index(self) -> Indices {
        smallvec![self.into()]
    }
}
impl<const N: usize> IntoIndex for [Index; N] {
    fn into_index(self) -> Indices {
        self.into_iter().collect()
    }
}
impl IntoIndex for Vec<Index> {
    fn into_index(self) -> Indices {
        self.into_iter().collect()
    }
}
impl IntoIndex for Indices {
    fn into_index(self) -> Indices {
        self
    }
}
impl IntoIndex for &[Index] {
    fn into_index(self) -> Indices {
        self.iter().cloned().collect()
    }
}
impl IntoIndex for &[NdArray] {
    fn into_index(self) -> Indices {
        self.iter().map(Index::from).collect()
    }
}
impl IntoIndex for &Vec<NdArray> {
    fn into_index(self) -> Indices {
        self.as_slice().into_index()
    }
}

/// Build a multi-dimensional index. `a.i(s![0, 1.., ..;2, NewAxis])` is
/// `a[0, 1:, ::2, None]`.
#[macro_export]
macro_rules! s {
    (@ [$($done:expr,)*]) => { [$($done,)*] };
    (@ [$($done:expr,)*] $r:expr; $by:expr, $($rest:tt)*) => {
        $crate::s!(@ [$($done,)*
            $crate::index::Index::Slice($crate::index::Slice::from($r).by($by as isize)),] $($rest)*)
    };
    (@ [$($done:expr,)*] $r:expr; $by:expr) => { $crate::s!(@ [$($done,)*] $r; $by,) };
    (@ [$($done:expr,)*] $r:expr, $($rest:tt)*) => {
        $crate::s!(@ [$($done,)* $crate::index::Index::from($r),] $($rest)*)
    };
    (@ [$($done:expr,)*] $r:expr) => { $crate::s!(@ [$($done,)*] $r,) };
    ($($index:tt)*) => { $crate::s!(@ [] $($index)*) };
}

/// Do all entries select a view (integers, slices, `...`, new axes)?
fn is_basic(index: &[Index]) -> bool {
    !index.iter().any(|i| matches!(i, Index::Array(_) | Index::Field(_) | Index::Fields(_)))
}

impl NdArray {
    /// `a[index]`: a view for integers and slices, a copy for arrays. One integer
    /// for every axis gives a copy of the element without dimensions.
    ///
    /// ```
    /// use rustynumpy_core::{NdArray, s};
    /// let a = NdArray::from_shape_vec([2, 3], vec![1, 2, 3, 4, 5, 6])?;
    /// assert_eq!(a.i(s![1, ..;-1])?.to_vec::<i32>()?, [6, 5, 4]);
    /// assert_eq!(a.i(-1)?.shape(), [3]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn i(&self, index: impl IntoIndex) -> Result<NdArray> {
        self.index(&index.into_index())
    }

    /// `a[index]` for a list of entries: see [`NdArray::i`].
    pub fn index(&self, index: &[Index]) -> Result<NdArray> {
        if is_basic(index) { basic::get(self, index) } else { advanced::get(self, index) }
    }

    /// [`index`](NdArray::index) for Python, where it matters which array owns the memory. If the
    /// dimensions of index arrays had to be moved to their place, the result is a view of the
    /// second array, which has them in front.
    #[doc(hidden)]
    pub fn index_with_base(&self, index: &[Index]) -> Result<(NdArray, Option<NdArray>)> {
        match is_basic(index) {
            true => Ok((basic::get(self, index)?, None)),
            false => advanced::get_with_base(self, index),
        }
    }

    /// A new array for the values of `a[index] = values`, to be filled and assigned as a whole:
    /// only its shape tells which sequences are elements of an array of objects. `None` for other
    /// dtypes and for masks, whose values can have any shape.
    #[doc(hidden)]
    pub fn space_for_values(&self, index: &[Index]) -> Result<Option<NdArray>> {
        Ok(match advanced::target(self, index)? {
            Target::Space(space) => Some(space),
            Target::Any => None,
            Target::View(view) | Target::Element(view) => Some(view.copy()?),
        })
    }

    /// [`i`](NdArray::i) for an index without arrays and field names, but always a view: also one
    /// integer for every axis gives a view of the element.
    pub fn basic_view(&self, index: &[Index]) -> Result<NdArray> {
        if !is_basic(index) {
            crate::bail!(System, "basic_view() with an index that selects a copy");
        }
        basic::view(self, index)
    }

    /// The address of the element `a[index]`, with one integer for each axis.
    pub fn element_ptr(&self, index: &[isize]) -> Result<*mut u8> {
        if index.len() != self.ndim() {
            crate::bail!(System, "element_ptr() with {} of {} integers", index.len(), self.ndim());
        }
        let mut offset = 0;
        for (axis, &i) in index.iter().enumerate() {
            let n = self.shape()[axis] as isize;
            if i < -n || i >= n {
                crate::bail!(Index, "index {i} is out of bounds for axis {axis} with size {n}");
            }
            offset += (if i < 0 { i + n } else { i }) * self.strides()[axis];
        }
        Ok(self.data_ptr().wrapping_offset(offset))
    }

    /// `a[index] = value`. The value is an array, a number or anything else that
    /// `np::array` takes. It is broadcast to the shape of `a[index]`. Arrays are
    /// converted without checks, but plain numbers must fit the dtype.
    pub fn set_i(&self, index: impl IntoIndex, value: impl IntoArray) -> Result<()> {
        self.set_index(&index.into_index(), value)
    }

    /// `a[index] = value` for a list of entries: see [`NdArray::set_i`].
    pub fn set_index(&self, index: &[Index], value: impl IntoArray) -> Result<()> {
        if is_basic(index) {
            return basic::set(self, index, value);
        }
        let value = match (value.as_weak(), value.into_nested()) {
            (Some(v), _) => Operand::Weak(v),
            (_, Nested::Array(a)) => Operand::Array(a),
            (_, list) => {
                self.require_writeable("assignment destination")?;
                match advanced::target(self, index)? {
                    Target::View(view) => return create::assign_value(&view, list),
                    Target::Element(element) => return create::assign_element(&element, &list),
                    Target::Space(space) => {
                        create::assign_value(&space, list)?;
                        Operand::Array(space)
                    }
                    Target::Any => {
                        let dtype = Some(self.dtype().clone());
                        let opts = ArrayOpts { dtype, ..Default::default() };
                        Operand::Array(create::array_with(list, &opts)?)
                    }
                }
            }
        };
        advanced::set(self, index, &value)
    }
}
