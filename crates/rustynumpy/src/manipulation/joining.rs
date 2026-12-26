//! Joining arrays.

use crate::args::{ArrayList, Casting, IntoAxes, Operand, options::options};
use crate::error::Result;
use crate::{
    Array, ArrayLike, ArrayView, ArrayViewMut, atleast_1d, atleast_2d, atleast_3d, calls, dims_of,
};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

options! {
    /// Options of functions that join arrays, like [`np::concatenate`](crate::concatenate) and
    /// [`np::stack`](crate::stack). An axis can also be given directly.
    Join from axes {
        /// `axis=`: the axis along which the arrays are joined. It is 0 by default.
        axis: axes;
        /// `dtype=`: the dtype of the result.
        dtype: dtype;
        /// `casting=`: how the elements may be converted.
        casting: value(Casting) = Casting::SameKind;
    }
}

/// `np.concatenate(arrays, axis)`: joins arrays along an axis that they have already.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::concatenate([&a, &a], 1)?, [[1, 2, 1, 2], [3, 4, 3, 4]]);
/// assert_eq!(np::concatenate((&a, [[5, 6]]), 0)?, [[1, 2], [3, 4], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `None` as axis, the arrays are flattened first.
///
/// # Errors
/// If the arrays do not have the same shape, except along the axis, or no common dtype.
#[track_caller]
pub fn concatenate(arrays: impl ArrayList, options: impl Into<Join>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(Some(0))?;
    let casting = options.casting.engine();
    Ok(calls::concatenate(
        &arrays.operands(),
        axis,
        options.dtype.get()?,
        casting,
    )?)
}

/// `np.stack(arrays, axis)`: joins arrays of the same shape along a new axis.
///
/// ```
/// # use rustynumpy as np;
/// let rows = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
/// assert_eq!(np::stack(&rows, 0)?, [[1.0, 2.0], [3.0, 4.0]]);
/// assert_eq!(np::stack(([1, 2], [3, 4]), 1)?, [[1, 3], [2, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no arrays, or they have different shapes, or no common dtype.
#[track_caller]
pub fn stack(arrays: impl ArrayList, options: impl Into<Join>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(Some(0))?;
    let arrays: Vec<ArrayView<'_>> = arrays
        .operands()
        .into_iter()
        .map(Operand::into_view)
        .collect();
    let Some(first) = arrays.first() else {
        return Err(Error::value("need at least one array to stack"))?;
    };
    if arrays.iter().any(|array| array.shape() != first.shape()) {
        return Err(Error::value("all input arrays must have the same shape"))?;
    }
    let axis = normalize_axis(axis.unwrap_or(0), first.ndim() + 1)?;
    let mut shape = dims_of(first.shape());
    shape.insert(axis, 1);
    let expanded: Vec<ArrayView<'_>> = arrays
        .iter()
        .map(|array| array.reshaped(&shape))
        .collect::<engine::Result<_>>()?;
    let operands: Vec<Operand<'_>> = expanded.iter().map(Operand::Borrowed).collect();
    let (dtype, casting) = (options.dtype.get()?, options.casting.engine());
    Ok(calls::concatenate(
        &operands,
        Some(axis as isize),
        dtype,
        casting,
    )?)
}

/// Another name of [`np::concatenate`](concatenate).
pub use self::concatenate as concat;

/// `np.hstack(arrays)`: joins arrays horizontally, which means along the second axis. Arrays with
/// one dimension are joined along the first one.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::hstack(([1, 2], [3]))?, [1, 2, 3]);
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::hstack((&a, &a))?, [[1, 2, 1, 2], [3, 4, 3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn hstack(arrays: impl ArrayList) -> Result<Array> {
    let arrays: Vec<ArrayView<'_>> = arrays.views().into_iter().map(atleast_1d).collect();
    let axis = match arrays.first() {
        Some(first) if first.ndim() == 1 => 0,
        _ => 1,
    };
    concatenate(&arrays, axis)
}

/// `np.vstack(arrays)`: joins arrays vertically, which means along the first axis. Arrays with
/// one dimension are rows.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::vstack(([1, 2], [[3, 4], [5, 6]]))?, [[1, 2], [3, 4], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[doc(alias = "row_stack")]
#[track_caller]
pub fn vstack(arrays: impl ArrayList) -> Result<Array> {
    let arrays: Vec<ArrayView<'_>> = arrays.views().into_iter().map(atleast_2d).collect();
    concatenate(&arrays, 0)
}

/// `np.dstack(arrays)`: joins arrays along the third axis. The shapes `(m, n)` and `(n,)` count as
/// `(m, n, 1)` and `(1, n, 1)`.
///
/// ```
/// # use rustynumpy as np;
/// let (red, green, blue) = (np::zeros((4, 6), ())?, np::ones((4, 6), ())?, np::ones((4, 6), ())?);
/// assert_eq!(np::dstack((&red, &green, &blue))?.shape(), [4, 6, 3]);
/// assert_eq!(np::dstack(([1, 2], [3, 4]))?, [[[1, 3], [2, 4]]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn dstack(arrays: impl ArrayList) -> Result<Array> {
    let arrays: Vec<ArrayView<'_>> = arrays.views().into_iter().map(atleast_3d).collect();
    concatenate(&arrays, 2)
}

/// `np.column_stack(arrays)`: joins the columns of matrices. Arrays with one dimension are single
/// columns.
///
/// ```
/// # use rustynumpy as np;
/// let (x, y) = (np::array([1, 2, 3]), np::array([10, 20, 30]));
/// assert_eq!(np::column_stack([&x, &y])?, [[1, 10], [2, 20], [3, 30]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn column_stack(arrays: impl ArrayList) -> Result<Array> {
    let columns = arrays.views().into_iter().map(|array| match array.ndim() {
        0 | 1 => atleast_2d(array).t(),
        _ => array,
    });
    concatenate(&columns.collect::<Vec<_>>(), 1)
}

/// What [`np::block`](block) puts together: an array or a number, or a list of these, or a list of
/// lists, and so on. If the types of the blocks differ, use tuples instead of lists.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no block of an array",
    label = "expected arrays or numbers in nested lists or tuples"
)]
pub trait Blocks {
    #[doc(hidden)]
    fn blocks(&self) -> Nested<'_>;
}

/// Arrays in nested lists.
#[doc(hidden)]
#[derive(Debug)]
pub enum Nested<'a> {
    Array(ArrayView<'a>),
    List(Vec<Nested<'a>>),
}

impl<B: Blocks + ?Sized> Blocks for &B {
    fn blocks(&self) -> Nested<'_> {
        (**self).blocks()
    }
}

macro_rules! single_blocks {
    ($($t:ty)*) => {$(
        impl Blocks for $t {
            fn blocks(&self) -> Nested<'_> {
                Nested::Array(self.asarray())
            }
        }
    )*};
}

single_blocks! {
    Array ArrayView<'_> ArrayViewMut<'_> str String
    i8 i16 i32 i64 isize u8 u16 u32 u64 usize
    f32 f64 crate::float16 crate::complex64 crate::complex128
}

macro_rules! lists_of_blocks {
    ($([$($n:tt)*] $t:ty;)*) => {$(
        impl<B: Blocks, $($n)*> Blocks for $t {
            fn blocks(&self) -> Nested<'_> {
                Nested::List(self.iter().map(B::blocks).collect())
            }
        }
    )*};
}

lists_of_blocks! {
    [] [B];
    [] Vec<B>;
    [const N: usize] [B; N];
}

macro_rules! tuples_of_blocks {
    ($(($($B:ident $i:tt)*))*) => {$(
        impl<$($B: Blocks),*> Blocks for ($($B,)*) {
            fn blocks(&self) -> Nested<'_> {
                Nested::List(vec![$(self.$i.blocks()),*])
            }
        }
    )*};
}

tuples_of_blocks! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
    (A 0 B 1 C 2 D 3 E 4)
    (A 0 B 1 C 2 D 3 E 4 F 5)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7)
}

/// `np.block(arrays)`: puts a large array together from blocks. The innermost lists are rows of
/// blocks, and what is around them puts these rows below each other.
///
/// ```
/// # use rustynumpy as np;
/// let (a, b) = (np::array([[1, 1], [1, 1]]), np::array([[2], [2]]));
/// let (c, d) = (np::array([[3, 3]]), np::array([[4]]));
/// assert_eq!(np::block([[&a, &b], [&c, &d]])?, [[1, 1, 2], [1, 1, 2], [3, 3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Tuples can hold blocks of different types, like numbers and views. Lists of numbers are lists of
/// blocks here, as in Python, and not arrays.
///
/// ```
/// # use rustynumpy as np;
/// # let (b, c) = (np::array([[2], [2]]), np::array([[3, 3]]));
/// assert_eq!(np::block(((c.t(), &b), (5, 6)))?, [[3, 2], [3, 2], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a list is empty, the lists are not equally deep, or the shapes of the blocks do not fit
/// together.
#[track_caller]
pub fn block(arrays: impl Blocks) -> Result<Array> {
    let blocks = arrays.blocks();
    let (first, ndim) = bottom(&blocks, &[])?;
    if first.last() == Some(&None) {
        return Err(Error::value(format!(
            "List at {} cannot be empty",
            place_text(&first)
        )))?;
    }
    let depth = first.len();
    match join_blocks(&blocks, depth, ndim.max(depth))? {
        array if depth == 0 => array.copy(),
        array => Ok(array.into_owned()),
    }
}

/// Where the first array is in the nested lists, and the largest number of dimensions
/// (`_block_check_depths_match`). If a list is empty, this is the place where an array should be,
/// with `None` at the end.
fn bottom(
    blocks: &Nested<'_>,
    place: &[Option<usize>],
) -> engine::Result<(Vec<Option<usize>>, usize)> {
    let items = match blocks {
        Nested::Array(array) => return Ok((place.to_vec(), array.ndim())),
        Nested::List(items) => items,
    };
    let inside = |i| [place, &[i]].concat();
    let mut found: Option<(Vec<Option<usize>>, usize)> = None;
    for (i, item) in items.iter().enumerate() {
        let (next, ndim) = bottom(item, &inside(Some(i)))?;
        found = Some(match found {
            None => (next, ndim),
            Some((first, _)) if next.len() != first.len() => {
                return Err(Error::value(format!(
                    "List depths are mismatched. First element was at depth {}, but there is an \
                     element at depth {} ({})",
                    first.len(),
                    next.len(),
                    place_text(&next)
                )));
            }
            Some((_, most)) if next.last() == Some(&None) => (next, ndim.max(most)),
            Some((first, most)) => (first, ndim.max(most)),
        });
    }
    Ok(found.unwrap_or_else(|| (inside(None), 0)))
}

/// `arrays[1][0]`
fn place_text(place: &[Option<usize>]) -> String {
    let indices = place.iter().flatten().map(|i| format!("[{i}]"));
    std::iter::once("arrays".to_owned())
        .chain(indices)
        .collect()
}

/// `depth` is the number of lists around each array.
fn join_blocks<'a>(
    blocks: &Nested<'a>,
    depth: usize,
    ndim: usize,
) -> engine::Result<ArrayView<'a>> {
    match blocks {
        Nested::Array(array) => with_ndim(array, ndim),
        Nested::List(items) => {
            let parts: Vec<ArrayView<'_>> = items
                .iter()
                .map(|item| join_blocks(item, depth - 1, ndim))
                .collect::<engine::Result<_>>()?;
            Ok(concatenate(&parts, -(depth as isize))?.into())
        }
    }
}

/// `np.array(array, ndmin=ndim, copy=None)`: with axes of length 1 in front.
pub(super) fn with_ndim<'a>(array: &ArrayView<'a>, ndim: usize) -> engine::Result<ArrayView<'a>> {
    let mut shape = dims_of(array.shape());
    while shape.len() < ndim {
        shape.insert(0, 1);
    }
    array.reshaped(&shape)
}

/// `np.append(arr, values, axis)`: a new array with values at the end. Without an axis (`()`),
/// both are flattened first.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::append([1, 2], [3, 4], ())?, [1, 2, 3, 4]);
/// assert_eq!(np::append([[1, 2]], [[3, 4]], 0)?, [[1, 2], [3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This copies the whole array. To collect values one by one, use a `Vec`, and make an array of
/// it at the end.
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn append(arr: impl ArrayLike, values: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let (arr, values) = (arr.asarray(), values.asarray());
    match axis.into_axes().one(None)? {
        None => concatenate((arr.ravel()?, values.ravel()?), 0),
        Some(axis) => concatenate((arr, values), axis),
    }
}
