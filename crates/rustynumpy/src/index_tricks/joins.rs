//! `np.r_` and `np.c_`.

use super::Points;
use crate::args::{Operand, Value};
use crate::creation::{arange_of, with_ndmin};
use crate::error::Result;
use crate::{Array, ArrayView, IntoRange, RangeItem, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::flags::Casting;
use std::ops::Range;

/// What [`np::r_`](r_) and [`np::c_`](c_) join: an array, a number, a `bool`, a range as for
/// [`np::arange`](crate::arange), or [`np::points`](crate::points).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be a part of an array",
    label = "expected an array, a number, `start..stop`, or `(start, stop, step)`"
)]
pub trait Piece {
    #[doc(hidden)]
    fn piece(&self) -> engine::Result<Operand<'_>>;
}

/// The arguments of [`np::r_`](r_) and [`np::c_`](c_): a tuple of up to 8 different things, a slice, a
/// `Vec` or a `[T; N]`, or a single range.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of parts for an array",
    label = "expected a tuple of arrays, numbers and ranges: `(0, &a, 1..4)`"
)]
pub trait Pieces {
    #[doc(hidden)]
    fn pieces(&self) -> engine::Result<Vec<Operand<'_>>>;
}

#[diagnostic::do_not_recommend]
impl<T: Value> Piece for T {
    fn piece(&self) -> engine::Result<Operand<'_>> {
        Ok(self.value())
    }
}

impl<T: RangeItem + Clone> Piece for Range<T> {
    fn piece(&self) -> engine::Result<Operand<'_>> {
        Ok(Operand::View(arange_of(self.clone().into_range())?.0))
    }
}

impl Piece for Points {
    fn piece(&self) -> engine::Result<Operand<'_>> {
        let points = crate::linspace(&self.start, &self.stop, self.num)?;
        Ok(Operand::View(points.0))
    }
}

impl<A: RangeItem + Clone, B: RangeItem + Clone> Piece for (A, B) {
    fn piece(&self) -> engine::Result<Operand<'_>> {
        Ok(Operand::View(arange_of(self.clone().into_range())?.0))
    }
}

impl<A: RangeItem + Clone, B: RangeItem + Clone, C: RangeItem + Clone> Piece for (A, B, C) {
    fn piece(&self) -> engine::Result<Operand<'_>> {
        Ok(Operand::View(arange_of(self.clone().into_range())?.0))
    }
}

impl<P: Piece> Pieces for [P] {
    fn pieces(&self) -> engine::Result<Vec<Operand<'_>>> {
        self.iter().map(P::piece).collect()
    }
}

macro_rules! lists_of_pieces {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> Pieces for $t {
            fn pieces(&self) -> engine::Result<Vec<Operand<'_>>> {
                self[..].pieces()
            }
        }
    )*};
}

lists_of_pieces! {
    [P: Piece] &[P];
    [P: Piece] Vec<P>;
    [P: Piece] &Vec<P>;
    [P: Piece, const N: usize] [P; N];
    [P: Piece, const N: usize] &[P; N];
}

impl<T: RangeItem + Clone> Pieces for Range<T> {
    fn pieces(&self) -> engine::Result<Vec<Operand<'_>>> {
        Ok(vec![self.piece()?])
    }
}

impl Pieces for Points {
    fn pieces(&self) -> engine::Result<Vec<Operand<'_>>> {
        Ok(vec![self.piece()?])
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: Piece),*> Pieces for ($($T,)*) {
            fn pieces(&self) -> engine::Result<Vec<Operand<'_>>> {
                Ok(vec![$(self.$i.piece()?),*])
            }
        }
    )*};
}

tuples! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
    (A 0 B 1 C 2 D 3 E 4)
    (A 0 B 1 C 2 D 3 E 4 F 5)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7)
}

/// `np.r_[...]`: joins numbers, arrays and ranges along the first axis.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array([10, 20]);
/// assert_eq!(np::r_((0, &x, 1..4))?, [0, 10, 20, 1, 2, 3]);
/// assert_eq!(np::r_(((0, 10, 5), np::points(0, 1, 3)))?, [0.0, 5.0, 0.0, 0.5, 1.0]);
///
/// // Where a new group begins: np.r_[True, a[1:] != a[:-1]]
/// let a = np::array([3, 3, 5, 5, 5, 8]);
/// let starts = np::r_((true, a.get(1..)?.not_equal(a.get(..-1)?)))?;
/// assert_eq!(np::flatnonzero(&starts)?, [0, 2, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Ranges are what [`np::arange`](crate::arange) accepts, and `5j` in Python is
/// [`np::points`](crate::points). The strings that `np.r_` accepts do not exist here:
/// [`np::concatenate`](crate::concatenate) and [`np::stack`](crate::stack) have an axis.
///
/// # Errors
/// If the arrays do not have the same shape, except along the first axis, or no common dtype.
#[track_caller]
pub fn r_(items: impl Pieces) -> Result<Array> {
    Ok(join(items.pieces()?, 0, |piece| with_ndmin(&piece, 1))?)
}

/// `np.c_[...]`: joins numbers, arrays and ranges as columns: along the last axis, after arrays with
/// one dimension have become matrices with one column.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::c_((0..3, [7, 8, 9]))?, [[0, 7], [1, 8], [2, 9]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The items are the same as for [`np::r_`](r_).
///
/// # Errors
/// If the arrays do not have the same shape, except along the last axis, or no common dtype.
#[track_caller]
pub fn c_(items: impl Pieces) -> Result<Array> {
    Ok(join(items.pieces()?, -1, |piece| match piece.ndim() {
        0 | 1 => piece.reshaped(&[-1, 1]),
        _ => Ok(piece),
    })?)
}

/// Joins arrays along an axis, after each of them got the shape that it needs.
fn join(
    pieces: Vec<Operand<'_>>,
    axis: isize,
    shaped: impl for<'a> Fn(ArrayView<'a>) -> engine::Result<ArrayView<'a>>,
) -> engine::Result<Array> {
    if pieces.is_empty() {
        return Err(Error::value("need at least one array to concatenate"));
    }
    let dtype = calls::result_type(&pieces)?;
    let pieces = pieces.into_iter().map(|piece| {
        let array = match piece {
            // It has to fit into the dtype that the arrays have.
            Operand::Number(_) => {
                let mut array = Array::zeroed(&[], &dtype)?;
                calls::assign(&mut *array.elements_mut()?, &piece)?;
                array.0
            }
            piece => piece.into_view(),
        };
        Ok(Operand::View(shaped(array)?))
    });
    let pieces = pieces.collect::<engine::Result<Vec<_>>>()?;
    calls::concatenate(&pieces, Some(axis), Some(&dtype), Casting::Unsafe)
}
