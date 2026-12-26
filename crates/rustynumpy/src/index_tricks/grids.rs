//! `np.mgrid` and `np.ogrid`.

use super::along_axis;
use crate::args::{Integer, Number, Operand};
use crate::creation::arange_of;
use crate::error::Result;
use crate::ufunc::{DIVIDE, SUBTRACT, binary};
use crate::{Array, ArrayLike, Arrays, DType, IntoRange, RangeItem, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::Dims;
use std::ops::Range;

/// A number of points with the same distance from each other, from [`np::points`](points).
#[derive(Debug)]
pub struct Points {
    pub(super) start: Operand<'static>,
    pub(super) stop: Operand<'static>,
    pub(super) num: usize,
}

/// `start:stop:5j` in the brackets of `np.mgrid`, `np.ogrid`, `np.r_` and `np.c_`: `num` numbers with
/// the same distance from each other, the last of which is `stop`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::mgrid(np::points(-1, 1, 5))?, [-1.0, -0.5, 0.0, 0.5, 1.0]);
/// assert_eq!(np::r_((np::points(0, 1, 3), 7))?, [0.0, 0.5, 1.0, 7.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Outside of these functions, there is [`np::linspace`](crate::linspace).
pub fn points(start: impl RangeItem, stop: impl RangeItem, num: impl Integer) -> Points {
    Points {
        start: start.into_operand(),
        stop: stop.into_operand(),
        num: num.to_isize().unsigned_abs(),
    }
}

/// The numbers along one axis of [`np::mgrid`](mgrid) and [`np::ogrid`](ogrid): a range as for
/// [`np::arange`](crate::arange), or [`np::points`](points).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an axis of a grid",
    label = "expected `start..stop`, `(start, stop, step)`, or `np::points(start, stop, num)`"
)]
pub trait GridAxis {
    #[doc(hidden)]
    fn into_axis(self) -> Axis;
}

/// The axes of [`np::mgrid`](mgrid) and [`np::ogrid`](ogrid): a tuple of up to 8 ranges, a `Vec` or
/// `[T; N]`, or a single range.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a grid",
    label = "expected a tuple with a range for each axis: `(0..5, 0..3)`",
    note = "a range with a step is a tuple itself: `((0, 10, 2), 0..3)`"
)]
pub trait IntoGrid {
    #[doc(hidden)]
    fn into_grid(self) -> Grid;
}

/// What the traits return, which is not exported.
mod parts {
    use crate::args::Operand;

    /// `start:stop:step`, or `start:stop:num j`
    #[derive(Debug)]
    pub struct Axis {
        pub start: Operand<'static>,
        pub stop: Operand<'static>,
        pub step: Step,
    }

    #[derive(Debug)]
    pub enum Step {
        Distance(Operand<'static>),
        Points(usize),
    }

    #[derive(Debug)]
    #[allow(clippy::large_enum_variant)] // there is one at a time
    pub enum Grid {
        /// `np.mgrid[0:5]`, without a tuple.
        Single(Axis),
        Axes(Vec<Axis>),
    }
}
use parts::{Axis, Grid, Step};

#[diagnostic::do_not_recommend]
impl<R: IntoRange> GridAxis for R {
    fn into_axis(self) -> Axis {
        let [start, stop, step] = self.into_range();
        let number = |number| Operand::Number(Number::Int(number));
        Axis {
            start: start.unwrap_or(number(0)),
            stop: stop.expect("only the others can be left out"),
            step: Step::Distance(step.unwrap_or(number(1))),
        }
    }
}

impl GridAxis for Points {
    fn into_axis(self) -> Axis {
        Axis {
            start: self.start,
            stop: self.stop,
            step: Step::Points(self.num),
        }
    }
}

impl<T: RangeItem> IntoGrid for Range<T> {
    fn into_grid(self) -> Grid {
        Grid::Single(self.into_axis())
    }
}

impl IntoGrid for Points {
    fn into_grid(self) -> Grid {
        Grid::Single(self.into_axis())
    }
}

impl<A: GridAxis> IntoGrid for Vec<A> {
    fn into_grid(self) -> Grid {
        Grid::Axes(self.into_iter().map(A::into_axis).collect())
    }
}

impl<A: GridAxis, const N: usize> IntoGrid for [A; N] {
    fn into_grid(self) -> Grid {
        Grid::Axes(self.into_iter().map(A::into_axis).collect())
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: GridAxis),*> IntoGrid for ($($T,)*) {
            fn into_grid(self) -> Grid {
                Grid::Axes(vec![$(self.$i.into_axis()),*])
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

/// `(stop - start) / step`, as a number if all of them are.
fn quotient(
    start: &Operand<'_>,
    stop: &Operand<'_>,
    step: Operand<'_>,
) -> engine::Result<Operand<'static>> {
    if let (Operand::Number(start), Operand::Number(stop), Operand::Number(step)) =
        (start, stop, &step)
    {
        if step.to_f64() == 0.0 {
            return Err(Error::zero_division("division by zero"));
        }
        let quotient = (stop.to_f64() - start.to_f64()) / step.to_f64();
        return Ok(Operand::Number(Number::Float(quotient)));
    }
    let distance = binary(&SUBTRACT, stop.operand(), start.operand())?;
    Ok(Operand::View(
        binary(&DIVIDE, Operand::Owned(distance.0), step)?.0,
    ))
}

impl Axis {
    /// The number of points, which can be negative.
    fn len(&self) -> engine::Result<isize> {
        match &self.step {
            Step::Points(num) => Ok(*num as isize),
            Step::Distance(step) => {
                let len = quotient(&self.start, &self.stop, step.operand())?;
                Ok(len.asarray().only_item::<f64>()?.ceil() as isize)
            }
        }
    }

    /// What NumPy finds the dtype of the grid with.
    fn operands(&self) -> [Operand<'_>; 3] {
        let step = match &self.step {
            Step::Distance(step) => step.operand(),
            Step::Points(num) => Operand::Number(Number::Float(*num as f64)),
        };
        [self.start.operand(), self.stop.operand(), step]
    }

    /// The coordinates of the points, `len` of them.
    fn coordinates(&self, len: isize, dtype: &DType) -> engine::Result<Array> {
        let numbers = calls::arange(0.0, len as f64, 1.0, dtype)?;
        let step = match &self.step {
            Step::Distance(step) => step.operand(),
            Step::Points(1) => Operand::Number(Number::Int(1)),
            Step::Points(num) => {
                let intervals = Number::Float(*num as f64 - 1.0);
                quotient(&self.start, &self.stop, Operand::Number(intervals))?
            }
        };
        Ok(crate::add(crate::multiply(numbers, step)?, &self.start)?)
    }
}

/// The dtype of a grid, and the coordinates along each axis.
fn coordinates(axes: &[Axis]) -> engine::Result<(DType, Vec<Array>)> {
    // At least as large as the default for integers.
    let mut operands = vec![Operand::Number(Number::Int(0))];
    operands.extend(axes.iter().flat_map(Axis::operands));
    let dtype = calls::result_type(&operands)?;
    let coordinates = axes
        .iter()
        .map(|axis| axis.coordinates(axis.len()?, &dtype));
    Ok((dtype.clone(), coordinates.collect::<engine::Result<_>>()?))
}

/// A grid with only one axis that is not in a tuple.
fn line(axis: Axis) -> engine::Result<Array> {
    match axis.step {
        Step::Distance(step) => arange_of([Some(axis.start), Some(axis.stop), Some(step)]),
        Step::Points(num) => {
            let dtype = calls::result_type(&axis.operands())?;
            axis.coordinates(num as isize, &dtype)
        }
    }
}

/// `np.mgrid[...]`: the coordinates of the points of a grid. There is an array for each axis, and
/// all of them are one array with one more dimension.
///
/// ```
/// # use rustynumpy as np;
/// // y, x = np.mgrid[0:2, 0:3]
/// let [y, x] = np::mgrid((0..2, 0..3))?.unpack::<np::Array, 2>()?;
/// assert_eq!(y, [[0, 0, 0], [1, 1, 1]]);
/// assert_eq!(x, [[0, 1, 2], [0, 1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Each axis is what [`np::arange`](crate::arange) accepts. A number of points, `5j` in Python, is
/// given with [`np::points`](points):
///
/// ```
/// # use rustynumpy as np;
/// // np.mgrid[0:10:4, -1:1:5j]
/// let grid = np::mgrid(((0, 10, 4), np::points(-1, 1, 5)))?;
/// assert_eq!(grid.shape(), [2, 3, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A single range without a tuple is the same as `np::arange`.
///
/// # Errors
/// If a range has a negative length or the step 0, or there is not enough memory.
#[track_caller]
pub fn mgrid(axes: impl IntoGrid) -> Result<Array> {
    let axes = match axes.into_grid() {
        Grid::Single(axis) => return Ok(line(axis)?),
        Grid::Axes(axes) => axes,
    };
    let (dtype, coordinates) = coordinates(&axes)?;
    let mut shape = Dims::from_slice(&[axes.len() as isize]);
    for axis in &axes {
        shape.push(axis.len()?);
    }
    let mut grid = Array::zeroed(&shape, &dtype)?;
    for (i, coordinates) in coordinates.iter().enumerate() {
        grid.set(i, along_axis(coordinates, i, axes.len(), -1)?)?;
    }
    Ok(grid)
}

/// `np.ogrid[...]`: the coordinates of the points of a grid along each axis. The other axes have the
/// length 1, so that the arrays can be broadcast.
///
/// ```
/// # use rustynumpy as np;
/// // y, x = np.ogrid[-1:1:3j, 0:3]
/// let [y, x] = np::ogrid((np::points(-1, 1, 3), 0..3))?.unpack()?;
/// assert_eq!(y, [[-1.0], [0.0], [1.0]]);
/// assert_eq!(x, [[0.0, 1.0, 2.0]]);
/// assert_eq!((y * x).shape(), [3, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The axes are given as for [`np::mgrid`](mgrid).
///
/// # Errors
/// If a range has the step 0, or there is not enough memory.
#[track_caller]
pub fn ogrid(axes: impl IntoGrid) -> Result<Arrays> {
    let axes = match axes.into_grid() {
        Grid::Single(axis) => return Ok(Arrays(vec![line(axis)?])),
        Grid::Axes(axes) => axes,
    };
    let (_, coordinates) = coordinates(&axes)?;
    let grid = coordinates
        .iter()
        .enumerate()
        .map(|(i, coordinates)| along_axis(coordinates, i, axes.len(), -1));
    Ok(Arrays(grid.collect::<engine::Result<_>>()?))
}
