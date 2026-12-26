//! Functions of neighbours: derivatives, integrals and interpolation.

use crate::args::options::options;
use crate::args::{AxisValues, ForAxes, Number, Single, along, distinct_axes};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Arrays, Casting, Kind, calls};
use crate::{complex128, float64, pi};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

options! {
    /// Options of [`np::gradient`](crate::gradient) and [`np::gradients`](crate::gradients). The
    /// spacing can also be given directly.
    Gradient from per_axis(spacing) {
        /// `*varargs`: the distance between neighbours, which is 1 by default, or an array with
        /// the coordinate of each element along the axis. For several axes, this is one distance
        /// for all of them, or a tuple with one entry for each.
        spacing: per_axis;
        /// `axis=`: the axes along which to take the derivatives.
        axis: axes;
        /// `edge_order=`: 1 or 2, for how accurate the derivatives are at both ends.
        edge_order: integer = 1;
    }
}

/// `np.gradient(f, spacing, axis, edge_order)` for a single axis: the derivative, calculated from the
/// neighbours on both sides.
///
/// ```
/// # use rustynumpy as np;
/// let f = np::array([1.0, 2.0, 4.0, 7.0, 11.0]);
/// assert_eq!(np::gradient(&f, ())?, [1.0, 1.5, 2.5, 3.5, 4.0]);
/// assert_eq!(np::gradient(&f, 0.5)?, [2.0, 3.0, 5.0, 7.0, 8.0]); // the distance is 0.5
///
/// let x = np::array([0, 1, 3]); // the places where the values are
/// assert_eq!(np::gradient(&x * &x, &x)?, [1, 2, 4]);
///
/// let image = np::array([[1, 2, 6], [3, 4, 5]]);
/// let horizontal = np::Gradient::new().axis(1);
/// assert_eq!(np::gradient(&image, horizontal)?, [[1.0, 2.5, 4.0], [1.0, 1.0, 1.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If the array has more than one axis, the option `axis` is needed. For the derivatives along
/// several axes, there is [`np::gradients`](gradients).
///
/// # Errors
/// If it is not clear which axis is meant, the array is too small, or the number of coordinates
/// is wrong.
#[track_caller]
pub fn gradient(f: impl ArrayLike, options: impl Into<Gradient>) -> Result<Array> {
    let (f, options) = (f.asarray(), options.into());
    let count = options.axis.list().map_or(f.ndim(), <[isize]>::len);
    if count != 1 {
        return Err(Error::type_(format!(
            "np::gradient is for one axis, not {count}: use np::Gradient::new().axis(..), or \
             np::gradients, which returns an array for each axis"
        )))?;
    }
    let mut gradients = all_gradients(&f, options)?;
    Ok(gradients.pop().expect("one for the axis"))
}

/// `np.gradient(f, spacing, axis, edge_order)`: the derivatives along each axis, or along the given
/// ones.
///
/// ```
/// # use rustynumpy as np;
/// let f = np::array([[0, 1, 9], [0, 2, 18]]);
/// let [vertical, horizontal] = np::gradients(&f, ())?.unpack()?;
/// assert_eq!(vertical, [[0, 1, 9], [0, 1, 9]]);
/// assert_eq!(horizontal, [[1.0, 4.5, 8.0], [2.0, 9.0, 16.0]]);
///
/// // A distance of 2 along the first axis, and coordinates along the second one.
/// let x = np::array([0, 1, 3]);
/// let [vertical, horizontal] = np::gradients(&f, (2, &x))?.unpack()?;
/// assert_eq!(vertical, [[0.0, 0.5, 4.5], [0.0, 0.5, 4.5]]);
/// assert_eq!(horizontal, [[1, 2, 4], [2, 4, 8]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: [`Gradient`].
///
/// # Errors
/// If the array is too small, or the numbers of axes, distances or coordinates do not fit
/// together.
#[track_caller]
pub fn gradients(f: impl ArrayLike, options: impl Into<Gradient>) -> Result<Arrays> {
    Ok(Arrays(all_gradients(&f.asarray(), options.into())?))
}

fn all_gradients(f: &ArrayView<'_>, options: Gradient) -> engine::Result<Vec<Array>> {
    let axes = match options.axis.list() {
        Some(axes) => distinct_axes(axes, f.ndim(), None)?,
        None => (0..f.ndim()).collect(),
    };
    let spacing = match options.spacing.map(|AxisValues(values)| values) {
        None => vec![Single::Number(Number::Float(1.0)); axes.len()],
        Some(ForAxes::All(spacing)) if spacing.asarray().ndim() == 0 => vec![spacing; axes.len()],
        Some(ForAxes::All(spacing)) => vec![spacing],
        Some(ForAxes::Each(spacing)) => match &spacing[..] {
            [one] if one.asarray().ndim() == 0 => vec![one.clone(); axes.len()],
            _ => spacing,
        },
    };
    if spacing.len() != axes.len() {
        return Err(Error::type_("invalid number of arguments"));
    }
    let lengths = axes.iter().map(|&axis| f.shape()[axis]);
    let spacing: Vec<Spacing> = spacing
        .into_iter()
        .zip(lengths)
        .map(|(spacing, len)| Spacing::new(spacing, len))
        .collect::<engine::Result<_>>()?;
    if options.edge_order > 2 {
        return Err(Error::value("'edge_order' greater than 2 not supported"));
    }

    let mut f = f.clone();
    let kind = f.dtype().kind();
    let dtype = match kind {
        Kind::Datetime => {
            // Differences of dates can be added, dates cannot.
            f = f.view_as(f.dtype().typestr().replace('M', "m").as_str())?;
            f.dtype()
        }
        Kind::Timedelta | Kind::Float | Kind::Complex => f.dtype(),
        _ => {
            if kind.is_integer() {
                // The differences of integers could overflow.
                f = f.astype(float64)?.into();
            }
            float64
        }
    };
    let derivatives = axes.iter().zip(&spacing).map(|(&axis, spacing)| {
        if (f.shape()[axis] as isize) < options.edge_order + 1 {
            return Err(Error::value(
                "Shape of array too small to calculate a numerical gradient, at least \
                 (edge_order + 1) elements are required.",
            ));
        }
        let mut derivative = Array::zeroed(&f.raw().shape, &dtype)?;
        differentiate(&f, axis, spacing, options.edge_order, &mut derivative)?;
        Ok(derivative)
    });
    derivatives.collect()
}

/// The distances between neighbours along one axis.
enum Spacing {
    /// A number or an array without dimensions.
    Even(Single),
    Uneven(Array),
}

impl Spacing {
    fn new(spacing: Single, len: usize) -> engine::Result<Spacing> {
        let coordinates = spacing.asarray();
        match *coordinates.shape() {
            [] => return Ok(Spacing::Even(spacing)),
            [n] if n == len => {}
            [_] => {
                return Err(Error::value(
                    "when 1d, distances must match the length of the corresponding dimension",
                ));
            }
            _ => return Err(Error::value("distances must be either scalars or 1d")),
        }
        let distances = match coordinates.dtype().kind().is_integer() {
            true => crate::diff(coordinates.astype(float64)?, ())?,
            false => crate::diff(coordinates, ())?,
        };
        let first = distances.get(0)?.into_owned();
        Ok(match crate::equal(&distances, &first)?.all(())?.truth()? {
            true => Spacing::Even(Single::Array(first)),
            false => Spacing::Uneven(distances),
        })
    }
}

/// The derivative of second order inside, and of the wanted order at both ends.
fn differentiate(
    f: &ArrayView<'_>,
    axis: usize,
    spacing: &Spacing,
    edge_order: isize,
    derivative: &mut Array,
) -> Result<()> {
    let at = |place: isize| f.get(along(axis, place));
    let first_half = f.get(along(axis, ..-2))?;
    let second_half = f.get(along(axis, 2..))?;
    // The distances at the first and the last element.
    let (first, last) = match spacing {
        Spacing::Even(distance) => {
            let difference = crate::subtract(second_half, first_half)?;
            let inside = crate::divide(difference, scaled(2.0, distance)?)?;
            derivative.set(along(axis, 1..-1), inside)?;
            (distance.clone(), distance.clone())
        }
        Spacing::Uneven(distances) => {
            let (dx1, dx2) = (distances.get(..-1)?, distances.get(1..)?);
            let sum = crate::add(&dx1, &dx2)?;
            // This fails unless the distances are real or complex numbers.
            let a = crate::negative(&dx2)? / crate::multiply(&dx1, &sum)?;
            let b = (&dx2 - &dx1) / (&dx1 * &dx2);
            let c = &dx1 / (&dx2 * &sum);
            let mut shape = vec![1; f.ndim()];
            shape[axis] = -1;
            let weights = [a.reshape(&shape)?, b.reshape(&shape)?, c.reshape(&shape)?];
            let middle = f.get(along(axis, 1..-1))?;
            let inside = weighted_sum(weights, [first_half, middle, second_half])?;
            derivative.set(along(axis, 1..-1), inside)?;
            let distance =
                |i: isize| -> Result<Single> { Ok(Single::Array(distances.get(i)?.into_owned())) };
            (distance(0)?, distance(-1)?)
        }
    };
    if edge_order == 1 {
        let start = crate::divide(crate::subtract(at(1)?, at(0)?)?, first)?;
        derivative.set(along(axis, 0), start)?;
        let end = crate::divide(crate::subtract(at(-1)?, at(-2)?)?, last)?;
        return derivative.set(along(axis, -1), end);
    }
    let starts = [at(0)?, at(1)?, at(2)?];
    let ends = [at(-3)?, at(-2)?, at(-1)?];
    let (start, end) = match spacing {
        Spacing::Even(distance) => {
            let over = |numbers: [f64; 3]| -> Result<[Single; 3]> {
                let [a, b, c] = numbers.map(|number| divided(number, distance));
                Ok([a?, b?, c?])
            };
            (
                weighted_sum(over([-1.5, 2.0, -0.5])?, starts)?,
                weighted_sum(over([0.5, -2.0, 1.5])?, ends)?,
            )
        }
        Spacing::Uneven(distances) => {
            let (dx1, dx2) = (distances.get(0)?, distances.get(1)?);
            let sum = &dx1 + &dx2;
            let at_start = [
                -(2.0 * &dx1 + &dx2) / (&dx1 * &sum),
                &sum / (&dx1 * &dx2),
                -&dx1 / (&dx2 * &sum),
            ];
            let (dx1, dx2) = (distances.get(-2)?, distances.get(-1)?);
            let sum = &dx1 + &dx2;
            let at_end = [
                &dx2 / (&dx1 * &sum),
                -&sum / (&dx1 * &dx2),
                (2.0 * &dx2 + &dx1) / (&dx2 * &sum),
            ];
            (weighted_sum(at_start, starts)?, weighted_sum(at_end, ends)?)
        }
    };
    derivative.set(along(axis, 0), start)?;
    derivative.set(along(axis, -1), end)
}

fn weighted_sum(weights: [impl ArrayLike; 3], values: [ArrayView<'_>; 3]) -> Result<Array> {
    let [a, b, c] = weights;
    let [x, y, z] = values;
    let first = crate::add(crate::multiply(a, x)?, crate::multiply(b, y)?)?;
    crate::add(first, crate::multiply(c, z)?)
}

/// `factor * distance`. The result is a number, whose dtype does not matter, if the distance is.
fn scaled(factor: f64, distance: &Single) -> Result<Single> {
    match distance.as_float() {
        Some(distance) => Ok(Single::Number(Number::Float(factor * distance))),
        None => crate::multiply(factor, distance).map(Single::Array),
    }
}

/// `number / distance`. The result is a number, whose dtype does not matter, if the distance is.
fn divided(number: f64, distance: &Single) -> Result<Single> {
    match distance.as_float() {
        Some(distance) => Ok(Single::Number(Number::Float(number / distance))),
        None => crate::divide(number, distance).map(Single::Array),
    }
}

options! {
    /// Options of [`np::trapezoid`](crate::trapezoid). `x` can also be given directly.
    Trapezoid from array(x) {
        /// `x=`: the coordinates of the values, for all of them or along the axis.
        x: array;
        /// `dx=`: the distance between neighbours, if there is no `x`. It is 1 by default.
        dx: number;
        /// `axis=`: the axis to integrate along, which is the last one by default.
        axis: axes;
    }
}

/// `np.trapezoid(y, x, dx, axis)`: the integral of a function whose values are given, along an axis.
/// Between them, the function is taken for a straight line.
///
/// ```
/// # use rustynumpy as np;
/// use np::Trapezoid;
/// assert_eq!(np::trapezoid([1, 2, 3], ())?, 4.0);
/// assert_eq!(np::trapezoid([1, 2, 3], [4, 6, 8])?, 8.0);
/// assert_eq!(np::trapezoid([1, 2, 3], Trapezoid::new().dx(2))?, 8.0);
/// assert_eq!(np::trapezoid([[0, 1, 2], [3, 4, 5]], Trapezoid::new().axis(0))?, [1.5, 2.5, 3.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or the numbers of coordinates and values differ.
#[doc(alias = "trapz")]
#[track_caller]
pub fn trapezoid(y: impl ArrayLike, options: impl Into<Trapezoid>) -> Result<Array> {
    let (y, options) = (y.asarray(), options.into());
    let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
    let axis = normalize_axis(axis, y.ndim())?;
    let distance = match options.x {
        None => options.dx.unwrap_or(Single::Number(Number::Float(1.0))),
        Some(x) if x.ndim() == 1 => {
            let distance = crate::diff(x, ())?;
            let mut shape = vec![1; y.ndim()];
            shape[axis] = distance.size();
            Single::Array(distance.reshape(shape)?.into_owned())
        }
        Some(x) => Single::Array(crate::diff(x, crate::Diff::new().axis(axis))?),
    };
    let sums = crate::add(y.get(along(axis, 1..))?, y.get(along(axis, ..-1))?)?;
    crate::divide(crate::multiply(distance, sums)?, 2.0)?.sum(axis)
}

options! {
    /// Options of [`np::interp`](crate::interp). `left` can also be given directly.
    Interp from array(left) {
        /// `left=`: the result for numbers below the first coordinate, instead of the first value.
        left: number;
        /// `right=`: the result for numbers above the last coordinate, instead of the last value.
        right: number;
        /// `period=`: the period of the coordinates, for angles for example. They need not be
        /// sorted then, and `left` and `right` have no effect.
        period: some_into(f64);
    }
}

/// `np.interp(x, xp, fp, left, right, period)`: the values at `x` of a function that has the values `fp`
/// at the coordinates `xp`, and is a straight line between them.
///
/// ```
/// # use rustynumpy as np;
/// use np::Interp;
/// let (xp, fp) = ([1, 2, 3], [3, 2, 0]);
/// assert_eq!(np::interp(2.5, xp, fp, ())?, 1.0);
/// assert_eq!(np::interp([0.0, 1.5, 3.14], xp, fp, ())?, [3.0, 2.5, 0.0]);
/// assert_eq!(np::interp(3.14, xp, fp, Interp::new().right(-99))?, -99.0);
/// assert_eq!(np::interp([-10, 350], [10, 350], [1, 2], Interp::new().period(360))?, [2.0, 2.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The coordinates have to increase, but this is not checked: otherwise the result is nonsense.
///
/// # Errors
/// If the numbers of coordinates and values differ, or there are none.
#[track_caller]
pub fn interp(
    x: impl ArrayLike,
    xp: impl ArrayLike,
    fp: impl ArrayLike,
    options: impl Into<Interp>,
) -> Result<Array> {
    let mut options = options.into();
    let (mut x, mut xp, mut fp) = (x.asarray(), xp.asarray(), fp.asarray());
    let is_complex = fp.dtype().kind() == Kind::Complex;
    if let Some(period) = options.period {
        if period == 0.0 {
            return Err(Error::value("period must be a non-zero value"))?;
        }
        let period = period.abs();
        (options.left, options.right) = (None, None);
        x = x.astype(float64)?.into();
        xp = xp.astype(float64)?.into();
        fp = fp
            .astype(if is_complex {
                crate::complex128
            } else {
                float64
            })?
            .into();
        if xp.ndim() != 1 || fp.ndim() != 1 {
            return Err(Error::value("Data points must be 1-D sequences"))?;
        }
        if xp.size() != fp.size() {
            return Err(Error::value("fp and xp are not of the same length"))?;
        }
        x = crate::remainder(x, period)?.into();
        xp = crate::remainder(xp, period)?.into();
        let order = crate::argsort(&xp, ())?;
        let (sorted, values) = (xp.get(&order)?, fp.get(&order)?);
        // The last one also comes before the first one, and the first one behind the last one.
        let (before, after) = (sorted.get(-1..)? - period, sorted.get(0..1)? + period);
        xp = crate::concatenate((before, &sorted, after), 0)?.into();
        fp = crate::concatenate((values.get(-1..)?, &values, values.get(0..1)?), 0)?.into();
    }
    Ok(match is_complex {
        true => {
            let (left, right) = (value_of(&options.left)?, value_of(&options.right)?);
            calls::interp::<complex128>(&x, &xp, &fp, left, right)?
        }
        false => {
            let (left, right) = (value_of(&options.left)?, value_of(&options.right)?);
            calls::interp::<f64>(&x, &xp, &fp, left, right)?
        }
    })
}

fn value_of<T: crate::Scalar>(value: &Option<Single>) -> Result<Option<T>> {
    let value = value.as_ref();
    value.map(|value| value.asarray().item::<T>()).transpose()
}

options! {
    /// Options of [`np::unwrap`](crate::unwrap). `discont` can also be given directly.
    Unwrap from array(discont) {
        /// `discont=`: smaller differences between neighbours stay as they are. This is half of
        /// the period by default, and smaller values have no effect.
        discont: number;
        /// `axis=`: the axis along which the neighbours are, which is the last one by default.
        axis: axes;
        /// `period=`: what is added or subtracted. It is 2π by default. If it is an integer and
        /// the array has integers, so has the result.
        period: number;
    }
}

/// `np.unwrap(p, discont, axis, period)`: removes the jumps from angles or other periodic values, by
/// adding multiples of the period, so that neighbours differ by at most half of it.
///
/// ```
/// # use rustynumpy as np;
/// use np::Unwrap;
/// assert_eq!(np::unwrap([0, 1, 2, -1, 0], Unwrap::new().period(4))?, [0, 1, 2, 3, 4]);
/// let degrees = np::array([340.0, 350.0, 5.0, 15.0]);
/// let steady = np::unwrap(&degrees, Unwrap::new().period(360))?;
/// assert_eq!(steady, [340.0, 350.0, 365.0, 375.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions, there is no such axis, or these are no real numbers.
#[track_caller]
pub fn unwrap(p: impl ArrayLike, options: impl Into<Unwrap>) -> Result<Array> {
    let (p, options) = (p.asarray(), options.into());
    let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
    let differences = crate::diff(&p, crate::Diff::new().axis(axis))?;
    let axis = normalize_axis(axis, p.ndim())?;
    let period = options
        .period
        .unwrap_or(Single::Number(Number::Float(2.0 * pi)));
    let dtype = calls::result_type(&[differences.operand(), period.operand()])?;
    // With the dtype of the result, the period can be a plain number.
    let differences = differences.astype(&dtype)?;
    let period = period.number()?;
    if matches!(period, Number::Complex(_)) {
        return Err(Error::type_("the period must be a real number"))?;
    }
    let half = period.to_f64() / 2.0;
    // Half of the period, and whether a difference can be exactly that.
    let (low, high, is_ambiguous) = match period {
        Number::Int(period) if dtype.kind().is_integer() => {
            let high = period.div_euclid(2);
            (Number::Int(-high), Number::Int(high), period % 2 == 0)
        }
        _ => (Number::Float(-half), Number::Float(half), true),
    };
    let [low, high, period] = [low, high, period].map(Single::Number);
    let discont = options
        .discont
        .unwrap_or(Single::Number(Number::Float(half)));

    let shifted = crate::remainder(crate::subtract(&differences, &low)?, period)?;
    let mut wrapped = crate::add(shifted, &low)?;
    if is_ambiguous {
        // An increase by half of the period stays an increase.
        let is_low = crate::equal(&wrapped, &low)? & crate::greater(&differences, 0)?;
        wrapped.set(is_low, &high)?;
    }
    let mut correction = crate::subtract(wrapped, &differences)?;
    let is_small = crate::less(crate::absolute(&differences)?, discont)?;
    correction.set(is_small, 0)?;
    let mut result = p.astype(&dtype)?;
    let corrected = crate::add(p.get(along(axis, 1..))?, correction.cumsum(axis)?)?;
    result.set(along(axis, 1..), corrected)?;
    Ok(result)
}

options! {
    /// Options of [`np::ediff1d`](crate::ediff1d). `to_end` can also be given directly.
    Ediff1d from array(to_end) {
        /// `to_end=`: numbers that come behind the differences.
        to_end: array;
        /// `to_begin=`: numbers that come before the differences.
        to_begin: array;
    }
}

/// `np.ediff1d(ary, to_end, to_begin)`: the differences between neighbours in the flattened array.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2, 4], [7, 0, 1]]);
/// assert_eq!(np::ediff1d(&a, ())?, [1, 2, 3, -7, 1]);
/// let ends = np::Ediff1d::new().to_begin(-99).to_end([88, 99]);
/// assert_eq!(np::ediff1d(&a, ends)?, [-99, 1, 2, 3, -7, 1, 88, 99]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::diff`](crate::diff) goes along an axis instead.
///
/// # Errors
/// If the numbers that are added do not fit to the dtype, or elements cannot be subtracted.
#[track_caller]
pub fn ediff1d(ary: impl ArrayLike, options: impl Into<Ediff1d>) -> Result<Array> {
    let (a, options) = (ary.asarray().ravel()?, options.into());
    let fitting = |values: Option<Array>, name: &str| match values {
        None => Ok(None),
        Some(values) if crate::can_cast(values.dtype(), a.dtype(), Casting::SameKind)? => {
            Ok(Some(values.ravel()?.astype(a.dtype())?))
        }
        Some(_) => Err(Error::type_(format!(
            "dtype of `{name}` must be compatible with input `ary` under the `same_kind` rule."
        ))),
    };
    let begin = fitting(options.to_begin, "to_begin")?;
    let end = fitting(options.to_end, "to_end")?;
    let differences = crate::subtract(a.get(1..)?, a.get(..-1)?)?;
    if begin.is_none() && end.is_none() {
        return Ok(differences);
    }
    let parts: Vec<Array> = [begin, Some(differences), end]
        .into_iter()
        .flatten()
        .collect();
    crate::concatenate(parts, 0)
}
