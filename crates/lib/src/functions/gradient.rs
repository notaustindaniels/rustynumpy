//! `np.gradient`.
#![allow(clippy::reversed_empty_ranges)] // Slices as in Python: `1..-1` leaves out both ends.

use rustynumpy_core::args::Axis;
use rustynumpy_core::create::{IntoArray, LikeOpts, asanyarray, empty_like_with};
use rustynumpy_core::dtype::{info::AbstractType, info::issubdtype};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, s, umath};

use super::diff;
use crate::number::{add, div, mul, neg, python_number, sub};
use crate::slicing::along;

/// Options of [`gradient_with`].
#[derive(Clone, Debug)]
pub struct GradientOpts {
    /// Spacing of the values: nothing for 1, one number for all axes, or for each axis a number
    /// or the one-dimensional array of the coordinates.
    pub varargs: Vec<Operand>,
    /// Axes to compute the gradient along, all by default.
    pub axis: Axis,
    /// Accuracy at the boundaries, 1 or 2.
    pub edge_order: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for GradientOpts {
    fn default() -> Self {
        GradientOpts { varargs: Vec::new(), axis: Axis::None, edge_order: 1, __more: () }
    }
}

/// Derivatives along every axis for values at distance 1: `np.gradient(f)`. One array for each
/// axis, where NumPy returns the array itself if there is only one.
///
/// ```
/// use rustynumpy_lib::functions::gradient;
/// let g = gradient([1.0, 2.0, 4.0, 7.0, 11.0, 16.0])?;
/// assert_eq!(g[0].to_vec::<f64>()?, [1.0, 1.5, 2.5, 3.5, 4.5, 5.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn gradient(f: impl IntoArray) -> Result<Vec<NdArray>> {
    gradient_with(f, &GradientOpts::default())
}

/// `np.gradient(f, *varargs, axis=axis, edge_order=edge_order)`
pub fn gradient_with(f: impl IntoArray, opts: &GradientOpts) -> Result<Vec<NdArray>> {
    let mut f = asanyarray(f)?;
    let axes = opts.axis.resolve(f.ndim())?;
    let spacing = match &opts.varargs[..] {
        [] => vec![Operand::from(1.0); axes.len()],
        [one] if one.shape().is_empty() => vec![one.clone(); axes.len()],
        all if all.len() == axes.len() => (all.iter().zip(&axes))
            .map(|(distances, &axis)| differences(distances, f.shape()[axis]))
            .collect::<Result<_>>()?,
        _ => bail!(Type, "invalid number of arguments"),
    };
    if opts.edge_order > 2 {
        bail!(Value, "'edge_order' greater than 2 not supported");
    }

    let num = f.dtype().num();
    let otype = if num == rustynumpy_core::TypeNum::DateTime {
        let step = DType::timedelta(f.dtype().datetime_meta());
        if f.dtype().is_swapped() {
            // NumPy takes the bytes for native ones here.
            f = f.astype(f.dtype().to_native())?;
        }
        f = f.view_dtype(&step)?;
        step
    } else if num.is_datetime() || num.is_float() || num.is_complex() {
        f.dtype().clone()
    } else {
        // Differences of integers could overflow.
        if num.is_integer() {
            f = f.astype(DType::F64)?;
        }
        DType::F64
    };

    let mut out = Vec::with_capacity(axes.len());
    for (&axis, dx) in axes.iter().zip(&spacing) {
        if (f.shape()[axis] as isize) < opts.edge_order.saturating_add(1) {
            bail!(
                Value,
                "Shape of array too small to calculate a numerical gradient, at least \
                 (edge_order + 1) elements are required."
            );
        }
        let like = LikeOpts { dtype: Some(otype.clone()), ..Default::default() };
        let g = empty_like_with(&f, &like)?;
        interior(&f, axis, dx, &g)?;
        if opts.edge_order == 1 {
            first_order_edges(&f, axis, dx, &g)?;
        } else {
            second_order_edges(&f, axis, dx, &g)?;
        }
        out.push(g);
    }
    Ok(out)
}

/// The distances between coordinates, or the one distance if they are all equal.
fn differences(distances: &Operand, length: usize) -> Result<Operand> {
    if distances.shape().is_empty() {
        return Ok(distances.clone());
    }
    let mut distances = distances.to_array()?;
    if distances.ndim() != 1 {
        bail!(Value, "distances must be either scalars or 1d");
    }
    if distances.size() != length {
        bail!(Value, "when 1d, distances must match the length of the corresponding dimension");
    }
    if issubdtype(distances.dtype(), AbstractType::Integer) {
        // Differences of integers could overflow.
        distances = distances.astype(DType::F64)?;
    }
    let steps = diff(distances)?;
    let first = steps.i(0)?;
    if truth_value(&steps.eq(&first)?.all(None)?)? {
        python_number(first)
    } else {
        Ok(steps.into())
    }
}

fn array_of_steps(dx: &Operand) -> Option<&NdArray> {
    match dx {
        Operand::Array(a) if a.ndim() > 0 => Some(a),
        _ => None,
    }
}

/// Central differences.
fn interior(f: &NdArray, axis: usize, dx: &Operand, out: &NdArray) -> Result<()> {
    let ndim = f.ndim();
    let part = |r: rustynumpy_core::Slice| f.index(&along(ndim, axis, r));
    let (before, after) = (part((..-2).into())?, part((2..).into())?);
    let value = match array_of_steps(dx) {
        None => umath::divide(umath::subtract(after, before)?, mul(2.0, dx)?)?,
        Some(dx) => {
            let (dx1, dx2) = (&dx.i(s![0..-1])?, &dx.i(s![1..])?);
            // Added up twice, as in NumPy: warnings are counted.
            let both = || umath::add(dx1, dx2);
            let a = umath::divide(umath::negative(dx2)?, umath::multiply(dx1, both()?)?)?;
            let b = umath::divide(umath::subtract(dx2, dx1)?, umath::multiply(dx1, dx2)?)?;
            let c = umath::divide(dx1, umath::multiply(dx2, both()?)?)?;
            let mut shape = vec![1; ndim];
            shape[axis] = -1;
            let [a, b, c] = [a, b, c].map(|v| v.reshape(&shape[..]));
            let here = part((1..-1).into())?;
            let sum = umath::add(umath::multiply(a?, before)?, umath::multiply(b?, here)?)?;
            umath::add(sum, umath::multiply(c?, after)?)?
        }
    };
    out.set_index(&along(ndim, axis, 1..-1), value)
}

/// The spacing at a position, counted from the end if it is negative.
fn step_at(dx: &Operand, i: isize) -> Result<Operand> {
    match array_of_steps(dx) {
        None => Ok(dx.clone()),
        Some(a) => python_number(a.i(i)?),
    }
}

/// The values at a position along the axis: a single number if there are no other axes.
fn values_at(f: &NdArray, axis: usize, i: isize) -> Result<Operand> {
    let values = f.index(&along(f.ndim(), axis, i))?;
    if values.ndim() == 0 { python_number(values) } else { Ok(values.into()) }
}

fn first_order_edges(f: &NdArray, axis: usize, dx: &Operand, out: &NdArray) -> Result<()> {
    for (edge, later, earlier) in [(0, 1, 0), (-1, -1, -2)] {
        let at = |i: isize| values_at(f, axis, i);
        let slope = div(sub(at(later)?, at(earlier)?)?, step_at(dx, edge)?)?;
        out.set_index(&along(f.ndim(), axis, edge), slope)?;
    }
    Ok(())
}

fn second_order_edges(f: &NdArray, axis: usize, dx: &Operand, out: &NdArray) -> Result<()> {
    let at = |i: isize| values_at(f, axis, i);
    let combine = |edge: isize, places: [isize; 3], [a, b, c]: [Operand; 3]| {
        let sum = add(mul(a, at(places[0])?)?, mul(b, at(places[1])?)?)?;
        let value = add(sum, mul(c, at(places[2])?)?)?;
        out.set_index(&along(f.ndim(), axis, edge), value)
    };
    let uniform = array_of_steps(dx).is_none();

    let weights = if uniform {
        [div(-1.5, dx)?, div(2.0, dx)?, div(-0.5, dx)?]
    } else {
        let (dx1, dx2) = (&step_at(dx, 0)?, &step_at(dx, 1)?);
        [
            div(neg(add(mul(2.0, dx1)?, dx2)?)?, mul(dx1, add(dx1, dx2)?)?)?,
            div(add(dx1, dx2)?, mul(dx1, dx2)?)?,
            div(neg(dx1)?, mul(dx2, add(dx1, dx2)?)?)?,
        ]
    };
    combine(0, [0, 1, 2], weights)?;

    let weights = if uniform {
        [div(0.5, dx)?, div(-2.0, dx)?, div(1.5, dx)?]
    } else {
        let (dx1, dx2) = (&step_at(dx, -2)?, &step_at(dx, -1)?);
        [
            div(dx2, mul(dx1, add(dx1, dx2)?)?)?,
            div(neg(add(dx2, dx1)?)?, mul(dx1, dx2)?)?,
            div(add(mul(2.0, dx2)?, dx1)?, mul(dx2, add(dx1, dx2)?)?)?,
        ]
    };
    combine(-1, [-3, -2, -1], weights)
}
