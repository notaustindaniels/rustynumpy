//! `diff`, `trapezoid` and `unwrap`.

use rustynumpy_core::args::Axis;
use rustynumpy_core::create::{
    ArrayOpts, CopytoOpts, IntoArray, array_with, asanyarray, asarray, concatenate, copyto_with,
};
use rustynumpy_core::dtype::{ResultArg, info::AbstractType, info::issubdtype, result_type};
use rustynumpy_core::{NdArray, Operand, Result, Slice, bail, umath};

use crate::number::{div, divmod2, neg, sub, truth};
use crate::slicing::{list_position, pick};

/// Options of [`diff_with`].
#[derive(Clone, Debug)]
pub struct DiffOpts {
    /// How often to take differences.
    pub n: isize,
    pub axis: Axis,
    /// Values to put before the array along the axis: an array without axes, or one that fits.
    pub prepend: Option<NdArray>,
    /// Values to put after the array along the axis.
    pub append: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for DiffOpts {
    fn default() -> Self {
        DiffOpts { n: 1, axis: Axis::One(-1), prepend: None, append: None, __more: () }
    }
}

/// Differences between neighbours along the last axis: `np.diff(a)`. For truth values this
/// tells where they change.
///
/// ```
/// use rustynumpy_lib::functions::diff;
/// assert_eq!(diff([1i64, 2, 4, 7, 0])?.to_vec::<i64>()?, [1, 2, 3, -7]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn diff(a: impl IntoArray) -> Result<NdArray> {
    diff_with(a, &DiffOpts::default())
}

/// `np.diff(a, n, axis, prepend, append)`
pub fn diff_with(a: impl IntoArray, opts: &DiffOpts) -> Result<NdArray> {
    let mut a = asanyarray(a)?;
    if opts.n == 0 {
        return Ok(a);
    }
    if opts.n < 0 {
        bail!(Value, "order must be non-negative but got {}", opts.n);
    }
    if a.ndim() == 0 {
        bail!(Value, "diff requires input that is at least one dimensional");
    }
    let axis = opts.axis.single(a.ndim())?;
    if opts.prepend.is_some() || opts.append.is_some() {
        let edge = |values: &NdArray| {
            if values.ndim() > 0 {
                return Ok(values.clone());
            }
            let mut shape = a.shape().to_vec();
            shape[axis] = 1;
            values.broadcast_to(shape)
        };
        let mut parts = Vec::with_capacity(3);
        if let Some(prepend) = &opts.prepend {
            parts.push(edge(prepend)?);
        }
        parts.push(a.clone());
        if let Some(append) = &opts.append {
            parts.push(edge(append)?);
        }
        a = concatenate(&parts, axis)?;
    }
    let differs = a.dtype().num().is_bool();
    for _ in 0..opts.n {
        let (later, earlier) = (pick(&a, axis, 1..)?, pick(&a, axis, ..-1)?);
        a = if differs {
            umath::not_equal(later, earlier)?
        } else {
            umath::subtract(later, earlier)?
        };
        if a.shape()[axis] == 0 {
            // Further differences of nothing change nothing.
            break;
        }
    }
    Ok(a)
}

/// Options of [`trapezoid_with`].
#[derive(Clone, Debug)]
pub struct TrapezoidOpts {
    /// Places at which `y` was sampled, in one dimension or as many as `y` has.
    pub x: Option<NdArray>,
    /// Distance between samples if there is no `x`.
    pub dx: Operand,
    pub axis: Axis,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for TrapezoidOpts {
    fn default() -> Self {
        TrapezoidOpts { x: None, dx: 1.0.into(), axis: Axis::One(-1), __more: () }
    }
}

/// Integrate samples at distance 1 along the last axis with the trapezoidal rule:
/// `np.trapezoid(y)`.
///
/// ```
/// use rustynumpy_lib::functions::trapezoid;
/// assert_eq!(trapezoid([1i64, 2, 3])?.item::<f64>()?, 4.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn trapezoid(y: impl IntoArray) -> Result<NdArray> {
    trapezoid_with(y, &TrapezoidOpts::default())
}

/// `np.trapezoid(y, x, dx, axis)`
pub fn trapezoid_with(y: impl IntoArray, opts: &TrapezoidOpts) -> Result<NdArray> {
    let y = asanyarray(y)?;
    let position = || match &opts.axis {
        Axis::One(axis) => list_position(*axis, y.ndim()),
        Axis::None => bail!(Type, "list indices must be integers or slices, not NoneType"),
        Axis::Many(_) => bail!(Type, "list indices must be integers or slices, not tuple"),
    };
    let distance = match &opts.x {
        None => opts.dx.clone(),
        Some(x) if x.ndim() == 1 => {
            let d = diff(x)?;
            let mut shape = vec![1; y.ndim()];
            shape[position()?] = d.size() as isize;
            d.reshape(shape)?.into()
        }
        Some(x) => {
            diff_with(x, &DiffOpts { axis: opts.axis.clone(), ..Default::default() })?.into()
        }
    };
    let position = position()?;
    let pairs = umath::add(pick(&y, position, 1..)?, pick(&y, position, ..-1)?)?;
    let areas = umath::divide(umath::multiply(distance, pairs)?, 2.0)?;
    areas.sum(opts.axis.clone())
}

/// Options of [`unwrap_with`].
#[derive(Clone, Debug)]
pub struct UnwrapOpts {
    /// The smallest jump that is taken for a wrap. Half of the period unless given, and values
    /// below that make no difference.
    pub discont: Option<Operand>,
    pub axis: Axis,
    /// Size of the range over which the input wraps.
    pub period: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UnwrapOpts {
    fn default() -> Self {
        let period = (2.0 * std::f64::consts::PI).into();
        UnwrapOpts { discont: None, axis: Axis::One(-1), period, __more: () }
    }
}

/// Undo jumps by multiples of 2 pi along the last axis: `np.unwrap(p)`.
///
/// ```
/// use rustynumpy_lib::functions::{UnwrapOpts, unwrap_with};
/// let opts = UnwrapOpts { period: 4.into(), ..Default::default() };
/// assert_eq!(unwrap_with([0i64, 1, 2, -1, 0], &opts)?.to_vec::<i64>()?, [0, 1, 2, 3, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unwrap(p: impl IntoArray) -> Result<NdArray> {
    unwrap_with(p, &UnwrapOpts::default())
}

/// `np.unwrap(p, discont, axis, period=period)`
pub fn unwrap_with(p: impl IntoArray, opts: &UnwrapOpts) -> Result<NdArray> {
    let p = asarray(p)?;
    let period = &opts.period;
    let dd = diff_with(&p, &DiffOpts { axis: opts.axis.clone(), ..Default::default() })?;
    let discont = match &opts.discont {
        Some(discont) => discont.clone(),
        None => div(period, 2)?,
    };
    let axis = opts.axis.single(p.ndim())?;
    let dtype = result_type([ResultArg::from(&dd), ResultArg::from(period)])?;
    let (interval_high, boundary_ambiguous) = if issubdtype(&dtype, AbstractType::Integer) {
        let (half, rem) = divmod2(period)?;
        (half, !truth(&rem)?)
    } else {
        (div(period, 2)?, true)
    };
    let interval_low = neg(&interval_high)?;
    let shifted = umath::remainder(sub(&dd, &interval_low)?, period)?;
    let ddmod = umath::add(shifted, &interval_low)?;
    if boundary_ambiguous {
        // Steps of exactly half a period became -period/2: they keep their sign.
        let at_edge = umath::bitwise_and(ddmod.eq(&interval_low)?, dd.gt(0)?)?;
        copy_where(&ddmod, &interval_high, at_edge)?;
    }
    let correction = umath::subtract(&ddmod, &dd)?;
    copy_where(&correction, &0.into(), umath::absolute(&dd)?.lt(discont)?)?;
    let up = array_with(&p, &ArrayOpts { dtype: Some(dtype), ..Default::default() })?;
    let later = umath::add(pick(&p, axis, 1..)?, correction.cumsum(axis)?)?;
    pick(&up, axis, Slice::from(1..))?.assign(&later)?;
    Ok(up)
}

fn copy_where(to: &NdArray, value: &Operand, mask: NdArray) -> Result<()> {
    copyto_with(to, value, &CopytoOpts { where_: Some(mask), ..Default::default() })
}
