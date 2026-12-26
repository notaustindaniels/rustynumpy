//! `linspace`, `logspace` and `geomspace` (`_core/function_base.py`).

use smallvec::SmallVec;

use super::is_zero;
use crate::args::{Axis, NewShape, SignedArg};
use crate::array::{AstypeOpts, NdArray, broadcast, expand_dims, moveaxis};
use crate::bail;
use crate::create::{ArangeOpts, ArrayOpts, arange_with, array_with, python_divide, zeros};
use crate::dtype::info::{AbstractType, issubdtype};
use crate::dtype::{DType, DTypeClass, ResultArg, promote_classes, promote_to_class, result_type};
use crate::error::Result;
use crate::operand::Operand;
use crate::ufunc::UFuncOpts;
use crate::umath::ufuncs;

/// Options of [`linspace_with`].
#[derive(Clone, Debug)]
pub struct LinspaceOpts {
    /// Is `stop` the last sample? Otherwise the samples are those of a longer sequence
    /// without it.
    pub endpoint: bool,
    /// Return the distance between the samples, too.
    pub retstep: bool,
    /// Dtype of the result. By default it is the inexact dtype that suits both ends.
    /// Integers are rounded towards minus infinity.
    pub dtype: Option<DType>,
    /// Where the samples are in the shape of the result, if the ends are arrays.
    pub axis: Axis,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for LinspaceOpts {
    fn default() -> Self {
        LinspaceOpts { endpoint: true, retstep: false, dtype: None, axis: Axis::One(0), __more: () }
    }
}

/// Result of [`linspace_with`].
#[derive(Clone, Debug)]
pub struct Linspace {
    pub samples: NdArray,
    /// Distance between the samples if [`LinspaceOpts::retstep`] asks for it: NaN if
    /// there are too few of them.
    pub step: Option<NdArray>,
}

/// `num` evenly spaced numbers from `start` to `stop`, both included. The ends can be
/// arrays, which are broadcast against each other: the samples are the first axis then.
///
/// ```
/// use rustynumpy_core::manip::linspace;
/// assert_eq!(linspace(2, 3, 5)?.to_vec::<f64>()?, [2.0, 2.25, 2.5, 2.75, 3.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn linspace(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
) -> Result<NdArray> {
    Ok(linspace_with(start, stop, num, &LinspaceOpts::default())?.samples)
}

/// `np.linspace(start, stop, num, endpoint, retstep, dtype, axis)`
pub fn linspace_with(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
    opts: &LinspaceOpts,
) -> Result<Linspace> {
    let num = num.to_isize();
    if num < 0 {
        bail!(Value, "Number of samples, {num}, must be non-negative.");
    }
    let div = if opts.endpoint { num - 1 } else { num };
    let (mut start, mut stop) = (start.into(), stop.into());
    let dt = inexact_type(&[&start, &stop])?;
    if matches!((&start, &stop), (Operand::Weak(_), Operand::Weak(_))) {
        (start, stop) = (start.to_array()?.into(), stop.to_array()?.into());
    }
    let to_integer = opts.dtype.as_ref().is_some_and(|d| issubdtype(d, AbstractType::Integer));

    // Integers would overflow, so compute with the inexact type right away.
    let class = UFuncOpts {
        signature: ufuncs::SUBTRACT.signature_from_dtype(dt.class())?,
        ..Default::default()
    };
    let delta = ufuncs::SUBTRACT.call_with(&[stop.clone(), start.clone()], &class)?.remove(0);
    let mut shape = NewShape::from_elem(1, delta.ndim() + 1);
    shape[0] = -1;
    let range = ArangeOpts { dtype: Some(dt.clone()), ..Default::default() };
    let mut y = arange_with(0, num, 1, &range)?.reshape(&shape[..])?;

    // Scalars do not change the dtype of `y`, but arrays may.
    let is_scalar = delta.ndim() == 0;
    let scale = |y: NdArray, by: &NdArray| {
        if is_scalar {
            ufuncs::MULTIPLY.call_into([(&y).into(), by.into()], &y)?;
            Ok(y)
        } else {
            ufuncs::MULTIPLY.call([(&y).into(), by.into()])
        }
    };
    let step = if div > 0 {
        let step = if is_scalar {
            // NumPy divides numbers without a ufunc.
            python_divide(&(&delta).into(), &div.into(), false)?.to_array()?
        } else {
            ufuncs::DIVIDE.call([(&delta).into(), div.into()])?
        };
        if any_zero(&step)? {
            // The step is too small for the dtype, but a multiple of it may not be.
            ufuncs::DIVIDE.call_into([(&y).into(), div.into()], &y)?;
            y = scale(y, &delta)?;
        } else {
            y = scale(y, &step)?;
        }
        step
    } else {
        y = ufuncs::MULTIPLY.call([y.into(), delta.into()])?;
        NdArray::from_elem(f64::NAN)
    };
    ufuncs::ADD.call_into([(&y).into(), start], &y)?;
    if opts.endpoint && num > 1 {
        y.set_i(crate::s![-1, crate::index::Ellipsis], stop)?;
    }
    if !is_zero(&opts.axis) {
        y = moveaxis(&y, 0, &opts.axis)?;
    }
    if to_integer {
        ufuncs::FLOOR.call_into([(&y).into()], &y)?;
    }
    let y = y.astype_with(opts.dtype.as_ref().unwrap_or(&dt), &NO_COPY)?;
    Ok(Linspace { samples: y, step: opts.retstep.then_some(step) })
}

const NO_COPY: AstypeOpts =
    AstypeOpts { order: crate::Order::K, casting: crate::Casting::Unsafe, copy: false, __more: () };

/// The dtype to compute with: the common one of the operands and a Python `float`.
fn inexact_type(operands: &[&Operand]) -> Result<DType> {
    let mut classes: SmallVec<[DTypeClass; 4]> = operands.iter().map(|v| v.class()).collect();
    classes.push(DTypeClass::PyFloat);
    let class = promote_classes(&classes)?;
    let dtypes: SmallVec<[DType; 4]> = operands
        .iter()
        .filter_map(|v| match v {
            Operand::Array(a) => Some(a.dtype().clone()),
            Operand::Weak(_) => None,
        })
        .collect();
    if dtypes.is_empty() { Ok(class.default_dtype()) } else { promote_to_class(&dtypes, class) }
}

/// `np.any(a == 0)`
fn any_zero(a: &NdArray) -> Result<bool> {
    let zero = ufuncs::EQUAL.call([a.into(), 0.into()])?;
    ufuncs::LOGICAL_OR.reduce(&zero, None)?.item()
}

/// Options of [`logspace_with`].
#[derive(Clone, Debug)]
pub struct LogspaceOpts {
    /// Is `stop` the exponent of the last sample?
    pub endpoint: bool,
    /// What is raised to the exponents: a number, or an array that is broadcast against
    /// the ends.
    pub base: Operand,
    /// Dtype of the result; by default that of the powers.
    pub dtype: Option<DType>,
    /// Where the samples are in the shape of the result, if there are arrays.
    pub axis: Axis,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for LogspaceOpts {
    fn default() -> Self {
        LogspaceOpts {
            endpoint: true,
            base: 10.0.into(),
            dtype: None,
            axis: Axis::One(0),
            __more: (),
        }
    }
}

/// `num` numbers from `10**start` to `10**stop` whose exponents are evenly spaced.
///
/// ```
/// use rustynumpy_core::manip::logspace;
/// assert_eq!(logspace(0, 3, 4)?.to_vec::<f64>()?, [1.0, 10.0, 100.0, 1000.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn logspace(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
) -> Result<NdArray> {
    logspace_with(start, stop, num, &LogspaceOpts::default())
}

/// `np.logspace(start, stop, num, endpoint, base, dtype, axis)`
pub fn logspace_with(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
    opts: &LogspaceOpts,
) -> Result<NdArray> {
    let (mut start, mut stop) = (start.into(), stop.into());
    let mut base = opts.base.clone();
    if !base.shape().is_empty() {
        // The dimensions of the base take part in the meaning of the axis.
        let ndmin = broadcast(&[start.shape(), stop.shape(), base.shape()])?.len() as isize;
        let array_opts = ArrayOpts { copy: None, ndmin, ..Default::default() };
        for v in [&mut start, &mut stop, &mut base] {
            *v = array_with(v.clone(), &array_opts)?.into();
        }
        if opts.axis.is_none() {
            bail!(Type, "'NoneType' object cannot be interpreted as an integer");
        }
        base = expand_dims(&base.to_array()?, &opts.axis)?.into();
    }
    let linear =
        LinspaceOpts { endpoint: opts.endpoint, axis: opts.axis.clone(), ..Default::default() };
    let y = linspace_with(start, stop, num, &linear)?.samples;
    let powers = ufuncs::POWER.call([base, y.into()])?;
    match &opts.dtype {
        Some(dtype) => powers.astype_with(dtype, &NO_COPY),
        None => Ok(powers),
    }
}

/// Options of [`geomspace_with`].
#[derive(Clone, Debug)]
pub struct GeomspaceOpts {
    /// Is `stop` the last sample?
    pub endpoint: bool,
    /// Dtype of the result; by default the common one of the ends, and at least
    /// `float64`.
    pub dtype: Option<DType>,
    /// Where the samples are in the shape of the result, if the ends are arrays.
    pub axis: Axis,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for GeomspaceOpts {
    fn default() -> Self {
        GeomspaceOpts { endpoint: true, dtype: None, axis: Axis::One(0), __more: () }
    }
}

/// `num` numbers from `start` to `stop`, both included, each of which is a constant
/// multiple of the one before. Complex numbers follow a logarithmic spiral. Neither end
/// can be zero.
///
/// ```
/// use rustynumpy_core::manip::geomspace;
/// assert_eq!(geomspace(-1, -8, 4)?.to_vec::<f64>()?, [-1.0, -2.0, -4.0, -8.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn geomspace(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
) -> Result<NdArray> {
    geomspace_with(start, stop, num, &GeomspaceOpts::default())
}

/// `np.geomspace(start, stop, num, endpoint, dtype, axis)`
pub fn geomspace_with(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    num: impl SignedArg,
    opts: &GeomspaceOpts,
) -> Result<NdArray> {
    let (start, stop, num) = (start.into().to_array()?, stop.into().to_array()?, num.to_isize());
    if any_zero(&start)? || any_zero(&stop)? {
        bail!(Value, "Geometric sequence cannot include zero");
    }
    let given = opts.dtype.clone().unwrap_or(DType::F64);
    let typed = zeros((), &given)?;
    let dt = result_type([
        ResultArg::from(&start),
        ResultArg::from(&stop),
        ResultArg::from(num as f64),
        ResultArg::from(&typed),
    ])?;
    let dtype = opts.dtype.clone().unwrap_or_else(|| dt.clone());
    let (start, stop) = (start.astype(&dt)?, stop.astype(&dt)?);

    // Rotate the start to the positive real numbers, so that its logarithm exists and
    // no small parts appear that should be zero.
    let sign = ufuncs::SIGN.call([(&start).into()])?;
    ufuncs::DIVIDE.call_into([(&start).into(), (&sign).into()], &start)?;
    let stop = ufuncs::DIVIDE.call([stop.into(), (&sign).into()])?;

    let first = ufuncs::LOG10.call([(&start).into()])?;
    let last = ufuncs::LOG10.call([(&stop).into()])?;
    let powers = LogspaceOpts { endpoint: opts.endpoint, dtype: Some(dt), ..Default::default() };
    let mut result = logspace_with(first, last, num, &powers)?;

    // `10**log10(x)` need not be `x`.
    if num > 0 {
        result.set_i(0, start)?;
        if num > 1 && opts.endpoint {
            result.set_i(-1, stop)?;
        }
    }
    ufuncs::MULTIPLY.call_into([(&result).into(), sign.into()], &result)?;
    if !is_zero(&opts.axis) {
        result = moveaxis(&result, 0, &opts.axis)?;
    }
    result.astype_with(dtype, &NO_COPY)
}
