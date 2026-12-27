//! Drawing from distributions into arrays: the shared code of `_common.pyx`.

use super::state::{Source, session};
use super::{Checked, OrRaiseRandom, all_of, any_of, c_integer, dtype_of, np};
use crate::array::ctors::as_array_of;
use crate::prelude::*;
use crate::support::convert::{shape_arg, vec_for};
use crate::support::type_name_of;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyFloat, PyInt};
use rustynumpy_core::Element;
use rustynumpy_core::random_kernels::constraints::{
    Constraint, LEGACY_POISSON_LAM_MAX, POISSON_LAM_MAX,
};
use rustynumpy_core::raw::StridedLoop;
use std::ffi::c_long;

/// Types of results. Single numbers become Python numbers.
pub trait Output: Element + Default {
    fn into_number(self, py: Python<'_>) -> Obj<'_>;
}

impl Output for f64 {
    fn into_number(self, py: Python<'_>) -> Obj<'_> {
        PyFloat::new(py, self).into_any()
    }
}

impl Output for f32 {
    fn into_number(self, py: Python<'_>) -> Obj<'_> {
        PyFloat::new(py, self.into()).into_any()
    }
}

impl Output for i64 {
    fn into_number(self, py: Python<'_>) -> Obj<'_> {
        PyInt::new(py, self).into_any()
    }
}

/// An argument, unless it is `None`.
pub fn given<'a, 'py>(arg: Option<&'a Obj<'py>>) -> Option<&'a Obj<'py>> {
    arg.filter(|arg| !arg.is_none())
}

/// The value of a parameter: a `double` or an `int64_t`, as the parameter says.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Bits(u64);

impl Bits {
    #[inline(always)]
    pub fn f(self) -> f64 {
        f64::from_bits(self.0)
    }

    #[inline(always)]
    pub fn i(self) -> i64 {
        self.0 as i64
    }
}

/// The C type of a parameter.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Double,
    /// Rounded to `float` first.
    Float,
    Int64,
}

/// A parameter of a distribution.
#[derive(Clone, Copy)]
pub struct Param<'a, 'py> {
    /// What the caller passed, unless it was left out.
    object: Option<&'a Obj<'py>>,
    default: f64,
    name: &'a str,
    constraint: Constraint,
    kind: Kind,
}

impl<'a, 'py> Param<'a, 'py> {
    /// A `double`.
    pub fn new(object: &'a Obj<'py>, name: &'a str, constraint: Constraint) -> Param<'a, 'py> {
        Param::with_default(Some(object), 0.0, name, constraint)
    }

    /// A `double` that can be left out.
    pub fn with_default(
        object: Option<&'a Obj<'py>>,
        default: f64,
        name: &'a str,
        constraint: Constraint,
    ) -> Param<'a, 'py> {
        Param {
            object,
            default,
            name,
            constraint,
            kind: Kind::Double,
        }
    }

    /// A `double` whose value is known.
    pub fn known(value: f64, name: &'a str, constraint: Constraint) -> Param<'a, 'py> {
        Param::with_default(None, value, name, constraint)
    }

    /// A `float`.
    pub fn float(object: &'a Obj<'py>, name: &'a str, constraint: Constraint) -> Param<'a, 'py> {
        Param {
            kind: Kind::Float,
            ..Param::new(object, name, constraint)
        }
    }

    /// An `int64_t`.
    pub fn int64(object: &'a Obj<'py>, name: &'a str, constraint: Constraint) -> Param<'a, 'py> {
        Param {
            kind: Kind::Int64,
            ..Param::new(object, name, constraint)
        }
    }

    /// Whether the parameter is a plain Python number, which would become an
    /// array without dimensions. The conversion can fail for large integers, and the one to
    /// `float` can give a warning, so these have to happen.
    fn is_plain(&self) -> bool {
        self.object.is_none_or(|object| {
            // SAFETY: plain C API calls on a live object.
            unsafe {
                let (ptr, mut overflow) = (object.as_ptr(), 0);
                if self.kind == Kind::Float || ffi::PyLong_CheckExact(ptr) == 0 {
                    return self.kind == Kind::Double && ffi::PyFloat_CheckExact(ptr) != 0;
                }
                ffi::PyLong_AsLongLongAndOverflow(ptr, &mut overflow);
                overflow == 0
            }
        })
    }

    /// The value of a parameter that is a single number.
    fn bits(&self) -> PyResult<Bits> {
        let Some(object) = self.object else {
            return Ok(Bits(self.default.to_bits()));
        };
        if self.kind == Kind::Int64 {
            let value: i64 = c_integer(object, "int64_t")?;
            return Ok(Bits(value as u64));
        }
        // SAFETY: a plain C API call on a live object.
        let value = unsafe { ffi::PyFloat_AsDouble(object.as_ptr()) };
        if value == -1.0
            && let Some(err) = PyErr::take(object.py())
        {
            return Err(err);
        }
        Ok(Bits(match self.kind {
            Kind::Float => f64::from(value as f32).to_bits(),
            _ => value.to_bits(),
        }))
    }

    /// The value of a parameter that is a single `double`.
    pub fn double(&self) -> PyResult<f64> {
        self.bits().map(Bits::f)
    }

    /// The value of a parameter that is a single `int64_t`.
    pub fn integer(&self) -> PyResult<i64> {
        self.bits().map(Bits::i)
    }

    /// The parameter as an array of `double` or `int64_t`.
    pub fn to_array(self, py: Python<'py>) -> PyResult<Checked<'py>> {
        let aligned = ArrayFlags::ALIGNED;
        let Some(object) = self.object else {
            let number = PyFloat::new(py, self.default);
            return as_array_of(&number, &dtype_of::<f64>(), aligned).map(Checked::new);
        };
        let array = match self.kind {
            Kind::Int64 => as_array_of(object, &dtype_of::<i64>(), aligned),
            Kind::Double => as_array_of(object, &dtype_of::<f64>(), aligned),
            Kind::Float => {
                let flags = aligned | ArrayFlags::FORCECAST;
                let array = as_array_of(object, &dtype_of::<f32>(), flags)?;
                as_array_of(&array, &dtype_of::<f64>(), aligned)
            }
        };
        array.map(Checked::new)
    }

    fn as_double(&self, value: Bits) -> f64 {
        match self.kind {
            Kind::Int64 => value.i() as f64,
            _ => value.f(),
        }
    }

    /// `check_constraint`
    fn check(&self, value: Bits) -> PyResult<()> {
        let value = self.as_double(value);
        self.constraint.check(self.name, value).or_raise()
    }

    /// `check_array_constraint`
    pub fn check_array(&self, Checked { array, layout }: &Checked<'py>) -> PyResult<()> {
        if matches!(self.constraint, Constraint::None) {
            return Ok(());
        }
        // NumPy also looks at the numbers themselves in one case.
        let is_contiguous = layout.is_c_contiguous() || layout.is_f_contiguous();
        let is_plain = matches!(self.constraint, Constraint::Bounded01) && is_contiguous;
        if !array.is_base_class() && !is_plain {
            return self.check_by_functions(array);
        }
        let is_valid = all(layout, |value| {
            self.constraint
                .check(self.name, self.as_double(value))
                .is_ok()
        });
        if is_valid {
            return Ok(());
        }
        // Which error it is depends on all elements.
        let mut values = vec_for(layout.size())?;
        all(layout, |value| {
            values.push(self.as_double(value));
            true
        });
        self.constraint.check_all(self.name, values).or_raise()
    }

    /// `check_array_constraint` for an array of another class. Functions can do something else
    /// for it: those for `np.ma.MaskedArray` leave out the masked elements.
    fn check_by_functions(&self, array: &Obj<'py>) -> PyResult<()> {
        let np = np(array.py())?;
        let number = |value: f64| PyFloat::new(array.py(), value).into_any();
        let any = |comparison: &str, limit: f64| any_of(comparison, array, &number(limit));
        let all = |comparison: &str, limit: f64| all_of(comparison, array, &number(limit));
        let is_nan = || np.call_method1("isnan", (array,));
        // The error only depends on what is wrong: numbers that are too low or too high, or NaN.
        let (low, high) = (-1.0, f64::INFINITY);
        let wrong = match self.constraint {
            Constraint::None => None,
            Constraint::NonNegative => {
                let is_number = np.call_method1("logical_not", (is_nan()?,))?;
                let is_negative = np.call_method1("signbit", (array,))?;
                any_of("logical_and", &is_number, &is_negative)?.then_some(low)
            }
            Constraint::PositiveNotNan if np.call_method1("any", (is_nan()?,))?.is_truthy()? => {
                Some(f64::NAN)
            }
            Constraint::Positive | Constraint::PositiveNotNan => {
                any("less_equal", 0.0)?.then_some(low)
            }
            Constraint::Bounded01 => {
                (!all("greater_equal", 0.0)? || !all("less_equal", 1.0)?).then_some(low)
            }
            Constraint::BoundedGt01 => {
                (!all("greater", 0.0)? || !all("less_equal", 1.0)?).then_some(low)
            }
            Constraint::BoundedLt01 => {
                (!all("greater_equal", 0.0)? || !all("less", 1.0)?).then_some(low)
            }
            Constraint::Gt1 => (!all("greater", 1.0)?).then_some(low),
            Constraint::Gte1 => (!all("greater_equal", 1.0)?).then_some(low),
            Constraint::Poisson if !all("less_equal", POISSON_LAM_MAX)? => Some(high),
            Constraint::LegacyPoisson if !all("less_equal", LEGACY_POISSON_LAM_MAX)? => Some(high),
            Constraint::Poisson
            | Constraint::LegacyPoisson
            | Constraint::LegacyNonNegativeInboundsLong
                if !all("greater_equal", 0.0)? =>
            {
                Some(low)
            }
            Constraint::Poisson | Constraint::LegacyPoisson => None,
            Constraint::LegacyNonNegativeInboundsLong => {
                (!all("less_equal", c_long::MAX as f64)?).then_some(high)
            }
        };
        wrong.map_or(Ok(()), |wrong| {
            self.constraint.check_all(self.name, [wrong]).or_raise()
        })
    }
}

/// Whether `f` is true for all elements of an array of `double` or `int64_t`.
pub fn all(array: &RawArray, mut f: impl FnMut(Bits) -> bool) -> bool {
    let ops = [(array.data, &array.strides[..])];
    let mut result = true;
    StridedLoop::new_c_order(&array.shape, ops)
        .for_each(|[data], [stride], n| {
            // SAFETY: an aligned element of the array.
            let element = |i| unsafe { data.wrapping_offset(i * stride).cast::<Bits>().read() };
            result = result && (0..n as isize).all(|i| f(element(i)));
            Ok(())
        })
        .expect("does not fail");
    result
}

/// Converts parameters to arrays, or returns `None` if all are single numbers.
pub fn to_arrays<'py, const N: usize>(
    py: Python<'py>,
    params: &[Param<'_, 'py>; N],
) -> PyResult<Option<[Checked<'py>; N]>> {
    let mut arrays = [const { None }; N];
    let mut is_scalar = true;
    for (slot, param) in arrays.iter_mut().zip(params) {
        if !param.is_plain() {
            let array = param.to_array(py)?;
            is_scalar &= array.layout.ndim() == 0;
            *slot = Some(array);
        }
    }
    if is_scalar {
        return Ok(None);
    }
    for (slot, param) in arrays.iter_mut().zip(params) {
        if slot.is_none() {
            *slot = Some(param.to_array(py)?);
        }
    }
    Ok(Some(arrays.map(|array| {
        array.expect("all parameters were converted")
    })))
}

/// `np.empty(size, dtype)`
pub fn empty<'py>(size: &Obj<'py>, dtype: &DType) -> PyResult<Arr<'py>> {
    PyArray::empty(size.py(), &shape_arg(size)?, dtype, Order::C)
}

/// Whether an array can be filled as if it were an array in C.
fn is_fillable(array: &Arr<'_>, contiguous: ArrayFlags) -> bool {
    let wanted = contiguous | ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE;
    array.flags().contains(wanted) && array.dtype().is_native()
}

/// Checks the argument `out`.
fn check_output<'py>(
    out: &Obj<'py>,
    dtype: &DType,
    size: Option<&Obj<'py>>,
    require_c_array: bool,
) -> PyResult<Checked<'py>> {
    let py = out.py();
    let Ok(array) = out.cast::<PyArray>() else {
        return Err(PyTypeError::new_err(format!(
            "Supplied output must be an array, not '{}'",
            type_name_of(out)
        )));
    };
    if !is_fillable(array, ArrayFlags::C_CONTIGUOUS)
        && (require_c_array || !is_fillable(array, ArrayFlags::F_CONTIGUOUS))
    {
        let kind = if require_c_array { "C-" } else { "" };
        return Err(PyValueError::new_err(format!(
            "Supplied output array must be {kind}contiguous, writable, aligned, and in machine byte-order."
        )));
    }
    if array.dtype() != dtype {
        return Err(PyTypeError::new_err(format!(
            "Supplied output array has the wrong type. Expected {}, got {}",
            PyDescr::from_dtype(py, dtype).str()?,
            array.descr().str()?,
        )));
    }
    let checked = Checked::new(array.clone());
    if let Some(size) = size {
        let size = match py.get_type::<PyTuple>().call1((size,)) {
            Err(err) if err.is_instance_of::<PyTypeError>(py) => {
                PyTuple::new(py, [size])?.into_any()
            }
            size => size?,
        };
        if size.ne(PyTuple::new(py, &checked.layout.shape[..])?)? {
            return Err(PyValueError::new_err(
                "size must match out.shape when used together",
            ));
        }
    }
    Ok(checked)
}

/// The error of `validate_output_shape`.
pub fn incompatible_size(py: Python<'_>, size: &[isize], inputs: &[isize]) -> PyResult<PyErr> {
    Ok(PyValueError::new_err(format!(
        "Output size {} is not compatible with broadcast dimensions of inputs {}.",
        PyTuple::new(py, size)?.repr()?,
        PyTuple::new(py, inputs)?.repr()?
    )))
}

/// What to do for a call.
#[allow(clippy::large_enum_variant)] // there is one at a time
enum Plan<'py> {
    /// Draw a single number.
    One(SmallVec<[Bits; 3]>),
    /// Fill an array, always with the same parameters.
    Same(SmallVec<[Bits; 3]>, Checked<'py>),
    /// Fill an array from parameters with these strides.
    Each(SmallVec<[(Checked<'py>, Dims); 3]>, Checked<'py>),
}

fn plan<'py, const N: usize>(
    py: Python<'py>,
    params: &[Param<'_, 'py>; N],
    dtype: &DType,
    size: Option<&Obj<'py>>,
    out: Option<&Obj<'py>>,
) -> PyResult<Plan<'py>> {
    let size = given(size);
    let out = match given(out) {
        Some(out) => Some(check_output(out, dtype, size, N > 0)?),
        None => None,
    };
    let Some(arrays) = to_arrays(py, params)? else {
        let mut values = SmallVec::new();
        for param in params {
            let value = param.bits()?;
            param.check(value)?;
            values.push(value);
        }
        return Ok(match (out, size) {
            (Some(out), _) => Plan::Same(values, out),
            (None, Some(size)) => Plan::Same(values, Checked::new(empty(size, dtype)?)),
            (None, None) => Plan::One(values),
        });
    };

    for (param, array) in params.iter().zip(&arrays) {
        param.check_array(array)?;
    }
    // In _common.pyx only cont_broadcast_1 accepts out. The other
    // broadcasting functions validate that argument, then allocate.
    let out = if N > 1 { None } else { out };
    // The shape that all arrays have together.
    let broadcast = |result: Option<&Checked<'py>>| {
        let arrays = result.into_iter().chain(&arrays);
        let layouts: SmallVec<[&RawArray; 4]> = arrays.map(|array| &array.layout).collect();
        rustynumpy_core::index::broadcast(&layouts).or_raise()
    };
    let result = match (out, size) {
        (None, None) => Checked::new(PyArray::empty(py, &broadcast(None)?, dtype, Order::C)?),
        (out, size) => {
            let result = match (out, size) {
                (Some(out), _) => out,
                (None, size) => Checked::new(empty(size.expect("out or size is given"), dtype)?),
            };
            let shape = broadcast(Some(&result))?;
            if shape != result.layout.shape {
                return Err(incompatible_size(py, &result.layout.shape, &shape)?);
            }
            result
        }
    };
    let mut operands = SmallVec::new();
    for array in arrays {
        let strides = array.layout.broadcast_strides(&result.layout.shape);
        operands.push((array, strides.or_raise()?));
    }
    Ok(Plan::Each(operands, result))
}

/// `cont`, `cont_f` and `disc`: draws one number or an array from a
/// distribution with `N` parameters, which are broadcast together.
pub fn draw<'py, S: Source, O: Output, const N: usize>(
    py: Python<'py>,
    source: &S,
    size: Option<&Obj<'py>>,
    out: Option<&Obj<'py>>,
    params: [Param<'_, 'py>; N],
    mut f: impl FnMut(&mut S::Rng, [Bits; N]) -> O,
) -> PyResult<Obj<'py>> {
    let result = match plan(py, &params, &dtype_of::<O>(), size, out)? {
        Plan::One(values) => {
            let values = std::array::from_fn(|i| values[i]);
            let value = session(py, source, false, |rng| f(rng, values))?;
            return Ok(value.into_number(py));
        }
        Plan::Same(values, result) => {
            let values: [Bits; N] = std::array::from_fn(|i| values[i]);
            let (target, len) = (result.layout.data.cast::<O>(), result.layout.size());
            session(py, source, true, |rng| {
                for i in 0..len {
                    // SAFETY: the array is contiguous and aligned, and has `len`
                    // elements.
                    unsafe { target.add(i).write(f(rng, values)) };
                }
            })?;
            result
        }
        Plan::Each(operands, result) => {
            let ops: [_; N] = std::array::from_fn(|i| {
                let (array, strides) = &operands[i];
                (array.layout.data, &strides[..])
            });
            let run = StridedLoop::new_c_order(&result.layout.shape, ops);
            let mut target = result.layout.data.cast::<O>();
            session(py, source, true, |rng| {
                let done = run.for_each(|mut params, strides, n| {
                    for _ in 0..n {
                        // SAFETY: the pointers go through the aligned elements
                        // of the broadcast parameters, and `target` through
                        // those of the contiguous result, which has as many.
                        unsafe {
                            let values = params.map(|param| param.cast::<Bits>().read());
                            target.write(f(rng, values));
                            target = target.add(1);
                        }
                        for (param, stride) in params.iter_mut().zip(strides) {
                            *param = param.wrapping_offset(stride);
                        }
                    }
                    Ok(())
                });
                done.expect("the loop does not fail");
            })?;
            result
        }
    };
    Ok(result.array.into_any())
}

/// `double_fill` and `float_fill`: distributions that have a function to fill
/// a whole array.
pub fn fill<'py, S: Source, O: Output>(
    py: Python<'py>,
    source: &S,
    size: Option<&Obj<'py>>,
    out: Option<&Obj<'py>>,
    f: impl FnOnce(&mut S::Rng, &mut [O]),
) -> PyResult<Obj<'py>> {
    match plan(py, &[], &dtype_of::<O>(), size, out)? {
        Plan::Same(_, result) => {
            let (data, len) = (result.layout.data.cast::<O>(), result.layout.size());
            session(py, source, true, |rng| {
                // SAFETY: the array is contiguous and aligned, and has `len`
                // elements. As in NumPy, nobody must use `out` meanwhile.
                f(rng, unsafe { std::slice::from_raw_parts_mut(data, len) });
            })?;
            Ok(result.array.into_any())
        }
        _ => {
            let mut value = [O::default()];
            session(py, source, false, |rng| f(rng, &mut value))?;
            Ok(value[0].into_number(py))
        }
    }
}

/// A method that draws from a distribution. Lists the parameters with their
/// defaults and constraints:
/// `distribution!(normal(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_normal(rng, loc, scale));`
macro_rules! distribution {
    (
        $name:ident($($param:ident $(= $default:literal)?: $constraint:ident),*);
        $source:path => |$rng:ident| $draw:expr $(; $convert:path)?
    ) => {
        fn $name<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            use $crate::random::draw::draw;
            // The parameters without a default come first.
            const REQUIRED: usize = 0 $(+ $crate::random::draw::distribution!(@one $($default)?))*;
            const NAMES: &[&str] = &[$(stringify!($param),)* "size"];
            const OPTIONAL: usize = NAMES.len() - REQUIRED;
            let required: [&str; REQUIRED] = std::array::from_fn(|i| NAMES[i]);
            let optional: [&str; OPTIONAL] = std::array::from_fn(|i| NAMES[REQUIRED + i]);
            let (required, optional) = args.parse_cython(stringify!($name), required, optional)?;
            let mut given = required.into_iter().map(Some).chain(optional);
            let mut next = || given.next().flatten();
            let params = [$({
                let default = 0.0 $(+ $default)?;
                let constraint = rustynumpy_core::random_kernels::constraints::Constraint::$constraint;
                $crate::random::draw::Param::with_default(next(), default, stringify!($param), constraint)
            }),*];
            let size = next();
            let source = $source($crate::random::state::state(slf));
            let result = draw(args.py(), &source, size, None, params, |$rng, [$($param),*]| {
                $(let $param = $crate::random::draw::Bits::f($param);)*
                $draw
            })?;
            $(let result = $convert(result)?;)?
            Ok(result)
        }
    };
    (@one) => { 1 };
    (@one $default:literal) => { 0 };
}
pub(super) use distribution;
