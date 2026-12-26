//! What the methods of `Generator` and `RandomState` share: limits of parameters, broadcasting, and
//! filling arrays (`random/_common.pyx`).

use std::ffi::c_long;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};
use pyo3::{BoundObject, IntoPyObject};
use rustynumpy_core::args::{Casting, Dims, fmt_tuple};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::array::broadcast;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::element::Element;

use super::convert::{self, Walk, elements};
use super::source::{Bits, Source};
use crate::runtime::{Object, OrRaise};
use crate::{array, dtype};

/// The largest `lam` for which a `Generator` draws from the Poisson distribution.
pub const POISSON_LAM_MAX: f64 = 9.223372006484771e18;

/// What a parameter has to fulfil.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    None,
    NonNegative,
    Positive,
    PositiveNotNan,
    Bounded01,
    BoundedGt01,
    BoundedLt01,
    Gt1,
    Gte1,
    /// Also for `RandomState`, whose limit is the same where a C `long` has 64 bits.
    Poisson,
    /// The parameters of `RandomState.hypergeometric`.
    NonNegativeLong,
}
use Constraint as C;

impl Constraint {
    /// `check_constraint`
    pub fn check(self, value: f64, name: &str) -> PyResult<()> {
        let message = match self {
            C::NonNegative if !value.is_nan() && value.is_sign_negative() => format!("{name} < 0"),
            C::PositiveNotNan if value.is_nan() => format!("{name} must not be NaN"),
            C::Positive | C::PositiveNotNan if value <= 0.0 => format!("{name} <= 0"),
            C::Bounded01 if !(0.0..=1.0).contains(&value) => {
                format!("{name} < 0, {name} > 1 or {name} is NaN")
            }
            C::BoundedGt01 if !(value > 0.0 && value <= 1.0) => {
                format!("{name} <= 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedLt01 if !(0.0..1.0).contains(&value) => {
                format!("{name} < 0, {name} >= 1 or {name} is NaN")
            }
            C::Gt1 if value.is_nan() || value <= 1.0 => format!("{name} <= 1 or {name} is NaN"),
            C::Gte1 if value.is_nan() || value < 1.0 => format!("{name} < 1 or {name} is NaN"),
            C::Poisson if value.is_nan() || value < 0.0 => format!("{name} < 0 or {name} is NaN"),
            C::Poisson if value > POISSON_LAM_MAX => format!("{name} value too large"),
            C::NonNegativeLong if value < 0.0 => format!("{name} < 0"),
            C::NonNegativeLong if value > c_long::MAX as f64 => {
                format!(
                    "{name} is out of bounds for long, consider using \
                     the new generator API for 64bit integers."
                )
            }
            _ => return Ok(()),
        };
        Err(PyValueError::new_err(message))
    }

    /// `check_array_constraint`, whose messages are not always the same.
    pub fn check_all<I: Iterator<Item = f64>>(
        self,
        values: impl Fn() -> I,
        name: &str,
    ) -> PyResult<()> {
        let any = |test: fn(f64) -> bool| values().any(test);
        let message = match self {
            C::NonNegative if any(|v| !v.is_nan() && v.is_sign_negative()) => format!("{name} < 0"),
            C::PositiveNotNan if any(f64::is_nan) => format!("{name} must not be NaN"),
            C::Positive | C::PositiveNotNan if any(|v| v <= 0.0) => format!("{name} <= 0"),
            C::Bounded01 if any(|v| !(0.0..=1.0).contains(&v)) => {
                format!("{name} < 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedGt01 if any(|v| v.is_nan() || v <= 0.0 || v > 1.0) => {
                format!("{name} <= 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedLt01 if any(|v| !(0.0..1.0).contains(&v)) => {
                format!("{name} < 0, {name} >= 1 or {name} contains NaNs")
            }
            C::Gt1 if any(|v| v.is_nan() || v <= 1.0) => {
                format!("{name} <= 1 or {name} contains NaNs")
            }
            C::Gte1 if any(|v| v.is_nan() || v < 1.0) => {
                format!("{name} < 1 or {name} contains NaNs")
            }
            C::Poisson if any(|v| v.is_nan() || v > POISSON_LAM_MAX) => {
                format!("{name} value too large")
            }
            C::Poisson if any(|v| v < 0.0) => format!("{name} < 0 or {name} contains NaNs"),
            C::NonNegativeLong if any(|v| v < 0.0) => format!("{name} < 0"),
            _ => return Ok(()),
        };
        Err(PyValueError::new_err(message))
    }

    fn check_array(self, array: &NdArray, name: &str, integers: bool) -> PyResult<()> {
        match (self, integers) {
            (C::None, _) => Ok(()),
            (_, true) => self.check_all(|| elements::<i64>(array).map(|v| v as f64), name),
            (_, false) => self.check_all(|| elements::<f64>(array), name),
        }
    }
}

/// A parameter of a distribution.
#[derive(Clone, Copy)]
pub struct Param<'a, 'py> {
    value: Value<'a, 'py>,
    integer: bool,
    name: &'static str,
    constraint: Constraint,
}

#[derive(Clone, Copy)]
enum Value<'a, 'py> {
    Object(&'a Object<'py>),
    Number(Number),
    Array(&'a NdArray),
}

impl<'a, 'py> Param<'a, 'py> {
    pub fn new(value: &'a Object<'py>, name: &'static str, constraint: Constraint) -> Self {
        Param { value: Value::Object(value), integer: false, name, constraint }
    }
    /// A parameter that need not be given.
    pub fn or(
        value: Option<&'a Object<'py>>,
        default: f64,
        name: &'static str,
        constraint: Constraint,
    ) -> Self {
        match value {
            Some(value) => Param::new(value, name, constraint),
            None => Param::number(default, name, constraint),
        }
    }
    pub fn number(value: f64, name: &'static str, constraint: Constraint) -> Self {
        let value = Value::Number(Number::from_f64(value));
        Param { value, integer: false, name, constraint }
    }
    pub fn int(value: i64, name: &'static str, constraint: Constraint) -> Self {
        let value = Value::Number(Number::from_i64(value));
        Param { value, integer: true, name, constraint }
    }
    /// An array of `float64`, unless `integer` says otherwise.
    pub fn array(value: &'a NdArray, name: &'static str, constraint: Constraint) -> Self {
        Param { value: Value::Array(value), integer: false, name, constraint }
    }
    /// A parameter of type `int64_t`. Arrays must have this type already.
    pub fn integer(mut self) -> Self {
        self.integer = true;
        self
    }

    /// The parameter as an array, unless it is clearly a single number: then this one becomes the
    /// value.
    fn convert(&mut self) -> PyResult<Option<NdArray>> {
        match self.value {
            Value::Number(_) => Ok(None),
            Value::Array(array) => Ok(Some(array.clone())),
            Value::Object(value) if is_number(value) => {
                self.value = Value::Number(self.to_number()?);
                Ok(None)
            }
            Value::Object(value) if self.integer => {
                convert::to_array(value, &DType::I64, Casting::Safe).map(Some)
            }
            Value::Object(value) => convert::to_array(value, &DType::F64, Casting::Safe).map(Some),
        }
    }

    /// The single number, before it is checked. An array has no dimensions.
    fn to_number(self) -> PyResult<Number> {
        Ok(match self.value {
            Value::Number(value) => value,
            Value::Array(array) => Number::from_array(array),
            Value::Object(value) if self.integer => Number(convert::int64(value)? as u64),
            Value::Object(value) => Number(convert::double(value)?.to_bits()),
        })
    }

    fn check(&self, value: Number) -> PyResult<()> {
        let value = if self.integer { value.i() as f64 } else { value.f() };
        self.constraint.check(value, self.name)
    }
}

/// Is the object a number for which no array has to be made?
pub fn is_number(object: &Object<'_>) -> bool {
    object.is_exact_instance_of::<PyFloat>() || object.is_exact_instance_of::<PyInt>()
}

/// The value of a parameter: a double or an `int64_t`.
#[derive(Clone, Copy, Default)]
pub struct Number(u64);

impl Number {
    pub fn from_i64(value: i64) -> Number {
        Number(value as u64)
    }
    pub fn from_f64(value: f64) -> Number {
        Number(value.to_bits())
    }
    /// The first element of an array of either type.
    pub fn from_array(array: &NdArray) -> Number {
        Number(elements::<u64>(array).next().unwrap_or_default())
    }
    #[inline(always)]
    pub fn f(self) -> f64 {
        f64::from_bits(self.0)
    }
    #[inline(always)]
    pub fn i(self) -> i64 {
        self.0 as i64
    }
}

/// `cont` and `disc`: one draw for each element of the parameters, or for each of an array with the
/// dimensions `size` or the array `out`. A single one is returned as a Python number.
pub fn draws<'py, T, const N: usize>(
    source: &Source,
    py: Python<'py>,
    mut params: [Param<'_, 'py>; N],
    size: Option<&Object<'py>>,
    out: Option<&Object<'py>>,
    mut draw: impl FnMut(&mut Bits, [Number; N]) -> T,
) -> PyResult<Object<'py>>
where
    T: Element + Copy + IntoPyObject<'py>,
{
    let out = out.map(|out| check_output(out, &T::DTYPE, size, N > 0)).transpose()?;
    let mut arrays: [Option<NdArray>; N] = [const { None }; N];
    for (array, param) in arrays.iter_mut().zip(&mut params) {
        *array = param.convert()?;
    }
    if arrays.iter().flatten().any(|array| array.ndim() != 0) {
        return broadcast_draws(source, py, params, arrays, size, out, draw);
    }
    let mut numbers = [Number::default(); N];
    // `binomial` converts both parameters before it checks the first one.
    let check_last = params.iter().any(|param| param.integer);
    for (number, param) in numbers.iter_mut().zip(&params) {
        *number = param.to_number()?;
        if !check_last {
            param.check(*number)?;
        }
    }
    if check_last {
        params.iter().zip(numbers).try_for_each(|(param, number)| param.check(number))?;
    }
    if size.is_none() && out.is_none() {
        let value = source.draw(py, |bits| draw(bits, numbers))?;
        return Ok(value.into_pyobject(py).map_err(Into::into)?.into_any().into_bound());
    }
    let (result, array) = output::<T>(py, size, out)?;
    source.draw(py, |bits| {
        // SAFETY: a contiguous array of `T` whose memory nobody else looks at while the draws run.
        unsafe { array.fill(|| draw(bits, numbers)) }
    })?;
    Ok(result)
}

/// The array that results go to.
pub type Output<'py, T> = (Object<'py>, Target<T>);

/// A contiguous array of `T`.
pub struct Target<T> {
    handle: NdArray,
    element: std::marker::PhantomData<T>,
}

impl<T: Element + Copy> Target<T> {
    fn new(handle: NdArray) -> Target<T> {
        assert!(
            handle.dtype().is_equivalent(&T::DTYPE)
                && (handle.is_c_contiguous() || handle.is_f_contiguous())
        );
        Target { handle, element: std::marker::PhantomData }
    }

    /// Write every element.
    ///
    /// # Safety
    /// Nothing else may use the memory in the meantime, except for `next` itself.
    #[inline]
    pub unsafe fn fill(&self, mut next: impl FnMut() -> T) {
        let at = self.handle.data_ptr().cast::<T>();
        for i in 0..self.handle.size() {
            // SAFETY: an element of the contiguous, writeable array.
            unsafe { at.add(i).write(next()) };
        }
    }

    /// The elements.
    ///
    /// # Safety
    /// Nothing else may use the memory as long as the slice exists.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self) -> &mut [T] {
        let n = self.handle.size();
        if n == 0 {
            return &mut [];
        }
        // SAFETY: the elements are contiguous, aligned and initialised.
        unsafe { std::slice::from_raw_parts_mut(self.handle.data_ptr().cast::<T>(), n) }
    }
}

/// `np.empty(size, T)`, or the array `out`.
pub fn output<'py, T: Element + Copy>(
    py: Python<'py>,
    size: Option<&Object<'py>>,
    out: Option<Object<'py>>,
) -> PyResult<Output<'py, T>> {
    match (out, size) {
        (Some(out), _) => {
            let handle = array::this(&out).handle();
            Ok((out, Target::new(handle)))
        }
        (None, Some(size)) => new_output(py, &convert::shape(size)?),
        (None, None) => new_output(py, &[]),
    }
}

/// `np.empty(shape, T)`
pub fn new_output<'py, T: Element + Copy>(
    py: Python<'py>,
    shape: &[usize],
) -> PyResult<Output<'py, T>> {
    let handle = NdArray::zeros(shape, T::DTYPE).or_raise()?;
    Ok((array::new(py, handle.clone())?, Target::new(handle)))
}

fn broadcast_draws<'py, T: Element + Copy, const N: usize>(
    source: &Source,
    py: Python<'py>,
    params: [Param<'_, 'py>; N],
    arrays: [Option<NdArray>; N],
    size: Option<&Object<'py>>,
    out: Option<Object<'py>>,
    mut draw: impl FnMut(&mut Bits, [Number; N]) -> T,
) -> PyResult<Object<'py>> {
    let mut made = Vec::with_capacity(N);
    for (array, param) in arrays.into_iter().zip(&params) {
        // Single numbers take part as arrays without dimensions.
        let array = match array {
            Some(array) => array,
            None if param.integer => NdArray::from_elem(param.to_number()?.i()),
            None => NdArray::from_elem(param.to_number()?.f()),
        };
        made.push(array);
    }
    for (array, param) in made.iter().zip(&params) {
        param.constraint.check_array(array, param.name, param.integer)?;
    }
    let shapes: Vec<&[usize]> = made.iter().map(NdArray::shape).collect();
    let (result, target) = match (&out, size) {
        (None, None) => new_output::<T>(py, &broadcast_shapes(&shapes)?)?,
        _ => output(py, size, out)?,
    };
    fits(target.handle.shape(), &shapes)?;
    let arrays: [&NdArray; N] = std::array::from_fn(|i| &made[i]);
    let mut walk = Walk::new(target.handle.shape(), arrays);
    let at = target.handle.data_ptr().cast::<T>();
    source.draw(py, |bits| {
        let mut i = 0;
        while let Some(places) = walk.next() {
            // SAFETY: elements of the arrays, which have eight bytes and are aligned. The output is
            // contiguous and has as many elements as there are steps. It can be one of the arrays:
            // like NumPy this reads each element before it writes to it.
            unsafe {
                let numbers = places.map(|place| Number(place.cast::<u64>().read()));
                at.add(i).write(draw(bits, numbers));
            }
            i += 1;
        }
    })?;
    Ok(result)
}

/// The common shape of arrays, as `np.broadcast` finds it.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> PyResult<Dims> {
    broadcast(shapes).or_raise()
}

/// Do arrays fit the shape of the output, which counts as the first one in errors
/// (`validate_output_shape`)?
fn fits(output: &[usize], shapes: &[&[usize]]) -> PyResult<()> {
    let all: Vec<&[usize]> = std::iter::once(output).chain(shapes.iter().copied()).collect();
    same_shape(output, &broadcast_shapes(&all)?)
}

/// `validate_output_shape`
pub fn same_shape(output: &[usize], inputs: &[usize]) -> PyResult<()> {
    if output == inputs {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "Output size {} is not compatible with broadcast dimensions of inputs {}.",
        fmt_tuple(output),
        fmt_tuple(inputs)
    )))
}

/// Can results of the type `wanted` be written to the array `out`?
pub fn check_output<'py>(
    out: &Object<'py>,
    wanted: &DType,
    size: Option<&Object<'py>>,
    c_order: bool,
) -> PyResult<Object<'py>> {
    let array = array::extract(out);
    let fits = array.as_ref().is_some_and(|array| {
        array.is_behaved()
            && array.is_writeable()
            && (array.is_c_contiguous() || (array.is_f_contiguous() && !c_order))
    });
    let (Some(array), true) = (array, fits) else {
        return Err(PyValueError::new_err(format!(
            "Supplied output array must be {}contiguous, writable, aligned, and in machine \
             byte-order.",
            if c_order { "C-" } else { "" }
        )));
    };
    let py = out.py();
    if !array.dtype().is_equivalent(wanted) {
        return Err(PyTypeError::new_err(format!(
            "Supplied output array has the wrong type. Expected {}, got {}",
            dtype::object(py, wanted)?.str()?.to_string_lossy(),
            dtype::object(py, array.dtype())?.str()?.to_string_lossy()
        )));
    }
    if let Some(size) = size {
        let sizes = match size.try_iter() {
            Ok(items) => PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?)?,
            Err(error) if error.is_instance_of::<PyTypeError>(py) => PyTuple::new(py, [size])?,
            Err(error) => return Err(error),
        };
        if sizes.ne(PyTuple::new(py, array.shape())?)? {
            let message = "size must match out.shape when used together";
            return Err(PyValueError::new_err(message));
        }
    }
    Ok(out.clone())
}

/// `double_fill` and `float_fill`: a function that fills slices.
pub fn fill<'py, T>(
    source: &Source,
    py: Python<'py>,
    size: Option<&Object<'py>>,
    out: Option<&Object<'py>>,
    fill: impl FnOnce(&mut Bits, &mut [T]),
) -> PyResult<Object<'py>>
where
    T: Element + Copy + Default + Into<f64>,
{
    if size.is_none() && out.is_none() {
        let mut value = [T::default()];
        source.draw(py, |bits| fill(bits, &mut value))?;
        let [value] = value;
        return Ok(value.into().into_pyobject(py)?.into_any());
    }
    let out = out.map(|out| check_output(out, &T::DTYPE, size, false)).transpose()?;
    let (result, target) = output::<T>(py, size, out)?;
    // SAFETY: only the draws run in the meantime, and those of a foreign bit generator have no
    // business with this array.
    source.draw(py, |bits| fill(bits, unsafe { target.slice() }))?;
    Ok(result)
}

/// `cont_f`: `float` draws with one parameter.
pub fn float_draws<'py>(
    source: &Source,
    py: Python<'py>,
    (value, name, constraint): (&Object<'py>, &'static str, Constraint),
    size: Option<&Object<'py>>,
    out: Option<&Object<'py>>,
    mut draw: impl FnMut(&mut Bits, f32) -> f32,
) -> PyResult<Object<'py>> {
    let out = out.map(|out| check_output(out, &DType::F32, size, true)).transpose()?;
    let array = convert::to_array(value, &DType::F32, Casting::Unsafe)?;
    if array.ndim() == 0 {
        let number = convert::double(value)? as f32;
        constraint.check(number as f64, name)?;
        if size.is_none() && out.is_none() {
            let value = source.draw(py, |bits| draw(bits, number))?;
            return Ok((value as f64).into_pyobject(py)?.into_any());
        }
        let (result, target) = output::<f32>(py, size, out)?;
        // SAFETY: see `draws`.
        source.draw(py, |bits| unsafe { target.fill(|| draw(bits, number)) })?;
        return Ok(result);
    }
    constraint.check_all(|| elements::<f32>(&array).map(f64::from), name)?;
    let (result, target) = match (&out, size) {
        (None, None) => new_output::<f32>(py, array.shape())?,
        _ => output(py, size, out)?,
    };
    fits(target.handle.shape(), &[array.shape()])?;
    let mut walk = Walk::new(target.handle.shape(), [&array]);
    source.draw(py, |bits| {
        // SAFETY: as in `broadcast_draws`.
        unsafe {
            target.fill(|| match walk.next() {
                Some([at]) => draw(bits, at.cast::<f32>().read()),
                None => unreachable!("both have the same number of elements"),
            })
        }
    })?;
    Ok(result)
}
