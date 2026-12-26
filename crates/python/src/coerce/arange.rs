//! `np.arange` for objects of which only Python knows how to calculate (`PyArray_ArangeObj` and
//! `_calc_length` in `_core/src/multiarray/ctors.c`), and for times (`datetime_arange` in
//! `datetime.c`).

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyDate, PyDelta, PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::{Casting, MAXDIMS, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::{self, ArangeOpts};
use rustynumpy_core::datetime::calendar::{
    cast_datetime_to_datetime, cast_timedelta_to_timedelta, datetime_arange_length, metadata_gcd,
};
use rustynumpy_core::dtype::{
    DType, DTypeClass, DateTimeMeta, DateTimeUnit, TypeNum, promote_types,
};

use super::{Request, discover::discover, operand};
use crate::array;
use crate::dtype::datetime::{datetime_from_object, timedelta_from_object};
use crate::runtime::{Object, OrRaise, objects};
use crate::scalars::types;

/// The values from `start` to `stop`, or from zero to `start` if there is no `stop`.
pub fn arange(
    start: &Object<'_>,
    stop: Option<&Object<'_>>,
    step: Option<&Object<'_>>,
    dtype: Option<DType>,
) -> PyResult<NdArray> {
    let given = [Some(start), stop, step].into_iter().flatten();
    if match &dtype {
        Some(dtype) => dtype.num().is_datetime(),
        None => given.clone().any(|value| is_datetime(value) || is_timedelta(value)),
    } {
        let (start, stop) = if let Some(stop) = stop { (Some(start), stop) } else { (None, start) };
        return times(start.filter(|start| !start.is_none()), stop, step, dtype.as_ref());
    }
    let py = start.py();
    let number = |value: i64| -> PyResult<Object<'_>> { Ok(value.into_pyobject(py)?.into_any()) };
    let step_or_one = step.map_or_else(|| number(1), |step| Ok(step.clone()))?;
    let (first, last) = match stop {
        Some(stop) => (start.clone(), stop),
        None => (number(0)?, start),
    };
    // Arrays of objects hold the results of the calculation itself, and user dtypes convert them.
    let from_objects = match &dtype {
        Some(dtype) => matches!(dtype.num(), TypeNum::Object | TypeNum::User),
        None => given.clone().any(is_huge),
    };
    if !from_objects && given.clone().all(is_simple) {
        let arrays = [&first, last, &step_or_one].map(array::is_array);
        let opts = ArangeOpts { dtype, arrays, ..Default::default() };
        return create::arange_with(
            operand(&first)?,
            operand(last)?,
            operand(&step_or_one)?,
            &opts,
        )
        .or_raise();
    }

    let dtype = match dtype {
        Some(dtype) => dtype,
        // At least `int64`, and `object` for what has nothing in common.
        None => given.into_iter().try_fold(DType::I64, |common, value| -> PyResult<DType> {
            let found = discover(value, MAXDIMS, &Request::default(), Some(true))?;
            let Some(found) = found.dtype else { return Ok(common) };
            Ok(promote_types(&found, &common).unwrap_or(DType::builtin(TypeNum::Object)))
        })?,
    };
    let native = dtype.to_native();
    let num = native.num();
    if !(num.is_bool() || num.is_number() || num == TypeNum::Object || has_fill(&native)) {
        return Err(PyTypeError::new_err(format!(
            "arange() not supported for inputs with DType {}.",
            dtype.class()
        )));
    }
    let (length, second) =
        length(&first, last, &step_or_one, num.is_complex()).map_err(|error| match error
            .is_instance_of::<PyOverflowError>(
            py,
        ) {
            true => PyValueError::new_err("Maximum allowed size exceeded"),
            false => error,
        })?;
    let made = NdArray::zeros(length, &native).or_raise()?;
    if let Some(second) = second {
        // SAFETY: the elements of a new array.
        unsafe {
            objects::store(&first, &native, made.data_ptr())?;
            if length > 1 {
                objects::store(&second, &native, made.data_ptr().add(native.itemsize()))?;
            }
        }
        create::continue_arange(&made).or_raise()?;
    }
    match dtype.is_equivalent(&native) {
        true => Ok(made),
        false => {
            let swapped = NdArray::zeros_order(length, &dtype, Order::C).or_raise()?;
            swapped.assign(&made).or_raise()?;
            Ok(swapped)
        }
    }
}

/// `datetime_arange`. Dates need both limits, but the second one can be a duration. Without a dtype,
/// or if it has no unit, the values decide about the unit.
fn times(
    start: Option<&Object<'_>>,
    stop: &Object<'_>,
    step: Option<&Object<'_>>,
    dtype: Option<&DType>,
) -> PyResult<NdArray> {
    if stop.is_none() {
        return Err(PyValueError::new_err("arange needs at least a stopping value"));
    }
    if step.is_some_and(is_datetime) {
        return Err(PyValueError::new_err("cannot use a datetime as a step in arange"));
    }
    let dates = match dtype {
        Some(dtype) => dtype.num() == TypeNum::DateTime,
        None => start.is_some_and(is_datetime) || is_datetime(stop),
    };
    if dates && start.is_none() {
        return Err(PyValueError::new_err(
            "arange requires both a start and a stop for NumPy datetime64 ranges",
        ));
    }
    let is_length =
        stop.is_instance_of::<PyInt>() || types::INTEGER.is_instance(stop) || is_timedelta(stop);
    let given = [(start, dates), (Some(stop), dates && !is_length), (step, false)];

    let dtype = dtype.filter(|dtype| dtype.datetime_meta().base != DateTimeUnit::Generic);
    let wanted = dtype.map(DType::datetime_meta);
    let mut values = [(0, DateTimeMeta::GENERIC); 3];
    for (value, (object, is_date)) in values.iter_mut().zip(given) {
        *value = match object {
            None => continue,
            Some(object) if is_date => datetime_from_object(object, wanted, Casting::SameKind)?,
            Some(object) => timedelta_from_object(object, wanted, Casting::SameKind)?,
        };
    }
    let meta = match wanted {
        Some(meta) => meta,
        None => {
            let mut meta = values[0].1;
            // Years and months have no fixed number of days, which matters for durations.
            let mut strict = !given[0].1;
            for i in 1..3 {
                let is_duration = !given[i].1;
                meta = metadata_gcd(values[i].1, meta, is_duration, strict).or_raise()?;
                strict |= is_duration;
            }
            for ((value, own), (object, is_date)) in values.iter_mut().zip(given) {
                if object.is_some() {
                    *value = match is_date {
                        true => cast_datetime_to_datetime(*own, meta, *value),
                        false => cast_timedelta_to_timedelta(*own, meta, *value),
                    }
                    .or_raise()?;
                }
            }
            meta
        }
    };

    let first = values[0].0;
    let step = if step.is_some() { values[2].0 } else { 1 };
    // Even not-a-time takes part in this sum.
    let last = values[1].0.wrapping_add(if dates && is_length { first } else { 0 });
    let length = datetime_arange_length(first, last, step).or_raise()?;
    let native = if dates { DType::datetime(meta) } else { DType::timedelta(meta) };
    let made = NdArray::zeros(length, &native).or_raise()?;
    let mut value = first;
    for i in 0..length {
        // SAFETY: the elements of a new array, which have eight bytes.
        unsafe { made.data_ptr().cast::<i64>().add(i).write_unaligned(value) };
        value = value.wrapping_add(step);
    }
    // NumPy forgets to change the byte order.
    match dtype {
        Some(dtype) if !dtype.is_equivalent(&native) => made.astype(dtype).or_raise(),
        Some(dtype) => Ok(made.with_dtype(dtype.clone())),
        None => Ok(made),
    }
}

/// `is_any_numpy_datetime`
fn is_datetime(value: &Object<'_>) -> bool {
    types::DATETIME64.is_instance(value)
        || array::extract(value).is_some_and(|array| array.dtype().num() == TypeNum::DateTime)
        || value.is_instance_of::<PyDate>()
}

/// `is_any_numpy_timedelta`
fn is_timedelta(value: &Object<'_>) -> bool {
    types::TIMEDELTA64.is_instance(value)
        || array::extract(value).is_some_and(|array| array.dtype().num() == TypeNum::TimeDelta)
        || value.is_instance_of::<PyDelta>()
}

/// Does a user dtype have its own way to continue a sequence?
fn has_fill(dtype: &DType) -> bool {
    matches!(dtype.class(), DTypeClass::User(class) if class.get().fill().is_some())
}

/// Is it a number or an array with a single number, with which the core calculates like Python? NumPy's truth
/// values are none: they cannot be subtracted, and dividing by `False` gives infinity.
fn is_simple(value: &Object<'_>) -> bool {
    if let Some(array) = array::extract(value) {
        let num = array.dtype().num();
        return array.ndim() == 0 && num.is_number() && !num.is_bool();
    }
    value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyComplex>()
        || value.is_exact_instance_of::<PyBool>()
        || types::NUMBER.is_instance(value) && !types::TIMEDELTA64.is_instance(value)
}

/// Is it an integer that only an array of objects can hold?
fn is_huge(value: &Object<'_>) -> bool {
    value.is_exact_instance_of::<PyInt>()
        && value.extract::<i64>().is_err()
        && value.extract::<u64>().is_err()
}

/// `_calc_length`: the length, and the second element if there is a first one.
fn length<'py>(
    start: &Object<'py>,
    stop: &Object<'py>,
    step: &Object<'py>,
    is_complex: bool,
) -> PyResult<(usize, Option<Object<'py>>)> {
    let distance = stop.sub(start).map_err(|error| match stop.is_instance_of::<PyTuple>() {
        true => PyTypeError::new_err("arange: scalar arguments expected instead of a tuple."),
        false => error,
    })?;
    let moves = distance.ne(0)?;
    let steps = distance.div(step)?;
    let is_zero = steps.eq(0)?;
    let count = match steps.cast::<PyComplex>() {
        Ok(steps) if is_complex => whole(steps.real())?.min(whole(steps.imag())?),
        _ => {
            let steps: f64 = steps.extract()?;
            // The quotient can underflow, and the step can be infinite.
            if is_zero && moves { !steps.is_sign_negative() as isize } else { whole(steps)? }
        }
    };
    let second = if count > 0 { Some(start.add(step)?) } else { None };
    Ok((count.max(0) as usize, second))
}

/// `_arange_safe_ceil_to_intp`
fn whole(value: f64) -> PyResult<isize> {
    let value = value.ceil();
    if value.is_nan() {
        return Err(PyValueError::new_err("arange: cannot compute length"));
    }
    match (isize::MIN as f64..=isize::MAX as f64).contains(&value) {
        true => Ok(value as isize),
        false => Err(PyOverflowError::new_err("arange: overflow while computing length")),
    }
}
