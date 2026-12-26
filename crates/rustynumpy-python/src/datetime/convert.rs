//! Python's `datetime` objects and array scalars from and to the integers in
//! `datetime64` and `timedelta64` arrays (`datetime.c`).

use crate::prelude::*;
use crate::scalar::{self, DatetimeScalarObject};
use crate::support::{attr, warn_with};
use pyo3::exceptions::*;
use pyo3::types::{PyDate, PyDateTime, PyDelta, PyInt};
use rustynumpy_core::datetime::calendar::DatetimeStruct;
use rustynumpy_core::datetime::env::{Environment, LocalTime};
use rustynumpy_core::datetime::error::{
    DatetimeError, DatetimeWarning, ExceptionClass, WarningClass,
};
use rustynumpy_core::datetime::meta::{self as kernel_meta, DatetimeMetaData};
use rustynumpy_core::datetime::pyfields::{self, PyDatetimeValue, PyTimedeltaValue, TimeObject};
use rustynumpy_core::datetime::unit;
use rustynumpy_core::dtype::{DatetimeMeta, DatetimeUnit};
use std::ffi::CStr;

pub use rustynumpy_core::datetime::error::TimeKind;

/// The kernel's form of a dtype's metadata.
pub fn to_kernel(meta: DatetimeMeta) -> DatetimeMetaData {
    let unit =
        unit::DatetimeUnit::from_raw(meta.unit as i32).expect("both enums number the units alike");
    DatetimeMetaData::new(unit, meta.num)
}

/// The inverse of [`to_kernel`].
pub fn from_kernel(meta: DatetimeMetaData) -> DatetimeMeta {
    let unit = DatetimeUnit::ALL
        .into_iter()
        .find(|u| *u as i32 == meta.base.raw())
        .expect("both enums number the units alike");
    DatetimeMeta::new(unit, meta.num)
}

fn kernel_casting(casting: Casting) -> unit::Casting {
    match casting {
        Casting::No => unit::Casting::No,
        Casting::Equiv => unit::Casting::Equiv,
        Casting::Safe => unit::Casting::Safe,
        Casting::SameKind => unit::Casting::SameKind,
        Casting::Unsafe => unit::Casting::Unsafe,
        Casting::SameValue => unit::Casting::SameValue,
    }
}

/// The interpreter's clock, time zone and warning filters.
pub struct PythonEnvironment<'py> {
    py: Python<'py>,
    /// The exception a warning was turned into.
    pending: Option<PyErr>,
}

impl<'py> PythonEnvironment<'py> {
    pub fn new(py: Python<'py>) -> PythonEnvironment<'py> {
        PythonEnvironment { py, pending: None }
    }

    /// Turns the result of an operation that used this environment into a
    /// `PyResult`.
    pub fn finish<T>(self, result: Result<T, DatetimeError>) -> PyResult<T> {
        result.map_err(|err| match (err.exception(), self.pending) {
            (ExceptionClass::Pending, Some(pending)) => pending,
            _ => to_pyerr(err),
        })
    }
}

impl Environment for PythonEnvironment<'_> {
    fn now(&mut self) -> i64 {
        // SAFETY: a null argument is allowed.
        unsafe { libc::time(std::ptr::null_mut()) }
    }

    fn local_time(&mut self, seconds: i64) -> Result<LocalTime, DatetimeError> {
        // SAFETY: both pointers are valid; the result is only used on success.
        unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            if libc::localtime_r(&seconds, &mut tm).is_null() {
                return Err(DatetimeError::LocalTime {
                    function: "localtime_r",
                });
            }
            Ok(LocalTime {
                year: i64::from(tm.tm_year) + 1900,
                month: tm.tm_mon + 1,
                day: tm.tm_mday,
                hour: tm.tm_hour,
                minute: tm.tm_min,
            })
        }
    }

    fn warn(&mut self, warning: DatetimeWarning) -> Result<(), DatetimeError> {
        let category = match warning.category() {
            WarningClass::UserWarning => self.py.get_type::<PyUserWarning>(),
            WarningClass::DeprecationWarning => self.py.get_type::<PyDeprecationWarning>(),
        };
        warn_with(category.as_any(), warning.message(), 1).map_err(|err| {
            self.pending = Some(err);
            DatetimeError::Interrupted
        })
    }
}

/// The Python exception for an error of the datetime kernel.
pub fn to_pyerr(err: DatetimeError) -> PyErr {
    let message = err.to_string();
    match err.exception() {
        ExceptionClass::TypeError => PyTypeError::new_err(message),
        ExceptionClass::ValueError
        | ExceptionClass::UnicodeEncodeError
        | ExceptionClass::UnicodeDecodeError => PyValueError::new_err(message),
        ExceptionClass::OverflowError => PyOverflowError::new_err(message),
        ExceptionClass::OSError => PyOSError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

fn int_attr<T: for<'a> FromPyObject<'a, 'a, Error = PyErr>>(
    obj: &Obj<'_>,
    name: &str,
) -> PyResult<T> {
    obj.getattr(name)?.extract::<T>()
}

fn has_attrs(obj: &Obj<'_>, names: &[&CStr]) -> bool {
    names.iter().all(|name| attr::has(obj, name))
}

/// Reads the attributes of a `date` or `datetime`, or of anything that has them
/// (`NpyDatetime_ConvertPyDateTimeToDatetimeStruct`). `None` for other objects;
/// the bool tells whether there is a time.
pub fn read_date<'py>(
    obj: &Obj<'py>,
    apply_tzinfo: bool,
) -> PyResult<Option<(DatetimeStruct, bool)>> {
    if !has_attrs(obj, &[c"year", c"month", c"day"]) {
        return Ok(None);
    }
    let mut dts = pyfields::pydate_to_datetimestruct(
        int_attr(obj, "year")?,
        int_attr(obj, "month")?,
        int_attr(obj, "day")?,
    )
    .map_err(to_pyerr)?;
    if !has_attrs(obj, &[c"hour", c"minute", c"second", c"microsecond"]) {
        return Ok(Some((dts, false)));
    }
    pyfields::set_pydatetime_time(
        &mut dts,
        int_attr(obj, "hour")?,
        int_attr(obj, "minute")?,
        int_attr(obj, "second")?,
        int_attr(obj, "microsecond")?,
    )
    .map_err(to_pyerr)?;
    if apply_tzinfo && attr::has(obj, c"tzinfo") {
        let tzinfo = obj.getattr("tzinfo")?;
        if !tzinfo.is_none() {
            let warning = DatetimeWarning::Timezone;
            warn_with(
                obj.py().get_type::<PyUserWarning>().as_any(),
                warning.message(),
                1,
            )?;
            let offset = tzinfo.call_method1("utcoffset", (obj,))?;
            let seconds = offset.call_method0("total_seconds")?.extract::<f64>()?;
            pyfields::apply_utcoffset(&mut dts, seconds as i32);
        }
    }
    Ok(Some((dts, true)))
}

/// Metadata and value of a `datetime64` or `timedelta64` scalar.
fn scalar_parts(obj: &Obj<'_>) -> (DatetimeMetaData, i64) {
    // SAFETY: the callers checked the type.
    unsafe {
        let scalar = obj.as_ptr().cast::<DatetimeScalarObject>();
        (to_kernel((*scalar).obmeta), (*scalar).obval)
    }
}

fn scalar_kind(obj: &Obj<'_>) -> Option<TimeKind> {
    match scalar::typenum_of(obj)? {
        TypeNum::Datetime => Some(TimeKind::Datetime),
        TypeNum::Timedelta => Some(TimeKind::Timedelta),
        _ => None,
    }
}

fn time_object<'a>(kind: TimeKind, meta: DatetimeMetaData, value: i64) -> TimeObject<'a> {
    match kind {
        TimeKind::Datetime => TimeObject::Datetime64 { meta, value },
        TimeKind::Timedelta => TimeObject::Timedelta64 { meta, value },
    }
}

/// Calls `f` with the object in the kernel's terms, as far as it matters for a
/// conversion to `kind`.
pub fn with_time_object<R>(
    obj: &Obj<'_>,
    kind: TimeKind,
    f: impl FnOnce(&TimeObject<'_>) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(text) = obj.cast::<PyString>() {
        return f(&TimeObject::Text(text.to_str()?.as_bytes()));
    }
    if obj.is_instance_of::<PyBytes>() {
        // SAFETY: decodes the bytes object; null names mean UTF-8 and "strict".
        let text = unsafe {
            Bound::from_owned_ptr_or_err(
                obj.py(),
                ffi::PyUnicode_FromEncodedObject(obj.as_ptr(), std::ptr::null(), std::ptr::null()),
            )?
        };
        return f(&TimeObject::Text(
            text.cast::<PyString>()?.to_str()?.as_bytes(),
        ));
    }
    if obj.is_instance_of::<PyInt>() {
        return f(&TimeObject::Integer(obj.extract::<i64>().ok()));
    }
    if let Some(found) = scalar_kind(obj) {
        let (meta, value) = scalar_parts(obj);
        return f(&time_object(found, meta, value));
    }
    if let Ok(array) = obj.cast::<PyArray>()
        && let Some(meta) = array.dtype().datetime_meta()
    {
        let found = match array.dtype().num() {
            TypeNum::Datetime => TimeKind::Datetime,
            _ => TimeKind::Timedelta,
        };
        if array.ndim() > 0 {
            return f(&TimeObject::TimeArray(found));
        }
        // SAFETY: a 0-d array has one element.
        let value = unsafe { crate::array::element::load::<i64>(array.dtype(), array.data()) };
        return f(&time_object(found, to_kernel(meta), value));
    }
    match kind {
        TimeKind::Datetime => {
            if let Some((dts, has_time)) = read_date(obj, true)? {
                return f(&if has_time {
                    TimeObject::PyDatetime(dts)
                } else {
                    TimeObject::PyDate(dts)
                });
            }
        }
        TimeKind::Timedelta => {
            if has_attrs(obj, &[c"days", c"seconds", c"microseconds"]) {
                return f(&TimeObject::PyTimedelta {
                    days: int_attr(obj, "days")?,
                    seconds: int_attr(obj, "seconds")?,
                    microseconds: int_attr(obj, "microseconds")?,
                });
            }
        }
    }
    if obj.is_none() {
        return f(&TimeObject::None);
    }
    // SAFETY: a live object and a valid type.
    if unsafe { ffi::PyObject_TypeCheck(obj.as_ptr(), scalar::INTEGER.as_ptr()) } != 0 {
        return f(&TimeObject::NumpyInteger(obj.extract::<i64>().ok()));
    }
    f(&TimeObject::Other)
}

/// Converts any object to a datetime or timedelta. Without `meta`, the object
/// determines the unit.
pub fn from_object(
    obj: &Obj<'_>,
    kind: TimeKind,
    meta: Option<DatetimeMeta>,
    casting: Casting,
) -> PyResult<(DatetimeMeta, i64)> {
    with_time_object(obj, kind, |input| {
        let mut env = PythonEnvironment::new(obj.py());
        let meta = meta.map(to_kernel);
        let casting = kernel_casting(casting);
        let result = match kind {
            TimeKind::Datetime => {
                pyfields::convert_pyobject_to_datetime(meta, input, casting, &mut env)
            }
            TimeKind::Timedelta => {
                pyfields::convert_pyobject_to_timedelta(meta, input, casting, &mut env)
            }
        };
        let (meta, value) = env.finish(result)?;
        Ok((from_kernel(meta), value))
    })
}

/// The unit an object needs in an array created without one
/// (`find_object_datetime_type`). Objects that say nothing give generic units.
pub fn discover_meta(obj: &Obj<'_>, kind: TimeKind) -> PyResult<DatetimeMeta> {
    let py = obj.py();
    let epoch = DatetimeStruct::EPOCH;
    let mut env = PythonEnvironment::new(py);
    let mut find = |input: &TimeObject<'_>| {
        let result = match kind {
            TimeKind::Datetime => {
                pyfields::find_object_datetime64_meta(&DatetimeMetaData::GENERIC, input, &mut env)
            }
            TimeKind::Timedelta => {
                pyfields::find_object_timedelta64_meta(&DatetimeMetaData::GENERIC, input)
            }
        };
        std::mem::replace(&mut env, PythonEnvironment::new(py))
            .finish(result)
            .map(from_kernel)
    };
    if scalar_kind(obj).is_some() {
        let (meta, value) = scalar_parts(obj);
        return find(&time_object(
            scalar_kind(obj).expect("just checked"),
            meta,
            value,
        ));
    }
    match kind {
        TimeKind::Datetime => {
            if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
                match with_time_object(obj, kind, find) {
                    // Text that cannot be decoded is reported later, when it is converted.
                    Err(err) if err.is_instance_of::<PyUnicodeError>(py) => {
                        Ok(DatetimeMeta::GENERIC)
                    }
                    found => found,
                }
            } else if obj.is_instance_of::<PyDateTime>() {
                find(&TimeObject::PyDatetime(epoch))
            } else if obj.is_instance_of::<PyDate>() {
                find(&TimeObject::PyDate(epoch))
            } else {
                Ok(DatetimeMeta::GENERIC)
            }
        }
        TimeKind::Timedelta if obj.is_instance_of::<PyDelta>() => find(&TimeObject::PyTimedelta {
            days: 0,
            seconds: 0,
            microseconds: 0,
        }),
        TimeKind::Timedelta => Ok(DatetimeMeta::GENERIC),
    }
}

/// The coarsest unit in which both units are whole numbers, as it is chosen for
/// arrays of datetime strings.
pub fn finer(a: DatetimeMeta, b: DatetimeMeta) -> PyResult<DatetimeMeta> {
    kernel_meta::compute_datetime_metadata_greatest_common_divisor(
        &to_kernel(a),
        &to_kernel(b),
        false,
        false,
    )
    .map(from_kernel)
    .map_err(to_pyerr)
}

/// The Python object for a value: `None`, an `int` or something from the
/// `datetime` module.
pub fn to_object(
    py: Python<'_>,
    kind: TimeKind,
    meta: DatetimeMeta,
    value: i64,
) -> PyResult<Obj<'_>> {
    let meta = to_kernel(meta);
    match kind {
        TimeKind::Datetime => {
            match pyfields::convert_datetime_to_pyobject(&meta, value).map_err(to_pyerr)? {
                PyDatetimeValue::None => Ok(py.None().into_bound(py)),
                PyDatetimeValue::Int(v) => Ok(v.into_pyobject(py)?.into_any()),
                PyDatetimeValue::Date { year, month, day } => {
                    Ok(PyDate::new(py, year, month as u8, day as u8)?.into_any())
                }
                PyDatetimeValue::Datetime {
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    microsecond,
                } => Ok(PyDateTime::new(
                    py,
                    year,
                    month as u8,
                    day as u8,
                    hour as u8,
                    minute as u8,
                    second as u8,
                    microsecond as u32,
                    None,
                )?
                .into_any()),
            }
        }
        TimeKind::Timedelta => {
            match pyfields::convert_timedelta_to_pyobject(&meta, value).map_err(to_pyerr)? {
                PyTimedeltaValue::None => Ok(py.None().into_bound(py)),
                PyTimedeltaValue::Int(v) => Ok(v.into_pyobject(py)?.into_any()),
                PyTimedeltaValue::Timedelta {
                    days,
                    seconds,
                    microseconds,
                } => Ok(PyDelta::new(py, days, seconds, microseconds, true)?.into_any()),
            }
        }
    }
}

/// The unit in a `(unit, num, den, event)` tuple
/// (`convert_datetime_metadata_tuple_to_datetime_metadata`).
pub fn meta_from_tuple(obj: &Obj<'_>, from_pickle: bool) -> PyResult<DatetimeMeta> {
    let Ok(tuple) = obj.cast::<PyTuple>() else {
        return Err(to_pyerr(DatetimeError::MetadataNotTuple {
            repr: obj.repr()?.to_string_lossy().into_owned(),
        }));
    };
    let size = tuple.len();
    if !(2..=4).contains(&size) {
        return Err(to_pyerr(DatetimeError::MetadataTupleSize));
    }
    let unit = tuple.get_item(0)?;
    let unit = match unit.cast::<PyBytes>() {
        Ok(bytes) => String::from_utf8(bytes.as_bytes().to_vec())?,
        Err(_) => unit.cast::<PyString>()?.to_str()?.to_owned(),
    };
    let unit = kernel_meta::parse_datetime_unit_from_string(unit.as_bytes()).map_err(to_pyerr)?;
    let num = tuple.get_item(1)?.extract::<i64>()?;
    let mut den = None;
    if size == 3 {
        return Err(to_pyerr(DatetimeError::MetadataTupleEvent));
    }
    if size == 4 {
        let event = tuple.get_item(3)?;
        if from_pickle {
            if !event.eq(1)? {
                let mut env = PythonEnvironment::new(obj.py());
                let warned = env.warn(DatetimeWarning::PickledEvent);
                env.finish(warned)?;
            }
        } else if !event.is_none() {
            return Err(to_pyerr(DatetimeError::MetadataTupleEventNotNone));
        }
        den = Some(tuple.get_item(2)?.extract::<i64>()?);
    }
    kernel_meta::convert_datetime_metadata_tuple(unit, num, den)
        .map(from_kernel)
        .map_err(to_pyerr)
}

/// A unit given as `"ns"`, `"[25s]"` or a tuple
/// (`convert_pyobject_to_datetime_metadata`).
pub fn meta_from_object(obj: &Obj<'_>) -> PyResult<DatetimeMeta> {
    if obj.is_instance_of::<PyTuple>() {
        return meta_from_tuple(obj, false);
    }
    let text = if let Ok(bytes) = obj.cast::<PyBytes>() {
        String::from_utf8(bytes.as_bytes().to_vec())?
    } else if let Ok(text) = obj.cast::<PyString>() {
        text.to_str()?.to_owned()
    } else {
        return Err(to_pyerr(DatetimeError::InvalidMetadataObject));
    };
    kernel_meta::convert_string_to_datetime_metadata(text.as_bytes())
        .map(from_kernel)
        .map_err(to_pyerr)
}
