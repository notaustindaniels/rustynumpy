//! Dates, times and their units as Python objects (`_core/src/multiarray/datetime.c`).
//!
//! All conversions to NumPy take the units the value should have. Without them the object decides,
//! as in `np.datetime64(object)`.

use std::ffi::CStr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDate, PyDateTime, PyDelta, PyInt, PyString, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::datetime::calendar::{
    DateTimeFields, DateTimeItem, GENERIC_UNIT_DEPRECATION, NAT, TimeDeltaItem,
    cast_datetime_to_datetime, cast_timedelta_to_timedelta, check_datetime64_metadata_cast,
    check_timedelta64_metadata_cast, datetime_item, timedelta_from_parts, timedelta_item,
};
use rustynumpy_core::datetime::iso;
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit, TypeNum};
use rustynumpy_core::warnings::Category;

use super::has_attribute;
use crate::runtime::warnings::warn;
use crate::runtime::{Object, OrRaise};
use crate::scalars::types as scalars;
use crate::{array, coerce};

/// `(unit, num)`, as `np.datetime_data` shows it (`convert_datetime_metadata_to_tuple`).
pub fn meta_tuple(py: Python<'_>, meta: DateTimeMeta) -> PyResult<Bound<'_, PyTuple>> {
    (meta.base.as_str(), meta.num).into_pyobject(py)
}

/// The form of units in pickled dtypes, with a divisor and an event that are always 1.
pub(super) fn meta_for_pickle(py: Python<'_>, meta: DateTimeMeta) -> PyResult<Object<'_>> {
    let unit = PyBytes::new(py, meta.base.as_str().as_bytes());
    Ok((unit, meta.num, 1, 1).into_pyobject(py)?.into_any())
}

/// Units from what `np.datetime64` takes as second argument: a text such as `"25s"` or a tuple
/// (`convert_pyobject_to_datetime_metadata`).
pub fn meta_from_object(object: &Object<'_>) -> PyResult<DateTimeMeta> {
    if object.is_instance_of::<PyTuple>() {
        return meta_from_tuple(object, false);
    }
    match text(object)? {
        Some(text) => DateTimeMeta::parse(text.to_str()?.as_bytes()).or_raise(),
        None => Err(PyTypeError::new_err("Invalid object for specifying NumPy datetime metadata")),
    }
}

/// Units from `(unit, num)` or `(unit, num, den, event)`, where the event is a relic
/// (`convert_datetime_metadata_tuple_to_datetime_metadata`).
pub(super) fn meta_from_tuple(object: &Object<'_>, from_pickle: bool) -> PyResult<DateTimeMeta> {
    let Ok(tuple) = object.cast::<PyTuple>() else {
        return Err(PyTypeError::new_err(format!(
            "Require tuple for tuple to NumPy datetime metadata conversion, not {}",
            crate::runtime::text::lossy(&object.repr()?)
        )));
    };
    let size = tuple.len();
    if !(2..=4).contains(&size) {
        return Err(PyTypeError::new_err(
            "Require tuple of size 2 to 4 for tuple to NumPy datetime metadata conversion",
        ));
    }
    let unit = tuple.get_item(0)?;
    let unit = match unit.cast::<PyBytes>() {
        Ok(bytes) => decode(bytes)?,
        Err(_) => unit
            .cast_into::<PyString>()
            .map_err(|_| PyTypeError::new_err("bad argument type for built-in operation"))?,
    };
    let unit = unit.to_str()?.as_bytes();
    DateTimeUnit::parse(unit, None).or_raise()?;
    let num = long(&tuple.get_item(1)?)?;
    let mut den = 1;
    if size == 3 {
        return Err(PyValueError::new_err("Use (unit, num) with no event"));
    }
    if size == 4 {
        let event = tuple.get_item(3)?;
        if from_pickle {
            if !event.eq(1)? {
                warn(
                    object.py(),
                    Category::User,
                    "Loaded pickle file contains non-default event data for a datetime type, \
                     which has been ignored since 1.7",
                )?;
            }
        } else if !event.is_none() {
            return Err(PyValueError::new_err(
                "When passing a 4-tuple as (unit, num, den, event), the event argument must be \
                 None",
            ));
        }
        den = long(&tuple.get_item(2)?)?;
    }
    DateTimeMeta::from_tuple(unit, num, den).or_raise()
}

/// `PyLong_AsLong`
fn long(object: &Object<'_>) -> PyResult<i64> {
    // SAFETY: a valid object.
    let value = unsafe { ffi::PyLong_AsLong(object.as_ptr()) };
    if value == -1
        && let Some(error) = PyErr::take(object.py())
    {
        return Err(error);
    }
    #[allow(clippy::unnecessary_cast)] // `long` has 32 bits on Windows
    Ok(value as i64)
}

/// `PyLong_AsLongLong`
fn long_long(object: &Object<'_>) -> PyResult<i64> {
    // SAFETY: a valid object.
    let value = unsafe { ffi::PyLong_AsLongLong(object.as_ptr()) };
    if value == -1
        && let Some(error) = PyErr::take(object.py())
    {
        return Err(error);
    }
    Ok(value)
}

fn decode<'py>(bytes: &Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyString>> {
    PyString::from_encoded_object(bytes, None, None)
}

/// The text of a `str` or of `bytes`.
fn text<'py>(object: &Object<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
    if let Ok(bytes) = object.cast::<PyBytes>() {
        return decode(bytes).map(Some);
    }
    Ok(object.cast::<PyString>().ok().cloned())
}

/// The value of a scalar or an array without dimensions of the given type.
fn numpy_value(object: &Object<'_>, num: TypeNum) -> PyResult<Option<(i64, DateTimeMeta)>> {
    let scalar = match num {
        TypeNum::DateTime => &scalars::DATETIME64,
        _ => &scalars::TIMEDELTA64,
    };
    let handle = if scalar.is_instance(object) {
        coerce::to_array(object, None)?
    } else {
        match array::extract(object) {
            Some(handle) if handle.ndim() == 0 && handle.dtype().num() == num => handle,
            _ => return Ok(None),
        }
    };
    let dtype = handle.dtype();
    // SAFETY: elements of both types have eight bytes.
    let value = unsafe { (handle.data_ptr() as *const i64).read_unaligned() };
    let value = if dtype.is_native() { value } else { value.swap_bytes() };
    Ok(Some((value, dtype.datetime_meta())))
}

/// `getattr(object, name)` as a C `int`.
fn part(object: &Object<'_>, name: &str) -> PyResult<i32> {
    Ok(long(&object.getattr(name)?)? as i32)
}

fn has_all(object: &Object<'_>, names: &[&CStr]) -> bool {
    names.iter().all(|name| has_attribute(object, name))
}

/// The fields of an object like `datetime.date` or `datetime.datetime`, in UTC, and their
/// resolution; `None` for other objects (`NpyDatetime_ConvertPyDateTimeToDatetimeStruct`).
pub fn fields_from_object(object: &Object<'_>) -> PyResult<Option<(DateTimeFields, DateTimeUnit)>> {
    if !has_all(object, &[c"year", c"month", c"day"]) {
        return Ok(None);
    }
    let year = long(&object.getattr("year")?)?;
    let (month, day) = (part(object, "month")?, part(object, "day")?);
    let date = DateTimeFields::from_date(year, month, day).or_raise()?;
    if !has_all(object, &[c"hour", c"minute", c"second", c"microsecond"]) {
        return Ok(Some((date, DateTimeUnit::D)));
    }
    let mut fields = DateTimeFields::from_datetime(
        year,
        month,
        day,
        part(object, "hour")?,
        part(object, "minute")?,
        part(object, "second")?,
        part(object, "microsecond")?,
    )
    .or_raise()?;
    let zone = if has_all(object, &[c"tzinfo"]) { Some(object.getattr("tzinfo")?) } else { None };
    if let Some(zone) = zone.filter(|zone| !zone.is_none()) {
        warn(object.py(), Category::User, iso::TIMEZONE_WARNING)?;
        let offset = zone.call_method1("utcoffset", (object,))?.call_method0("total_seconds")?;
        fields.add_minutes(-(offset.extract::<f64>()? as i32 / 60));
    }
    Ok(Some((fields, DateTimeUnit::Us)))
}

/// Not-a-time for an object that is no date and no duration, if the rule allows it.
fn unknown(
    object: &Object<'_>,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Option<(i64, DateTimeMeta)> {
    let allowed = casting == Casting::Unsafe || (object.is_none() && casting == Casting::SameKind);
    allowed.then(|| (NAT, meta.unwrap_or(DateTimeMeta::GENERIC)))
}

fn warn_if_generic(py: Python<'_>, meta: DateTimeMeta) -> PyResult<()> {
    if meta.base == DateTimeUnit::Generic {
        warn(py, Category::Deprecation, GENERIC_UNIT_DEPRECATION)?;
    }
    Ok(())
}

/// The value of a `datetime64` (`convert_pyobject_to_datetime`).
pub fn datetime_from_object(
    object: &Object<'_>,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> PyResult<(i64, DateTimeMeta)> {
    if let Some(text) = text(object)? {
        return iso::datetime_from_string(text.to_str()?.as_bytes(), meta, casting).or_raise();
    }
    if object.is_instance_of::<PyInt>() {
        return match meta {
            Some(meta) if meta.base != DateTimeUnit::Generic => Ok((long_long(object)?, meta)),
            _ => Err(PyValueError::new_err(
                "Converting an integer to a NumPy datetime requires a specified unit",
            )),
        };
    }
    if let Some((value, own)) = numpy_value(object, TypeNum::DateTime)? {
        let Some(meta) = meta else { return Ok((value, own)) };
        if value != NAT {
            // The text is NumPy's, also for datetimes.
            check_datetime64_metadata_cast("NumPy timedelta64 scalar", own, meta, casting)
                .or_raise()?;
        }
        return Ok((cast_datetime_to_datetime(own, meta, value).or_raise()?, meta));
    }
    if let Some((fields, unit)) = fields_from_object(object)? {
        let own = DateTimeMeta::new(unit, 1);
        let what = match unit {
            DateTimeUnit::D => "datetime.date object",
            _ => "datetime.datetime object",
        };
        if let Some(meta) = meta {
            check_datetime64_metadata_cast(what, own, meta, casting).or_raise()?;
        }
        let meta = meta.unwrap_or(own);
        return Ok((fields.to_value(meta).or_raise()?, meta));
    }
    match unknown(object, meta, casting) {
        Some((value, meta)) => {
            warn_if_generic(object.py(), meta)?;
            Ok((value, meta))
        }
        None => Err(PyValueError::new_err("Could not convert object to NumPy datetime")),
    }
}

/// The value of a `timedelta64` (`convert_pyobject_to_timedelta`).
pub fn timedelta_from_object(
    object: &Object<'_>,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> PyResult<(i64, DateTimeMeta)> {
    if let Some(text) = text(object)? {
        return iso::timedelta_from_string(text.to_str()?.as_bytes(), meta, casting).or_raise();
    }
    let own_or = |meta: Option<DateTimeMeta>| meta.unwrap_or(DateTimeMeta::GENERIC);
    if object.is_instance_of::<PyInt>() {
        let value = long_long(object)?;
        warn_if_generic(object.py(), own_or(meta))?;
        return Ok((value, own_or(meta)));
    }
    if let Some((value, own)) = numpy_value(object, TypeNum::TimeDelta)? {
        let Some(meta) = meta else { return Ok((value, own)) };
        if value != NAT {
            check_timedelta64_metadata_cast("NumPy timedelta64 scalar", own, meta, casting)
                .or_raise()?;
        }
        return Ok((cast_timedelta_to_timedelta(own, meta, value).or_raise()?, meta));
    }
    if has_all(object, &[c"days", c"seconds", c"microseconds"]) {
        let days = long_long(&object.getattr("days")?)?;
        let (seconds, us) = (part(object, "seconds")?, part(object, "microseconds")?);
        return timedelta_from_parts(days, seconds, us, meta, casting).or_raise();
    }
    if let Some(value) = unknown(object, meta, casting) {
        return Ok(value);
    }
    if scalars::INTEGER.is_instance(object) {
        return Ok((long_long(object)?, own_or(meta)));
    }
    Err(PyValueError::new_err("Could not convert object to NumPy timedelta"))
}

/// The `datetime.date`, `datetime.datetime`, `int` or `None` for a `datetime64`
/// (`convert_datetime_to_pyobject`).
pub fn datetime_to_object(py: Python<'_>, value: i64, meta: DateTimeMeta) -> PyResult<Object<'_>> {
    Ok(match datetime_item(value, meta).or_raise()? {
        DateTimeItem::None => py.None().into_bound(py),
        DateTimeItem::Int(value) => value.into_pyobject(py)?.into_any(),
        DateTimeItem::Date(f) => {
            PyDate::new(py, f.year as i32, f.month as u8, f.day as u8)?.into_any()
        }
        DateTimeItem::DateTime(f) => PyDateTime::new(
            py,
            f.year as i32,
            f.month as u8,
            f.day as u8,
            f.hour as u8,
            f.min as u8,
            f.sec as u8,
            f.us as u32,
            None,
        )?
        .into_any(),
    })
}

/// The `datetime.timedelta`, `int` or `None` for a `timedelta64` (`convert_timedelta_to_pyobject`).
pub fn timedelta_to_object(py: Python<'_>, value: i64, meta: DateTimeMeta) -> PyResult<Object<'_>> {
    Ok(match timedelta_item(value, meta).or_raise()? {
        TimeDeltaItem::None => py.None().into_bound(py),
        TimeDeltaItem::Int(value) => value.into_pyobject(py)?.into_any(),
        TimeDeltaItem::Delta(f) => PyDelta::new(py, f.day as i32, f.sec, f.us, true)?.into_any(),
    })
}
