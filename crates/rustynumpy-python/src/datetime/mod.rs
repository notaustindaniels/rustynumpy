//! Datetime functions of the module (`datetime.c`, `datetime_strings.c`).

pub mod convert;

use self::convert::{PythonEnvironment, read_date};
use crate::array::ctors::as_any_array;
use crate::descr::construct::from_object;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::{casting_arg, text_or_bytes};
use crate::support::foreign;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::types::{PyDateTime, PyTzInfo};
use rustynumpy_core::datetime::calendar::DatetimeStruct;
use rustynumpy_core::datetime::pyfields::tzoffset_from_fields;
use rustynumpy_core::datetimes::{self, TimeZone};

/// `np.datetime_data(dtype)`
pub fn datetime_data<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [dtype] = args.exactly("datetime_data")?;
    let descr = from_object(dtype, false)?;
    let meta = datetimes::datetime_data(descr.dtype()).or_raise()?;
    Ok((meta.unit.name(), meta.num).into_pyobject(py)?.into_any())
}

/// The offset of a time zone at a certain time, in minutes
/// (`get_tzoffset_from_pytzinfo`).
fn offset_from_utc(timezone: &Obj<'_>, utc: &DatetimeStruct) -> PyResult<i32> {
    let py = timezone.py();
    let field = |value: i32| u8::try_from(value).unwrap_or(0);
    let date = PyDateTime::new(
        py,
        // As in NumPy, dates that Python cannot express fail or are wrong.
        utc.year as i32,
        field(utc.month),
        field(utc.day),
        field(utc.hour),
        field(utc.min),
        0,
        0,
        Some(&*PyTzInfo::utc(py)?),
    )?;
    let local = date.call_method1(intern!(py, "astimezone"), (timezone,))?;
    let local = match read_date(&local, false)? {
        Some((local, _)) => local,
        // NumPy does not notice that a time zone has returned something else.
        None => DatetimeStruct::from_date(0, 1, 1),
    };
    Ok(tzoffset_from_fields(utc, &local))
}

/// `np.datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind")`
pub fn datetime_as_string<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (array, unit, timezone, casting) = args.parse_c_with(
        "datetime_as_string",
        ["arr"],
        ["unit", "timezone", "casting"],
        |[array], [unit, timezone, casting]| {
            let array = array?;
            let casting = casting_arg(casting, Casting::SameKind)?;
            Ok((array, unit, timezone, casting))
        },
    )?;
    let array = as_any_array(array)?;
    let raw = array.raw();
    if raw.dtype.num() != TypeNum::Datetime {
        return Err(PyTypeError::new_err("input must have type NumPy datetime"));
    }
    let unit = unit
        .filter(|unit| !unit.is_none())
        .map(text_or_bytes)
        .transpose()?;
    let unit = unit.as_ref().map(|unit| unit.to_str()).transpose()?;
    let name = match timezone {
        Some(zone) if zone.is_instance_of::<PyString>() || zone.is_instance_of::<PyBytes>() => {
            Some(text_or_bytes(zone)?)
        }
        _ => None,
    };
    let mut offset;
    let timezone = match (&name, timezone) {
        (Some(name), _) => TimeZone::Named(name.to_str()?.as_bytes()),
        (None, None) => TimeZone::NAIVE,
        (None, Some(zone)) => {
            offset = |utc: &DatetimeStruct| offset_from_utc(zone, utc).map_err(foreign);
            TimeZone::Offset(&mut offset)
        }
    };
    let mut env = PythonEnvironment::new(py);
    // SAFETY: the array is valid.
    let result = unsafe {
        datetimes::datetime_as_string(&raw, unit.map(str::as_bytes), timezone, casting, &mut env)
            .or_raise()?
    };
    let class = (!array.is_base_class()).then(|| array.get_type());
    unwrap_0d(PyArray::from_allocated_as(
        py,
        result,
        class.as_ref(),
        Some(array.as_any()),
    )?)
}

/// `np.set_datetimeparse_function`: what remains of it.
pub fn set_datetimeparse_function<'py>(_: Python<'py>, _: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(PyRuntimeError::new_err("This function has been removed"))
}
