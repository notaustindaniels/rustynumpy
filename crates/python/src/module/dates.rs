//! Functions and types for dates (`_core/src/multiarray/datetime_busdaycal.c`,
//! `datetime_busday.c` and `array_datetime_as_string` in `datetime_strings.c`).

use std::cell::RefCell;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDateTime, PySequence, PyString, PyTzInfo};
use rustynumpy_core::args::{Casting, MAXDIMS};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::datetime::busday::{self, BusDayCalendar, BusDayRoll, WeekMask};
use rustynumpy_core::datetime::calendar::DateTimeFields;
use rustynumpy_core::datetime::funcs::{
    self, BusdayOffsetOpts, BusdayOpts, DatetimeAsStringOpts, TimeZone,
};
use rustynumpy_core::dtype::{DType, DateTimeMeta, DateTimeUnit, TypeNum};

use crate::array::{self, is_array, scalar_or_array, this};
use crate::coerce::{self, Need, Request, converters};
use crate::nditer::allocated;
use crate::parse_tuple;
use crate::runtime::args::{optional, required, typed, with};
use crate::runtime::{
    Object, OrCore, OrRaise, Payload, Property, StaticType, TypeBuilder, slot, types,
};

// ---------------------------------------------------------------------------------------------
// converters

/// The text of a `str`, or of `bytes` in UTF-8.
fn utf8(object: &Object<'_>) -> PyResult<String> {
    if let Ok(bytes) = object.cast::<PyBytes>() {
        return match std::str::from_utf8(bytes.as_bytes()) {
            Ok(text) => Ok(text.to_owned()),
            // Python's error for the bytes.
            Err(_) => object.call_method0(pyo3::intern!(object.py(), "decode"))?.extract(),
        };
    }
    match object.cast::<PyString>() {
        Ok(text) => Ok(text.to_str()?.to_owned()),
        Err(_) => Err(PyTypeError::new_err("bad argument type for built-in operation")),
    }
}

/// `weekmask=` (`PyArray_WeekMaskConverter`)
fn weekmask(object: &Object<'_>) -> PyResult<WeekMask> {
    if object.is_instance_of::<PyString>() || object.is_instance_of::<PyBytes>() {
        return busday::parse_weekmask(utf8(object)?.as_bytes()).or_raise();
    }
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(object.as_ptr()) } == 0 {
        return Err(PyValueError::new_err("Couldn't convert object into a business day weekmask"));
    }
    // SAFETY: just checked.
    let days = unsafe { object.cast_unchecked::<PySequence>() };
    let flat = !is_array(object) || this(object).borrow().ndim() == 1;
    // SAFETY: a valid object.
    let length = unsafe { ffi::PySequence_Size(object.as_ptr()) };
    if length != 7 || !flat {
        // An error of `len` is replaced.
        if length < 0 {
            drop(PyErr::take(object.py()));
        }
        return Err(PyValueError::new_err("A business day weekmask array must have length 7"));
    }
    let mut mask = [false; 7];
    for (i, day) in mask.iter_mut().enumerate() {
        *day = days.get_item(i)?.is_truthy()?;
    }
    Ok(mask)
}

fn days() -> DType {
    DType::datetime(DateTimeMeta::new(DateTimeUnit::D, 1))
}

/// `holidays=` (`PyArray_HolidaysConverter`)
fn holidays(object: &Object<'_>) -> PyResult<Vec<i64>> {
    funcs::holidays_from_array(&dates(object, &days())?).or_raise()
}

/// `roll=` (`PyArray_BusDayRollConverter`)
fn roll(object: &Object<'_>) -> PyResult<BusDayRoll> {
    BusDayRoll::parse(utf8(object)?.as_bytes()).or_raise()
}

// ---------------------------------------------------------------------------------------------
// the calendar

/// `numpy.busdaycalendar`. `__init__` can be called again.
struct Calendar(RefCell<BusDayCalendar>);

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Calendar {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &BUSDAYCALENDAR;
}

/// `numpy.busdaycalendar`
pub static BUSDAYCALENDAR: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.busdaycalendar")
        .instances_of::<Calendar>()
        .slots(&[
            slot::tp_new(|class, _, _| {
                let calendar = BusDayCalendar::from_parts(busday::DEFAULT_WEEKMASK, Vec::new());
                types::new_instance(class.py(), Some(class), Calendar(RefCell::new(calendar)))
            }),
            slot::tp_init(init),
        ])
        .properties(&[
            Property::read_only(c"weekmask", |slf| {
                let mask = get(slf).0.borrow().weekmask_array();
                array::new(slf.py(), mask)
            }),
            Property::read_only(c"holidays", |slf| {
                let dates = get(slf).0.borrow().holidays_array().or_raise()?;
                array::new(slf.py(), dates)
            }),
        ])
        .build(py)
});

fn get<'a>(slf: &'a Object<'_>) -> &'a Calendar {
    match types::data(slf) {
        Some(calendar) => calendar,
        None => unreachable!("Python checks the type of `self`"),
    }
}

/// `busdaycalendar(weekmask='1111100', holidays=None)`
fn init<'py>(slf: &Object<'py>, args: &Object<'py>, kwargs: Option<&Object<'py>>) -> PyResult<()> {
    let own = get(slf);
    own.0.replace(BusDayCalendar::from_parts(busday::DEFAULT_WEEKMASK, Vec::new()));
    parse_tuple!(args, kwargs, c"|O&O&:busdaycal", [c"weekmask", c"holidays"],
        mask: with(weekmask), dates: with(holidays));
    let mask = mask.unwrap_or(busday::DEFAULT_WEEKMASK);
    let dates = dates.unwrap_or_default();
    // An object whose `__init__` failed keeps what it was given.
    own.0.replace(BusDayCalendar::from_parts(mask, dates.clone()));
    own.0.replace(BusDayCalendar::new(mask, dates).or_raise()?);
    Ok(())
}

/// The calendar for the arguments `weekmask=`, `holidays=` and `busdaycal=` of `function`.
fn calendar(
    function: &str,
    mask: Option<WeekMask>,
    dates: Option<Vec<i64>>,
    calendar: Option<&Object<'_>>,
) -> PyResult<BusDayCalendar> {
    let Some(calendar) = calendar else {
        let mask = mask.unwrap_or(busday::DEFAULT_WEEKMASK);
        return Ok(BusDayCalendar::from_parts(mask, dates.unwrap_or_default()));
    };
    if mask.is_some() || dates.is_some() {
        return Err(PyValueError::new_err(format!(
            "Cannot supply both the weekmask/holidays and the busdaycal parameters to {function}()"
        )));
    }
    Ok(get(calendar).0.borrow().clone())
}

/// Dates given as an array, or as something to make one of `dtype` from.
fn dates(object: &Object<'_>, dtype: &DType) -> PyResult<NdArray> {
    match array::extract(object) {
        Some(dates) => Ok(dates),
        None => safely(object, dtype),
    }
}

/// An array of `dtype` if the conversion is safe (`PyArray_FromAny` without flags).
fn safely(object: &Object<'_>, dtype: &DType) -> PyResult<NdArray> {
    let request = Request::of(Some(dtype));
    let (made, _) = coerce::from_any_with(object, &request, 0, MAXDIMS, Need::default())?;
    Ok(this(&made).handle())
}

fn output<'a, 'py>(out: Option<&'a Object<'py>>) -> PyResult<Option<&'a Object<'py>>> {
    match out {
        Some(out) if !is_array(out) => {
            Err(PyValueError::new_err("busday_offset: must provide a NumPy array for 'out'"))
        }
        out => Ok(out),
    }
}

/// What the functions return: `out`, or the new array, which can be of the class of an argument.
fn finish<'py>(
    given: &[&Object<'py>],
    out: Option<&Object<'py>>,
    result: rustynumpy_core::Result<NdArray>,
) -> PyResult<Object<'py>> {
    let result = result.or_raise()?;
    match out {
        Some(out) => Ok(out.clone()),
        None => scalar_or_array(allocated(given[0].py(), result, given.iter().copied())?),
    }
}

// ---------------------------------------------------------------------------------------------
// functions

/// `np.busday_offset(dates, offsets, roll='raise', weekmask='1111100', holidays=None,
/// busdaycal=None, out=None)`
pub fn busday_offset<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O&O&O&O!O:busday_offset",
        [c"dates", c"offsets", c"roll", c"weekmask", c"holidays", c"busdaycal", c"out"],
        given: required(), offsets: required(), rule: with(roll), mask: with(weekmask),
        free: with(holidays), own: typed(&BUSDAYCALENDAR.get(slf.py())?), out: optional());
    let busdaycal = calendar("busday_offset", mask, free, own.as_ref())?;
    // The unit is that of the dates that are given.
    let from = dates(&given, &DType::DATETIME)?;
    let by = safely(&offsets, &DType::I64)?;
    let out = output(out.as_ref())?;
    let opts = BusdayOffsetOpts {
        roll: rule.unwrap_or(BusDayRoll::Raise),
        busdaycal: Some(busdaycal),
        out: out.map(|out| this(out).handle()),
        ..Default::default()
    };
    finish(&[&given, &offsets], out, funcs::busday_offset_with(&from, &by, &opts))
}

/// `np.busday_count(begindates, enddates, weekmask='1111100', holidays=[], busdaycal=None,
/// out=None)`
pub fn busday_count<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O&O&O!O:busday_count",
        [c"begindates", c"enddates", c"weekmask", c"holidays", c"busdaycal", c"out"],
        begin: required(), end: required(), mask: with(weekmask), free: with(holidays),
        own: typed(&BUSDAYCALENDAR.get(slf.py())?), out: optional());
    let busdaycal = calendar("busday_count", mask, free, own.as_ref())?;
    let first = dates(&begin, &DType::DATETIME)?;
    let last = dates(&end, &DType::DATETIME)?;
    let out = output(out.as_ref())?;
    let opts = BusdayOpts {
        busdaycal: Some(busdaycal),
        out: out.map(|out| this(out).handle()),
        ..Default::default()
    };
    finish(&[&begin, &end], out, funcs::busday_count_with(&first, &last, &opts))
}

/// `np.is_busday(dates, weekmask='1111100', holidays=None, busdaycal=None, out=None)`
pub fn is_busday<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&O&O!O:is_busday",
        [c"dates", c"weekmask", c"holidays", c"busdaycal", c"out"],
        given: required(), mask: with(weekmask), free: with(holidays),
        own: typed(&BUSDAYCALENDAR.get(slf.py())?), out: optional());
    let busdaycal = calendar("is_busday", mask, free, own.as_ref())?;
    let asked = dates(&given, &days())?;
    let out = output(out.as_ref())?;
    let opts = BusdayOpts {
        busdaycal: Some(busdaycal),
        out: out.map(|out| this(out).handle()),
        ..Default::default()
    };
    finish(&[&given], out, funcs::is_busday_with(&asked, &opts))
}

/// `np.datetime_as_string(arr, unit=None, timezone='naive', casting='same_kind')`
pub fn datetime_as_string<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"O|OOO&:datetime_as_string",
        [c"arr", c"unit", c"timezone", c"casting"],
        given: required(), unit: optional(), zone: optional(), casting: with(converters::casting));
    let given = coerce::from_any(&given, None)?;
    let handle = this(&given).handle();
    if handle.dtype().num() != TypeNum::DateTime {
        return Err(PyTypeError::new_err("input must have type NumPy datetime"));
    }
    // Other objects than strings are time zones.
    let is_text = |o: &Object<'_>| o.is_instance_of::<PyString>() || o.is_instance_of::<PyBytes>();
    let opts = DatetimeAsStringOpts {
        unit: unit.filter(|unit| !unit.is_none()).map(|unit| utf8(&unit)).transpose()?,
        timezone: match zone {
            None => TimeZone::default(),
            Some(zone) if is_text(&zone) => TimeZone::Name(utf8(&zone)?),
            Some(zone) => {
                let zone = zone.unbind();
                TimeZone::Offset(Arc::new(move |utc| {
                    Python::attach(|py| tz_offset(zone.bind(py), utc)).or_core()
                }))
            }
        },
        casting: casting.unwrap_or(Casting::SameKind),
        ..Default::default()
    };
    let result = funcs::datetime_as_string_with(&handle, &opts);
    let made = result.or_raise()?;
    scalar_or_array(array::create(py, &given.get_type(), made, Some(&given), None)?)
}

/// By how many minutes the time in a zone differs from UTC (`get_tzoffset_from_pytzinfo`).
fn tz_offset(zone: &Object<'_>, utc: &DateTimeFields) -> PyResult<i32> {
    let py = zone.py();
    // NumPy cuts the year down to a C `int`.
    let time = PyDateTime::new(
        py,
        utc.year as i32,
        utc.month as u8,
        utc.day as u8,
        utc.hour as u8,
        utc.min as u8,
        0,
        0,
        Some(&*PyTzInfo::utc(py)?),
    )?;
    let local = time.call_method1(pyo3::intern!(py, "astimezone"), (zone,))?;
    let part = |name: &str| local.getattr(name)?.extract::<i64>();
    let there = DateTimeFields {
        year: part("year")?,
        month: part("month")? as i32,
        day: part("day")? as i32,
        ..*utc
    };
    let minutes = |days: i64, hour: i64, minute: i64| (days * 24 + hour) * 60 + minute;
    let there = minutes(there.days(), part("hour")?, part("minute")?);
    let here = minutes(utc.days(), utc.hour.into(), utc.min.into());
    Ok((there - here) as i32)
}
