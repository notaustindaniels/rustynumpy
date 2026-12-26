//! Business days (`datetime_busday.c`, `datetime_busdaycal.c`).

use crate::array::ctors::{Layout, Options, Requirements, Wanted, allocate, from_any};
use crate::array::object::writing_to;
use crate::datetime::convert::to_pyerr;
use crate::iter::nditer;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::{is_sequence, text_or_bytes, wrong_argument};
use crate::support::{Instance, StaticType};
use pyo3::exceptions::PyValueError;
use rustynumpy_core::datetime::busday::{
    BusdayCalendar, DEFAULT_WEEKMASK, Roll, Weekmask, weekmask_from_bytes,
};
use rustynumpy_core::datetime::error::DatetimeError;
use rustynumpy_core::datetimes::busday;
use rustynumpy_core::dtype::{DatetimeMeta, DatetimeUnit};
use std::cell::RefCell;

pub static TYPE: StaticType = StaticType::new();

type State = RefCell<BusdayCalendar>;

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(TYPE.bind(py))
}

fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: only called for instances of the type.
    unsafe { Instance::<State>::value(slf) }
}

fn new<'py>(cls: &Bound<'py, PyType>, _: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    // SAFETY: the layout of the type.
    unsafe { Instance::create(cls, State::default()) }
}

/// `np.busdaycalendar(weekmask="1111100", holidays=None)`
fn set_up(slf: &Obj<'_>, args: &Args<'_, '_>) -> PyResult<()> {
    let (weekmask, holidays) = args.parse_c_with(
        "busdaycal",
        [],
        ["weekmask", "holidays"],
        |[], [weekmask, holidays]| {
            let weekmask = weekmask.map_or(Ok(DEFAULT_WEEKMASK), weekmask_arg)?;
            Ok((weekmask, holidays.map_or(Ok(Vec::new()), holidays_arg)?))
        },
    )?;
    let calendar = BusdayCalendar::new(weekmask, holidays).map_err(to_pyerr)?;
    *state(slf).borrow_mut() = calendar;
    Ok(())
}

/// `datetime64[D]`
fn day() -> DType {
    DType::datetime64(DatetimeMeta {
        unit: DatetimeUnit::Day,
        num: 1,
    })
}

fn weekmask<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let array = allocate(
        slf.py(),
        &DType::boolean(),
        &[7],
        Layout::C,
        Options::default(),
    )?;
    // SAFETY: a new array of seven bools.
    unsafe {
        array
            .data()
            .cast::<Weekmask>()
            .write(*state(slf).borrow().weekmask())
    };
    Ok(array.into_any())
}

fn holidays<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let calendar = state(slf).borrow();
    let holidays = calendar.holidays();
    let array = allocate(
        slf.py(),
        &day(),
        &[holidays.len() as isize],
        Layout::C,
        Options::default(),
    )?;
    // SAFETY: a new array of this length.
    unsafe {
        array
            .data()
            .cast::<i64>()
            .copy_from_nonoverlapping(holidays.as_ptr(), holidays.len())
    };
    Ok(array.into_any())
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots agree with the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".busdaycalendar"),
            size_of::<Instance<State>>(),
            |t| {
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
                t.tp_new = Some(slot!(new new));
                t.tp_init = Some(slot!(init PyAny, set_up));
                t.tp_getset = getset!(PyAny {
                    "weekmask" => weekmask;
                    "holidays" => holidays;
                });
            },
        )
    }
}

/// `PyArray_WeekMaskConverter`: a string or seven truth values.
fn weekmask_arg(obj: &Obj<'_>) -> PyResult<Weekmask> {
    if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyString>() {
        return weekmask_from_bytes(text_or_bytes(obj)?.to_str()?.as_bytes()).map_err(to_pyerr);
    }
    if !is_sequence(obj) {
        return Err(to_pyerr(DatetimeError::WeekmaskObject));
    }
    let is_flat = obj.cast::<PyArray>().is_ok_and(|array| array.ndim() == 1)
        || !obj.is_instance_of::<PyArray>();
    if !is_flat || !obj.len().is_ok_and(|len| len == 7) {
        return Err(to_pyerr(DatetimeError::WeekmaskLength));
    }
    let mut weekmask = [false; 7];
    for (i, day) in weekmask.iter_mut().enumerate() {
        *day = obj.get_item(i)?.is_truthy()?;
    }
    Ok(weekmask)
}

/// `PyArray_HolidaysConverter`: a one-dimensional array of dates.
fn holidays_arg(obj: &Obj<'_>) -> PyResult<Vec<i64>> {
    let day = day();
    let dates = match obj.cast::<PyArray>() {
        Ok(array) => array.clone(),
        Err(_) => from_any(obj, &Wanted::from(&day), 0, 0, Requirements::NONE)?.0,
    };
    // SAFETY: the elements of an array are valid.
    unsafe { busday::holidays(&dates.raw()) }.or_raise()
}

/// The arguments of a function that describe a calendar.
struct CalendarArgs<'a, 'py> {
    func: &'static str,
    weekmask: Option<Weekmask>,
    holidays: Option<Vec<i64>>,
    calendar: Option<&'a Obj<'py>>,
}

impl<'a, 'py> CalendarArgs<'a, 'py> {
    /// Converts the arguments `weekmask`, `holidays` and `busdaycal`, which is the one at
    /// `position`.
    fn new(
        func: &'static str,
        position: usize,
        [weekmask, holidays, calendar]: [Option<&'a Obj<'py>>; 3],
    ) -> PyResult<CalendarArgs<'a, 'py>> {
        let weekmask = weekmask.map(weekmask_arg).transpose()?;
        let holidays = holidays.map(holidays_arg).transpose()?;
        if let Some(calendar) = calendar
            && !TYPE.is_type_of(calendar)
        {
            let class = full_name!(".busdaycalendar");
            return Err(wrong_argument(func, position, class, calendar));
        }
        Ok(CalendarArgs {
            func,
            weekmask,
            holidays,
            calendar,
        })
    }

    fn calendar(self) -> PyResult<BusdayCalendar> {
        let Some(calendar) = self.calendar else {
            // Whether there are any business days is checked later.
            return Ok(BusdayCalendar::from_parts(
                self.weekmask.unwrap_or(DEFAULT_WEEKMASK),
                self.holidays.unwrap_or_default(),
            ));
        };
        if self.weekmask.is_some() || self.holidays.is_some() {
            return Err(PyValueError::new_err(format!(
                "Cannot supply both the weekmask/holidays and the busdaycal parameters to {}()",
                self.func
            )));
        }
        Ok(state(calendar).borrow().clone())
    }
}

/// Dates that are not given as an array get the dtype `dtype`.
fn dates_arg<'py>(obj: &Obj<'py>, dtype: &DType) -> PyResult<Arr<'py>> {
    match obj.cast::<PyArray>() {
        Ok(array) => Ok(array.clone()),
        Err(_) => Ok(from_any(obj, &Wanted::from(dtype), 0, 0, Requirements::NONE)?.0),
    }
}

/// `datetime64` with whatever unit the dates have.
fn any_unit() -> DType {
    DType::datetime64(DatetimeMeta {
        unit: DatetimeUnit::Generic,
        num: 1,
    })
}

fn out_arg<'a, 'py>(obj: Option<&'a Obj<'py>>) -> PyResult<Option<&'a Arr<'py>>> {
    // The name of the function is always this one.
    let error = |_| PyValueError::new_err("busday_offset: must provide a NumPy array for 'out'");
    obj.map(|obj| obj.cast::<PyArray>().map_err(error))
        .transpose()
}

/// The result, or the array it was written to.
fn finish<'a, 'py: 'a>(
    py: Python<'py>,
    result: rustynumpy_core::Result<Option<Allocated>>,
    out: Option<&Arr<'py>>,
    inputs: impl IntoIterator<Item = &'a Arr<'py>>,
) -> PyResult<Obj<'py>> {
    match (result.or_raise()?, out) {
        (Some(result), _) => unwrap_0d(nditer::output_for(py, result, inputs)?),
        (None, Some(out)) => Ok(out.clone().into_any()),
        (None, None) => unreachable!("there is a result unless there was an output array"),
    }
}

/// `PyArray_BusDayRollConverter`
fn roll_arg(obj: &Obj<'_>) -> PyResult<Roll> {
    Roll::from_bytes(text_or_bytes(obj)?.to_str()?.as_bytes()).map_err(to_pyerr)
}

/// `np.busday_offset(dates, offsets, roll="raise", weekmask="1111100", holidays=None,
/// busdaycal=None, out=None)`
pub fn busday_offset<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (dates, offsets, roll, calendar, out) = args.parse_c_with(
        "busday_offset",
        ["dates", "offsets"],
        ["roll", "weekmask", "holidays", "busdaycal", "out"],
        |[dates, offsets], [roll, weekmask, holidays, calendar, out]| {
            let (dates, offsets) = (dates?, offsets?);
            let roll = roll.map_or(Ok(Roll::Raise), roll_arg)?;
            let calendar = [weekmask, holidays, calendar];
            let calendar = CalendarArgs::new("busday_offset", 6, calendar)?;
            Ok((dates, offsets, roll, calendar, out))
        },
    )?;
    let calendar = calendar.calendar()?;
    let dates = dates_arg(dates, &any_unit())?;
    let offsets = from_any(
        offsets,
        &Wanted::from(&DType::of::<i64>()),
        0,
        0,
        Requirements::NONE,
    )?
    .0;
    let out = out_arg(out)?;
    let output = out.map(|out| out.raw());
    // SAFETY: all of these are arrays, whose elements are valid.
    let result = writing_to(out.as_slice(), || unsafe {
        busday::busday_offset(
            &dates.raw(),
            &offsets.raw(),
            roll,
            &calendar,
            output.as_deref(),
        )
    });
    finish(py, result, out, [&dates, &offsets])
}

/// `np.busday_count(begindates, enddates, weekmask="1111100", holidays=(),
/// busdaycal=None, out=None)`
pub fn busday_count<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (begin, end, calendar, out) = args.parse_c_with(
        "busday_count",
        ["begindates", "enddates"],
        ["weekmask", "holidays", "busdaycal", "out"],
        |[begin, end], [weekmask, holidays, calendar, out]| {
            let (begin, end) = (begin?, end?);
            let calendar = [weekmask, holidays, calendar];
            Ok((
                begin,
                end,
                CalendarArgs::new("busday_count", 5, calendar)?,
                out,
            ))
        },
    )?;
    let calendar = calendar.calendar()?;
    let (begin, end) = (dates_arg(begin, &any_unit())?, dates_arg(end, &any_unit())?);
    let out = out_arg(out)?;
    let output = out.map(|out| out.raw());
    // SAFETY: all of these are arrays, whose elements are valid.
    let result = writing_to(out.as_slice(), || unsafe {
        busday::busday_count(&begin.raw(), &end.raw(), &calendar, output.as_deref())
    });
    finish(py, result, out, [&begin, &end])
}

/// `np.is_busday(dates, weekmask="1111100", holidays=None, busdaycal=None, out=None)`
pub fn is_busday<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (dates, calendar, out) = args.parse_c_with(
        "is_busday",
        ["dates"],
        ["weekmask", "holidays", "busdaycal", "out"],
        |[dates], [weekmask, holidays, calendar, out]| {
            let (dates, calendar) = (dates?, [weekmask, holidays, calendar]);
            Ok((dates, CalendarArgs::new("is_busday", 4, calendar)?, out))
        },
    )?;
    let calendar = calendar.calendar()?;
    let dates = dates_arg(dates, &day())?;
    let out = out_arg(out)?;
    let output = out.map(|out| out.raw());
    // SAFETY: both are arrays, whose elements are valid.
    let result = writing_to(out.as_slice(), || unsafe {
        busday::is_busday(&dates.raw(), &calendar, output.as_deref())
    });
    finish(py, result, out, [&dates])
}
