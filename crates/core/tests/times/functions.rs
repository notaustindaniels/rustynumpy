//! Business days, dates as strings, units and `arange`.

use std::sync::Arc;

use rustynumpy_core::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::datetime::busday::{BusDayCalendar, WeekMask, parse_weekmask};
use rustynumpy_core::datetime::convert::TimeSource;
use rustynumpy_core::datetime::funcs::{
    BusdayOffsetOpts, BusdayOpts, DatetimeAsStringOpts, TimeZone, arange, busday_count_with,
    busday_offset_with, datetime_as_string_with, datetime_data, is_busday_with,
    weekmask_from_array,
};
use rustynumpy_core::error::Result;
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, unknown};

fn weekmask(arg: Arg) -> Result<WeekMask> {
    match arg.value() {
        Value::Str(_) => parse_weekmask(arg.str().as_bytes()),
        _ => weekmask_from_array(&arg.array_like()),
    }
}

fn array(case: &Case, name: &str) -> Option<NdArray> {
    case.opt_kwarg(name).map(Arg::array)
}

/// `op` is the name of a function and how it gets its calendar.
pub fn business_day(op: &str, case: &Case) -> Result<Outcome> {
    // Every argument is read, whatever is wrong with the others.
    let holidays = array(case, "holidays");
    let out = array(case, "out");
    let inputs: Vec<NdArray> = case.args().into_iter().map(Arg::array).collect();
    let roll = case.opt_kwarg("roll").map(Arg::str);
    let weekmask = case.opt_kwarg("weekmask").map(weekmask).transpose()?;

    let (name, how) = op.split_once(' ').unwrap_or((op, ""));
    let (weekmask, holidays, busdaycal) = match how {
        "" => (weekmask, holidays, None),
        "calendar" => (None, None, Some(BusDayCalendar::from_arrays(weekmask, holidays.as_ref())?)),
        "both" => (weekmask, holidays, Some(BusDayCalendar::from_arrays(None, None)?)),
        other => return unknown(other),
    };
    if name == "busday_offset" {
        let roll = roll.map_or(Ok(Default::default()), |roll| roll.parse())?;
        let opts = BusdayOffsetOpts { roll, weekmask, holidays, busdaycal, out, __more: () };
        return Ok(busday_offset_with(&inputs[0], &inputs[1], &opts)?.into());
    }
    let opts = BusdayOpts { weekmask, holidays, busdaycal, out, __more: () };
    Ok(match name {
        "busday_count" => busday_count_with(&inputs[0], &inputs[1], &opts)?.into(),
        "is_busday" => is_busday_with(&inputs[0], &opts)?.into(),
        other => return unknown(other),
    })
}

pub fn calendar(case: &Case) -> Result<Outcome> {
    let holidays = case.arg(1).opt_array();
    let calendar = BusDayCalendar::from_arrays(Some(weekmask(case.arg(0))?), holidays.as_ref())?;
    let parts = [calendar.weekmask_array(), calendar.holidays_array()?];
    Ok(Value::Tuple(parts.map(Value::from).into()))
}

#[test]
#[cfg_attr(miri, ignore)]
fn business_days() {
    golden!("times_busday").layout().run(|case| match case.op() {
        "busdaycalendar" => calendar(case),
        "many" => {
            let roll = "nat".parse()?;
            let dates = case.arg(0).array().broadcast_to([case.arg(1).usize() / 700, 700])?;
            let opts = BusdayOffsetOpts { roll, ..Default::default() };
            let moved = busday_offset_with(&dates, &NdArray::from_vec(vec![3i64]), &opts)?;
            Ok(moved.into())
        }
        op => business_day(op, case),
    });
}

pub fn as_string(case: &Case) -> Result<Outcome> {
    let timezone = match case.op() {
        "offset" => {
            let minutes = case.arg(1).i32();
            TimeZone::Offset(Arc::new(move |_| Ok(minutes)))
        }
        _ => case.opt_kwarg("timezone").map_or(TimeZone::default(), |z| (&z.str()[..]).into()),
    };
    let opts = DatetimeAsStringOpts {
        unit: case.opt_kwarg("unit").and_then(Arg::opt_str),
        timezone,
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        ..Default::default()
    };
    Ok(datetime_as_string_with(&case.arg(0).array_like(), &opts)?.into())
}

#[test]
#[cfg_attr(miri, ignore)]
fn dates_as_strings() {
    golden!("times_as_string").layout().run(|case| match case.op() {
        "datetime_data" => {
            let (unit, count) = datetime_data(case.arg(0).dtype())?;
            Ok(Value::Tuple(vec![unit.into(), Value::int(count)]))
        }
        _ => as_string(case),
    });
}

/// An argument as the Python layer passes it.
pub fn source(arg: Arg) -> Result<TimeSource> {
    Ok(match arg.value() {
        Value::None => TimeSource::None,
        Value::Bool(v) => TimeSource::Int(i64::from(v).into()),
        Value::Str(text) => TimeSource::Str(text),
        Value::Bytes(text) => TimeSource::Bytes(text),
        Value::Array(a) => TimeSource::from_operand(&a.into(), true)?,
        _ => TimeSource::from_operand(&arg.operand(), false)?,
    })
}

/// `np.arange` with missing arguments at the end, or `None`.
pub fn range(case: &Case) -> Result<Outcome> {
    let [start, stop, step] =
        [0, 1, 2].map(|i| case.opt_arg(i).map_or(Ok(TimeSource::None), source));
    let dtype = case.opt_arg(3).or_else(|| case.opt_kwarg("dtype")).and_then(Arg::opt_dtype);
    Ok(arange(Some(&start?), Some(&stop?), Some(&step?), dtype.as_ref())?.into())
}

#[test]
#[cfg_attr(miri, ignore)]
fn ranges() {
    golden!("times_arange").layout().run(range);
}
