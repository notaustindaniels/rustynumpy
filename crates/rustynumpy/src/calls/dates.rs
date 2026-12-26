//! Dates, time differences and business days.

use super::*;

/// A date, a time difference, or what stands for one.
enum Time {
    Text(String),
    /// `None` if it does not fit into 64 bits.
    Integer(Option<i64>),
    Value(TimeKind, DatetimeMeta, i64),
    /// More than one value.
    Array(TimeKind),
    Other,
}

impl Time {
    fn new(array: &ArrayView<'_>) -> Result<Time> {
        let dtype = &array.raw().dtype;
        let kind = match dtype.num() {
            TypeNum::Datetime => TimeKind::Datetime,
            TypeNum::Timedelta => TimeKind::Timedelta,
            _ if array.ndim() > 0 => return Ok(Time::Other),
            TypeNum::Unicode | TypeNum::String | TypeNum::VString => {
                return Ok(Time::Text(crate::text::read_all(array)?.remove(0)));
            }
            num if num.is_integer() || num == TypeNum::Bool => {
                return Ok(Time::Integer(array.only_item::<i64>().ok()));
            }
            _ => return Ok(Time::Other),
        };
        if array.ndim() > 0 {
            return Ok(Time::Array(kind));
        }
        let meta = dtype.datetime_meta().unwrap_or(DatetimeMeta::GENERIC);
        let native = array.cast_to(&dtype.new_byteorder(ByteOrderChange::Native))?;
        let value = view_as(&native, &dtype::int64)?.only_item()?;
        Ok(Time::Value(kind, meta, value))
    }

    fn object(&self) -> TimeObject<'_> {
        match *self {
            Time::Text(ref text) => TimeObject::Text(text.as_bytes()),
            Time::Integer(number) => TimeObject::Integer(number),
            Time::Value(kind, meta, value) => {
                let meta = meta.into();
                match kind {
                    TimeKind::Datetime => TimeObject::Datetime64 { meta, value },
                    TimeKind::Timedelta => TimeObject::Timedelta64 { meta, value },
                }
            }
            Time::Array(kind) => TimeObject::TimeArray(kind),
            Time::Other => TimeObject::Other,
        }
    }
}

/// `np.datetime64(value, unit)` or `np.timedelta64(value, unit)`
pub fn time_scalar(
    value: &ArrayView<'_>,
    unit: Option<DatetimeMeta>,
    kind: TimeKind,
) -> Result<Array> {
    let value = Time::new(value)?;
    let mut environment = HostEnvironment::default();
    let unit = unit.map(DatetimeMetaData::from);
    let casting = Casting::SameKind.into();
    let result = match kind {
        TimeKind::Datetime => {
            pyfields::convert_pyobject_to_datetime(unit, &value.object(), casting, &mut environment)
        }
        TimeKind::Timedelta => pyfields::convert_pyobject_to_timedelta(
            unit,
            &value.object(),
            casting,
            &mut environment,
        ),
    };
    let (meta, value) = environment.finish(result)?;
    let dtype = match kind {
        TimeKind::Datetime => engine::DType::datetime64(meta.into()),
        TimeKind::Timedelta => engine::DType::timedelta64(meta.into()),
    };
    Ok(view_as(&Array::of_number(value), &DType::new(dtype)?)?.into_owned())
}

/// `np.arange(start, stop, step)` if one of these is a date or a time difference.
pub fn date_range(
    start: Option<&ArrayView<'_>>,
    stop: &ArrayView<'_>,
    step: Option<&ArrayView<'_>>,
) -> Result<Array> {
    let start = start.map(Time::new).transpose()?;
    let stop = Time::new(stop)?;
    let step = step.map(Time::new).transpose()?;
    let mut environment = HostEnvironment::default();
    let result = engine::datetimes::arange(
        start.as_ref().map(Time::object).as_ref(),
        Some(&stop.object()),
        step.as_ref().map(Time::object).as_ref(),
        None,
        &mut environment,
    );
    let array = environment.finish(result)?;
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}

/// `np.busday_offset(dates, offsets, roll, busdaycal=calendar)`
pub fn busday_offset(
    dates: &ArrayView<'_>,
    offsets: &ArrayView<'_>,
    roll: Roll,
    calendar: &BusdayCalendar,
) -> Result<Array> {
    // SAFETY: the arrays can be read.
    let result = unsafe { busday::busday_offset(dates.raw(), offsets.raw(), roll, calendar, None) };
    new_dates(result)
}

/// `np.busday_count(begins, ends, busdaycal=calendar)`
pub fn busday_count(
    begins: &ArrayView<'_>,
    ends: &ArrayView<'_>,
    calendar: &BusdayCalendar,
) -> Result<Array> {
    // SAFETY: the arrays can be read.
    let result = unsafe { busday::busday_count(begins.raw(), ends.raw(), calendar, None) };
    new_dates(result)
}

/// `np.is_busday(dates, busdaycal=calendar)`
pub fn is_busday(dates: &ArrayView<'_>, calendar: &BusdayCalendar) -> Result<Array> {
    // SAFETY: the array can be read.
    let result = unsafe { busday::is_busday(dates.raw(), calendar, None) };
    new_dates(result)
}

fn new_dates(result: Result<Option<Allocated>>) -> Result<Array> {
    let array = result?.expect("there is no `out`");
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}

/// The argument `holidays` of the functions for business days, as days since 1970.
pub fn holidays(dates: &ArrayView<'_>) -> Result<Vec<i64>> {
    // SAFETY: the array can be read.
    unsafe { busday::holidays(dates.raw()) }
}

/// `np.datetime_as_string(dates, unit, timezone, casting)`
pub fn datetime_as_string(
    dates: &ArrayView<'_>,
    unit: Option<&str>,
    timezone: &str,
    casting: Casting,
) -> Result<Array> {
    let mut environment = HostEnvironment::default();
    // SAFETY: the array can be read.
    let result = unsafe {
        engine::datetimes::datetime_as_string(
            dates.raw(),
            unit.map(str::as_bytes),
            TimeZone::Named(timezone.as_bytes()),
            casting,
            &mut environment,
        )
    };
    let array = environment.finish(result)?;
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}
