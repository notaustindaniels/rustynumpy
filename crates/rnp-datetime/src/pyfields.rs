//! Conversions between NumPy times and Python objects, on plain fields.
//!
//! Ported from `_core/src/multiarray/datetime.c`
//! (`NpyDatetime_ConvertPyDateTimeToDatetimeStruct`, `get_tzoffset_from_pytzinfo`,
//! `convert_pyobject_to_datetime`, `convert_pyobject_to_timedelta`,
//! `convert_datetime_to_pyobject`, `convert_timedelta_to_pyobject`, `datetime_hash`,
//! `timedelta_hash`, `find_object_datetime64_meta`, `find_object_timedelta64_meta`) and
//! the `str` and `repr` of the scalar types in
//! `_core/src/multiarray/scalartypes.c.src`.
//!
//! The caller takes Python objects apart into [`TimeObject`], and builds Python objects
//! from [`PyDatetimeValue`], [`PyTimedeltaValue`] and [`HashKey`].

use crate::NAT;
use crate::calendar::{
    DatetimeStruct, TimedeltaStruct, add_minutes_to_datetimestruct, cast_datetime_to_datetime,
    cast_timedelta_to_timedelta, convert_datetime64_to_datetimestruct,
    convert_datetimestruct_to_datetime64, convert_timedelta_to_timedeltastruct, days_in_month,
    get_datetimestruct_minutes,
};
use crate::env::Environment;
use crate::error::{CastSource, DatetimeError, DatetimeWarning, ExceptionClass, Result, TimeKind};
use crate::iso8601::{datetime64_to_string, parse_iso_8601_datetime};
use crate::meta::{
    DatetimeMetaData, check_metadata_cast, compute_datetime_metadata_greatest_common_divisor,
    strtol,
};
use crate::unit::{Casting, DatetimeUnit};

// ---------------------------------------------------------------------------------
// From Python
// ---------------------------------------------------------------------------------

/// The date part of `NpyDatetime_ConvertPyDateTimeToDatetimeStruct`: checks `year`,
/// `month` and `day` of a `datetime.date`, `datetime.datetime`, or anything with these
/// attributes.
pub fn pydate_to_datetimestruct(year: i64, month: i32, day: i32) -> Result<DatetimeStruct> {
    if day < 1 || day > days_in_month(year, month) {
        return Err(DatetimeError::InvalidDate { year, month, day });
    }
    Ok(DatetimeStruct::from_date(year, month, day))
}

/// The time part of `NpyDatetime_ConvertPyDateTimeToDatetimeStruct`: checks and adds the
/// remaining attributes of a `datetime.datetime`.
///
/// NumPy reads these attributes only after the date has been accepted.
pub fn set_pydatetime_time(
    dts: &mut DatetimeStruct,
    hour: i32,
    minute: i32,
    second: i32,
    microsecond: i32,
) -> Result<()> {
    if !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..60).contains(&second)
        || !(0..1_000_000).contains(&microsecond)
    {
        return Err(DatetimeError::InvalidTime {
            hour,
            minute,
            second,
            microsecond,
        });
    }
    dts.hour = hour;
    dts.min = minute;
    dts.sec = second;
    dts.us = microsecond;
    Ok(())
}

/// The time zone part of `NpyDatetime_ConvertPyDateTimeToDatetimeStruct`: converts to
/// UTC, dropping the seconds of the offset.
///
/// For a datetime whose `tzinfo` is not `None`, first issue
/// [`DatetimeWarning::Timezone`], then call `tzinfo.utcoffset(obj).total_seconds()`.
pub fn apply_utcoffset(dts: &mut DatetimeStruct, offset_seconds: f64) {
    let seconds = if offset_seconds.abs() < 2_f64.powi(31) {
        offset_seconds as i32
    } else {
        // What x86 makes of numbers that do not fit into an `int`.
        i32::MIN
    };
    add_minutes_to_datetimestruct(dts, -(seconds / 60));
}

/// The last step of `get_tzoffset_from_pytzinfo`: the UTC offset in minutes, from a time
/// in UTC and the same time converted with `astimezone()`.
pub fn tzoffset_from_fields(utc: &DatetimeStruct, local: &DatetimeStruct) -> i32 {
    get_datetimestruct_minutes(local).wrapping_sub(get_datetimestruct_minutes(utc)) as i32
}

/// A Python object, as far as the conversion to datetimes and timedeltas is concerned.
///
/// Classify an object in the order of the variants. Attributes count, not classes: an
/// object with `year`, `month` and `day` is a date.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimeObject<'a> {
    /// `str`, or `bytes` decoded to `str`, as UTF-8.
    Text(&'a [u8]),
    /// `int` (including `bool`), or `None` if it does not fit into 64 bits.
    Integer(Option<i64>),
    /// `numpy.datetime64`, or a zero-dimensional array of them.
    Datetime64 {
        /// Its metadata.
        meta: DatetimeMetaData,
        /// Its value.
        value: i64,
    },
    /// `numpy.timedelta64`, or a zero-dimensional array of them.
    Timedelta64 {
        /// Its metadata.
        meta: DatetimeMetaData,
        /// Its value.
        value: i64,
    },
    /// An object with the attributes of `datetime.date`: the result of
    /// [`pydate_to_datetimestruct`].
    PyDate(DatetimeStruct),
    /// An object with the attributes of `datetime.datetime`: the result of
    /// [`pydate_to_datetimestruct`] and [`set_pydatetime_time`].
    ///
    /// A time zone matters only when the value is converted to a datetime, that is in
    /// [`convert_pyobject_to_datetime`] and [`datetime_arange`]. For those, call
    /// [`apply_utcoffset`], too. NumPy ignores time zones, without a warning, in the
    /// search for a unit and in conversions to timedeltas.
    ///
    /// [`datetime_arange`]: crate::arange::datetime_arange
    PyDatetime(DatetimeStruct),
    /// An object with the attributes of `datetime.timedelta`.
    PyTimedelta {
        /// `days`
        days: i64,
        /// `seconds`
        seconds: i32,
        /// `microseconds`
        microseconds: i32,
    },
    /// `None`
    None,
    /// A NumPy integer scalar, or `None` if it does not fit into 64 bits.
    NumpyInteger(Option<i64>),
    /// An array of `datetime64` or `timedelta64` with at least one dimension. It cannot
    /// be converted, but `arange` looks at its type.
    TimeArray(TimeKind),
    /// Anything else.
    Other,
}

impl TimeObject<'_> {
    /// `is_any_numpy_datetime`
    pub const fn is_any_datetime(&self) -> bool {
        matches!(
            self,
            TimeObject::Datetime64 { .. }
                | TimeObject::PyDate(_)
                | TimeObject::PyDatetime(_)
                | TimeObject::TimeArray(TimeKind::Datetime)
        )
    }

    /// `is_any_numpy_timedelta`
    pub const fn is_any_timedelta(&self) -> bool {
        matches!(
            self,
            TimeObject::Timedelta64 { .. }
                | TimeObject::PyTimedelta { .. }
                | TimeObject::TimeArray(TimeKind::Timedelta)
        )
    }
}

fn warn_if_generic(meta: &DatetimeMetaData, env: &mut dyn Environment) -> Result<()> {
    if meta.is_generic() {
        env.warn(DatetimeWarning::GenericUnit)
    } else {
        Ok(())
    }
}

/// `convert_pyobject_to_datetime`: the metadata and value of a new datetime.
///
/// `meta` is the wanted metadata; without it, the input decides.
pub fn convert_pyobject_to_datetime(
    meta: Option<DatetimeMetaData>,
    input: &TimeObject<'_>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<(DatetimeMetaData, i64)> {
    let (dts, unit, source) = match *input {
        TimeObject::Text(text) => {
            let parsed = parse_iso_8601_datetime(text, meta.map(|meta| meta.base), casting, env)?;
            let meta = meta.unwrap_or(DatetimeMetaData::unit(parsed.bestunit));
            let value = convert_datetimestruct_to_datetime64(&meta, &parsed.dts)?;
            warn_if_generic(&meta, env)?;
            return Ok((meta, value));
        }
        TimeObject::Integer(value) => {
            return match (meta.filter(|meta| !meta.is_generic()), value) {
                (None, _) => Err(DatetimeError::IntegerNeedsUnit),
                (_, None) => Err(DatetimeError::IntegerTooLarge),
                (Some(meta), Some(value)) => Ok((meta, value)),
            };
        }
        TimeObject::Datetime64 { meta: src, value } => {
            let Some(meta) = meta else {
                return Ok((src, value));
            };
            // NaT slips through any rule.
            if value != NAT {
                check_metadata_cast(
                    TimeKind::Datetime,
                    CastSource::NumpyScalar,
                    &src,
                    &meta,
                    casting,
                )?;
            }
            return Ok((meta, cast_datetime_to_datetime(&src, &meta, value)?));
        }
        TimeObject::PyDate(dts) => (dts, DatetimeUnit::Day, CastSource::PyDate),
        TimeObject::PyDatetime(dts) => (dts, DatetimeUnit::Microsecond, CastSource::PyDatetime),
        _ => {
            // Unsafe casting turns anything into NaT.
            if casting == Casting::Unsafe
                || (*input == TimeObject::None && casting == Casting::SameKind)
            {
                let meta = meta.unwrap_or(DatetimeMetaData::GENERIC);
                warn_if_generic(&meta, env)?;
                return Ok((meta, NAT));
            }
            return Err(DatetimeError::UnconvertibleObject(TimeKind::Datetime));
        }
    };

    let natural = DatetimeMetaData::unit(unit);
    let meta = match meta {
        None => natural,
        Some(meta) => {
            check_metadata_cast(TimeKind::Datetime, source, &natural, &meta, casting)?;
            meta
        }
    };
    Ok((meta, convert_datetimestruct_to_datetime64(&meta, &dts)?))
}

/// The string branch of `convert_pyobject_to_timedelta`: a decimal integer or NaT.
/// Leading white space and values out of range (which saturate) are accepted, as with
/// `strtol`.
pub fn parse_timedelta_string(text: &[u8]) -> Option<i64> {
    if text.is_empty() || text.eq_ignore_ascii_case(b"nat") {
        return Some(NAT);
    }
    let (value, end) = strtol(text, 0);
    (end == text.len()).then_some(value)
}

/// `convert_pyobject_to_timedelta`: the metadata and value of a new timedelta.
///
/// `meta` is the wanted metadata; without it, the input decides.
pub fn convert_pyobject_to_timedelta(
    meta: Option<DatetimeMetaData>,
    input: &TimeObject<'_>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<(DatetimeMetaData, i64)> {
    let meta_or_generic = meta.unwrap_or(DatetimeMetaData::GENERIC);
    match *input {
        TimeObject::Text(text) => {
            if let Some(value) = parse_timedelta_string(text) {
                warn_if_generic(&meta_or_generic, env)?;
                return Ok((meta_or_generic, value));
            }
        }
        TimeObject::Integer(value) => {
            let value = value.ok_or(DatetimeError::IntegerTooLarge)?;
            warn_if_generic(&meta_or_generic, env)?;
            return Ok((meta_or_generic, value));
        }
        TimeObject::Timedelta64 { meta: src, value } => {
            let Some(meta) = meta else {
                return Ok((src, value));
            };
            // NaT slips through any rule.
            if value != NAT {
                check_metadata_cast(
                    TimeKind::Timedelta,
                    CastSource::NumpyScalar,
                    &src,
                    &meta,
                    casting,
                )?;
            }
            return Ok((meta, cast_timedelta_to_timedelta(&src, &meta, value)?));
        }
        TimeObject::PyTimedelta {
            days,
            seconds,
            microseconds,
        } => {
            let value = days
                .wrapping_mul(86_400 * 1_000_000)
                .wrapping_add(i64::from(seconds) * 1_000_000)
                .wrapping_add(i64::from(microseconds));
            let microsecond = DatetimeMetaData::unit(DatetimeUnit::Microsecond);
            let Some(meta) = meta else {
                return Ok((microsecond, value));
            };
            // The casting rule applies to the coarsest unit that holds the value, so
            // that whole seconds can be cast to seconds safely.
            let natural = DatetimeMetaData::unit(coarsest_unit_of_microseconds(value));
            check_metadata_cast(
                TimeKind::Timedelta,
                CastSource::PyTimedelta,
                &natural,
                &meta,
                casting,
            )?;
            return Ok((
                meta,
                cast_timedelta_to_timedelta(&microsecond, &meta, value)?,
            ));
        }
        _ => {}
    }

    // Unsafe casting turns anything else into NaT, even NumPy integers.
    if casting == Casting::Unsafe || (*input == TimeObject::None && casting == Casting::SameKind) {
        return Ok((meta_or_generic, NAT));
    }
    if let TimeObject::NumpyInteger(value) = *input {
        return Ok((
            meta_or_generic,
            value.ok_or(DatetimeError::IntegerTooLarge)?,
        ));
    }
    Err(DatetimeError::UnconvertibleObject(TimeKind::Timedelta))
}

fn coarsest_unit_of_microseconds(value: i64) -> DatetimeUnit {
    const SECOND: i64 = 1_000_000;
    for (unit, next) in [
        (DatetimeUnit::Microsecond, 1000),
        (DatetimeUnit::Millisecond, SECOND),
        (DatetimeUnit::Second, 60 * SECOND),
        (DatetimeUnit::Minute, 3600 * SECOND),
        (DatetimeUnit::Hour, 86_400 * SECOND),
        (DatetimeUnit::Day, 7 * 86_400 * SECOND),
    ] {
        if value % next != 0 {
            return unit;
        }
    }
    DatetimeUnit::Week
}

/// `find_object_datetime64_meta`: combines the metadata found so far with that of one
/// more object, for arrays created with a unitless `datetime64` dtype. Start with
/// [`DatetimeMetaData::GENERIC`].
///
/// NumPy goes by classes here: use [`TimeObject::PyDate`] and [`TimeObject::PyDatetime`]
/// only for instances of the Python classes (their value is ignored), and
/// [`TimeObject::Datetime64`] only for scalars.
pub fn find_object_datetime64_meta(
    meta: &DatetimeMetaData,
    input: &TimeObject<'_>,
    env: &mut dyn Environment,
) -> Result<DatetimeMetaData> {
    let found = match *input {
        TimeObject::Datetime64 { meta, .. } => meta,
        TimeObject::Text(_) => {
            match convert_pyobject_to_datetime(None, input, Casting::Unsafe, env) {
                Ok((found, _)) => found,
                // A malformed string is reported later, when it is converted.
                Err(error) if error.exception() == ExceptionClass::ValueError => {
                    return Ok(*meta);
                }
                Err(error) => return Err(error),
            }
        }
        TimeObject::PyDatetime(_) => DatetimeMetaData::unit(DatetimeUnit::Microsecond),
        TimeObject::PyDate(_) => DatetimeMetaData::unit(DatetimeUnit::Day),
        _ => return Ok(*meta),
    };
    compute_datetime_metadata_greatest_common_divisor(meta, &found, false, false)
}

/// `find_object_timedelta64_meta`: like [`find_object_datetime64_meta`], for
/// `timedelta64`.
pub fn find_object_timedelta64_meta(
    meta: &DatetimeMetaData,
    input: &TimeObject<'_>,
) -> Result<DatetimeMetaData> {
    match *input {
        TimeObject::Timedelta64 { meta: found, .. } => {
            compute_datetime_metadata_greatest_common_divisor(meta, &found, true, true)
        }
        TimeObject::PyTimedelta { .. } => compute_datetime_metadata_greatest_common_divisor(
            meta,
            &DatetimeMetaData::unit(DatetimeUnit::Microsecond),
            false,
            false,
        ),
        _ => Ok(*meta),
    }
}

// ---------------------------------------------------------------------------------
// To Python
// ---------------------------------------------------------------------------------

/// The Python object that a datetime converts to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PyDatetimeValue {
    /// `None`
    None,
    /// `int`
    Int(i64),
    /// `datetime.date(year, month, day)`
    Date {
        /// 1 to 9999
        year: i32,
        /// 1 to 12
        month: i32,
        /// 1 to 31
        day: i32,
    },
    /// `datetime.datetime(year, month, day, hour, minute, second, microsecond)`
    Datetime {
        /// 1 to 9999
        year: i32,
        /// 1 to 12
        month: i32,
        /// 1 to 31
        day: i32,
        /// 0 to 23
        hour: i32,
        /// 0 to 59
        minute: i32,
        /// 0 to 59
        second: i32,
        /// 0 to 999999
        microsecond: i32,
    },
}

/// Whether `datetime.datetime` can represent the year.
fn is_python_year(year: i64) -> bool {
    (1..=9999).contains(&year)
}

/// `convert_datetime_to_pyobject`: `None` for NaT and generic units, an integer for units
/// finer than microseconds and years outside of 1 to 9999, a date up to days and a
/// datetime otherwise.
pub fn convert_datetime_to_pyobject(meta: &DatetimeMetaData, dt: i64) -> Result<PyDatetimeValue> {
    if dt == NAT || meta.is_generic() {
        return Ok(PyDatetimeValue::None);
    }
    if meta.base > DatetimeUnit::Microsecond {
        return Ok(PyDatetimeValue::Int(dt));
    }
    let dts = convert_datetime64_to_datetimestruct(meta, dt)?;
    Ok(if !is_python_year(dts.year) || dts.sec == 60 {
        PyDatetimeValue::Int(dt)
    } else if meta.base > DatetimeUnit::Day {
        PyDatetimeValue::Datetime {
            year: dts.year as i32,
            month: dts.month,
            day: dts.day,
            hour: dts.hour,
            minute: dts.min,
            second: dts.sec,
            microsecond: dts.us,
        }
    } else {
        PyDatetimeValue::Date {
            year: dts.year as i32,
            month: dts.month,
            day: dts.day,
        }
    })
}

/// The Python object that a timedelta converts to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PyTimedeltaValue {
    /// `None`
    None,
    /// `int`
    Int(i64),
    /// `datetime.timedelta(days, seconds, microseconds)`
    Timedelta {
        /// -999999999 to 999999999
        days: i32,
        /// 0 to 86399, or any number of them for a hash in units finer than picoseconds,
        /// which are not split into days
        seconds: i32,
        /// 0 to 999999
        microseconds: i32,
    },
}

/// Whether `datetime.timedelta` can represent the number of days.
fn is_python_days(days: i64) -> bool {
    (-999_999_999..=999_999_999).contains(&days)
}

/// `convert_timedelta_to_pyobject`: `None` for NaT, an integer for generic units, years,
/// months, units finer than microseconds and values out of range, and a
/// `datetime.timedelta` otherwise.
pub fn convert_timedelta_to_pyobject(meta: &DatetimeMetaData, td: i64) -> Result<PyTimedeltaValue> {
    if td == NAT {
        return Ok(PyTimedeltaValue::None);
    }
    // Generic units sort after microseconds.
    if meta.base > DatetimeUnit::Microsecond || meta.base <= DatetimeUnit::Month {
        return Ok(PyTimedeltaValue::Int(td));
    }
    let tds = convert_timedelta_to_timedeltastruct(meta, td)?;
    Ok(if is_python_days(tds.day) {
        PyTimedeltaValue::Timedelta {
            days: tds.day as i32,
            seconds: tds.sec,
            microseconds: tds.us,
        }
    } else {
        PyTimedeltaValue::Int(td)
    })
}

/// What to hash in place of a datetime or timedelta, so that equal values have equal
/// hashes and agree with the Python classes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HashKey {
    /// NaT hashes by identity, like NaN.
    Identity,
    /// A Python `int`.
    Int(i64),
    /// A `datetime.datetime`; the variant is always [`PyDatetimeValue::Datetime`].
    Datetime(PyDatetimeValue),
    /// A `datetime.timedelta`; the variant is always [`PyTimedeltaValue::Timedelta`].
    Timedelta(PyTimedeltaValue),
    /// The `bytes` of [`DatetimeStruct::to_ne_bytes`].
    DatetimeBytes([u8; 40]),
    /// The `bytes` of [`TimedeltaStruct::to_ne_bytes`].
    TimedeltaBytes([u8; 24]),
}

/// `datetime_hash`, except for the hashing itself.
pub fn datetime_hash_key(meta: &DatetimeMetaData, dt: i64) -> Result<HashKey> {
    if dt == NAT {
        return Ok(HashKey::Identity);
    }
    if meta.is_generic() {
        return Ok(HashKey::Int(dt));
    }
    let dts = convert_datetime64_to_datetimestruct(meta, dt)?;
    if !is_python_year(dts.year) || dts.ps != 0 || dts.as_ != 0 {
        return Ok(HashKey::DatetimeBytes(dts.to_ne_bytes()));
    }
    // Dates are hashed as datetimes, because M8[D] and M8[us] compare equal.
    Ok(HashKey::Datetime(PyDatetimeValue::Datetime {
        year: dts.year as i32,
        month: dts.month,
        day: dts.day,
        hour: dts.hour,
        minute: dts.min,
        second: dts.sec,
        microsecond: dts.us,
    }))
}

/// `timedelta_hash`, except for the hashing itself.
pub fn timedelta_hash_key(meta: &DatetimeMetaData, td: i64) -> Result<HashKey> {
    if td == NAT {
        return Ok(HashKey::Identity);
    }
    match meta.base {
        // Equal to values of every other unit, so there is no consistent hash.
        DatetimeUnit::Generic => return Err(DatetimeError::UnhashableGeneric),
        DatetimeUnit::Year => return Ok(HashKey::Int(td.wrapping_mul(12))),
        DatetimeUnit::Month => return Ok(HashKey::Int(td)),
        _ => {}
    }
    let tds: TimedeltaStruct = convert_timedelta_to_timedeltastruct(meta, td)?;
    if !is_python_days(tds.day) || tds.ps != 0 || tds.as_ != 0 {
        return Ok(HashKey::TimedeltaBytes(tds.to_ne_bytes()));
    }
    Ok(HashKey::Timedelta(PyTimedeltaValue::Timedelta {
        days: tds.day as i32,
        seconds: tds.sec,
        microseconds: tds.us,
    }))
}

// ---------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------

/// `datetimetype_repr`: for example `np.datetime64('2000-01-01')` or
/// `np.datetime64('2000-01-01T00:00:00','25s')`.
///
/// `module` is `"np"`, or `"numpy"` for the legacy print modes up to 1.25.
pub fn datetime64_repr(meta: &DatetimeMetaData, dt: i64, module: &str) -> Result<String> {
    let iso = datetime64_to_string(meta, dt)?;
    // The unit can be told from the string, except for hours, which print like the
    // beginning of a longer string, and for NaT.
    let implied = (meta.num == 1 && meta.base != DatetimeUnit::Hour) || meta.is_generic();
    Ok(if implied && dt != NAT {
        format!("{module}.datetime64('{iso}')")
    } else {
        format!("{module}.datetime64('{iso}','{}')", meta.to_metastr(true))
    })
}

/// `timedeltatype_repr`: for example `np.timedelta64(5,'s')` or
/// `np.timedelta64('NaT','D')`. For `module` see [`datetime64_repr`].
pub fn timedelta64_repr(meta: &DatetimeMetaData, td: i64, module: &str) -> String {
    let value = if td == NAT {
        "'NaT'".to_owned()
    } else {
        td.to_string()
    };
    if meta.is_generic() {
        format!("{module}.timedelta64({value})")
    } else {
        format!("{module}.timedelta64({value},'{}')", meta.to_metastr(true))
    }
}

/// Room for any string of [`write_timedelta64_string`].
pub const TIMEDELTA_MAX_STRLEN: usize = 20 + 1 + 18;

/// `timedeltatype_str`: for example `"75 seconds"` for three units of 25 seconds. The
/// product wraps around silently.
pub fn timedelta64_to_string(meta: &DatetimeMetaData, td: i64) -> String {
    let mut buffer = [0; TIMEDELTA_MAX_STRLEN];
    let len = write_timedelta64_string(meta, td, &mut buffer);
    String::from_utf8_lossy(&buffer[..len]).into_owned()
}

/// Writes [`timedelta64_to_string`] to a buffer and returns its length.
pub fn write_timedelta64_string(
    meta: &DatetimeMetaData,
    td: i64,
    out: &mut [u8; TIMEDELTA_MAX_STRLEN],
) -> usize {
    use std::io::Write;

    if td == NAT {
        out[..3].copy_from_slice(b"NaT");
        return 3;
    }
    let value = td.wrapping_mul(i64::from(meta.num));
    let mut rest = &mut out[..];
    // The buffer is long enough for every value and unit.
    let _ = write!(rest, "{value} {}", meta.base.verbose_name());
    let left = rest.len();
    TIMEDELTA_MAX_STRLEN - left
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::FixedEnvironment;
    use DatetimeUnit::*;

    fn unit(base: DatetimeUnit) -> DatetimeMetaData {
        DatetimeMetaData::unit(base)
    }

    fn to_datetime(
        meta: Option<DatetimeMetaData>,
        input: TimeObject<'_>,
        casting: Casting,
    ) -> Result<(DatetimeMetaData, i64)> {
        convert_pyobject_to_datetime(meta, &input, casting, &mut FixedEnvironment::default())
    }

    fn to_timedelta(
        meta: Option<DatetimeMetaData>,
        input: TimeObject<'_>,
        casting: Casting,
    ) -> Result<(DatetimeMetaData, i64)> {
        convert_pyobject_to_timedelta(meta, &input, casting, &mut FixedEnvironment::default())
    }

    #[test]
    fn python_fields_are_validated() {
        assert_eq!(
            pydate_to_datetimestruct(2001, 2, 29)
                .unwrap_err()
                .to_string(),
            "Invalid date (2001,2,29) when converting to NumPy datetime"
        );
        assert!(pydate_to_datetimestruct(2000, 13, 1).is_err());
        let mut dts = pydate_to_datetimestruct(2000, 2, 29).unwrap();
        assert_eq!(
            set_pydatetime_time(&mut dts, 24, 0, 0, 0)
                .unwrap_err()
                .to_string(),
            "Invalid time (24,0,0,0) when converting to NumPy datetime"
        );
        set_pydatetime_time(&mut dts, 23, 59, 58, 999_999).unwrap();
        let before = dts;
        apply_utcoffset(&mut dts, -119.0);
        assert_eq!((dts.month, dts.day, dts.hour, dts.min), (3, 1, 0, 0));
        assert_eq!(tzoffset_from_fields(&before, &dts), 1);
    }

    #[test]
    fn datetimes_from_objects() {
        let same_kind = Casting::SameKind;
        assert_eq!(
            to_datetime(None, TimeObject::Text(b"2000-01"), same_kind),
            Ok((unit(Month), 360))
        );
        let date = DatetimeStruct::from_date(2000, 1, 2);
        assert_eq!(
            to_datetime(None, TimeObject::PyDate(date), same_kind),
            Ok((unit(Day), 10_958))
        );
        assert_eq!(
            to_datetime(Some(unit(Second)), TimeObject::PyDatetime(date), same_kind),
            Ok((unit(Second), 946_771_200))
        );
        assert_eq!(
            to_datetime(
                Some(unit(Second)),
                TimeObject::PyDatetime(date),
                Casting::Safe
            )
            .unwrap_err()
            .to_string(),
            "Cannot cast datetime.datetime object from metadata [us] to [s] according to the rule \
             'safe'"
        );
        assert_eq!(
            to_datetime(None, TimeObject::Integer(None), same_kind)
                .unwrap_err()
                .to_string(),
            "Converting an integer to a NumPy datetime requires a specified unit"
        );
        assert_eq!(
            to_datetime(Some(unit(Day)), TimeObject::Integer(None), same_kind),
            Err(DatetimeError::IntegerTooLarge)
        );
        let scalar = |value| TimeObject::Datetime64 {
            meta: unit(Day),
            value,
        };
        assert_eq!(
            to_datetime(Some(unit(Month)), scalar(NAT), Casting::No),
            Ok((unit(Month), NAT))
        );
        assert_eq!(
            to_datetime(Some(unit(Month)), scalar(59), same_kind),
            Ok((unit(Month), 2))
        );
        assert_eq!(
            to_datetime(Some(unit(Month)), scalar(0), Casting::Safe)
                .unwrap_err()
                .to_string(),
            "Cannot cast NumPy timedelta64 scalar from metadata [D] to [M] according to the rule \
             'safe'"
        );
        assert_eq!(
            to_datetime(Some(unit(Day)), TimeObject::None, Casting::Safe),
            Err(DatetimeError::UnconvertibleObject(TimeKind::Datetime))
        );
        assert_eq!(
            to_datetime(Some(unit(Day)), TimeObject::Other, Casting::Unsafe),
            Ok((unit(Day), NAT))
        );
    }

    #[test]
    fn generic_units_warn() {
        let warnings = |meta, input: TimeObject<'_>| {
            let mut env = FixedEnvironment::default();
            let _ = convert_pyobject_to_datetime(meta, &input, Casting::SameKind, &mut env);
            env.warnings
        };
        assert_eq!(
            warnings(None, TimeObject::Text(b"NaT")),
            [DatetimeWarning::GenericUnit]
        );
        assert_eq!(warnings(Some(unit(Day)), TimeObject::Text(b"NaT")), []);
        assert_eq!(
            warnings(None, TimeObject::None),
            [DatetimeWarning::GenericUnit]
        );
        let warnings = |meta, input: TimeObject<'_>| {
            let mut env = FixedEnvironment::default();
            let _ = convert_pyobject_to_timedelta(meta, &input, Casting::SameKind, &mut env);
            env.warnings
        };
        for input in [TimeObject::Integer(Some(1)), TimeObject::Text(b"1")] {
            assert_eq!(warnings(None, input), [DatetimeWarning::GenericUnit]);
            assert_eq!(warnings(Some(unit(Day)), input), []);
        }
        for input in [TimeObject::None, TimeObject::NumpyInteger(Some(1))] {
            assert_eq!(warnings(None, input), []);
        }
    }

    #[test]
    fn timedeltas_from_objects() {
        let same_kind = Casting::SameKind;
        let delta = |days, seconds, microseconds| TimeObject::PyTimedelta {
            days,
            seconds,
            microseconds,
        };
        assert_eq!(
            to_timedelta(None, delta(1, 2, 3), same_kind),
            Ok((unit(Microsecond), 86_402_000_003))
        );
        // Whole weeks can be cast to weeks safely.
        assert_eq!(
            to_timedelta(Some(unit(Week)), delta(14, 0, 0), Casting::Safe),
            Ok((unit(Week), 2))
        );
        assert_eq!(
            to_timedelta(Some(unit(Week)), delta(0, 60, 0), Casting::Safe)
                .unwrap_err()
                .to_string(),
            "Cannot cast datetime.timedelta object from metadata [m] to [W] according to the rule \
             'safe'"
        );
        assert_eq!(
            to_timedelta(Some(unit(Day)), TimeObject::Text(b" -12"), same_kind),
            Ok((unit(Day), -12))
        );
        assert_eq!(
            to_timedelta(Some(unit(Day)), TimeObject::Text(b"12 "), same_kind)
                .unwrap_err()
                .to_string(),
            "Could not convert object to NumPy timedelta"
        );
        assert_eq!(
            to_timedelta(
                Some(unit(Day)),
                TimeObject::NumpyInteger(Some(3)),
                Casting::Unsafe
            ),
            Ok((unit(Day), NAT))
        );
        assert_eq!(
            to_timedelta(
                Some(unit(Day)),
                TimeObject::NumpyInteger(Some(3)),
                Casting::No
            ),
            Ok((unit(Day), 3))
        );
    }

    #[test]
    fn strings_to_timedeltas_saturate() {
        assert_eq!(parse_timedelta_string(b""), Some(NAT));
        assert_eq!(parse_timedelta_string(b"naT"), Some(NAT));
        assert_eq!(
            parse_timedelta_string(b"99999999999999999999"),
            Some(i64::MAX)
        );
        assert_eq!(parse_timedelta_string(b"-99999999999999999999"), Some(NAT));
        assert_eq!(parse_timedelta_string(b"5\x005"), None);
        assert_eq!(parse_timedelta_string(b" "), None);
        assert_eq!(parse_timedelta_string(b"1.5"), None);
    }

    #[test]
    fn metadata_discovery() {
        let mut env = FixedEnvironment::default();
        let mut found = DatetimeMetaData::GENERIC;
        for (input, expected) in [
            (TimeObject::Text(b"2000"), unit(Year)),
            (TimeObject::Text(b"garbage"), unit(Year)),
            (TimeObject::PyDate(DatetimeStruct::EPOCH), unit(Day)),
            (TimeObject::Integer(Some(4)), unit(Day)),
            (
                TimeObject::Datetime64 {
                    meta: DatetimeMetaData::new(Minute, 90),
                    value: 0,
                },
                DatetimeMetaData::new(Minute, 90),
            ),
            (
                TimeObject::PyDatetime(DatetimeStruct::EPOCH),
                unit(Microsecond),
            ),
        ] {
            found = find_object_datetime64_meta(&found, &input, &mut env).unwrap();
            assert_eq!(found, expected, "{input:?}");
        }
        let scalar = TimeObject::Timedelta64 {
            meta: unit(Year),
            value: 0,
        };
        assert!(find_object_timedelta64_meta(&unit(Day), &scalar).is_err());
        let delta = TimeObject::PyTimedelta {
            days: 0,
            seconds: 0,
            microseconds: 0,
        };
        assert_eq!(
            find_object_timedelta64_meta(&unit(Year), &delta),
            Ok(unit(Microsecond))
        );
        assert_eq!(
            find_object_timedelta64_meta(&unit(Year), &TimeObject::Text(b"5")),
            Ok(unit(Year))
        );
    }

    #[test]
    fn datetimes_to_objects() {
        let convert = |base, dt| convert_datetime_to_pyobject(&unit(base), dt).unwrap();
        assert_eq!(convert(Day, NAT), PyDatetimeValue::None);
        assert_eq!(convert(Generic, 5), PyDatetimeValue::None);
        assert_eq!(convert(Nanosecond, 5), PyDatetimeValue::Int(5));
        assert_eq!(convert(Year, 8030), PyDatetimeValue::Int(8030));
        assert_eq!(
            convert(Year, 8029),
            PyDatetimeValue::Date {
                year: 9999,
                month: 1,
                day: 1
            }
        );
        assert_eq!(
            convert(Hour, -1),
            PyDatetimeValue::Datetime {
                year: 1969,
                month: 12,
                day: 31,
                hour: 23,
                minute: 0,
                second: 0,
                microsecond: 0
            }
        );
    }

    #[test]
    fn timedeltas_to_objects() {
        let convert = |base, td| convert_timedelta_to_pyobject(&unit(base), td).unwrap();
        assert_eq!(convert(Year, NAT), PyTimedeltaValue::None);
        for base in [Year, Month, Nanosecond, Generic] {
            assert_eq!(convert(base, 5), PyTimedeltaValue::Int(5));
        }
        assert_eq!(
            convert(Day, 999_999_999),
            PyTimedeltaValue::Timedelta {
                days: 999_999_999,
                seconds: 0,
                microseconds: 0
            }
        );
        assert_eq!(
            convert(Day, 1_000_000_000),
            PyTimedeltaValue::Int(1_000_000_000)
        );
        assert_eq!(
            convert(Microsecond, -1),
            PyTimedeltaValue::Timedelta {
                days: -1,
                seconds: 86_399,
                microseconds: 999_999
            }
        );
    }

    #[test]
    fn hash_keys() {
        assert_eq!(
            datetime_hash_key(&unit(Day), 0),
            datetime_hash_key(&unit(Nanosecond), 0)
        );
        assert!(matches!(
            datetime_hash_key(&unit(Nanosecond), 1),
            Ok(HashKey::DatetimeBytes(_))
        ));
        assert_eq!(datetime_hash_key(&unit(Generic), 7), Ok(HashKey::Int(7)));
        assert_eq!(datetime_hash_key(&unit(Day), NAT), Ok(HashKey::Identity));
        assert_eq!(timedelta_hash_key(&unit(Year), 2), Ok(HashKey::Int(24)));
        assert_eq!(timedelta_hash_key(&unit(Month), 24), Ok(HashKey::Int(24)));
        assert_eq!(
            timedelta_hash_key(&unit(Day), 7),
            timedelta_hash_key(&unit(Week), 1)
        );
        assert_eq!(
            timedelta_hash_key(&unit(Generic), 1)
                .unwrap_err()
                .to_string(),
            "Can't hash generic timedelta64"
        );
    }

    #[test]
    fn representations() {
        let repr =
            |base, num, dt| datetime64_repr(&DatetimeMetaData::new(base, num), dt, "np").unwrap();
        assert_eq!(repr(Day, 1, 0), "np.datetime64('1970-01-01')");
        assert_eq!(repr(Hour, 1, 0), "np.datetime64('1970-01-01T00','h')");
        assert_eq!(repr(Week, 1, 1), "np.datetime64('1970-01-08')");
        assert_eq!(
            repr(Second, 25, 1),
            "np.datetime64('1970-01-01T00:00:25','25s')"
        );
        assert_eq!(repr(Generic, 1, NAT), "np.datetime64('NaT','generic')");
        assert_eq!(repr(Second, 25, NAT), "np.datetime64('NaT','25s')");
        assert!(datetime64_repr(&DatetimeMetaData::GENERIC, 1, "np").is_err());

        let repr = |base, num, td| timedelta64_repr(&DatetimeMetaData::new(base, num), td, "numpy");
        assert_eq!(repr(Second, 1, -5), "numpy.timedelta64(-5,'s')");
        assert_eq!(repr(Second, 25, 5), "numpy.timedelta64(5,'25s')");
        assert_eq!(repr(Generic, 1, 5), "numpy.timedelta64(5)");
        assert_eq!(repr(Day, 1, NAT), "numpy.timedelta64('NaT','D')");
    }

    #[test]
    fn timedelta_strings() {
        let text = |base, num, td| timedelta64_to_string(&DatetimeMetaData::new(base, num), td);
        assert_eq!(text(Second, 25, 3), "75 seconds");
        assert_eq!(text(Day, 1, NAT), "NaT");
        assert_eq!(
            text(Generic, 1, i64::MIN + 1),
            "-9223372036854775807 generic time units"
        );
        // The longest possible string.
        assert_eq!(
            text(Generic, 2, 1 << 62),
            "-9223372036854775808 generic time units"
        );
    }
}
