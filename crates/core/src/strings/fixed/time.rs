//! `item()` of `datetime64` and `timedelta64` scalars (`datetime.c`), as far as strings are made of
//! it.

use crate::array::NdArray;
use crate::dtype::{DType, DateTimeMeta, DateTimeUnit};
use crate::error::Result;
use crate::printing::scalar_str;
use crate::scalar::Scalar;

/// `value.item()` of a time.
pub(crate) enum TimeItem {
    Int(i64),
    /// Name of the class in the module `datetime`.
    Object(&'static str),
}

/// What Python object a `datetime64` or a `timedelta64` corresponds to: numbers for units
/// that Python's classes do not have. `None` for NaT, dates without a unit and other scalars.
pub(crate) fn time_item(value: &Scalar) -> Option<TimeItem> {
    use DateTimeUnit::*;
    match *value {
        Scalar::DateTime(v, meta) if v != i64::MIN && meta.base != Generic => {
            Some(match meta.base {
                Ns | Ps | Fs | As => TimeItem::Int(v),
                _ if !within_python_years(v, meta) => TimeItem::Int(v),
                Y | M | W | D => TimeItem::Object("datetime.date"),
                _ => TimeItem::Object("datetime.datetime"),
            })
        }
        Scalar::TimeDelta(v, meta) if v != i64::MIN => {
            let microseconds = microseconds(meta.base);
            if microseconds == 0 {
                return Some(TimeItem::Int(v));
            }
            let days = (v as i128 * meta.num as i128 * microseconds).div_euclid(86_400_000_000);
            let fits = (-999_999_999..=999_999_999).contains(&days);
            Some(if fits { TimeItem::Object("datetime.timedelta") } else { TimeItem::Int(v) })
        }
        _ => None,
    }
}

/// Is the year of this time between 1 and 9999?
fn within_python_years(v: i64, meta: DateTimeMeta) -> bool {
    use DateTimeUnit::*;
    let v = v as i128 * meta.num as i128;
    // First day of year 1 and first day after 9999, counted from 1970.
    const FIRST: i128 = -719_162;
    const END: i128 = 2_932_897;
    let per_day = match meta.base {
        Y => return (1 - 1970..10_000 - 1970).contains(&v),
        M => return (12 * (1 - 1970)..12 * (10_000 - 1970)).contains(&v),
        W => return (FIRST..END).contains(&(7 * v)),
        D => 1,
        H => 24,
        Min => 1_440,
        S => 86_400,
        Ms => 86_400_000,
        _ => 86_400_000_000,
    };
    (FIRST * per_day..END * per_day).contains(&v)
}

/// `str(value.item())` of a time.
pub(crate) fn time_text(value: &Scalar) -> Result<String> {
    let name = match time_item(value) {
        None => return Ok("None".to_owned()),
        Some(TimeItem::Int(v)) => return Ok(v.to_string()),
        Some(TimeItem::Object(name)) => name,
    };
    if let Scalar::TimeDelta(v, meta) = value {
        return Ok(timedelta_text(*v as i128 * meta.num as i128 * microseconds(meta.base)));
    }
    let unit = if name == "datetime.date" { DateTimeUnit::D } else { DateTimeUnit::Us };
    let time = NdArray::from_scalar(value).astype(DType::datetime(DateTimeMeta::new(unit, 1)))?;
    let text = scalar_str(&time.to_scalar()?)?.replace('T', " ");
    // Python shows either all six digits or none.
    Ok(text.strip_suffix(".000000").map(str::to_owned).unwrap_or(text))
}

/// `str(datetime.timedelta(microseconds=n))`
fn timedelta_text(n: i128) -> String {
    let (days, rest) = (n.div_euclid(86_400_000_000), n.rem_euclid(86_400_000_000));
    let (seconds, micros) = (rest / 1_000_000, rest % 1_000_000);
    let mut text = match days {
        0 => String::new(),
        1 | -1 => format!("{days} day, "),
        _ => format!("{days} days, "),
    };
    text += &format!("{}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
    if micros != 0 {
        text += &format!(".{micros:06}");
    }
    text
}

/// Length of a unit that `datetime.timedelta` can express, or zero.
fn microseconds(unit: DateTimeUnit) -> i128 {
    match unit {
        DateTimeUnit::W => 7 * 86_400_000_000,
        DateTimeUnit::D => 86_400_000_000,
        DateTimeUnit::H => 3_600_000_000,
        DateTimeUnit::Min => 60_000_000,
        DateTimeUnit::S => 1_000_000,
        DateTimeUnit::Ms => 1_000,
        DateTimeUnit::Us => 1,
        _ => 0,
    }
}
