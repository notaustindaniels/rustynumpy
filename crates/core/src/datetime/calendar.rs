//! Units, metadata and calendar arithmetic (`multiarray/datetime.c`, `_datetime.h`).
//!
//! Values are 64-bit counts of a unit since 1970-01-01T00:00; [`NAT`] marks missing ones.
//! [`DateTimeFields`] is the exploded view of one datetime. Where NumPy lets a signed
//! integer overflow, the functions here wrap.

mod meta;
pub(crate) mod text;

pub use meta::*;

use crate::args::Casting;
use crate::bail;
use crate::dtype::{DateTimeMeta, DateTimeUnit};
use crate::error::Result;

use DateTimeUnit as Unit;

/// "Not a time", the missing value of `datetime64` and `timedelta64`.
pub const NAT: i64 = i64::MIN;

const DAYS_PER_MONTH: [[i32; 12]; 2] = [
    [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
    [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
];

const DAYS_PER_400_YEARS: i64 = 400 * 365 + 97;

/// Is `year` a leap year of the proleptic Gregorian calendar?
pub fn is_leapyear(year: i64) -> bool {
    year & 3 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Length of a month. Panics unless `month` is in `1..=12`.
pub fn days_in_month(year: i64, month: i32) -> i32 {
    DAYS_PER_MONTH[usize::from(is_leapyear(year))][month as usize - 1]
}

/// Days from 1970-01-01 to the given date.
#[inline]
pub fn days_from_civil(year: i64, month: i32, day: i32) -> i64 {
    // Counting years from March puts the leap day last (Hinnant's days_from_civil).
    let y = year.wrapping_sub(i64::from(month <= 2));
    // Not `div_euclid`: for the 400 smallest years the subtraction wraps, as in NumPy.
    let era = (if y >= 0 { y } else { y.wrapping_sub(399) }) / 400;
    let year_of_era = y.wrapping_sub(era.wrapping_mul(400)) as u32;
    let month_index = if month > 2 { month.wrapping_sub(3) } else { month.wrapping_add(9) } as u32;
    let day_of_year = (month_index.wrapping_mul(153).wrapping_add(2) / 5)
        .wrapping_add(day as u32)
        .wrapping_sub(1);
    let day_of_era =
        (year_of_era * 365 + year_of_era / 4 - year_of_era / 100).wrapping_add(day_of_year);
    era.wrapping_mul(DAYS_PER_400_YEARS).wrapping_add(i64::from(day_of_era)).wrapping_sub(719_468)
}

/// The date `(year, month, day)` that lies `days` days after 1970-01-01.
#[inline]
pub fn civil_from_days(days: i64) -> (i64, i32, i32) {
    if !(-12_699_422..=1_061_042_401).contains(&days) {
        return civil_from_distant_days(days);
    }
    // Neri and Schneider, "Euclidean Affine Functions and their Application to Calendar
    // Algorithms"; valid for the years -32800 to 2906945.
    const K: u32 = 12_699_422;
    const L: u32 = 32_800;
    let n1 = 4 * (days as i32 as u32).wrapping_add(K) + 3;
    let century = n1 / 146_097;
    let n2 = 4 * (n1 % 146_097 / 4) + 3;
    let p2 = 2_939_745 * u64::from(n2);
    let year_of_century = (p2 >> 32) as u32;
    let day_of_year = p2 as u32 / 2_939_745 / 4;
    let n3 = 2141 * day_of_year + 197_913;
    let month = (n3 >> 16) as i32;
    let day = (n3 & 0xffff) / 2141;
    // From years that start in March to years that start in January.
    let next_year = day_of_year >= 306;
    let year = (100 * century + year_of_century).wrapping_sub(L) as i32 + i32::from(next_year);
    (i64::from(year), if next_year { month - 12 } else { month }, day as i32 + 1)
}

#[cold]
fn civil_from_distant_days(days: i64) -> (i64, i32, i32) {
    // The calendar repeats every 400 years.
    let (year, month, day) = civil_from_days(days.rem_euclid(DAYS_PER_400_YEARS));
    (year + 400 * days.div_euclid(DAYS_PER_400_YEARS), month, day)
}

/// Month (1 to 12) of a `datetime64[D]` value.
pub fn days_to_month_number(days: i64) -> i32 {
    civil_from_days(days).1
}

/// Division by a positive number, rounded down. Wraps next to `i64::MIN`, as in NumPy.
#[inline]
fn floor_div(value: i64, divisor: i64) -> i64 {
    if value >= 0 { value / divisor } else { value.wrapping_sub(divisor - 1) / divisor }
}

/// Split a fraction of a second, given in `unit`, into micro-, pico- and attoseconds.
#[inline]
fn subsecond(value: i64, unit: DateTimeUnit) -> (i32, i32, i32) {
    let (us, ps, atto) = match unit {
        Unit::Ms => (value * 1000, 0, 0),
        Unit::Us => (value, 0, 0),
        Unit::Ns => (value / 1000, value % 1000 * 1000, 0),
        Unit::Ps => (value / 1_000_000, value % 1_000_000, 0),
        Unit::Fs => (value / 10i64.pow(9), value / 1000 % 1_000_000, value % 1000 * 1000),
        Unit::As => (value / 10i64.pow(12), value / 1_000_000 % 1_000_000, value % 1_000_000),
        _ => (0, 0, 0),
    };
    (us as i32, ps as i32, atto as i32)
}

/// Exploded view of a datetime, laid out like `npy_datetimestruct`. Not-a-time is stored
/// as `year == NAT`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DateTimeFields {
    /// Astronomical year: 0 is 1 BC. [`NAT`] marks not-a-time.
    pub year: i64,
    /// 1 to 12.
    pub month: i32,
    /// 1 to 31.
    pub day: i32,
    /// 0 to 23.
    pub hour: i32,
    /// 0 to 59.
    pub min: i32,
    /// 0 to 59.
    pub sec: i32,
    /// Microseconds, below one million.
    pub us: i32,
    /// Picoseconds, below one million.
    pub ps: i32,
    /// Attoseconds, below one million.
    pub as_: i32,
}

impl Default for DateTimeFields {
    fn default() -> Self {
        DateTimeFields::EPOCH
    }
}

impl DateTimeFields {
    /// 1970-01-01T00:00.
    pub const EPOCH: DateTimeFields = DateTimeFields::date(1970, 1, 1);
    /// Not-a-time.
    pub const NAT: DateTimeFields = DateTimeFields::date(NAT, 1, 1);

    /// Midnight of a date, unchecked.
    pub const fn date(year: i64, month: i32, day: i32) -> DateTimeFields {
        DateTimeFields { year, month, day, hour: 0, min: 0, sec: 0, us: 0, ps: 0, as_: 0 }
    }

    /// A checked date, as NumPy converts objects like `datetime.date`.
    pub fn from_date(year: i64, month: i32, day: i32) -> Result<DateTimeFields> {
        if !(1..=12).contains(&month) || !(1..=days_in_month(year, month)).contains(&day) {
            bail!(Value, "Invalid date ({year},{month},{day}) when converting to NumPy datetime");
        }
        Ok(DateTimeFields::date(year, month, day))
    }

    /// A checked date and time, as NumPy converts objects like `datetime.datetime`. Apply
    /// a UTC offset afterwards with [`add_minutes`](Self::add_minutes).
    pub fn from_datetime(
        year: i64,
        month: i32,
        day: i32,
        hour: i32,
        min: i32,
        sec: i32,
        us: i32,
    ) -> Result<DateTimeFields> {
        let date = DateTimeFields::from_date(year, month, day)?;
        if !(0..24).contains(&hour)
            || !(0..60).contains(&min)
            || !(0..60).contains(&sec)
            || !(0..1_000_000).contains(&us)
        {
            bail!(
                Value,
                "Invalid time ({hour},{min},{sec},{us}) when converting to NumPy datetime"
            );
        }
        Ok(DateTimeFields { hour, min, sec, us, ..date })
    }

    /// Is this not-a-time?
    pub fn is_nat(&self) -> bool {
        self.year == NAT
    }

    /// Days since 1970-01-01.
    pub fn days(&self) -> i64 {
        days_from_civil(self.year, self.month, self.day)
    }

    /// Minutes since 1970-01-01T00:00, ignoring the seconds.
    pub fn minutes(&self) -> i64 {
        self.days()
            .wrapping_mul(24 * 60)
            .wrapping_add(i64::from(self.hour.wrapping_mul(60)))
            .wrapping_add(i64::from(self.min))
    }

    /// Move by some seconds. The date must be valid.
    pub fn add_seconds(&mut self, seconds: i32) {
        let sec = self.sec.wrapping_add(seconds);
        self.sec = sec.rem_euclid(60);
        self.add_minutes(sec.div_euclid(60));
    }

    /// Move by some minutes. The date must be valid. Only moves by up to a month give
    /// valid dates, which is enough for the time zone offsets this is made for.
    pub fn add_minutes(&mut self, minutes: i32) {
        let min = self.min.wrapping_add(minutes);
        self.min = min.rem_euclid(60);
        let hour = self.hour.wrapping_add(min.div_euclid(60));
        self.hour = hour.rem_euclid(24);
        self.day = self.day.wrapping_add(hour.div_euclid(24));

        if self.day < 1 {
            self.month -= 1;
            if self.month < 1 {
                self.year = self.year.wrapping_sub(1);
                self.month = 12;
            }
            self.day += days_in_month(self.year, self.month);
        } else if self.day > 28 {
            let length = days_in_month(self.year, self.month);
            if self.day > length {
                self.day -= length;
                self.month += 1;
                if self.month > 12 {
                    self.year = self.year.wrapping_add(1);
                    self.month = 1;
                }
            }
        }
    }

    /// Explode a `datetime64` value (`NpyDatetime_ConvertDatetime64ToDatetimeStruct`).
    ///
    /// Fails with `ValueError` for values with generic units and with `OverflowError` when the
    /// multiplier of the metadata pushes the value out of range.
    pub fn from_value(value: i64, meta: DateTimeMeta) -> Result<DateTimeFields> {
        if value == NAT {
            return Ok(DateTimeFields::NAT);
        }
        if meta.base == Unit::Generic {
            bail!(Value, "Cannot convert a NumPy datetime value other than NaT with generic units");
        }
        let dt = if meta.num > 1 {
            Scale::new(i64::from(meta.num), 1).apply(value, "datetime64")?
        } else {
            value.wrapping_mul(i64::from(meta.num))
        };
        /// Days, seconds of the day and the rest below a second.
        #[inline]
        fn split<const PER_SEC: i64>(dt: i64) -> (i64, i64, i64) {
            let per_day = PER_SEC * 86400;
            let rest = dt.rem_euclid(per_day);
            (dt.div_euclid(per_day), rest / PER_SEC, rest % PER_SEC)
        }
        /// The same for units so short that a day of them does not fit in 64 bits.
        fn split_short(dt: i64, per_sec: i64) -> (i64, i64, i64) {
            let sec = dt.div_euclid(per_sec);
            (sec.div_euclid(86400), sec.rem_euclid(86400), dt.rem_euclid(per_sec))
        }
        let (days, seconds, rest) = match meta.base {
            Unit::Y => return Ok(DateTimeFields::date(dt.wrapping_add(1970), 1, 1)),
            Unit::M => {
                let (year, month) = (1970 + dt.div_euclid(12), dt.rem_euclid(12) as i32 + 1);
                return Ok(DateTimeFields::date(year, month, 1));
            }
            Unit::W => (dt.wrapping_mul(7), 0, 0),
            Unit::D => (dt, 0, 0),
            Unit::H => (dt.div_euclid(24), dt.rem_euclid(24) * 3600, 0),
            Unit::Min => (dt.div_euclid(24 * 60), dt.rem_euclid(24 * 60) * 60, 0),
            Unit::S => split::<1>(dt),
            Unit::Ms => split::<1_000>(dt),
            Unit::Us => split::<1_000_000>(dt),
            Unit::Ns => split::<1_000_000_000>(dt),
            Unit::Ps => split::<1_000_000_000_000>(dt),
            Unit::Fs => split_short(dt, 10i64.pow(15)),
            Unit::As => split_short(dt, 10i64.pow(18)),
            Unit::Generic => unreachable!("handled above"),
        };
        let (year, month, day) = civil_from_days(days);
        let seconds = seconds as i32;
        let (us, ps, as_) = subsecond(rest, meta.base);
        let (hour, min, sec) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
        Ok(DateTimeFields { year, month, day, hour, min, sec, us, ps, as_ })
    }

    /// The `datetime64` value with the given metadata, rounded down
    /// (`NpyDatetime_ConvertDatetimeStructToDatetime64`).
    ///
    /// Generic units can only hold not-a-time and raise `ValueError` otherwise. Dates out
    /// of range silently wrap, as in NumPy.
    pub fn to_value(&self, meta: DateTimeMeta) -> Result<i64> {
        if self.is_nat() {
            return Ok(NAT);
        }
        let per_sec = |ticks: i64, below: i64| {
            let sec = self.minutes().wrapping_mul(60).wrapping_add(i64::from(self.sec));
            sec.wrapping_mul(ticks).wrapping_add(below)
        };
        let (us, ps, atto) = (i64::from(self.us), i64::from(self.ps), i64::from(self.as_));
        let value = match meta.base {
            Unit::Generic => {
                bail!(Value, "Cannot create a NumPy datetime other than NaT with generic units")
            }
            Unit::Y => self.year.wrapping_sub(1970),
            Unit::M => self
                .year
                .wrapping_sub(1970)
                .wrapping_mul(12)
                .wrapping_add(i64::from(self.month) - 1),
            Unit::W => floor_div(self.days(), 7),
            Unit::D => self.days(),
            Unit::H => self.days().wrapping_mul(24).wrapping_add(i64::from(self.hour)),
            Unit::Min => self.minutes(),
            Unit::S => per_sec(1, 0),
            Unit::Ms => per_sec(1_000, us / 1000),
            Unit::Us => per_sec(1_000_000, us),
            Unit::Ns => per_sec(1_000_000_000, us * 1000 + ps / 1000),
            Unit::Ps => per_sec(1_000_000_000_000, us * 1_000_000 + ps),
            Unit::Fs => per_sec(10i64.pow(15), (us * 1_000_000 + ps) * 1000 + atto / 1000),
            Unit::As => per_sec(
                10i64.pow(18),
                (us * 1_000_000 + ps).wrapping_mul(1_000_000).wrapping_add(atto),
            ),
        };
        Ok(if meta.num > 1 { floor_div(value, i64::from(meta.num)) } else { value })
    }
}

/// Exploded view of a timedelta, laid out like `npy_timedeltastruct`. A negative value has
/// a negative `day`, or `sec` for the units `fs` and `as`, and positive parts below it.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TimeDeltaFields {
    /// Whole days, rounded down.
    pub day: i64,
    /// Seconds within the day.
    pub sec: i32,
    /// Microseconds, below one million.
    pub us: i32,
    /// Picoseconds, below one million.
    pub ps: i32,
    /// Attoseconds, below one million.
    pub as_: i32,
}

impl TimeDeltaFields {
    /// Explode a `timedelta64` value other than not-a-time. Years, months and generic units
    /// have no fixed length and raise `RuntimeError`. The seconds of `[fs]` and `[as]` values may
    /// be negative.
    pub fn from_value(value: i64, meta: DateTimeMeta) -> Result<TimeDeltaFields> {
        let td = value.wrapping_mul(i64::from(meta.num));
        let (day, sec, rest) = match meta.base {
            Unit::W => (td.wrapping_mul(7), 0, 0),
            Unit::D => (td, 0, 0),
            Unit::H => (td.div_euclid(24), td.rem_euclid(24) * 3600, 0),
            Unit::Min => (td.div_euclid(24 * 60), td.rem_euclid(24 * 60) * 60, 0),
            Unit::S | Unit::Ms | Unit::Us | Unit::Ns | Unit::Ps => {
                let per_sec = 1000i64.pow(meta.base as u32 - Unit::S as u32);
                let rest = td.rem_euclid(per_sec * 86400);
                (td.div_euclid(per_sec * 86400), rest / per_sec, rest % per_sec)
            }
            Unit::Fs | Unit::As => {
                let per_sec = 1000i64.pow(meta.base as u32 - Unit::S as u32);
                (0, td.div_euclid(per_sec), td.rem_euclid(per_sec))
            }
            Unit::Y | Unit::M | Unit::Generic => {
                bail!(Runtime, "NumPy timedelta metadata is corrupted with invalid base unit")
            }
        };
        let (us, ps, as_) = subsecond(rest, meta.base);
        Ok(TimeDeltaFields { day, sec: sec as i32, us, ps, as_ })
    }
}

/// A conversion factor with its overflow limits (`_datetime_scale_with_overflow_check`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Scale {
    num: i64,
    denom: i64,
    max: i64,
    min: i64,
}

impl Scale {
    /// Both numbers must not be zero.
    #[inline]
    fn new(num: i64, denom: i64) -> Scale {
        Scale {
            num,
            denom,
            max: i64::MAX.wrapping_div(num),
            // A valid result can never look like not-a-time.
            min: i64::MAX.wrapping_sub(denom).wrapping_add(1).wrapping_div(num).wrapping_neg(),
        }
    }

    /// `value * num / denom` rounded down. Not-a-time stays what it is.
    #[inline]
    fn apply(&self, value: i64, type_name: &str) -> Result<i64> {
        if value == NAT {
            return Ok(NAT);
        }
        if value > self.max || value < self.min {
            bail!(Overflow, "Overflow when converting between {type_name} units");
        }
        let product = value.wrapping_mul(self.num);
        Ok(match value {
            _ if self.denom == 1 => product,
            0.. => product.wrapping_div(self.denom),
            _ => product.wrapping_sub(self.denom.wrapping_sub(1)).wrapping_div(self.denom),
        })
    }
}

/// Conversion of whole arrays between datetime dtypes or between timedelta dtypes
/// (`get_nbo_cast_datetime_transfer_function`). Prepare it once, then [`apply`](Self::apply) it
/// to each value.
///
/// This is what `astype` uses. Scalars go through [`cast_datetime_to_datetime`] and
/// [`cast_timedelta_to_timedelta`], which detect overflow differently.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TimeCast(CastKind);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CastKind {
    Copy,
    Scale(Scale),
    /// Datetimes with years or months, whose length varies.
    Calendar(DateTimeMeta, DateTimeMeta),
}

impl TimeCast {
    /// Fails like [`conversion_factor`].
    pub fn new(src: DateTimeMeta, dst: DateTimeMeta, is_timedelta: bool) -> Result<TimeCast> {
        if src == dst {
            return Ok(TimeCast(CastKind::Copy));
        }
        let (num, denom) = conversion_factor(src, dst)?;
        let nonlinear = |m: DateTimeMeta| matches!(m.base, Unit::Y | Unit::M);
        Ok(TimeCast(if !is_timedelta && (nonlinear(src) || nonlinear(dst)) {
            CastKind::Calendar(src, dst)
        } else {
            CastKind::Scale(Scale::new(num, denom))
        }))
    }

    /// Is the conversion a plain copy of the bytes?
    pub fn is_copy(&self) -> bool {
        self.0 == CastKind::Copy
    }

    /// Convert one value, rounding down.
    #[inline]
    pub fn apply(&self, value: i64) -> Result<i64> {
        match &self.0 {
            CastKind::Copy => Ok(value),
            // NumPy says "datetime64" for timedeltas as well.
            CastKind::Scale(scale) => scale.apply(value, "datetime64"),
            CastKind::Calendar(src, dst) => through_fields(value, *src, *dst),
        }
    }
}

#[inline]
fn through_fields(value: i64, src: DateTimeMeta, dst: DateTimeMeta) -> Result<i64> {
    if src.base == Unit::D && src.num == 1 && value != NAT {
        // The usual case: only year and month matter, or everything is zero but the date.
        let (year, month, day) = civil_from_days(value);
        return DateTimeFields::date(year, month, day).to_value(dst);
    }
    match DateTimeFields::from_value(value, src) {
        // Borrowed, because copying a struct that has just been written is slow.
        Ok(ref fields) => fields.to_value(dst),
        Err(e) => Err(e),
    }
}

/// Convert one `datetime64` scalar to other units through the calendar. Values that do not
/// fit wrap silently, unlike with [`TimeCast`].
pub fn cast_datetime_to_datetime(src: DateTimeMeta, dst: DateTimeMeta, value: i64) -> Result<i64> {
    if src == dst {
        return Ok(value);
    }
    through_fields(value, src, dst)
}

/// Convert one `timedelta64` scalar to other units, using average years and months.
pub fn cast_timedelta_to_timedelta(
    src: DateTimeMeta,
    dst: DateTimeMeta,
    value: i64,
) -> Result<i64> {
    if src == dst || value == NAT {
        return Ok(value);
    }
    let (num, denom) = conversion_factor(src, dst)?;
    Scale::new(num, denom).apply(value, "timedelta64")
}

/// Python-level value of a datetime (`convert_datetime_to_pyobject`): what `.item()`
/// returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DateTimeItem {
    /// Not-a-time or generic units.
    None,
    /// The raw number, for units below microseconds and years Python cannot represent.
    Int(i64),
    /// A `datetime.date`, for days and longer units.
    Date(DateTimeFields),
    /// A `datetime.datetime`.
    DateTime(DateTimeFields),
}

/// See [`DateTimeItem`].
pub fn datetime_item(value: i64, meta: DateTimeMeta) -> Result<DateTimeItem> {
    if value == NAT || meta.base == Unit::Generic {
        return Ok(DateTimeItem::None);
    }
    if meta.base > Unit::Us {
        return Ok(DateTimeItem::Int(value));
    }
    let fields = DateTimeFields::from_value(value, meta)?;
    Ok(match fields.year {
        1..=9999 if meta.base > Unit::D => DateTimeItem::DateTime(fields),
        1..=9999 => DateTimeItem::Date(fields),
        _ => DateTimeItem::Int(value),
    })
}

/// Python-level value of a timedelta (`convert_timedelta_to_pyobject`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimeDeltaItem {
    /// Not-a-time.
    None,
    /// The raw number, for years, months, generic units, units below microseconds and
    /// durations beyond `datetime.timedelta`.
    Int(i64),
    /// A `datetime.timedelta` of `day`, `sec` and `us`.
    Delta(TimeDeltaFields),
}

/// See [`TimeDeltaItem`].
pub fn timedelta_item(value: i64, meta: DateTimeMeta) -> Result<TimeDeltaItem> {
    if value == NAT {
        return Ok(TimeDeltaItem::None);
    }
    if meta.base > Unit::Us || meta.base <= Unit::M {
        return Ok(TimeDeltaItem::Int(value));
    }
    let fields = TimeDeltaFields::from_value(value, meta)?;
    Ok(match fields.day {
        -999_999_999..=999_999_999 => TimeDeltaItem::Delta(fields),
        _ => TimeDeltaItem::Int(value),
    })
}

/// Convert the parts of a `datetime.timedelta`. Without `meta` the result has microseconds.
/// Otherwise the longest unit that holds the value exactly decides whether `casting` allows
/// the conversion.
pub fn timedelta_from_parts(
    days: i64,
    seconds: i32,
    microseconds: i32,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    const SEC: i64 = 1_000_000;
    let value = days
        .wrapping_mul(86400 * SEC)
        .wrapping_add(i64::from(seconds) * SEC)
        .wrapping_add(i64::from(microseconds));
    let us = DateTimeMeta::new(Unit::Us, 1);
    let Some(meta) = meta else {
        return Ok((value, us));
    };
    let exact = [
        (1000, Unit::Us),
        (SEC, Unit::Ms),
        (60 * SEC, Unit::S),
        (3600 * SEC, Unit::Min),
        (86400 * SEC, Unit::H),
        (7 * 86400 * SEC, Unit::D),
    ]
    .into_iter()
    .find(|(next, _)| value % next != 0)
    .map_or(Unit::W, |(_, unit)| unit);
    let exact = DateTimeMeta::new(exact, 1);
    check_timedelta64_metadata_cast("datetime.timedelta object", exact, meta, casting)?;
    Ok((cast_timedelta_to_timedelta(us, meta, value)?, meta))
}

/// Length of `arange(start, stop, step)` for values of one unit (`datetime_arange`).
pub fn datetime_arange_length(start: i64, stop: i64, step: i64) -> Result<usize> {
    if start == NAT || stop == NAT || step == NAT {
        bail!(Value, "arange: cannot use NaT (not-a-time) datetime values");
    }
    let span = stop.wrapping_sub(start);
    let length = match step {
        0 => bail!(Value, "arange: step cannot be zero"),
        1.. if stop > start => span.wrapping_add(step - 1) / step,
        ..=-1 if stop < start => span.wrapping_add(step + 1).wrapping_div(step),
        _ => 0,
    };
    // NumPy passes a wrapped length on, and creating the array then fails this way.
    usize::try_from(length).map_err(|_| crate::err!(Value, "negative dimensions are not allowed"))
}
