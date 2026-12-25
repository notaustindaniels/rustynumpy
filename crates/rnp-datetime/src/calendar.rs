//! The proleptic Gregorian calendar and the conversions between ticks and fields.
//!
//! Ported from `_core/src/multiarray/datetime.c` (`get_datetimestruct_days`,
//! `set_datetimestruct_days`, `NpyDatetime_ConvertDatetime64ToDatetimeStruct`,
//! `NpyDatetime_ConvertDatetimeStructToDatetime64`,
//! `convert_timedelta_to_timedeltastruct`, `add_minutes_to_datetimestruct`,
//! `cast_datetime_to_datetime`, `cast_timedelta_to_timedelta`) and
//! `_core/src/multiarray/_datetime.h` (`_datetime_scale_with_overflow_check`).
//!
//! NumPy lets most of this arithmetic overflow silently. The C code then has
//! undefined behaviour that every supported compiler turns into two's complement
//! wrapping, which is spelled out as `wrapping_*` here. The only checked step is the
//! scaling by a metadata multiplier.

use crate::NAT;
use crate::divide::Divisor;
use crate::error::{DatetimeError, Result, TimeKind};
use crate::meta::{DatetimeMetaData, get_datetime_conversion_factor};
use crate::unit::DatetimeUnit;

/// `npy_datetimestruct`: a point in time split into fields.
///
/// NaT is represented by `year == NAT`, whatever the other fields say. The layout
/// matches the C struct (40 bytes without padding).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DatetimeStruct {
    /// Astronomical year: year 0 is 1 BC.
    pub year: i64,
    /// Month, 1 to 12.
    pub month: i32,
    /// Day of the month, starting at 1.
    pub day: i32,
    /// Hour, 0 to 23.
    pub hour: i32,
    /// Minute, 0 to 59.
    pub min: i32,
    /// Second, 0 to 59.
    pub sec: i32,
    /// Microsecond, 0 to 999999.
    pub us: i32,
    /// Picosecond, 0 to 999999.
    pub ps: i32,
    /// Attosecond, 0 to 999999. (`as` is a keyword in Rust.)
    pub as_: i32,
}

impl DatetimeStruct {
    /// Midnight at the start of 1970, the value zero of every unit.
    pub const EPOCH: DatetimeStruct = DatetimeStruct::from_date(1970, 1, 1);

    /// Not a time.
    pub const NAT: DatetimeStruct = DatetimeStruct::from_date(NAT, 1, 1);

    /// Midnight at the start of a day.
    #[inline]
    pub const fn from_date(year: i64, month: i32, day: i32) -> DatetimeStruct {
        DatetimeStruct {
            year,
            month,
            day,
            hour: 0,
            min: 0,
            sec: 0,
            us: 0,
            ps: 0,
            as_: 0,
        }
    }

    /// Whether this is NaT.
    #[inline]
    pub const fn is_nat(&self) -> bool {
        self.year == NAT
    }

    /// The bytes of the C struct in native byte order, which NumPy hashes when a
    /// value has no Python equivalent.
    pub fn to_ne_bytes(&self) -> [u8; 40] {
        let mut out = [0; 40];
        out[..8].copy_from_slice(&self.year.to_ne_bytes());
        let fields = [
            self.month, self.day, self.hour, self.min, self.sec, self.us, self.ps, self.as_,
        ];
        for (chunk, field) in out[8..].as_chunks_mut::<4>().0.iter_mut().zip(fields) {
            chunk.copy_from_slice(&field.to_ne_bytes());
        }
        out
    }
}

/// `npy_timedeltastruct`: a time span split into fields. All fields but `day` are
/// non-negative. The layout matches the C struct (24 bytes without padding).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TimedeltaStruct {
    /// Days, possibly negative.
    pub day: i64,
    /// Seconds, 0 to 86399.
    pub sec: i32,
    /// Microseconds, 0 to 999999.
    pub us: i32,
    /// Picoseconds, 0 to 999999.
    pub ps: i32,
    /// Attoseconds, 0 to 999999. (`as` is a keyword in Rust.)
    pub as_: i32,
}

impl TimedeltaStruct {
    /// The bytes of the C struct in native byte order, which NumPy hashes when a
    /// value has no Python equivalent.
    pub fn to_ne_bytes(&self) -> [u8; 24] {
        let mut out = [0; 24];
        out[..8].copy_from_slice(&self.day.to_ne_bytes());
        let fields = [self.sec, self.us, self.ps, self.as_];
        for (chunk, field) in out[8..].as_chunks_mut::<4>().0.iter_mut().zip(fields) {
            chunk.copy_from_slice(&field.to_ne_bytes());
        }
        out
    }
}

/// `_days_per_month_table`: regular years, then leap years.
pub const DAYS_PER_MONTH: [[i32; 12]; 2] = [
    [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
    [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
];

/// `is_leapyear`.
#[inline]
pub const fn is_leapyear(year: i64) -> bool {
    (year & 0x3) == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// The number of days of a month, or 0 if `month` is not in 1 to 12.
#[inline]
pub const fn days_in_month(year: i64, month: i32) -> i32 {
    if month < 1 || month > 12 {
        return 0;
    }
    DAYS_PER_MONTH[is_leapyear(year) as usize][month as usize - 1]
}

/// `extract_unit_64`: splits off whole units with floor division, leaving the
/// non-negative remainder in `value`.
#[inline(always)]
fn extract(value: &mut i64, unit: i64) -> i64 {
    debug_assert!(unit > 0);
    let whole = value.div_euclid(unit);
    *value = value.rem_euclid(unit);
    whole
}

/// `extract_unit_32`.
#[inline(always)]
fn extract_32(value: &mut i32, unit: i32) -> i32 {
    debug_assert!(unit > 0);
    let whole = value.div_euclid(unit);
    *value = value.rem_euclid(unit);
    whole
}

/// `get_datetimestruct_days`: days since 1970-01-01.
///
/// This is Howard Hinnant's `days_from_civil`. Counting years from the first of March
/// puts the leap day last, so February needs no special treatment.
#[inline(always)]
pub const fn get_datetimestruct_days(dts: &DatetimeStruct) -> i64 {
    let y = dts.year.wrapping_sub((dts.month <= 2) as i64);
    let era = (if y >= 0 { y } else { y.wrapping_sub(399) }) / 400;
    // In [0, 399], [0, 365] and [0, 146096] for valid dates.
    let year_of_era = y.wrapping_sub(era * 400) as u32;
    let shifted_month = if dts.month > 2 {
        dts.month - 3
    } else {
        dts.month.wrapping_add(9)
    };
    let day_of_year = (shifted_month as u32).wrapping_mul(153).wrapping_add(2) / 5;
    let day_of_year = day_of_year.wrapping_add(dts.day as u32).wrapping_sub(1);
    let day_of_era = year_of_era
        .wrapping_mul(365)
        .wrapping_add(year_of_era / 4)
        .wrapping_sub(year_of_era / 100)
        .wrapping_add(day_of_year);
    era.wrapping_mul(146_097)
        .wrapping_add(day_of_era as i64)
        .wrapping_sub(719_468)
}

/// `get_datetimestruct_minutes`: minutes since 1970-01-01.
#[inline]
pub const fn get_datetimestruct_minutes(dts: &DatetimeStruct) -> i64 {
    get_datetimestruct_days(dts)
        .wrapping_mul(24 * 60)
        .wrapping_add(dts.hour.wrapping_mul(60) as i64)
        .wrapping_add(dts.min as i64)
}

/// `days_to_yearsdays`: replaces the days since 1970 by the day within the year and
/// returns the year.
fn days_to_yearsdays(days: &mut i64) -> i64 {
    const DAYS_PER_400_YEARS: i64 = 400 * 365 + 100 - 4 + 1;
    const DAYS_PER_100_YEARS: i64 = 100 * 365 + 25 - 1;
    const DAYS_PER_4_YEARS: i64 = 4 * 365 + 1;
    // From 1970 to 2000, a year divisible by 400.
    const OFFSET: i64 = 365 * 30 + 7;

    let mut day;
    let mut year;
    if *days < i64::MIN + OFFSET {
        // Take out one cycle in advance so that the subtraction cannot overflow.
        day = *days + (DAYS_PER_400_YEARS - OFFSET);
        year = 400 * extract(&mut day, DAYS_PER_400_YEARS) - 400;
    } else {
        day = *days - OFFSET;
        year = 400 * extract(&mut day, DAYS_PER_400_YEARS);
    }

    // The first year of every cycle is a leap year.
    if day >= 366 {
        year += 100 * ((day - 1) / DAYS_PER_100_YEARS);
        day = (day - 1) % DAYS_PER_100_YEARS;
        if day >= 365 {
            year += 4 * ((day + 1) / DAYS_PER_4_YEARS);
            day = (day + 1) % DAYS_PER_4_YEARS;
            if day >= 366 {
                year += (day - 1) / 365;
                day = (day - 1) % 365;
            }
        }
    }
    *days = day;
    year + 2000
}

/// `set_datetimestruct_days`: midnight of the day that is `days` after 1970-01-01.
///
/// The common range (years -32800 to 2907004) uses the algorithm of C. Neri and
/// L. Schneider, "Euclidean Affine Functions and their Application to Calendar
/// Algorithms", Software: Practice and Experience 53(4), 2023, as NumPy and libstdc++
/// do.
#[inline(always)]
pub fn set_datetimestruct_days(days: i64) -> DatetimeStruct {
    // `K` moves day zero to the first of March of the year `-L`.
    const K: i64 = 12_699_422;
    const L: u32 = 32_800;
    const LAST: i64 = 1_061_042_401;

    // The unsigned comparison checks both ends of the range at once.
    let shifted = days.wrapping_add(K) as u64;
    if shifted > (LAST + K) as u64 {
        return set_datetimestruct_days_slow(days);
    }
    let n = shifted as u32;

    // Century, and day of the century.
    let n1 = 4 * n + 3;
    let century = n1 / 146_097;
    let day_of_century = n1 % 146_097 / 4;

    // Year of the century, and day of the year. The multiplication by 2^32 / 1461
    // replaces a division and its remainder.
    let p2 = 2_939_745 * u64::from(4 * day_of_century + 3);
    let year_of_century = (p2 >> 32) as u32;
    let day_of_year = p2 as u32 / 2_939_745 / 4;

    // Month (3 to 14) and day.
    let n3 = 2141 * day_of_year + 197_913;
    let month = n3 >> 16;
    let day = (n3 & 0xffff) / 2141;

    // Back to years that start in January.
    let past_december = day_of_year >= 306;
    let year = 100 * century + year_of_century;
    DatetimeStruct::from_date(
        i64::from(year.wrapping_sub(L) as i32 + i32::from(past_december)),
        (if past_december { month - 12 } else { month }) as i32,
        day as i32 + 1,
    )
}

/// The classical algorithm, for dates outside of the fast range.
#[cold]
fn set_datetimestruct_days_slow(mut days: i64) -> DatetimeStruct {
    let year = days_to_yearsdays(&mut days);
    let mut day = days as i32;
    let mut month = 1;
    for length in DAYS_PER_MONTH[usize::from(is_leapyear(year))] {
        if day < length {
            break;
        }
        day -= length;
        month += 1;
    }
    DatetimeStruct::from_date(year, month, day + 1)
}

/// `days_to_month_number`: the month (1 to 12) of a `datetime64[D]` value.
#[inline]
pub fn days_to_month_number(days: i64) -> i32 {
    set_datetimestruct_days(days).month
}

/// `add_minutes_to_datetimestruct`: moves a valid point in time by less than a month.
///
/// Like NumPy, this carries at most one month, so an offset of several weeks yields an
/// invalid day.
pub fn add_minutes_to_datetimestruct(dts: &mut DatetimeStruct, minutes: i32) {
    dts.min = dts.min.wrapping_add(minutes);
    dts.hour = dts.hour.wrapping_add(extract_32(&mut dts.min, 60));
    dts.day = dts.day.wrapping_add(extract_32(&mut dts.hour, 24));

    if dts.day < 1 {
        dts.month -= 1;
        if dts.month < 1 {
            dts.year = dts.year.wrapping_sub(1);
            dts.month = 12;
        }
        dts.day += days_in_month(dts.year, dts.month);
    } else if dts.day > 28 {
        let length = days_in_month(dts.year, dts.month);
        if dts.day > length {
            dts.day -= length;
            dts.month += 1;
            if dts.month > 12 {
                dts.year = dts.year.wrapping_add(1);
                dts.month = 1;
            }
        }
    }
}

/// `add_seconds_to_datetimestruct`: see [`add_minutes_to_datetimestruct`].
pub fn add_seconds_to_datetimestruct(dts: &mut DatetimeStruct, seconds: i32) {
    dts.sec = dts.sec.wrapping_add(seconds);
    let minutes = extract_32(&mut dts.sec, 60);
    add_minutes_to_datetimestruct(dts, minutes);
}

/// `_datetime_scale_with_overflow_check`: multiplies by `num / denom`, rounding toward
/// negative infinity. NaT stays NaT, and a result that would be mistaken for NaT
/// counts as overflow. `kind` only affects the error message.
///
/// A zero `num` or `denom`, on which NumPy would crash, is reported as overflow.
#[inline]
pub fn scale_with_overflow_check(dt: i64, num: i64, denom: i64, kind: TimeKind) -> Result<i64> {
    if dt == NAT {
        return Ok(NAT);
    }
    if num == 0 || denom == 0 {
        return Err(DatetimeError::UnitOverflow(kind));
    }
    let (min, max) = Scale::limits(num, denom);
    if dt > max || dt < min {
        return Err(DatetimeError::UnitOverflow(kind));
    }
    Ok(Scale::apply_with(dt, num, denom))
}

/// The precomputed form of [`scale_with_overflow_check`] for loops. NaT must be dealt
/// with separately.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    num: i64,
    denom: i64,
    /// `denom` if it is greater than one.
    divisor: Option<Divisor>,
    /// Values above this overflow.
    max: i64,
    /// Values below this overflow. The limit is asymmetric because the rounding of
    /// negative values subtracts `denom - 1` before dividing.
    min: i64,
}

impl Scale {
    /// `num` and `denom` must not be zero.
    pub(crate) fn new(num: i64, denom: i64) -> Scale {
        let (min, max) = Scale::limits(num, denom);
        Scale {
            num,
            denom,
            divisor: (denom > 1).then(|| Divisor::new(denom as u64)),
            max,
            min,
        }
    }

    /// The smallest and the largest value that do not overflow.
    #[inline(always)]
    fn limits(num: i64, denom: i64) -> (i64, i64) {
        // `num` is negative for the odd metadata that a negative divisor produces.
        // Nearly every value overflows then, exactly as in C.
        let max = i64::MAX.wrapping_div(num);
        let min = i64::MAX
            .wrapping_sub(denom)
            .wrapping_add(1)
            .wrapping_div(num)
            .wrapping_neg();
        (min, max)
    }

    /// Whether [`apply`](Self::apply) does not overflow. NaT does not fit.
    #[inline(always)]
    pub(crate) fn fits(&self, dt: i64) -> bool {
        dt <= self.max && dt >= self.min
    }

    #[inline(always)]
    pub(crate) fn apply(&self, dt: i64) -> i64 {
        Scale::apply_with(dt, self.num, self.denom)
    }

    #[inline(always)]
    fn apply_with(dt: i64, num: i64, denom: i64) -> i64 {
        let product = dt.wrapping_mul(num);
        if dt < 0 {
            product
                .wrapping_sub(denom.wrapping_sub(1))
                .wrapping_div(denom)
        } else {
            product.wrapping_div(denom)
        }
    }

    /// Scales a slice, with NaT staying NaT. If a value does not fit, returns its index;
    /// the values before it have been converted.
    pub(crate) fn apply_slice(
        &self,
        input: &[i64],
        output: &mut [i64],
    ) -> core::result::Result<(), usize> {
        /// Compilers vectorise this as long as nothing leaves the loop early.
        #[inline(always)]
        fn run(
            scale: &Scale,
            input: &[i64],
            output: &mut [i64],
            apply: impl Fn(i64) -> i64,
        ) -> bool {
            let mut fits = true;
            for (&dt, slot) in input.iter().zip(output) {
                let nat = dt == NAT;
                fits &= scale.fits(dt) | nat;
                *slot = if nat { NAT } else { apply(dt) };
            }
            fits
        }

        let fits = match self.divisor {
            // Rounds down, which is what subtracting `denom - 1` from negative products
            // before the division amounts to.
            Some(divisor) if self.num > 0 => run(self, input, output, |dt| {
                divisor.divide_floor(dt.wrapping_mul(self.num))
            }),
            None if self.denom == 1 && self.num > 0 => {
                run(self, input, output, |dt| dt.wrapping_mul(self.num))
            }
            _ => run(self, input, output, |dt| self.apply(dt)),
        };
        if fits {
            return Ok(());
        }
        Err(input
            .iter()
            .position(|&dt| dt != NAT && !self.fits(dt))
            .unwrap_or(input.len()))
    }
}

// Units in attoseconds and up, spelled the way the C source does.
const THOUSAND: i64 = 1000;
const MILLION: i64 = 1_000_000;
const BILLION: i64 = 1_000_000_000;
const TRILLION: i64 = 1_000_000_000_000;
const QUADRILLION: i64 = 1_000_000_000_000_000;
const QUINTILLION: i64 = 1_000_000_000_000_000_000;

/// Sets hour, minute and second from a time of day, leaving fractions of a second
/// in `ticks`.
#[inline(always)]
fn set_time(out: &mut DatetimeStruct, ticks: &mut i64, per_second: i64) {
    out.hour = extract(ticks, per_second * 3600) as i32;
    out.min = extract(ticks, per_second * 60) as i32;
    out.sec = extract(ticks, per_second) as i32;
}

/// `NpyDatetime_ConvertDatetime64ToDatetimeStruct`: splits ticks into fields.
///
/// Fails for a value other than NaT with generic units, and with
/// [`DatetimeError::UnitOverflow`] when the multiplier makes the value overflow.
#[inline(always)]
pub fn convert_datetime64_to_datetimestruct(
    meta: &DatetimeMetaData,
    dt: i64,
) -> Result<DatetimeStruct> {
    convert_datetime64_with(meta, dt, ticks_to_struct)
}

/// [`convert_datetime64_to_datetimestruct`] without the time of day.
#[inline(always)]
pub(crate) fn convert_datetime64_to_date(
    meta: &DatetimeMetaData,
    dt: i64,
) -> Result<DatetimeStruct> {
    convert_datetime64_with(meta, dt, |base, mut dt| split_date(base, &mut dt))
}

#[inline(always)]
fn convert_datetime64_with(
    meta: &DatetimeMetaData,
    dt: i64,
    split: impl Fn(DatetimeUnit, i64) -> DatetimeStruct,
) -> Result<DatetimeStruct> {
    if dt == NAT {
        return Ok(DatetimeStruct::NAT);
    }
    if meta.is_generic() {
        return Err(DatetimeError::GenericValue);
    }
    let dt = if meta.num > 1 {
        scale_with_overflow_check(dt, i64::from(meta.num), 1, TimeKind::Datetime)?
    } else {
        dt.wrapping_mul(i64::from(meta.num))
    };
    Ok(split(meta.base, dt))
}

/// The date that contains a tick of an unmultiplied, non-generic unit.
///
/// Leaves the ticks since midnight in `dt`, except for femtoseconds and attoseconds: a day
/// has too many of them for an `i64`.
#[inline(always)]
fn split_date(base: DatetimeUnit, dt: &mut i64) -> DatetimeStruct {
    let days = match base {
        DatetimeUnit::Year => {
            return DatetimeStruct::from_date(dt.wrapping_add(1970), 1, 1);
        }
        DatetimeUnit::Month => {
            let year = extract(dt, 12) + 1970;
            return DatetimeStruct::from_date(year, *dt as i32 + 1, 1);
        }
        DatetimeUnit::Week => dt.wrapping_mul(7),
        DatetimeUnit::Day => *dt,
        DatetimeUnit::Hour => extract(dt, 24),
        DatetimeUnit::Minute => extract(dt, 24 * 60),
        DatetimeUnit::Second => extract(dt, 86_400),
        DatetimeUnit::Millisecond => extract(dt, THOUSAND * 86_400),
        DatetimeUnit::Microsecond => extract(dt, MILLION * 86_400),
        DatetimeUnit::Nanosecond => extract(dt, BILLION * 86_400),
        DatetimeUnit::Picosecond => extract(dt, TRILLION * 86_400),
        DatetimeUnit::Femtosecond | DatetimeUnit::Attosecond if *dt < 0 => {
            return DatetimeStruct::from_date(1969, 12, 31);
        }
        // Callers have dealt with generic units.
        DatetimeUnit::Femtosecond | DatetimeUnit::Attosecond | DatetimeUnit::Generic => {
            return DatetimeStruct::EPOCH;
        }
    };
    set_datetimestruct_days(days)
}

/// Splits a tick count of an unmultiplied, non-generic unit into fields.
#[inline(always)]
fn ticks_to_struct(base: DatetimeUnit, mut dt: i64) -> DatetimeStruct {
    let mut out = split_date(base, &mut dt);
    match base {
        DatetimeUnit::Year
        | DatetimeUnit::Month
        | DatetimeUnit::Week
        | DatetimeUnit::Day
        | DatetimeUnit::Generic => {}
        DatetimeUnit::Hour => out.hour = dt as i32,
        DatetimeUnit::Minute => {
            out.hour = extract(&mut dt, 60) as i32;
            out.min = dt as i32;
        }
        DatetimeUnit::Second => set_time(&mut out, &mut dt, 1),
        DatetimeUnit::Millisecond => {
            set_time(&mut out, &mut dt, THOUSAND);
            out.us = dt as i32 * 1000;
        }
        DatetimeUnit::Microsecond => {
            set_time(&mut out, &mut dt, MILLION);
            out.us = dt as i32;
        }
        DatetimeUnit::Nanosecond => {
            set_time(&mut out, &mut dt, BILLION);
            out.us = extract(&mut dt, THOUSAND) as i32;
            out.ps = dt as i32 * 1000;
        }
        DatetimeUnit::Picosecond => {
            set_time(&mut out, &mut dt, TRILLION);
            out.us = extract(&mut dt, MILLION) as i32;
            out.ps = dt as i32;
        }
        DatetimeUnit::Femtosecond => {
            // The whole range is only 2.6 hours to either side of the epoch.
            let hour = extract(&mut dt, QUADRILLION * 3600) as i32;
            out.hour = if hour < 0 { hour + 24 } else { hour };
            out.min = extract(&mut dt, QUADRILLION * 60) as i32;
            out.sec = extract(&mut dt, QUADRILLION) as i32;
            out.us = extract(&mut dt, BILLION) as i32;
            out.ps = extract(&mut dt, THOUSAND) as i32;
            out.as_ = dt as i32 * 1000;
        }
        DatetimeUnit::Attosecond => {
            // The whole range is only 9.2 seconds to either side of the epoch.
            out.sec = extract(&mut dt, QUINTILLION) as i32;
            if out.sec < 0 {
                out.hour = 23;
                out.min = 59;
                out.sec += 60;
            }
            out.us = extract(&mut dt, TRILLION) as i32;
            out.ps = extract(&mut dt, MILLION) as i32;
            out.as_ = dt as i32;
        }
    }
    out
}

/// `NpyDatetime_ConvertDatetimeStructToDatetime64`: the tick that contains a point in
/// time. Finer fields are cut off, which rounds toward negative infinity.
///
/// Values out of range wrap around silently, as in NumPy; only converting anything but
/// NaT to generic units is an error.
#[inline(always)]
pub fn convert_datetimestruct_to_datetime64(
    meta: &DatetimeMetaData,
    dts: &DatetimeStruct,
) -> Result<i64> {
    if dts.is_nat() {
        return Ok(NAT);
    }
    if meta.is_generic() {
        return Err(DatetimeError::GenericCreation);
    }
    let ticks = struct_to_ticks(meta.base, dts);
    if meta.num <= 1 {
        return Ok(ticks);
    }
    let num = i64::from(meta.num);
    Ok(if ticks >= 0 {
        ticks / num
    } else {
        ticks.wrapping_sub(num - 1) / num
    })
}

/// The tick count in an unmultiplied, non-generic unit.
#[inline(always)]
fn struct_to_ticks(base: DatetimeUnit, dts: &DatetimeStruct) -> i64 {
    /// `whole * factor + part` with C's wrapping.
    #[inline(always)]
    fn add(whole: i64, factor: i64, part: i32) -> i64 {
        whole.wrapping_mul(factor).wrapping_add(i64::from(part))
    }

    match base {
        DatetimeUnit::Year => return dts.year.wrapping_sub(1970),
        DatetimeUnit::Month => {
            return add(
                dts.year.wrapping_sub(1970),
                12,
                dts.month.wrapping_sub(1),
            );
        }
        _ => {}
    }
    let days = get_datetimestruct_days(dts);
    match base {
        DatetimeUnit::Week => {
            return if days >= 0 {
                days / 7
            } else {
                days.wrapping_sub(6) / 7
            };
        }
        DatetimeUnit::Day => return days,
        _ => {}
    }
    let hours = add(days, 24, dts.hour);
    if base == DatetimeUnit::Hour {
        return hours;
    }
    let minutes = add(hours, 60, dts.min);
    if base == DatetimeUnit::Minute {
        return minutes;
    }
    let seconds = add(minutes, 60, dts.sec);
    if base == DatetimeUnit::Second {
        return seconds;
    }
    if base == DatetimeUnit::Millisecond {
        return add(seconds, 1000, dts.us / 1000);
    }
    let microseconds = add(seconds, MILLION, dts.us);
    match base {
        DatetimeUnit::Microsecond => microseconds,
        DatetimeUnit::Nanosecond => add(microseconds, 1000, dts.ps / 1000),
        DatetimeUnit::Picosecond => add(microseconds, MILLION, dts.ps),
        DatetimeUnit::Femtosecond => {
            add(add(microseconds, MILLION, dts.ps), 1000, dts.as_ / 1000)
        }
        _ => add(add(microseconds, MILLION, dts.ps), MILLION, dts.as_),
    }
}

/// `convert_timedelta_to_timedeltastruct`: splits a time span into fields.
///
/// Years, months and generic units have no fixed length and are errors. Large values
/// wrap around silently, as in NumPy. NaT is not special here; NumPy's callers deal
/// with it first.
pub fn convert_timedelta_to_timedeltastruct(
    meta: &DatetimeMetaData,
    td: i64,
) -> Result<TimedeltaStruct> {
    let mut td = td.wrapping_mul(i64::from(meta.num));
    let mut out = TimedeltaStruct::default();
    match meta.base {
        DatetimeUnit::Week => out.day = td.wrapping_mul(7),
        DatetimeUnit::Day => out.day = td,
        DatetimeUnit::Hour => {
            out.day = extract(&mut td, 24);
            out.sec = (td * 3600) as i32;
        }
        DatetimeUnit::Minute => {
            out.day = extract(&mut td, 24 * 60);
            out.sec = (td * 60) as i32;
        }
        DatetimeUnit::Second => {
            out.day = extract(&mut td, 86_400);
            out.sec = td as i32;
        }
        DatetimeUnit::Millisecond => {
            out.day = extract(&mut td, THOUSAND * 86_400);
            out.sec = extract(&mut td, THOUSAND) as i32;
            out.us = (td * 1000) as i32;
        }
        DatetimeUnit::Microsecond => {
            out.day = extract(&mut td, MILLION * 86_400);
            out.sec = extract(&mut td, MILLION) as i32;
            out.us = td as i32;
        }
        DatetimeUnit::Nanosecond => {
            out.day = extract(&mut td, BILLION * 86_400);
            out.sec = extract(&mut td, BILLION) as i32;
            out.us = extract(&mut td, THOUSAND) as i32;
            out.ps = (td * 1000) as i32;
        }
        DatetimeUnit::Picosecond => {
            out.day = extract(&mut td, TRILLION * 86_400);
            out.sec = extract(&mut td, TRILLION) as i32;
            out.us = extract(&mut td, MILLION) as i32;
            out.ps = td as i32;
        }
        // The last two never reach a day, and NumPy leaves negative seconds alone.
        DatetimeUnit::Femtosecond => {
            out.sec = extract(&mut td, QUADRILLION) as i32;
            out.us = extract(&mut td, BILLION) as i32;
            out.ps = extract(&mut td, THOUSAND) as i32;
            out.as_ = (td * 1000) as i32;
        }
        DatetimeUnit::Attosecond => {
            out.sec = extract(&mut td, QUINTILLION) as i32;
            out.us = extract(&mut td, TRILLION) as i32;
            out.ps = extract(&mut td, MILLION) as i32;
            out.as_ = td as i32;
        }
        DatetimeUnit::Year | DatetimeUnit::Month | DatetimeUnit::Generic => {
            return Err(DatetimeError::CorruptBaseUnit(TimeKind::Timedelta));
        }
    }
    Ok(out)
}

/// `cast_datetime_to_datetime`: converts a single datetime to other metadata, through
/// the fields unless the metadata is equal.
///
/// This is not always the same as an array cast: see
/// [`TimeCast`](crate::cast::TimeCast).
pub fn cast_datetime_to_datetime(
    src_meta: &DatetimeMetaData,
    dst_meta: &DatetimeMetaData,
    dt: i64,
) -> Result<i64> {
    if src_meta == dst_meta {
        return Ok(dt);
    }
    let dts = convert_datetime64_to_datetimestruct(src_meta, dt)?;
    convert_datetimestruct_to_datetime64(dst_meta, &dts)
}

/// `cast_timedelta_to_timedelta`: converts a single timedelta to other metadata,
/// rounding toward negative infinity. Years and months count with their average
/// length.
pub fn cast_timedelta_to_timedelta(
    src_meta: &DatetimeMetaData,
    dst_meta: &DatetimeMetaData,
    td: i64,
) -> Result<i64> {
    if src_meta == dst_meta || td == NAT {
        return Ok(td);
    }
    let (num, denom) = get_datetime_conversion_factor(src_meta, dst_meta)?;
    scale_with_overflow_check(td, num, denom, TimeKind::Timedelta)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from NumPy's `test_days_creation` and `test_days_to_month_number`
    /// neighbourhood, plus the edges of the fast range.
    const DATES: [(i64, i64, i32, i32); 13] = [
        (-12_699_423, -32_800, 2, 29),
        (-12_699_422, -32_800, 3, 1),
        (-12_699_421, -32_800, 3, 2),
        (-25_567, 1900, 1, 1),
        (-1, 1969, 12, 31),
        (0, 1970, 1, 1),
        (1, 1970, 1, 2),
        (10_957, 2000, 1, 1),
        (11_016, 2000, 2, 29),
        (11_017, 2000, 3, 1),
        (1_061_042_400, 2_907_005, 6, 4),
        (1_061_042_401, 2_907_005, 6, 5),
        (1_061_042_402, 2_907_005, 6, 6),
    ];

    #[test]
    fn known_dates() {
        for (days, year, month, day) in DATES {
            let dts = set_datetimestruct_days(days);
            assert_eq!((dts.year, dts.month, dts.day), (year, month, day), "{days}");
            assert_eq!(get_datetimestruct_days(&dts), days);
            assert_eq!(days_to_month_number(days), month);
        }
    }

    /// Walks the calendar day by day over more than one 400 year cycle and compares
    /// both algorithms with counting.
    #[test]
    fn every_day_of_two_cycles() {
        let mut expected = DatetimeStruct::from_date(1600, 1, 1);
        let first = get_datetimestruct_days(&expected);
        for days in first..first + 2 * 146_097 {
            assert_eq!(set_datetimestruct_days(days), expected, "{days}");
            assert_eq!(set_datetimestruct_days_slow(days), expected, "{days}");
            assert_eq!(get_datetimestruct_days(&expected), days);
            expected.day += 1;
            if expected.day > days_in_month(expected.year, expected.month) {
                expected.day = 1;
                expected.month += 1;
                if expected.month > 12 {
                    expected.month = 1;
                    expected.year += 1;
                }
            }
        }
    }

    #[test]
    fn extreme_days_round_trip() {
        for days in [
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 10_956,
            i64::MIN + 10_957,
            i64::MIN + 200_000,
            i64::MAX - 1,
            i64::MAX,
        ] {
            let dts = set_datetimestruct_days(days);
            assert!((1..=12).contains(&dts.month));
            assert!(dts.day >= 1 && dts.day <= days_in_month(dts.year, dts.month));
            assert_eq!(get_datetimestruct_days(&dts), days, "{dts:?}");
        }
    }

    #[test]
    fn leap_years() {
        for (year, leap) in [
            (0, true),
            (-4, true),
            (-100, false),
            (-400, true),
            (1900, false),
            (2000, true),
            (2023, false),
            (2024, true),
        ] {
            assert_eq!(is_leapyear(year), leap, "{year}");
            assert_eq!(days_in_month(year, 2), 28 + i32::from(leap));
        }
        assert_eq!(days_in_month(2000, 0), 0);
        assert_eq!(days_in_month(2000, 13), 0);
    }

    #[test]
    fn struct_round_trips_in_every_unit() {
        for unit in DatetimeUnit::ALL {
            if unit == DatetimeUnit::Generic {
                continue;
            }
            let meta = DatetimeMetaData::unit(unit);
            for dt in [
                0,
                1,
                -1,
                59,
                -59,
                60,
                -60,
                1_234_567,
                -1_234_567,
                3_599_999_999_999_999,
                -3_600_000_000_000_001,
            ] {
                let dts = convert_datetime64_to_datetimestruct(&meta, dt).unwrap();
                assert_eq!(
                    convert_datetimestruct_to_datetime64(&meta, &dts),
                    Ok(dt),
                    "{unit} {dt}"
                );
            }
        }
    }

    #[test]
    fn fields_before_the_epoch() {
        let femto = DatetimeMetaData::unit(DatetimeUnit::Femtosecond);
        let dts = convert_datetime64_to_datetimestruct(&femto, -1).unwrap();
        assert_eq!(
            dts,
            DatetimeStruct {
                year: 1969,
                month: 12,
                day: 31,
                hour: 23,
                min: 59,
                sec: 59,
                us: 999_999,
                ps: 999_999,
                as_: 999_000,
            }
        );
        let atto = DatetimeMetaData::unit(DatetimeUnit::Attosecond);
        let dts = convert_datetime64_to_datetimestruct(&atto, i64::MIN + 1).unwrap();
        assert_eq!(
            (dts.year, dts.hour, dts.min, dts.sec, dts.us, dts.ps, dts.as_),
            (1969, 23, 59, 50, 776_627, 963_145, 224_193)
        );
    }

    #[test]
    fn minutes_carry_into_dates() {
        let mut dts = DatetimeStruct::from_date(2000, 1, 1);
        add_minutes_to_datetimestruct(&mut dts, -1);
        assert_eq!(
            (dts.year, dts.month, dts.day, dts.hour, dts.min),
            (1999, 12, 31, 23, 59)
        );
        add_seconds_to_datetimestruct(&mut dts, 60);
        assert_eq!(dts, DatetimeStruct::from_date(2000, 1, 1));
        let mut dts = DatetimeStruct::from_date(1900, 2, 28);
        add_minutes_to_datetimestruct(&mut dts, 24 * 60);
        assert_eq!(dts, DatetimeStruct::from_date(1900, 3, 1));
    }

    #[test]
    fn scaling_checks_the_range() {
        let scale = |dt, num, denom| scale_with_overflow_check(dt, num, denom, TimeKind::Datetime);
        assert_eq!(scale(NAT, 1000, 1), Ok(NAT));
        assert_eq!(scale(-1, 1, 1000), Ok(-1));
        assert_eq!(scale(-1000, 1, 1000), Ok(-1));
        assert_eq!(scale(-1001, 1, 1000), Ok(-2));
        assert_eq!(scale(999, 1, 1000), Ok(0));
        assert_eq!(scale(i64::MAX / 2, 2, 1), Ok(i64::MAX - 1));
        assert!(scale(i64::MAX / 2 + 1, 2, 1).is_err());
        assert_eq!(scale(i64::MIN + 1, 1, 1), Ok(i64::MIN + 1));
        // The rounding of negative values would overflow here.
        assert!(scale(i64::MIN + 1, 1, 7).is_err());
        assert_eq!(scale(i64::MIN + 7, 1, 7), Ok((i64::MIN + 1) / 7));
        assert!(scale(1, 0, 1).is_err());
        assert!(scale(1, 1, 0).is_err());
        assert_eq!(
            scale(i64::MAX, 2, 1).unwrap_err().to_string(),
            "Overflow when converting between datetime64 units"
        );
    }

    #[test]
    fn scalar_casts() {
        let day = DatetimeMetaData::unit(DatetimeUnit::Day);
        let month = DatetimeMetaData::unit(DatetimeUnit::Month);
        let generic = DatetimeMetaData::GENERIC;
        assert_eq!(cast_datetime_to_datetime(&day, &month, -1), Ok(-1));
        assert_eq!(cast_datetime_to_datetime(&generic, &day, NAT), Ok(NAT));
        assert_eq!(
            cast_datetime_to_datetime(&generic, &day, 1),
            Err(DatetimeError::GenericValue)
        );
        assert_eq!(
            cast_datetime_to_datetime(&day, &generic, 1),
            Err(DatetimeError::GenericCreation)
        );
        assert_eq!(cast_timedelta_to_timedelta(&month, &day, 12), Ok(365));
        assert_eq!(cast_timedelta_to_timedelta(&generic, &day, 12), Ok(12));
        assert_eq!(
            cast_timedelta_to_timedelta(&day, &generic, 12),
            Err(DatetimeError::SpecificToGeneric)
        );
    }

    #[test]
    fn timedelta_fields() {
        let split = |unit, td| {
            let out =
                convert_timedelta_to_timedeltastruct(&DatetimeMetaData::unit(unit), td).unwrap();
            (out.day, out.sec, out.us, out.ps, out.as_)
        };
        assert_eq!(split(DatetimeUnit::Week, -2), (-14, 0, 0, 0, 0));
        assert_eq!(split(DatetimeUnit::Hour, -1), (-1, 82_800, 0, 0, 0));
        assert_eq!(
            split(DatetimeUnit::Millisecond, -1),
            (-1, 86_399, 999_000, 0, 0)
        );
        // Femtoseconds keep the sign in the seconds.
        assert_eq!(
            split(DatetimeUnit::Femtosecond, -1),
            (0, -1, 999_999, 999_999, 999_000)
        );
        let year = DatetimeMetaData::unit(DatetimeUnit::Year);
        assert_eq!(
            convert_timedelta_to_timedeltastruct(&year, 1)
                .unwrap_err()
                .to_string(),
            "NumPy timedelta metadata is corrupted with invalid base unit"
        );
    }

    #[test]
    fn struct_bytes_follow_the_c_layout() {
        assert_eq!(size_of::<DatetimeStruct>(), 40);
        assert_eq!(size_of::<TimedeltaStruct>(), 24);
        let dts = DatetimeStruct {
            year: -2,
            month: 3,
            day: 4,
            hour: 5,
            min: 6,
            sec: 7,
            us: 8,
            ps: 9,
            as_: 10,
        };
        let bytes = dts.to_ne_bytes();
        assert_eq!(bytes[..8], (-2i64).to_ne_bytes());
        assert_eq!(bytes[8..12], 3i32.to_ne_bytes());
        assert_eq!(bytes[36..], 10i32.to_ne_bytes());
        let tds = TimedeltaStruct {
            day: 1,
            sec: 2,
            us: 3,
            ps: 4,
            as_: 5,
        };
        assert_eq!(tds.to_ne_bytes()[20..], 5i32.to_ne_bytes());
    }
}
