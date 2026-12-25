//! Reading and writing (almost) ISO 8601 date strings.
//!
//! Ported from `_core/src/multiarray/datetime_strings.c`:
//! `NpyDatetime_ParseISO8601Datetime`, `NpyDatetime_GetDatetimeISO8601StrLen`,
//! `NpyDatetime_MakeISO8601Datetime`, and the element loop of
//! `array_datetime_as_string`.
//!
//! Differences from ISO 8601: the dashes in dates are not optional; a year has any
//! number of digits; a space may stand in for the `T`; there are up to 18 fractional
//! digits for seconds only; there are no week or ordinal dates, no leap seconds and no
//! 24:00; and there are the special strings `NaT`, `today` and `now` in any case.

use crate::calendar::{
    DatetimeStruct, add_minutes_to_datetimestruct, convert_datetime64_to_datetimestruct,
    days_in_month, get_datetimestruct_days, get_datetimestruct_minutes,
};
use crate::env::Environment;
use crate::error::{DatetimeError, DatetimeWarning, Result, StringField, c_string};
use crate::meta::{
    DatetimeMetaData, byte_at, can_cast_datetime64_units, is_c_space,
    parse_datetime_unit_from_string,
};
use crate::unit::{Casting, DatetimeUnit};

/// `NPY_DATETIME_MAX_ISO8601_STRLEN`: room for any datetime string, including the
/// terminating NUL.
pub const DATETIME_MAX_ISO8601_STRLEN: usize = 21 + 3 * 5 + 1 + 3 * 6 + 6 + 1;

/// What [`parse_iso_8601_datetime`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParsedDatetime {
    /// The point in time, converted to UTC if the string had an offset.
    pub dts: DatetimeStruct,
    /// The coarsest unit that holds the precision of the string;
    /// [`DatetimeUnit::Generic`] for NaT.
    pub bestunit: DatetimeUnit,
    /// Whether the string was empty, `NaT`, `today` or `now`.
    pub special: bool,
}

/// A position in the string that is being parsed.
///
/// Functions that are not inlined take it by value, so that it can live in registers.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    text: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    /// The current byte, or 0 at the end.
    #[inline(always)]
    fn peek(&self) -> u8 {
        byte_at(self.text, self.pos)
    }

    #[inline(always)]
    fn at_end(&self) -> bool {
        self.pos == self.text.len()
    }

    /// Consumes `byte` if it comes next.
    #[inline(always)]
    fn eat(&mut self, byte: u8) -> bool {
        // The end reads as zero, so zero must not be asked for.
        debug_assert!(byte != 0);
        let found = self.peek() == byte;
        self.pos += usize::from(found);
        found
    }

    #[inline(always)]
    fn skip_spaces(&mut self) {
        while is_c_space(self.peek()) {
            self.pos += 1;
        }
    }

    #[inline(always)]
    fn digit(&mut self) -> Option<i32> {
        let byte = self.peek();
        if !byte.is_ascii_digit() {
            return None;
        }
        self.pos += 1;
        Some(i32::from(byte - b'0'))
    }

    /// Exactly two digits, or nothing.
    #[inline(always)]
    fn two_digits(&mut self) -> Result<i32> {
        if let Some(&[tens, ones]) = self.text[self.pos..].first_chunk()
            && tens.is_ascii_digit()
            && ones.is_ascii_digit()
        {
            self.pos += 2;
            Ok(i32::from(tens) * 10 + i32::from(ones) - 11 * i32::from(b'0'))
        } else {
            Err(self.error())
        }
    }

    /// Up to six digits after the decimal point, and how many there were. Missing
    /// digits count as zeros.
    #[inline(always)]
    fn six_digits(&mut self) -> (i32, u32) {
        let mut value = 0;
        let mut count = 0;
        for _ in 0..6 {
            value *= 10;
            if let Some(digit) = self.digit() {
                value += digit;
                count += 1;
            }
        }
        (value, count)
    }

    /// A syntax error at the current position.
    #[cold]
    fn error(self) -> DatetimeError {
        DatetimeError::ParseError {
            string: c_string(self.text),
            position: self.pos,
        }
    }

    #[inline(always)]
    fn check(self, in_range: bool, field: StringField) -> Result<()> {
        if in_range {
            Ok(())
        } else {
            Err(self.out_of_range(field))
        }
    }

    #[cold]
    fn out_of_range(self, field: StringField) -> DatetimeError {
        DatetimeError::FieldOutOfRange {
            field,
            string: c_string(self.text),
        }
    }
}

/// `NpyDatetime_ParseISO8601Datetime`: parses a datetime string.
///
/// `unit` is the unit that the result is meant for, if it is known; `casting` tells
/// how the precision of the string may differ from it. The time and time zone for
/// `"now"` and `"today"` come from `env`, and so does the decision about the warning
/// for strings with a UTC offset, which NumPy issues as soon as it sees one, even if
/// the rest of the string turns out to be malformed.
pub fn parse_iso_8601_datetime(
    text: &[u8],
    unit: Option<DatetimeUnit>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<ParsedDatetime> {
    let mut dts = DatetimeStruct::NAT;
    let (bestunit, special) = parse_into(text, unit, casting, env, &mut dts)?;
    Ok(ParsedDatetime {
        dts,
        bestunit,
        special,
    })
}

/// [`parse_iso_8601_datetime`] for loops: writes the fields to `dts`, and returns the unit
/// and whether the string was special.
///
/// It pays not to return the fields. A processor stalls when it reads many bytes at once
/// that it has just written one field at a time, which is what copying them would do.
pub(crate) fn parse_into(
    text: &[u8],
    unit: Option<DatetimeUnit>,
    casting: Casting,
    env: &mut dyn Environment,
    dts: &mut DatetimeStruct,
) -> Result<(DatetimeUnit, bool)> {
    let check_casting = |bestunit| match unit {
        Some(unit) if !can_cast_datetime64_units(bestunit, unit, casting) => {
            Err(DatetimeError::ParseUnitCast {
                string: c_string(text),
                unit,
                casting,
            })
        }
        _ => Ok(()),
    };

    if text.is_empty() || text.eq_ignore_ascii_case(b"nat") {
        *dts = DatetimeStruct::NAT;
        return Ok((DatetimeUnit::Generic, true));
    }
    if unit == Some(DatetimeUnit::Generic) {
        return Err(DatetimeError::GenericCreation);
    }

    // The date in local time, which becomes midnight UTC of that date. A little odd,
    // but it gives datetime64[D] the date that one expects.
    if text.eq_ignore_ascii_case(b"today") {
        let now = env.now();
        let local = env.local_time(now)?;
        let bestunit = DatetimeUnit::Day;
        check_casting(bestunit)?;
        *dts = DatetimeStruct::from_date(local.year, local.month, local.day);
        return Ok((bestunit, true));
    }

    // The current time in UTC, to the second.
    if text.eq_ignore_ascii_case(b"now") {
        let now = env.now();
        let bestunit = DatetimeUnit::Second;
        check_casting(bestunit)?;
        *dts = convert_datetime64_to_datetimestruct(&DatetimeMetaData::unit(bestunit), now)?;
        return Ok((bestunit, true));
    }

    let cursor = Cursor { text, pos: 0 };
    let bestunit = parse_regular(cursor, env, dts)?;
    check_casting(bestunit)?;
    Ok((bestunit, false))
}

/// Parses anything but the special strings.
#[inline]
fn parse_regular(
    mut cursor: Cursor<'_>,
    env: &mut dyn Environment,
    dts: &mut DatetimeStruct,
) -> Result<DatetimeUnit> {
    *dts = DatetimeStruct::from_date(0, 1, 1);

    cursor.skip_spaces();
    if matches!(cursor.peek(), b'-' | b'+') {
        cursor.pos += 1;
    }
    if cursor.at_end() {
        return Err(cursor.error());
    }

    // There may be no digits at all, as in "+-01", and too many wrap around.
    while let Some(digit) = cursor.digit() {
        dts.year = dts
            .year
            .wrapping_mul(10)
            .wrapping_add(i64::from(digit));
    }
    // NumPy looks at the start of the string here, so a minus sign after leading white
    // space has no effect.
    if cursor.text[0] == b'-' {
        dts.year = dts.year.wrapping_neg();
    }
    if cursor.at_end() {
        return Ok(DatetimeUnit::Year);
    }

    if !cursor.eat(b'-') {
        return Err(cursor.error());
    }
    dts.month = cursor.two_digits()?;
    if !(1..=12).contains(&dts.month) {
        cursor.check(false, StringField::Month)?;
    }
    if cursor.at_end() {
        return Ok(DatetimeUnit::Month);
    }

    if !cursor.eat(b'-') {
        return Err(cursor.error());
    }
    dts.day = cursor.two_digits()?;
    cursor.check(
        dts.day >= 1 && dts.day <= days_in_month(dts.year, dts.month),
        StringField::Day,
    )?;
    if cursor.at_end() {
        return Ok(DatetimeUnit::Day);
    }

    if !cursor.eat(b'T') && !cursor.eat(b' ') {
        return Err(cursor.error());
    }
    dts.hour = cursor.two_digits()?;
    cursor.check(dts.hour < 24, StringField::Hours)?;
    if !cursor.eat(b':') {
        return finish_with_timezone(cursor, dts, DatetimeUnit::Hour, env);
    }

    dts.min = cursor.two_digits()?;
    cursor.check(dts.min < 60, StringField::Minutes)?;
    if !cursor.eat(b':') {
        return finish_with_timezone(cursor, dts, DatetimeUnit::Minute, env);
    }

    dts.sec = cursor.two_digits()?;
    cursor.check(dts.sec < 60, StringField::Seconds)?;
    if !cursor.eat(b'.') {
        return finish_with_timezone(cursor, dts, DatetimeUnit::Second, env);
    }

    let mut count;
    (dts.us, count) = cursor.six_digits();
    let mut units = (DatetimeUnit::Millisecond, DatetimeUnit::Microsecond);
    if cursor.peek().is_ascii_digit() {
        (dts.ps, count) = cursor.six_digits();
        units = (DatetimeUnit::Nanosecond, DatetimeUnit::Picosecond);
        if cursor.peek().is_ascii_digit() {
            (dts.as_, count) = cursor.six_digits();
            units = (DatetimeUnit::Femtosecond, DatetimeUnit::Attosecond);
        }
    }
    let bestunit = if count > 3 { units.1 } else { units.0 };
    finish_with_timezone(cursor, dts, bestunit, env)
}

/// Parses what may follow a time: `Z` or a UTC offset, and white space.
#[inline(always)]
fn finish_with_timezone(
    cursor: Cursor<'_>,
    dts: &mut DatetimeStruct,
    bestunit: DatetimeUnit,
    env: &mut dyn Environment,
) -> Result<DatetimeUnit> {
    if !cursor.at_end() {
        parse_timezone(cursor, dts, env)?;
    }
    Ok(bestunit)
}

#[cold]
fn parse_timezone(
    mut cursor: Cursor<'_>,
    dts: &mut DatetimeStruct,
    env: &mut dyn Environment,
) -> Result<()> {
    env.warn(DatetimeWarning::Timezone)?;

    if !cursor.eat(b'Z') && matches!(cursor.peek(), b'-' | b'+') {
        let negative = cursor.peek() == b'-';
        cursor.pos += 1;

        let hours = cursor.two_digits()?;
        cursor.check(hours < 24, StringField::TimezoneHours)?;
        let mut minutes = 0;
        // White space is allowed only after the minutes.
        if !cursor.at_end() {
            cursor.eat(b':');
            minutes = cursor.two_digits()?;
            cursor.check(minutes < 60, StringField::TimezoneMinutes)?;
        }
        let offset = 60 * hours + minutes;
        add_minutes_to_datetimestruct(dts, if negative { offset } else { -offset });
    }

    cursor.skip_spaces();
    if cursor.at_end() {
        Ok(())
    } else {
        Err(cursor.error())
    }
}

/// `NpyDatetime_GetDatetimeISO8601StrLen`: how many bytes, including a terminating
/// NUL, are enough for any datetime of a unit. `None` stands for an automatically
/// detected unit; `local` for a string with a UTC offset.
pub const fn get_datetime_iso_8601_strlen(local: bool, base: Option<DatetimeUnit>) -> usize {
    let Some(base) = base else {
        return DATETIME_MAX_ISO8601_STRLEN;
    };
    // A 64-bit year; each further field takes a separator and two digits, or three
    // digits, plus the decimal point.
    let len = match base {
        DatetimeUnit::Generic => return 4,
        DatetimeUnit::Year => 21,
        DatetimeUnit::Month => 24,
        DatetimeUnit::Week | DatetimeUnit::Day => 27,
        DatetimeUnit::Hour => 30,
        DatetimeUnit::Minute => 33,
        DatetimeUnit::Second => 36,
        DatetimeUnit::Millisecond => 40,
        DatetimeUnit::Microsecond => 43,
        DatetimeUnit::Nanosecond => 46,
        DatetimeUnit::Picosecond => 49,
        DatetimeUnit::Femtosecond => 52,
        DatetimeUnit::Attosecond => 55,
    };
    let zone = match (base as i32 >= DatetimeUnit::Hour as i32, local) {
        (false, _) => 0,
        (true, true) => 5,
        (true, false) => 1,
    };
    len + zone + 1
}

/// `lossless_unit_from_datetimestruct`: the coarsest unit that holds the value
/// exactly. Never weeks.
pub const fn lossless_unit_from_datetimestruct(dts: &DatetimeStruct) -> DatetimeUnit {
    if dts.as_ % 1000 != 0 {
        DatetimeUnit::Attosecond
    } else if dts.as_ != 0 {
        DatetimeUnit::Femtosecond
    } else if dts.ps % 1000 != 0 {
        DatetimeUnit::Picosecond
    } else if dts.ps != 0 {
        DatetimeUnit::Nanosecond
    } else if dts.us % 1000 != 0 {
        DatetimeUnit::Microsecond
    } else if dts.us != 0 {
        DatetimeUnit::Millisecond
    } else if dts.sec != 0 {
        DatetimeUnit::Second
    } else if dts.min != 0 {
        DatetimeUnit::Minute
    } else if dts.hour != 0 {
        DatetimeUnit::Hour
    } else if dts.day != 1 {
        DatetimeUnit::Day
    } else if dts.month != 1 {
        DatetimeUnit::Month
    } else {
        DatetimeUnit::Year
    }
}

/// The time zone of a formatted string: the arguments `local`, `utc` and `tzoffset` of
/// `NpyDatetime_MakeISO8601Datetime`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Timezone {
    /// UTC without any indication, NumPy's default.
    #[default]
    Naive,
    /// UTC with the suffix `Z`.
    Utc,
    /// The local time of the [`Environment`] with its offset, like `+0100`. Datetimes
    /// outside of the years 1970 to 9999 are shown as [`Naive`](Self::Naive).
    Local,
    /// A given offset in minutes. NumPy's C API reserves -1 for "not given", which is
    /// [`Local`](Self::Local) here.
    Offset(i32),
}

/// Appends bytes to a buffer of fixed length.
struct Writer<'a> {
    out: &'a mut [u8],
    len: usize,
}

impl Writer<'_> {
    #[cold]
    fn too_short(&self) -> DatetimeError {
        DatetimeError::StringTooShort {
            length: self.out.len(),
        }
    }

    #[inline(always)]
    fn push(&mut self, byte: u8) -> Result<()> {
        match self.out.get_mut(self.len) {
            Some(slot) => {
                *slot = byte;
                self.len += 1;
                Ok(())
            }
            None => Err(self.too_short()),
        }
    }

    /// Out of range values give odd characters, as they do in C.
    #[inline(always)]
    fn push_digit(&mut self, digit: i32) -> Result<()> {
        self.push(digit.wrapping_add(i32::from(b'0')) as u8)
    }

    #[inline(always)]
    fn push_separated(&mut self, separator: u8, value: i32) -> Result<()> {
        self.push(separator)?;
        self.push_digit(value / 10)?;
        self.push_digit(value % 10)
    }

    /// The last three digits of `value`.
    #[inline(always)]
    fn push_three(&mut self, value: i32) -> Result<()> {
        self.push_digit(value / 100 % 10)?;
        self.push_digit(value / 10 % 10)?;
        self.push_digit(value % 10)
    }

    /// `snprintf(out, outlen, "%04lld", year)` into the empty buffer.
    fn push_year(&mut self, year: i64) -> Result<()> {
        // The longest is "-9223372036854775808".
        let mut buffer = [0u8; 20];
        let mut start = buffer.len();
        let mut rest = year.unsigned_abs();
        let width = if year < 0 { 3 } else { 4 };
        while rest != 0 || buffer.len() - start < width {
            start -= 1;
            buffer[start] = (rest % 10) as u8 + b'0';
            rest /= 10;
        }
        if year < 0 {
            start -= 1;
            buffer[start] = b'-';
        }
        let text = &buffer[start..];

        let room = self.out.len();
        if text.len() < room {
            self.out[..text.len()].copy_from_slice(text);
            self.len = text.len();
            return Ok(());
        }
        // snprintf always ends with a NUL. NumPy accepts the string even if that
        // replaced the last digit of a year that would have fitted exactly.
        if let Some((last, head)) = self.out.split_last_mut() {
            head.copy_from_slice(&text[..head.len()]);
            *last = 0;
        }
        if text.len() > room {
            return Err(self.too_short());
        }
        self.len = room;
        Ok(())
    }

    /// Terminates the string if there is room.
    #[inline(always)]
    fn finish(self) -> usize {
        if let Some(slot) = self.out.get_mut(self.len) {
            *slot = 0;
        }
        self.len
    }
}

/// `convert_datetimestruct_utc_to_local`: also returns the UTC offset in minutes.
fn convert_utc_to_local(
    utc: &DatetimeStruct,
    env: &mut dyn Environment,
) -> Result<(DatetimeStruct, i32)> {
    // POSIX time to minutes precision. Seconds are copied, so leap seconds do not
    // matter.
    let raw = get_datetimestruct_days(utc)
        .wrapping_mul(86_400)
        .wrapping_add(i64::from(utc.hour.wrapping_mul(3600)))
        .wrapping_add(i64::from(utc.min.wrapping_mul(60)));
    let time = env.local_time(raw)?;
    let local = DatetimeStruct {
        year: time.year,
        month: time.month,
        day: time.day,
        hour: time.hour,
        min: time.minute,
        ..*utc
    };
    let local_minutes = get_datetimestruct_minutes(&local);
    Ok((local, local_minutes.wrapping_sub(raw / 60) as i32))
}

/// `NpyDatetime_MakeISO8601Datetime`: writes a datetime string to `out` and returns
/// its length. The string is NUL-terminated if there is room for that.
///
/// `base` is the precision; `None` detects a unit that loses nothing, but never splits
/// dates, nor hours from minutes. Weeks are shown as days. `casting` controls whether
/// precision may be lost, and whether a date may be shown in local time.
///
/// If the buffer is too short, it holds the beginning of the string and
/// [`DatetimeError::StringTooShort`] is returned. A buffer exactly as long as the year
/// is a special case in NumPy: the last digit is replaced by NUL.
///
/// `env` is used for [`Timezone::Local`] only.
pub fn make_iso_8601_datetime(
    dts: &DatetimeStruct,
    out: &mut [u8],
    timezone: Timezone,
    base: Option<DatetimeUnit>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<usize> {
    let mut writer = Writer { out, len: 0 };

    // A datetime with generic units is shown as NaT.
    if dts.is_nat() || base == Some(DatetimeUnit::Generic) {
        if writer.out.len() < 3 {
            return Err(writer.too_short());
        }
        for byte in *b"NaT" {
            writer.push(byte)?;
        }
        return Ok(writer.finish());
    }

    let mut timezone = timezone;
    // Local times are limited to a range that every platform supports.
    if timezone == Timezone::Local && (dts.year < 1970 || dts.year >= 10_000) {
        timezone = Timezone::Naive;
    }
    let local = matches!(timezone, Timezone::Local | Timezone::Offset(_));

    let base = match base {
        None => {
            let base = lossless_unit_from_datetimestruct(dts);
            // At least minutes if there is an offset, and never hours alone.
            if (base < DatetimeUnit::Minute && local) || base == DatetimeUnit::Hour {
                DatetimeUnit::Minute
            } else {
                base.max(DatetimeUnit::Day)
            }
        }
        Some(DatetimeUnit::Week) => DatetimeUnit::Day,
        Some(base) => base,
    };

    let mut dts = *dts;
    let mut offset = 0;
    match timezone {
        Timezone::Local => (dts, offset) = convert_utc_to_local(&dts, env)?,
        Timezone::Offset(minutes) => {
            offset = minutes;
            add_minutes_to_datetimestruct(&mut dts, minutes);
        }
        Timezone::Naive | Timezone::Utc => {}
    }

    if casting != Casting::Unsafe && !casting.has_same_value_flag() {
        if base <= DatetimeUnit::Day && local {
            return Err(DatetimeError::LocalDateString);
        }
        if casting != Casting::SameKind {
            let data = lossless_unit_from_datetimestruct(&dts);
            if data > base {
                return Err(DatetimeError::StringPrecision { base, data });
            }
        }
    }

    writer.push_year(dts.year)?;
    if base == DatetimeUnit::Year {
        return Ok(writer.finish());
    }
    writer.push_separated(b'-', dts.month)?;
    if base == DatetimeUnit::Month {
        return Ok(writer.finish());
    }
    writer.push_separated(b'-', dts.day)?;
    if base == DatetimeUnit::Day {
        return Ok(writer.finish());
    }

    // The checks in between keep the partial output of a failed call equal to NumPy's.
    writer.push_separated(b'T', dts.hour)?;
    if base >= DatetimeUnit::Minute {
        writer.push_separated(b':', dts.min)?;
    }
    if base >= DatetimeUnit::Second {
        writer.push_separated(b':', dts.sec)?;
    }
    if base >= DatetimeUnit::Millisecond {
        writer.push(b'.')?;
        writer.push_three(dts.us / 1000)?;
    }
    if base >= DatetimeUnit::Microsecond {
        writer.push_three(dts.us)?;
    }
    if base >= DatetimeUnit::Nanosecond {
        writer.push_three(dts.ps / 1000)?;
    }
    if base >= DatetimeUnit::Picosecond {
        writer.push_three(dts.ps)?;
    }
    if base >= DatetimeUnit::Femtosecond {
        writer.push_three(dts.as_ / 1000)?;
    }
    if base >= DatetimeUnit::Attosecond {
        writer.push_three(dts.as_)?;
    }

    if local {
        writer.push(if offset < 0 { b'-' } else { b'+' })?;
        let offset = offset.wrapping_abs();
        writer.push_digit(offset / 600 % 10)?;
        writer.push_digit(offset / 60 % 10)?;
        writer.push_digit(offset % 60 / 10 % 10)?;
        writer.push_digit(offset % 60 % 10)?;
    } else if timezone == Timezone::Utc {
        writer.push(b'Z')?;
    }
    Ok(writer.finish())
}

/// [`make_iso_8601_datetime`] into a new string.
pub fn datetimestruct_to_string(
    dts: &DatetimeStruct,
    timezone: Timezone,
    base: Option<DatetimeUnit>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<String> {
    let mut buffer = [0; DATETIME_MAX_ISO8601_STRLEN];
    let len = make_iso_8601_datetime(dts, &mut buffer, timezone, base, casting, env)?;
    // Fields out of range could produce bytes outside ASCII.
    Ok(String::from_utf8_lossy(&buffer[..len]).into_owned())
}

/// The string that `str()` gives for a `datetime64` scalar, and that casting to
/// strings and `repr()` use: UTC without a suffix, in the precision of the unit.
pub fn datetime64_to_string(meta: &DatetimeMetaData, dt: i64) -> Result<String> {
    let dts = convert_datetime64_to_datetimestruct(meta, dt)?;
    datetimestruct_to_string(
        &dts,
        Timezone::Naive,
        Some(meta.base),
        Casting::Unsafe,
        &mut NoEnvironment,
    )
}

/// For formatting that never asks for local time.
pub(crate) struct NoEnvironment;

impl Environment for NoEnvironment {
    fn now(&mut self) -> i64 {
        0
    }

    fn local_time(&mut self, _seconds: i64) -> Result<crate::env::LocalTime> {
        Err(DatetimeError::LocalTime {
            function: "localtime_r",
        })
    }

    fn warn(&mut self, _warning: DatetimeWarning) -> Result<()> {
        Ok(())
    }
}

/// The `unit` argument of `numpy.datetime_as_string` for an array of unit `data_unit`.
///
/// `text` is the argument in UTF-8, or `None` if it is missing. The result is the
/// `base` for [`make_iso_8601_datetime`], where `None` means detecting the unit of each
/// element.
pub fn parse_as_string_unit(
    text: Option<&[u8]>,
    data_unit: DatetimeUnit,
    casting: Casting,
) -> Result<Option<DatetimeUnit>> {
    let Some(text) = text else {
        return Ok(Some(data_unit));
    };
    if until_nul(text) == b"auto" {
        return Ok(None);
    }
    let unit = parse_datetime_unit_from_string(text)?;
    if can_cast_datetime64_units(data_unit, unit, casting) {
        Ok(Some(unit))
    } else {
        Err(DatetimeError::StringUnitCast {
            unit,
            data: data_unit,
            casting,
        })
    }
}

/// The `timezone` argument of `numpy.datetime_as_string` if it is a string: `naive`,
/// `UTC` or `local`. For a `tzinfo` object use [`Timezone::Offset`] with the result of
/// [`tzoffset_from_fields`](crate::pyfields::tzoffset_from_fields).
pub fn parse_as_string_timezone(text: &[u8]) -> Result<Timezone> {
    match until_nul(text) {
        b"local" => Ok(Timezone::Local),
        b"UTC" => Ok(Timezone::Utc),
        b"naive" => Ok(Timezone::Naive),
        _ => Err(DatetimeError::UnsupportedTimezone {
            string: c_string(text),
        }),
    }
}

/// What `strcmp` sees of a string.
fn until_nul(text: &[u8]) -> &[u8] {
    text.split(|&byte| byte == 0).next().unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::FixedEnvironment;
    use DatetimeUnit::*;

    fn parse_as(text: &str, unit: Option<DatetimeUnit>, casting: Casting) -> Result<ParsedDatetime> {
        parse_iso_8601_datetime(
            text.as_bytes(),
            unit,
            casting,
            &mut FixedEnvironment::default(),
        )
    }

    fn parse(text: &str) -> Result<ParsedDatetime> {
        parse_as(text, None, Casting::SameKind)
    }

    fn format(dts: &DatetimeStruct, timezone: Timezone, base: Option<DatetimeUnit>) -> String {
        // Two hours ahead of UTC.
        let mut env = FixedEnvironment::new(0, 120);
        datetimestruct_to_string(dts, timezone, base, Casting::Unsafe, &mut env).unwrap()
    }

    #[test]
    fn detects_the_unit() {
        for (text, unit) in [
            ("1950", Year),
            ("1950-03", Month),
            ("1950-03-12", Day),
            ("1950-03-12T13", Hour),
            ("1950-03-12 13", Hour),
            ("1950-03-12T13:05", Minute),
            ("1950-03-12T13:05:20", Second),
            ("1950-03-12T13:05:20.", Millisecond),
            ("1950-03-12T13:05:20.3", Millisecond),
            ("1950-03-12T13:05:20.312", Millisecond),
            ("1950-03-12T13:05:20.3123", Microsecond),
            ("1950-03-12T13:05:20.312345", Microsecond),
            ("1950-03-12T13:05:20.3123456", Nanosecond),
            ("1950-03-12T13:05:20.312345678", Nanosecond),
            ("1950-03-12T13:05:20.3123456789", Picosecond),
            ("1950-03-12T13:05:20.312345678901", Picosecond),
            ("1950-03-12T13:05:20.3123456789012", Femtosecond),
            ("1950-03-12T13:05:20.312345678901234", Femtosecond),
            ("1950-03-12T13:05:20.3123456789012345", Attosecond),
            ("1950-03-12T13:05:20.312345678901234567", Attosecond),
            ("NaT", Generic),
            ("", Generic),
        ] {
            assert_eq!(parse(text).unwrap().bestunit, unit, "{text}");
        }
        let dts = parse("1950-03-12T13:05:20.312345678901234567")
            .unwrap()
            .dts;
        assert_eq!((dts.us, dts.ps, dts.as_), (312_345, 678_901, 234_567));
        assert_eq!(parse("1950-03-12T13:05:20.3").unwrap().dts.us, 300_000);
    }

    #[test]
    fn reports_syntax_errors() {
        for (text, position) in [
            ("-", 1),
            ("   ", 3),
            ("1980-", 5),
            ("1980-1-02", 5),
            ("1980-01-", 8),
            ("1980-01-2", 8),
            ("1980-01-02T", 11),
            ("1980-01-02 01:1:02", 14),
            ("1980-01-02 01:", 14),
            ("1980-01-02 00:00:00z", 19),
            ("1980X", 4),
            ("1980-01-02T03:04:05.1234567890123456789", 38),
            // The minutes are required once anything follows the hours.
            ("1980-01-02T03+01 ", 16),
        ] {
            assert_eq!(
                parse(text).unwrap_err().to_string(),
                format!("Error parsing datetime string \"{text}\" at position {position}")
            );
        }
        for (text, field) in [
            ("1980-00-01", "Month"),
            ("1980-13", "Month"),
            ("1981-02-29", "Day"),
            ("1980-01-00", "Day"),
            ("1980-01-02T24", "Hours"),
            ("1980-01-02T03:60", "Minutes"),
            ("1980-01-02T03:04:60", "Seconds"),
            ("1980-01-02T03+24", "Timezone hours offset"),
            ("1980-01-02T03+0060", "Timezone minutes offset"),
        ] {
            assert_eq!(
                parse(text).unwrap_err().to_string(),
                format!("{field} out of range in datetime string \"{text}\"")
            );
        }
    }

    #[test]
    fn odd_years() {
        let year = |text| parse(text).unwrap().dts.year;
        assert_eq!(year("-0001"), -1);
        assert_eq!(year("+12345678"), 12_345_678);
        // The minus sign counts only at the very start.
        assert_eq!(year(" -1970"), 1970);
        assert_eq!(year("+-01"), 0);
        // Too many digits wrap around, and one value lands on NaT.
        assert_eq!(year("20000000000000000000000"), 3_729_424_098_846_048_256);
        assert_eq!(year("99999999999999999999999"), 200_376_420_520_689_663);
        assert!(parse("9223372036854775808").unwrap().dts.is_nat());
    }

    #[test]
    fn offsets_warn_and_apply() {
        for (text, expected) in [
            ("1980-01-02T00:00Z", "1980-01-02T00:00"),
            ("1980-01-02T00:00Z  ", "1980-01-02T00:00"),
            ("1980-01-02T00:00+0130", "1980-01-01T22:30"),
            ("1980-12-31T23:00-01:00", "1981-01-01T00:00"),
            ("1980-01-02T00-12", "1980-01-02T12:00"),
        ] {
            let mut env = FixedEnvironment::default();
            let parsed =
                parse_iso_8601_datetime(text.as_bytes(), None, Casting::SameKind, &mut env)
                    .unwrap();
            assert_eq!(env.warnings, [DatetimeWarning::Timezone]);
            assert_eq!(
                format(&parsed.dts, Timezone::Naive, Some(Minute)),
                expected,
                "{text}"
            );
        }
        // The warning comes before the syntax error, and can replace it.
        let mut env = FixedEnvironment::default();
        let result =
            parse_iso_8601_datetime(b"1980-01-02T00x", None, Casting::SameKind, &mut env);
        assert!(matches!(result, Err(DatetimeError::ParseError { .. })));
        assert_eq!(env.warnings.len(), 1);
        env.warnings_are_errors = true;
        assert_eq!(
            parse_iso_8601_datetime(b"1980-01-02T00x", None, Casting::SameKind, &mut env),
            Err(DatetimeError::Interrupted)
        );
    }

    #[test]
    fn special_strings() {
        // 2023-12-31T23:30:15 UTC, seen from one hour further east.
        let mut env = FixedEnvironment::new(1_704_065_415, 60);
        let mut parse = |text: &[u8], unit| {
            parse_iso_8601_datetime(text, unit, Casting::SameKind, &mut env)
        };
        let today = parse(b"ToDay", None).unwrap();
        assert_eq!(today.dts, DatetimeStruct::from_date(2024, 1, 1));
        assert_eq!((today.bestunit, today.special), (Day, true));
        let now = parse(b"NOW", Some(Hour)).unwrap();
        assert_eq!((now.bestunit, now.special), (Second, true));
        assert_eq!(
            format(&now.dts, Timezone::Naive, None),
            "2023-12-31T23:30:15"
        );
        assert!(parse(b"nAt", Some(Generic)).unwrap().dts.is_nat());
        assert_eq!(
            parse(b"now", Some(Generic)),
            Err(DatetimeError::GenericCreation)
        );
    }

    #[test]
    fn casting_checks() {
        assert!(parse_as("2011-03-12T00", Some(Day), Casting::SameKind).is_ok());
        assert_eq!(
            parse_as("2011-03-12T00", Some(Day), Casting::Safe)
                .unwrap_err()
                .to_string(),
            "Cannot parse \"2011-03-12T00\" as unit 'D' using casting rule 'safe'"
        );
        assert!(parse_as("2011-03", Some(Day), Casting::Safe).is_ok());
        assert!(parse_as("2011-03", Some(Day), Casting::No).is_err());
        assert!(parse_as("2011-03", Some(Month), Casting::SameValue).is_err());
    }

    #[test]
    fn string_lengths() {
        assert_eq!(get_datetime_iso_8601_strlen(false, None), 62);
        assert_eq!(get_datetime_iso_8601_strlen(true, None), 62);
        assert_eq!(get_datetime_iso_8601_strlen(false, Some(Generic)), 4);
        assert_eq!(get_datetime_iso_8601_strlen(false, Some(Year)), 22);
        assert_eq!(get_datetime_iso_8601_strlen(false, Some(Week)), 28);
        assert_eq!(get_datetime_iso_8601_strlen(true, Some(Day)), 28);
        assert_eq!(get_datetime_iso_8601_strlen(false, Some(Hour)), 32);
        assert_eq!(get_datetime_iso_8601_strlen(true, Some(Hour)), 36);
        assert_eq!(get_datetime_iso_8601_strlen(false, Some(Attosecond)), 57);
        assert_eq!(get_datetime_iso_8601_strlen(true, Some(Attosecond)), 61);
    }

    #[test]
    fn formats_every_precision() {
        let dts = parse("2011-03-12T13:05:07.123456789012345678")
            .unwrap()
            .dts;
        for (base, expected) in [
            (Year, "2011"),
            (Month, "2011-03"),
            (Week, "2011-03-12"),
            (Day, "2011-03-12"),
            (Hour, "2011-03-12T13"),
            (Minute, "2011-03-12T13:05"),
            (Second, "2011-03-12T13:05:07"),
            (Millisecond, "2011-03-12T13:05:07.123"),
            (Microsecond, "2011-03-12T13:05:07.123456"),
            (Nanosecond, "2011-03-12T13:05:07.123456789"),
            (Picosecond, "2011-03-12T13:05:07.123456789012"),
            (Femtosecond, "2011-03-12T13:05:07.123456789012345"),
            (Attosecond, "2011-03-12T13:05:07.123456789012345678"),
            (Generic, "NaT"),
        ] {
            assert_eq!(format(&dts, Timezone::Naive, Some(base)), expected);
        }
        assert_eq!(
            format(&dts, Timezone::Local, Some(Minute)),
            "2011-03-12T15:05+0200"
        );
        assert_eq!(
            format(&dts, Timezone::Offset(-11 * 60 - 30), Some(Hour)),
            "2011-03-12T01-1130"
        );
        assert_eq!(
            format(&dts, Timezone::Utc, Some(Second)),
            "2011-03-12T13:05:07Z"
        );
        // Dates never get a suffix.
        assert_eq!(format(&dts, Timezone::Utc, Some(Day)), "2011-03-12");
    }

    #[test]
    fn detects_the_output_precision() {
        for (text, timezone, expected) in [
            ("2011", Timezone::Naive, "2011-01-01"),
            ("2011-03", Timezone::Naive, "2011-03-01"),
            ("2011-03-12T13", Timezone::Naive, "2011-03-12T13:00"),
            ("2011-03-12", Timezone::Offset(0), "2011-03-12T00:00+0000"),
            ("2011-03-12T13:05:07.1", Timezone::Utc, "2011-03-12T13:05:07.100Z"),
            ("1969-03-12T13", Timezone::Local, "1969-03-12T13:00"),
            ("10000-03-12T13", Timezone::Local, "10000-03-12T13:00"),
        ] {
            assert_eq!(format(&parse(text).unwrap().dts, timezone, None), expected);
        }
    }

    #[test]
    fn years_of_any_length() {
        for (year, expected) in [
            (0, "0000"),
            (7, "0007"),
            (-1, "-001"),
            (-1234, "-1234"),
            (12345, "12345"),
            (i64::MAX, "9223372036854775807"),
            (i64::MIN + 1, "-9223372036854775807"),
        ] {
            let dts = DatetimeStruct::from_date(year, 1, 1);
            assert_eq!(format(&dts, Timezone::Naive, Some(Year)), expected);
        }
    }

    #[test]
    fn short_buffers() {
        let write = |len: usize, base| {
            let mut out = vec![b'#'; len];
            let result = make_iso_8601_datetime(
                &DatetimeStruct::from_date(2000, 1, 2),
                &mut out,
                Timezone::Naive,
                Some(base),
                Casting::Unsafe,
                &mut FixedEnvironment::default(),
            );
            (result, out)
        };
        let short = |length| Err(DatetimeError::StringTooShort { length });
        assert_eq!(write(6, Year), (Ok(4), b"2000\0#".to_vec()));
        assert_eq!(write(5, Year), (Ok(4), b"2000\0".to_vec()));
        // The year fits, but snprintf insists on its NUL.
        assert_eq!(write(4, Year), (Ok(4), b"200\0".to_vec()));
        assert_eq!(write(3, Year), (short(3), b"20\0".to_vec()));
        assert_eq!(write(0, Year), (short(0), vec![]));
        assert_eq!(write(7, Month), (Ok(7), b"2000-01".to_vec()));
        assert_eq!(write(6, Month), (short(6), b"2000-0".to_vec()));
        assert_eq!(write(2, Generic), (short(2), b"##".to_vec()));
        assert_eq!(write(3, Generic), (Ok(3), b"NaT".to_vec()));
        assert_eq!(
            write(3, Day).0.unwrap_err().to_string(),
            "The string provided for NumPy ISO datetime formatting was too short, with length 3"
        );
    }

    #[test]
    fn casting_rules_of_the_formatter() {
        let dts = parse("2011-03-12T13:05").unwrap().dts;
        let mut env = FixedEnvironment::default();
        let mut format = |timezone, base, casting| {
            datetimestruct_to_string(&dts, timezone, Some(base), casting, &mut env)
        };
        assert_eq!(
            format(Timezone::Naive, Hour, Casting::Safe)
                .unwrap_err()
                .to_string(),
            "Cannot create a string with unit precision 'h' from the NumPy datetime, which has \
             data at unit precision 'm', requires 'unsafe' or 'same_kind' casting"
        );
        assert_eq!(
            format(Timezone::Local, Day, Casting::SameKind),
            Err(DatetimeError::LocalDateString)
        );
        assert!(format(Timezone::Local, Day, Casting::Unsafe).is_ok());
        assert!(format(Timezone::Naive, Hour, Casting::SameValue).is_ok());
        assert!(format(Timezone::Naive, Hour, Casting::SameKind).is_ok());
    }

    #[test]
    fn as_string_arguments() {
        assert_eq!(
            parse_as_string_unit(None, Second, Casting::SameKind),
            Ok(Some(Second))
        );
        assert_eq!(
            parse_as_string_unit(Some(b"auto"), Second, Casting::SameKind),
            Ok(None)
        );
        assert_eq!(
            parse_as_string_unit(Some(b"h"), Second, Casting::Safe)
                .unwrap_err()
                .to_string(),
            "Cannot create a datetime string as units 'h' from a NumPy datetime with units 's' \
             according to the rule 'safe'"
        );
        assert_eq!(parse_as_string_timezone(b"UTC"), Ok(Timezone::Utc));
        assert_eq!(
            parse_as_string_timezone(b"utc").unwrap_err().to_string(),
            "Unsupported timezone input string \"utc\""
        );
    }
}
