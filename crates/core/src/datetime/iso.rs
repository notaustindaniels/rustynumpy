//! ISO 8601 parsing and printing (`multiarray/datetime_strings.c`, and the string branches
//! of `convert_pyobject_to_datetime` and `_timedelta` in `multiarray/datetime.c`).

use std::fmt::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use smallvec::SmallVec;

use super::calendar::text::{at, is_space, is_word, shown, strtol};
use super::calendar::{
    DateTimeFields, GENERIC_UNIT_DEPRECATION, NAT, can_cast_datetime64_units, days_in_month,
    metadata_gcd,
};
use crate::args::Casting;
use crate::dtype::{DateTimeMeta, DateTimeUnit};
use crate::error::{Error, ErrorKind, Result};
use crate::warnings::{self, Category};
use crate::{bail, err};

use DateTimeUnit as Unit;

/// Room that is enough for every string made here, plus a terminator
/// (`NPY_DATETIME_MAX_ISO8601_STRLEN`).
pub const MAX_ISO_8601_STRLEN: usize = 21 + 3 * 5 + 1 + 3 * 6 + 6 + 1;

/// Text of the `UserWarning` for strings with a time zone.
pub const TIMEZONE_WARNING: &str =
    "no explicit representation of timezones available for np.datetime64";

/// Result of [`parse_iso_8601_datetime`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParsedDateTime {
    /// The date and time, converted to UTC if the string has a time zone.
    pub fields: DateTimeFields,
    /// The unit that matches the precision of the string; generic for not-a-time.
    pub best_unit: DateTimeUnit,
    /// Was it one of the words `NaT` (or nothing), `today` and `now`?
    pub special: bool,
    /// Did something follow the time? Then [`TIMEZONE_WARNING`] has been issued.
    pub has_timezone: bool,
}

/// Parse an ISO 8601 date with optional time (`NpyDatetime_ParseISO8601Datetime`).
///
/// Accepts years of any length and sign, `T` or a space before the time, up to 18 digits of
/// seconds, `Z` or a UTC offset, and the words `NaT`, `today` (the local date) and `now` in
/// any case. `unit` is the unit the value is meant for, if known; `casting` decides whether
/// the precision of the string may be cast to it, else there is a `TypeError`. Malformed
/// strings raise `ValueError`. Time zones are applied, but cause a `UserWarning` through
/// [`crate::warnings`].
pub fn parse_iso_8601_datetime(
    text: &[u8],
    unit: Option<DateTimeUnit>,
    casting: Casting,
) -> Result<ParsedDateTime> {
    parse_iso_8601_datetime_with(text, unit, casting, &mut warnings::warn)
}

/// [`parse_iso_8601_datetime`] that hands warnings to `warn`, which may turn them into
/// errors. The warning comes before any error in the time zone itself.
pub fn parse_iso_8601_datetime_with(
    text: &[u8],
    unit: Option<DateTimeUnit>,
    casting: Casting,
    warn: &mut dyn FnMut(Category, &str) -> Result<()>,
) -> Result<ParsedDateTime> {
    let special = |fields, best_unit| ParsedDateTime {
        fields,
        best_unit,
        special: true,
        has_timezone: false,
    };
    if text.is_empty() || is_word(text, "nat") {
        return Ok(special(DateTimeFields::NAT, Unit::Generic));
    }
    if unit == Some(Unit::Generic) {
        bail!(Value, "Cannot create a NumPy datetime other than NaT with generic units");
    }
    let parsed = if is_word(text, "today") {
        let tm = local_time(unix_time())?;
        special(DateTimeFields::date(tm.year, tm.month, tm.day), Unit::D)
    } else if is_word(text, "now") {
        let now = DateTimeFields::from_value(unix_time(), DateTimeMeta::new(Unit::S, 1))?;
        special(now, Unit::S)
    } else {
        Parser { text, pos: 0 }.parse(warn)?
    };
    match unit {
        Some(unit) if !can_cast_datetime64_units(parsed.best_unit, unit, casting) => bail!(
            Type,
            "Cannot parse \"{}\" as unit '{}' using casting rule '{casting}'",
            shown(text),
            unit.as_str()
        ),
        _ => Ok(parsed),
    }
}

/// [`parse_iso_8601_datetime`] for one element of a `U` array: the text ends at the first
/// NUL, and characters outside ASCII raise `UnicodeEncodeError`.
pub fn parse_iso_8601_codepoints(
    text: &[u32],
    unit: Option<DateTimeUnit>,
    casting: Casting,
) -> Result<ParsedDateTime> {
    parse_iso_8601_datetime(&ascii_text(text)?, unit, casting)
}

/// ASCII bytes of a `U` element up to the first NUL.
fn ascii_text(text: &[u32]) -> Result<SmallVec<[u8; 64]>> {
    if let Some(i) = text.iter().position(|&c| c >= 128) {
        // Python names a whole run of characters it cannot encode.
        let run = text[i..].iter().take_while(|&&c| c >= 128).count();
        let escaped = match text[i] {
            c @ 0..=0xff => format!("\\x{c:02x}"),
            c @ 0..=0xffff => format!("\\u{c:04x}"),
            c => format!("\\U{c:08x}"),
        };
        return Err(Error::new(
            ErrorKind::UnicodeEncode,
            if run == 1 {
                format!(
                    "'ascii' codec can't encode character '{escaped}' in position {i}: \
                     ordinal not in range(128)"
                )
            } else {
                format!(
                    "'ascii' codec can't encode characters in position {i}-{}: \
                     ordinal not in range(128)",
                    i + run - 1
                )
            },
        ));
    }
    Ok(text.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect())
}

struct Parser<'a> {
    text: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    /// The current byte; past the end the terminating NUL, which nothing accepts.
    fn peek(&self) -> u8 {
        at(self.text, self.pos)
    }

    fn at_end(&self) -> bool {
        self.pos >= self.text.len()
    }

    fn accept(&mut self, c: u8) -> bool {
        let found = !self.at_end() && self.peek() == c;
        self.pos += usize::from(found);
        found
    }

    fn skip_space(&mut self) {
        while !self.at_end() && is_space(self.peek()) {
            self.pos += 1;
        }
    }

    fn error(&self) -> Error {
        err!(
            Value,
            "Error parsing datetime string \"{}\" at position {}",
            shown(self.text),
            self.pos
        )
    }

    fn out_of_range(&self, what: &str) -> Error {
        err!(Value, "{what} out of range in datetime string \"{}\"", shown(self.text))
    }

    /// Exactly two digits.
    fn two_digits(&mut self) -> Result<i32> {
        match self.text.get(self.pos..self.pos + 2) {
            Some(&[a, b]) if a.is_ascii_digit() && b.is_ascii_digit() => {
                self.pos += 2;
                Ok(i32::from(a - b'0') * 10 + i32::from(b - b'0'))
            }
            _ => Err(self.error()),
        }
    }

    /// Up to six digits after the decimal point: their number and their value as if
    /// there were six.
    fn six_digits(&mut self) -> (usize, i32) {
        let start = self.pos;
        let mut value = 0;
        for _ in 0..6 {
            value *= 10;
            if self.peek().is_ascii_digit() {
                value += i32::from(self.peek() - b'0');
                self.pos += 1;
            }
        }
        (self.pos - start, value)
    }

    fn parse(
        mut self,
        warn: &mut dyn FnMut(Category, &str) -> Result<()>,
    ) -> Result<ParsedDateTime> {
        let mut out = DateTimeFields::date(0, 1, 1);
        let best_unit = self.date_and_time(&mut out)?;
        let has_timezone = !self.at_end();
        if has_timezone {
            warn(Category::User, TIMEZONE_WARNING)?;
            self.timezone(&mut out)?;
        }
        Ok(ParsedDateTime { fields: out, best_unit, special: false, has_timezone })
    }

    /// Parse up to the time zone and return the unit of the last part. A date without time
    /// cannot be followed by anything.
    fn date_and_time(&mut self, out: &mut DateTimeFields) -> Result<DateTimeUnit> {
        self.skip_space();
        if matches!(self.peek(), b'-' | b'+') {
            self.pos += 1;
        }
        if self.at_end() {
            return Err(self.error());
        }
        // The year may have any number of digits, even none.
        while self.peek().is_ascii_digit() {
            let digit = i64::from(self.peek() - b'0');
            out.year = out.year.wrapping_mul(10).wrapping_add(digit);
            self.pos += 1;
        }
        // NumPy looks at the first byte, so a sign after white space is lost.
        if self.text[0] == b'-' {
            out.year = out.year.wrapping_neg();
        }
        if self.at_end() {
            return Ok(Unit::Y);
        }
        if !self.accept(b'-') {
            return Err(self.error());
        }

        out.month = self.two_digits()?;
        if !(1..=12).contains(&out.month) {
            return Err(self.out_of_range("Month"));
        }
        if self.at_end() {
            return Ok(Unit::M);
        }
        if !self.accept(b'-') {
            return Err(self.error());
        }

        out.day = self.two_digits()?;
        if !(1..=days_in_month(out.year, out.month)).contains(&out.day) {
            return Err(self.out_of_range("Day"));
        }
        if self.at_end() {
            return Ok(Unit::D);
        }
        if !self.accept(b'T') && !self.accept(b' ') {
            return Err(self.error());
        }

        out.hour = self.two_digits()?;
        if out.hour >= 24 {
            return Err(self.out_of_range("Hours"));
        }
        if !self.accept(b':') {
            return Ok(Unit::H);
        }
        out.min = self.two_digits()?;
        if out.min >= 60 {
            return Err(self.out_of_range("Minutes"));
        }
        if !self.accept(b':') {
            return Ok(Unit::Min);
        }
        out.sec = self.two_digits()?;
        if out.sec >= 60 {
            return Err(self.out_of_range("Seconds"));
        }
        if !self.accept(b'.') {
            return Ok(Unit::S);
        }

        let digits;
        (digits, out.us) = self.six_digits();
        if !self.peek().is_ascii_digit() {
            return Ok(if digits > 3 { Unit::Us } else { Unit::Ms });
        }
        let digits;
        (digits, out.ps) = self.six_digits();
        if !self.peek().is_ascii_digit() {
            return Ok(if digits > 3 { Unit::Ps } else { Unit::Ns });
        }
        let digits;
        (digits, out.as_) = self.six_digits();
        Ok(if digits > 3 { Unit::As } else { Unit::Fs })
    }

    /// Parse and apply `Z` or a UTC offset. White space may follow or stand alone.
    fn timezone(&mut self, out: &mut DateTimeFields) -> Result<()> {
        if !self.accept(b'Z') && matches!(self.peek(), b'-' | b'+') {
            let sign = if self.peek() == b'-' { -1 } else { 1 };
            self.pos += 1;
            let hours = self.two_digits()?;
            if hours >= 24 {
                return Err(self.out_of_range_offset("hours"));
            }
            let mut minutes = 0;
            if !self.at_end() {
                self.accept(b':');
                minutes = self.two_digits()?;
                if minutes >= 60 {
                    return Err(self.out_of_range_offset("minutes"));
                }
            }
            out.add_minutes(-sign * (60 * hours + minutes));
        }
        self.skip_space();
        if self.at_end() { Ok(()) } else { Err(self.error()) }
    }

    fn out_of_range_offset(&self, what: &str) -> Error {
        self.out_of_range(&format!("Timezone {what} offset"))
    }
}

/// Convert a string to a `datetime64` value the way `np.datetime64(text, unit)` does.
///
/// Without `meta` the string decides the unit. A result with generic units, that is an
/// untyped `NaT`, causes a `DeprecationWarning`.
pub fn datetime_from_string(
    text: &[u8],
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    let parsed = parse_iso_8601_datetime(text, meta.map(|m| m.base), casting)?;
    let meta = meta.unwrap_or(DateTimeMeta::new(parsed.best_unit, 1));
    let value = parsed.fields.to_value(meta)?;
    warn_if_generic(meta)?;
    Ok((value, meta))
}

/// Convert a string to a `timedelta64` value the way `np.timedelta64(text, unit)` does.
/// Only `NaT` (or nothing) and integers are understood; without `meta` they get generic
/// units, which causes a `DeprecationWarning`. Other strings become not-a-time with
/// `unsafe` casting and raise `ValueError` otherwise.
pub fn timedelta_from_string(
    text: &[u8],
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    let meta = meta.unwrap_or(DateTimeMeta::GENERIC);
    let value = if text.is_empty() || is_word(text, "nat") {
        NAT
    } else {
        match strtol(text, 0) {
            (value, end) if end == text.len() => value,
            _ if casting == Casting::Unsafe => return Ok((NAT, meta)),
            _ => bail!(Value, "Could not convert object to NumPy timedelta"),
        }
    };
    warn_if_generic(meta)?;
    Ok((value, meta))
}

fn warn_if_generic(meta: DateTimeMeta) -> Result<()> {
    if meta.base == Unit::Generic {
        warnings::warn(Category::Deprecation, GENERIC_UNIT_DEPRECATION)?;
    }
    Ok(())
}

/// Combine the unit of one more string with the unit found so far
/// (`find_string_array_datetime64_type`). Start with [`DateTimeMeta::GENERIC`].
pub fn combine_string_metadata(meta: DateTimeMeta, text: &[u8]) -> Result<DateTimeMeta> {
    let parsed = parse_iso_8601_datetime(text, None, Casting::Unsafe)?;
    metadata_gcd(meta, DateTimeMeta::new(parsed.best_unit, 1), false, false)
}

/// Length NumPy reserves for strings of a unit, including a terminating NUL
/// (`NpyDatetime_GetDatetimeISO8601StrLen`). `None` stands for an unknown unit.
pub fn iso_8601_strlen(local: bool, unit: Option<DateTimeUnit>) -> usize {
    const YEAR: usize = 21;
    let date = match unit {
        None => return MAX_ISO_8601_STRLEN,
        Some(Unit::Generic) => return 4,
        Some(Unit::Y) => YEAR,
        Some(Unit::M) => YEAR + 3,
        Some(Unit::W | Unit::D) => YEAR + 6,
        Some(Unit::H) => YEAR + 9,
        Some(Unit::Min) => YEAR + 12,
        Some(Unit::S) => YEAR + 15,
        // A decimal point and three digits for each further unit.
        Some(u) => YEAR + 16 + 3 * (u as usize - Unit::S as usize),
    };
    let timezone = match unit {
        Some(u) if u < Unit::H => 0,
        _ if local => 5,
        _ => 1,
    };
    date + timezone + 1
}

/// Options of [`make_iso_8601_datetime`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IsoOptions {
    /// Print local time with a UTC offset. Ignored without `tzoffset` for years outside
    /// 1970 to 9999.
    pub local: bool,
    /// Append `Z`, unless a local time is printed.
    pub utc: bool,
    /// Last unit to print; `None` picks one that loses nothing.
    pub unit: Option<DateTimeUnit>,
    /// Offset in minutes to use for `local`. `None` asks the system for its time zone, and
    /// so does -1, which NumPy uses as marker.
    pub tzoffset: Option<i32>,
    /// `unsafe` allows everything, `same_kind` dropping nonzero small units; no other rule
    /// than `unsafe` and `same_value` allows a local date without time.
    pub casting: Casting,
}

impl Default for IsoOptions {
    /// Naive time in the smallest unit that loses nothing, casting `same_kind`.
    fn default() -> Self {
        IsoOptions {
            local: false,
            utc: false,
            unit: None,
            tzoffset: None,
            casting: Casting::SameKind,
        }
    }
}

impl IsoOptions {
    /// Interpret the arguments of `np.datetime_as_string` for datetimes of the unit `base`.
    ///
    /// `unit` is a unit name or `auto`, by default `base`. `timezone` is `naive` (the default),
    /// `UTC` or `local`; for a time zone object set `local` and give each value its own
    /// `tzoffset`. Raises `TypeError` for unknown units and for conversions that `casting`
    /// forbids, and `ValueError` for unknown time zones and the rule `same_value`.
    pub fn for_datetime_as_string(
        base: DateTimeUnit,
        unit: Option<&[u8]>,
        timezone: Option<&[u8]>,
        casting: Casting,
    ) -> Result<IsoOptions> {
        if casting == Casting::SameValue {
            bail!(
                Value,
                "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' \
                 (got 'same_value')"
            );
        }
        // `shown` cuts at a NUL, like the C string comparisons of NumPy.
        let unit = match unit {
            None => Some(base),
            Some(name) if shown(name) == "auto" => None,
            Some(name) => Some(DateTimeUnit::parse(name, None)?),
        };
        if let Some(unit) = unit.filter(|&u| !can_cast_datetime64_units(base, u, casting)) {
            bail!(
                Type,
                "Cannot create a datetime string as units '{}' from a NumPy datetime with units \
                 '{}' according to the rule '{casting}'",
                unit.as_str(),
                base.as_str()
            );
        }
        let (local, utc) = match timezone.map(shown).as_deref() {
            None | Some("naive") => (false, false),
            Some("local") => (true, false),
            Some("UTC") => (false, true),
            Some(other) => bail!(Value, "Unsupported timezone input string \"{other}\""),
        };
        Ok(IsoOptions { local, utc, unit, tzoffset: None, casting })
    }
}

/// The largest unit that represents all fields exactly.
fn lossless_unit(f: &DateTimeFields) -> DateTimeUnit {
    match () {
        _ if f.as_ % 1000 != 0 => Unit::As,
        _ if f.as_ != 0 => Unit::Fs,
        _ if f.ps % 1000 != 0 => Unit::Ps,
        _ if f.ps != 0 => Unit::Ns,
        _ if f.us % 1000 != 0 => Unit::Us,
        _ if f.us != 0 => Unit::Ms,
        _ if f.sec != 0 => Unit::S,
        _ if f.min != 0 => Unit::Min,
        _ if f.hour != 0 => Unit::H,
        _ if f.day != 1 => Unit::D,
        _ if f.month != 1 => Unit::M,
        _ => Unit::Y,
    }
}

/// Bytes collected on the stack; everything NumPy prints fits.
struct Buffer {
    bytes: [u8; MAX_ISO_8601_STRLEN],
    len: usize,
}

impl Buffer {
    fn push(&mut self, byte: u8) {
        self.bytes[self.len] = byte;
        self.len += 1;
    }

    /// Two digits. Time zone offsets beyond a month lead to days that need more; then the
    /// first byte is not a digit, as in NumPy.
    fn two_digits(&mut self, value: i32) {
        self.push(((value / 10) as u8).wrapping_add(b'0'));
        self.push(((value % 10) as u8).wrapping_add(b'0'));
    }

    /// The last `count` decimal digits of `value`.
    fn digits(&mut self, value: i32, count: u32) {
        for i in (0..count).rev() {
            self.push(((value / 10i32.pow(i) % 10) as u8).wrapping_add(b'0'));
        }
    }
}

impl fmt::Write for Buffer {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        text.bytes().for_each(|b| self.push(b));
        Ok(())
    }
}

/// Format into a string buffer that may end without NUL
/// (`NpyDatetime_MakeISO8601Datetime`), and return the length of the text.
///
/// Not-a-time and generic units give `NaT`. If there is room, a NUL follows the text; bytes
/// after it keep their value. The fields must hold a valid date and time.
///
/// Raises `RuntimeError` if `out` is too short, `TypeError` if `casting` forbids what the
/// conversion loses and `OSError` if the system cannot provide the local time. A
/// year that fills the buffer exactly loses its last digit, as in NumPy.
pub fn write_iso_8601_datetime(
    fields: &DateTimeFields,
    out: &mut [u8],
    options: &IsoOptions,
) -> Result<usize> {
    let mut text = Buffer { bytes: [0; MAX_ISO_8601_STRLEN], len: 0 };
    let is_year = format_iso_8601(fields, options, &mut text)?;
    let text = &text.bytes[..text.len];
    if text.len() > out.len() {
        bail!(
            Runtime,
            "The string provided for NumPy ISO datetime formatting was too short, with length {}",
            out.len()
        );
    }
    out[..text.len()].copy_from_slice(text);
    if let Some(end) = out.get_mut(text.len()) {
        *end = 0;
    } else if is_year {
        // C snprintf always writes its terminator.
        out[text.len() - 1] = 0;
        return Ok(text.len() - 1);
    }
    Ok(text.len())
}

/// Format as a new string; see [`write_iso_8601_datetime`].
pub fn make_iso_8601_datetime(fields: &DateTimeFields, options: &IsoOptions) -> Result<String> {
    let mut text = Buffer { bytes: [0; MAX_ISO_8601_STRLEN], len: 0 };
    format_iso_8601(fields, options, &mut text)?;
    Ok(text.bytes[..text.len].iter().map(|&b| char::from(b)).collect())
}

/// Returns true if the text is only a year.
fn format_iso_8601(
    fields: &DateTimeFields,
    options: &IsoOptions,
    out: &mut Buffer,
) -> Result<bool> {
    if fields.is_nat() || options.unit == Some(Unit::Generic) {
        out.write_str("NaT").expect("there is room for three characters");
        return Ok(false);
    }
    let tzoffset = options.tzoffset.filter(|&minutes| minutes != -1);
    // Some systems have no local time for other years, so NumPy does not try.
    let local = options.local && (tzoffset.is_some() || (1970..10000).contains(&fields.year));

    let unit = match options.unit {
        // Weeks print like days.
        Some(Unit::W) => Unit::D,
        Some(unit) => unit,
        // Neither split dates nor hours and minutes, and give local times a time.
        None => match lossless_unit(fields) {
            Unit::H => Unit::Min,
            u if local => u.max(Unit::Min),
            u => u.max(Unit::D),
        },
    };

    let mut f = *fields;
    let mut offset = 0;
    if local {
        match tzoffset {
            Some(minutes) => {
                offset = minutes;
                f.add_minutes(minutes);
            }
            None => (f, offset) = utc_to_local(fields)?,
        }
    }

    if !matches!(options.casting, Casting::Unsafe | Casting::SameValue) {
        if unit <= Unit::D && local {
            bail!(
                Type,
                "Cannot create a local timezone-based date string from a NumPy datetime without \
                 forcing 'unsafe' casting"
            );
        }
        let precision = lossless_unit(&f);
        if options.casting != Casting::SameKind && precision > unit {
            bail!(
                Type,
                "Cannot create a string with unit precision '{}' from the NumPy datetime, which \
                 has data at unit precision '{}', requires 'unsafe' or 'same_kind' casting",
                unit.as_str(),
                precision.as_str()
            );
        }
    }

    write!(out, "{:04}", f.year).expect("a year has at most 20 characters");
    if unit == Unit::Y {
        return Ok(true);
    }
    for (separator, value, part) in [
        (b'-', f.month, Unit::M),
        (b'-', f.day, Unit::D),
        (b'T', f.hour, Unit::H),
        (b':', f.min, Unit::Min),
        (b':', f.sec, Unit::S),
    ] {
        if part <= unit {
            out.push(separator);
            out.two_digits(value);
        }
    }
    if unit > Unit::S {
        out.push(b'.');
        for (value, high, low) in
            [(f.us, Unit::Ms, Unit::Us), (f.ps, Unit::Ns, Unit::Ps), (f.as_, Unit::Fs, Unit::As)]
        {
            if low <= unit {
                out.digits(value, 6);
            } else if high <= unit {
                out.digits(value / 1000, 3);
            }
        }
    }
    if unit >= Unit::H {
        if local {
            out.push(if offset < 0 { b'-' } else { b'+' });
            let offset = offset.wrapping_abs();
            out.digits(offset / 60, 2);
            out.digits(offset % 60, 2);
        } else if options.utc {
            out.push(b'Z');
        }
    }
    Ok(false)
}

/// Convert UTC to the time zone of the system; also returns the UTC offset in minutes.
///
/// NumPy maps years after 2037 to earlier ones if `time_t` has 32 bits. That cannot happen
/// on the 64-bit systems this crate supports.
fn utc_to_local(utc: &DateTimeFields) -> Result<(DateTimeFields, i32)> {
    // Seconds are left out, so leap seconds cannot matter.
    let minutes = utc.minutes();
    let tm = local_time(minutes.wrapping_mul(60))?;
    let local = DateTimeFields {
        year: tm.year,
        month: tm.month,
        day: tm.day,
        hour: tm.hour,
        min: tm.min,
        ..*utc
    };
    let offset = local.minutes().wrapping_sub(minutes);
    Ok((local, offset as i32))
}

/// Seconds since 1970, like C `time`.
fn unix_time() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_secs() as i64,
        Err(before) => {
            let before = before.duration();
            -(before.as_secs() as i64) - i64::from(before.subsec_nanos() > 0)
        }
    }
}

struct LocalTime {
    year: i64,
    month: i32,
    day: i32,
    hour: i32,
    min: i32,
}

/// Local calendar time of a POSIX time stamp.
///
/// The C library knows the time zone rules of the system; Rust's standard library does not.
#[cfg(unix)]
fn local_time(seconds: i64) -> Result<LocalTime> {
    use std::ffi::{c_char, c_int, c_long};
    use std::mem::MaybeUninit;

    /// `struct tm` of Linux, macOS and the BSDs, with room for additions of other systems.
    #[repr(C)]
    struct Tm {
        sec: c_int,
        min: c_int,
        hour: c_int,
        mday: c_int,
        mon: c_int,
        year: c_int,
        wday: c_int,
        yday: c_int,
        isdst: c_int,
        gmtoff: c_long,
        zone: *const c_char,
        reserved: [c_long; 4],
    }
    unsafe extern "C" {
        fn localtime_r(time: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let mut tm = MaybeUninit::<Tm>::zeroed();
    // SAFETY: `time_t` has 64 bits on every supported (64-bit) unix, both pointers are valid
    // for the call, `Tm` is at least as large as `struct tm`, and all-zero bytes are a valid
    // `Tm`.
    let tm = unsafe {
        if localtime_r(&seconds, tm.as_mut_ptr()).is_null() {
            bail!(Os, "Failed to use 'localtime_r' to convert to a local time");
        }
        tm.assume_init()
    };
    Ok(LocalTime {
        year: i64::from(tm.year) + 1900,
        month: tm.mon + 1,
        day: tm.mday,
        hour: tm.hour,
        min: tm.min,
    })
}

#[cfg(not(unix))]
fn local_time(_seconds: i64) -> Result<LocalTime> {
    bail!(NotImplemented, "local time is only available on unix systems")
}
