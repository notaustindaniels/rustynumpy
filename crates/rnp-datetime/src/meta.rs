//! Datetime metadata: the `[25s]` part of a dtype, its parser, and the arithmetic
//! and casting rules built on it.
//!
//! Ported from `_core/src/multiarray/datetime.c`: the metadata string and tuple
//! parsers, `convert_datetime_divisor_to_multiple`,
//! `get_datetime_conversion_factor`, `datetime_metadata_divides`, the
//! `can_cast_*` family, `compute_datetime_metadata_greatest_common_divisor`,
//! `datetime_type_promotion`, `metastr_to_unicode`, and
//! `time_to_time_resolve_descriptors`.

use core::fmt;

use crate::error::{CastSource, DatetimeError, Result, TimeKind, c_string};
use crate::unit::{Casting, DatetimeUnit};

/// `PyArray_DatetimeMetaData`: a unit and a multiplier. One tick of
/// `datetime64[25s]` lasts `num = 25` times one `base = Second`.
///
/// The layout matches the C struct. NumPy's own parsers can produce a zero or
/// negative `num` (see [`parse_datetime_metadata_from_metastr`]), so nothing here
/// assumes it to be positive.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DatetimeMetaData {
    /// The base unit.
    pub base: DatetimeUnit,
    /// The multiplier.
    pub num: i32,
}

/// `NPY_DATETIME_DEFAULTUNIT`.
pub const DATETIME_DEFAULTUNIT: DatetimeUnit = DatetimeUnit::Generic;

impl DatetimeMetaData {
    /// Generic units, written as no metadata at all.
    pub const GENERIC: DatetimeMetaData = DatetimeMetaData::unit(DatetimeUnit::Generic);

    /// Metadata with a multiplier.
    #[inline]
    pub const fn new(base: DatetimeUnit, num: i32) -> DatetimeMetaData {
        DatetimeMetaData { base, num }
    }

    /// Metadata with multiplier one.
    #[inline]
    pub const fn unit(base: DatetimeUnit) -> DatetimeMetaData {
        DatetimeMetaData { base, num: 1 }
    }

    /// Whether the units are generic.
    #[inline]
    pub const fn is_generic(&self) -> bool {
        matches!(self.base, DatetimeUnit::Generic)
    }

    /// `metastr_to_unicode`: `"[25s]"`, or `"25s"` with `skip_brackets`. A
    /// multiplier of one is left out. Generic units give `""` with brackets and
    /// `"generic"` without.
    pub fn to_metastr(&self, skip_brackets: bool) -> String {
        match (self.is_generic(), skip_brackets) {
            (true, true) => "generic".to_owned(),
            (_, true) if self.num == 1 => self.base.as_str().to_owned(),
            (_, true) => format!("{}{}", self.num, self.base),
            (_, false) => self.to_string(),
        }
    }

    /// `numpy.datetime_data`: the unit name and the multiplier.
    #[inline]
    pub const fn datetime_data(&self) -> (&'static str, i32) {
        (self.base.as_str(), self.num)
    }

    /// `has_equivalent_datetime_metadata`: equality that ignores the multiplier of
    /// generic units.
    pub const fn is_equivalent(&self, other: &DatetimeMetaData) -> bool {
        if self.is_generic() && other.is_generic() {
            return true;
        }
        self.base as i32 == other.base as i32 && self.num == other.num
    }
}

impl fmt::Display for DatetimeMetaData {
    /// The bracketed form, as it is appended to a dtype string.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_generic() {
            Ok(())
        } else if self.num == 1 {
            write!(f, "[{}]", self.base)
        } else {
            write!(f, "[{}{}]", self.num, self.base)
        }
    }
}

/// A `datetime64` or `timedelta64` type together with its metadata.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TimeType {
    /// Datetime or timedelta.
    pub kind: TimeKind,
    /// The metadata.
    pub meta: DatetimeMetaData,
}

impl TimeType {
    /// `datetime64` with the given metadata.
    #[inline]
    pub const fn datetime(meta: DatetimeMetaData) -> TimeType {
        TimeType {
            kind: TimeKind::Datetime,
            meta,
        }
    }

    /// `timedelta64` with the given metadata.
    #[inline]
    pub const fn timedelta(meta: DatetimeMetaData) -> TimeType {
        TimeType {
            kind: TimeKind::Timedelta,
            meta,
        }
    }

    /// The type string without a byte order character, for example `"M8[25s]"`.
    pub fn typestr(&self) -> String {
        format!("{}8{}", self.kind.type_char(), self.meta)
    }
}

impl fmt::Display for TimeType {
    /// The dtype name, for example `datetime64[25s]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.kind.type_name(), self.meta)
    }
}

// ---------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------

/// `isspace` in the C locale.
#[inline]
pub(crate) const fn is_c_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

/// Reads like a NUL-terminated C string: past the end there is a zero.
#[inline]
pub(crate) fn byte_at(text: &[u8], index: usize) -> u8 {
    text.get(index).copied().unwrap_or(0)
}

/// `strtol(text + start, &end, 10)` for a 64-bit `long`: skips white space, takes a
/// sign, and saturates. Returns the value and `end`, which equals `start` when there
/// is no number.
pub(crate) fn strtol(text: &[u8], start: usize) -> (i64, usize) {
    let mut pos = start;
    while is_c_space(byte_at(text, pos)) {
        pos += 1;
    }
    let negative = byte_at(text, pos) == b'-';
    if negative || byte_at(text, pos) == b'+' {
        pos += 1;
    }
    let digits_start = pos;
    // Accumulating negatively reaches i64::MIN without a special case.
    let mut value = 0i64;
    while byte_at(text, pos).is_ascii_digit() {
        let digit = i64::from(text[pos] - b'0');
        value = value.saturating_mul(10).saturating_sub(digit);
        pos += 1;
    }
    if pos == digits_start {
        return (0, start);
    }
    (
        if negative {
            value
        } else {
            value.checked_neg().unwrap_or(i64::MAX)
        },
        pos,
    )
}

/// Where a unit came from, which decides the wording of the errors.
#[derive(Clone, Copy)]
enum Origin<'a> {
    /// A bracketed metadata string, given in full.
    Metastr(&'a [u8]),
    /// Anything else.
    Plain,
}

fn unit_error(rest: &[u8], origin: Origin<'_>) -> DatetimeError {
    match origin {
        Origin::Metastr(metastr) => DatetimeError::InvalidUnitInMetastr {
            metastr: c_string(metastr),
        },
        Origin::Plain => DatetimeError::InvalidUnit {
            unit: c_string(rest),
        },
    }
}

/// `parse_datetime_unit_from_string` without a surrounding metadata string: parses a
/// bare unit such as `"us"`.
pub fn parse_datetime_unit_from_string(text: &[u8]) -> Result<DatetimeUnit> {
    DatetimeUnit::from_bytes(text).ok_or_else(|| unit_error(text, Origin::Plain))
}

/// Parses `[num]unit[/den]` in `text[start..end]`. The rest of `text` is visible to
/// the number parser and to the check for the closing bracket, as in C.
fn parse_extended_unit(
    text: &[u8],
    start: usize,
    end: usize,
    origin: Origin<'_>,
) -> Result<DatetimeMetaData> {
    let bad_input = |position: usize| match origin {
        Origin::Metastr(metastr) => DatetimeError::InvalidMetadataString {
            metastr: c_string(metastr),
            position: Some(position),
        },
        Origin::Plain => DatetimeError::InvalidMetadataString {
            metastr: c_string(&text[start..]),
            position: None,
        },
    };

    // An optional integer multiplier.
    let (value, unit_start) = strtol(text, start);
    let num = if unit_start == start {
        1
    } else {
        i32::try_from(value)
            .ok()
            .filter(|&num| num >= 0)
            .ok_or_else(|| bad_input(start))?
    };

    // The unit itself, up to a '/' or the end.
    let mut unit_end = unit_start;
    while unit_end < end && text[unit_end] != b'/' {
        unit_end += 1;
    }
    if unit_end == unit_start {
        return Err(bad_input(unit_start));
    }
    let base = DatetimeUnit::from_bytes(&text[unit_start..unit_end])
        .ok_or_else(|| unit_error(&text[unit_start..], origin))?;
    let meta = DatetimeMetaData { base, num };

    // An optional integer divisor, which must be followed by ']'.
    if unit_end < end {
        let den_start = unit_end + 1;
        let (value, den_end) = strtol(text, den_start);
        if den_end == den_start || byte_at(text, den_end) != b']' {
            return Err(bad_input(den_start));
        }
        // C narrows the `long` to `int` without a check.
        let den = value as i32;
        if den != 1 {
            return divisor_to_multiple(meta, den, origin);
        }
    }
    Ok(meta)
}

/// `parse_datetime_extended_unit_from_string` for text that is not enclosed in
/// brackets, such as `"25s"`.
///
/// NumPy accepts a divisor here only when a `]` follows it, so `"D/3"` is an error.
pub fn parse_datetime_extended_unit_from_string(text: &[u8]) -> Result<DatetimeMetaData> {
    parse_extended_unit(text, 0, text.len(), Origin::Plain)
}

/// `parse_datetime_metadata_from_metastr`: parses the bracketed form `[25s]` or
/// `[D/3]`. The empty string means generic units.
///
/// The multiplier may be zero, and a divisor can turn it negative or, for weeks, into
/// zero years. NumPy lets these through.
pub fn parse_datetime_metadata_from_metastr(metastr: &[u8]) -> Result<DatetimeMetaData> {
    let len = metastr.len();
    let bad_input = |position: Option<usize>| DatetimeError::InvalidMetadataString {
        metastr: c_string(metastr),
        position,
    };

    if len == 0 {
        return Ok(DatetimeMetaData::GENERIC);
    }
    if len < 3 {
        return Err(bad_input(None));
    }
    if metastr[0] != b'[' {
        return Err(bad_input(Some(1)));
    }
    let close = metastr.iter().position(|&byte| byte == b']').unwrap_or(len);
    if close == len || close == 1 {
        return Err(bad_input(Some(close)));
    }
    let meta = parse_extended_unit(metastr, 1, close, Origin::Metastr(metastr))?;
    if close + 1 != len {
        return Err(bad_input(Some(close + 1)));
    }
    Ok(meta)
}

/// `parse_dtype_from_datetime_typestr`: parses `M8[..]`, `m8[..]`, `datetime64[..]`
/// and `timedelta64[..]`.
pub fn parse_dtype_from_datetime_typestr(typestr: &[u8]) -> Result<TimeType> {
    let prefixes: [(&[u8], TimeKind); 4] = [
        (b"m8", TimeKind::Timedelta),
        (b"M8", TimeKind::Datetime),
        (b"timedelta64", TimeKind::Timedelta),
        (b"datetime64", TimeKind::Datetime),
    ];
    for (prefix, kind) in prefixes {
        if let Some(metastr) = typestr.strip_prefix(prefix) {
            let meta = parse_datetime_metadata_from_metastr(metastr)?;
            return Ok(TimeType { kind, meta });
        }
    }
    Err(DatetimeError::InvalidTypestr {
        typestr: c_string(typestr),
    })
}

/// `convert_pyobject_to_datetime_metadata` for `str` and `bytes` (decoded to UTF-8):
/// accepts both `"[25s]"` and `"25s"`.
pub fn convert_string_to_datetime_metadata(text: &[u8]) -> Result<DatetimeMetaData> {
    if text.first() == Some(&b'[') {
        parse_datetime_metadata_from_metastr(text)
    } else {
        parse_datetime_extended_unit_from_string(text)
    }
}

/// `convert_datetime_metadata_tuple_to_datetime_metadata` for a tuple whose items
/// have been converted: `(unit, num)` with `den = None`, or `(unit, num, den, None)`.
///
/// To raise the same error as NumPy when several things are wrong, check in this
/// order: that the object is a tuple ([`DatetimeError::MetadataNotTuple`]), its size
/// ([`DatetimeError::MetadataTupleSize`]), the unit
/// ([`parse_datetime_unit_from_string`]), the conversion of `num` to a C `long`, a
/// size of three ([`DatetimeError::MetadataTupleEvent`]), the event
/// ([`DatetimeError::MetadataTupleEventNotNone`], or
/// [`DatetimeWarning::PickledEvent`](crate::error::DatetimeWarning::PickledEvent) when
/// unpickling an event that differs from 1), the conversion of `den`, and finally
/// this function.
pub fn convert_datetime_metadata_tuple(
    unit: DatetimeUnit,
    num: i64,
    den: Option<i64>,
) -> Result<DatetimeMetaData> {
    // C assigns the `long` values to `int` variables.
    let meta = DatetimeMetaData {
        base: unit,
        num: num as i32,
    };
    let den = den.unwrap_or(1) as i32;
    if meta.num <= 0 || den <= 0 {
        return Err(DatetimeError::MetadataTupleValues);
    }
    if den == 1 {
        return Ok(meta);
    }
    convert_datetime_divisor_to_multiple(meta, den)
}

/// `convert_datetime_divisor_to_multiple` for metadata that did not come from a
/// string: rewrites `unit / den` as a multiple of a finer unit, for example a day
/// divided by 3 as 8 hours.
///
/// NumPy crashes on a divisor of zero. Here it is reported as
/// [`DatetimeError::InvalidDivisor`].
pub fn convert_datetime_divisor_to_multiple(
    meta: DatetimeMetaData,
    den: i32,
) -> Result<DatetimeMetaData> {
    divisor_to_multiple(meta, den, Origin::Plain)
}

fn divisor_to_multiple(
    meta: DatetimeMetaData,
    den: i32,
    origin: Origin<'_>,
) -> Result<DatetimeMetaData> {
    use DatetimeUnit::*;

    // `_multiples_table`. NumPy tries four entries for weeks although only three are
    // initialised; the implicit fourth is zero, which every divisor divides, and
    // names unit number zero. Hence W/11 is "zero years" and not an error.
    let candidates: &[(i32, DatetimeUnit)] = match meta.base {
        Generic => return Err(DatetimeError::GenericDivisor),
        Year => &[(12, Month), (52, Week), (365, Day)],
        Month => &[(4, Week), (30, Day), (720, Hour)],
        Week => &[(7, Day), (168, Hour), (10080, Minute), (0, Year)],
        Day => &[(24, Hour), (1440, Minute), (86400, Second)],
        Hour => &[(60, Minute), (3600, Second)],
        Minute => &[(60, Second), (60000, Millisecond)],
        Second => &[(1000, Millisecond), (1_000_000, Microsecond)],
        Millisecond => &[(1000, Microsecond), (1_000_000, Nanosecond)],
        Microsecond => &[(1000, Nanosecond), (1_000_000, Picosecond)],
        Nanosecond => &[(1000, Picosecond), (1_000_000, Femtosecond)],
        Picosecond => &[(1000, Femtosecond), (1_000_000, Attosecond)],
        Femtosecond => &[(1000, Attosecond)],
        Attosecond => &[],
    };
    for &(count, unit) in candidates {
        if count.checked_rem(den) == Some(0) {
            return Ok(DatetimeMetaData {
                base: unit,
                num: meta.num.wrapping_mul(count / den),
            });
        }
    }
    Err(DatetimeError::InvalidDivisor {
        divisor: den,
        metastr: match origin {
            Origin::Metastr(metastr) => Some(c_string(metastr)),
            Origin::Plain => None,
        },
    })
}

// ---------------------------------------------------------------------------------
// Conversion factors
// ---------------------------------------------------------------------------------

/// `_datetime_factors`: how many of the next finer unit make up one of each unit.
/// Years and months have no fixed length; the entry 3 is the removed business day.
const DATETIME_FACTORS: [u32; 15] = [
    1, 1, 7, 1, 24, 60, 60, 1000, 1000, 1000, 1000, 1000, 1000, 1, 0,
];

/// Any of these bits set in a product counts as overflow. A factor of 1000 is wider than
/// these eight bits, so that the product can wrap first, from minutes to attoseconds for
/// example. In all such cases the wrapped product has one of the bits set as well.
const OVERFLOW_BITS: u64 = 0xff00_0000_0000_0000;

/// `get_datetime_units_factor`: the ratio of two units, or 0 on overflow.
const fn units_factor(coarse: DatetimeUnit, fine: DatetimeUnit) -> u64 {
    let mut factor = 1u64;
    let mut unit = coarse as usize;
    while unit < fine as usize {
        factor = factor.wrapping_mul(DATETIME_FACTORS[unit] as u64);
        if factor & OVERFLOW_BITS != 0 {
            return 0;
        }
        unit += 1;
    }
    factor
}

/// `_uint64_euclidean_gcd`.
const fn gcd(mut x: u64, mut y: u64) -> u64 {
    if x > y {
        (x, y) = (y, x);
    }
    while x != y && y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

/// Days in the 400 year leap year cycle.
const DAYS_PER_400_YEARS: u64 = 97 + 400 * 365;

/// `get_datetime_conversion_factor`: the reduced fraction `(num, denom)` by which to
/// multiply ticks of `src` to get ticks of `dst`.
///
/// Years and months are converted with their average over the 400 year cycle, which is
/// what timedelta casts use. A numerator of zero is possible only if `src.num` is
/// zero; the callers in NumPy treat it as a failure.
pub fn get_datetime_conversion_factor(
    src: &DatetimeMetaData,
    dst: &DatetimeMetaData,
) -> Result<(i64, i64)> {
    use DatetimeUnit::{Day, Generic, Month, Week, Year};

    if src.base == Generic {
        return Ok((1, 1));
    }
    if dst.base == Generic {
        return Err(DatetimeError::SpecificToGeneric);
    }

    let swapped = src.base > dst.base;
    let (coarse, fine) = if swapped {
        (dst.base, src.base)
    } else {
        (src.base, dst.base)
    };

    let (mut num, mut denom) = match (coarse, fine) {
        (a, b) if a == b => (1, 1),
        (Year, Month) => (12, 1),
        (Year, Week) => (DAYS_PER_400_YEARS, 400 * 7),
        (Year, _) => (
            DAYS_PER_400_YEARS.wrapping_mul(units_factor(Day, fine)),
            400,
        ),
        (Month, Week) => (DAYS_PER_400_YEARS, 400 * 12 * 7),
        (Month, _) => (
            DAYS_PER_400_YEARS.wrapping_mul(units_factor(Day, fine)),
            400 * 12,
        ),
        _ => (units_factor(coarse, fine), 1),
    };
    if num == 0 {
        return Err(DatetimeError::ConversionFactorOverflow { coarse, fine });
    }
    if swapped {
        (num, denom) = (denom, num);
    }

    // C multiplies uint64 by int, which sign-extends.
    num = num.wrapping_mul(i64::from(src.num) as u64);
    denom = denom.wrapping_mul(i64::from(dst.num) as u64);

    // Both products are zero only for two zero multipliers, on which NumPy crashes.
    let divisor = gcd(num, denom).max(1);
    Ok(((num / divisor) as i64, (denom / divisor) as i64))
}

/// `datetime_metadata_divides`: whether one tick of `dividend` is a whole number of
/// ticks of `divisor`.
///
/// With `strict_with_nonlinear_units`, years and months divide into nothing but each
/// other. Without, they are taken to divide into every other unit and vice versa.
pub fn datetime_metadata_divides(
    dividend: &DatetimeMetaData,
    divisor: &DatetimeMetaData,
    strict_with_nonlinear_units: bool,
) -> bool {
    use DatetimeUnit::{Month, Year};

    // Generic units convert into anything, but nothing else converts into them.
    if dividend.is_generic() {
        return true;
    }
    if divisor.is_generic() {
        return false;
    }

    let mut num1 = i64::from(dividend.num) as u64;
    let mut num2 = i64::from(divisor.num) as u64;

    if dividend.base != divisor.base {
        match (dividend.base, divisor.base) {
            (Year, Month) => num1 = num1.wrapping_mul(12),
            (Month, Year) => num2 = num2.wrapping_mul(12),
            (Year | Month, _) | (_, Year | Month) => return !strict_with_nonlinear_units,
            _ => {}
        }
        // The factor between years and months is one here, on top of the 12 above.
        if dividend.base > divisor.base {
            num2 = num2.wrapping_mul(units_factor(divisor.base, dividend.base));
            if num2 == 0 {
                return false;
            }
        } else {
            num1 = num1.wrapping_mul(units_factor(dividend.base, divisor.base));
            if num1 == 0 {
                return false;
            }
        }
    }

    // A crude, incomplete check for overflow.
    if num1 & OVERFLOW_BITS != 0 || num2 & OVERFLOW_BITS != 0 {
        return false;
    }
    // NumPy crashes on a divisor with multiplier zero.
    num1.checked_rem(num2) == Some(0)
}

// ---------------------------------------------------------------------------------
// Casting rules
// ---------------------------------------------------------------------------------

/// Whether both units are nonlinear (years, months) or both linear.
#[inline]
fn same_linearity(unit1: DatetimeUnit, unit2: DatetimeUnit) -> bool {
    (unit1 <= DatetimeUnit::Month) == (unit2 <= DatetimeUnit::Month)
}

/// `can_cast_datetime64_units`.
pub fn can_cast_datetime64_units(src: DatetimeUnit, dst: DatetimeUnit, casting: Casting) -> bool {
    let generic = src == DatetimeUnit::Generic || dst == DatetimeUnit::Generic;
    match casting {
        // NumPy does not support 'same_value' here.
        _ if casting.has_same_value_flag() => false,
        Casting::Unsafe => true,
        Casting::SameKind if generic => src == DatetimeUnit::Generic,
        Casting::SameKind => true,
        Casting::Safe if generic => src == DatetimeUnit::Generic,
        Casting::Safe => src <= dst,
        _ => src == dst,
    }
}

/// `can_cast_timedelta64_units`: like the datetime version, with a barrier between
/// years and months on one side and all other units on the other.
pub fn can_cast_timedelta64_units(src: DatetimeUnit, dst: DatetimeUnit, casting: Casting) -> bool {
    let generic = src == DatetimeUnit::Generic || dst == DatetimeUnit::Generic;
    match without_same_value(casting) {
        Casting::Unsafe => true,
        Casting::SameKind if generic => src == DatetimeUnit::Generic,
        Casting::SameKind => same_linearity(src, dst),
        Casting::Safe if generic => src == DatetimeUnit::Generic,
        Casting::Safe => src <= dst && same_linearity(src, dst),
        _ => src == dst,
    }
}

/// Safe casting implies that values are preserved, so NumPy uses it for every rule
/// that has the same-value flag.
fn without_same_value(casting: Casting) -> Casting {
    if casting.has_same_value_flag() {
        Casting::Safe
    } else {
        casting
    }
}

/// `can_cast_datetime64_metadata`.
pub fn can_cast_datetime64_metadata(
    src: &DatetimeMetaData,
    dst: &DatetimeMetaData,
    casting: Casting,
) -> bool {
    match without_same_value(casting) {
        Casting::Unsafe => true,
        Casting::SameKind => can_cast_datetime64_units(src.base, dst.base, Casting::SameKind),
        Casting::Safe => {
            can_cast_datetime64_units(src.base, dst.base, Casting::Safe)
                && datetime_metadata_divides(src, dst, false)
        }
        _ => src == dst,
    }
}

/// `can_cast_timedelta64_metadata`.
pub fn can_cast_timedelta64_metadata(
    src: &DatetimeMetaData,
    dst: &DatetimeMetaData,
    casting: Casting,
) -> bool {
    match without_same_value(casting) {
        Casting::Unsafe => true,
        Casting::SameKind => can_cast_timedelta64_units(src.base, dst.base, Casting::SameKind),
        Casting::Safe => {
            can_cast_timedelta64_units(src.base, dst.base, Casting::Safe)
                && datetime_metadata_divides(src, dst, true)
        }
        _ => src == dst,
    }
}

/// `raise_if_datetime64_metadata_cast_error` and
/// `raise_if_timedelta64_metadata_cast_error`.
pub fn check_metadata_cast(
    kind: TimeKind,
    object: CastSource,
    src: &DatetimeMetaData,
    dst: &DatetimeMetaData,
    casting: Casting,
) -> Result<()> {
    let allowed = match kind {
        TimeKind::Datetime => can_cast_datetime64_metadata(src, dst, casting),
        TimeKind::Timedelta => can_cast_timedelta64_metadata(src, dst, casting),
    };
    if allowed {
        Ok(())
    } else {
        Err(DatetimeError::MetadataCast {
            object,
            src: *src,
            dst: *dst,
            casting,
        })
    }
}

/// `time_to_time_resolve_descriptors`: the casting level of an array cast between two
/// datetime types or two timedelta types, and whether the result can be a view of the
/// same memory (a view offset of zero).
///
/// `same_byte_order` tells whether both dtypes have the same byte order. The integer
/// division in the metric prefix test is NumPy's; it makes for example
/// `M8[2001ms] -> M8[2s]` a no-op view, too.
pub fn time_to_time_casting(
    kind: TimeKind,
    src: &DatetimeMetaData,
    dst: &DatetimeMetaData,
    same_byte_order: bool,
) -> (Casting, bool) {
    let prefix_ratio = match src.base as i32 - dst.base as i32 {
        1 => Some(1000),
        2 => Some(1_000_000),
        3 => Some(1_000_000_000),
        _ => None,
    };
    let same_tick = src == dst
        || (dst.base >= DatetimeUnit::Second
            && prefix_ratio.is_some()
            && src.num.checked_div(dst.num) == prefix_ratio);

    if same_tick {
        if same_byte_order {
            (Casting::No, true)
        } else {
            (Casting::Equiv, false)
        }
    } else if src.is_generic() {
        (Casting::Safe, same_byte_order)
    } else if dst.is_generic() {
        // This cast fails when it is carried out.
        (Casting::Unsafe, false)
    } else if kind == TimeKind::Timedelta && !same_linearity(src.base, dst.base) {
        (Casting::Unsafe, false)
    } else if src.base <= dst.base
        && datetime_metadata_divides(src, dst, kind == TimeKind::Timedelta)
    {
        (Casting::Safe, false)
    } else {
        (Casting::SameKind, false)
    }
}

// ---------------------------------------------------------------------------------
// Promotion
// ---------------------------------------------------------------------------------

/// `compute_datetime_metadata_greatest_common_divisor`: the coarsest metadata in which
/// both arguments are whole numbers.
///
/// Each `strict` flag says that years and months of the respective argument must not
/// be mixed with other units; promotion sets it for timedeltas.
pub fn compute_datetime_metadata_greatest_common_divisor(
    meta1: &DatetimeMetaData,
    meta2: &DatetimeMetaData,
    strict_with_nonlinear_units1: bool,
    strict_with_nonlinear_units2: bool,
) -> Result<DatetimeMetaData> {
    use DatetimeUnit::{Month, Year};

    if meta1.is_generic() {
        return Ok(*meta2);
    }
    if meta2.is_generic() {
        return Ok(*meta1);
    }

    let overflow = || DatetimeError::CommonDivisorOverflow {
        meta1: *meta1,
        meta2: *meta2,
    };
    let mut num1 = i64::from(meta1.num) as u64;
    let mut num2 = i64::from(meta2.num) as u64;
    let mut base = meta1.base;

    if meta1.base != meta2.base {
        // Without the strict flag there is no even factor to apply for years and
        // months, and NumPy goes on with the product of the table entries.
        let strict = match (meta1.base, meta2.base) {
            (Year, Month) => {
                num1 = num1.wrapping_mul(12);
                false
            }
            (Month, Year) => {
                num2 = num2.wrapping_mul(12);
                false
            }
            (Year, _) => strict_with_nonlinear_units1,
            (_, Year) => strict_with_nonlinear_units2,
            (Month, _) => strict_with_nonlinear_units1,
            (_, Month) => strict_with_nonlinear_units2,
            _ => false,
        };
        if strict {
            return Err(DatetimeError::NonlinearUnits {
                meta1: *meta1,
                meta2: *meta2,
            });
        }

        // The finer unit is the common one.
        if meta1.base > meta2.base {
            num2 = num2.wrapping_mul(units_factor(meta2.base, meta1.base));
            if num2 == 0 {
                return Err(overflow());
            }
        } else {
            base = meta2.base;
            num1 = num1.wrapping_mul(units_factor(meta1.base, meta2.base));
            if num1 == 0 {
                return Err(overflow());
            }
        }
    }

    match i32::try_from(gcd(num1, num2)) {
        Ok(num) if num > 0 => Ok(DatetimeMetaData { base, num }),
        _ => Err(overflow()),
    }
}

/// `datetime_type_promotion`: the common type of two time types. It is a datetime if
/// either operand is one.
pub fn datetime_type_promotion(type1: &TimeType, type2: &TimeType) -> Result<TimeType> {
    let kind = if type1.kind == TimeKind::Datetime || type2.kind == TimeKind::Datetime {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    };
    let meta = compute_datetime_metadata_greatest_common_divisor(
        &type1.meta,
        &type2.meta,
        type1.kind == TimeKind::Timedelta,
        type2.kind == TimeKind::Timedelta,
    )?;
    Ok(TimeType { kind, meta })
}

#[cfg(test)]
mod tests {
    use super::*;
    use DatetimeUnit::*;

    fn meta(text: &str) -> DatetimeMetaData {
        parse_datetime_metadata_from_metastr(text.as_bytes()).unwrap()
    }

    fn meta_error(text: &str) -> String {
        parse_datetime_metadata_from_metastr(text.as_bytes())
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn strtol_matches_c() {
        assert_eq!(strtol(b"12ab", 0), (12, 2));
        assert_eq!(strtol(b" \t-7", 0), (-7, 4));
        assert_eq!(strtol(b"  x", 0), (0, 0));
        assert_eq!(strtol(b"+", 0), (0, 0));
        assert_eq!(strtol(b"9223372036854775807", 0), (i64::MAX, 19));
        assert_eq!(strtol(b"9223372036854775808", 0), (i64::MAX, 19));
        assert_eq!(strtol(b"-9223372036854775808", 0), (i64::MIN, 20));
        assert_eq!(strtol(b"-9223372036854775809", 0), (i64::MIN, 20));
        assert_eq!(strtol(b"D/3]", 2), (3, 3));
    }

    #[test]
    fn metadata_strings() {
        assert_eq!(meta("[25s]"), DatetimeMetaData::new(Second, 25));
        assert_eq!(meta("[μs]"), DatetimeMetaData::unit(Microsecond));
        assert_eq!(meta(""), DatetimeMetaData::GENERIC);
        assert_eq!(meta("[generic]"), DatetimeMetaData::GENERIC);
        // The multiplier of generic units is kept but never shown.
        assert_eq!(meta("[7generic]").num, 7);
        assert_eq!(meta("[7generic]").to_string(), "");
        assert_eq!(meta("[7generic]").to_metastr(true), "generic");
        assert_eq!(meta("[ 5D]"), DatetimeMetaData::new(Day, 5));
        assert_eq!(meta("[25s]").to_metastr(true), "25s");
        assert_eq!(meta("[s]").to_metastr(true), "s");
        assert_eq!(meta("[1s]").to_metastr(false), "[s]");
        assert_eq!(meta("[25s]").datetime_data(), ("s", 25));
    }

    #[test]
    fn metadata_string_errors() {
        assert_eq!(meta_error("[]"), "Invalid datetime metadata string \"[]\"");
        assert_eq!(
            meta_error("(D)"),
            "Invalid datetime metadata string \"(D)\" at position 1"
        );
        assert_eq!(
            meta_error("[7D"),
            "Invalid datetime metadata string \"[7D\" at position 3"
        );
        assert_eq!(
            meta_error("[D]x"),
            "Invalid datetime metadata string \"[D]x\" at position 3"
        );
        assert_eq!(
            meta_error("[-5D]"),
            "Invalid datetime metadata string \"[-5D]\" at position 1"
        );
        assert_eq!(
            meta_error("[7]"),
            "Invalid datetime metadata string \"[7]\" at position 2"
        );
        assert_eq!(
            meta_error("[D/x]"),
            "Invalid datetime metadata string \"[D/x]\" at position 3"
        );
        assert_eq!(
            meta_error("[YY]"),
            "Invalid datetime unit in metadata string \"[YY]\""
        );
        assert_eq!(
            parse_datetime_extended_unit_from_string(b"5YY/3")
                .unwrap_err()
                .to_string(),
            "Invalid datetime unit \"YY/3\" in metadata"
        );
        assert_eq!(
            parse_datetime_extended_unit_from_string(b"D/3")
                .unwrap_err()
                .to_string(),
            "Invalid datetime metadata string \"D/3\""
        );
    }

    #[test]
    fn divisors_from_the_numpy_tests() {
        for (divided, multiple) in [
            ("[Y/12]", "[M]"),
            ("[Y/4]", "[3M]"),
            ("[3Y/12]", "[3M]"),
            ("[M/30]", "[D]"),
            ("[M/2]", "[2W]"),
            ("[3M/15]", "[6D]"),
            ("[W/7]", "[D]"),
            ("[3W/7]", "[3D]"),
            ("[W/14]", "[12h]"),
            ("[5W/7]", "[5D]"),
            ("[D/12]", "[2h]"),
            ("[D/120]", "[12m]"),
            ("[3D/120]", "[36m]"),
            ("[h/30]", "[2m]"),
            ("[3h/300]", "[36s]"),
            ("[m/30]", "[2s]"),
            ("[3m/300]", "[600ms]"),
            ("[s/100]", "[10ms]"),
            ("[2s/10000]", "[200us]"),
            ("[fs/100]", "[10as]"),
            ("[2fs/1000]", "[2as]"),
            ("[D/1]", "[D]"),
        ] {
            assert_eq!(meta(divided), meta(multiple), "{divided}");
        }
        for (text, message) in [
            (
                "[fs/10000]",
                "divisor (10000) is not a multiple of a lower-unit in datetime metadata \
                 \"[fs/10000]\"",
            ),
            (
                "[as/10]",
                "divisor (10) is not a multiple of a lower-unit in datetime metadata \"[as/10]\"",
            ),
            ("[generic/2]", "Can't use 'den' divisor with generic units"),
        ] {
            assert_eq!(meta_error(text), message);
        }
    }

    #[test]
    fn type_strings() {
        let parsed = parse_dtype_from_datetime_typestr(b"timedelta64[25us]").unwrap();
        assert_eq!(parsed.typestr(), "m8[25us]");
        assert_eq!(parsed.to_string(), "timedelta64[25us]");
        assert_eq!(
            parse_dtype_from_datetime_typestr(b"M8").unwrap(),
            TimeType::datetime(DatetimeMetaData::GENERIC)
        );
        assert_eq!(
            parse_dtype_from_datetime_typestr(b"i8")
                .unwrap_err()
                .to_string(),
            "Invalid datetime typestr \"i8\""
        );
    }

    #[test]
    fn metadata_tuples() {
        assert_eq!(
            convert_datetime_metadata_tuple(Millisecond, 5, None),
            Ok(DatetimeMetaData::new(Millisecond, 5))
        );
        assert_eq!(
            convert_datetime_metadata_tuple(Day, 1, Some(3)),
            Ok(DatetimeMetaData::new(Hour, 8))
        );
        assert_eq!(
            convert_datetime_metadata_tuple(Day, 0, None),
            Err(DatetimeError::MetadataTupleValues)
        );
        // The values pass through a C int.
        assert_eq!(
            convert_datetime_metadata_tuple(Day, (1 << 32) + 2, None),
            Ok(DatetimeMetaData::new(Day, 2))
        );
        assert_eq!(
            convert_datetime_metadata_tuple(Day, 1, Some(7))
                .unwrap_err()
                .to_string(),
            "divisor (7) is not a multiple of a lower-unit in datetime metadata"
        );
    }

    #[test]
    fn conversion_factors() {
        let factor = |src, dst| get_datetime_conversion_factor(&meta(src), &meta(dst)).unwrap();
        assert_eq!(factor("[h]", "[25s]"), (144, 1));
        assert_eq!(factor("[25s]", "[h]"), (1, 144));
        assert_eq!(factor("[Y]", "[M]"), (12, 1));
        assert_eq!(factor("[M]", "[Y]"), (1, 12));
        // 365.2425 days
        assert_eq!(factor("[Y]", "[D]"), (146_097, 400));
        assert_eq!(factor("[Y]", "[W]"), (20_871, 400));
        assert_eq!(factor("[M]", "[W]"), (6957, 1600));
        assert_eq!(factor("[M]", "[D]"), (48_699, 1600));
        assert_eq!(factor("", "[D]"), (1, 1));
        assert_eq!(
            get_datetime_conversion_factor(&meta("[D]"), &meta("")),
            Err(DatetimeError::SpecificToGeneric)
        );
        assert_eq!(
            get_datetime_conversion_factor(&meta("[as]"), &meta("[D]"))
                .unwrap_err()
                .to_string(),
            "Integer overflow while computing the conversion factor between NumPy datetime units \
             D and as"
        );
    }

    /// The product is limited to 56 bits, and wraps around without being missed.
    #[test]
    fn unit_factors() {
        for (index, &coarse) in DatetimeUnit::ALL.iter().enumerate() {
            for &fine in &DatetimeUnit::ALL[index..] {
                let exact: u128 = DATETIME_FACTORS[coarse as usize..fine as usize]
                    .iter()
                    .map(|&factor| u128::from(factor))
                    .product();
                let expected = if exact < 1 << 56 { exact as u64 } else { 0 };
                assert_eq!(units_factor(coarse, fine), expected, "{coarse} {fine}");
            }
        }
        // 6e19 is more than 64 bits.
        assert_eq!(
            get_datetime_conversion_factor(&meta("[m]"), &meta("[as]"))
                .unwrap_err()
                .to_string(),
            "Integer overflow while computing the conversion factor between NumPy datetime units \
             m and as"
        );
    }

    #[test]
    fn common_divisors() {
        let common = |a, b| {
            compute_datetime_metadata_greatest_common_divisor(&meta(a), &meta(b), true, true)
        };
        assert_eq!(common("[2D]", "[8h]"), Ok(meta("[8h]")));
        assert_eq!(common("[3s]", "[2s]"), Ok(meta("[s]")));
        assert_eq!(common("", "[3s]"), Ok(meta("[3s]")));
        assert_eq!(common("[2Y]", "[8M]"), Ok(meta("[8M]")));
        assert_eq!(
            common("[Y]", "[D]").unwrap_err().to_string(),
            "Cannot get a common metadata divisor for Numpy datetime metadata [Y] and [D] because \
             they have incompatible nonlinear base time units."
        );
        assert_eq!(
            common("[W]", "[fs]").unwrap_err().to_string(),
            "Integer overflow getting a common metadata divisor for NumPy datetime metadata [W] \
             and [fs]."
        );
    }

    #[test]
    fn zero_multipliers_do_not_crash() {
        let zero = meta("[0D]");
        assert_eq!(zero.num, 0);
        assert!(!datetime_metadata_divides(&meta("[D]"), &zero, false));
        assert_eq!(get_datetime_conversion_factor(&zero, &zero), Ok((0, 0)),);
        assert_eq!(
            time_to_time_casting(TimeKind::Datetime, &meta("[1000ms]"), &meta("[0s]"), true).0,
            Casting::SameKind
        );
        assert!(convert_datetime_divisor_to_multiple(meta("[D]"), 0).is_err());
    }

    #[test]
    fn casting_levels() {
        let level = |kind, a, b| time_to_time_casting(kind, &meta(a), &meta(b), true);
        use TimeKind::{Datetime, Timedelta};
        assert_eq!(level(Datetime, "[M]", "[D]"), (Casting::Safe, false));
        assert_eq!(level(Timedelta, "[M]", "[D]"), (Casting::Unsafe, false));
        assert_eq!(level(Datetime, "[7h]", "[3h]"), (Casting::SameKind, false));
        assert_eq!(level(Datetime, "[6h]", "[3h]"), (Casting::Safe, false));
        assert_eq!(level(Datetime, "[7000ms]", "[7s]"), (Casting::No, true));
        assert_eq!(level(Datetime, "[2001ms]", "[2s]"), (Casting::No, true));
        assert_eq!(level(Datetime, "", "[2s]"), (Casting::Safe, true));
        assert_eq!(level(Datetime, "[2s]", ""), (Casting::Unsafe, false));
        assert_eq!(
            time_to_time_casting(Datetime, &meta("[s]"), &meta("[s]"), false),
            (Casting::Equiv, false)
        );
    }
}
