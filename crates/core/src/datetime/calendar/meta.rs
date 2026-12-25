//! Units and metadata of `datetime64`/`timedelta64` (`multiarray/datetime.c`): names,
//! parsing, conversion factors, common divisors and casting rules.

use super::text::{at, shown, strtol};
use crate::args::Casting;
use crate::dtype::{DType, DateTimeMeta, DateTimeUnit};
use crate::error::Result;
use crate::{bail, err};

use DateTimeUnit as Unit;

/// Text of the `DeprecationWarning` NumPy issues whenever a value with generic units
/// is created from something other than a timedelta with units.
pub const GENERIC_UNIT_DEPRECATION: &str = "The 'generic' unit for NumPy timedelta is \
    deprecated, and will raise an error in the future. This includes implicit conversion of \
    bare integers (e.g. `+ 1`). Please use a specific unit instead.";

/// How many of the next smaller unit make one unit, indexed by unit number. Years and
/// months have no fixed length and count as 1; number 3 was the business day of old
/// versions.
const NEXT_UNIT_FACTORS: [u64; 14] =
    [1, 1, 7, 1, 24, 60, 60, 1000, 1000, 1000, 1000, 1000, 1000, 1];

/// NumPy's crude overflow detection: a factor may not use the top eight bits.
const TOP_BITS: u64 = 0xff00_0000_0000_0000;

/// Days in the 400 year cycle of the Gregorian calendar.
const DAYS_PER_400_YEARS: u64 = 97 + 400 * 365;

impl DateTimeUnit {
    /// All units from the longest to the shortest, then `Generic`.
    pub const ALL: [DateTimeUnit; 14] = [
        Unit::Y,
        Unit::M,
        Unit::W,
        Unit::D,
        Unit::H,
        Unit::Min,
        Unit::S,
        Unit::Ms,
        Unit::Us,
        Unit::Ns,
        Unit::Ps,
        Unit::Fs,
        Unit::As,
        Unit::Generic,
    ];

    /// NumPy's name of the unit: `Y`, `M`, `W`, `D`, `h`, `m`, `s`, `ms`, ..., `generic`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Unit::Y => "Y",
            Unit::M => "M",
            Unit::W => "W",
            Unit::D => "D",
            Unit::H => "h",
            Unit::Min => "m",
            Unit::S => "s",
            Unit::Ms => "ms",
            Unit::Us => "us",
            Unit::Ns => "ns",
            Unit::Ps => "ps",
            Unit::Fs => "fs",
            Unit::As => "as",
            Unit::Generic => "generic",
        }
    }

    /// The unit with this name, given as UTF-8; microseconds may be spelled `μs`.
    pub fn from_name(name: &[u8]) -> Option<DateTimeUnit> {
        if name == "\u{3bc}s".as_bytes() {
            return Some(Unit::Us);
        }
        Unit::ALL.into_iter().find(|u| u.as_str().as_bytes() == name)
    }

    /// Parse a unit name (`parse_datetime_unit_from_string`). `metastr` is the metadata
    /// string the name comes from, which the `TypeError` then quotes.
    pub fn parse(name: &[u8], metastr: Option<&[u8]>) -> Result<DateTimeUnit> {
        Unit::from_name(name).ok_or_else(|| match metastr {
            None => err!(Type, "Invalid datetime unit \"{}\" in metadata", shown(name)),
            Some(m) => err!(Type, "Invalid datetime unit in metadata string \"{}\"", shown(m)),
        })
    }

    /// Years and months: units without a fixed length.
    const fn is_nonlinear(self) -> bool {
        matches!(self, Unit::Y | Unit::M)
    }

    /// The unit `steps` places further down to the shortest one.
    fn smaller(self, steps: usize) -> Option<DateTimeUnit> {
        let i = Unit::ALL.iter().position(|&u| u == self)? + steps;
        Unit::ALL.get(i).copied().filter(|&u| u != Unit::Generic)
    }
}

impl DateTimeMeta {
    /// Text of the metadata as in a dtype name (`metastr_to_unicode`): `[25s]`, `[D]`
    /// and nothing for generic units; without brackets `25s`, `D`, `generic`.
    pub fn metastr(&self, skip_brackets: bool) -> String {
        let unit = self.base.as_str();
        match (self.base, skip_brackets, self.num) {
            (Unit::Generic, true, _) => unit.to_owned(),
            (Unit::Generic, false, _) => String::new(),
            (_, true, 1) => unit.to_owned(),
            (_, false, 1) => format!("[{unit}]"),
            (_, true, num) => format!("{num}{unit}"),
            (_, false, num) => format!("[{num}{unit}]"),
        }
    }

    /// Equality of dtypes: the multiplier of generic units does not count.
    pub fn is_equivalent(&self, other: &DateTimeMeta) -> bool {
        self == other || (self.base == Unit::Generic && other.base == Unit::Generic)
    }

    /// Parse a unit argument such as `"25s"`, `"generic"` or `"[us/100]"`
    /// (`convert_pyobject_to_datetime_metadata`).
    pub fn parse(text: &[u8]) -> Result<DateTimeMeta> {
        if text.first() == Some(&b'[') {
            DateTimeMeta::parse_metastr(text)
        } else {
            parse_extended_unit(text, text.len(), 0, false)
        }
    }

    /// Parse what follows `M8` in a type string (`parse_datetime_metadata_from_metastr`):
    /// nothing for generic units, or an extended unit in brackets.
    pub fn parse_metastr(text: &[u8]) -> Result<DateTimeMeta> {
        if text.is_empty() {
            return Ok(DateTimeMeta::GENERIC);
        }
        if text.len() < 3 || text[0] != b'[' {
            // NumPy steps over a wrong first character only if the length is right.
            return Err(bad_metastr(text, (text.len() >= 3).then_some(1)));
        }
        let end = text.iter().position(|&c| c == b']').unwrap_or(text.len());
        if end == text.len() || end == 1 {
            return Err(bad_metastr(text, Some(end)));
        }
        let meta = parse_extended_unit(text, end, 1, true)?;
        if end + 1 != text.len() {
            return Err(bad_metastr(text, Some(end + 1)));
        }
        Ok(meta)
    }

    /// Metadata from the tuple forms `(unit, num)` and `(unit, num, den, None)`; `den`
    /// is 1 for the first. The numbers wrap to C `int` as in NumPy.
    pub fn from_tuple(unit: &[u8], num: i64, den: i64) -> Result<DateTimeMeta> {
        let meta = DateTimeMeta::new(Unit::parse(unit, None)?, num as i32);
        let den = den as i32;
        if meta.num <= 0 || den <= 0 {
            bail!(Type, "Invalid tuple values for tuple to NumPy datetime metadata conversion");
        }
        if den == 1 { Ok(meta) } else { meta.divide(den, None) }
    }

    /// Express `1/den` of this duration as a multiple of a shorter unit
    /// (`convert_datetime_divisor_to_multiple`), so that `[s/100]` becomes `[10ms]`.
    ///
    /// `metastr` is quoted in the `ValueError` for impossible divisors. Dividing weeks by
    /// a number that fits no shorter unit gives `[0Y]`, a quirk of NumPy's tables.
    pub fn divide(self, den: i32, metastr: Option<&[u8]>) -> Result<DateTimeMeta> {
        // Attoseconds have nothing below them.
        let decimal: [_; 2] = std::array::from_fn(|i| {
            self.base.smaller(i + 1).map(|unit| (1000i32.pow(i as u32 + 1), unit))
        });
        // Days, months and years use average lengths here.
        let candidates: &[Option<(i32, Unit)>] = match self.base {
            Unit::Generic => bail!(Value, "Can't use 'den' divisor with generic units"),
            Unit::Y => &[Some((12, Unit::M)), Some((52, Unit::W)), Some((365, Unit::D))],
            Unit::M => &[Some((4, Unit::W)), Some((30, Unit::D)), Some((720, Unit::H))],
            Unit::W => &[
                Some((7, Unit::D)),
                Some((168, Unit::H)),
                Some((10080, Unit::Min)),
                Some((0, Unit::Y)),
            ],
            Unit::D => &[Some((24, Unit::H)), Some((1440, Unit::Min)), Some((86400, Unit::S))],
            Unit::H => &[Some((60, Unit::Min)), Some((3600, Unit::S))],
            Unit::Min => &[Some((60, Unit::S)), Some((60000, Unit::Ms))],
            _ => &decimal,
        };
        candidates
            .iter()
            .flatten()
            // NumPy crashes for a zero divisor.
            .find(|(n, _)| den != 0 && n % den == 0)
            .map(|&(n, unit)| DateTimeMeta::new(unit, self.num.wrapping_mul(n / den)))
            .ok_or_else(|| {
                let quoted = metastr.map_or(String::new(), |m| format!(" \"{}\"", shown(m)));
                err!(
                    Value,
                    "divisor ({den}) is not a multiple of a lower-unit in datetime metadata{quoted}"
                )
            })
    }

    /// The multiplier as an unsigned factor. NumPy lets odd strings such as `[s/-10]`
    /// through, whose negative multipliers wrap here.
    fn unsigned_num(&self) -> u64 {
        i64::from(self.num) as u64
    }
}

fn bad_metastr(text: &[u8], position: Option<usize>) -> crate::Error {
    let text = shown(text);
    match position {
        Some(p) => err!(Type, "Invalid datetime metadata string \"{text}\" at position {p}"),
        None => err!(Type, "Invalid datetime metadata string \"{text}\""),
    }
}

/// Parse `[num]unit[/den]` between `start` and `end`
/// (`parse_datetime_extended_unit_from_string`). The number after a slash must be
/// followed by `]`, even without an opening bracket.
fn parse_extended_unit(
    text: &[u8],
    end: usize,
    start: usize,
    is_metastr: bool,
) -> Result<DateTimeMeta> {
    let bad = |position| bad_metastr(text, is_metastr.then_some(position));
    let metastr = is_metastr.then_some(text);

    let (value, unit_start) = strtol(text, start);
    let num = if unit_start == start {
        1
    } else {
        i32::try_from(value).ok().filter(|&n| n >= 0).ok_or_else(|| bad(start))?
    };
    let mut unit_end = unit_start;
    while unit_end < end && text[unit_end] != b'/' {
        unit_end += 1;
    }
    if unit_end == unit_start {
        return Err(bad(unit_start));
    }
    // Without a metadata string NumPy quotes everything from the unit on.
    let unit = Unit::from_name(&text[unit_start..unit_end])
        .map_or_else(|| Unit::parse(&text[unit_start..], metastr), Ok)?;
    let meta = DateTimeMeta::new(unit, num);
    if unit_end >= end {
        return Ok(meta);
    }
    let den_start = unit_end + 1;
    let (den, den_end) = strtol(text, den_start);
    if den_end == den_start || at(text, den_end) != b']' {
        return Err(bad(den_start));
    }
    // NumPy does not range-check the divisor, it only truncates it.
    let den = den as i32;
    if den == 1 { Ok(meta) } else { meta.divide(den, metastr) }
}

/// Parse a complete type string (`parse_dtype_from_datetime_typestr`): `M8`, `m8`,
/// `datetime64` or `timedelta64` followed by optional metadata.
pub fn parse_datetime_typestr(typestr: &[u8]) -> Result<DType> {
    for (prefix, make) in [
        ("m8", DType::timedelta as fn(DateTimeMeta) -> DType),
        ("M8", DType::datetime),
        ("timedelta64", DType::timedelta),
        ("datetime64", DType::datetime),
    ] {
        if let Some(rest) = typestr.strip_prefix(prefix.as_bytes()) {
            return Ok(make(DateTimeMeta::parse_metastr(rest)?));
        }
    }
    bail!(Type, "Invalid datetime typestr \"{}\"", shown(typestr))
}

/// Number of `little` units in one `big` unit, or 0 if that needs more than 56 bits.
/// `big` must not be shorter than `little` and `little` must not be generic. Years and
/// months count as one week.
fn units_factor(big: Unit, little: Unit) -> u64 {
    let mut factor = 1u64;
    for f in &NEXT_UNIT_FACTORS[big as usize..little as usize] {
        // The last step may exceed 64 bits, which NumPy does not notice.
        factor = factor.wrapping_mul(*f);
        if factor & TOP_BITS != 0 {
            return 0;
        }
    }
    factor
}

fn gcd(mut x: u64, mut y: u64) -> u64 {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

/// The fraction `(num, denom)` that converts values with `src` metadata to `dst`
/// (`get_datetime_conversion_factor`), in lowest terms.
///
/// Years and months convert to other units with their average length. Fails with
/// `ValueError` when going from specific to generic units and with `OverflowError` when the
/// factor is too large.
pub fn conversion_factor(src: DateTimeMeta, dst: DateTimeMeta) -> Result<(i64, i64)> {
    if src.base == Unit::Generic {
        return Ok((1, 1));
    }
    if dst.base == Unit::Generic {
        bail!(
            Value,
            "Cannot convert from specific units to generic units in NumPy datetimes or timedeltas"
        );
    }
    let (big, little) = (src.base.min(dst.base), src.base.max(dst.base));
    let (mut num, mut denom) = match (big, little) {
        _ if big == little => (1, 1),
        (Unit::Y, Unit::M) => (12, 1),
        (Unit::Y, Unit::W) => (DAYS_PER_400_YEARS, 400 * 7),
        (Unit::M, Unit::W) => (DAYS_PER_400_YEARS, 400 * 12 * 7),
        (Unit::Y, _) => (DAYS_PER_400_YEARS.wrapping_mul(units_factor(Unit::D, little)), 400),
        (Unit::M, _) => (DAYS_PER_400_YEARS.wrapping_mul(units_factor(Unit::D, little)), 400 * 12),
        _ => (units_factor(big, little), 1),
    };
    if num == 0 {
        bail!(
            Overflow,
            "Integer overflow while computing the conversion factor between NumPy datetime units \
             {} and {}",
            big.as_str(),
            little.as_str()
        );
    }
    if src.base > dst.base {
        std::mem::swap(&mut num, &mut denom);
    }
    num = num.wrapping_mul(src.unsigned_num());
    denom = denom.wrapping_mul(dst.unsigned_num());
    if num == 0 || denom == 0 {
        // Only odd strings such as `[0s]` lead here. NumPy crashes or raises SystemError.
        bail!(
            Value,
            "Cannot convert between NumPy datetime metadata {} and {}",
            src.metastr(false),
            dst.metastr(false)
        );
    }
    let gcd = gcd(num, denom);
    Ok(((num / gcd) as i64, (denom / gcd) as i64))
}

/// Is `dividend` a whole number of `divisor`s (`datetime_metadata_divides`)?
///
/// `strict` rejects conversions between years or months and other units; otherwise they
/// count as divisible. Generic units divide by everything.
pub fn metadata_divides(dividend: DateTimeMeta, divisor: DateTimeMeta, strict: bool) -> bool {
    if dividend.base == Unit::Generic {
        return true;
    }
    if divisor.base == Unit::Generic {
        return false;
    }
    let (mut num1, mut num2) = (dividend.unsigned_num(), divisor.unsigned_num());
    let (a, b) = (dividend.base, divisor.base);
    if a != b {
        let factor = match (a.min(b), a.max(b)) {
            (Unit::Y, Unit::M) => 12,
            (big, little) if big.is_nonlinear() || little.is_nonlinear() => return !strict,
            (big, little) => units_factor(big, little),
        };
        let scaled = if a > b { &mut num2 } else { &mut num1 };
        *scaled = scaled.wrapping_mul(factor);
        if *scaled == 0 {
            return false;
        }
    }
    // NumPy crashes for the multiplier 0 of strings such as `[0s]`.
    num1 & TOP_BITS == 0 && num2 & TOP_BITS == 0 && num2 != 0 && num1.is_multiple_of(num2)
}

/// The coarsest metadata that can represent both arguments exactly
/// (`compute_datetime_metadata_greatest_common_divisor`).
///
/// `strict1` and `strict2` (set for timedeltas) forbid combining years or months of the
/// respective argument with other units, which is a `TypeError`. Raises `OverflowError` if
/// the result needs a multiplier beyond C `int`.
pub fn metadata_gcd(
    meta1: DateTimeMeta,
    meta2: DateTimeMeta,
    strict1: bool,
    strict2: bool,
) -> Result<DateTimeMeta> {
    if meta1.base == Unit::Generic {
        return Ok(meta2);
    }
    if meta2.base == Unit::Generic {
        return Ok(meta1);
    }
    let overflow = || {
        err!(
            Overflow,
            "Integer overflow getting a common metadata divisor for NumPy datetime metadata {} \
             and {}.",
            meta1.metastr(false),
            meta2.metastr(false)
        )
    };
    let (mut num1, mut num2) = (meta1.unsigned_num(), meta2.unsigned_num());
    let base = meta1.base.max(meta2.base);
    if meta1.base != meta2.base {
        let incompatible = match (meta1.base, meta2.base) {
            (Unit::Y, Unit::M) => {
                num1 = num1.wrapping_mul(12);
                false
            }
            (Unit::M, Unit::Y) => {
                num2 = num2.wrapping_mul(12);
                false
            }
            (Unit::Y, _) => strict1,
            (_, Unit::Y) => strict2,
            (Unit::M, _) => strict1,
            (_, Unit::M) => strict2,
            _ => false,
        };
        if incompatible {
            bail!(
                Type,
                "Cannot get a common metadata divisor for Numpy datetime metadata {} and {} \
                 because they have incompatible nonlinear base time units.",
                meta1.metastr(false),
                meta2.metastr(false)
            );
        }
        let scaled = if meta1.base > meta2.base { &mut num2 } else { &mut num1 };
        *scaled = scaled.wrapping_mul(units_factor(meta1.base.min(meta2.base), base));
        if *scaled == 0 {
            return Err(overflow());
        }
    }
    match i32::try_from(gcd(num1, num2)) {
        Ok(num) if num > 0 => Ok(DateTimeMeta::new(base, num)),
        _ => Err(overflow()),
    }
}

/// Promotion of two datetime or timedelta dtypes (`datetime_type_promotion`): a datetime
/// if either is one, with the common metadata.
pub fn promote_datetime_types(
    (meta1, is_timedelta1): (DateTimeMeta, bool),
    (meta2, is_timedelta2): (DateTimeMeta, bool),
) -> Result<DType> {
    let meta = metadata_gcd(meta1, meta2, is_timedelta1, is_timedelta2)?;
    Ok(if is_timedelta1 && is_timedelta2 { DType::timedelta(meta) } else { DType::datetime(meta) })
}

/// May generic units take part in this cast? Only as its source.
fn generic_rule(src: Unit, dst: Unit) -> Option<bool> {
    (src == Unit::Generic || dst == Unit::Generic).then_some(src == Unit::Generic)
}

/// Casting rule between units of `datetime64` (`can_cast_datetime64_units`). `same_value`
/// is always refused.
pub fn can_cast_datetime64_units(src: DateTimeUnit, dst: DateTimeUnit, casting: Casting) -> bool {
    match casting {
        Casting::SameValue => false,
        Casting::Unsafe => true,
        Casting::SameKind => generic_rule(src, dst).unwrap_or(true),
        Casting::Safe => generic_rule(src, dst).unwrap_or(src <= dst),
        Casting::No | Casting::Equiv => src == dst,
    }
}

/// Casting rule between units of `timedelta64` (`can_cast_timedelta64_units`). Unlike for
/// datetimes only `unsafe` crosses from years and months to other units or back.
pub fn can_cast_timedelta64_units(src: DateTimeUnit, dst: DateTimeUnit, casting: Casting) -> bool {
    let same_side = src.is_nonlinear() == dst.is_nonlinear();
    match casting {
        Casting::Unsafe => true,
        Casting::SameKind => generic_rule(src, dst).unwrap_or(same_side),
        Casting::Safe | Casting::SameValue => {
            generic_rule(src, dst).unwrap_or(src <= dst && same_side)
        }
        Casting::No | Casting::Equiv => src == dst,
    }
}

/// Casting rule between metadata of `datetime64` (`can_cast_datetime64_metadata`).
pub fn can_cast_datetime64_metadata(
    src: DateTimeMeta,
    dst: DateTimeMeta,
    casting: Casting,
) -> bool {
    match casting {
        Casting::Unsafe => true,
        Casting::SameKind => can_cast_datetime64_units(src.base, dst.base, casting),
        Casting::Safe | Casting::SameValue => {
            can_cast_datetime64_units(src.base, dst.base, Casting::Safe)
                && metadata_divides(src, dst, false)
        }
        Casting::No | Casting::Equiv => src == dst,
    }
}

/// Casting rule between metadata of `timedelta64` (`can_cast_timedelta64_metadata`).
pub fn can_cast_timedelta64_metadata(
    src: DateTimeMeta,
    dst: DateTimeMeta,
    casting: Casting,
) -> bool {
    match casting {
        Casting::Unsafe => true,
        Casting::SameKind => can_cast_timedelta64_units(src.base, dst.base, casting),
        Casting::Safe | Casting::SameValue => {
            can_cast_timedelta64_units(src.base, dst.base, Casting::Safe)
                && metadata_divides(src, dst, true)
        }
        Casting::No | Casting::Equiv => src == dst,
    }
}

fn check_cast(
    allowed: bool,
    object_type: &str,
    src: DateTimeMeta,
    dst: DateTimeMeta,
    casting: Casting,
) -> Result<()> {
    if allowed {
        return Ok(());
    }
    bail!(
        Type,
        "Cannot cast {object_type} from metadata {} to {} according to the rule '{casting}'",
        src.metastr(false),
        dst.metastr(false)
    )
}

/// [`can_cast_datetime64_metadata`] or NumPy's `TypeError`. `object_type` names the object
/// that is converted, for example `datetime.date object`; NumPy says
/// `NumPy timedelta64 scalar` even for datetime scalars.
pub fn check_datetime64_metadata_cast(
    object_type: &str,
    src: DateTimeMeta,
    dst: DateTimeMeta,
    casting: Casting,
) -> Result<()> {
    let allowed = can_cast_datetime64_metadata(src, dst, casting);
    check_cast(allowed, object_type, src, dst, casting)
}

/// [`can_cast_timedelta64_metadata`] or NumPy's `TypeError`.
pub fn check_timedelta64_metadata_cast(
    object_type: &str,
    src: DateTimeMeta,
    dst: DateTimeMeta,
    casting: Casting,
) -> Result<()> {
    let allowed = can_cast_timedelta64_metadata(src, dst, casting);
    check_cast(allowed, object_type, src, dst, casting)
}

/// How safe a cast between two datetime dtypes or two timedelta dtypes is, and whether the
/// memory can be viewed instead of converted (`time_to_time_resolve_descriptors`). This,
/// not `can_cast_*_metadata`, answers `np.can_cast` and guards array casts.
///
/// `same_byteorder` tells whether both dtypes store bytes in the same order.
pub fn time_cast_level(
    src: DateTimeMeta,
    dst: DateTimeMeta,
    is_timedelta: bool,
    same_byteorder: bool,
) -> (Casting, bool) {
    // `[1000ms]` and `[s]` are the same thing. NumPy compares truncated quotients, so
    // `[2001ms]` and `[2s]` also pass.
    let steps = (src.base as i32) - (dst.base as i32);
    let is_metric_prefix = dst.base >= Unit::S
        && dst.num != 0
        && (1..=3).contains(&steps)
        && src.num.wrapping_div(dst.num) == 1000i32.pow(steps as u32);
    if src == dst || is_metric_prefix {
        return (if same_byteorder { Casting::No } else { Casting::Equiv }, same_byteorder);
    }
    let level = if src.base == Unit::Generic {
        return (Casting::Safe, same_byteorder);
    } else if dst.base == Unit::Generic
        || (is_timedelta && src.base.is_nonlinear() != dst.base.is_nonlinear())
    {
        Casting::Unsafe
    } else if src.base <= dst.base && metadata_divides(src, dst, is_timedelta) {
        Casting::Safe
    } else {
        Casting::SameKind
    };
    (level, false)
}
