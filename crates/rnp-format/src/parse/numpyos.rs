//! Locale independent parsing primitives.
//!
//! Port of the second half of `numpy/_core/src/common/numpyos.c` and of the C
//! library and CPython functions behind it (`PyOS_string_to_double`,
//! `PyOS_strtol`, `strtold`, `strtoll`, `fscanf`).  In place of an end pointer, the
//! functions return the number of bytes they consumed.

use super::{at, count_spaces, is_space};
use crate::dragon4::exact_digits;
use rnp_math::fpstatus;

/// A decimal number as found by [`scan_decimal`].
struct Decimal {
    len: usize,
    negative: bool,
    /// The range of the digits, which may contain a decimal point.
    digits: std::ops::Range<usize>,
    /// The explicit exponent.
    exponent: i64,
}

/// Matches `[+-]? (digits [. digits?] | . digits) ([eE] [+-]? digits)?` at the start
/// of the text.
fn scan_decimal(text: &[u8]) -> Option<Decimal> {
    let is_digit = |index: usize| at(text, index).is_ascii_digit();
    let mut pos = 0;
    let negative = at(text, 0) == b'-';
    if negative || at(text, 0) == b'+' {
        pos += 1;
    }
    let start = pos;
    while is_digit(pos) {
        pos += 1;
    }
    let mut num_digits = pos - start;
    if at(text, pos) == b'.' {
        pos += 1;
        let fraction = pos;
        while is_digit(pos) {
            pos += 1;
        }
        num_digits += pos - fraction;
    }
    if num_digits == 0 {
        return None;
    }
    let digits = start..pos;
    let mut exponent = 0;
    if at(text, pos) | 0x20 == b'e' {
        let mut end = pos + 1;
        let negative = at(text, end) == b'-';
        if negative || at(text, end) == b'+' {
            end += 1;
        }
        // An exponent without digits does not belong to the number.
        if is_digit(end) {
            while is_digit(end) {
                // Far beyond what the digits could make up for.
                exponent = (exponent * 10 + (text[end] - b'0') as i64).min(1 << 48);
                end += 1;
            }
            if negative {
                exponent = -exponent;
            }
            pos = end;
        }
    }
    Some(Decimal {
        len: pos,
        negative,
        digits,
        exponent,
    })
}

impl Decimal {
    /// The correctly rounded value.
    fn value(&self, text: &[u8]) -> f64 {
        if self.len <= 64 && self.exponent.abs() < 10_000 {
            let text = std::str::from_utf8(&text[..self.len]).expect("matched ASCII only");
            return text
                .parse()
                .expect("Rust accepts all decimal numbers that Python does");
        }
        self.magnitude_of_long_number(text)
            .copysign(if self.negative { -1.0 } else { 1.0 })
    }

    fn is_zero(&self, text: &[u8]) -> bool {
        let digits = &text[self.digits.clone()];
        digits.iter().all(|&ch| ch == b'0' || ch == b'.')
    }

    /// Whether there are more than `limit` digits behind the decimal point, or in total
    /// if the zeros at the start are left out.
    fn has_more_digits_than(&self, limit: usize, text: &[u8]) -> bool {
        if self.digits.len() <= limit {
            return false;
        }
        let digits = &text[self.digits.clone()];
        let point = digits.iter().position(|&ch| ch == b'.');
        let behind_point = point.map_or(0, |point| digits.len() - point - 1);
        let start = digits
            .iter()
            .position(|&ch| ch != b'0' && ch != b'.')
            .unwrap_or(digits.len());
        let has_point = point.is_some_and(|point| point > start);
        behind_point > limit || digits.len() - start - has_point as usize > limit
    }

    /// The significant digits, without zeros at either end, and the base 10
    /// exponent of the first one.
    fn normalize(&self, text: &[u8]) -> (Vec<u8>, i64) {
        let digits = &text[self.digits.clone()];
        let whole = digits
            .iter()
            .position(|&ch| ch == b'.')
            .unwrap_or(digits.len());
        let mut significant: Vec<u8> = digits.iter().copied().filter(|&ch| ch != b'.').collect();
        let zeros = significant.iter().take_while(|&&ch| ch == b'0').count();
        significant.drain(..zeros);
        while significant.last() == Some(&b'0') {
            significant.pop();
        }
        (
            significant,
            self.exponent
                .saturating_add(whole as i64 - 1 - zeros as i64),
        )
    }

    /// Computes the value for input that is not guaranteed to be handled exactly by
    /// the standard library, which limits the exponent before it considers the
    /// number of digits.
    fn magnitude_of_long_number(&self, text: &[u8]) -> f64 {
        let (digits, exponent) = self.normalize(text);
        round_decimal(digits, exponent)
    }
}

/// Raises the floating point flag that CPython's `strtod` raises for `d.ddd *
/// 10^exponent`, a number that becomes infinite or zero.
///
/// CPython has no intention to raise any.  It multiplies the first 16 digits by powers of
/// ten, and scales the number for the last step to stay clear of the limits: by `2^-53` if
/// it is large, and by `2^106` if it is small.  This is not enough for numbers above
/// `1.6e324` or below `2.7e-340`.  It takes no calculation to recognize the ones that are
/// even further away, and nothing is raised for those.
#[cold]
fn raise_strtod_flags(digits: &[u8], exponent: i64) {
    const TENS: [f64; 16] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    const DOWN: f64 = 1.0 / (1u64 << 53) as f64;
    const UP: f64 = (1u128 << 106) as f64;

    // The value is the integer `digits` times `10^exponent`.
    let digits = &digits[..digits.len().min(16)];
    let exponent = exponent - (digits.len() as i64 - 1);
    let steps = exponent.unsigned_abs() / 16;
    let to_float = |digits: &[u8]| {
        let digits = digits.iter().map(|&digit| (digit - b'0') as u32);
        digits.fold(0, |value, digit| 10 * value + digit) as f64
    };
    // Every operation has to round like the one of CPython.
    let (head, tail) = digits.split_at(digits.len().min(9));
    let mut value = to_float(head);
    if !tail.is_empty() {
        value = TENS[tail.len()] * value + to_float(tail);
    }
    let rest = TENS[(exponent.unsigned_abs() % 16) as usize];
    let multiply = |value: f64, powers: [f64; 4]| {
        let used = (0..4).filter(|step| steps >> step & 1 == 1);
        used.fold(value, |value, step| value * powers[step])
    };
    if exponent > 0 {
        // The last factor is 1e256, unless the number is far too small to overflow.
        if (16..=19).contains(&steps) {
            let value = multiply(value * rest, [1e16, 1e32, 1e64, 1e128]);
            if (value * DOWN * 1e256).is_infinite() {
                fpstatus::raise_overflow();
            }
        }
    } else if (16..=31).contains(&steps) {
        let value = multiply(value / rest, [1e-16, 1e-32, 1e-64, 1e-128]);
        // This is `value * (1e-256 * UP)`, computed in a range without underflow.
        const RANGE: f64 = (1u128 << 127) as f64;
        if value * (1e-256 * UP * RANGE) < f64::MIN_POSITIVE * RANGE {
            fpstatus::raise_underflow();
        }
    }
}

/// The double nearest to `d.ddd * 10^exponent`.
fn round_decimal(mut digits: Vec<u8>, exponent: i64) -> f64 {
    if digits.is_empty() || exponent < -400 {
        return 0.0;
    }
    if exponent > 400 {
        return f64::INFINITY;
    }
    // The midpoint between two doubles has at most 768 digits, so anything behind that
    // only matters by not being zero.
    if digits.len() > 800 {
        digits.truncate(800);
        digits.push(b'1');
    }
    let exponent = exponent - (digits.len() as i64 - 1);
    let digits = std::str::from_utf8(&digits).expect("digits are ASCII");
    format!("{digits}e{exponent}")
        .parse()
        .expect("a well-formed number")
}

fn starts_with_ignore_case(text: &[u8], word: &str) -> bool {
    text.get(..word.len())
        .is_some_and(|start| start.eq_ignore_ascii_case(word.as_bytes()))
}

/// `PyOS_string_to_double`: a decimal number, `inf`, `infinity` or `nan`.
///
/// Returns the value and the length of the longest prefix that is a number, or
/// `None` if there is none.  Whitespace is not skipped, and out of range values
/// become infinite or zero.  Like CPython, this does not accept more than a billion digits.
///
/// The function raises the same floating point flags as CPython (see
/// [`rnp_math::fpstatus`]), because NumPy reports them after a cast.  Only a part of the
/// numbers that are out of range has this effect: `1e-400` underflows and `123456789e319`
/// overflows, but nothing is raised for `1e-600`, `1e310` and `1e400`.
///
/// ```
/// use rnp_format::parse::numpyos::string_to_double;
/// assert_eq!(string_to_double(b"1.5e3,"), Some((1500.0, 5)));
/// assert_eq!(string_to_double(b"1e+"), Some((1.0, 1)));
/// assert_eq!(string_to_double(b" 1"), None);
/// ```
pub fn string_to_double(text: &[u8]) -> Option<(f64, usize)> {
    if let Some(number) = scan_decimal(text) {
        if number.has_more_digits_than(1_000_000_000, text) {
            return None;
        }
        let value = number.value(text);
        if value.is_infinite() || (value == 0.0 && !number.is_zero(text)) {
            let (digits, exponent) = number.normalize(text);
            raise_strtod_flags(&digits, exponent);
        }
        return Some((value, number.len));
    }
    // _Py_parse_inf_or_nan
    let negative = at(text, 0) == b'-';
    let start = (negative || at(text, 0) == b'+') as usize;
    let word = &text[start..];
    let (magnitude, len) = if starts_with_ignore_case(word, "inf") {
        (
            f64::INFINITY,
            if starts_with_ignore_case(&word[3..], "inity") {
                8
            } else {
                3
            },
        )
    } else if starts_with_ignore_case(word, "nan") {
        (f64::NAN, 3)
    } else {
        return None;
    };
    Some((
        magnitude.copysign(if negative { -1.0 } else { 1.0 }),
        start + len,
    ))
}

/// The common start of `NumPyOS_ascii_strtod` and `NumPyOS_ascii_strtold`: infinities
/// and `nan`, optionally followed by a parenthesized word.
fn parse_inf_or_nan(text: &[u8]) -> Option<(f64, usize)> {
    let negative = at(text, 0) == b'-';
    let start = (negative || at(text, 0) == b'+') as usize;
    let word = &text[start..];
    if starts_with_ignore_case(word, "nan") {
        let mut len = 3;
        if at(word, len) == b'(' {
            len += 1;
            while at(word, len).is_ascii_alphanumeric() || at(word, len) == b'_' {
                len += 1;
            }
            // The closing parenthesis is not required.
            len += (at(word, len) == b')') as usize;
        }
        return Some((f64::NAN, start + len));
    }
    if starts_with_ignore_case(word, "inf") {
        let len = if starts_with_ignore_case(&word[3..], "inity") {
            8
        } else {
            3
        };
        return Some((
            if negative {
                -f64::INFINITY
            } else {
                f64::INFINITY
            },
            start + len,
        ));
    }
    None
}

/// `NumPyOS_ascii_strtod`: parses the number at the start of the text.
///
/// Skips leading whitespace and accepts what [`string_to_double`] does, plus
/// `nan(...)`.  Returns the value and the number of bytes consumed.
///
/// If there is no number, the value is -1.  Leading whitespace still counts as
/// consumed in that case, unlike in C's `strtod`.
///
/// ```
/// use rnp_format::parse::numpyos::ascii_strtod;
/// assert_eq!(ascii_strtod(b"  -.5e1x"), (-5.0, 7));
/// assert_eq!(ascii_strtod(b" x"), (-1.0, 1));
/// ```
pub fn ascii_strtod(text: &[u8]) -> (f64, usize) {
    let start = count_spaces(text, 0);
    let text = &text[start..];
    let (value, len) = parse_inf_or_nan(text)
        .or_else(|| string_to_double(text))
        .unwrap_or((-1.0, 0));
    (value, start + len)
}

/// The result of [`ascii_strtold`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strtold<T = f64> {
    pub value: T,
    /// Number of bytes consumed.
    pub len: usize,
    /// Whether the number is too large or too small to be represented, for which C
    /// sets `errno` to `ERANGE`.
    ///
    /// The overflow or underflow flag is raised as well.
    pub range_error: bool,
}

/// `NumPyOS_ascii_strtold`, for platforms where `long double` is the same as
/// `double`.
///
/// Differs from [`ascii_strtod`] by accepting hexadecimal numbers, by returning 0 if
/// there is no number, and by reporting numbers that are out of range.
///
/// ```
/// use rnp_format::parse::numpyos::ascii_strtold;
/// assert_eq!(ascii_strtold(b"0x1.8p1").value, 3.0);
/// assert!(ascii_strtold(b"1e999").range_error);
/// ```
pub fn ascii_strtold(text: &[u8]) -> Strtold {
    let start = count_spaces(text, 0);
    let text = &text[start..];
    let done = |value: f64, len, range_error| {
        if range_error {
            fpstatus::raise(if value.is_infinite() {
                fpstatus::FpFlags::OVERFLOW
            } else {
                fpstatus::FpFlags::UNDERFLOW
            });
        }
        Strtold {
            value,
            len: start + len,
            range_error,
        }
    };
    if let Some((value, len)) = parse_inf_or_nan(text) {
        return done(value, len, false);
    }
    if let Some((value, len, range_error)) = parse_hexadecimal(text) {
        return done(value, len, range_error);
    }
    let Some(number) = scan_decimal(text) else {
        return done(0.0, 0, false);
    };
    let value = number.value(text);
    let range_error = if value.is_infinite() {
        true
    } else if value.abs() <= f64::MIN_POSITIVE && !number.is_zero(text) {
        let (digits, exponent) = number.normalize(text);
        // Subnormal numbers are fine as long as they are exact.
        (value == 0.0 || exact_digits(value, 1100) != (digits.clone(), exponent as i32))
            && is_tiny(&digits, exponent)
    } else {
        false
    };
    done(value, number.len, range_error)
}

/// NumPyOS_ascii_strtold for the target's C long double.
pub fn native_strtold(text: &[u8]) -> Strtold<rnp_math::LongDouble> {
    rnp_math::LongDouble::parse_long(text)
}

trait ParseLong: Sized {
    fn parse_long(text: &[u8]) -> Strtold<Self>;
}

impl ParseLong for f64 {
    fn parse_long(text: &[u8]) -> Strtold<Self> {
        ascii_strtold(text)
    }
}

rnp_math::extended_only! {
    impl ParseLong for rnp_math::LongDouble {
        fn parse_long(text: &[u8]) -> Strtold<Self> {
            use rnp_math::Float;
            use fpstatus::FpFlags;
            let start = count_spaces(text, 0);
            let text = &text[start..];
            if let Some((value, len)) = parse_inf_or_nan(text) {
                return Strtold { value: Self::from_f64(value), len: start + len, range_error: false };
            }
            // Copy at most the numeric token. In a fromstring loop the
            // slice includes the entire unread suffix of the input.
            let len = text.iter().take_while(|&&b| b.is_ascii_hexdigit()
                || matches!(b,b'+'|b'-'|b'.'|b'p'|b'P'|b'x'|b'X')).count();
            let c = std::ffi::CString::new(&text[..len]).expect("only numeric characters");
            let saved = fpstatus::get();
            let ((value, len), flags) = fpstatus::capture(|| Self::parse_prefix(&c));
            fpstatus::raise(saved);
            Strtold { value, len: start + len,
                range_error: flags.contains(FpFlags::OVERFLOW) || flags.contains(FpFlags::UNDERFLOW) }
        }
    }

    #[test]
    fn native_precision_and_range() {
        use rnp_math::{LongDouble as L, Float};
        let one = native_strtold(b"  0x1.0000000000000002p0!");
        assert_eq!(one.len,24);
        assert!(one.value > L::ONE && !one.range_error);
        assert_eq!(native_strtold(b"junk").len,0);
        assert_eq!(native_strtold(b"  ").len,2);
        assert!(native_strtold(b"1e4000").value.is_finite());
        assert!(native_strtold(b"1e5000").range_error);
        assert!(native_strtold(b"-1e-5000").range_error);
        assert!(!native_strtold(b"0x1p-16383").range_error);
        assert!(native_strtold(b"-nan").value.is_nan());
    }
}

/// Whether the number stays below the smallest normal number when it is rounded to the
/// precision of a double, but not to the range of its exponent.
///
/// This is how x86 processors detect an underflow ("after rounding"), and glibc with
/// them.
fn is_tiny(digits: &[u8], exponent: i64) -> bool {
    // Twice the number is out of the range where doubles are less precise.
    let mut twice = Vec::with_capacity(digits.len() + 1);
    let mut carry = 0;
    for &digit in digits.iter().rev() {
        let value = 2 * (digit - b'0') + carry;
        twice.push(b'0' + value % 10);
        carry = value / 10;
    }
    twice.push(b'0' + carry);
    twice.reverse();
    round_decimal(twice, exponent.saturating_add(1)) < 2.0 * f64::MIN_POSITIVE
}

/// Matches `[+-]? 0x hexdigits [. hexdigits] (p [+-]? digits)?` like glibc.
///
/// Returns the value, the length and whether the number is out of range.
fn parse_hexadecimal(text: &[u8]) -> Option<(f64, usize, bool)> {
    let negative = at(text, 0) == b'-';
    let zero = (negative || at(text, 0) == b'+') as usize;
    if at(text, zero) != b'0' || at(text, zero + 1) | 0x20 != b'x' {
        return None;
    }
    let hex_digit = |index: usize| (at(text, index) as char).to_digit(16);

    // The highest 60 bits of the digits, an indicator for further bits, and the
    // power of two to multiply them with.
    let mut mantissa = 0u64;
    let mut sticky = false;
    let mut exponent = 0i64;
    let mut num_digits = 0usize;
    let mut fraction = false;
    let mut pos = zero + 2;
    loop {
        if let Some(digit) = hex_digit(pos) {
            num_digits += 1;
            if mantissa >> 56 == 0 {
                mantissa = mantissa << 4 | digit as u64;
                exponent -= 4 * fraction as i64;
            } else {
                sticky |= digit != 0;
                exponent += 4 * !fraction as i64;
            }
        } else if at(text, pos) == b'.'
            && !fraction
            && (num_digits > 0 || hex_digit(pos + 1).is_some())
        {
            fraction = true;
        } else {
            break;
        }
        pos += 1;
    }
    if num_digits == 0 {
        // Only the zero is a number.
        return Some((if negative { -0.0 } else { 0.0 }, zero + 1, false));
    }
    if at(text, pos) | 0x20 == b'p' {
        let mut end = pos + 1;
        let negative = at(text, end) == b'-';
        if negative || at(text, end) == b'+' {
            end += 1;
        }
        if at(text, end).is_ascii_digit() {
            let mut value = 0i64;
            while at(text, end).is_ascii_digit() {
                value = (value * 10 + (text[end] - b'0') as i64).min(1 << 48);
                end += 1;
            }
            exponent += if negative { -value } else { value };
            pos = end;
        }
    }
    let (magnitude, range_error) = scale(mantissa, sticky, exponent);
    Some((
        if negative { -magnitude } else { magnitude },
        pos,
        range_error,
    ))
}

/// Rounds `mantissa * 2^exponent` to the nearest double.  `sticky` says that the
/// exact value is slightly larger.  Also returns whether the value is out of range.
fn scale(mantissa: u64, sticky: bool, exponent: i64) -> (f64, bool) {
    if mantissa == 0 {
        return (0.0, false);
    }
    // Put the leading bit at the top: mantissa = 1.xxx * 2^63.
    let shift = mantissa.leading_zeros();
    let mantissa = mantissa << shift;
    let top = exponent.saturating_add(63 - shift as i64);
    if top > 1023 {
        return (f64::INFINITY, true);
    }
    // Subnormal numbers have fewer bits.
    let dropped = 11 + (-1022 - top).clamp(0, 54) as u32;
    let (kept, rest) = if dropped < 64 {
        (mantissa >> dropped, mantissa << (64 - dropped))
    } else if dropped == 64 {
        (0, mantissa)
    } else {
        // Less than half of the smallest number.
        (0, 1)
    };
    let half = 1u64 << 63;
    let inexact = rest != 0 || sticky;
    let round_up = rest > half || rest == half && (sticky || kept % 2 == 1);
    // The leading bit of the mantissa of a normal number, which is not stored,
    // increments the exponent.  So does an overflow of the mantissa by rounding.
    let exponent_field = (top + 1022).max(0) as u64;
    let bits = (exponent_field << 52) + kept + round_up as u64;
    let value = f64::from_bits(bits);
    // See `is_tiny`: 54 leading ones round up to the smallest normal number.
    let tiny = top < -1022 && !(top == -1023 && mantissa >> 10 == u64::MAX >> 10);
    (value, value.is_infinite() || tiny && inexact)
}

/// The digits at `text[start..]`: value, end and whether it overflowed.
fn parse_digits(text: &[u8], start: usize) -> (u64, usize, bool) {
    let mut value = 0u64;
    let mut overflow = false;
    let mut pos = start;
    while at(text, pos).is_ascii_digit() {
        let digit = (text[pos] - b'0') as u64;
        match value
            .checked_mul(10)
            .and_then(|value| value.checked_add(digit))
        {
            Some(next) => value = next,
            None => overflow = true,
        }
        pos += 1;
    }
    (value, pos, overflow)
}

/// CPython's `PyOS_strtoul` in base 10.
///
/// Skips whitespace but does not accept a sign.  Without any digits the result is 0,
/// and the whitespace counts as consumed.  Overflow gives the largest number.
pub fn pyos_strtoul(text: &[u8]) -> (u64, usize) {
    let (value, end, overflow) = parse_digits(text, count_spaces(text, 0));
    (if overflow { u64::MAX } else { value }, end)
}

/// CPython's `PyOS_strtol` in base 10.
///
/// The sign may be followed by whitespace, and counts as consumed even if there is
/// no number.  Overflow in *either* direction gives the largest number.
///
/// ```
/// use rnp_format::parse::numpyos::pyos_strtol;
/// assert_eq!(pyos_strtol(b" - 5"), (-5, 4));
/// assert_eq!(pyos_strtol(b"-99999999999999999999"), (i64::MAX, 21));
/// ```
pub fn pyos_strtol(text: &[u8]) -> (i64, usize) {
    let mut start = count_spaces(text, 0);
    let negative = at(text, start) == b'-';
    if negative || at(text, start) == b'+' {
        start += 1;
    }
    let (magnitude, len) = pyos_strtoul(&text[start..]);
    let value = match i64::try_from(magnitude) {
        Ok(value) if negative => -value,
        Ok(value) => value,
        Err(_) if negative && magnitude == i64::MIN.unsigned_abs() => i64::MIN,
        Err(_) => i64::MAX,
    };
    (value, start + len)
}

/// Whitespace, a sign and digits.  Nothing counts as consumed without digits.
fn parse_c_integer(text: &[u8]) -> Option<(bool, u64, bool, usize)> {
    let mut start = count_spaces(text, 0);
    let negative = at(text, start) == b'-';
    if negative || at(text, start) == b'+' {
        start += 1;
    }
    let (magnitude, end, overflow) = parse_digits(text, start);
    (end > start).then_some((negative, magnitude, overflow, end))
}

fn to_signed(negative: bool, magnitude: u64, overflow: bool) -> i64 {
    match (negative, i64::try_from(magnitude)) {
        (false, Ok(value)) if !overflow => value,
        (true, Ok(value)) if !overflow => -value,
        (false, _) => i64::MAX,
        (true, _) => i64::MIN,
    }
}

fn to_unsigned(negative: bool, magnitude: u64, overflow: bool) -> u64 {
    if overflow {
        u64::MAX
    } else if negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    }
}

/// `NumPyOS_strtoll` in base 10: C's `strtoll`.
///
/// Returns 0 and a length of 0 if there is no number.  Values that are out of range
/// are clamped.
pub fn strtoll(text: &[u8]) -> (i64, usize) {
    match parse_c_integer(text) {
        Some((negative, magnitude, overflow, end)) => {
            (to_signed(negative, magnitude, overflow), end)
        }
        None => (0, 0),
    }
}

/// `NumPyOS_strtoull` in base 10: C's `strtoull`.
///
/// Like in C, a negative number is wrapped around.
pub fn strtoull(text: &[u8]) -> (u64, usize) {
    match parse_c_integer(text) {
        Some((negative, magnitude, overflow, end)) => {
            (to_unsigned(negative, magnitude, overflow), end)
        }
        None => (0, 0),
    }
}

/// The part of C's `FILE` that the scanning functions need.
pub trait ByteStream {
    /// Reads a byte.  Returns `None` at the end of the input and, like C's `getc`, in
    /// case of an error.
    fn getc(&mut self) -> Option<u8>;
    /// Makes the next [`ByteStream::getc`] return `byte`, which need not be the byte
    /// that was read last.  Only one byte needs to be remembered.
    fn ungetc(&mut self, byte: u8);
}

/// A [`ByteStream`] over anything that implements [`std::io::BufRead`], such as a
/// `BufReader<File>` or a `&[u8]`.
#[derive(Debug)]
pub struct ReadStream<R> {
    reader: R,
    pushed: Option<u8>,
}

impl<R: std::io::BufRead> ReadStream<R> {
    pub fn new(reader: R) -> ReadStream<R> {
        ReadStream {
            reader,
            pushed: None,
        }
    }
}

impl<R: std::io::BufRead> ByteStream for ReadStream<R> {
    fn getc(&mut self) -> Option<u8> {
        if let Some(byte) = self.pushed.take() {
            return Some(byte);
        }
        let byte = loop {
            match self.reader.fill_buf() {
                Ok(buffer) => break *buffer.first()?,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        };
        self.reader.consume(1);
        Some(byte)
    }

    fn ungetc(&mut self, byte: u8) {
        self.pushed = Some(byte);
    }
}

/// Why nothing was read from a [`ByteStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanError {
    /// The input ended before there was anything to read: `EOF`.
    EndOfFile,
    /// The input does not look like a number: 0 items read.
    Mismatch,
}

/// Longer numbers are cut off: `FLOAT_FORMATBUFLEN`.
const MAX_SCAN_LEN: usize = 120;

/// Collects the characters of a number from a stream.
struct Matcher<'a, S> {
    stream: &'a mut S,
    /// The character that was read but is not part of the match so far.
    next: Option<u8>,
    buffer: [u8; MAX_SCAN_LEN],
    len: usize,
}

/// The input is exhausted or the buffer is full.
struct EndOfMatch;

impl<S: ByteStream> Matcher<'_, S> {
    /// Accepts the next character and reads another one.
    fn accept(&mut self) -> Result<(), EndOfMatch> {
        match self.next {
            Some(ch) if self.len < MAX_SCAN_LEN => {
                self.buffer[self.len] = ch;
                self.len += 1;
                self.next = self.stream.getc();
                Ok(())
            }
            _ => Err(EndOfMatch),
        }
    }

    fn accept_if(&mut self, condition: impl Fn(u8) -> bool) -> Result<bool, EndOfMatch> {
        let matches = self.next.is_some_and(condition);
        if matches {
            self.accept()?;
        }
        Ok(matches)
    }

    fn accept_while(&mut self, condition: impl Fn(u8) -> bool + Copy) -> Result<usize, EndOfMatch> {
        let start = self.len;
        while self.accept_if(condition)? {}
        Ok(self.len - start)
    }

    fn accept_word(&mut self, word: &[u8]) -> Result<(), EndOfMatch> {
        for &expected in word {
            if !self.accept_if(|ch| ch.to_ascii_lowercase() == expected)? {
                return Err(EndOfMatch);
            }
        }
        Ok(())
    }

    /// Matches a prefix of a number.
    fn match_number(&mut self) -> Result<(), EndOfMatch> {
        let is_sign = |ch| ch == b'+' || ch == b'-';
        let is_digit = |ch: u8| ch.is_ascii_digit();
        self.accept_if(is_sign)?;
        if self.next.is_some_and(|ch| ch | 0x20 == b'n') {
            self.accept_word(b"nan")?;
            // Accept nan([:alphanum:_]*), similarly to strtod.
            if self.accept_if(|ch| ch == b'(')? {
                self.accept_while(|ch| ch.is_ascii_alphanumeric() || ch == b'_')?;
                self.accept_if(|ch| ch == b')')?;
            }
            return Ok(());
        }
        if self.next.is_some_and(|ch| ch | 0x20 == b'i') {
            return self.accept_word(b"infinity");
        }
        self.accept_while(is_digit)?;
        // Unlike elsewhere, a decimal point has to be followed by a digit.
        if self.accept_if(|ch| ch == b'.')? && self.accept_while(is_digit)? == 0 {
            return Err(EndOfMatch);
        }
        if self.accept_if(|ch| ch | 0x20 == b'e')? {
            self.accept_if(is_sign)?;
            self.accept_while(is_digit)?;
        }
        Ok(())
    }
}

/// `read_numberlike_string`: consumes leading whitespace and everything that could be
/// the start of a number, then calls `parse` with the latter.
pub(super) fn scan_number<S: ByteStream, T>(
    stream: &mut S,
    parse: impl Fn(&[u8]) -> (T, usize),
) -> Result<T, ScanError> {
    let mut next = stream.getc();
    if next.is_none() {
        return Err(ScanError::EndOfFile);
    }
    while next.is_some_and(is_space) {
        next = stream.getc();
    }
    let mut matcher = Matcher {
        stream,
        next,
        buffer: [0; MAX_SCAN_LEN],
        len: 0,
    };
    // Whatever was matched is parsed, whether the match is complete or not.
    let _ = matcher.match_number();
    if let Some(ch) = matcher.next {
        matcher.stream.ungetc(ch);
    }
    if matcher.len == 0 {
        return Err(ScanError::Mismatch);
    }
    match parse(&matcher.buffer[..matcher.len]) {
        (_, 0) => Err(ScanError::Mismatch),
        (value, _) => Ok(value),
    }
}

/// `NumPyOS_ascii_ftolf`: reads a floating point number from a stream.
///
/// Like `fscanf`, this consumes leading whitespace and all input that could be the
/// start of a number, even if it turns out not to be one.
///
/// ```
/// use rnp_format::parse::numpyos::{ReadStream, ScanError, ascii_ftolf};
/// let mut stream = ReadStream::new(&b" 1.5 -inf x"[..]);
/// assert_eq!(ascii_ftolf(&mut stream), Ok(1.5));
/// assert_eq!(ascii_ftolf(&mut stream), Ok(f64::NEG_INFINITY));
/// assert_eq!(ascii_ftolf(&mut stream), Err(ScanError::Mismatch));
/// ```
pub fn ascii_ftolf<S: ByteStream>(stream: &mut S) -> Result<f64, ScanError> {
    scan_number(stream, ascii_strtod)
}

/// `NumPyOS_ascii_ftoLf`, for platforms where `long double` is the same as `double`.
pub fn ascii_ftolf_long<S: ByteStream>(stream: &mut S) -> Result<f64, ScanError> {
    scan_number(stream, |text| {
        let result = ascii_strtold(text);
        (result.value, result.len)
    })
}

/// The integer conversions of `fscanf`: sign, magnitude and overflow.
fn scan_integer<S: ByteStream>(stream: &mut S) -> Result<(bool, u64, bool), ScanError> {
    let mut next = stream.getc();
    while next.is_some_and(is_space) {
        next = stream.getc();
    }
    let Some(first) = next else {
        return Err(ScanError::EndOfFile);
    };
    if first == b'-' || first == b'+' {
        next = stream.getc();
    }
    let mut digits = None;
    let mut overflow = false;
    while let Some(ch @ b'0'..=b'9') = next {
        let value = digits.unwrap_or(0u64);
        let sum = value
            .checked_mul(10)
            .and_then(|value| value.checked_add((ch - b'0') as u64));
        overflow |= sum.is_none();
        digits = Some(sum.unwrap_or(value));
        next = stream.getc();
    }
    if let Some(ch) = next {
        stream.ungetc(ch);
    }
    let magnitude = digits.ok_or(ScanError::Mismatch)?;
    Ok((first == b'-', magnitude, overflow))
}

/// `fscanf("%lld")`.  Narrower conversions like `"%hd"` truncate the result.
pub fn scan_signed<S: ByteStream>(stream: &mut S) -> Result<i64, ScanError> {
    scan_integer(stream)
        .map(|(negative, magnitude, overflow)| to_signed(negative, magnitude, overflow))
}

/// `fscanf("%llu")`.  Narrower conversions like `"%hu"` truncate the result.
pub fn scan_unsigned<S: ByteStream>(stream: &mut S) -> Result<u64, ScanError> {
    scan_integer(stream)
        .map(|(negative, magnitude, overflow)| to_unsigned(negative, magnitude, overflow))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    fn stream(text: &[u8]) -> ReadStream<&[u8]> {
        ReadStream::new(text)
    }

    /// Everything that is left in a stream.
    fn rest(stream: &mut ReadStream<&[u8]>) -> Vec<u8> {
        std::iter::from_fn(|| stream.getc()).collect()
    }

    #[test]
    fn longest_prefix() {
        for (text, value, len) in [
            ("1", 1.0, 1),
            ("+1.", 1.0, 3),
            ("-.5", -0.5, 3),
            ("1.5.5", 1.5, 3),
            ("1e5", 1e5, 3),
            ("1E+5x", 1e5, 4),
            ("1e", 1.0, 1),
            ("1e-", 1.0, 1),
            ("1e 5", 1.0, 1),
            ("1_0", 1.0, 1),
            ("0x10", 0.0, 1),
            ("inf", f64::INFINITY, 3),
            ("-INFINITY", f64::NEG_INFINITY, 9),
            ("infinit", f64::INFINITY, 3),
        ] {
            assert_eq!(
                string_to_double(text.as_bytes()),
                Some((value, len)),
                "{text}"
            );
            assert_eq!(ascii_strtod(text.as_bytes()), (value, len), "{text}");
        }
        for text in ["", ".", "+", "-", "+-1", "e5", ".e5", "in", "na", " 1", "x"] {
            assert_eq!(string_to_double(text.as_bytes()), None, "{text}");
        }
    }

    #[test]
    fn nan() {
        for (text, len) in [
            ("nan", 3),
            ("-NaN", 4),
            ("nan()", 5),
            ("nan(a_1)x", 8),
            // The parenthesis stays open.
            ("nan(ab", 6),
            ("nan(a-b)", 5),
        ] {
            let (value, consumed) = ascii_strtod(text.as_bytes());
            assert!(value.is_nan() && value.is_sign_positive(), "{text}");
            assert_eq!(consumed, len, "{text}");
            let result = ascii_strtold(text.as_bytes());
            assert!(result.value.is_nan() && !result.range_error, "{text}");
            assert_eq!(result.len, len, "{text}");
        }
        // CPython knows the sign but no parentheses.
        let (value, len) = string_to_double(b"-nan(1)").unwrap();
        assert!(value.is_nan() && value.is_sign_negative());
        assert_eq!(len, 4);
    }

    #[test]
    fn no_number() {
        // The two functions disagree on the value.
        for text in ["", " ", "  x", "\t+", " ."] {
            let spaces = text.len() - text.trim_start().len();
            assert_eq!(ascii_strtod(text.as_bytes()), (-1.0, spaces), "{text}");
            let result = ascii_strtold(text.as_bytes());
            assert_eq!((result.value, result.len), (0.0, spaces), "{text}");
        }
    }

    /// Long numbers take a path of their own, which the standard library can check as
    /// long as the exponent is small.
    #[test]
    fn long_numbers() {
        let mut random = Random::new(3);
        for _ in 0..2_000 {
            let len = 1 + random.below(900) as usize;
            let mut text: Vec<u8> = (0..len).map(|_| b'0' + random.below(10) as u8).collect();
            if random.below(2) == 0 {
                text.insert(random.below(len as u64 + 1) as usize, b'.');
            }
            let exponent = random.below(1300) as i64 - 900;
            text.extend(format!("e{exponent}").bytes());
            let expected: f64 = std::str::from_utf8(&text).unwrap().parse().unwrap();
            let number = scan_decimal(&text).unwrap();
            assert_eq!(number.magnitude_of_long_number(&text), expected);
            assert_eq!(string_to_double(&text), Some((expected, text.len())));
        }
    }

    #[test]
    fn exponent_makes_up_for_digits() {
        let zeros = "0".repeat(20_000);
        for (text, value) in [
            (format!("1{zeros}e-20000"), 1.0),
            (format!("0.{zeros}1e20001"), 1.0),
            (format!("-0.{zeros}5e20003"), -500.0),
            (format!("1{zeros}"), f64::INFINITY),
            (format!("0.{zeros}1"), 0.0),
            (format!("{zeros}e99999999999999999999999"), 0.0),
            ("1e99999999999999999999999".to_owned(), f64::INFINITY),
            ("-1e-99999999999999999999999".to_owned(), -0.0),
        ] {
            let (parsed, len) = string_to_double(text.as_bytes()).unwrap();
            assert_eq!((parsed.to_bits(), len), (value.to_bits(), text.len()));
        }
    }

    /// Only a digit far behind the point decides the direction of the rounding.
    #[test]
    fn long_ties() {
        let tie = "9007199254740993.";
        let zeros = "0".repeat(1000);
        for (text, value) in [
            (format!("{tie}{zeros}"), 9007199254740992.0),
            (format!("{tie}{zeros}1"), 9007199254740994.0),
        ] {
            assert_eq!(string_to_double(text.as_bytes()), Some((value, text.len())));
        }
    }

    /// Writes a finite number like C's `%a`, but with a random position of the point.
    fn to_hexadecimal(x: f64, random: &mut Random) -> String {
        let bits = x.to_bits();
        let field = (bits >> 52 & 0x7ff) as i32;
        let mantissa = bits << 12 >> 12 | ((field != 0) as u64) << 52;
        let exponent = field.max(1) - 1075;
        let zeros = random.below(20) as usize;
        let mut digits = format!("{mantissa:x}{}", "0".repeat(zeros));
        let shift = 1 + random.below(digits.len() as u64) as usize;
        digits.insert(shift, '.');
        let exponent = exponent + 4 * (digits.len() - 1 - shift) as i32 - 4 * zeros as i32;
        let sign = if x.is_sign_negative() { "-" } else { "" };
        format!("{sign}0x{digits}p{exponent}")
    }

    #[test]
    fn hexadecimal_numbers() {
        let mut random = Random::new(4);
        for i in 0..20_000u64 {
            let mut bits = random.next();
            if i % 4 == 0 {
                // Subnormal.
                bits &= !(0x7ff << 52);
            }
            let x = f64::from_bits(bits);
            if !x.is_finite() {
                continue;
            }
            let text = to_hexadecimal(x, &mut random);
            let result = ascii_strtold(text.as_bytes());
            assert_eq!(result.value.to_bits(), x.to_bits(), "{text}");
            assert_eq!(result.len, text.len(), "{text}");
            assert!(!result.range_error, "{text}");
        }
    }

    #[test]
    fn hexadecimal_prefixes() {
        for (text, value, len) in [
            ("0x", 0.0, 1),
            ("0x.", 0.0, 1),
            ("0xg", 0.0, 1),
            ("0xp5", 0.0, 1),
            ("0x.8", 0.5, 4),
            ("0X1.P+4", 16.0, 7),
            ("0x1p", 1.0, 3),
            ("0x1p-", 1.0, 3),
            ("0x1.8.8", 1.5, 5),
            ("  -0x10", -16.0, 7),
        ] {
            let result = ascii_strtold(text.as_bytes());
            assert_eq!((result.value, result.len), (value, len), "{text}");
        }
    }

    #[test]
    fn hexadecimal_rounding() {
        let next = 1.0 + f64::EPSILON;
        for (text, value) in [
            // Halfway cases go to the even number.
            ("0x1.00000000000008", 1.0),
            ("0x1.000000000000080000000000000000000001", next),
            ("0x1.00000000000007ffffffffffffffffffffff", 1.0),
            ("0x1.00000000000018", 1.0 + 2.0 * f64::EPSILON),
            ("0x1.fffffffffffff8", 2.0),
            ("0x0.8p-1074", 0.0),
            ("0x0.80000000000000000001p-1074", 5e-324),
            ("0x1.8p-1074", 1e-323),
        ] {
            assert_eq!(ascii_strtold(text.as_bytes()).value, value, "{text}");
        }
    }

    #[test]
    fn range_errors() {
        for (text, range_error) in [
            ("1e308", false),
            ("1.7976931348623157e308", false),
            ("1.7976931348623159e308", true),
            ("0x1p1023", false),
            ("0x1p1024", true),
            ("0x1.fffffffffffff8p1023", true),
            // Exact subnormal numbers are fine.
            ("0x1p-1074", false),
            ("0x1p-1075", true),
            ("0x1.8p-1074", true),
            ("5e-324", true),
            ("0", false),
            ("0e-9999", false),
            ("1e-9999", true),
            // The smallest normal number, and the largest one that rounds to it.
            ("2.2250738585072014e-308", false),
            ("2.2250738585072011e-308", true),
            ("0x0.fffffffffffffcp-1022", false),
            ("0x0.fffffffffffff8p-1022", true),
        ] {
            assert_eq!(
                ascii_strtold(text.as_bytes()).range_error,
                range_error,
                "{text}"
            );
        }
        // All 1074 digits of the smallest number.
        let exact = format!("{:.1074}", f64::from_bits(1));
        let result = ascii_strtold(exact.as_bytes());
        assert_eq!((result.value, result.range_error), (5e-324, false));
        assert!(ascii_strtold(format!("{exact}1").as_bytes()).range_error);
    }

    #[test]
    fn limit_of_the_digits() {
        for (text, few_enough) in [
            ("1234", true),
            ("12345", false),
            ("12340", false),
            ("00000000", true),
            ("000001234e99999", true),
            ("0000012345", false),
            ("12.34", true),
            ("123.45", false),
            ("012.34", true),
            ("1234.", true),
            ("12345.", false),
            (".1234", true),
            (".0001", true),
            (".00001", false),
            ("0000.0000", true),
            ("0000.00000", false),
            ("1.0000", false),
            ("1.000", true),
        ] {
            let number = scan_decimal(text.as_bytes()).unwrap();
            let result = number.has_more_digits_than(4, text.as_bytes());
            assert_eq!(result, !few_enough, "{text}");
        }
    }

    /// The flags that a cast in NumPy reports.
    #[test]
    fn strtod_flags() {
        let none = fpstatus::FpFlags::NONE;
        let overflow = fpstatus::FpFlags::OVERFLOW;
        let underflow = fpstatus::FpFlags::UNDERFLOW;
        for (text, flags) in [
            ("0", none),
            ("0e-400", none),
            ("0e400", none),
            ("inf", none),
            ("1.7976931348623159e308", none),
            ("1e310", none),
            ("1e400", none),
            ("123456789e319", overflow),
            ("-1234567890123456e319", overflow),
            ("-1234567890123456e320", none),
            ("0.001234567890123456e337", overflow),
            ("0.001234567890123456e338", none),
            ("123456789012345678e317", overflow),
            ("123456789012345678e318", none),
            // Close to the limit, 2^1077.
            ("1619218026458484e309", none),
            ("1619218026458485e309", overflow),
            ("1e-310", none),
            ("5e-324", none),
            ("1e-330", none),
            ("1e-339", none),
            ("1e-340", underflow),
            ("-1e-511", underflow),
            ("1e-512", none),
            ("1e-9999999999999", none),
            // The exponent refers to the first digit, but the limit to the last one, and to
            // the last of 16 digits if there are more.
            ("9e-340", none),
            ("9e-341", underflow),
            ("1.234567890123456e-496", underflow),
            ("1.234567890123456e-497", none),
            ("1.2345678901234567e-496", underflow),
            ("1.2345678901234567e-497", none),
            ("123456789012345678901234567890e-368", none),
            ("123456789012345678901234567890e-369", underflow),
            ("0.0001000e-335", none),
            ("0.0001000e-336", underflow),
            // Close to the limit, 2^-1128.
            ("2742615278446250e-355", underflow),
            ("2742615278446251e-355", none),
        ] {
            let (result, raised) = fpstatus::capture(|| string_to_double(text.as_bytes()));
            assert_eq!(raised, flags, "{text}");
            let value: f64 = text.parse().unwrap();
            assert_eq!(result, Some((value, text.len())));
        }
    }

    #[test]
    fn strtold_flags() {
        for (text, flags) in [
            ("1", fpstatus::FpFlags::NONE),
            ("-1e400", fpstatus::FpFlags::OVERFLOW),
            ("0x1p1024", fpstatus::FpFlags::OVERFLOW),
            ("1e-400", fpstatus::FpFlags::UNDERFLOW),
            ("1e-310", fpstatus::FpFlags::UNDERFLOW),
            ("0x1p-1074", fpstatus::FpFlags::NONE),
            ("inf", fpstatus::FpFlags::NONE),
        ] {
            let (_, raised) = fpstatus::capture(|| ascii_strtold(text.as_bytes()));
            assert_eq!(raised, flags, "{text}");
        }
    }

    #[test]
    fn integers() {
        assert_eq!(pyos_strtoul(b" 12x"), (12, 3));
        assert_eq!(pyos_strtoul(b"18446744073709551615"), (u64::MAX, 20));
        assert_eq!(pyos_strtoul(b"18446744073709551616 "), (u64::MAX, 20));
        assert_eq!(pyos_strtoul(b" -1"), (0, 1));
        assert_eq!(pyos_strtol(b"9223372036854775807"), (i64::MAX, 19));
        assert_eq!(pyos_strtol(b"9223372036854775808"), (i64::MAX, 19));
        assert_eq!(pyos_strtol(b"-9223372036854775808"), (i64::MIN, 20));
        assert_eq!(pyos_strtol(b"-9223372036854775809"), (i64::MAX, 20));
        assert_eq!(pyos_strtol(b" - x"), (0, 3));
        assert_eq!(strtoll(b"-9223372036854775809"), (i64::MIN, 20));
        assert_eq!(strtoll(b"9223372036854775808"), (i64::MAX, 19));
        assert_eq!(strtoll(b" +7 "), (7, 3));
        assert_eq!(strtoll(b" - 7"), (0, 0));
        assert_eq!(strtoull(b"-1"), (u64::MAX, 2));
        assert_eq!(strtoull(b"-18446744073709551616"), (u64::MAX, 21));
        assert_eq!(strtoull(b"0x10"), (0, 1));
    }

    #[test]
    fn scanned_floats() {
        for (text, value, left) in [
            ("1.5,2", Ok(1.5), ",2"),
            ("\n -1e3 4", Ok(-1000.0), " 4"),
            ("inf", Ok(f64::INFINITY), ""),
            // What could have been a number is gone.
            ("infix", Ok(f64::INFINITY), "x"),
            ("1e+x", Ok(1.0), "x"),
            // Without a digit behind the point there is no exponent.
            ("1.e5", Ok(1.0), "e5"),
            ("nax", Err(ScanError::Mismatch), "x"),
            ("+-1", Err(ScanError::Mismatch), "-1"),
            ("x", Err(ScanError::Mismatch), "x"),
            ("", Err(ScanError::EndOfFile), ""),
            (" ", Err(ScanError::Mismatch), ""),
        ] {
            let mut stream = stream(text.as_bytes());
            assert_eq!(ascii_ftolf(&mut stream), value, "{text}");
            assert_eq!(rest(&mut stream), left.as_bytes(), "{text}");
        }
        let mut stream = stream(b"nan(1) nan");
        assert!(ascii_ftolf(&mut stream).unwrap().is_nan());
        assert!(ascii_ftolf_long(&mut stream).unwrap().is_nan());
        assert_eq!(ascii_ftolf_long(&mut stream), Err(ScanError::EndOfFile));
    }

    #[test]
    fn scanned_floats_are_cut_off() {
        let text = [&b"1"[..], &[b'0'; 200]].concat();
        let mut stream = stream(&text);
        assert_eq!(ascii_ftolf(&mut stream), Ok(1e119));
        assert_eq!(rest(&mut stream).len(), 201 - MAX_SCAN_LEN);
    }

    #[test]
    fn scanned_integers() {
        for (text, signed, unsigned, left) in [
            (" 12 3", Ok(12), Ok(12), " 3"),
            ("-1.5", Ok(-1), Ok(u64::MAX), ".5"),
            ("99999999999999999999", Ok(i64::MAX), Ok(u64::MAX), ""),
            ("-99999999999999999999", Ok(i64::MIN), Ok(u64::MAX), ""),
            (
                "-x",
                Err(ScanError::Mismatch),
                Err(ScanError::Mismatch),
                "x",
            ),
            ("+", Err(ScanError::Mismatch), Err(ScanError::Mismatch), ""),
            (
                "  ",
                Err(ScanError::EndOfFile),
                Err(ScanError::EndOfFile),
                "",
            ),
        ] {
            let mut input = stream(text.as_bytes());
            assert_eq!(scan_signed(&mut input), signed, "{text}");
            assert_eq!(rest(&mut input), left.as_bytes(), "{text}");
            let mut input = stream(text.as_bytes());
            assert_eq!(scan_unsigned(&mut input), unsigned, "{text}");
            assert_eq!(rest(&mut input), left.as_bytes(), "{text}");
        }
    }

    /// A reader that is interrupted before every byte and fails at the end.
    struct Unreliable(&'static [u8], bool);

    impl std::io::Read for Unreliable {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            unreachable!()
        }
    }

    impl std::io::BufRead for Unreliable {
        fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
            self.1 = !self.1;
            if self.1 {
                Err(std::io::ErrorKind::Interrupted.into())
            } else if self.0.is_empty() {
                Err(std::io::ErrorKind::BrokenPipe.into())
            } else {
                Ok(&self.0[..1])
            }
        }

        fn consume(&mut self, amount: usize) {
            self.0 = &self.0[amount..];
        }
    }

    #[test]
    fn stream_errors_end_the_input() {
        let mut stream = ReadStream::new(Unreliable(b"12 3", false));
        assert_eq!(scan_signed(&mut stream), Ok(12));
        assert_eq!(scan_signed(&mut stream), Ok(3));
        assert_eq!(scan_signed(&mut stream), Err(ScanError::EndOfFile));
    }
}
