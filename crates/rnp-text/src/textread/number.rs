//! Parsing of floating point numbers and integers in ASCII text.
//!
//! These are the functions that NumPy's text readers call:
//! `PyOS_string_to_double`, `PyOS_strtol` and `PyOS_strtoul` of CPython
//! (`Python/pystrtod.c`, `Python/dtoa.c`, `Python/mystrtoul.c`), `strtoll` and
//! `strtoull` of the C library, and `NumPyOS_ascii_strtod` and
//! `NumPyOS_ascii_strtold` of `_core/src/common/numpyos.c`.  All of them parse
//! the longest prefix that is a number and tell how long it is.

/// `NumPyOS_ascii_isspace`, which is also `Py_ISSPACE` and `isspace` in the C
/// locale.
#[inline]
pub(super) fn is_ascii_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t'..=b'\r')
}

#[inline]
fn skip_spaces(s: &[u8]) -> usize {
    let spaces = s.iter().position(|&c| !is_ascii_space(c));
    spaces.unwrap_or(s.len())
}

/// End of the digits that start at `start`.
#[inline]
fn skip_digits(s: &[u8], mut start: usize) -> usize {
    while s.get(start).is_some_and(u8::is_ascii_digit) {
        start += 1;
    }
    start
}

/// Whether there is a sign at `i`, as the number of characters.
#[inline]
fn sign_len(s: &[u8], i: usize) -> usize {
    usize::from(matches!(s.get(i), Some(b'+' | b'-')))
}

fn starts_with_ignoring_case(s: &[u8], word: &[u8]) -> bool {
    s.get(..word.len())
        .is_some_and(|start| start.eq_ignore_ascii_case(word))
}

/// `PyOS_string_to_double` with an end pointer: the value of the longest prefix
/// that is a number and its length, or `None` if there is none.
///
/// Numbers that are too large become infinite.
pub(super) fn string_to_double(s: &[u8]) -> Option<(f64, usize)> {
    let sign = sign_len(s, 0);
    let mut end = skip_digits(s, sign);
    let mut digits = end - sign;
    if s.get(end) == Some(&b'.') {
        let fraction_end = skip_digits(s, end + 1);
        digits += fraction_end - (end + 1);
        end = fraction_end;
    }
    if digits == 0 {
        return inf_or_nan(s);
    }
    let mantissa_end = end;
    let mut exponent = &[][..];
    if matches!(s.get(end), Some(b'e' | b'E')) {
        let start = end + 1 + sign_len(s, end + 1);
        let exponent_end = skip_digits(s, start);
        if exponent_end > start {
            exponent = &s[start..exponent_end];
            end = exponent_end;
        }
    }

    // Rust's parser is correctly rounded, like the one of CPython, but does not
    // look at all digits of the exponent if it is above 65535.
    let value = if exponent.len() > 4 {
        let negative = s[mantissa_end + 1] == b'-';
        parse_with_large_exponent(&s[sign..mantissa_end], exponent, negative)
    } else {
        parse(&s[sign..end])
    };
    Some((if s[0] == b'-' { -value } else { value }, end))
}

/// Parses a number that consists only of ASCII characters.
#[inline]
fn parse(number: &[u8]) -> f64 {
    std::str::from_utf8(number)
        .ok()
        .and_then(|number| number.parse().ok())
        .expect("the syntax of the number has been checked")
}

#[cold]
fn parse_with_large_exponent(mantissa: &[u8], exponent: &[u8], negative: bool) -> f64 {
    // The bounds of `_Py_dg_strtod`.
    const MAX_ABS_EXPONENT: i64 = 1_100_000_000;
    let exponent = {
        let zeros = exponent.iter().take_while(|&&c| c == b'0').count();
        let digits = &exponent[zeros..];
        let value = if digits.len() > 9 {
            MAX_ABS_EXPONENT
        } else {
            digits
                .iter()
                .fold(0, |value, &c| value * 10 + i64::from(c - b'0'))
        };
        if negative { -value } else { value }
    };

    // Normalise to 0.d1d2d3... with d1 != 0.
    let point = mantissa.iter().position(|&c| c == b'.');
    let point = point.unwrap_or(mantissa.len());
    let digits = mantissa.iter().copied().filter(|&c| c != b'.');
    let zeros = digits.clone().take_while(|&c| c == b'0').count();
    let mut number = b"0.0".to_vec();
    number.extend(digits.skip(zeros));
    if number.len() == 3 {
        return 0.0;
    }
    let exponent = exponent + point as i64 - zeros as i64 + 1;
    // Anything beyond this is zero or infinite.
    number.extend(format!("e{}", exponent.clamp(-9999, 9999)).bytes());
    parse(&number)
}

/// `_Py_parse_inf_or_nan`
fn inf_or_nan(s: &[u8]) -> Option<(f64, usize)> {
    let sign = sign_len(s, 0);
    let word = &s[sign..];
    let (value, len) = if starts_with_ignoring_case(word, b"infinity") {
        (f64::INFINITY, 8)
    } else if starts_with_ignoring_case(word, b"inf") {
        (f64::INFINITY, 3)
    } else if starts_with_ignoring_case(word, b"nan") {
        (f64::NAN, 3)
    } else {
        return None;
    };
    Some((if s[0] == b'-' { -value } else { value }, sign + len))
}

/// `NumPyOS_ascii_strtod`: skips whitespace, and `nan` may be followed by
/// characters in parentheses.
///
/// If there is no number the value is -1, but the length includes the
/// whitespace.
pub(super) fn ascii_strtod(s: &[u8]) -> (f64, usize) {
    let spaces = skip_spaces(s);
    let s = &s[spaces..];

    let word = sign_len(s, 0);
    if starts_with_ignoring_case(&s[word..], b"nan") {
        let mut end = word + 3;
        if s.get(end) == Some(&b'(') {
            end += 1;
            while matches!(s.get(end), Some(c) if c.is_ascii_alphanumeric() || *c == b'_') {
                end += 1;
            }
            end += usize::from(s.get(end) == Some(&b')'));
        }
        return (f64::NAN, spaces + end);
    }
    match string_to_double(s) {
        Some((value, end)) => (value, spaces + end),
        None => (-1.0, spaces),
    }
}

/// `NumPyOS_ascii_strtold`, but the result has the precision of `f64`.
///
/// This is mostly `strtold` of the C library.  In contrast to [`ascii_strtod`]
/// it knows hexadecimal numbers, and the value is 0 if there is no number.
pub(super) fn ascii_strtold(s: &[u8]) -> (f64, usize) {
    let spaces = skip_spaces(s);
    if let Some((value, len)) = hexadecimal(&s[spaces..]) {
        return (value, spaces + len);
    }
    match ascii_strtod(s) {
        (_, len) if len == spaces => (0.0, spaces),
        number => number,
    }
}

/// Parses a number like `-0x1.8p3`.  `None` if there are no hexadecimal digits.
fn hexadecimal(s: &[u8]) -> Option<(f64, usize)> {
    let start = sign_len(s, 0);
    if !starts_with_ignoring_case(&s[start..], b"0x") {
        return None;
    }
    // The significant digits as far as they fit into 64 bits, and whether one
    // of the others is not zero.
    let mut mantissa = 0u64;
    let mut rest = false;
    let mut exponent = 0i64;
    let mut end = start + 2;
    let mut any = false;
    let mut in_fraction = false;
    loop {
        match s.get(end).copied() {
            Some(b'.') if !in_fraction => in_fraction = true,
            Some(c) if c.is_ascii_hexdigit() => {
                any = true;
                let digit = char::from(c).to_digit(16).unwrap_or(0);
                if mantissa >> 60 == 0 {
                    mantissa = mantissa << 4 | u64::from(digit);
                    exponent -= 4 * i64::from(in_fraction);
                } else {
                    rest |= digit != 0;
                    exponent += 4 * i64::from(!in_fraction);
                }
            }
            _ => break,
        }
        end += 1;
    }
    if !any {
        return None;
    }
    if matches!(s.get(end), Some(b'p' | b'P')) {
        let digits = end + 1 + sign_len(s, end + 1);
        let exponent_end = skip_digits(s, digits);
        if exponent_end > digits {
            // Saturates far beyond any number that can be written.
            let value = s[digits..exponent_end].iter().fold(0i64, |value, &c| {
                (value * 10 + i64::from(c - b'0')).min(i64::MAX / 100)
            });
            exponent += if s[end + 1] == b'-' { -value } else { value };
            end = exponent_end;
        }
    }
    let value = scale(mantissa | u64::from(rest), exponent);
    Some((if s[0] == b'-' { -value } else { value }, end))
}

/// `mantissa * 2^exponent`, rounded to the nearest number and in case of a tie
/// to the even one.
fn scale(mantissa: u64, exponent: i64) -> f64 {
    if mantissa == 0 {
        return 0.0;
    }
    // Now `mantissa` is between 2^63 and 2^64, and `exponent` belongs to its
    // highest bit.
    let zeros = mantissa.leading_zeros();
    let mantissa = mantissa << zeros;
    let exponent = exponent + 63 - i64::from(zeros);
    if exponent > 1023 {
        return f64::INFINITY;
    }
    // Subnormal numbers have fewer bits.
    let bits = (exponent + 1075).min(53);
    if bits < 0 {
        return 0.0;
    }
    let dropped = 64 - bits as u32;
    let kept = mantissa.checked_shr(dropped).unwrap_or(0);
    let half = 1 << (dropped - 1);
    let remainder = mantissa & (half | (half - 1));
    let up = remainder > half || (remainder == half && kept % 2 == 1);
    // The highest bit of `kept` and a carry add to the exponent.
    let biased = (exponent + 1022).max(0) as u64;
    f64::from_bits((biased << 52) + kept + u64::from(up))
}

/// `PyOS_strtoul` in base 10: skips whitespace, but does not accept a sign.
///
/// The length includes the whitespace even if there are no digits.
pub(super) fn py_strtoul(s: &[u8]) -> (u64, usize) {
    let start = skip_spaces(s);
    let (value, end) = saturating_digits(s, start);
    (value, end)
}

/// `PyOS_strtol` in base 10.  There may be whitespace after the sign, and
/// numbers that are too small give the largest value.
pub(super) fn py_strtol(s: &[u8]) -> (i64, usize) {
    let mut start = skip_spaces(s);
    let negative = s.get(start) == Some(&b'-');
    start += sign_len(s, start);
    let (value, end) = py_strtoul(&s[start..]);
    let result = if value <= i64::MAX as u64 {
        let value = value as i64;
        if negative { -value } else { value }
    } else if negative && value == i64::MIN.unsigned_abs() {
        i64::MIN
    } else {
        i64::MAX
    };
    (result, start + end)
}

/// `strtoll` in base 10.  The length is zero if there is no number.
pub(super) fn c_strtoll(s: &[u8]) -> (i64, usize) {
    let mut start = skip_spaces(s);
    let negative = s.get(start) == Some(&b'-');
    start += sign_len(s, start);
    let (value, end) = saturating_digits(s, start);
    let value = if negative {
        0i64.checked_sub_unsigned(value).unwrap_or(i64::MIN)
    } else {
        i64::try_from(value).unwrap_or(i64::MAX)
    };
    (value, if end == start { 0 } else { end })
}

/// `strtoull` in base 10.  Negative numbers wrap around.  The length is zero if
/// there is no number.
pub(super) fn c_strtoull(s: &[u8]) -> (u64, usize) {
    let mut start = skip_spaces(s);
    let negative = s.get(start) == Some(&b'-');
    start += sign_len(s, start);
    let end = skip_digits(s, start);
    let value = match parse_digits(&s[start..end]) {
        Some(value) if negative => value.wrapping_neg(),
        Some(value) => value,
        None => u64::MAX,
    };
    (value, if end == start { 0 } else { end })
}

/// The value of the digits that start at `start` or the largest value, and their
/// end.
fn saturating_digits(s: &[u8], start: usize) -> (u64, usize) {
    let end = skip_digits(s, start);
    (parse_digits(&s[start..end]).unwrap_or(u64::MAX), end)
}

fn parse_digits(digits: &[u8]) -> Option<u64> {
    digits.iter().try_fold(0u64, |value, &c| {
        value.checked_mul(10)?.checked_add(u64::from(c - b'0'))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats() {
        for (text, value, len) in [
            ("1.5", 1.5, 3),
            ("-1.5e3x", -1500.0, 6),
            ("+.5", 0.5, 3),
            ("5.", 5.0, 2),
            ("1e", 1.0, 1),
            ("1e+", 1.0, 1),
            ("1E-2", 0.01, 4),
            ("1_000", 1.0, 1),
            ("0x10", 0.0, 1),
            ("inf", f64::INFINITY, 3),
            ("-InFiNiTyy", f64::NEG_INFINITY, 9),
            ("infinit", f64::INFINITY, 3),
            ("1e400", f64::INFINITY, 5),
            ("-1e-400", -0.0, 7),
            ("1e00000000000000000001", 10.0, 22),
            ("1e99999999999999999999", f64::INFINITY, 22),
            ("0e99999999999999999999", 0.0, 22),
            ("1e-99999999999999999999", 0.0, 23),
        ] {
            let (parsed, end) = string_to_double(text.as_bytes()).unwrap();
            assert_eq!((parsed.to_bits(), end), (value.to_bits(), len), "{text}");
        }
        for text in ["", "+", ".", "-.", "e5", ".e5", " 1", "in", "na", "x"] {
            assert_eq!(string_to_double(text.as_bytes()), None, "{text}");
        }
        for text in ["nan", "+nan", "-NaN"] {
            let (value, end) = string_to_double(text.as_bytes()).unwrap();
            assert_eq!(end, text.len());
            assert_eq!(value.is_sign_negative(), text.starts_with('-'));
            assert!(value.is_nan());
        }
    }

    #[test]
    fn mantissa_and_exponent_that_cancel() {
        for n in [70_000, 1_000_000] {
            let zeros = "0".repeat(n);
            for (text, value) in [
                (format!("0.{zeros}125e{n}"), 0.125),
                (format!("125{zeros}e-{n}"), 125.0),
                (format!("0012.5{zeros}e00000000001"), 125.0),
                (format!("0.{zeros}e{n}"), 0.0),
            ] {
                assert_eq!(string_to_double(text.as_bytes()), Some((value, text.len())));
            }
        }
    }

    #[test]
    fn strtod() {
        assert_eq!(ascii_strtod(b" \t\n\x0b\x0c\r1 "), (1.0, 7));
        assert_eq!(ascii_strtod(b"  x"), (-1.0, 2));
        assert_eq!(ascii_strtod(b""), (-1.0, 0));
        assert_eq!(ascii_strtod(b"-inf"), (f64::NEG_INFINITY, 4));
        for (text, len) in [("-nan(a_1)", 9), ("nan(a", 5), ("nan()", 5), ("NaN(-)", 4)] {
            let (value, end) = ascii_strtod(text.as_bytes());
            assert!(value.is_nan() && value.is_sign_positive());
            assert_eq!(end, len);
        }
    }

    #[test]
    fn strtold() {
        assert_eq!(ascii_strtold(b" 1.5e1,"), (15.0, 6));
        assert_eq!(ascii_strtold(b"-infinity"), (f64::NEG_INFINITY, 9));
        assert_eq!(ascii_strtold(b"  x"), (0.0, 2));
        assert_eq!(ascii_strtold(b" 0x10 "), (16.0, 5));
        for (text, value, len) in [
            ("0x1.8p3", 12.0, 7),
            ("-0X.8P-1", -0.25, 8),
            ("+0xaB.cp+1x", 343.5, 10),
            ("0x1.", 1.0, 4),
            ("0x1p", 1.0, 3),
            ("0x1p-", 1.0, 3),
            ("0x1.2.3", 1.125, 5),
            ("-0x0", -0.0, 4),
            // No hexadecimal number, but a zero.
            ("0x", 0.0, 1),
            ("0x.", 0.0, 1),
            ("-0x.p1", -0.0, 2),
            // Rounding to 53 bits.
            ("0x1.00000000000008", 1.0, 18),
            (
                "0x1.00000000000008000000000000000000001",
                1.0f64.next_up(),
                39,
            ),
            ("0x1.00000000000018", 1.0f64.next_up().next_up(), 18),
            ("0x1.fffffffffffff8", 2.0, 18),
            (
                "0x100000000000008000000000000000001",
                2f64.powi(128) + 2f64.powi(76),
                35,
            ),
            // Large and small numbers.
            ("0x1.fffffffffffffp1023", f64::MAX, 22),
            ("0x1.fffffffffffff8p1023", f64::INFINITY, 23),
            ("0x1p1024", f64::INFINITY, 8),
            ("0x1p-1022", f64::MIN_POSITIVE, 9),
            ("0x1.ffffffffffffep-1023", f64::MIN_POSITIVE.next_down(), 23),
            ("0x1.fffffffffffffp-1023", f64::MIN_POSITIVE, 23),
            ("0x1p-1074", 5e-324, 9),
            ("0x3p-1075", 1e-323, 9),
            ("0x1.8p-1075", 5e-324, 11),
            ("0x1p-1075", 0.0, 9),
            ("0x1.8p-1076", 0.0, 11),
            ("0x1p99999999999999999999", f64::INFINITY, 24),
            ("0x1p-99999999999999999999", 0.0, 25),
            ("0x0p99999999999999999999", 0.0, 24),
        ] {
            let (parsed, end) = ascii_strtold(text.as_bytes());
            assert_eq!((parsed.to_bits(), end), (value.to_bits(), len), "{text}");
        }
        // Digits and the exponent can cancel each other.
        let text = format!("0x1{}p-40000", "0".repeat(10_000));
        assert_eq!(ascii_strtold(text.as_bytes()), (1.0, text.len()));
        let text = format!("0x0.{}1p40004", "0".repeat(10_000));
        assert_eq!(ascii_strtold(text.as_bytes()), (1.0, text.len()));
    }

    #[test]
    fn integers() {
        assert_eq!(py_strtol(b" - 5x"), (-5, 4));
        assert_eq!(py_strtol(b"  "), (0, 2));
        assert_eq!(py_strtol(b" +x"), (0, 2));
        assert_eq!(py_strtol(b"-9223372036854775808"), (i64::MIN, 20));
        assert_eq!(py_strtol(b"-9223372036854775809"), (i64::MAX, 20));
        assert_eq!(py_strtol(b"9223372036854775808 "), (i64::MAX, 19));
        assert_eq!(py_strtoul(b" 010"), (10, 4));
        assert_eq!(py_strtoul(b"+1"), (0, 0));
        assert_eq!(py_strtoul(b"99999999999999999999"), (u64::MAX, 20));
        assert_eq!(c_strtoll(b" -5"), (-5, 3));
        assert_eq!(c_strtoll(b" - 5"), (0, 0));
        assert_eq!(c_strtoll(b"-9223372036854775808"), (i64::MIN, 20));
        assert_eq!(c_strtoll(b"-9223372036854775809"), (i64::MIN, 20));
        assert_eq!(c_strtoll(b"9223372036854775808"), (i64::MAX, 19));
        assert_eq!(c_strtoull(b"-1"), (u64::MAX, 2));
        assert_eq!(c_strtoull(b"-99999999999999999999"), (u64::MAX, 21));
        assert_eq!(c_strtoull(b"x"), (0, 0));
    }
}
