//! Text to numbers: `float()`, `int()`, `complex()` and `NumPyOS_ascii_strtod`.

use num_bigint::BigInt;
use num_traits::{Num, Zero};
use smallvec::SmallVec;

use super::number::MAX_DECIMAL_DIGITS;
use super::{repr_bytes, repr_str, tables};
use crate::element::c128;
use crate::err;
use crate::error::Result;

/// Text reduced to ASCII.
type Ascii = SmallVec<[u8; 64]>;

fn is_space(c: u8) -> bool {
    matches!(c, b'\t'..=b'\r' | b' ')
}

fn strip(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s
        && is_space(*first)
    {
        s = rest;
    }
    while let [rest @ .., last] = s
        && is_space(*last)
    {
        s = rest;
    }
    s
}

/// `_PyUnicode_TransformDecimalAndSpaceToASCII`: replace white space and decimal digits of
/// all scripts by their ASCII forms. The first other character becomes a `?`, which no number
/// contains, and ends the text. ASCII text stays as it is, but in other text C treats DEL
/// like a character above ASCII.
fn to_ascii(s: &[u32]) -> Ascii {
    let mut out = Ascii::with_capacity(s.len());
    let last_ascii = if s.iter().all(|&c| c <= 0x7f) { 0x7f } else { 0x7e };
    for &c in s {
        match c {
            _ if c <= last_ascii => out.push(c as u8),
            _ if tables::WIDE_SPACE.contains(&c) => out.push(b' '),
            _ => match decimal_value(c) {
                Some(digit) => out.push(b'0' + digit),
                None => {
                    out.push(b'?');
                    break;
                }
            },
        }
    }
    out
}

/// Value of a decimal digit of any script (`unicodedata.decimal`).
pub(crate) fn decimal_value(c: u32) -> Option<u8> {
    let next = tables::DECIMAL_ZEROS.partition_point(|&zero| zero <= c);
    let offset = c - tables::DECIMAL_ZEROS[next.checked_sub(1)?];
    (offset < 10).then_some(offset as u8)
}

/// `_Py_string_to_number_with_underscores`: remove underscores, each of which must stand
/// between two digits. `None` if one does not.
fn remove_underscores(s: &[u8]) -> Option<Ascii> {
    let mut out = Ascii::with_capacity(s.len());
    for (i, &c) in s.iter().enumerate() {
        if c != b'_' {
            out.push(c);
        } else if i == 0
            || !s[i - 1].is_ascii_digit()
            || !s.get(i + 1).is_some_and(u8::is_ascii_digit)
        {
            return None;
        }
    }
    Some(out)
}

fn count_digits(s: &[u8]) -> usize {
    s.iter().take_while(|c| c.is_ascii_digit()).count()
}

/// Does `s` start with `word`, given in lower case, ignoring the case of ASCII letters?
fn starts_with_word(s: &[u8], word: &[u8]) -> bool {
    s.len() >= word.len() && s[..word.len()].eq_ignore_ascii_case(word)
}

/// Powers of ten that `f64` holds exactly.
const EXACT_POWERS: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// A number without a sign at the start of `s` and its length, if its digits and its power of ten
/// are exact: a single operation then rounds correctly. `None` says nothing about `s`.
fn short_number(s: &[u8]) -> Option<(f64, usize)> {
    let mut mantissa = 0u64;
    let mut add_digits = |s: &[u8]| {
        let mut count = 0;
        for &c in s {
            let digit = c.wrapping_sub(b'0');
            if digit > 9 {
                break;
            }
            // Too many digits are found out below.
            mantissa = mantissa.wrapping_mul(10).wrapping_add(digit as u64);
            count += 1;
        }
        count
    };
    let whole = add_digits(s);
    let mut len = whole;
    let mut fraction = 0;
    if s.get(len) == Some(&b'.') {
        fraction = add_digits(&s[len + 1..]);
        len += 1 + fraction;
    }
    if !(1..=19).contains(&(whole + fraction)) || mantissa > 1 << 53 {
        return None;
    }
    let mut power = -(fraction as i32);
    if let Some(b'e' | b'E') = s.get(len) {
        // Two digits, as they are usually printed.
        let [sign @ (b'+' | b'-'), a @ b'0'..=b'9', b @ b'0'..=b'9'] = *s.get(len + 1..len + 4)?
        else {
            return None;
        };
        if s.get(len + 4).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        let exponent = (a - b'0') as i32 * 10 + (b - b'0') as i32;
        power += if sign == b'-' { -exponent } else { exponent };
        len += 4;
    }
    let factor = *EXACT_POWERS.get(power.unsigned_abs() as usize)?;
    let mantissa = mantissa as f64;
    Some((if power < 0 { mantissa / factor } else { mantissa * factor }, len))
}

/// `PyOS_string_to_double`: the longest number, `inf`, `infinity` or `nan` at the start of
/// `s` and its length. There is no white space, and too large numbers are infinite.
pub(crate) fn string_to_double(s: &[u8]) -> Option<(f64, usize)> {
    let sign_len = matches!(s.first(), Some(b'+' | b'-')) as usize;
    let negative = s.first() == Some(&b'-');
    let body = &s[sign_len..];
    if let Some((v, len)) = short_number(body) {
        return Some((if negative { -v } else { v }, sign_len + len));
    }

    let whole = count_digits(body);
    let has_point = body.get(whole) == Some(&b'.');
    let fraction = if has_point { count_digits(&body[whole + 1..]) } else { 0 };
    if whole + fraction == 0 {
        let (v, len) = if starts_with_word(body, b"infinity") {
            (f64::INFINITY, 8)
        } else if starts_with_word(body, b"inf") {
            (f64::INFINITY, 3)
        } else if starts_with_word(body, b"nan") {
            (f64::NAN, 3)
        } else {
            return None;
        };
        return Some((if negative { -v } else { v }, sign_len + len));
    }

    let mantissa_len = whole + has_point as usize + fraction;
    let mut len = mantissa_len;
    let mut exponent = 0i64;
    if let Some(b'e' | b'E') = body.get(len) {
        let after = &body[len + 1..];
        let sign = matches!(after.first(), Some(b'+' | b'-')) as usize;
        let digits = &after[sign..][..count_digits(&after[sign..])];
        if !digits.is_empty() {
            len += 1 + sign + digits.len();
            for &d in digits {
                exponent = exponent.saturating_mul(10).saturating_add((d - b'0') as i64);
            }
            if after[0] == b'-' {
                exponent = -exponent;
            }
        }
    }

    let v = if len < 1000 && exponent.abs() < 10000 {
        // Rust's parser rounds correctly and accepts exactly this syntax.
        std::str::from_utf8(&body[..len]).unwrap().parse().unwrap()
    } else {
        // It loses track of exponents beyond 2^16, which can matter when there are just as
        // many zeros: normalise first.
        let digits = body[..mantissa_len].iter().filter(|&&c| c != b'.');
        let zeros = digits.clone().take_while(|&&c| c == b'0').count();
        let point = exponent.saturating_add(whole as i64 - zeros as i64);
        if zeros == whole + fraction || point < -400 {
            0.0
        } else if point > 400 {
            f64::INFINITY
        } else {
            let mut text = String::from("0.");
            text.extend(digits.skip(zeros).map(|&c| c as char));
            text.push_str(&format!("e{point}"));
            text.parse().unwrap()
        }
    };
    Some((if negative { -v } else { v }, sign_len + len))
}

/// `NumPyOS_ascii_strtod`: read a number from the start of a C string. Returns its value and
/// how many bytes were read, including leading white space.
///
/// Without a number the value is -1 and only white space counts as read. `nan(...)` is
/// accepted, and a NaN is always positive.
pub fn ascii_strtod(s: &[u8]) -> (f64, usize) {
    let start = s.iter().take_while(|&&c| is_space(c)).count();
    let s = &s[start..];
    let sign_len = matches!(s.first(), Some(b'+' | b'-')) as usize;
    let body = &s[sign_len..];
    if starts_with_word(body, b"nan") {
        let mut len = 3;
        if body.get(len) == Some(&b'(') {
            len += 1;
            len +=
                body[len..].iter().take_while(|&&c| c.is_ascii_alphanumeric() || c == b'_').count();
            len += (body.get(len) == Some(&b')')) as usize;
        }
        return (f64::NAN, start + sign_len + len);
    }
    let (v, len) = string_to_double(s).unwrap_or((-1.0, 0));
    (v, start + len)
}

fn float_from_ascii(s: &[u8]) -> Option<f64> {
    let s = strip(s);
    let without;
    let s = if s.contains(&b'_') {
        without = remove_underscores(s)?;
        &without[..]
    } else {
        s
    };
    string_to_double(s).filter(|&(_, len)| len == s.len()).map(|(v, _)| v)
}

/// `float(s)` for a `str`, `None` where Python raises an error.
pub fn parse_float(s: &[u32]) -> Option<f64> {
    float_from_ascii(&to_ascii(s))
}

/// `float(s)` for `bytes`, `None` where Python raises an error.
pub fn parse_float_bytes(s: &[u8]) -> Option<f64> {
    float_from_ascii(s)
}

/// `float(s)` for a `str`, with Python's `ValueError`.
pub fn float_from_str(s: &[u32]) -> Result<f64> {
    parse_float(s).ok_or_else(|| err!(Value, "could not convert string to float: {}", repr_str(s)))
}

/// `float(s)` for `bytes`, with Python's `ValueError`.
pub fn float_from_bytes(s: &[u8]) -> Result<f64> {
    parse_float_bytes(s)
        .ok_or_else(|| err!(Value, "could not convert string to float: {}", repr_bytes(s)))
}

/// `complex(s)` for a `str`, `None` where Python raises an error.
pub fn parse_complex(s: &[u32]) -> Option<c128> {
    complex_from_ascii(&to_ascii(s)).ok()
}

/// `complex(s)` for a `str`, with Python's `ValueError`.
pub fn complex_from_str(s: &[u32]) -> Result<c128> {
    complex_from_ascii(&to_ascii(s)).map_err(|e| match e {
        ComplexError::Underscores => {
            err!(Value, "could not convert string to complex: {}", repr_str(s))
        }
        ComplexError::Malformed => err!(Value, "complex() arg is a malformed string"),
    })
}

/// Which step of the conversion failed: each has its own message.
enum ComplexError {
    Underscores,
    Malformed,
}

fn complex_from_ascii(s: &[u8]) -> std::result::Result<c128, ComplexError> {
    // The C function looks for underscores in front of the first NUL only. If it finds one,
    // the step that removes them also rejects the NUL.
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    let number = if !s[..end].contains(&b'_') {
        complex_inner(s)
    } else if end < s.len() {
        return Err(ComplexError::Underscores);
    } else {
        complex_inner(&remove_underscores(s).ok_or(ComplexError::Underscores)?)
    };
    number.ok_or(ComplexError::Malformed)
}

/// `<float>`, `<float>j`, `<float><signed-float>j`, `<float><sign>j`, `<sign>j` or `j`,
/// optionally in parentheses.
fn complex_inner(s: &[u8]) -> Option<c128> {
    let mut s = strip(s);
    if let [b'(', inner @ .., b')'] = s {
        s = strip(inner);
    }
    let unit = |s: &[u8]| match s.first() {
        Some(b'+') => Some((1.0, 1)),
        Some(b'-') => Some((-1.0, 1)),
        _ => None,
    };
    let (mut re, mut im) = (0.0, None);
    if let Some((v, len)) = string_to_double(s) {
        s = &s[len..];
        if matches!(s.first(), Some(b'+' | b'-')) {
            let (y, len) = string_to_double(s).or_else(|| unit(s))?;
            s = &s[len..];
            re = v;
            im = Some(y);
        } else if matches!(s.first(), Some(b'j' | b'J')) {
            im = Some(v);
        } else {
            re = v;
        }
    } else {
        let (y, len) = unit(s).unwrap_or((1.0, 0));
        s = &s[len..];
        im = Some(y);
    }
    if im.is_some() {
        let (b'j' | b'J', rest) = s.split_first()? else {
            return None;
        };
        s = rest;
    }
    s.is_empty().then_some(c128::new(re, im.unwrap_or(0.0)))
}

/// `int(s, base)` for a `str`, `None` where Python raises an error. `base` is 0 or 2..=36.
pub fn parse_int(s: &[u32], base: u32) -> Option<BigInt> {
    int_from_ascii(&to_ascii(s), base).ok()
}

/// `int(s, base)` for a `str`, with Python's `ValueError`.
pub fn int_from_str(s: &[u32], base: u32) -> Result<BigInt> {
    int_from_ascii(&to_ascii(s), base).map_err(|e| match e {
        IntError::Base => err!(Value, "int() base must be >= 2 and <= 36, or 0"),
        IntError::TooLong(digits) => err!(
            Value,
            "Exceeds the limit ({MAX_DECIMAL_DIGITS} digits) for integer string conversion: \
             value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
        ),
        IntError::Invalid => {
            let text: String = repr_str(s).chars().take(200).collect();
            err!(Value, "invalid literal for int() with base {base}: {text}")
        }
    })
}

enum IntError {
    Base,
    TooLong(usize),
    Invalid,
}

/// `PyLong_FromString`
fn int_from_ascii(s: &[u8], mut base: u32) -> std::result::Result<BigInt, IntError> {
    if base == 1 || base > 36 {
        return Err(IntError::Base);
    }
    // The C function sees the text up to a NUL; its caller then notices that some is left.
    let end = s.iter().position(|&c| c == 0);
    let mut s = strip(&s[..end.unwrap_or(s.len())]);
    let negative = s.first() == Some(&b'-');
    if matches!(s.first(), Some(b'+' | b'-')) {
        s = &s[1..];
    }

    let prefix = match s {
        [b'0', b'x' | b'X', ..] => 16,
        [b'0', b'o' | b'O', ..] => 8,
        [b'0', b'b' | b'B', ..] => 2,
        _ => 0,
    };
    let mut must_be_zero = false;
    if base == 0 {
        // Old octal literals such as 017 are invalid, but 00 is fine.
        must_be_zero = prefix == 0 && s.first() == Some(&b'0');
        base = if prefix != 0 { prefix } else { 10 };
    }
    if prefix == base {
        s = &s[2..];
        // One underscore may follow the prefix.
        if s.first() == Some(&b'_') {
            s = &s[1..];
        }
    }

    // Single underscores may separate digits.
    let mut digits = Ascii::with_capacity(s.len());
    let mut previous = b'_';
    for &c in s {
        if c != b'_' {
            if !(c as char).is_digit(base) {
                return Err(IntError::Invalid);
            }
            digits.push(c);
        } else if previous == b'_' {
            return Err(IntError::Invalid);
        }
        previous = c;
    }
    if previous == b'_' {
        return Err(IntError::Invalid);
    }
    if !base.is_power_of_two() && digits.len() > MAX_DECIMAL_DIGITS {
        return Err(IntError::TooLong(digits.len()));
    }
    if end.is_some() {
        return Err(IntError::Invalid);
    }

    let digits = std::str::from_utf8(&digits).expect("only ASCII digits");
    let v = match i64::from_str_radix(digits, base) {
        Ok(v) => BigInt::from(v),
        Err(_) => BigInt::from_str_radix(digits, base).map_err(|_| IntError::Invalid)?,
    };
    if must_be_zero && !v.is_zero() {
        return Err(IntError::Invalid);
    }
    Ok(if negative { -v } else { v })
}
