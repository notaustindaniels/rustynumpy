//! Conversion of the fields that `np.loadtxt` splits a line into.
//!
//! Port of `str_to_int.h` and `conversions.c` in
//! `numpy/_core/src/multiarray/textreading`.  Fields are slices of UCS4 code points.
//! A function returns `None` if the text cannot be converted, for which `loadtxt`
//! raises "could not convert string ... to ... at row ..., column ...".

use super::numpyos::string_to_double;
use crate::unicode::is_space;
use rnp_math::Complex;

#[inline]
fn at(text: &[u32], index: usize) -> u32 {
    text.get(index).copied().unwrap_or(0)
}

#[inline]
fn skip_spaces(text: &[u32], mut pos: usize) -> usize {
    while text.get(pos).is_some_and(|&ch| is_space(ch)) {
        pos += 1;
    }
    pos
}

#[inline]
fn digit(text: &[u32], index: usize) -> Option<u32> {
    let digit = at(text, index).wrapping_sub('0' as u32);
    (digit < 10).then_some(digit)
}

/// `str_to_int64`: an integer between `min` and `max`, surrounded by optional
/// whitespace.
///
/// Unlike Python's `int()` this takes neither underscores nor non-ASCII digits.
pub fn str_to_int64(text: &[u32], min: i64, max: i64) -> Option<i64> {
    let mut pos = skip_spaces(text, 0);
    let negative = at(text, pos) == '-' as u32;
    if negative || at(text, pos) == '+' as u32 {
        pos += 1;
    }
    let start = pos;
    let mut number = 0i64;
    while let Some(digit) = digit(text, pos) {
        let digit = digit as i64;
        number = number.checked_mul(10)?;
        number = if negative {
            number.checked_sub(digit)?
        } else {
            number.checked_add(digit)?
        };
        if number < min || number > max {
            return None;
        }
        pos += 1;
    }
    (pos > start && skip_spaces(text, pos) == text.len()).then_some(number)
}

/// `str_to_uint64`: an integer up to `max`, surrounded by optional whitespace.
///
/// A minus sign is not accepted, not even for zero.
pub fn str_to_uint64(text: &[u32], max: u64) -> Option<u64> {
    let mut pos = skip_spaces(text, 0);
    if at(text, pos) == '+' as u32 {
        pos += 1;
    }
    let start = pos;
    let mut number = 0u64;
    while let Some(digit) = digit(text, pos) {
        number = number.checked_mul(10)?.checked_add(digit as u64)?;
        if number > max {
            return None;
        }
        pos += 1;
    }
    (pos > start && skip_spaces(text, pos) == text.len()).then_some(number)
}

/// A dtype for which `np.loadtxt` has a fast conversion.
///
/// All other dtypes go through a Python string, for which there is
/// [`super::python`].
pub trait FromField: Sized {
    /// Converts a field.  `imaginary_unit` is the character that ends the imaginary
    /// part of a complex number, `j` by default.
    ///
    /// ```
    /// use rnp_format::parse::textreading::FromField;
    /// let ucs4 = |text: &str| text.chars().map(u32::from).collect::<Vec<_>>();
    /// assert_eq!(i8::from_field(&ucs4(" 127"), 'j'), Some(127));
    /// assert_eq!(i8::from_field(&ucs4("128"), 'j'), None);
    /// assert_eq!(f64::from_field(&ucs4("1.5 "), 'j'), Some(1.5));
    /// ```
    fn from_field(text: &[u32], imaginary_unit: char) -> Option<Self>;
}

macro_rules! from_field_int {
    ($($type:ident => |$text:ident| $value:expr),* $(,)?) => {
        $(impl FromField for $type {
            fn from_field($text: &[u32], _: char) -> Option<$type> {
                // The parser has checked the range.
                $value.map(|value| value as $type)
            }
        })*
    };
}

from_field_int!(
    i8 => |text| str_to_int64(text, i8::MIN as i64, i8::MAX as i64),
    i16 => |text| str_to_int64(text, i16::MIN as i64, i16::MAX as i64),
    i32 => |text| str_to_int64(text, i32::MIN as i64, i32::MAX as i64),
    i64 => |text| str_to_int64(text, i64::MIN, i64::MAX),
    u8 => |text| str_to_uint64(text, u8::MAX as u64),
    u16 => |text| str_to_uint64(text, u16::MAX as u64),
    u32 => |text| str_to_uint64(text, u32::MAX as u64),
    u64 => |text| str_to_uint64(text, u64::MAX),
);

/// `npy_to_bool`: true for all integers but 0.
impl FromField for bool {
    fn from_field(text: &[u32], _: char) -> Option<bool> {
        str_to_int64(text, i64::MIN, i64::MAX).map(|value| value != 0)
    }
}

/// `double_from_ucs4` without the handling of whitespace: parses the number that
/// starts at `pos` and returns the index behind it.
fn parse_double(text: &[u32], pos: usize) -> Option<(f64, usize)> {
    // Usually there is no need for an allocation.
    let mut stack = [0u8; 128];
    let heap: Vec<u8>;
    let ascii = text.get(pos..)?.iter().take_while(|&&ch| ch < 128);
    let len = ascii.clone().count();
    let ascii = if len <= stack.len() {
        for (slot, &ch) in stack.iter_mut().zip(ascii) {
            *slot = ch as u8;
        }
        &stack[..len]
    } else {
        heap = ascii.map(|&ch| ch as u8).collect();
        &heap
    };
    string_to_double(ascii).map(|(value, len)| (value, pos + len))
}

/// `npy_to_double`.  Like `float()`, but without underscores and non-ASCII digits.
impl FromField for f64 {
    fn from_field(text: &[u32], _: char) -> Option<f64> {
        let (value, end) = parse_double(text, skip_spaces(text, 0))?;
        (skip_spaces(text, end) == text.len()).then_some(value)
    }
}

/// `npy_to_float`: rounds to double precision first.
impl FromField for f32 {
    fn from_field(text: &[u32], imaginary_unit: char) -> Option<f32> {
        f64::from_field(text, imaginary_unit).map(|value| value as f32)
    }
}

/// `to_complex_int`: `<real>`, `<imag>j` or `<real><signed imag>j`, optionally in
/// parentheses.  A plus sign may be followed by another sign, as in `1+-2j`.
impl FromField for Complex<f64> {
    fn from_field(text: &[u32], imaginary_unit: char) -> Option<Complex<f64>> {
        let is = |pos: usize, ch: char| at(text, pos) == ch as u32;
        let mut pos = skip_spaces(text, 0);
        let parenthesis = is(pos, '(');
        if parenthesis {
            // Allow whitespace within the parentheses: "( 1j)".
            pos = skip_spaces(text, pos + 1);
        }
        let (value, mut end) = parse_double(text, pos)?;
        let (mut re, mut im) = (value, 0.0);
        if end == text.len() {
            // No imaginary part in the string (e.g. "3.5").
            return (!parenthesis).then_some(Complex::new(re, im));
        }
        if is(end, imaginary_unit) {
            // Only an imaginary part (e.g. "1.5j").
            im = value;
            re = 0.0;
            end += 1;
        } else if is(end, '+') || is(end, '-') {
            // Advance to support +- (and ++).
            end += is(end, '+') as usize;
            (im, end) = parse_double(text, end)?;
            if !is(end, imaginary_unit) {
                return None;
            }
            end += 1;
        }
        if parenthesis {
            // Allow whitespace inside parentheses as in "(1+2j )" or "( 1j )".
            end = skip_spaces(text, end);
            if !is(end, ')') {
                return None;
            }
            end += 1;
        }
        (skip_spaces(text, end) == text.len()).then_some(Complex::new(re, im))
    }
}

impl FromField for Complex<f32> {
    fn from_field(text: &[u32], imaginary_unit: char) -> Option<Complex<f32>> {
        let value = Complex::<f64>::from_field(text, imaginary_unit)?;
        Some(Complex::new(value.re as f32, value.im as f32))
    }
}

/// `npy_to_string`: stores a field in an `S` element, truncating it or padding it
/// with NULs.
///
/// Characters are encoded as Latin-1.  Returns `None` if that is impossible.
pub fn field_to_bytes(text: &[u32], out: &mut [u8]) -> Option<()> {
    let len = text.len().min(out.len());
    for (slot, &ch) in out.iter_mut().zip(text) {
        *slot = u8::try_from(ch).ok()?;
    }
    out[len..].fill(0);
    Some(())
}

/// `npy_to_unicode`: stores a field in a `U` element, truncating it or padding it with
/// NULs.
pub fn field_to_ucs4(text: &[u32], out: &mut [u32]) {
    let len = text.len().min(out.len());
    out[..len].copy_from_slice(&text[..len]);
    out[len..].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ucs4(text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }

    fn field<T: FromField>(text: &str) -> Option<T> {
        T::from_field(&ucs4(text), 'j')
    }

    #[test]
    fn integers() {
        assert_eq!(field(" -128 "), Some(i8::MIN));
        assert_eq!(field::<i8>("-129"), None);
        assert_eq!(field("+255"), Some(u8::MAX));
        assert_eq!(field::<u8>("256"), None);
        assert_eq!(field::<u8>("-0"), None);
        assert_eq!(field("9223372036854775807"), Some(i64::MAX));
        assert_eq!(field::<i64>("9223372036854775808"), None);
        assert_eq!(field("-9223372036854775808"), Some(i64::MIN));
        assert_eq!(field::<i64>("-9223372036854775809"), None);
        assert_eq!(field("18446744073709551615"), Some(u64::MAX));
        assert_eq!(field::<u64>("18446744073709551616"), None);
        assert_eq!(field("\u{2003}5\u{a0}"), Some(5i16));
        for text in [
            "", " ", "+", "-", "1 2", "1_0", "1.0", "1e1", "\u{661}", "1\0", "- 1",
        ] {
            assert_eq!(field::<i32>(text), None, "{text}");
            assert_eq!(field::<u32>(text), None, "{text}");
        }
        assert_eq!(field("0"), Some(false));
        assert_eq!(field("-3"), Some(true));
        assert_eq!(field::<bool>("True"), None);
    }

    #[test]
    fn floats() {
        assert_eq!(field(" 1.5e3 "), Some(1500.0));
        assert_eq!(field("-inf"), Some(f32::NEG_INFINITY));
        assert_eq!(field("1e39"), Some(f32::INFINITY));
        for text in ["", "x", "1 2", "1_0", "1\u{661}", "0x1", "1."] {
            assert_eq!(field::<f64>(text), (text == "1.").then_some(1.0), "{text}");
        }
        // Longer than the buffer on the stack.
        let digits = "0".repeat(500);
        assert_eq!(field(&format!("0.{digits}1e501")), Some(1.0));
    }

    #[test]
    fn complex_numbers() {
        for (text, re, im) in [
            ("1", 1.0, 0.0),
            (" 1j ", 0.0, 1.0),
            ("1+2j", 1.0, 2.0),
            ("1-2j", 1.0, -2.0),
            ("1+-2j", 1.0, -2.0),
            ("1++2j", 1.0, 2.0),
            ("( 1+2j )", 1.0, 2.0),
            ("(1j)", 0.0, 1.0),
            ("(1)", 1.0, 0.0),
        ] {
            assert_eq!(field(text), Some(Complex::new(re, im)), "{text}");
            assert_eq!(
                field(text),
                Some(Complex::new(re as f32, im as f32)),
                "{text}"
            );
        }
        for text in [
            "", "j", "1+j", "1+2", "1+2i", "1 +2j", "(1", "1+2j)", "1--+2j", "()",
        ] {
            assert_eq!(field::<Complex<f64>>(text), None, "{text}");
        }
        assert_eq!(
            Complex::from_field(&ucs4("1+2i"), 'i'),
            Some(Complex::new(1.0, 2.0))
        );
        assert_eq!(Complex::<f64>::from_field(&ucs4("1+2j"), 'i'), None);
    }

    #[test]
    fn text() {
        let mut bytes = [1u8; 4];
        assert_eq!(field_to_bytes(&ucs4("a\u{ff}"), &mut bytes), Some(()));
        assert_eq!(bytes, [b'a', 0xff, 0, 0]);
        assert_eq!(field_to_bytes(&ucs4("abcdef"), &mut bytes), Some(()));
        assert_eq!(&bytes, b"abcd");
        assert_eq!(field_to_bytes(&ucs4("\u{100}"), &mut bytes), None);
        // Only the part that is stored matters.
        assert_eq!(field_to_bytes(&ucs4("abcd\u{100}"), &mut bytes), Some(()));

        let mut units = [1u32; 3];
        field_to_ucs4(&ucs4("\u{1f600}"), &mut units);
        assert_eq!(units, [0x1f600, 0, 0]);
        field_to_ucs4(&ucs4("abcd"), &mut units);
        assert_eq!(units, ['a', 'b', 'c'].map(u32::from));
    }
}
