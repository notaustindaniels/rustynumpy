//! Python's conversions from text to numbers.
//!
//! NumPy casts string arrays to numbers by calling `int()`, `float()` and
//! `complex()` on the elements (`numpy/_core/src/multiarray/arraytypes.c.src`), so
//! this module ports `PyLong_FromString`, `PyFloat_FromString` and
//! `complex_subtype_from_string` with their helpers from CPython 3.13, including
//! their error messages.  The checks that NumPy adds when it stores a Python
//! integer or a double in an array are here as well.

use super::numpyos::{ascii_strtold, string_to_double};
use super::{at, count_spaces, is_space};
use crate::error::{Error, Undecodable};
use crate::pyrepr::{repr_bytes, repr_ucs4};
use crate::scalar::{IntScalar, LegacyMode, bytes_repr, str_repr};
use crate::unicode;
use rnp_math::{c128, f16};
use std::ops::RangeInclusive;

/// How an error message shows the text that could not be converted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Literal {
    /// As a Python `str` or `bytes`: `'abc'`.
    #[default]
    Python,
    /// As a NumPy scalar, which is what casting an array passes to Python:
    /// `np.str_('abc')`, or `'abc'` depending on the `legacy` print option.
    NumPy(LegacyMode),
}

impl Literal {
    fn str(self, text: &[u32]) -> String {
        match self {
            Literal::Python => repr_ucs4(text),
            Literal::NumPy(legacy) => str_repr(text, legacy),
        }
    }

    fn bytes(self, text: &[u8]) -> String {
        match self {
            Literal::Python => repr_bytes(text),
            Literal::NumPy(legacy) => bytes_repr(text, legacy),
        }
    }
}

/// How NumPy converts an `S` element to a boolean.
///
/// This does not look for a number or a word: like for Python's `bool()`, all strings
/// but the empty one are true.  The NULs that elements are padded with do not count.
///
/// ```
/// use rnp_format::parse::python::bool_from_bytes;
/// assert!(bool_from_bytes(b"False") && bool_from_bytes(b"0\0\0"));
/// assert!(!bool_from_bytes(b"") && !bool_from_bytes(b"\0\0"));
/// ```
pub fn bool_from_bytes(text: &[u8]) -> bool {
    text.iter().any(|&ch| ch != 0)
}

/// How NumPy converts a `U` element to a boolean.  See [`bool_from_bytes`].
pub fn bool_from_ucs4(text: &[u32]) -> bool {
    text.iter().any(|&ch| ch != 0)
}

/// The default of `sys.set_int_max_str_digits`.
const MAX_STR_DIGITS: usize = 4300;

/// `_PyUnicode_TransformDecimalAndSpaceToASCII`: replaces decimal digits and
/// whitespace of all scripts by their ASCII equivalents.
///
/// Stops with a `?` at the first character that cannot be part of a number.
fn transform_to_ascii(text: &[u32]) -> Vec<u8> {
    if text.iter().all(|&ch| ch < 128) {
        return text.iter().map(|&ch| ch as u8).collect();
    }
    let mut out = Vec::with_capacity(text.len());
    for &ch in text {
        if ch < 127 {
            out.push(ch as u8);
        } else if unicode::is_space(ch) {
            out.push(b' ');
        } else if let Some(digit) = unicode::to_decimal(ch) {
            out.push(b'0' + digit);
        } else {
            out.push(b'?');
            break;
        }
    }
    out
}

/// `PyLong_FromString` in base 10 for a complete string.  Returns `None` if the text
/// is not an integer.
fn parse_int(text: &[u8]) -> Option<Result<i128, Error>> {
    let mut start = count_spaces(text, 0);
    let negative = at(text, start) == b'-';
    if negative || at(text, start) == b'+' {
        start += 1;
    }
    let mut end = start;
    let mut num_digits = 0;
    let mut value = 0i128;
    while at(text, end).is_ascii_digit() || at(text, end) == b'_' {
        if text[end] == b'_' {
            // Underscores have to be between digits.
            if end == start || !at(text, end + 1).is_ascii_digit() {
                return None;
            }
        } else {
            num_digits += 1;
            // Accumulates negative numbers, which reach one further.
            value = value
                .saturating_mul(10)
                .saturating_sub((text[end] - b'0') as i128);
        }
        end += 1;
    }
    if num_digits == 0 || end + count_spaces(text, end) != text.len() {
        return None;
    }
    if num_digits > MAX_STR_DIGITS {
        return Some(Err(Error::value(format!(
            "Exceeds the limit ({MAX_STR_DIGITS} digits) for integer string conversion: value has \
             {num_digits} digits; use sys.set_int_max_str_digits() to increase the limit"
        ))));
    }
    Some(Ok(if negative {
        value
    } else {
        value.saturating_neg()
    }))
}

fn invalid_int(literal: &str) -> Error {
    let literal: String = literal.chars().take(200).collect();
    Error::value(format!("invalid literal for int() with base 10: {literal}"))
}

/// Python's `int(text)` for a `str` given as UCS4 code points.
///
/// Accepts surrounding whitespace, a sign, single underscores between digits and the
/// decimal digits of all scripts.  The result is clamped to the range of `i128`,
/// far beyond the integers of NumPy; use [`FromPythonInt`] to convert it.
///
/// ```
/// use rnp_format::parse::python::{Literal, int_from_ucs4};
/// let ucs4 = |text: &str| text.chars().map(u32::from).collect::<Vec<_>>();
/// assert_eq!(int_from_ucs4(&ucs4(" -1_000\n"), Literal::Python), Ok(-1000));
/// let error = int_from_ucs4(&ucs4("1.5"), Literal::Python).unwrap_err();
/// assert_eq!(error.message(), "invalid literal for int() with base 10: '1.5'");
/// ```
pub fn int_from_ucs4(text: &[u32], literal: Literal) -> Result<i128, Error> {
    parse_int(&transform_to_ascii(text)).unwrap_or_else(|| Err(invalid_int(&literal.str(text))))
}

/// Python's `int(text)` for a `bytes` object.
pub fn int_from_bytes(text: &[u8]) -> Result<i128, Error> {
    // The message shows a plain `bytes` object even for `np.bytes_`.
    parse_int(text).unwrap_or_else(|| Err(invalid_int(&repr_bytes(&text[..text.len().min(200)]))))
}

/// The C type that an integer dtype is defined as.
///
/// This only affects the wording of an error message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CInteger {
    /// All dtypes but `np.longlong` and `np.ulonglong`.
    #[default]
    Long,
    /// `np.longlong` and `np.ulonglong`.
    LongLong,
}

/// Integer dtypes that Python integers can be stored in.
pub trait FromPythonInt: Sized {
    /// `*_safe_pyint_setitem`: converts a Python integer or fails with an
    /// `OverflowError`.
    ///
    /// ```
    /// use rnp_format::parse::python::{CInteger, FromPythonInt};
    /// assert_eq!(i8::from_python_int(100, CInteger::Long), Ok(100));
    /// let error = i8::from_python_int(300, CInteger::Long).unwrap_err();
    /// assert_eq!(error.message(), "Python integer 300 out of bounds for int8");
    /// ```
    fn from_python_int(value: i128, c_type: CInteger) -> Result<Self, Error>;
}

/// The range of a C `long`, which most integers pass through.
const LONG_RANGE: RangeInclusive<i128> = i64::MIN as i128..=i64::MAX as i128;
/// The range of a `long` or an `unsigned long`.
const ULONG_RANGE: RangeInclusive<i128> = i64::MIN as i128..=u64::MAX as i128;

macro_rules! from_python_int {
    // `$through` is the range of the C types that NumPy converts to first.
    ($($type:ident => $through:ident),* $(,)?) => {
        $(impl FromPythonInt for $type {
            fn from_python_int(value: i128, c_type: CInteger) -> Result<$type, Error> {
                $type::try_from(value).map_err(|_| {
                    Error::overflow(if $through.contains(&value) {
                        let name = <$type as IntScalar>::NAME;
                        format!("Python integer {value} out of bounds for {name}")
                    } else if c_type == CInteger::Long {
                        "Python int too large to convert to C long".to_owned()
                    } else {
                        "int too big to convert".to_owned()
                    })
                })
            }
        })*
    };
}

from_python_int!(
    i8 => LONG_RANGE,
    i16 => LONG_RANGE,
    i32 => LONG_RANGE,
    i64 => LONG_RANGE,
    u8 => LONG_RANGE,
    u16 => LONG_RANGE,
    u32 => ULONG_RANGE,
    u64 => ULONG_RANGE,
);

/// `_Py_string_to_number_with_underscores`: calls `parse` with the text without
/// underscores, or returns `None` if one is misplaced.
fn without_underscores<T>(text: &[u8], parse: impl Fn(&[u8]) -> T) -> Option<T> {
    // Only looks at the part up to an embedded NUL, like `strchr`.
    let end = text.iter().position(|&ch| ch == 0).unwrap_or(text.len());
    if !text[..end].contains(&b'_') {
        return Some(parse(text));
    }
    let mut stripped = Vec::with_capacity(text.len());
    let mut previous = 0u8;
    for &ch in text {
        if ch == b'_' {
            // Underscores are only allowed after digits.
            if !previous.is_ascii_digit() {
                return None;
            }
        } else {
            // Underscores are only allowed before digits.  An embedded NUL ends the
            // text and is not allowed either.
            if ch == 0 || previous == b'_' && !ch.is_ascii_digit() {
                return None;
            }
            stripped.push(ch);
        }
        previous = ch;
    }
    (previous != b'_').then(|| parse(&stripped))
}

/// `float_from_string_inner`: a number surrounded by whitespace.
fn parse_float(text: &[u8]) -> Option<f64> {
    let start = count_spaces(text, 0);
    let len = text.iter().rposition(|&ch| !is_space(ch))? + 1 - start;
    match string_to_double(&text[start..]) {
        Some((value, parsed)) if parsed == len => Some(value),
        _ => None,
    }
}

fn invalid_float(literal: &str) -> Error {
    Error::value(format!("could not convert string to float: {literal}"))
}

/// Python's `float(text)` for a `str` given as UCS4 code points.
///
/// Accepts surrounding whitespace, `inf`, `infinity` and `nan` in any case, single
/// underscores between digits and the decimal digits of all scripts.  Out of range
/// values become infinite or zero.
///
/// ```
/// use rnp_format::parse::python::{Literal, float_from_ucs4};
/// let ucs4 = |text: &str| text.chars().map(u32::from).collect::<Vec<_>>();
/// assert_eq!(float_from_ucs4(&ucs4(" 1_0.5e-1 "), Literal::Python), Ok(1.05));
/// let error = float_from_ucs4(&ucs4("0x1"), Literal::Python).unwrap_err();
/// assert_eq!(error.message(), "could not convert string to float: '0x1'");
/// ```
pub fn float_from_ucs4(text: &[u32], literal: Literal) -> Result<f64, Error> {
    without_underscores(&transform_to_ascii(text), parse_float)
        .flatten()
        .ok_or_else(|| invalid_float(&literal.str(text)))
}

/// Python's `float(text)` for a `bytes` object.
pub fn float_from_bytes(text: &[u8], literal: Literal) -> Result<f64, Error> {
    without_underscores(text, parse_float)
        .flatten()
        .ok_or_else(|| invalid_float(&literal.bytes(text)))
}

/// `complex_from_string_inner`: `<real>`, `<imag>j` or `<real><signed imag>j`,
/// optionally in parentheses and surrounded by whitespace.
fn parse_complex(text: &[u8]) -> Option<c128> {
    let is_sign = |pos: usize| matches!(at(text, pos), b'+' | b'-');
    let is_unit = |pos: usize| at(text, pos) | 0x20 == b'j';
    let unit = |pos: usize| if at(text, pos) == b'-' { -1.0 } else { 1.0 };

    let mut pos = count_spaces(text, 0);
    let parenthesis = at(text, pos) == b'(';
    if parenthesis {
        pos += 1;
        pos += count_spaces(text, pos);
    }

    let (mut re, mut im) = (0.0, 0.0);
    if let Some((value, len)) = string_to_double(&text[pos..]) {
        pos += len;
        if is_sign(pos) {
            // <float><signed-float>j | <float><sign>j
            re = value;
            match string_to_double(&text[pos..]) {
                Some((value, len)) => {
                    im = value;
                    pos += len;
                }
                None => {
                    im = unit(pos);
                    pos += 1;
                }
            }
            if !is_unit(pos) {
                return None;
            }
            pos += 1;
        } else if is_unit(pos) {
            im = value;
            pos += 1;
        } else {
            re = value;
        }
    } else {
        // Not starting with <float>; must be <sign>j or j.
        im = unit(pos);
        pos += is_sign(pos) as usize;
        if !is_unit(pos) {
            return None;
        }
        pos += 1;
    }

    pos += count_spaces(text, pos);
    if parenthesis {
        if at(text, pos) != b')' {
            return None;
        }
        pos += 1;
        pos += count_spaces(text, pos);
    }
    (pos == text.len()).then_some(c128::new(re, im))
}

fn complex_result(
    result: Option<Option<c128>>,
    literal: impl FnOnce() -> String,
) -> Result<c128, Error> {
    match result {
        Some(Some(value)) => Ok(value),
        Some(None) => Err(Error::value("complex() arg is a malformed string")),
        None => Err(Error::value(format!(
            "could not convert string to complex: {}",
            literal()
        ))),
    }
}

/// Python's `complex(text)` for a `str` given as UCS4 code points.
///
/// ```
/// use rnp_format::parse::python::{Literal, complex_from_ucs4};
/// use rnp_math::Complex;
/// let ucs4 = |text: &str| text.chars().map(u32::from).collect::<Vec<_>>();
/// assert_eq!(complex_from_ucs4(&ucs4("(1-2.5j)"), Literal::Python), Ok(Complex::new(1.0, -2.5)));
/// assert!(complex_from_ucs4(&ucs4("1 + 2j"), Literal::Python).is_err());
/// ```
pub fn complex_from_ucs4(text: &[u32], literal: Literal) -> Result<c128, Error> {
    let result = without_underscores(&transform_to_ascii(text), parse_complex);
    complex_result(result, || literal.str(text))
}

/// How NumPy converts a `bytes` element to a complex number: `complex()` of the
/// text decoded as UTF-8.
///
/// Fails with a `UnicodeDecodeError` if that is impossible.
pub fn complex_from_bytes(text: &[u8]) -> Result<c128, Error> {
    let text: Vec<u32> = decode_utf8(text)?.chars().map(u32::from).collect();
    complex_from_ucs4(&text, Literal::Python)
}

/// `bytes.decode()` with Python's error message.
fn decode_utf8(bytes: &[u8]) -> Result<&str, Error> {
    std::str::from_utf8(bytes).map_err(|error| {
        let start = error.valid_up_to();
        let (end, reason) = match error.error_len() {
            None => (bytes.len(), "unexpected end of data"),
            Some(1) if !matches!(bytes[start], 0xc2..=0xf4) => (start + 1, "invalid start byte"),
            Some(len) => (start + len, "invalid continuation byte"),
        };
        Error::undecodable(Undecodable {
            object: bytes.into(),
            range: start..end,
            reason,
        })
    })
}

/// A parsed `np.longdouble` and whether NumPy warns with "overflow encountered in
/// conversion from string" (a `RuntimeWarning`), which it does for all values that
/// are out of range, including tiny ones.
pub type LongDoubleResult = Result<(f64, bool), Error>;

/// How NumPy converts a `bytes` object to `np.longdouble` (`string_to_long_double`).
///
/// Unlike `float()` this rejects trailing whitespace, underscores and non-ASCII
/// digits, accepts hexadecimal numbers, and stops at an embedded NUL.  A string of
/// whitespace is 0.
pub fn longdouble_from_bytes(text: &[u8]) -> LongDoubleResult {
    parse_long_bytes(text, ascii_strtold)
}

/// Parse a scalar using the target platform's native long double precision.
pub fn native_longdouble_from_bytes(text: &[u8]) -> Result<(rnp_math::LongDouble, bool), Error> {
    parse_long_bytes(text, super::numpyos::native_strtold)
}

fn parse_long_bytes<T>(
    text: &[u8],
    parse: impl FnOnce(&[u8]) -> super::numpyos::Strtold<T>,
) -> Result<(T, bool), Error> {
    // The C code works on a NUL terminated string.
    let text = &text[..text.iter().position(|&ch| ch == 0).unwrap_or(text.len())];
    let result = parse(text);
    if result.len == 0 || result.len != text.len() {
        return Err(Error::value(format!(
            "invalid literal for long double: {}",
            String::from_utf8_lossy(text)
        )));
    }
    Ok((result.value, result.range_error))
}

/// How NumPy converts a `str` to `np.longdouble`.  See [`longdouble_from_bytes`].
///
/// Surrogates, which Python cannot encode, are not numbers and rejected as such. Characters
/// beyond the last one are encoded to four bytes, none of which can be decoded for the message.
pub fn longdouble_from_ucs4(text: &[u32]) -> LongDoubleResult {
    longdouble_from_bytes(long_text(text).as_bytes())
}

/// Unicode version of [native_longdouble_from_bytes].
pub fn native_longdouble_from_ucs4(text: &[u32]) -> Result<(rnp_math::LongDouble, bool), Error> {
    native_longdouble_from_bytes(long_text(text).as_bytes())
}

fn long_text(text: &[u32]) -> String {
    text.iter()
        .flat_map(|&ch| match char::from_u32(ch) {
            Some(ch) => std::iter::repeat_n(ch, 1),
            None => std::iter::repeat_n(char::REPLACEMENT_CHARACTER, 4),
        })
        .collect()
}

/// Converts a double to half precision the way NumPy stores Python floats.
///
/// The second result says whether a finite number became infinite, for which NumPy
/// reports "overflow encountered in cast".
pub fn half_from_double(value: f64) -> (f16, bool) {
    let half = f16::from_f64(value);
    (half, half.is_infinite() && !value.is_infinite())
}

/// Converts a double to single precision the way NumPy stores Python floats.  See
/// [`half_from_double`].
pub fn float_from_double(value: f64) -> (f32, bool) {
    let single = value as f32;
    (single, single.is_infinite() && !value.is_infinite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn ucs4(text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }

    #[test]
    fn bools() {
        for (text, value) in [
            ("", false),
            ("\0", false),
            ("0", true),
            ("False", true),
            (" ", true),
            ("a\0", true),
            ("\0a", true),
        ] {
            assert_eq!(bool_from_bytes(text.as_bytes()), value, "{text:?}");
            assert_eq!(bool_from_ucs4(&ucs4(text)), value, "{text:?}");
        }
    }

    #[test]
    fn ints() {
        let int = |text: &str| int_from_ucs4(&ucs4(text), Literal::Python);
        for (text, value) in [
            ("0", 0),
            (" +7\n", 7),
            ("-1_2_3", -123),
            ("007", 7),
            ("\u{663}\u{664}", 34),
            ("\u{a0}\u{2003}5\u{3000}", 5),
            ("170141183460469231731687303715884105727", i128::MAX),
            ("-170141183460469231731687303715884105728", i128::MIN),
            // Clamped.
            ("999999999999999999999999999999999999999999", i128::MAX),
            ("-999999999999999999999999999999999999999999", i128::MIN),
        ] {
            assert_eq!(int(text), Ok(value), "{text}");
        }
        for text in [
            "", " ", "-", "- 1", "1 2", "_1", "1_", "1__2", "1.0", "0x1", "\u{bd}", "1\0",
        ] {
            let error = int(text).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueError);
            assert_eq!(
                error.message(),
                format!(
                    "invalid literal for int() with base 10: {}",
                    crate::pyrepr::repr_str(text)
                )
            );
            assert_eq!(
                int_from_bytes(text.as_bytes()).is_err(),
                error.kind() == ErrorKind::ValueError
            );
        }
    }

    #[test]
    fn int_errors() {
        let numpy = |legacy| int_from_ucs4(&ucs4("x"), Literal::NumPy(legacy)).unwrap_err();
        assert_eq!(
            numpy(LegacyMode::Off).message(),
            "invalid literal for int() with base 10: np.str_('x')"
        );
        assert_eq!(
            numpy(LegacyMode::V1_25).message(),
            "invalid literal for int() with base 10: 'x'"
        );
        assert_eq!(
            int_from_bytes(b"\xff").unwrap_err().message(),
            r"invalid literal for int() with base 10: b'\xff'"
        );
        // Long texts are cut off.
        let error = int_from_ucs4(&ucs4(&"x".repeat(300)), Literal::Python).unwrap_err();
        assert_eq!(
            error.message(),
            format!(
                "invalid literal for int() with base 10: '{}",
                "x".repeat(199)
            )
        );
        // The limit does not count underscores.
        assert_eq!(int_from_bytes(&[b'0'; 4300]), Ok(0));
        let digits = "0_".repeat(4300) + "0";
        assert_eq!(
            int_from_bytes(digits.as_bytes()).unwrap_err().message(),
            "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; \
             use sys.set_int_max_str_digits() to increase the limit"
        );
    }

    #[test]
    fn python_ints() {
        use CInteger::*;
        fn message<T: FromPythonInt + std::fmt::Debug>(value: i128, c_type: CInteger) -> String {
            let error = T::from_python_int(value, c_type).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::OverflowError);
            error.message().to_owned()
        }
        assert_eq!(u8::from_python_int(255, Long), Ok(255));
        assert_eq!(i64::from_python_int(i64::MIN as i128, Long), Ok(i64::MIN));
        assert_eq!(
            u64::from_python_int(u64::MAX as i128, LongLong),
            Ok(u64::MAX)
        );
        assert_eq!(
            message::<u8>(-1, Long),
            "Python integer -1 out of bounds for uint8"
        );
        assert_eq!(
            message::<u8>(1 << 63, Long),
            "Python int too large to convert to C long"
        );
        assert_eq!(
            message::<u32>(1 << 63, Long),
            "Python integer 9223372036854775808 out of bounds for uint32"
        );
        assert_eq!(
            message::<u64>(-1, Long),
            "Python integer -1 out of bounds for uint64"
        );
        assert_eq!(
            message::<u64>(1 << 64, Long),
            "Python int too large to convert to C long"
        );
        assert_eq!(
            message::<i64>(1 << 63, Long),
            "Python int too large to convert to C long"
        );
        assert_eq!(message::<i64>(1 << 63, LongLong), "int too big to convert");
        assert_eq!(message::<u64>(1 << 64, LongLong), "int too big to convert");
    }

    #[test]
    fn floats() {
        let float = |text: &str| float_from_ucs4(&ucs4(text), Literal::Python);
        for (text, value) in [
            ("1", 1.0),
            (" -1.5\t", -1.5),
            ("1_0.0_1e1_0", 10.01e10),
            (".5", 0.5),
            ("5.", 5.0),
            ("Infinity", f64::INFINITY),
            ("-iNf", f64::NEG_INFINITY),
            ("1e999", f64::INFINITY),
            ("\u{661}.\u{665}", 1.5),
        ] {
            assert_eq!(float(text), Ok(value), "{text}");
        }
        assert!(float("nan").unwrap().is_nan());
        assert!(float("-nan").unwrap().is_sign_negative());
        for text in [
            "", " ", "+", "1 2", "1_", "_1", "1__0", "1_.5", "1._5", "1e_5", "1\0", "1\x005",
            "1_0\0", "0x10", "nan()", "1\u{bd}",
        ] {
            let error = float(text).unwrap_err();
            assert_eq!(
                error.message(),
                format!(
                    "could not convert string to float: {}",
                    crate::pyrepr::repr_str(text)
                )
            );
        }
        let bytes = |literal| float_from_bytes(b"x", literal).unwrap_err();
        assert_eq!(
            bytes(Literal::Python).message(),
            "could not convert string to float: b'x'"
        );
        assert_eq!(
            bytes(Literal::NumPy(LegacyMode::Off)).message(),
            "could not convert string to float: np.bytes_(b'x')"
        );
        assert_eq!(float_from_bytes(b" 1_0 ", Literal::Python), Ok(10.0));
    }

    #[test]
    fn complex_numbers() {
        let complex = |text: &str| complex_from_ucs4(&ucs4(text), Literal::Python);
        for (text, re, im) in [
            ("1", 1.0, 0.0),
            ("1j", 0.0, 1.0),
            ("j", 0.0, 1.0),
            ("+J", 0.0, 1.0),
            ("-j", 0.0, -1.0),
            ("1+j", 1.0, 1.0),
            ("1-j", 1.0, -1.0),
            ("1e5-2.5e-1j", 1e5, -0.25),
            (" ( 1+2j ) ", 1.0, 2.0),
            ("(1)", 1.0, 0.0),
            ("inf-infj", f64::INFINITY, f64::NEG_INFINITY),
            ("1_0+1_0j", 10.0, 10.0),
        ] {
            assert_eq!(complex(text), Ok(c128::new(re, im)), "{text}");
        }
        for text in [
            "", " ", "1 + 2j", "1+2", "1+2jj", "(1", "1)", "((1))", "1j+1", "i", "1+-2j",
        ] {
            let error = complex(text).unwrap_err();
            assert_eq!(
                error.message(),
                "complex() arg is a malformed string",
                "{text}"
            );
        }
        assert_eq!(
            complex("1_").unwrap_err().message(),
            "could not convert string to complex: '1_'"
        );
    }

    #[test]
    fn complex_from_invalid_utf8() {
        assert_eq!(
            complex_from_bytes("١+٢j".as_bytes()),
            Ok(c128::new(1.0, 2.0))
        );
        for (bytes, message) in [
            (&b"1\xff"[..], "byte 0xff in position 1: invalid start byte"),
            (b"\xc3", "byte 0xc3 in position 0: unexpected end of data"),
            (b"\xe2\x82", "bytes in position 0-1: unexpected end of data"),
            (
                b"\xc3(",
                "byte 0xc3 in position 0: invalid continuation byte",
            ),
            (
                b"\xe2\x82(",
                "bytes in position 0-1: invalid continuation byte",
            ),
            (
                b"\xed\xa0\x80",
                "byte 0xed in position 0: invalid continuation byte",
            ),
        ] {
            let error = complex_from_bytes(bytes).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::UnicodeDecodeError);
            assert_eq!(
                error.message(),
                format!("'utf-8' codec can't decode {message}")
            );
        }
    }

    #[test]
    fn long_doubles() {
        for (text, value, warns) in [
            ("1.5", 1.5, false),
            ("  1.5", 1.5, false),
            ("0x1p4", 16.0, false),
            (" ", 0.0, false),
            ("1e999", f64::INFINITY, true),
            ("1e-999", 0.0, true),
            ("1\0x", 1.0, false),
        ] {
            assert_eq!(
                longdouble_from_bytes(text.as_bytes()),
                Ok((value, warns)),
                "{text}"
            );
            assert_eq!(
                longdouble_from_ucs4(&ucs4(text)),
                Ok((value, warns)),
                "{text}"
            );
        }
        for text in ["", "1 ", "1_0", "x", "1.5x"] {
            assert_eq!(
                longdouble_from_bytes(text.as_bytes())
                    .unwrap_err()
                    .message(),
                format!("invalid literal for long double: {text}")
            );
        }
        assert!(longdouble_from_ucs4(&[0xd800]).is_err());
        assert_eq!(
            longdouble_from_ucs4(&[0x11_0000, 0x31])
                .unwrap_err()
                .message(),
            "invalid literal for long double: \u{fffd}\u{fffd}\u{fffd}\u{fffd}1"
        );
        assert!(longdouble_from_ucs4(&ucs4("\u{661}")).is_err());
    }

    #[test]
    fn narrowing() {
        assert_eq!(half_from_double(65519.9), (f16::from_f64(65504.0), false));
        let (half, overflow) = half_from_double(65520.0);
        assert!(half.is_infinite() && overflow);
        assert!(!half_from_double(f64::INFINITY).1);
        assert!(!half_from_double(f64::NAN).1);
        assert_eq!(float_from_double(1e300), (f32::INFINITY, true));
        assert_eq!(
            float_from_double(f64::NEG_INFINITY),
            (f32::NEG_INFINITY, false)
        );
        assert_eq!(float_from_double(0.1), (0.1, false));
    }
}
