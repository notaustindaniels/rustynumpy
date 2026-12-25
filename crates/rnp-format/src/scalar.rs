//! `str` and `repr` of NumPy scalars.
//!
//! Port of the printing code in `numpy/_core/src/multiarray/scalartypes.c.src`,
//! including the output of NumPy 1.13 that the `legacy` print option asks for, and
//! of `NumPyOS_ascii_format` from `numpy/_core/src/common/numpyos.c`, which that
//! output is based on.

use crate::dragon4::{
    CutoffMode, DigitMode, Dragon4Float, Dragon4Options, TrimMode, dragon4_scientific,
    exact_digits, into_string, write_positional, write_scientific,
};
use crate::error::Error;
use crate::pyrepr::{HEX_UPPER, push_hex, repr_bytes, repr_ucs4};
use rnp_math::{Complex, f16};

/// The `legacy` print option: which NumPy version's output to imitate.
///
/// The order follows the version numbers, so `legacy <= LegacyMode::V1_25` reads
/// like the comparisons in NumPy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LegacyMode {
    V1_13,
    V1_21,
    V1_25,
    V2_1,
    V2_2,
    /// `legacy=False`.
    #[default]
    Off,
}

impl LegacyMode {
    /// Parses the strings that `numpy.set_printoptions` accepts, e.g. `"1.13"`.
    pub fn from_version(version: &str) -> Option<LegacyMode> {
        Some(match version {
            "1.13" => LegacyMode::V1_13,
            "1.21" => LegacyMode::V1_21,
            "1.25" => LegacyMode::V1_25,
            "2.1" => LegacyMode::V2_1,
            "2.2" => LegacyMode::V2_2,
            _ => return None,
        })
    }

    /// Converts the integers that NumPy uses internally: 113, 121, 125, 201, 202
    /// and `sys.maxsize`.
    pub fn from_int(level: i64) -> Option<LegacyMode> {
        Some(match level {
            113 => LegacyMode::V1_13,
            121 => LegacyMode::V1_21,
            125 => LegacyMode::V1_25,
            201 => LegacyMode::V2_1,
            202 => LegacyMode::V2_2,
            i64::MAX => LegacyMode::Off,
            _ => return None,
        })
    }
}

/// The floating point scalar types `float16`, `float32` and `float64`.
pub trait FloatScalar: Dragon4Float {
    /// The name of the scalar type.
    const NAME: &'static str;
    /// Values from here on are printed in scientific notation.
    #[doc(hidden)]
    const MAX_POSITIONAL: f64;
    /// Significant digits of `str` and `repr` in NumPy 1.13.
    #[doc(hidden)]
    const LEGACY_PRECISION: (usize, usize);
    #[doc(hidden)]
    fn widen(self) -> f64;
}

impl FloatScalar for f16 {
    const NAME: &'static str = "float16";
    const MAX_POSITIONAL: f64 = 1e3;
    // Converted to float32 first.
    const LEGACY_PRECISION: (usize, usize) = (6, 8);
    fn widen(self) -> f64 {
        self.to_f64()
    }
}

impl FloatScalar for f32 {
    const NAME: &'static str = "float32";
    const MAX_POSITIONAL: f64 = 1e6;
    const LEGACY_PRECISION: (usize, usize) = (6, 8);
    fn widen(self) -> f64 {
        self as f64
    }
}

impl FloatScalar for f64 {
    const NAME: &'static str = "float64";
    const MAX_POSITIONAL: f64 = 1e16;
    const LEGACY_PRECISION: (usize, usize) = (12, 17);
    fn widen(self) -> f64 {
        self
    }
}

/// The component types of `complex64` and `complex128`.
pub trait ComplexPart: FloatScalar {
    /// The name of the complex scalar type.
    const COMPLEX_NAME: &'static str;
}

impl ComplexPart for f32 {
    const COMPLEX_NAME: &'static str = "complex64";
}

impl ComplexPart for f64 {
    const COMPLEX_NAME: &'static str = "complex128";
}

/// Which of the two conversions to do.  They only differ in legacy mode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Str,
    Repr,
}

/// Chooses between scientific and positional output, based on the magnitude
/// (`*type_str_either`).
fn write_either<T: FloatScalar>(
    out: &mut Vec<u8>,
    x: T,
    trim_positional: TrimMode,
    trim_scientific: TrimMode,
    sign: bool,
    legacy: LegacyMode,
) {
    let max_positional = if legacy <= LegacyMode::V2_2 { 1e16 } else { T::MAX_POSITIONAL };
    let magnitude = x.widen().abs();
    let result = if magnitude.is_nan()
        || magnitude == 0.0
        || (magnitude < max_positional && magnitude >= 1e-4)
    {
        write_positional(out, x, &Dragon4Options::unique(trim_positional, sign))
    } else {
        write_scientific(out, x, &Dragon4Options::unique(trim_scientific, sign))
    };
    result.expect("the shortest representation of a number always fits");
}

fn write_float<T: FloatScalar>(out: &mut Vec<u8>, x: T, legacy: LegacyMode, kind: Kind) {
    if legacy <= LegacyMode::V1_13 {
        write_legacy_float(out, x, kind);
    } else {
        write_either(out, x, TrimMode::LeaveOneZero, TrimMode::DptZeros, false, legacy);
    }
}

/// Appends `str(x)` of a floating point scalar to `out`, as ASCII.
///
/// This is also the text that casting to a string dtype stores.
pub fn write_float_str<T: FloatScalar>(out: &mut Vec<u8>, x: T, legacy: LegacyMode) {
    write_float(out, x, legacy, Kind::Str);
}

/// `str` of `np.float16(x)`, `np.float32(x)` or `np.float64(x)`.
///
/// ```
/// use rnp_format::scalar::{LegacyMode, float_str};
/// assert_eq!(float_str(0.1f32, LegacyMode::Off), "0.1");
/// assert_eq!(float_str(1e6f32, LegacyMode::Off), "1e+06");
/// assert_eq!(float_str(1e6f64, LegacyMode::Off), "1000000.0");
/// ```
pub fn float_str<T: FloatScalar>(x: T, legacy: LegacyMode) -> String {
    let mut out = Vec::with_capacity(24);
    write_float(&mut out, x, legacy, Kind::Str);
    into_string(out)
}

/// `repr` of `np.float16(x)`, `np.float32(x)` or `np.float64(x)`.
///
/// ```
/// use rnp_format::scalar::{LegacyMode, float_repr};
/// assert_eq!(float_repr(0.1f64, LegacyMode::Off), "np.float64(0.1)");
/// assert_eq!(float_repr(0.1f64, LegacyMode::V1_25), "0.1");
/// ```
pub fn float_repr<T: FloatScalar>(x: T, legacy: LegacyMode) -> String {
    let mut out = Vec::with_capacity(24);
    write_float(&mut out, x, legacy, Kind::Repr);
    wrap_repr(T::NAME, into_string(out), legacy)
}

/// `repr` of `np.longdouble(x)` on platforms where it is the same as `float64`.
///
/// The value is quoted, because a Python float could not hold it elsewhere.  `str`
/// is that of `float64`.
pub fn longdouble_repr(x: f64, legacy: LegacyMode) -> String {
    let mut out = Vec::with_capacity(24);
    write_float(&mut out, x, legacy, Kind::Repr);
    quoted_repr("longdouble", into_string(out), legacy)
}

fn wrap_repr(type_name: &str, value: String, legacy: LegacyMode) -> String {
    if legacy > LegacyMode::V1_25 { format!("np.{type_name}({value})") } else { value }
}

fn quoted_repr(type_name: &str, value: String, legacy: LegacyMode) -> String {
    if legacy > LegacyMode::V1_25 { format!("np.{type_name}('{value}')") } else { value }
}

/// The text of a complex number and whether it needs parentheses.
fn complex_text<T: FloatScalar>(z: Complex<T>, legacy: LegacyMode, kind: Kind) -> (String, bool) {
    let mut out = Vec::with_capacity(48);
    let legacy_format = legacy <= LegacyMode::V1_13;
    let write_part = |out: &mut Vec<u8>, x: T, sign: bool| {
        let value = x.widen();
        if legacy_format {
            let precision = legacy_precision::<T>(kind);
            if !value.is_nan() {
                write_g(out, value, precision, sign);
            } else {
                out.extend_from_slice(if sign { b"+nan" } else { b"nan" });
            }
        } else if value.is_nan() {
            // Unlike infinities, NaNs are normally printed without a sign.
            out.extend_from_slice(if sign { b"+nan" } else { b"nan" });
        } else {
            write_either(out, x, TrimMode::DptZeros, TrimMode::DptZeros, sign, legacy);
        }
    };
    let (re, im) = (z.re.widen(), z.im.widen());
    let imaginary_only = re == 0.0 && !re.is_sign_negative();
    if !imaginary_only {
        write_part(&mut out, z.re, false);
    }
    write_part(&mut out, z.im, !imaginary_only);
    if legacy_format && !im.is_finite() {
        out.push(b'*');
    }
    out.push(b'j');
    (into_string(out), !imaginary_only)
}

fn parenthesize((text, needs_parentheses): (String, bool)) -> String {
    if needs_parentheses { format!("({text})") } else { text }
}

/// `str` of `np.complex64(z)` or `np.complex128(z)`.
///
/// ```
/// use rnp_format::scalar::{LegacyMode, complex_str};
/// use rnp_math::Complex;
/// assert_eq!(complex_str(Complex::new(1.5, -2.0), LegacyMode::Off), "(1.5-2j)");
/// assert_eq!(complex_str(Complex::new(0.0f32, 1e10), LegacyMode::Off), "1e+10j");
/// ```
pub fn complex_str<T: ComplexPart>(z: Complex<T>, legacy: LegacyMode) -> String {
    parenthesize(complex_text(z, legacy, Kind::Str))
}

/// `repr` of `np.complex64(z)` or `np.complex128(z)`.
///
/// ```
/// use rnp_format::scalar::{LegacyMode, complex_repr};
/// use rnp_math::Complex;
/// assert_eq!(complex_repr(Complex::new(1.5, -2.0), LegacyMode::Off), "np.complex128(1.5-2j)");
/// ```
pub fn complex_repr<T: ComplexPart>(z: Complex<T>, legacy: LegacyMode) -> String {
    let text = complex_text(z, legacy, Kind::Repr);
    if legacy > LegacyMode::V1_25 {
        wrap_repr(T::COMPLEX_NAME, text.0, legacy)
    } else {
        parenthesize(text)
    }
}

/// `repr` of `np.clongdouble(z)` on platforms where it is the same as
/// `complex128`.
pub fn clongdouble_repr(z: Complex<f64>, legacy: LegacyMode) -> String {
    let text = complex_text(z, legacy, Kind::Repr);
    if legacy > LegacyMode::V1_25 {
        quoted_repr("clongdouble", text.0, legacy)
    } else {
        parenthesize(text)
    }
}

/// `repr` of a Python `float`.  It equals `str(np.float64(x))`.
pub fn python_float_repr(x: f64) -> String {
    float_str(x, LegacyMode::Off)
}

/// `repr` of a Python `complex`.  It equals `str(np.complex128(z))`.
pub fn python_complex_repr(z: Complex<f64>) -> String {
    complex_str(z, LegacyMode::Off)
}

/// `np.format_longfloat`: scientific notation with at most `precision` digits after
/// the decimal point.  A negative precision means no limit.
pub fn format_longfloat(x: f64, precision: i32) -> Result<String, Error> {
    let opts = Dragon4Options {
        precision,
        ..Dragon4Options::unique(TrimMode::LeaveOneZero, false)
    };
    dragon4_scientific(x, &opts)
}

/// The integer scalar types.
pub trait IntScalar: Copy + std::fmt::Display {
    /// The name of the scalar type.
    const NAME: &'static str;
}

macro_rules! int_scalar {
    ($($type:ty => $name:literal),*) => {
        $(impl IntScalar for $type {
            const NAME: &'static str = $name;
        })*
    };
}

int_scalar!(i8 => "int8", i16 => "int16", i32 => "int32", i64 => "int64",
            u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64");

/// `repr` of an integer scalar.  `str` is Rust's `to_string`.
///
/// ```
/// use rnp_format::scalar::{LegacyMode, int_repr};
/// assert_eq!(int_repr(-5i8, LegacyMode::Off), "np.int8(-5)");
/// ```
pub fn int_repr<T: IntScalar>(x: T, legacy: LegacyMode) -> String {
    wrap_repr(T::NAME, x.to_string(), legacy)
}

/// `str` of `np.bool(x)`.
pub fn bool_str(x: bool) -> &'static str {
    if x { "True" } else { "False" }
}

/// `repr` of `np.bool(x)`.
pub fn bool_repr(x: bool, legacy: LegacyMode) -> &'static str {
    match (x, legacy > LegacyMode::V1_25) {
        (true, true) => "np.True_",
        (false, true) => "np.False_",
        (_, false) => bool_str(x),
    }
}

/// Removes the padding of NumPy's fixed width strings.
pub(crate) fn strip_nuls<T: Copy + PartialEq + Default>(text: &[T]) -> &[T] {
    let len = text.iter().rposition(|&ch| ch != T::default()).map_or(0, |last| last + 1);
    &text[..len]
}

/// `str` of `np.bytes_(bytes)`.  Trailing NULs are dropped.
pub fn bytes_str(bytes: &[u8]) -> String {
    repr_bytes(strip_nuls(bytes))
}

/// `repr` of `np.bytes_(bytes)`.  Trailing NULs are dropped.
pub fn bytes_repr(bytes: &[u8], legacy: LegacyMode) -> String {
    wrap_repr("bytes_", bytes_str(bytes), legacy)
}

/// `repr` of `np.str_`, given as UCS4 code points.  Trailing NULs are dropped.
///
/// `str` is the text itself, without the trailing NULs.
pub fn str_repr(text: &[u32], legacy: LegacyMode) -> String {
    wrap_repr("str_", repr_ucs4(strip_nuls(text)), legacy)
}

/// `str` of an unstructured `np.void`: all bytes in hexadecimal.
///
/// ```
/// use rnp_format::scalar::void_str;
/// assert_eq!(void_str(b"a\xff"), r"b'\x61\xFF'");
/// ```
pub fn void_str(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(4 * bytes.len() + 3);
    out.push_str("b'");
    for &byte in bytes {
        push_hex(&mut out, "\\x", byte as u32, 2, HEX_UPPER);
    }
    out.push('\'');
    out
}

/// `repr` of an unstructured `np.void`.
pub fn void_repr(bytes: &[u8], legacy: LegacyMode) -> String {
    let prefix = if legacy > LegacyMode::V1_25 { "np." } else { "" };
    format!("{prefix}void({})", void_str(bytes))
}

// The printing of NumPy 1.13, which relied on C's printf.

fn legacy_precision<T: FloatScalar>(kind: Kind) -> usize {
    match kind {
        Kind::Str => T::LEGACY_PRECISION.0,
        Kind::Repr => T::LEGACY_PRECISION.1,
    }
}

/// `legacy_*_format*`.
fn write_legacy_float<T: FloatScalar>(out: &mut Vec<u8>, x: T, kind: Kind) {
    let start = out.len();
    let value = x.widen();
    if value.is_nan() {
        out.extend_from_slice(b"nan");
    } else {
        write_g(out, value, legacy_precision::<T>(kind), false);
    }
    // If there is nothing but digits after the sign, append ".0".
    if out[start..].iter().all(|ch| ch.is_ascii_digit() || *ch == b'-') {
        out.extend_from_slice(b".0");
    }
}

/// C's `printf("%.*g", precision, x)`.
///
/// ```
/// use rnp_format::scalar::format_g;
/// assert_eq!(format_g(100000.0, 6), "100000");
/// assert_eq!(format_g(1234567.0, 6), "1.23457e+06");
/// assert_eq!(format_g(0.1, 17), "0.10000000000000001");
/// ```
pub fn format_g(x: f64, precision: usize) -> String {
    let mut out = Vec::with_capacity(24);
    write_g(&mut out, x, precision, false);
    into_string(out)
}

/// `%.{precision}g`, or `%+.{precision}g` if `sign` is set.
fn write_g(out: &mut Vec<u8>, x: f64, precision: usize, sign: bool) {
    if x.is_sign_negative() {
        out.push(b'-');
    } else if sign {
        out.push(b'+');
    }
    if !x.is_finite() {
        out.extend_from_slice(if x.is_nan() { b"nan" } else { b"inf" });
        return;
    }
    let precision = precision.max(1);
    // No double has more than 767 significant digits.
    let (mut digits, exponent) = exact_digits(x, precision.min(1100));
    while digits.len() > 1 && digits.last() == Some(&b'0') {
        digits.pop();
    }
    if exponent < -4 || exponent as i64 >= precision as i64 {
        out.push(digits[0]);
        if digits.len() > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        out.extend_from_slice(format!("e{sign}{:02}", exponent.unsigned_abs()).as_bytes());
    } else if exponent < 0 {
        out.extend_from_slice(b"0.");
        out.resize(out.len() + (-exponent - 1) as usize, b'0');
        out.extend_from_slice(&digits);
    } else {
        let whole = exponent as usize + 1;
        if digits.len() <= whole {
            digits.resize(whole, b'0');
            out.extend_from_slice(&digits);
        } else {
            out.extend_from_slice(&digits[..whole]);
            out.push(b'.');
            out.extend_from_slice(&digits[whole..]);
        }
    }
}

/// How [`ascii_format`] writes a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    /// `%e`: scientific notation.
    Scientific,
    /// `%f`: positional notation.
    Fixed,
    /// `%g`: whichever suits the magnitude, without trailing zeros.
    General,
}

/// `NumPyOS_ascii_formatd` for the format `%.{precision}` plus `conversion`.
///
/// With `decimal` the result always has a decimal point followed by a digit.
///
/// ```
/// use rnp_format::scalar::{Conversion, ascii_format};
/// assert_eq!(ascii_format(1.0, Conversion::General, 17, false), "1");
/// assert_eq!(ascii_format(1.0, Conversion::General, 17, true), "1.0");
/// assert_eq!(ascii_format(1.0, Conversion::Scientific, 3, false), "1.000e+00");
/// ```
pub fn ascii_format(x: f64, conversion: Conversion, precision: usize, decimal: bool) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    let mut out = Vec::with_capacity(32);
    match conversion {
        Conversion::General => write_g(&mut out, x, precision, false),
        _ if x.is_infinite() => write_g(&mut out, x, 0, false),
        Conversion::Fixed | Conversion::Scientific => {
            write_exact(&mut out, x, conversion == Conversion::Scientific, precision);
        }
    }
    if decimal && x.is_finite() {
        // ensure_decimal_point
        let digits = out.iter().position(|ch| !matches!(ch, b'-' | b'0'..=b'9'));
        let end = digits.unwrap_or(out.len());
        if out.get(end) != Some(&b'.') {
            out.splice(end..end, *b".0");
        }
    }
    into_string(out)
}

/// `%.{precision}e` and `%.{precision}f` of a finite number.
fn write_exact(out: &mut Vec<u8>, x: f64, scientific: bool, precision: usize) {
    // A double has at most 1074 digits after the decimal point.
    let used = precision.min(1100) as i32;
    let opts = Dragon4Options {
        digit_mode: DigitMode::Exact,
        cutoff_mode: CutoffMode::FractionLength,
        precision: used,
        // printf omits the decimal point if there are no digits after it.
        trim: if precision == 0 { TrimMode::DptZeros } else { TrimMode::None },
        ..Dragon4Options::default()
    };
    let result = if scientific {
        write_scientific(out, x, &opts)
    } else {
        write_positional(out, x, &opts)
    };
    result.expect("1100 digits always fit");
    let zeros = precision - used as usize;
    if zeros > 0 {
        let exponent = out.iter().position(|&ch| ch == b'e').unwrap_or(out.len());
        out.splice(exponent..exponent, std::iter::repeat_n(b'0', zeros));
    }
}
