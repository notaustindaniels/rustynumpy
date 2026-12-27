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
use rnp_math::{Complex, f16, fpstatus};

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
    /// Whether NumPy compares the number with zero before it looks for NaNs.
    #[doc(hidden)]
    const NAN_IS_COMPARED: bool = false;
    /// What an array needs to print in scientific notation, see [`ArrayLimits`].
    #[doc(hidden)]
    const ARRAY_LIMITS: ArrayLimits;
    #[doc(hidden)]
    fn widen(self) -> f64;

    #[doc(hidden)]
    fn positional(self, max: f64) -> bool {
        let magnitude = self.widen().abs();
        magnitude.is_nan() || magnitude == 0.0 || (magnitude < max && magnitude >= 1e-4)
    }
}

/// Arrays are printed in scientific notation if a number reaches `max`, if one is less
/// than `min`, or if the quotient of two is greater than `ratio`.
///
/// NumPy compares with 0.0001 and 1000 in the precision of the array.  To be able to
/// use double precision, `min` is 0.0001 rounded to that precision, and `ratio` is the
/// largest number that is rounded to 1000.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct ArrayLimits {
    pub min: f64,
    pub max: f64,
    pub ratio: f64,
}

impl FloatScalar for f16 {
    const NAME: &'static str = "float16";
    const MAX_POSITIONAL: f64 = 1e3;
    // Converted to float32 first.
    const LEGACY_PRECISION: (usize, usize) = (6, 8);
    const NAN_IS_COMPARED: bool = true;
    const ARRAY_LIMITS: ArrayLimits = ArrayLimits {
        min: 0.00010001659393310547,
        max: 1e3,
        ratio: 1000.25,
    };
    fn widen(self) -> f64 {
        self.to_f64()
    }
}

impl FloatScalar for f32 {
    const NAME: &'static str = "float32";
    const MAX_POSITIONAL: f64 = 1e6;
    const LEGACY_PRECISION: (usize, usize) = (6, 8);
    const ARRAY_LIMITS: ArrayLimits = ArrayLimits {
        min: 0.0001f32 as f64,
        max: 1e6,
        ratio: 1000.000030517578125,
    };
    fn widen(self) -> f64 {
        self as f64
    }
}

impl FloatScalar for f64 {
    const NAME: &'static str = "float64";
    const MAX_POSITIONAL: f64 = 1e16;
    const LEGACY_PRECISION: (usize, usize) = (12, 17);
    const ARRAY_LIMITS: ArrayLimits = ArrayLimits {
        min: 0.0001,
        max: 1e8,
        ratio: 1000.0,
    };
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

rnp_math::extended_only! {
    impl FloatScalar for rnp_math::LongDouble {
        const NAME:&'static str="longdouble";
        const MAX_POSITIONAL:f64=1e16;
        const LEGACY_PRECISION:(usize,usize)=(12,Self::DECIMAL_DIGITS+3);
        const ARRAY_LIMITS:ArrayLimits=<f64 as FloatScalar>::ARRAY_LIMITS;
        fn widen(self)->f64 {
            use rnp_math::Float;
            // Formatting uses this projection for signs and magnitudes.
            // Preserve the distinction between zero and a tiny finite value.
            let rounded=rnp_math::fpstatus::suppress(||self.to_f64());
            if rounded==0.0 && self!=Self::ZERO {
                f64::MIN_POSITIVE.copysign(rounded)
            } else if rounded.is_infinite() && self.is_finite() {
                f64::MAX.copysign(rounded)
            } else {rounded}
        }
        fn positional(self,max:f64)->bool{
            use rnp_math::Float;
            let x=self.abs();
            x.is_nan() || x==Self::ZERO || (x<Self::from_f64(max) && x>=Self::ONE/Self::from_i64(10000))
        }
    }
    impl ComplexPart for rnp_math::LongDouble {
        const COMPLEX_NAME:&'static str="clongdouble";
    }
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
    let max_positional = if legacy <= LegacyMode::V2_2 {
        1e16
    } else {
        T::MAX_POSITIONAL
    };
    let result = if x.positional(max_positional) {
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
        if T::NAN_IS_COMPARED && x.widen().is_nan() {
            fpstatus::raise_invalid();
        }
        write_either(
            out,
            x,
            TrimMode::LeaveOneZero,
            TrimMode::DptZeros,
            false,
            legacy,
        );
    }
}

/// Appends `str(x)` of a floating point scalar to `out`, as ASCII.
///
/// This is also the text that casting to a string dtype stores.  As in NumPy, a NaN of
/// type `float16` raises the invalid flag (see [`rnp_math::fpstatus`]).  This has an
/// effect in casts to `StringDType`: they report floating point errors, in contrast to
/// the ones to the older string types.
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

/// `repr` of `np.longdouble(x)`.
///
/// The value is quoted, because a Python float could not hold it elsewhere.  `str`
/// uses the precision of the native type.
pub fn longdouble_repr<T: FloatScalar>(x: T, legacy: LegacyMode) -> String {
    let mut out = Vec::with_capacity(24);
    write_float(&mut out, x, legacy, Kind::Repr);
    quoted_repr("longdouble", into_string(out), legacy)
}

fn wrap_repr(type_name: &str, value: String, legacy: LegacyMode) -> String {
    if legacy > LegacyMode::V1_25 {
        format!("np.{type_name}({value})")
    } else {
        value
    }
}

fn quoted_repr(type_name: &str, value: String, legacy: LegacyMode) -> String {
    if legacy > LegacyMode::V1_25 {
        format!("np.{type_name}('{value}')")
    } else {
        value
    }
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
    if needs_parentheses {
        format!("({text})")
    } else {
        text
    }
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

/// `repr` of `np.clongdouble(z)`.
pub fn clongdouble_repr<T: FloatScalar>(z: Complex<T>, legacy: LegacyMode) -> String {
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
pub fn format_longfloat<T: Dragon4Float>(x: T, precision: i32) -> Result<String, Error> {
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
    let len = text
        .iter()
        .rposition(|&ch| ch != T::default())
        .map_or(0, |last| last + 1);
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
    let prefix = if legacy > LegacyMode::V1_25 {
        "np."
    } else {
        ""
    };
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
    if out[start..]
        .iter()
        .all(|ch| ch.is_ascii_digit() || *ch == b'-')
    {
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
    if exponent < -4 || usize::try_from(exponent).is_ok_and(|exponent| exponent >= precision) {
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
        trim: if precision == 0 {
            TrimMode::DptZeros
        } else {
            TrimMode::None
        },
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    #[test]
    fn legacy_modes() {
        let versions = ["1.13", "1.21", "1.25", "2.1", "2.2"];
        let levels = [113, 121, 125, 201, 202];
        let modes = versions.map(|version| LegacyMode::from_version(version).unwrap());
        assert_eq!(
            modes,
            levels.map(|level| LegacyMode::from_int(level).unwrap())
        );
        assert!(modes.is_sorted() && modes[4] < LegacyMode::Off);
        assert_eq!(LegacyMode::from_int(i64::MAX), Some(LegacyMode::Off));
        assert_eq!(LegacyMode::from_version("1.14"), None);
        assert_eq!(LegacyMode::from_int(114), None);
    }

    #[test]
    fn flags_of_nans() {
        fn flags<T: FloatScalar>(x: T, legacy: LegacyMode) -> fpstatus::FpFlags {
            let (text, str_flags) = fpstatus::capture(|| float_str(x, legacy));
            assert_eq!(text, "nan");
            let (_, repr_flags) = fpstatus::capture(|| float_repr(x, legacy));
            assert_eq!(str_flags, repr_flags);
            str_flags
        }
        for legacy in [LegacyMode::V1_21, LegacyMode::V1_25, LegacyMode::Off] {
            assert_eq!(flags(f16::NAN, legacy), fpstatus::FpFlags::INVALID);
            assert_eq!(flags(f32::NAN, legacy), fpstatus::FpFlags::NONE);
            assert_eq!(flags(f64::NAN, legacy), fpstatus::FpFlags::NONE);
        }
        assert_eq!(flags(f16::NAN, LegacyMode::V1_13), fpstatus::FpFlags::NONE);
        let (_, raised) = fpstatus::capture(|| float_str(f16::INFINITY, LegacyMode::Off));
        assert_eq!(raised, fpstatus::FpFlags::NONE);
    }

    #[test]
    fn printf() {
        use Conversion::*;
        for (x, precision, general, scientific, fixed) in [
            (0.0001, 6, "0.0001", "1.000000e-04", "0.000100"),
            (0.00001, 6, "1e-05", "1.000000e-05", "0.000010"),
            (
                123456789.0,
                6,
                "1.23457e+08",
                "1.234568e+08",
                "123456789.000000",
            ),
            (
                0.1 + 0.2,
                17,
                "0.30000000000000004",
                "3.00000000000000044e-01",
                "0.30000000000000004",
            ),
            (
                5e-324,
                17,
                "4.9406564584124654e-324",
                "4.94065645841246544e-324",
                "0.00000000000000000",
            ),
            (100000.0, 5, "1e+05", "1.00000e+05", "100000.00000"),
            // Halfway cases go to the even digit.
            (2.5, 1, "2", "2.5e+00", "2.5"),
            (3.5, 1, "4", "3.5e+00", "3.5"),
            (0.0, 6, "0", "0.000000e+00", "0.000000"),
            (-0.0, 3, "-0", "-0.000e+00", "-0.000"),
            (f64::INFINITY, 3, "inf", "inf", "inf"),
            (f64::NAN, 3, "nan", "nan", "nan"),
            (
                1e16,
                17,
                "10000000000000000",
                "1.00000000000000000e+16",
                "10000000000000000.00000000000000000",
            ),
            (123.0, 0, "1e+02", "1e+02", "123"),
        ] {
            assert_eq!(ascii_format(x, General, precision, false), general);
            assert_eq!(ascii_format(x, Scientific, precision, false), scientific);
            assert_eq!(ascii_format(x, Fixed, precision, false), fixed);
            if x.is_sign_positive() {
                assert_eq!(format_g(x, precision), general);
            }
        }
        let forced = |x, conversion| ascii_format(x, conversion, 0, true);
        assert_eq!(forced(123.0, General), "1.0e+02");
        assert_eq!(forced(-123.0, Scientific), "-1.0e+02");
        assert_eq!(forced(123.0, Fixed), "123.0");
        assert_eq!(forced(f64::NEG_INFINITY, Fixed), "-inf");
    }

    /// Far more digits than any number has.
    #[test]
    fn printf_with_huge_precision() {
        let zeros = |count| "0".repeat(count);
        assert_eq!(
            ascii_format(1.5, Conversion::Fixed, 5000, false),
            format!("1.5{}", zeros(4999))
        );
        assert_eq!(
            ascii_format(1.5, Conversion::Scientific, 5000, false),
            format!("1.5{}e+00", zeros(4999))
        );
        assert_eq!(format_g(1.5, usize::MAX), "1.5");
        assert_eq!(
            format_g(f64::from_bits(1), usize::MAX).len(),
            751 + ".e-324".len()
        );
    }

    /// The conversions with a fixed number of digits agree with the standard library,
    /// which rounds the exact value as well.
    #[test]
    fn printf_agrees_with_the_standard_library() {
        let mut random = Random::new(5);
        for _ in 0..5_000 {
            let x = f64::from_bits(random.next());
            if !x.is_finite() {
                continue;
            }
            let precision = random.below(30) as usize;
            let text = ascii_format(x, Conversion::Scientific, precision, false);
            // C writes at least two digits of the exponent and always its sign.
            let text = text
                .replace("e+0", "e")
                .replace("e-0", "e-")
                .replace("e+", "e");
            assert_eq!(text, format!("{x:.precision$e}"));
            let exponent = 980 + random.below(80);
            let x = f64::from_bits(x.to_bits() & !(0x7ff << 52) | exponent << 52);
            let text = ascii_format(x, Conversion::Fixed, precision, false);
            assert_eq!(text, format!("{x:.precision$}"));
        }
    }

    /// The limits where the notation changes, on both sides.
    #[test]
    fn switch_of_the_notation() {
        fn check<T: FloatScalar>(new: impl Fn(f64) -> T, max: f64, below_max: f64) {
            let str = |x| float_str(new(x), LegacyMode::Off);
            assert!(str(max).contains('e') && str(-max).contains('e'));
            assert!(!str(below_max).contains('e') && !str(-below_max).contains('e'));
        }
        check(|x| x, 1e16, 1e16f64.next_down());
        check(|x| x as f32, 1e6, 1e6f32.next_down() as f64);
        check(f16::from_f64, 1e3, 999.5);
        let str = |x: f64| float_str(x, LegacyMode::Off);
        assert_eq!(str(1e-4), "0.0001");
        assert_eq!(str(1e-4f64.next_down()), "9.999999999999999e-05");
        // The limit has double precision, and rounding 0.0001 to single precision makes it
        // smaller, but to half precision larger.
        assert_eq!(float_str(1e-4f32, LegacyMode::Off), "1e-04");
        assert_eq!(
            float_str(1e-4f32.next_up(), LegacyMode::Off),
            "0.000100000005"
        );
        assert_eq!(float_str(f16::from_f64(1e-4), LegacyMode::Off), "0.0001");
        // Until NumPy 2.2 the limits were the same for all types.
        assert_eq!(float_str(1e6f32, LegacyMode::V2_2), "1000000.0");
        assert_eq!(float_str(1e6f32, LegacyMode::Off), "1e+06");
    }

    /// The text of every number has to be read as the same number.
    #[test]
    fn python_reprs_round_trip() {
        let mut random = Random::new(6);
        for _ in 0..20_000 {
            let x = f64::from_bits(random.next());
            if x.is_nan() {
                continue;
            }
            assert_eq!(
                python_float_repr(x).parse::<f64>().unwrap().to_bits(),
                x.to_bits()
            );
            let single = f32::from_bits(random.next() as u32);
            if !single.is_nan() {
                let text = float_str(single, LegacyMode::Off);
                assert_eq!(text.parse::<f32>().unwrap().to_bits(), single.to_bits());
            }
        }
    }

    #[test]
    fn long_floats() {
        assert_eq!(format_longfloat(1.0 / 3.0, 4).unwrap(), "3.3333e-01");
        assert_eq!(format_longfloat(1.0, 4).unwrap(), "1.0e+00");
        assert_eq!(
            format_longfloat(1.0 / 3.0, -1).unwrap(),
            "3.333333333333333e-01"
        );
    }

    #[test]
    fn trailing_nuls() {
        assert_eq!(bytes_str(b"a\0b\0\0"), r"b'a\x00b'");
        assert_eq!(str_repr(&[0, 97, 0], LegacyMode::V1_25), r"'\x00a'");
        assert_eq!(strip_nuls(&[0u8; 4]), []);
        // They are part of a void.
        assert_eq!(void_repr(b"\0\0", LegacyMode::Off), r"np.void(b'\x00\x00')");
    }
}

rnp_math::extended_only! {
    #[test]
    fn extended_shortest() {
        use rnp_math::{Float,LongDouble as L};
        for x in [L::ONE+L::EPSILON,L::PI,L::MAX,-L::MIN_POSITIVE,L::from_bits(1),L::from_u64(u64::MAX)] {
            let text=float_str(x,LegacyMode::Off);
            let c=std::ffi::CString::new(text.as_str()).unwrap();
            let (back,n)=L::parse_prefix(&c);
            assert_eq!(n,text.len());
            assert_eq!(back,x,"{text}");
        }
        let expected=if L::FRACTION_BITS==63{"1.0000000000000000001"}else{"1.0000000000000000000000000000000002"};
        assert_eq!(float_str(L::ONE+L::EPSILON,LegacyMode::Off),expected);
    }
}
