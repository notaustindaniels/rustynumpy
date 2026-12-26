//! Text to numbers: the `*_setitem` functions of `arraytypes.c.src` for `str` and `bytes`
//! objects, which call `int()`, `float()`, `complex()` or `strtold`.

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::half;

use super::super::steps::{swap_loop, swap_unit};
use super::super::{CastLoop, Place};
use super::codec::{self, Chars, Layout};
use super::{fallible_loop, flags};
use crate::dtype::{DType, TypeNum};
use crate::element::{Complex, Element, c64, c128, f16};
use crate::error::Result;
use crate::warnings::{self, Category};
use crate::{bail, err, errstate, pytext, with_number_type};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Str,
    Bytes,
    /// `np.void`, which behaves like `bytes` in many respects.
    Void,
}

/// One element, as the scalar that NumPy makes of it.
struct Scalar {
    /// Code points or bytes.
    chars: Chars,
    kind: Kind,
}

impl Scalar {
    /// The element of a `bytes` array.
    fn bytes(&self) -> Vec<u8> {
        self.chars.iter().map(|&c| c as u8).collect()
    }

    /// `repr` of the scalar.
    fn repr(&self) -> String {
        match self.kind {
            Kind::Str => format!("np.str_({})", pytext::repr_str(&self.chars)),
            Kind::Bytes => format!("np.bytes_({})", pytext::repr_bytes(&self.bytes())),
            // Shows up in messages as the object that it was converted to.
            Kind::Void => pytext::repr_bytes(&self.bytes()),
        }
    }

    /// `int(self)`
    fn to_int(&self) -> Result<BigInt> {
        // `bytes` may contain neither digits nor white space beyond ASCII.
        if self.kind == Kind::Str || self.chars.iter().all(|&c| c < 0x80) {
            match pytext::int_from_str(&self.chars, 10) {
                Err(e) if e.message().starts_with("invalid literal") => {}
                result => return result,
            }
        }
        let shown = match self.kind {
            Kind::Str => self.repr(),
            _ => pytext::repr_bytes(&self.bytes()),
        };
        let shown: String = shown.chars().take(200).collect();
        Err(err!(Value, "invalid literal for int() with base 10: {shown}"))
    }

    /// `float(self)`
    fn to_float(&self) -> Result<f64> {
        let value = match self.kind {
            Kind::Str => pytext::parse_float(&self.chars),
            _ => pytext::parse_float_bytes(&self.bytes()),
        };
        let v = value
            .ok_or_else(|| err!(Value, "could not convert string to float: {}", self.repr()))?;
        if v == 0.0 || v.is_infinite() {
            flags::raise(&self.chars);
        }
        Ok(v)
    }

    /// `float(self)` for a real target other than long double.
    fn to_real(&self) -> Result<f64> {
        match self.to_float() {
            Err(cause) if self.kind == Kind::Void => {
                Err(err!(Value, "setting an array element with a sequence.").with_cause(cause))
            }
            result => result,
        }
    }

    /// `complex(self)`, decoding `bytes` first.
    fn to_complex(&self) -> Result<c128> {
        if self.kind == Kind::Void {
            return Ok(c128::new(self.to_float()?, 0.0));
        }
        let v = self.to_complex_inner()?;
        // Other results are in the middle of the range.
        if [v.re, v.im].iter().any(|&x| x == 0.0 || x.is_infinite()) {
            flags::raise(&self.chars);
        }
        Ok(v)
    }

    fn to_complex_inner(&self) -> Result<c128> {
        if self.kind == Kind::Str {
            return pytext::complex_from_str(&self.chars).map_err(|e| {
                // The message of a misplaced underscore shows the scalar.
                match e.message().starts_with("could not convert") {
                    true => {
                        err!(Value, "could not convert string to complex: {}", self.repr())
                    }
                    false => e,
                }
            });
        }
        let bytes = self.bytes();
        let chars: Chars = codec::decode_utf8(&bytes)?.chars().map(u32::from).collect();
        pytext::complex_from_str(&chars)
    }

    /// `string_to_long_double`
    fn to_longdouble(&self) -> Result<f64> {
        let bytes = match self.kind {
            Kind::Void => return self.to_float(),
            Kind::Bytes => self.bytes(),
            Kind::Str => {
                codec::check_utf8_chars(&self.chars)?;
                let char = |&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER);
                let text: String = self.chars.iter().map(char).collect();
                text.into_bytes()
            }
        };
        long_double_from_str(&bytes)
    }
}

/// The `longdouble` that a Python `str` (as code points) or `bytes` stands for
/// (`string_to_long_double`).
pub(crate) fn longdouble_from_text(chars: &[u32], is_bytes: bool) -> Result<f64> {
    let kind = if is_bytes { Kind::Bytes } else { Kind::Str };
    Scalar { chars: Chars::from_slice(chars), kind }.to_longdouble()
}

/// `np.longdouble(text)` (`string_to_long_double`). Numbers beyond the range warn and become
/// infinite or tiny.
pub fn long_double_from_str(bytes: &[u8]) -> Result<f64> {
    // C sees the text up to the first NUL.
    let end = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
    let text = &bytes[..end];
    let number = strtold(text);
    if let Some(flag) = number.range_error {
        fpe::raise(flag);
        // Also for numbers that are too small.
        warnings::warn(Category::Runtime, "overflow encountered in conversion from string")?;
    }
    if number.len == 0 || number.len < text.len() {
        let text = String::from_utf8_lossy(text);
        bail!(Value, "invalid literal for long double: {text}");
    }
    Ok(number.value)
}

/// Does the mantissa of a valid number have a digit other than zero?
fn has_nonzero_digit(s: &[u8]) -> bool {
    s.iter().take_while(|&&c| !matches!(c, b'e' | b'E')).any(|c| matches!(c, b'1'..=b'9'))
}

pub(in super::super) struct Strtold {
    pub value: f64,
    /// Bytes that belong to the number, including white space in front of it.
    pub len: usize,
    /// `errno` is `ERANGE`: the value is infinite, or tiny and inexact.
    pub range_error: Option<FpFlags>,
}

/// `NumPyOS_ascii_strtold` for a platform whose `long double` is `double`.
pub(in super::super) fn strtold(s: &[u8]) -> Strtold {
    if let Some(number) = hexadecimal(s) {
        return number;
    }
    let (value, len) = pytext::ascii_strtod(s);
    if !s[..len].iter().any(u8::is_ascii_digit) {
        // Infinity, NaN, or nothing but white space, which counts as zero.
        let value = if value.is_finite() { 0.0 } else { value };
        return Strtold { value, len, range_error: None };
    }
    let range_error = if value.is_infinite() {
        Some(FpFlags::OVERFLOW)
    } else if value.abs() < f64::MIN_POSITIVE && has_nonzero_digit(&s[..len]) {
        // A subnormal number takes hundreds of digits to be written exactly.
        Some(FpFlags::UNDERFLOW)
    } else {
        None
    };
    Strtold { value, len, range_error }
}

/// The hexadecimal floats of C, such as `0x1.8p3`. `None` if `s` does not start with one.
fn hexadecimal(s: &[u8]) -> Option<Strtold> {
    let mut at = s.iter().take_while(|c| matches!(c, b'\t'..=b'\r' | b' ')).count();
    let negative = s.get(at) == Some(&b'-');
    at += matches!(s.get(at), Some(b'+' | b'-')) as usize;
    if s.get(at) != Some(&b'0') || !matches!(s.get(at + 1), Some(b'x' | b'X')) {
        return None;
    }
    at += 2;

    // 64 bits of the mantissa and whether there were more.
    let (mut mantissa, mut exponent, mut sticky) = (0u64, 0i64, false);
    let (mut digits, mut after_point) = (0, false);
    loop {
        match s.get(at) {
            Some(b'.') if !after_point => after_point = true,
            Some(&c) if c.is_ascii_hexdigit() => {
                let digit = (c as char).to_digit(16).unwrap() as u64;
                digits += 1;
                if mantissa >> 60 == 0 {
                    mantissa = mantissa << 4 | digit;
                    exponent -= 4 * after_point as i64;
                } else {
                    sticky |= digit != 0;
                    exponent += 4 * !after_point as i64;
                }
            }
            _ => break,
        }
        at += 1;
    }
    if digits == 0 {
        // The zero in front of the `x` is the number.
        return None;
    }
    if matches!(s.get(at), Some(b'p' | b'P')) {
        let sign = matches!(s.get(at + 1), Some(b'+' | b'-')) as usize;
        let start = at + 1 + sign;
        let len = s[start..].iter().take_while(|c| c.is_ascii_digit()).count();
        if len > 0 {
            let value = s[start..start + len]
                .iter()
                .fold(0i64, |v, &d| v.saturating_mul(10).saturating_add((d - b'0') as i64));
            let value = value.min(1 << 40);
            exponent += if s[at + 1] == b'-' { -value } else { value };
            at = start + len;
        }
    }

    let (value, range_error) = scale(mantissa, sticky, exponent);
    Some(Strtold { value: if negative { -value } else { value }, len: at, range_error })
}

/// `mantissa * 2**exponent`, where `sticky` stands for lost bits, rounded once to nearest.
fn scale(mantissa: u64, sticky: bool, exponent: i64) -> (f64, Option<FpFlags>) {
    if mantissa == 0 {
        return (0.0, None);
    }
    let zeros = mantissa.leading_zeros();
    let mantissa = mantissa << zeros;
    // Exponent of the leading bit.
    let mut top = exponent + 63 - zeros as i64;
    let tiny = top < -1022;
    // Bits below the precision: 11 of 64, more if the result is subnormal.
    let cut = (11 + if tiny { -1022 - top } else { 0 }).min(65) as u32;
    let (mut bits, rest, half) = match cut {
        65 => (0, 1, 2), // less than half of the smallest number
        64 => (0, mantissa, 1 << 63),
        _ => (mantissa >> cut, mantissa & ((1 << cut) - 1), 1 << (cut - 1)),
    };
    let inexact = rest != 0 || sticky;
    if rest > half || rest == half && (sticky || bits & 1 == 1) {
        bits += 1;
    }
    if tiny {
        // The leading bit may have become that of the smallest normal number.
        return (f64::from_bits(bits), inexact.then_some(FpFlags::UNDERFLOW));
    }
    if bits >> 53 != 0 {
        bits >>= 1;
        top += 1;
    }
    if top > 1023 {
        return (f64::INFINITY, Some(FpFlags::OVERFLOW));
    }
    (f64::from_bits(bits & ((1 << 52) - 1) | ((top + 1023) as u64) << 52), None)
}

/// The error of `PyUFunc_GiveFloatingpointErrors`, which comes at once and once more when the
/// flag is found at the end.
fn overflow() -> Result<()> {
    fpe::raise(FpFlags::OVERFLOW);
    errstate::report("cast", FpFlags::OVERFLOW)
}

/// Rounds to `f32`; finite numbers that become infinite are one overflow.
fn narrow<const N: usize>(wide: [f64; N]) -> Result<[f32; N]> {
    let narrow = wide.map(|v| v as f32);
    if narrow.iter().zip(&wide).any(|(n, w)| n.is_infinite() && !w.is_infinite()) {
        overflow()?;
    }
    Ok(narrow)
}

/// Numbers that can be read from text.
trait Parse: Element {
    /// `num` is the exact target, of which this is the memory type.
    fn parse(s: &Scalar, num: TypeNum) -> Result<Self>;
}

macro_rules! parse_int {
    ($($t:ty => $cast:ident);*) => {$(
        impl Parse for $t {
            fn parse(s: &Scalar, num: TypeNum) -> Result<$t> {
                if let Some(v) = short_int(&s.chars).and_then(|v| v.$cast()) {
                    return Ok(v);
                }
                let v = s.to_int()?;
                if let Some(v) = v.$cast() {
                    return Ok(v);
                }
                // The value passes through `long`, or `unsigned long` for unsigned targets
                // from 32 bits on.
                let unsigned = matches!(num, TypeNum::UInt | TypeNum::ULong | TypeNum::ULongLong);
                if v.to_i64().is_none() && !(unsigned && v.to_u64().is_some()) {
                    return Err(if matches!(num, TypeNum::LongLong | TypeNum::ULongLong) {
                        err!(Overflow, "int too big to convert")
                    } else {
                        err!(Overflow, "Python int too large to convert to C long")
                    });
                }
                let name = num.canonical().name();
                Err(err!(Overflow, "Python integer {v} out of bounds for {name}"))
            }
        }
    )*};
}
parse_int! {
    i8 => to_i8; u8 => to_u8; i16 => to_i16; u16 => to_u16;
    i32 => to_i32; u32 => to_u32; i64 => to_i64; u64 => to_u64
}

/// The value of up to 18 plain digits with an optional sign: nearly all integers.
fn short_int(s: &[u32]) -> Option<i64> {
    let (negative, digits) = match s {
        [sign, rest @ ..] if *sign == '-' as u32 => (true, rest),
        _ => (false, s),
    };
    if digits.is_empty() || digits.len() > 18 {
        return None;
    }
    let mut v = 0i64;
    for &c in digits {
        let digit = c.wrapping_sub('0' as u32);
        if digit > 9 {
            return None;
        }
        v = v * 10 + digit as i64;
    }
    Some(if negative { -v } else { v })
}

impl Parse for bool {
    /// Strings are false if they are empty, `void` is if all bytes are zero.
    fn parse(s: &Scalar, _: TypeNum) -> Result<bool> {
        Ok(match s.kind {
            Kind::Void => s.chars.iter().any(|&c| c != 0),
            _ => !s.chars.is_empty(),
        })
    }
}
impl Parse for f64 {
    fn parse(s: &Scalar, num: TypeNum) -> Result<f64> {
        if num == TypeNum::LongDouble { s.to_longdouble() } else { s.to_real() }
    }
}
impl Parse for f32 {
    fn parse(s: &Scalar, _: TypeNum) -> Result<f32> {
        let [v] = narrow([s.to_real()?])?;
        Ok(v)
    }
}
impl Parse for f16 {
    fn parse(s: &Scalar, _: TypeNum) -> Result<f16> {
        let v = s.to_real()?;
        let narrow = half::from_f64(v);
        if half::to_f32(narrow).is_infinite() && !v.is_infinite() {
            overflow()?;
        }
        Ok(narrow)
    }
}
impl Parse for c64 {
    fn parse(s: &Scalar, _: TypeNum) -> Result<c64> {
        let v = s.to_complex()?;
        let [re, im] = narrow([v.re, v.im])?;
        Ok(Complex::new(re, im))
    }
}
impl Parse for c128 {
    fn parse(s: &Scalar, _: TypeNum) -> Result<c128> {
        s.to_complex()
    }
}

/// Kernel from strings to the numeric dtype `to`.
pub(super) fn parse_loop(from: &DType, layout: Layout, to: &DType, place: Place) -> CastLoop {
    let kind = if layout.is_bytes { Kind::Bytes } else { Kind::Str };
    scalar_loop(from, to, place, move |ptr| {
        // SAFETY: `scalar_loop` passes valid elements.
        Ok(Scalar { chars: unsafe { layout.read(ptr) }?, kind })
    })
}

/// Kernel from the plain `void` dtype `from` to the numeric dtype `to`.
pub(in super::super) fn void_to_number(from: &DType, to: &DType, place: Place) -> CastLoop {
    let size = from.itemsize();
    scalar_loop(from, to, place, move |ptr| {
        // SAFETY: `scalar_loop` passes valid elements.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, size) };
        Ok(Scalar { chars: bytes.iter().map(|&c| c as u32).collect(), kind: Kind::Void })
    })
}

/// Kernel for elements that `read` turns into scalars.
fn scalar_loop(
    from: &DType,
    to: &DType,
    place: Place,
    read: impl Fn(*const u8) -> Result<Scalar> + Send + Sync + 'static,
) -> CastLoop {
    with_number_type!(to.num(), T => typed_loop::<T, _>(from, to, place, read), _ => {
        unreachable!("numeric dtypes")
    })
}

fn typed_loop<T: Parse, F>(from: &DType, to: &DType, place: Place, read: F) -> CastLoop
where
    F: Fn(*const u8) -> Result<Scalar> + Send + Sync + 'static,
{
    let num = to.num();
    let swap = to.is_swapped().then(|| swap_loop(to.itemsize(), swap_unit(to)));
    fallible_loop(from, to, place, swap, move |src, dst| {
        let value = T::parse(&read(src)?, num)?;
        // SAFETY: `fallible_loop` passes valid elements.
        unsafe { T::write(dst, value) };
        Ok(())
    })
}
