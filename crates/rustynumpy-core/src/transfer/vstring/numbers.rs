//! Casts between `StringDType` and numbers.
//!
//! NumPy leaves these to Python: strings are read like by `int()`, `float()` and
//! `complex()`, and written with the `str()` of the scalars.

use super::{Convert, Texts, each};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::legacy::{self, LegacyMode};
use crate::math::fpstatus::{self, FpFlags};
use crate::math::{Complex, c64, c128, f16};
use crate::object::{self, Compare, HostObject};
use crate::transfer::{Transfer, strtod};
use crate::vstring::{self, Missing, Nan, VString, VStringInfo};
use crate::warn::{WarningKind, warn};
use crate::{errstate, match_numeric};
use rnp_format::parse::numpyos::native_strtold;
use rnp_format::parse::python::{
    Literal, complex_from_ucs4, float_from_double, float_from_ucs4, half_from_double, int_from_ucs4,
};
use rnp_format::scalar::{complex_str, write_float_str};
use std::marker::PhantomData;

/// The casts from strings to numeric dtypes other than bool.
pub(super) fn from_vstring(info: &VStringInfo, dst: &DType) -> Box<dyn Transfer> {
    let swap = dst.is_swapped();
    // Without an `na_object`, missing elements are empty strings.
    let texts = Texts {
        missing: (!info.has_missing()).then(|| "".into()),
    };
    let name = match dst.num() {
        TypeNum::Byte => "byte",
        TypeNum::UByte => "unsigned byte",
        TypeNum::Short => "short",
        TypeNum::UShort => "unsigned short",
        TypeNum::Int => "int",
        TypeNum::UInt => "unsigned int",
        TypeNum::Long => "long",
        TypeNum::ULong => "unsigned long",
        TypeNum::LongLong => "long long",
        TypeNum::ULongLong => "unsigned long long",
        TypeNum::LongDouble => return each(ToLongDouble { texts, swap }),
        _ => "",
    };
    match_numeric!(
        dst.num(),
        T => T::from_vstring(Target { texts, swap, name, of: PhantomData }),
        _ => unreachable!("numeric dtype")
    )
}

/// The casts from numeric dtypes other than bool to strings.
pub(super) fn to_vstring(src: &DType, info: &VStringInfo) -> Box<dyn Transfer> {
    let missing = match info.missing() {
        // Only `np.float64` is a Python float, which is what `na_eq_cmp` checks.
        Missing::NanLike(Nan::Float(_)) if src.num() == TypeNum::Double => MissingNumber::Nan,
        Missing::NanLike(Nan::Object(object)) if !src.num().is_integer() => {
            MissingNumber::Equal(src.clone(), object.clone())
        }
        _ => MissingNumber::None,
    };
    let swap = src.is_swapped();
    match_numeric!(
        src.num(),
        T => T::to_vstring(missing, swap),
        _ => unreachable!("numeric dtype")
    )
}

/// The element types of numeric dtypes.
trait Number: Sized + Copy + Send + Sync + 'static {
    /// The cast from strings.
    fn from_vstring(target: Target<Self>) -> Box<dyn Transfer>;
    /// The cast to strings.
    fn to_vstring(missing: MissingNumber, swap: bool) -> Box<dyn Transfer>;
    fn swapped(self) -> Self;
}

/// What casts from strings to a type have in common.
struct Target<T> {
    /// Has no text for missing elements if there may be any.
    texts: Texts,
    swap: bool,
    /// What messages call the type.
    name: &'static str,
    of: PhantomData<fn() -> T>,
}

impl<T: Number> Target<T> {
    /// # Safety
    /// `item` must be a valid element.
    #[inline]
    unsafe fn text(&self, item: *const u8) -> Result<&[u8]> {
        // SAFETY: guaranteed by the caller.
        unsafe { text_of_number(&self.texts, item) }
    }

    /// # Safety
    /// `dst` must be writable for the size of a `T`.
    #[inline]
    unsafe fn write(&self, dst: *mut u8, value: T) {
        let value = if self.swap { value.swapped() } else { value };
        // SAFETY: guaranteed by the caller.
        unsafe { dst.cast::<T>().write_unaligned(value) };
    }
}

/// `load_non_nullable_string`
///
/// # Safety
/// `item` must be a valid element.
#[inline]
unsafe fn text_of_number(texts: &Texts, item: *const u8) -> Result<&[u8]> {
    #[cold]
    fn missing() -> Error {
        Error::value("Arrays with missing data cannot be converted to a non-nullable type")
    }
    // SAFETY: guaranteed by the caller.
    unsafe { texts.get(item)? }.ok_or_else(missing)
}

/// # Safety
/// `src` must be readable for the size of a `T`.
#[inline]
unsafe fn read<T: Number>(src: *const u8, swap: bool) -> T {
    // SAFETY: guaranteed by the caller; numbers may have any bits.
    let value = unsafe { src.cast::<T>().read_unaligned() };
    if swap { value.swapped() } else { value }
}

/// The code points of a string, in a buffer that is used again and again.
fn code_points<'a>(text: &[u8], buffer: &'a mut Vec<u32>) -> &'a [u32] {
    buffer.clear();
    if text.is_ascii() {
        buffer.extend(text.iter().map(|&c| u32::from(c)));
    } else {
        // SAFETY: `text` comes from an element or an `na_object`, and both hold
        // valid UTF-8.
        buffer.extend(
            unsafe { std::str::from_utf8_unchecked(text) }
                .chars()
                .map(u32::from),
        );
    }
    buffer
}

/// Python's `int(text)`, but limited to the range of an `i128`.
#[inline]
pub(super) fn parse_int(text: &[u8], buffer: &mut Vec<u32>) -> Result<i128> {
    // Most numbers are a few digits, which cannot overflow.
    let (negative, digits) = match text {
        [b'-', digits @ ..] => (true, digits),
        _ => (false, text),
    };
    if (1..=18).contains(&digits.len()) && digits.iter().all(u8::is_ascii_digit) {
        let value = digits
            .iter()
            .fold(0, |value, digit| 10 * value + i64::from(digit - b'0'));
        return Ok(i128::from(if negative { -value } else { value }));
    }
    Ok(int_from_ucs4(code_points(text, buffer), Literal::Python)?)
}

/// A number in decimal digits.
#[inline]
pub(super) fn write_int(magnitude: u64, negative: bool) -> Result<VString> {
    // The longest ones are `u64::MAX` and `i64::MIN`.
    let mut buffer = [0; 20];
    let mut start = buffer.len();
    let mut rest = magnitude;
    loop {
        start -= 1;
        buffer[start] = b'0' + (rest % 10) as u8;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    if negative {
        start -= 1;
        buffer[start] = b'-';
    }
    // SAFETY: digits and a sign.
    unsafe { pack(&buffer[start..]) }
}

/// Makes an element of a number.
///
/// # Safety
/// The text must consist of ASCII characters.
#[inline]
unsafe fn pack(text: &[u8]) -> Result<VString> {
    // SAFETY: ASCII characters are valid UTF-8.
    unsafe { VString::from_utf8_unchecked(text) }.map_err(no_memory)
}

#[cold]
fn no_memory(_: Error) -> Error {
    Error::memory("Failed to pack string while converting from python string")
}

/// `string_to_int`
struct ToInt<T>(Target<T>);

/// `type_to_string`
struct FromInt<T> {
    swap: bool,
    of: PhantomData<fn(T)>,
}

macro_rules! integers {
    ($($int:ty: $widest:ty,)*) => {$(
        impl Number for $int {
            fn from_vstring(target: Target<$int>) -> Box<dyn Transfer> {
                each(ToInt(target))
            }

            fn to_vstring(_: MissingNumber, swap: bool) -> Box<dyn Transfer> {
                each(FromInt::<$int> { swap, of: PhantomData })
            }

            #[inline]
            fn swapped(self) -> $int {
                self.swap_bytes()
            }
        }

        impl Convert for ToInt<$int> {
            type Run = Vec<u32>;

            #[inline]
            unsafe fn convert(&self, buffer: &mut Vec<u32>, src: *const u8, dst: *mut u8) -> Result<()> {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    let value = parse_int(self.0.text(src)?, buffer)?;
                    if <$widest>::try_from(value).is_err() {
                        return Err(out_of_bounds::<$widest>(value, self.0.name));
                    }
                    // NumPy only looks after this whether the number has changed.
                    self.0.write(dst, value as $int);
                    if <$int>::try_from(value).is_err() {
                        return Err(out_of_bounds::<$widest>(value, self.0.name));
                    }
                }
                Ok(())
            }
        }

        impl Convert for FromInt<$int> {
            type Run = ();

            #[inline]
            unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    let value: $int = read(src, self.swap);
                    #[allow(unused_comparisons)]
                    let negative = value < 0;
                    let magnitude = if negative { (value as i64).unsigned_abs() } else { value as u64 };
                    vstring::store(dst, write_int(magnitude, negative)?);
                }
                Ok(())
            }
        }
    )*};
}

integers! {
    i8: i64,
    i16: i64,
    i32: i64,
    i64: i64,
    u8: u64,
    u16: u64,
    u32: u64,
    u64: u64,
}

/// The error for an integer that is too large for its type. Integers pass through
/// the `Widest` C type with the same signedness first.
#[cold]
fn out_of_bounds<Widest>(value: i128, name: &str) -> Error
where
    Widest: TryFrom<i128> + TryFrom<i32>,
{
    let signed = <Widest as TryFrom<i32>>::try_from(-1).is_ok();
    Error::overflow(if value < 0 && !signed {
        "can't convert negative int to unsigned".into()
    } else if <Widest as TryFrom<i128>>::try_from(value).is_err() {
        "int too big to convert".into()
    } else {
        format!("Integer {value} is out of bounds for {name}")
    })
}

/// Which numbers become missing strings.
enum MissingNumber {
    None,
    Nan,
    /// Those that equal an object.
    Equal(DType, HostObject),
}

impl MissingNumber {
    /// # Safety
    /// `item` must be a valid element of the dtype that this was made for.
    #[cold]
    unsafe fn equals_object(dtype: &DType, object: &HostObject, item: *const u8) -> Result<bool> {
        let vtable = object::vtable()?;
        // SAFETY: guaranteed by the caller; both references are alive while they are
        // compared.
        unsafe {
            let number = (vtable.scalar)(dtype, item)?;
            let equal = (vtable.compare_bool)(Compare::Eq, number, object.as_ptr());
            (vtable.decref)(number);
            // Objects that cannot be compared are different.
            Ok(equal.unwrap_or(false))
        }
    }
}

/// The settings for writing numbers, and a buffer to write them to.
struct Writer {
    buffer: Vec<u8>,
    legacy: LegacyMode,
}

impl Default for Writer {
    fn default() -> Writer {
        Writer {
            buffer: Vec::new(),
            legacy: legacy::mode(),
        }
    }
}

/// `string_to_float` and `string_to_complex_float`
struct ToFloat<T>(Target<T>);

/// `float_to_string`
struct FromFloat<T> {
    missing: MissingNumber,
    swap: bool,
    of: PhantomData<fn(T)>,
}

/// Floating point and complex numbers.
trait Inexact: Number {
    fn parse(text: &[u8], buffer: &mut Vec<u32>) -> Result<Self>;
    fn write(self, writer: &mut Writer) -> Result<VString>;
    fn is_nan(self) -> bool;
    /// Whether NumPy raises the invalid flag when it formats the number.
    fn is_invalid(self, legacy: LegacyMode) -> bool;
}

macro_rules! inexact {
    ($($number:ty: |$value:ident| $swapped:expr;)*) => {$(
        impl Number for $number {
            fn from_vstring(target: Target<$number>) -> Box<dyn Transfer> {
                each(ToFloat(target))
            }

            fn to_vstring(missing: MissingNumber, swap: bool) -> Box<dyn Transfer> {
                each(FromFloat::<$number> { missing, swap, of: PhantomData })
            }

            #[inline]
            fn swapped(self) -> $number {
                let $value = self;
                $swapped
            }
        }
    )*};
}

inexact! {
    f16: |x| f16::from_bits(x.to_bits().swap_bytes());
    f32: |x| f32::from_bits(x.to_bits().swap_bytes());
    f64: |x| f64::from_bits(x.to_bits().swap_bytes());
    c64: |z| c64 { re: z.re.swapped(), im: z.im.swapped() };
    c128: |z| c128 { re: z.re.swapped(), im: z.im.swapped() };
}

/// Python's `float(text)`.
#[inline]
fn parse_float(text: &[u8], buffer: &mut Vec<u32>) -> Result<f64> {
    // Rust reads plain numbers like Python, but knows neither its underscores nor
    // its spaces.
    let is_plain = |c: &u8| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E');
    if text.iter().all(is_plain)
        // SAFETY: these are ASCII characters.
        && let Ok(value) = unsafe { std::str::from_utf8_unchecked(text) }.parse()
    {
        if strtod::may_have_flags(value, text.len()) {
            strtod::raise_flags(text.iter().map(|&c| u32::from(c)));
        }
        return Ok(value);
    }
    let text = code_points(text, buffer);
    let value = float_from_ucs4(text, Literal::Python)?;
    if strtod::may_have_flags(value, text.len()) {
        strtod::raise_flags(text.iter().copied());
    }
    Ok(value)
}

/// Reports the overflow that NumPy checks for after each number.
#[inline]
fn narrowed<T>((value, overflow): (T, bool)) -> Result<T> {
    if overflow {
        errstate::report("cast", FpFlags::OVERFLOW)?;
    }
    Ok(value)
}

macro_rules! floats {
    ($($float:ty: quiet $quiet:expr, |$x:ident| $from_f64:expr,
        |$legacy:ident| $compares_nan:expr;)*) => {$(
        impl Inexact for $float {
            #[inline]
            fn parse(text: &[u8], buffer: &mut Vec<u32>) -> Result<$float> {
                let $x = parse_float(text, buffer)?;
                $from_f64
            }

            #[inline]
            fn write(self, writer: &mut Writer) -> Result<VString> {
                writer.buffer.clear();
                write_float_str(&mut writer.buffer, self, writer.legacy);
                // SAFETY: digits, letters and punctuation.
                unsafe { pack(&writer.buffer) }
            }

            #[inline]
            fn is_nan(self) -> bool {
                <$float>::is_nan(self)
            }

            #[inline]
            fn is_invalid(self, $legacy: LegacyMode) -> bool {
                // Signaling NaNs get converted to another type.
                <$float>::is_nan(self) && (self.to_bits() & (1 << $quiet) == 0 || $compares_nan)
            }
        }
    )*};
}

floats! {
    // `halftype_str_either` looks at the magnitude of all numbers.
    f16: quiet 9, |x| narrowed(half_from_double(x)), |legacy| legacy != LegacyMode::V1_13;
    f32: quiet 22, |x| narrowed(float_from_double(x)), |_legacy| false;
    f64: quiet 51, |x| Ok(x), |_legacy| false;
}

macro_rules! complexes {
    ($($complex:ty: |$z:ident| $from_c128:expr;)*) => {$(
        impl Inexact for $complex {
            fn parse(text: &[u8], buffer: &mut Vec<u32>) -> Result<$complex> {
                let text = code_points(text, buffer);
                let $z: c128 = complex_from_ucs4(text, Literal::Python)?;
                if [$z.re, $z.im].iter().any(|&x| strtod::may_have_flags(x, text.len())) {
                    strtod::raise_flags(text.iter().copied());
                }
                Ok($from_c128)
            }

            fn write(self, writer: &mut Writer) -> Result<VString> {
                VString::new(&complex_str(Complex { re: self.re, im: self.im }, writer.legacy))
                    .map_err(no_memory)
            }

            #[inline]
            fn is_nan(self) -> bool {
                self.re.is_nan() || self.im.is_nan()
            }

            #[inline]
            fn is_invalid(self, legacy: LegacyMode) -> bool {
                self.re.is_invalid(legacy) || self.im.is_invalid(legacy)
            }
        }
    )*};
}

complexes! {
    c64: |z| c64 { re: z.re as f32, im: z.im as f32 };
    c128: |z| z;
}

rnp_math::extended_only! {
    use crate::math::{LongDouble as L,CLongDouble as C};
    inexact! {
        L: |x| x.swap_storage();
        C: |z| C::new(z.re.swapped(),z.im.swapped());
    }

    impl Inexact for L {
        fn parse(text:&[u8],_:&mut Vec<u32>)->Result<Self>{
            Ok(rnp_format::parse::python::native_longdouble_from_bytes(text)?.0)
        }
        fn write(self,writer:&mut Writer)->Result<VString>{
            writer.buffer.clear();
            write_float_str(&mut writer.buffer,self,writer.legacy);
            // SAFETY: a number consists of ASCII characters.
            unsafe {pack(&writer.buffer)}
        }
        fn is_nan(self)->bool {rnp_math::Float::is_nan(self)}
        fn is_invalid(self,_:LegacyMode)->bool{
            self.is_nan() && self.to_bits() & (1 << (L::FRACTION_BITS-1)) == 0
        }
    }

    complexes! {
        C: |z| crate::transfer::numcast::CastTo::cast_to(z);
    }
}

impl<T: Inexact> Convert for ToFloat<T> {
    type Run = Vec<u32>;

    #[inline]
    unsafe fn convert(&self, buffer: &mut Vec<u32>, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.write(dst, T::parse(self.0.text(src)?, buffer)?) };
        Ok(())
    }

    fn checks_fp_errors(&self) -> bool {
        true
    }
}

impl<T: Inexact> Convert for FromFloat<T> {
    type Run = Writer;

    #[inline]
    unsafe fn convert(&self, writer: &mut Writer, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let value: T = read(src, self.swap);
            if value.is_invalid(writer.legacy) {
                fpstatus::raise_invalid();
            }
            let missing = match &self.missing {
                MissingNumber::None => false,
                MissingNumber::Nan => value.is_nan(),
                MissingNumber::Equal(dtype, object) => {
                    MissingNumber::equals_object(dtype, object, src)?
                }
            };
            vstring::store(
                dst,
                if missing {
                    VString::MISSING
                } else {
                    value.write(writer)?
                },
            );
        }
        Ok(())
    }

    fn checks_fp_errors(&self) -> bool {
        true
    }
}

/// `string_to_float<npy_longdouble>`, which leaves the parsing to C, unlike the
/// others.
struct ToLongDouble {
    texts: Texts,
    swap: bool,
}

impl Convert for ToLongDouble {
    type Run = ();

    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let text = unsafe { text_of_number(&self.texts, src)? };
        let c_string = text.split(|&c| c == 0).next().unwrap_or_default();
        let number = native_strtold(c_string);
        if number.len == 0 || number.len != text.len() {
            let reason = if number.range_error {
                "Numerical result out of range"
            } else {
                "Success"
            };
            return Err(Error::value(format!(
                "invalid literal for long double: {} ({reason})",
                String::from_utf8_lossy(c_string),
            )));
        }
        if number.range_error {
            warn(
                WarningKind::Runtime,
                "overflow encountered in conversion from string",
            )?;
        }
        let value: rnp_math::LongDouble = if self.swap {
            number.value.swapped()
        } else {
            number.value
        };
        // SAFETY: as above.
        unsafe { dst.cast::<rnp_math::LongDouble>().write_unaligned(value) };
        Ok(())
    }
}
