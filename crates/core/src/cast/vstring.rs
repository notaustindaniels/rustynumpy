//! Conversions from and to `StringDType` (`stringdtype/casts.cpp`).
//!
//! `StringDType` has no byte order, and its elements may lie at any address. The other side
//! can be swapped or misaligned, which the kernels handle one element at a time.

use smallvec::SmallVec;

use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::half;

use super::steps::{swap_loop, swap_unit};
use super::strings::{fallible_loop, raise_flags, strtold};
use super::{CastInfo, CastLevel, CastLoop, Place, no_cast_error};
use crate::args::Casting;
use crate::datetime::calendar::{DateTimeFields, NAT};
use crate::datetime::iso::{IsoOptions, make_iso_8601_datetime, parse_iso_8601_datetime};
use crate::dtype::{DType, DTypeClass, NaKind, TypeNum};
use crate::element::{Complex, Element as Number, c64, c128, f16};
use crate::error::{Error, Result};
use crate::printing::{TextKind, legacy_mode, write_number};
use crate::scalar::Scalar;
use crate::strings::buffer::utf8;
use crate::strings::vstring::{self, Element, get};
use crate::warnings::{self, Category};
use crate::{bail, errstate, pytext, with_number_type};

/// See [`super::cast_info`].
///
/// NumPy declares a safety for each pair of classes, too, and asks for the one of a pair of
/// dtypes only if the declared one is not good enough. `can_cast` knows where they differ.
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    use TypeNum::*;
    let (Some(f), Some(t)) = (from.class().type_num(), to.type_num()) else { return Ok(None) };
    let given = given.cloned();
    if (f, t) == (VString, VString) {
        let to = given.unwrap_or_else(|| from.clone());
        let loses_missing = from.vstring_params().na.is_some() && to.vstring_params().na.is_none();
        let mut info =
            CastInfo::new(to, if loses_missing { CastLevel::Unsafe } else { CastLevel::No });
        if !from.is_equivalent(&info.to) {
            info.view_offset = None;
        }
        return Ok(Some(info));
    }
    if t == VString {
        let level = match f {
            String | Unicode | Void => CastLevel::SameKind,
            _ => CastLevel::Safe,
        };
        return Ok(Some(CastInfo::new(given.unwrap_or(DType::VSTRING), level)));
    }
    let to = match given {
        Some(to) => to,
        None if t.is_flexible() => {
            bail!(
                Type,
                "Casting from StringDType to a fixed-width dtype with an unspecified size is not \
                 currently supported, specify an explicit size for the output dtype instead."
            )
        }
        None if t.is_datetime() => {
            bail!(
                Type,
                "Casting from StringDType to datetimes without a unit is not currently supported"
            )
        }
        None => to.default_dtype(),
    };
    require_simple(&to)?;
    let level = match t {
        String | Unicode => CastLevel::SameKind,
        _ => CastLevel::Unsafe,
    };
    Ok(Some(CastInfo::new(to, level)))
}

fn require_simple(to: &DType) -> Result<()> {
    if to.has_fields() || to.subarray_parts().is_some() {
        bail!(Type, "Casting from StringDType to a structured dtype is not supported.")
    }
    Ok(())
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(from: &DType, to: &DType, place: Place) -> Result<CastLoop> {
    use TypeNum::*;
    // Calls that allow every conversion have not asked `cast_info`.
    require_simple(to)?;
    Ok(match (from.num(), to.num()) {
        (VString, VString) => between_params(from, to),
        (Bool, VString) => from_bool(),
        (n, VString) if n.is_number() => from_number(from, to)?,
        (DateTime, VString) => from_datetime(from, to),
        (TimeDelta, VString) => from_timedelta(from, to),
        (String, VString) => {
            from_bytes(from.itemsize(), "Invalid UTF-8 bytes found, cannot convert to StringDType")
        }
        (Unicode, VString) => from_unicode(from),
        (Void, VString) => {
            from_bytes(from.itemsize(), "Invalid UTF-8 bytes found, cannot convert to UTF-8")
        }
        (VString, Bool) => to_bool(from),
        (VString, n) if n.is_number() => to_number(from, to, place),
        (VString, DateTime) => to_datetime(from, to, place),
        (VString, TimeDelta) => to_timedelta(from, to, place),
        (VString, String) => to_bytes(from, to, place),
        (VString, Unicode) => to_unicode(from, to),
        (VString, Void) => to_void(from, to),
        _ => return Err(no_cast_error(from, to)),
    })
}

/// Kernel that calls `convert` for each pair of elements until one fails.
fn each(convert: impl Fn(*const u8, *mut u8) -> Result<()> + Send + Sync + 'static) -> CastLoop {
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            convert(src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds))?;
        }
        Ok(())
    })
    .no_fpe()
}

// --------------------------------------------------------------------- //
// Missing values
// --------------------------------------------------------------------- //

/// What missing elements of the source become.
struct Missing {
    /// The dtype has a missing-value object that is not a string.
    is_missing: bool,
    is_nan: bool,
    /// The missing-value object if it is a string, or nothing.
    text: String,
    /// `str()` of the missing-value object, or nothing.
    name: String,
}

impl Missing {
    fn of(dtype: &DType) -> Missing {
        let na = dtype.vstring_params().na.as_deref();
        let text = match na.map(|na| &na.kind) {
            Some(NaKind::Str(text)) => text.clone(),
            _ => String::new(),
        };
        Missing {
            is_missing: na.is_some_and(|na| !matches!(na.kind, NaKind::Str(_))),
            is_nan: na.is_some_and(|na| na.kind == NaKind::Nan),
            text,
            name: na.map(|na| na.name.clone()).unwrap_or_default(),
        }
    }

    /// Text for dtypes that cannot represent missing values (`load_nullable_string`).
    ///
    /// # Safety
    /// As for [`get`].
    unsafe fn text(&self, ptr: *const u8) -> &str {
        // SAFETY: guaranteed by the caller.
        let element = unsafe { get(ptr) };
        element.unwrap_or(if self.is_missing { &self.name } else { &self.text })
    }

    /// Text of a time, unless it is missing.
    ///
    /// # Safety
    /// As for [`get`].
    unsafe fn time(&self, ptr: *const u8) -> Option<&str> {
        // SAFETY: guaranteed by the caller.
        let element = unsafe { get(ptr) };
        let text = element.or((!self.is_missing).then_some(&*self.text))?;
        (!text.is_empty() && !text.eq_ignore_ascii_case("nat")).then_some(text)
    }
}

/// Between two `StringDType`s, whose parameters may differ (`string_to_string`).
pub(super) fn between_params(from: &DType, to: &DType) -> CastLoop {
    let name = match (&from.vstring_params().na, &to.vstring_params().na) {
        (Some(na), None) => Some(na.name.clone()),
        _ => None,
    };
    // SAFETY: valid elements. The text is copied before the target is replaced, which may be
    // the source.
    each(move |src, dst| unsafe {
        match &name {
            Some(name) => Element::new(get(src).or(Some(name))).store(dst),
            None => vstring::copy(src, dst),
        }
        Ok(())
    })
}

// --------------------------------------------------------------------- //
// To StringDType
// --------------------------------------------------------------------- //

fn from_bool() -> CastLoop {
    // SAFETY (here and below): the pointers are valid for elements of the two dtypes.
    each(|src, dst| unsafe {
        let text = match *src {
            0 => "False",
            1 => "True",
            _ => bail!(Runtime, "invalid value encountered in bool to string cast"),
        };
        Element::new(Some(text)).store(dst);
        Ok(())
    })
}

/// The text of a number (`type_to_string`, `float_to_string`).
fn from_number(from: &DType, to: &DType) -> Result<CastLoop> {
    let num = from.num();
    let legacy = legacy_mode()?;
    let swap = from.is_swapped().then(|| swap_loop(from.itemsize(), swap_unit(from)));
    let may_match = |na: &NaKind| !num.is_integer() && *na == NaKind::Nan;
    let na = to.vstring_params().na.clone().filter(|na| may_match(&na.kind));
    // Any number can be equal to other objects that differ from themselves.
    let (is_float_nan, unknown) = match na {
        Some(na) if na.is_float_nan() => (true, None),
        na => (false, na),
    };
    // Only `float64` scalars are Python floats.
    let nan_is_missing = num == TypeNum::Double && is_float_nan;
    let kernel = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        let mut text = String::new();
        let mut native = [0u128; 1];
        let native = native.as_mut_ptr() as *mut u8;
        for i in 0..n as isize {
            let mut src = src.wrapping_offset(i * ss);
            // SAFETY: as above, and no number is longer than 16 bytes.
            unsafe {
                if let Some(swap) = &swap {
                    swap.call(src, 0, native, 0, 1)?;
                    src = native;
                }
                let is_missing = match &unknown {
                    None => nan_is_missing && f64::read(src).is_nan(),
                    Some(na) => Scalar::read_number(num, src).is_some_and(|v| na.matches(&v)),
                };
                let element = if is_missing {
                    Element::new(None)
                } else {
                    if raises_invalid(num, src) {
                        fpe::raise(FpFlags::INVALID);
                    }
                    text.clear();
                    write_number(&mut text, num, src, legacy, TextKind::Str);
                    Element::new(Some(&text))
                };
                element.store(dst.wrapping_offset(i * ds));
            }
        }
        Ok(())
    });
    let may_raise = matches!(num, TypeNum::Half | TypeNum::Float | TypeNum::CFloat);
    Ok(if may_raise { kernel } else { kernel.no_fpe() })
}

/// Does NumPy raise a floating point error for this number? It compares `float16`s with the
/// limits of their notation, and converts `float32`s to `double`.
///
/// # Safety
/// `src` must be valid for a native number of type `num`.
unsafe fn raises_invalid(num: TypeNum, src: *const u8) -> bool {
    let signals = |v: f32| v.is_nan() && v.to_bits() & 0x40_0000 == 0;
    // SAFETY: guaranteed by the caller.
    unsafe {
        match num {
            TypeNum::Half => f16::read(src).is_nan(),
            TypeNum::Float => signals(f32::read(src)),
            TypeNum::CFloat => signals(f32::read(src)) || signals(f32::read(src.add(4))),
            _ => false,
        }
    }
}

/// Reads times in the byte order of `dtype`.
fn time_reader(dtype: &DType) -> impl Fn(*const u8) -> i64 + Send + Sync + 'static {
    let swapped = dtype.is_swapped();
    move |ptr| {
        // SAFETY: as above.
        let v = unsafe { i64::read(ptr) };
        if swapped { v.swap_bytes() } else { v }
    }
}

/// Not-a-time, which every kind of missing value stands for.
fn nat(to: &DType) -> Option<&'static str> {
    if to.vstring_params().na.is_some() { None } else { Some("NaT") }
}

fn from_datetime(from: &DType, to: &DType) -> CastLoop {
    let (meta, nat, read) = (from.datetime_meta(), nat(to), time_reader(from));
    let options =
        IsoOptions { unit: Some(meta.base), casting: Casting::Unsafe, ..IsoOptions::default() };
    // SAFETY: as above.
    each(move |src, dst| unsafe {
        let element = match read(src) {
            NAT => Element::new(nat),
            v => {
                let fields = DateTimeFields::from_value(v, meta)?;
                Element::new(Some(&make_iso_8601_datetime(&fields, &options)?))
            }
        };
        element.store(dst);
        Ok(())
    })
}

fn from_timedelta(from: &DType, to: &DType) -> CastLoop {
    let (nat, read) = (nat(to), time_reader(from));
    // SAFETY: as above.
    each(move |src, dst| unsafe {
        let element = match read(src) {
            NAT => Element::new(nat),
            v => Element::new(Some(&v.to_string())),
        };
        element.store(dst);
        Ok(())
    })
}

/// UTF-8 without the NULs at its end, from `bytes` or `void`.
fn from_bytes(size: usize, message: &'static str) -> CastLoop {
    // SAFETY: as above.
    each(move |src, dst| unsafe {
        let bytes = std::slice::from_raw_parts(src, size);
        let len = bytes.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
        let Ok(text) = std::str::from_utf8(&bytes[..len]) else { bail!(Type, "{message}") };
        Element::new(Some(text)).store(dst);
        Ok(())
    })
}

fn from_unicode(from: &DType) -> CastLoop {
    let (width, swapped) = (from.itemsize() / 4, from.is_swapped());
    each(move |src, dst| {
        let char = |i: usize| {
            // SAFETY: as above; `i` is less than the width.
            let c = unsafe { (src as *const u32).add(i).read_unaligned() };
            if swapped { c.swap_bytes() } else { c }
        };
        let mut len = width;
        while len > 0 && char(len - 1) == 0 {
            len -= 1;
        }
        let mut size = Some(0);
        for i in 0..len {
            size = size.zip(utf8::num_utf8_bytes_for_codepoint(char(i))).map(|(a, b)| a + b);
        }
        let Some(size) = size else { bail!(Type, "Invalid unicode code point found") };
        // SAFETY: as above. All characters are valid, and their encodings are text.
        unsafe {
            let element = Element::build(size, "unicode to string cast", |out| {
                if size == len {
                    for (i, byte) in out.iter_mut().enumerate() {
                        *byte = char(i) as u8;
                    }
                    return Ok(size);
                }
                let mut at = 0;
                for i in 0..len {
                    let mut code = [0; 4];
                    let n = utf8::ucs4_code_to_utf8_char(char(i), &mut code);
                    out[at..at + n].copy_from_slice(&code[..n]);
                    at += n;
                }
                Ok(at)
            })?;
            element.store(dst);
        }
        Ok(())
    })
}

// --------------------------------------------------------------------- //
// From StringDType
// --------------------------------------------------------------------- //

fn to_bool(from: &DType) -> CastLoop {
    let missing = Missing::of(from);
    let of_missing = if missing.is_missing { missing.is_nan } else { missing.text.is_empty() };
    // SAFETY: as above.
    each(move |src, dst| unsafe {
        bool::write(dst, get(src).map_or(of_missing, |text| !text.is_empty()));
        Ok(())
    })
}

/// Copy `text`, cut or filled up with zeros.
///
/// # Safety
/// `dst` must be writable for `size` bytes.
unsafe fn store_bytes(text: &str, dst: *mut u8, size: usize) {
    let len = text.len().min(size);
    // SAFETY: guaranteed by the caller.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), dst, len);
        std::ptr::write_bytes(dst.add(len), 0, size - len);
    }
}

fn to_bytes(from: &DType, to: &DType, place: Place) -> CastLoop {
    let (missing, size) = (Missing::of(from), to.itemsize());
    // SAFETY: as above.
    fallible_loop(from, to, place, None, move |src, dst| unsafe {
        let text = missing.text(src);
        if !text.is_ascii() {
            let at = text.bytes().position(|c| c >= 0x80).unwrap_or(0);
            let chars: Vec<u32> = text.chars().map(u32::from).collect();
            let reason = "ordinal not in range(128)";
            return Err(Error::unicode_encode("ascii", &chars, at, at + 1, reason));
        }
        store_bytes(text, dst, size);
        Ok(())
    })
    .no_fpe()
}

/// The bytes of the text, which may end in the middle of a character.
fn to_void(from: &DType, to: &DType) -> CastLoop {
    let (missing, size) = (Missing::of(from), to.itemsize());
    // SAFETY: as above.
    each(move |src, dst| unsafe {
        store_bytes(missing.text(src), dst, size);
        Ok(())
    })
}

fn to_unicode(from: &DType, to: &DType) -> CastLoop {
    let missing = Missing::of(from);
    let (width, swapped) = (to.itemsize() / 4, to.is_swapped());
    // SAFETY: as above; no more than `width` characters are written.
    each(move |src, dst| unsafe {
        let mut len = 0;
        for c in missing.text(src).chars().take(width) {
            let c = if swapped { u32::from(c).swap_bytes() } else { u32::from(c) };
            (dst as *mut u32).add(len).write_unaligned(c);
            len += 1;
        }
        std::ptr::write_bytes(dst.add(4 * len), 0, 4 * (width - len));
        Ok(())
    })
}

/// Swaps the elements that a kernel wrote for the native variant of `to`.
fn swap_back(to: &DType) -> Option<CastLoop> {
    to.is_swapped().then(|| swap_loop(to.itemsize(), swap_unit(to)))
}

fn to_datetime(from: &DType, to: &DType, place: Place) -> CastLoop {
    let (missing, meta) = (Missing::of(from), to.datetime_meta());
    // SAFETY: as above.
    fallible_loop(from, to, place, swap_back(to), move |src, dst| unsafe {
        let value = match missing.time(src) {
            None => NAT,
            Some(text) => {
                let parsed = parse_iso_8601_datetime(text.as_bytes(), None, Casting::Unsafe)?;
                parsed.fields.to_value(meta)?
            }
        };
        i64::write(dst, value);
        Ok(())
    })
    .no_fpe()
}

fn to_timedelta(from: &DType, to: &DType, place: Place) -> CastLoop {
    let missing = Missing::of(from);
    // SAFETY: as above.
    fallible_loop(from, to, place, swap_back(to), move |src, dst| unsafe {
        let value = match missing.time(src) {
            None => NAT,
            Some(text) => to_integer(text, false)? as i64,
        };
        i64::write(dst, value);
        Ok(())
    })
    .no_fpe()
}

type Chars = SmallVec<[u32; 64]>;

fn chars(text: &str) -> Chars {
    text.chars().map(u32::from).collect()
}

/// `int(text)`, which has to fit `long long` or `unsigned long long` (`stringbuf_to_int`).
/// Returns its bits.
fn to_integer(text: &str, unsigned: bool) -> Result<u64> {
    // Up to 18 plain digits, that is nearly all integers.
    let digits = text.strip_prefix('-').unwrap_or(text).as_bytes();
    if (1..=18).contains(&digits.len()) && digits.iter().all(u8::is_ascii_digit) {
        let v = digits.iter().fold(0i64, |v, d| 10 * v + (d - b'0') as i64);
        if digits.len() == text.len() {
            return Ok(v as u64);
        }
        if !unsigned {
            return Ok(-v as u64);
        }
    }
    let v = pytext::int_from_str(&chars(text), 10)?;
    if unsigned {
        if v.sign() == num_bigint::Sign::Minus {
            bail!(Overflow, "can't convert negative int to unsigned");
        }
        u64::try_from(&v).map_err(|_| Error::overflow("int too big to convert"))
    } else {
        i64::try_from(&v).map(|v| v as u64).map_err(|_| Error::overflow("int too big to convert"))
    }
}

/// `float(text)`
fn to_float(text: &str) -> Result<f64> {
    let chars = chars(text);
    let v = pytext::float_from_str(&chars)?;
    if v == 0.0 || v.is_infinite() {
        raise_flags(&chars);
    }
    Ok(v)
}

/// `complex(text)`
fn to_complex(text: &str) -> Result<c128> {
    let chars = chars(text);
    let v = pytext::complex_from_str(&chars)?;
    if [v.re, v.im].iter().any(|&x| x == 0.0 || x.is_infinite()) {
        raise_flags(&chars);
    }
    Ok(v)
}

/// `strtold`, which has to use up all of the text.
fn to_longdouble(text: &str) -> Result<f64> {
    // C sees the text up to the first NUL.
    let seen = text.split('\0').next().unwrap_or_default();
    let number = strtold(seen.as_bytes());
    if number.len == 0 || number.len != text.len() {
        let errno = match number.range_error {
            Some(_) => "Numerical result out of range",
            None => "Success",
        };
        bail!(Value, "invalid literal for long double: {seen} ({errno})");
    }
    if number.range_error.is_some() {
        // Also for numbers that are too small.
        warnings::warn(Category::Runtime, "overflow encountered in conversion from string")?;
    }
    Ok(number.value)
}

/// Numbers that can be read from text.
trait Parse: Number {
    /// `num` is the exact target, of which this is the memory type.
    fn parse(text: &str, num: TypeNum) -> Result<Self>;
}

macro_rules! parse_int {
    ($($t:ty, $wide:ty, $name:literal);*) => {$(
        impl Parse for $t {
            fn parse(text: &str, _: TypeNum) -> Result<$t> {
                let v = to_integer(text, <$wide>::MIN == 0)? as $wide;
                <$t>::try_from(v).map_err(|_| {
                    Error::overflow(format!("Integer {v} is out of bounds for {}", $name))
                })
            }
        }
    )*};
}
parse_int! {
    i8, i64, "byte"; u8, u64, "unsigned byte"; i16, i64, "short"; u16, u64, "unsigned short";
    i32, i64, "int"; u32, u64, "unsigned int"; i64, i64, "long"; u64, u64, "unsigned long"
}

/// NumPy reports each overflow on its own and finds the flag at the end once more.
fn overflow() -> Result<()> {
    fpe::raise(FpFlags::OVERFLOW);
    errstate::report("cast", FpFlags::OVERFLOW)
}

impl Parse for f64 {
    fn parse(text: &str, num: TypeNum) -> Result<f64> {
        if num == TypeNum::LongDouble { to_longdouble(text) } else { to_float(text) }
    }
}
impl Parse for f32 {
    fn parse(text: &str, _: TypeNum) -> Result<f32> {
        let v = to_float(text)?;
        let narrow = v as f32;
        if narrow.is_infinite() && !v.is_infinite() {
            overflow()?;
        }
        Ok(narrow)
    }
}
impl Parse for f16 {
    fn parse(text: &str, _: TypeNum) -> Result<f16> {
        let v = to_float(text)?;
        let narrow = half::from_f64(v);
        if half::to_f32(narrow).is_infinite() && !v.is_infinite() {
            overflow()?;
        }
        Ok(narrow)
    }
}
impl Parse for c128 {
    fn parse(text: &str, _: TypeNum) -> Result<c128> {
        to_complex(text)
    }
}
impl Parse for c64 {
    fn parse(text: &str, _: TypeNum) -> Result<c64> {
        let v = to_complex(text)?;
        let narrow = |v: f64| {
            let narrow = v as f32;
            if narrow.is_infinite() && !v.is_infinite() {
                fpe::raise(FpFlags::OVERFLOW);
            }
            narrow
        };
        Ok(Complex::new(narrow(v.re), narrow(v.im)))
    }
}
// Truth values have a loop of their own.
impl Parse for bool {
    fn parse(text: &str, _: TypeNum) -> Result<bool> {
        Ok(!text.is_empty())
    }
}

fn to_number(from: &DType, to: &DType, place: Place) -> CastLoop {
    let kernel = with_number_type!(to.num(), T => typed_loop::<T>(from, to, place), _ => {
        unreachable!("numeric dtypes")
    });
    // Only Python's parser and the conversion from its `float` raise flags.
    let num = to.num();
    let raises = (num.is_float() && num != TypeNum::LongDouble) || num.is_complex();
    if raises { kernel } else { kernel.no_fpe() }
}

fn typed_loop<T: Parse>(from: &DType, to: &DType, place: Place) -> CastLoop {
    let has_missing = from.vstring_params().na.is_some();
    let num = to.num();
    fallible_loop(from, to, place, swap_back(to), move |src, dst| {
        // SAFETY: as above.
        let element = unsafe { get(src) };
        let Some(text) = element.or((!has_missing).then_some("")) else {
            bail!(Value, "Arrays with missing data cannot be converted to a non-nullable type")
        };
        let value = T::parse(text, num)?;
        // SAFETY: as above.
        unsafe { T::write(dst, value) };
        Ok(())
    })
}
