//! Fields of text to elements of arrays (`conversions.c`, `str_to_int.c`, `field_types.c`).

use smallvec::SmallVec;

use super::converter::{Converter, FieldText};
use super::tokenize::{ParserConfig, is_space};
use super::value::from_none;
use crate::args::{Dims, Strides};
use crate::array::NdArray;
use crate::create::{Nested, assign_element};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::pytext::string_to_double;
use crate::scalar::Scalar;
use crate::{bail, err};

/// One column of the result.
#[derive(Clone, Debug)]
pub(super) struct FieldType {
    pub dtype: DType,
    /// Where it is in an element with fields.
    pub offset: usize,
    kind: Kind,
    itemsize: usize,
    is_swapped: bool,
}

/// How to convert text (`set_from_ucs4_function`).
#[derive(Clone, Copy, Debug)]
enum Kind {
    Bool,
    Int {
        min: i64,
        max: i64,
    },
    UInt {
        max: u64,
    },
    F32,
    F64,
    C64,
    C128,
    Bytes,
    Str,
    /// As `np.array(text, dtype)` does it.
    Generic,
}

impl Kind {
    fn new(dtype: &DType) -> Kind {
        let bits = 8 * dtype.itemsize() as u32;
        match dtype.num() {
            TypeNum::Bool => Kind::Bool,
            n if n.is_unsigned() => Kind::UInt { max: u64::MAX >> (64 - bits) },
            n if n.is_integer() => {
                Kind::Int { min: i64::MIN >> (64 - bits), max: i64::MAX >> (64 - bits) }
            }
            TypeNum::Float => Kind::F32,
            TypeNum::Double => Kind::F64,
            TypeNum::CFloat => Kind::C64,
            TypeNum::CDouble => Kind::C128,
            TypeNum::String => Kind::Bytes,
            TypeNum::Unicode => Kind::Str,
            _ => Kind::Generic,
        }
    }
}

/// `field_types_create`: the elements of all fields and subarrays in order.
pub(super) fn field_types(dtype: &DType) -> Result<Vec<FieldType>> {
    if dtype.subarray_parts().is_some() {
        bail!(
            Type,
            "file reader does not support subarray dtypes.  You can put the dtype into a \
             structured one using `np.dtype(('name', dtype))` to avoid this limitation."
        );
    }
    let mut out = Vec::new();
    add_field_types(dtype, 0, &mut out)?;
    Ok(out)
}

fn add_field_types(dtype: &DType, offset: usize, out: &mut Vec<FieldType>) -> Result<()> {
    if let Some((base, shape)) = dtype.subarray_parts() {
        for i in 0..shape.iter().product() {
            add_field_types(base, offset + i * base.itemsize(), out)?;
        }
    } else if let Some(fields) = dtype.fields() {
        for field in fields {
            add_field_types(&field.dtype, offset + field.offset, out)?;
        }
    } else {
        out.try_reserve(1).map_err(|_| err!(Memory, ""))?;
        out.push(FieldType {
            dtype: dtype.clone(),
            offset,
            kind: Kind::new(dtype),
            itemsize: dtype.itemsize(),
            is_swapped: dtype.is_swapped(),
        });
    }
    Ok(())
}

/// Why a field could not be converted; without an error of its own the text is just no number.
pub(super) type Failure = Option<Error>;

impl FieldType {
    /// Convert `text` and store it at byte `at` of `array`, which holds an element of the dtype
    /// there.
    ///
    /// # Safety
    /// `at` must be the position of an element of this dtype in the contiguous and writeable
    /// array.
    #[inline]
    pub unsafe fn set(
        &self,
        array: &NdArray,
        at: usize,
        text: &[u32],
        config: &ParserConfig,
    ) -> Result<(), Failure> {
        let size = self.itemsize;
        debug_assert!(at + size <= array.nbytes());
        // SAFETY: the element is in the array, and nobody else has a reference to its memory:
        // the array is new, and views of it do not outlive the calls that make them.
        let out = unsafe { std::slice::from_raw_parts_mut(array.data_ptr().add(at), size) };
        let swapped = self.is_swapped;
        macro_rules! store {
            ($v:expr) => {
                store!($v, out)
            };
            ($v:expr, $out:expr) => {{
                let mut bytes = $v.to_ne_bytes();
                if swapped {
                    bytes.reverse();
                }
                $out.copy_from_slice(&bytes);
            }};
        }
        match self.kind {
            Kind::Bool => out[0] = (parse_int(text, i64::MIN, i64::MAX).ok_or(None)? != 0) as u8,
            Kind::Int { min, max } => {
                let v = parse_int(text, min, max).ok_or(None)?;
                match size {
                    1 => store!(v as i8),
                    2 => store!(v as i16),
                    4 => store!(v as i32),
                    _ => store!(v),
                }
            }
            Kind::UInt { max } => {
                let v = parse_uint(text, max).ok_or(None)?;
                match size {
                    1 => store!(v as u8),
                    2 => store!(v as u16),
                    4 => store!(v as u32),
                    _ => store!(v),
                }
            }
            Kind::F32 => store!(parse_float(text)? as f32),
            Kind::F64 => store!(parse_float(text)?),
            Kind::C64 => {
                let (re, im) = parse_complex(text, config.imaginary_unit)?;
                store!((re as f32), out[..4]);
                store!((im as f32), out[4..]);
            }
            Kind::C128 => {
                let (re, im) = parse_complex(text, config.imaginary_unit)?;
                store!(re, out[..8]);
                store!(im, out[8..]);
            }
            Kind::Bytes => {
                let text = &text[..text.len().min(size)];
                for (out, &c) in out.iter_mut().zip(text) {
                    *out = u8::try_from(c).map_err(|_| None)?;
                }
                out[text.len()..].fill(0);
            }
            Kind::Str => {
                let chars = text.iter().copied().chain(std::iter::repeat(0));
                for (out, c) in out.as_chunks_mut::<4>().0.iter_mut().zip(chars) {
                    store!(c, out);
                }
            }
            Kind::Generic => {
                let value = if self.dtype.num() == TypeNum::CLongDouble {
                    // Unlike a scalar, this sees null characters at the end.
                    Converter::COMPLEX.call(FieldText::Str(text))?
                } else {
                    field_value(text, config.c_byte_converters)?
                };
                // SAFETY: passed on.
                unsafe { self.set_value(array, at, &value) }?;
            }
        }
        Ok(())
    }

    /// Store what a converter makes of `text`.
    ///
    /// # Safety
    /// As for [`FieldType::set`].
    pub unsafe fn set_converted(
        &self,
        array: &NdArray,
        at: usize,
        text: &[u32],
        config: &ParserConfig,
        converter: &Converter,
    ) -> Result<(), Failure> {
        let value = convert(text, config, converter)?;
        // SAFETY: passed on.
        unsafe { self.set_value(array, at, &value) }
    }

    /// `PyArray_Pack`
    ///
    /// # Safety
    /// As for [`FieldType::set`].
    unsafe fn set_value(&self, array: &NdArray, at: usize, value: &Nested) -> Result<(), Failure> {
        let from_none = from_none(value, &self.dtype)?;
        // SAFETY: an element of this dtype is there.
        let element = unsafe {
            array.view_raw(
                array.data_ptr().add(at),
                self.dtype.clone(),
                Dims::new(),
                Strides::new(),
            )
        };
        Ok(assign_element(&element, from_none.as_ref().unwrap_or(value))?)
    }
}

/// The text as a value for `np.array`: a `str`, or Latin-1 encoded `bytes`.
pub(super) fn field_value(text: &[u32], as_bytes: bool) -> Result<Nested> {
    let value =
        if as_bytes { Scalar::Bytes(latin1(text)?.into_vec()) } else { Scalar::Str(text.to_vec()) };
    Ok(Nested::Values(NdArray::from_scalar(&value)))
}

/// `converter(text)`
pub(super) fn convert(
    text: &[u32],
    config: &ParserConfig,
    converter: &Converter,
) -> Result<Nested> {
    if config.byte_converters {
        converter.call(FieldText::Bytes(&latin1(text)?))
    } else {
        converter.call(FieldText::Str(text))
    }
}

/// `text.encode("latin1")`
pub(super) fn latin1(text: &[u32]) -> Result<SmallVec<[u8; 32]>> {
    let bad = |&c: &u32| c > 0xff;
    if let Some(start) = text.iter().position(bad) {
        let len = text[start..].iter().take_while(|c| bad(c)).count();
        let reason = "ordinal not in range(256)";
        return Err(Error::unicode_encode("latin-1", text, start, start + len, reason));
    }
    Ok(text.iter().map(|&c| c as u8).collect())
}

#[inline]
fn skip_space(text: &[u32]) -> &[u32] {
    if text.first().is_none_or(|&c| c > ' ' as u32 && c < 0x7f) {
        return text;
    }
    let n = text.iter().take_while(|&&c| is_space(c)).count();
    &text[n..]
}

/// Digits, followed by nothing but white space, of a number up to `max`.
fn parse_digits(text: &[u32], max: u64) -> Option<u64> {
    let mut number = 0u64;
    let mut count = 0;
    for &c in text {
        let digit = c.wrapping_sub('0' as u32);
        if digit > 9 {
            break;
        }
        // Up to 19 digits always fit.
        number = if count < 19 {
            number * 10 + digit as u64
        } else {
            number.checked_mul(10)?.checked_add(digit as u64)?
        };
        count += 1;
    }
    (count > 0 && number <= max && skip_space(&text[count..]).is_empty()).then_some(number)
}

/// `str_to_int64`
fn parse_int(text: &[u32], min: i64, max: i64) -> Option<i64> {
    let text = skip_space(text);
    match text.first().copied().and_then(char::from_u32) {
        Some('-') => {
            parse_digits(&text[1..], min.unsigned_abs()).map(|v| (v as i64).wrapping_neg())
        }
        Some('+') => parse_digits(&text[1..], max as u64).map(|v| v as i64),
        _ => parse_digits(text, max as u64).map(|v| v as i64),
    }
}

/// `str_to_uint64`
fn parse_uint(text: &[u32], max: u64) -> Option<u64> {
    let text = skip_space(text);
    parse_digits(text.strip_prefix(&['+' as u32]).unwrap_or(text), max)
}

/// `double_from_ucs4`: a number at the start of `text`, directly, and what follows it.
fn float_prefix(text: &[u32]) -> Result<(f64, &[u32]), Failure> {
    if text.is_empty() {
        return Err(None);
    }
    let mut short = [0u8; 32];
    let long: Vec<u8>;
    let ascii = if text.len() <= short.len() && text.iter().fold(0, |all, c| all | c) < 0x80 {
        for (out, &c) in short.iter_mut().zip(text) {
            *out = c as u8;
        }
        &short[..text.len()]
    } else {
        long = text.iter().map_while(|&c| u8::try_from(c).ok().filter(u8::is_ascii)).collect();
        &long
    };
    match string_to_double(ascii) {
        Some((value, len)) => Ok((value, &text[len..])),
        None => {
            // `%.200s`
            let shown = ascii.iter().take(200).take_while(|&&c| c != 0);
            let shown: String = shown.map(|&c| char::from(c)).collect();
            Err(Some(err!(Value, "could not convert string to float: '{shown}'")))
        }
    }
}

/// `npy_to_double`
fn parse_float(text: &[u32]) -> Result<f64, Failure> {
    let (value, rest) = float_prefix(skip_space(text))?;
    if skip_space(rest).is_empty() { Ok(value) } else { Err(None) }
}

/// `to_complex_int`
fn parse_complex(text: &[u32], unit: Option<char>) -> Result<(f64, f64), Failure> {
    let is = |c: u32, wanted: char| c == wanted as u32;
    let is_unit = |c: u32| unit.is_some_and(|unit| is(c, unit));
    let mut text = skip_space(text);
    let in_parens = text.first().is_some_and(|&c| is(c, '('));
    if in_parens {
        text = skip_space(&text[1..]);
    }
    let (first, rest) = float_prefix(text)?;
    let (value, mut rest) = match rest.split_first() {
        None if in_parens => return Err(None),
        None => return Ok((first, 0.0)),
        Some((&c, after)) if is_unit(c) => ((0.0, first), after),
        Some((&c, after)) if is(c, '+') || is(c, '-') => {
            // Both `1+-2j` and `1++2j` are numbers.
            let (imag, rest) = float_prefix(if is(c, '+') { after } else { rest })?;
            match rest.split_first() {
                Some((&c, after)) if is_unit(c) => ((first, imag), after),
                _ => return Err(None),
            }
        }
        _ => ((first, 0.0), rest),
    };
    if in_parens {
        rest = match skip_space(rest).split_first() {
            Some((&c, after)) if is(c, ')') => after,
            _ => return Err(None),
        };
    }
    if skip_space(rest).is_empty() { Ok(value) } else { Err(None) }
}
