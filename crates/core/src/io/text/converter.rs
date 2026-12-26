//! Functions that turn the text of a field into a value.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::FromPrimitive;

use super::convert::latin1;
use super::value::{Value, parse_as};
use crate::create::{IntoArray, Nested};
use crate::dtype::DType;
use crate::error::Result;
use crate::scalar::Scalar;
use crate::strings::unicode;
use crate::{bail, err, pytext};

/// The text of a field as a converter gets it.
#[derive(Clone, Copy, Debug)]
pub enum FieldText<'a> {
    /// Code points of a `str`.
    Str(&'a [u32]),
    /// With `encoding="bytes"`.
    Bytes(&'a [u8]),
}

impl<'a> FieldText<'a> {
    /// The text; bytes are Latin-1. Surrogates, which a Rust string cannot hold, become U+FFFD.
    pub fn to_text(self) -> String {
        let text = |c: u32| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER);
        match self {
            FieldText::Str(s) => s.iter().map(|&c| text(c)).collect(),
            FieldText::Bytes(s) => s.iter().map(|&c| char::from(c)).collect(),
        }
    }

    /// The code points of the text; bytes are Latin-1.
    pub fn code_points(self) -> Cow<'a, [u32]> {
        match self {
            FieldText::Str(s) => Cow::Borrowed(s),
            FieldText::Bytes(s) => Cow::Owned(s.iter().map(|&c| u32::from(c)).collect()),
        }
    }
}

type ConvertFn = dyn Fn(FieldText) -> Result<Nested> + Send + Sync;

/// A function from text to a value: one of the `converters` of [`loadtxt`](super::loadtxt) and
/// [`genfromtxt`](super::genfromtxt).
///
/// ```
/// use rustynumpy_core::Error;
/// use rustynumpy_core::io::text::Converter;
///
/// let percent = Converter::new(|s| {
///     s.trim_end_matches('%').parse::<f64>().map_err(|e| Error::value(e.to_string()))
/// });
/// ```
#[derive(Clone)]
pub struct Converter(Function);

#[derive(Clone)]
enum Function {
    Builtin(Builtin),
    User(Arc<ConvertFn>),
}

/// The functions that NumPy uses itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Builtin {
    /// `str2bool`
    Bool,
    /// `int`
    Int,
    /// `float`
    Float,
    /// `complex`
    Complex,
    /// `np.longdouble`
    LongDouble,
    /// `asunicode`
    Str,
    /// `asbytes`
    Bytes,
    /// `np.int64`
    Int64,
    /// `np.uint64`
    UInt64,
    /// `lambda x: int(float(x))`
    IntOfFloat,
}

impl From<Builtin> for Converter {
    fn from(function: Builtin) -> Converter {
        Converter(Function::Builtin(function))
    }
}

impl Converter {
    /// Python's `int`.
    pub const INT: Converter = Converter(Function::Builtin(Builtin::Int));
    /// Python's `float`.
    pub const FLOAT: Converter = Converter(Function::Builtin(Builtin::Float));
    /// Python's `complex`.
    pub const COMPLEX: Converter = Converter(Function::Builtin(Builtin::Complex));
    /// The text itself as `str`; bytes are Latin-1.
    pub const STR: Converter = Converter(Function::Builtin(Builtin::Str));
    /// The text as Latin-1 encoded `bytes`: what `genfromtxt` does for the converter `bytes`.
    pub const BYTES: Converter = Converter(Function::Builtin(Builtin::Bytes));

    /// For functions that need no more than the text. A `ValueError` is what `genfromtxt` expects
    /// for text that is no value.
    pub fn new<T: IntoArray>(f: impl Fn(&str) -> Result<T> + Send + Sync + 'static) -> Converter {
        Converter::from_field(move |text| f(&text.to_text()).map(T::into_nested))
    }

    /// For functions that tell `str` from `bytes` or accept surrogates.
    pub fn from_field(
        f: impl Fn(FieldText) -> Result<Nested> + Send + Sync + 'static,
    ) -> Converter {
        Converter(Function::User(Arc::new(f)))
    }

    /// `converter(text)`
    pub fn call(&self, text: FieldText) -> Result<Nested> {
        match &self.0 {
            Function::Builtin(f) => Ok(f.call(text)?.into()),
            Function::User(f) => f(text),
        }
    }

    #[inline]
    pub(super) fn call_value(&self, text: FieldText) -> Result<Value> {
        match &self.0 {
            Function::Builtin(f) => f.call(text),
            Function::User(f) => Ok(f(text)?.into()),
        }
    }

    pub(super) fn is_builtin(&self, function: Builtin) -> bool {
        matches!(self.0, Function::Builtin(f) if f == function)
    }

    /// The same converter for text that it gets as Latin-1 encoded `bytes`.
    pub(super) fn with_bytes(self) -> Converter {
        Converter::from_field(move |text| match text {
            FieldText::Str(s) => self.call(FieldText::Bytes(&latin1(s)?)),
            bytes => self.call(bytes),
        })
    }
}

impl fmt::Debug for Converter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Function::Builtin(b) => write!(f, "Converter({b:?})"),
            Function::User(u) => write!(f, "Converter({:p})", Arc::as_ptr(u)),
        }
    }
}

/// A decimal number that surely fits an `i64`, without anything around it.
fn simple_int(text: &[u32]) -> Option<i64> {
    let (negative, digits) = match text {
        [0x2d, digits @ ..] => (true, digits),
        digits => (false, digits),
    };
    if digits.is_empty() || digits.len() > 18 {
        return None;
    }
    let mut value = 0;
    for &c in digits {
        let digit = c.wrapping_sub('0' as u32);
        if digit > 9 {
            return None;
        }
        value = value * 10 + i64::from(digit);
    }
    Some(if negative { -value } else { value })
}

fn parse_float(text: FieldText) -> Result<f64> {
    match text {
        FieldText::Str(s) => pytext::float_from_str(s),
        FieldText::Bytes(s) => pytext::float_from_bytes(s),
    }
}

impl Builtin {
    fn call(self, text: FieldText) -> Result<Value> {
        Ok(match (self, text) {
            (Builtin::Bool, FieldText::Str(s)) => {
                // No longer text has one of these as its upper case.
                let upper = if s.len() <= 5 { unicode::upper(s) } else { Vec::new() };
                let is = |word: &str| upper.iter().copied().eq(word.chars().map(u32::from));
                match (is("TRUE"), is("FALSE")) {
                    (true, _) => Value::Bool(true),
                    (_, true) => Value::Bool(false),
                    _ => bail!(Value, "Invalid boolean"),
                }
            }
            // `bytes` never equal a `str`.
            (Builtin::Bool, FieldText::Bytes(_)) => bail!(Value, "Invalid boolean"),
            (Builtin::Int, FieldText::Str(s)) => Value::Int(match simple_int(s) {
                Some(v) => v.into(),
                None => pytext::int_from_str(s, 10)?.into(),
            }),
            (Builtin::Int, FieldText::Bytes(s)) => {
                let is_ascii = s.is_ascii();
                let value = pytext::parse_int(&text.code_points(), 10).filter(|_| is_ascii);
                Value::Int(value.map(Into::into).ok_or_else(|| {
                    let text = pytext::repr_bytes(s);
                    err!(Value, "invalid literal for int() with base 10: {text}")
                })?)
            }
            (Builtin::Float, text) => Value::Float(parse_float(text)?),
            (Builtin::Complex, FieldText::Str(s)) => Value::Complex(pytext::complex_from_str(s)?),
            (Builtin::Complex, FieldText::Bytes(_)) => {
                bail!(Type, "complex() first argument must be a string or a number, not 'bytes'")
            }
            (Builtin::LongDouble, text) => {
                match parse_as(&text.code_points(), DType::LONGDOUBLE)? {
                    Scalar::LongDouble(v) => Value::LongDouble(v),
                    _ => bail!(System, "not a long double"),
                }
            }
            (Builtin::Str, FieldText::Str(s)) => Value::Str(s.to_vec()),
            (Builtin::Str, FieldText::Bytes(s)) => Value::Str(text_of(s)),
            (Builtin::Bytes, FieldText::Str(s)) => Value::Bytes(latin1(s)?.into_vec()),
            (Builtin::Bytes, FieldText::Bytes(s)) => Value::Bytes(s.to_vec()),
            (Builtin::Int64, text) => {
                let codes = text.code_points();
                Value::Int64(match simple_int(&codes) {
                    Some(v) => v,
                    None => match parse_as(&codes, DType::I64)? {
                        Scalar::I64(v) => v,
                        _ => bail!(System, "not an int64"),
                    },
                })
            }
            (Builtin::UInt64, text) => {
                let codes = text.code_points();
                let simple = simple_int(&codes).and_then(|v| u64::try_from(v).ok());
                Value::UInt64(match simple {
                    Some(v) => v,
                    None => match parse_as(&codes, DType::U64)? {
                        Scalar::U64(v) => v,
                        _ => bail!(System, "not a uint64"),
                    },
                })
            }
            (Builtin::IntOfFloat, text) => {
                let v = parse_float(text)?;
                Value::Int(match BigInt::from_f64(v) {
                    Some(v) => v.into(),
                    None if v.is_nan() => bail!(Value, "cannot convert float NaN to integer"),
                    None => bail!(Overflow, "cannot convert float infinity to integer"),
                })
            }
        })
    }
}

fn text_of(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().map(|&c| u32::from(c)).collect()
}
