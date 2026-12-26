//! `text % value` for the scalars of NumPy: `PyUnicode_Format` and `_PyBytes_FormatEx` of
//! CPython with a single argument that is no tuple, or with a tuple of scalars.
//!
//! This module finds out what a conversion makes of a scalar; the padding and the digits of
//! numbers come from [`percent_format_u32`].

use std::borrow::Cow;

use num_bigint::BigInt;
use num_traits::FromPrimitive;

use super::codec::escape;
use super::text::{Text, as_index, raw_bytes, type_name};
use super::time::{TimeItem, time_item};
use crate::array::NdArray;
use crate::error::{Error, Result};
use crate::object;
use crate::printing::{array_repr, array_str, scalar_repr, scalar_str};
use crate::pyint::PyInt;
use crate::pytext::{self, FormatArg, percent_format_u32};
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// `format % tuple(values)`. Arrays among the values are [`Scalar::Void`]s that have dimensions.
pub(crate) fn format_values(format: &[u32], values: &[Scalar]) -> Result<Vec<u32>> {
    Formatter::new(format, values, false, None).run()
}

/// `format % value`
pub(super) fn format(format: &Text, value: &Scalar) -> Result<Text> {
    let bytes = matches!(format, Text::Bytes(_));
    let is_mapping = match value {
        Scalar::Str(_) | Scalar::VString(_) => false,
        Scalar::Bytes(_) => !bytes,
        _ => true,
    };
    let (values, mapping) = (std::slice::from_ref(value), is_mapping.then_some(value));
    match format {
        Text::Str(s) => Formatter::new(s, values, false, mapping).run().map(Text::Str),
        Text::Bytes(b) => {
            // A character for every byte, so that both kinds share their code.
            let codes: Vec<u32> = b.iter().map(|&b| b as u32).collect();
            let result = Formatter::new(&codes, values, true, mapping).run()?;
            let mut bytes = Vec::new();
            reserve(&mut bytes, result.len())?;
            bytes.extend(result.into_iter().map(|c| c as u8));
            Ok(Text::Bytes(bytes))
        }
    }
}

struct Formatter<'a> {
    format: &'a [u32],
    at: usize,
    /// The format is a `bytes` object.
    bytes: bool,
    /// The arguments that are left.
    rest: &'a [Scalar],
    /// The current argument.
    value: Cow<'a, Scalar>,
    /// `value` came from a key and is not used yet.
    keyed: bool,
    /// The last character was not read as a part of a number. CPython forgets then that the
    /// bytes of a `bytes` object are not negative.
    signed: bool,
    /// Conversions may pick items: `%(name)s`. Python takes anything for a mapping that has
    /// the slot for `value[key]`, which all scalars of NumPy have.
    mapping: Option<&'a Scalar>,
}

impl<'a> Formatter<'a> {
    fn new(
        format: &'a [u32],
        rest: &'a [Scalar],
        bytes: bool,
        mapping: Option<&'a Scalar>,
    ) -> Self {
        let value = Cow::Owned(Scalar::Bool(false));
        Formatter { format, at: 0, bytes, rest, value, keyed: false, signed: true, mapping }
    }

    fn run(mut self) -> Result<Vec<u32>> {
        let percent = '%' as u32;
        let mut out = Vec::with_capacity(self.format.len());
        while let Some(&c) = self.format.get(self.at) {
            self.at += 1;
            if c != percent {
                out.push(c);
            } else if self.format.get(self.at) == Some(&percent) {
                self.at += 1;
                out.push(percent);
            } else {
                let start = self.at;
                let mut text = self.conversion(start)?;
                reserve(&mut out, text.len())?;
                out.append(&mut text);
            }
        }
        if !self.rest.is_empty() && self.mapping.is_none() {
            let kind = if self.bytes { "bytes" } else { "string" };
            bail!(Type, "not all arguments converted during {kind} formatting");
        }
        Ok(out)
    }

    fn next(&mut self) -> Result<u32> {
        let c = self.format.get(self.at).ok_or_else(|| err!(Value, "incomplete format"))?;
        self.at += 1;
        Ok(*c)
    }

    /// Go to the next argument.
    fn argument(&mut self) -> Result<()> {
        if std::mem::take(&mut self.keyed) {
            return Ok(());
        }
        let Some((value, rest)) = self.rest.split_first() else {
            bail!(Type, "not enough arguments for format string");
        };
        (self.value, self.rest) = (Cow::Borrowed(value), rest);
        Ok(())
    }

    /// Skip an asterisk or a number, which may have no digits, that starts with `c`. Returns
    /// the character after it.
    fn number(&mut self, mut c: u32, max: u64, message: &str) -> Result<u32> {
        if c == '*' as u32 {
            // Only Python's own integers are allowed.
            self.argument()?;
            bail!(Type, "* wants int");
        }
        let mut value = 0u64;
        while let Some(digit) = c.checked_sub('0' as u32).filter(|&digit| digit < 10) {
            self.signed = false;
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit as u64))
                .filter(|&v| v <= max)
                .ok_or_else(|| err!(Value, "{message}"))?;
            c = self.next()?;
        }
        Ok(c)
    }

    /// Make the item in parentheses the argument.
    fn key(&mut self) -> Result<()> {
        let Some(mapping) = self.mapping else {
            bail!(Type, "format requires a mapping");
        };
        let start = self.at;
        let mut depth = 1;
        while depth > 0 {
            let Some(&c) = self.format.get(self.at) else {
                bail!(Value, "incomplete format key");
            };
            self.at += 1;
            depth += (c == '(' as u32) as i32 - (c == ')' as u32) as i32;
        }
        let key = &self.format[start..self.at - 1];
        let item = match mapping {
            Scalar::Bytes(_) => {
                bail!(Type, "byte indices must be integers or slices, not str")
            }
            Scalar::Void(a) if a.dtype().has_fields() && !self.bytes => {
                let name: String = key
                    .iter()
                    .map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect();
                a.field_view(&name)?.to_scalar()?
            }
            Scalar::Void(_) => bail!(
                Index,
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and \
                 integer or boolean arrays are valid indices"
            ),
            _ => bail!(Index, "invalid index to scalar variable."),
        };
        self.value = Cow::Owned(item);
        self.keyed = true;
        self.rest = &[];
        Ok(())
    }

    /// The conversion whose `%` is before position `start`.
    fn conversion(&mut self, mut start: usize) -> Result<Vec<u32>> {
        let mut c = self.next()?;
        self.signed = true;
        if c == '(' as u32 {
            self.key()?;
            start = self.at;
            c = self.next()?;
        }
        while matches!(char::from_u32(c), Some('-' | '+' | ' ' | '#' | '0')) {
            c = self.next()?;
        }
        if c == '*' as u32 || (0x30..0x3a).contains(&c) {
            c = self.number(c, isize::MAX as u64, "width too big")?;
        }
        let mut end = self.at - 1;
        let end_of_width = end;
        if c == '.' as u32 {
            c = self.next()?;
            self.signed = true;
            let what = if self.bytes { "prec" } else { "precision" };
            c = self.number(c, i32::MAX as u64, &format!("{what} too big"))?;
            end = self.at - 1;
        }
        // C length modifiers mean nothing.
        if matches!(char::from_u32(c), Some('h' | 'l' | 'L')) {
            c = self.next()?;
            self.signed = true;
        }
        if c == 'c' as u32 {
            // Characters are not cut off at the precision, unlike the text they become here.
            end = end_of_width;
        }
        self.argument()?;
        let (argument, kind) = self.convert(c)?;
        let argument = match argument {
            Argument::Text(text) if start == end => return Ok(text),
            ref argument => argument,
        };
        let argument = match argument {
            Argument::Int(i) => FormatArg::Int(i.clone()),
            Argument::Float(v) => FormatArg::Float(*v),
            Argument::Text(s) => FormatArg::Str(s),
        };
        let mut spec = vec!['%' as u32];
        spec.extend_from_slice(&self.format[start..end]);
        spec.push(kind);
        percent_format_u32(&spec, &[argument])
    }

    /// What the conversion `c` writes, and the conversion for Python's own types that does it.
    fn convert(&self, c: u32) -> Result<(Argument, u32)> {
        let kind = u8::try_from(c).unwrap_or(0) as char;
        let text = 's' as u32;
        Ok(match kind {
            's' | 'b' if self.bytes => {
                let Some(raw) = raw_bytes(&self.value) else {
                    bail!(
                        Type,
                        "%b requires a bytes-like object, or an object that implements \
                         __bytes__, not '{}'",
                        type_name(&self.value)
                    );
                };
                (Argument::Text(raw.into_iter().map(u32::from).collect()), text)
            }
            's' => (Argument::Text(self.str()?), text),
            'r' | 'a' => {
                let mut repr = self.repr()?;
                if self.bytes || kind == 'a' {
                    repr = ascii(&repr);
                }
                (Argument::Text(repr), text)
            }
            'd' | 'i' | 'u' => (
                Argument::Int(self.truncated(if self.bytes && kind == 'i' {
                    'd'
                } else {
                    kind
                })?),
                c,
            ),
            'o' | 'x' | 'X' => match (as_index(&self.value), object_number(&self.value)) {
                (Some(i), _) | (None, Some(Argument::Int(i))) => (Argument::Int(i), c),
                _ if self.array().is_some() => {
                    bail!(Type, "%{kind} format: an integer is required, not numpy.ndarray")
                }
                _ => {
                    let name = type_name(&self.value);
                    bail!(Type, "%{kind} format: an integer is required, not {name}")
                }
            },
            'e' | 'E' | 'f' | 'F' | 'g' | 'G' => (Argument::Float(self.float()?), c),
            'c' => (Argument::Text(vec![self.character()?]), text),
            _ => {
                if self.bytes && self.signed && c >= 0x80 {
                    bail!(Overflow, "character argument not in range(0x110000)");
                }
                let printable = self.bytes || (31..=126).contains(&c);
                let shown = if printable { kind } else { '?' };
                bail!(
                    Value,
                    "unsupported format character '{shown}' ({c:#x}) at index {}",
                    self.at - 1
                )
            }
        })
    }

    /// The current argument if it is an array.
    fn array(&self) -> Option<&NdArray> {
        match &*self.value {
            Scalar::Void(a) if a.ndim() > 0 => Some(a),
            _ => None,
        }
    }

    fn str(&self) -> Result<Vec<u32>> {
        if let Some(a) = self.array() {
            return Ok(code_points(&array_str(a)?));
        }
        Ok(match &*self.value {
            Scalar::Str(s) => s.clone(),
            Scalar::VString(Some(s)) => code_points(s),
            Scalar::Bytes(b) => code_points(&pytext::repr_bytes(b)),
            value => code_points(&scalar_str(value)?),
        })
    }

    fn repr(&self) -> Result<Vec<u32>> {
        if let Some(a) = self.array() {
            return Ok(code_points(&array_repr(a)?));
        }
        Ok(match &*self.value {
            Scalar::VString(Some(s)) => code_points(&pytext::repr_str(&code_points(s))),
            value => code_points(&scalar_repr(value)?),
        })
    }

    /// `int(value)`
    fn truncated(&self, kind: char) -> Result<BigInt> {
        if self.array().is_some() {
            bail!(Type, "%{kind} format: a real number is required, not numpy.ndarray");
        }
        if let Some(i) = as_index(&self.value) {
            return Ok(i);
        }
        let from_object = match object_number(&self.value) {
            Some(Argument::Int(i)) => return Ok(i),
            Some(Argument::Float(v)) => Some(Scalar::F64(v)),
            _ => None,
        };
        let whole = |v: f64, what: &str| match BigInt::from_f64(v) {
            Some(i) => Ok(i),
            None if v.is_nan() => bail!(Value, "cannot convert {what} NaN to integer"),
            None => bail!(Overflow, "cannot convert {what} infinity to integer"),
        };
        match from_object.as_ref().unwrap_or(&self.value) {
            Scalar::Bool(v) => Ok((*v as u8).into()),
            Scalar::F16(v) => whole(v.to_f64(), "float"),
            Scalar::F32(v) => whole(*v as f64, "float"),
            Scalar::F64(v) => whole(*v, "float"),
            Scalar::LongDouble(v) => whole(*v, "longdouble"),
            Scalar::C64(v) => whole(real(v.re as f64)?, "float"),
            Scalar::C128(v) => whole(real(v.re)?, "float"),
            Scalar::CLongDouble(v) => whole(real(v.re)?, "longdouble"),
            Scalar::Void(a) if !a.dtype().has_fields() => {
                let raw = raw_bytes(&self.value).unwrap_or_default();
                let codes: Vec<u32> = raw.iter().map(|&b| b as u32).collect();
                pytext::parse_int(&codes, 10).ok_or_else(|| {
                    let shown = pytext::repr_bytes(&raw);
                    err!(Value, "invalid literal for int() with base 10: {shown}")
                })
            }
            value => match time_item(value) {
                Some(TimeItem::Int(i)) => Ok(i.into()),
                _ => bail!(
                    Type,
                    "%{kind} format: a real number is required, not {}",
                    type_name(value)
                ),
            },
        }
    }

    /// `float(value)`
    fn float(&self) -> Result<f64> {
        if self.array().is_some() {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars");
        }
        match object_number(&self.value) {
            Some(Argument::Float(v)) => return Ok(v),
            Some(Argument::Int(i)) => return PyInt::from(i).to_f64(),
            _ => {}
        }
        let error = match &*self.value {
            Scalar::Bool(v) => return Ok(*v as u8 as f64),
            Scalar::F16(v) => return Ok(v.to_f64()),
            Scalar::F32(v) => return Ok(*v as f64),
            Scalar::F64(v) | Scalar::LongDouble(v) => return Ok(*v),
            Scalar::C64(v) => return real(v.re as f64),
            Scalar::C128(v) | Scalar::CLongDouble(v) => return real(v.re),
            Scalar::Void(a) if !a.dtype().has_fields() => {
                match pytext::float_from_bytes(&raw_bytes(&self.value).unwrap_or_default()) {
                    Ok(v) => return Ok(v),
                    Err(error) => error,
                }
            }
            Scalar::Void(_) => no_float("tuple"),
            Scalar::DateTime(..) | Scalar::TimeDelta(..) => match time_item(&self.value) {
                Some(TimeItem::Int(v)) => return Ok(v as f64),
                Some(TimeItem::Object(name)) => no_float(name),
                None => no_float("NoneType"),
            },
            value => match as_index(&self.value) {
                Some(i) => {
                    // Rounds to even, as Python does.
                    let i = i64::try_from(&i).map(|i| i as f64);
                    return Ok(i.unwrap_or_else(|_| unsigned(value) as f64));
                }
                None => err!(Type, "must be real number, not {}", type_name(value)),
            },
        };
        if self.bytes {
            // This hides what the conversion of the scalar has to say.
            bail!(Type, "float argument required, not {}", type_name(&self.value));
        }
        Err(error)
    }

    fn character(&self) -> Result<u32> {
        let limit = if self.bytes { 0x100 } else { 0x110000 };
        match &*self.value {
            Scalar::Str(s) if s.len() == 1 && !self.bytes => return Ok(s[0]),
            Scalar::VString(Some(s)) if !self.bytes && s.chars().count() == 1 => {
                return Ok(s.chars().next().unwrap_or('\0') as u32);
            }
            Scalar::Bytes(b) if b.len() == 1 && self.bytes => return Ok(b[0] as u32),
            _ => {}
        }
        match as_index(&self.value) {
            Some(i) => match u32::try_from(&i) {
                Ok(c) if c < limit => Ok(c),
                _ if self.bytes => bail!(Overflow, "%c arg not in range(256)"),
                _ => bail!(Overflow, "%c arg not in range(0x110000)"),
            },
            None if self.bytes => {
                bail!(Type, "%c requires an integer in range(256) or a single byte")
            }
            None => bail!(Type, "%c requires int or char"),
        }
    }
}

/// Make room for text whose size the format controls.
fn reserve<T>(out: &mut Vec<T>, additional: usize) -> Result<()> {
    out.try_reserve(additional).map_err(|_| err!(Memory, ""))
}

enum Argument {
    Int(BigInt),
    Float(f64),
    Text(Vec<u32>),
}

/// The value of a Python `int`, `bool` or `float` in an object array.
fn object_number(value: &Scalar) -> Option<Argument> {
    let Scalar::Object(o) = value else { return None };
    let text = |o| object::runtime().repr(o).ok();
    match object::runtime().type_name(o).as_str() {
        "int" => pytext::parse_int(&code_points(&text(o)?), 10).map(Argument::Int),
        "bool" => Some(Argument::Int(((text(o)? == "True") as u8).into())),
        "float" => pytext::parse_float(&code_points(&text(o)?)).map(Argument::Float),
        _ => None,
    }
}

fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

fn no_float(name: &str) -> Error {
    err!(Type, "float() argument must be a string or a real number, not '{name}'")
}

/// The real part of a complex number that is made a real one.
fn real(re: f64) -> Result<f64> {
    warnings::warn(
        Category::Complex,
        "Casting complex values to real discards the imaginary part",
    )?;
    Ok(re)
}

fn unsigned(value: &Scalar) -> u64 {
    match value {
        Scalar::U64(v) | Scalar::ULongLong(v) => *v,
        _ => 0,
    }
}

/// `ascii(x)`, given `repr(x)`.
fn ascii(repr: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(repr.len());
    for &c in repr {
        match c {
            0..0x80 => out.push(c),
            _ => out.extend(code_points(&escape(c))),
        }
    }
    out
}
