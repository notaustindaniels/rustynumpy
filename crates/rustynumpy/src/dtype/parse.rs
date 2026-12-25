//! Parsing dtype strings such as `<f8`, `S10`, `float32` and `datetime64[ns]`.

use super::{ByteOrderChange, DType, DatetimeMeta, DatetimeUnit, TypeNum};
use crate::error::{Error, Result};
use std::str::FromStr;

impl FromStr for DType {
    type Err = Error;
    fn from_str(s: &str) -> Result<DType> {
        DType::parse(s)
    }
}

impl DType {
    /// Parses one type: a byte order prefix, then a type character with an
    /// optional size, or a type name.
    pub fn parse(text: &str) -> Result<DType> {
        let not_understood = || Error::type_(format!("data type '{text}' not understood"));
        if text.is_empty() {
            return Err(not_understood());
        }
        let (order, body) = match text.as_bytes()[0] {
            b'<' => (Some(ByteOrderChange::Little), &text[1..]),
            b'>' => (Some(ByteOrderChange::Big), &text[1..]),
            b'=' => (Some(ByteOrderChange::Native), &text[1..]),
            b'|' => (None, &text[1..]),
            _ => (None, text),
        };
        let dtype = parse_datetime(body)?
            .or_else(|| parse_code(body))
            .or_else(|| parse_name(body))
            .ok_or_else(not_understood)?;
        Ok(match order {
            Some(change) => dtype.new_byteorder(change),
            None => dtype,
        })
    }
}

fn parse_code(body: &str) -> Option<DType> {
    let (&code, digits) = body.as_bytes().split_first()?;
    if digits.is_empty() {
        return match code {
            b'c' => Some(DType::bytes(1)),
            b'T' => None,
            _ => TypeNum::from_char(code).map(DType::builtin),
        };
    }
    if !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let size: usize = body[1..].parse().ok()?;
    // With a size, the letter is a kind rather than a type character.
    let num = match (code, size) {
        (b'b', 1) => TypeNum::Bool,
        (b'i', n) => TypeNum::integer(n, true)?,
        (b'u', n) => TypeNum::integer(n, false)?,
        (b'f', 2) => TypeNum::Half,
        (b'f', 4) => TypeNum::Float,
        (b'f', 8) => TypeNum::Double,
        (b'c', 8) => TypeNum::CFloat,
        (b'c', 16) => TypeNum::CDouble,
        (b'O', 4 | 8) => TypeNum::Object,
        (b'M', 8) => TypeNum::Datetime,
        (b'm', 8) => TypeNum::Timedelta,
        (b'S', n) => return Some(DType::bytes(n)),
        (b'U', n) => return Some(DType::unicode(n)),
        (b'V', n) => return Some(DType::void(n)),
        _ => return None,
    };
    Some(DType::builtin(num))
}

fn parse_name(body: &str) -> Option<DType> {
    let num = match body {
        "bool" | "bool_" => TypeNum::Bool,
        "int8" | "byte" => TypeNum::INT8,
        "uint8" | "ubyte" => TypeNum::UINT8,
        "int16" | "short" => TypeNum::INT16,
        "uint16" | "ushort" => TypeNum::UINT16,
        "int32" => TypeNum::INT32,
        "intc" => TypeNum::Int,
        "uint32" => TypeNum::UINT32,
        "uintc" => TypeNum::UInt,
        "int64" => TypeNum::INT64,
        "uint64" => TypeNum::UINT64,
        "long" => TypeNum::Long,
        "ulong" => TypeNum::ULong,
        "longlong" => TypeNum::LongLong,
        "ulonglong" => TypeNum::ULongLong,
        "int" | "int_" | "intp" => TypeNum::INTP,
        "uint" | "uintp" => TypeNum::UINTP,
        "float16" | "half" => TypeNum::Half,
        "float32" | "single" => TypeNum::Float,
        "float64" | "float" | "double" => TypeNum::Double,
        "longdouble" => TypeNum::LongDouble,
        "complex64" | "csingle" => TypeNum::CFloat,
        "complex128" | "complex" | "cdouble" => TypeNum::CDouble,
        "clongdouble" => TypeNum::CLongDouble,
        "object" | "object_" => TypeNum::Object,
        "bytes" | "bytes_" => TypeNum::String,
        "str" | "str_" => TypeNum::Unicode,
        "void" => TypeNum::Void,
        "datetime64" => TypeNum::Datetime,
        "timedelta64" => TypeNum::Timedelta,
        _ => return None,
    };
    Some(DType::builtin(num))
}

/// `M8[ns]`, `timedelta64[25s]`.
fn parse_datetime(body: &str) -> Result<Option<DType>> {
    let Some((head, rest)) = body.split_once('[') else { return Ok(None) };
    let num = match head {
        "M8" | "datetime64" => TypeNum::Datetime,
        "m8" | "timedelta64" => TypeNum::Timedelta,
        _ => return Ok(None),
    };
    let invalid =
        || Error::type_(format!("Invalid datetime metadata string \"[{rest}\" at position 0"));
    let unit = rest.strip_suffix(']').ok_or_else(invalid)?;
    let split = unit.find(|c: char| !c.is_ascii_digit()).ok_or_else(invalid)?;
    let count: i32 = if split == 0 { 1 } else { unit[..split].parse().map_err(|_| invalid())? };
    let unit = DatetimeUnit::ALL
        .into_iter()
        .find(|u| u.name() == &unit[split..])
        .ok_or_else(invalid)?;
    Ok(Some(DType::builtin(num).with_datetime_meta(DatetimeMeta::new(unit, count))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_round_trip() {
        for s in ["<f8", ">i4", "|S10", "<U5", "|V3", "|b1", "|u1", "<c16", "|O", "<M8[ns]", "<m8[25s]"] {
            assert_eq!(DType::parse(s).unwrap().typestr(), s);
        }
        assert_eq!(DType::parse("float32").unwrap(), DType::builtin(TypeNum::Float));
        assert!(DType::parse("f3").is_err());
        assert!(DType::parse("").is_err());
    }
}
