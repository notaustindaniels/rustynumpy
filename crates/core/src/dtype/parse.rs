//! Dtypes from text: type strings, comma strings and scalar type names
//! (`_convert_from_str` in `descriptor.c`, `_commastring` in `_core/_internal.py`,
//! `sctypeDict` of `_core/_type_aliases.py`).

use super::names::repr_str;
use super::{ByteOrder, DType, ExtFlags, StructBuilder, TupleArg, TypeArg, TypeNum};
use crate::datetime::calendar::parse_datetime_typestr;
use crate::datetime::calendar::text::strtol;
use crate::error::{Error, Result};
use crate::pyint::PyInt;
use crate::strings::unicode::is_space;
use crate::warnings::{Category, warn};
use crate::{bail, err};

/// Everything that names a dtype: a [`DType`], a [`TypeNum`] or text such as
/// `"f8"`, `">i4, S3"` or `"datetime64[ns]"`.
pub trait IntoDType {
    fn into_dtype(self) -> Result<DType>;
}
impl IntoDType for DType {
    fn into_dtype(self) -> Result<DType> {
        Ok(self)
    }
}
impl IntoDType for &DType {
    fn into_dtype(self) -> Result<DType> {
        Ok(self.clone())
    }
}
impl IntoDType for TypeNum {
    fn into_dtype(self) -> Result<DType> {
        Ok(DType::builtin(self))
    }
}
impl IntoDType for &str {
    fn into_dtype(self) -> Result<DType> {
        self.parse()
    }
}

/// `np.dtype(text)`
impl std::str::FromStr for DType {
    type Err = Error;
    fn from_str(text: &str) -> Result<DType> {
        DType::from_text(text, false)
    }
}

/// Like `np.dtype(text)`, but strings that leave out a parameter (`"S"`, `"U"`, `"V"`,
/// `"M8"`, `"timedelta64"`) name a class only. Functions with a `dtype=` argument fill in
/// what is missing.
pub fn parse_type_string(text: &str) -> Result<TypeArg> {
    Ok(text.parse::<DType>()?.to_type_arg())
}

fn not_understood(text: &str) -> Error {
    err!(Type, "data type {} not understood", repr_str(text))
}

impl DType {
    /// `np.dtype(text, align=align)`: `align` matters for comma strings.
    pub fn from_text(text: &str, align: bool) -> Result<DType> {
        if text.is_empty() {
            return Err(not_understood(text));
        }
        if is_comma_string(text.as_bytes()) {
            return from_comma_string(text, align);
        }
        let (swapped, typ) = match text.as_bytes()[0] {
            b'>' => (cfg!(target_endian = "little"), &text[1..]),
            b'<' => (cfg!(target_endian = "big"), &text[1..]),
            b'=' | b'|' => (false, &text[1..]),
            _ => (false, text),
        };
        if typ.is_empty() {
            return Err(not_understood(text));
        }
        let is_datetime = ["M8", "m8", "datetime64", "timedelta64"];
        let dtype = if is_datetime.iter().any(|p| typ.starts_with(p)) {
            parse_datetime_typestr(typ.as_bytes())?
        } else if let Some(dtype) = parse_type_code(typ).ok_or_else(|| not_understood(text))? {
            dtype
        } else {
            // Names are looked up with their byte order, so `<float64` does not exist.
            // The second comparison is one of C strings.
            return from_name(text).ok_or_else(|| match typ.split('\0').next().unwrap_or(typ) {
                "int0" | "uint0" | "void0" | "object0" | "str0" | "bytes0" | "bool8" => err!(
                    Type,
                    "Alias {} was removed in NumPy 2.0. Use a name without a digit at the end.",
                    repr_str(text)
                ),
                _ => not_understood(text),
            });
        };
        Ok(if swapped { dtype.with_byteorder(ByteOrder::Swapped) } else { dtype })
    }
}

/// A single character, or a kind and a size. `Some(None)` means that the text may be a name,
/// `None` that it cannot be anything.
fn parse_type_code(typ: &str) -> Option<Option<DType>> {
    let bytes = typ.as_bytes();
    if let [c] = bytes {
        return Some(match c {
            b'c' => Some(DType::bytes(1).with_ext(|e| {
                e.flags = ExtFlags { char_code: true, ..e.flags };
            })),
            // Quirk of NumPy: control characters are type numbers.
            0..=23 => TypeNum::from_num(i32::from(*c)).map(DType::builtin),
            _ => TypeNum::from_char(*c as char).map(DType::builtin),
        });
    }
    // Not needed for ASCII only: the first character may be longer than a byte.
    let (size, end) = strtol(bytes, 1);
    let size = usize::try_from(size).ok().filter(|&n| n <= i32::MAX as usize)?;
    // For C the text ends at the first null byte.
    let c_len = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
    if end != c_len {
        return Some(None);
    }
    if end != bytes.len() {
        return None;
    }
    use TypeNum::*;
    let num = match (bytes[0], size) {
        (b'S', n) => return Some(Some(DType::bytes(n))),
        (b'U', n) if n > i32::MAX as usize / 4 => return None,
        (b'U', n) => return Some(Some(DType::str_(n))),
        (b'V', n) => return Some(Some(DType::void(n))),
        (b'b', 1) => Bool,
        (b'i', 1) => Byte,
        (b'i', 2) => Short,
        (b'i', 4) => Int,
        (b'i', 8) => Long,
        (b'u', 1) => UByte,
        (b'u', 2) => UShort,
        (b'u', 4) => UInt,
        (b'u', 8) => ULong,
        (b'f', 2) => Half,
        (b'f', 4) => Float,
        (b'f', 8) => Double,
        (b'c', 8) => CFloat,
        (b'c', 16) => CDouble,
        // Eight is the size of a pointer; NumPy lets the four of 32 bit machines pass, too.
        (b'O', 4 | 8) => Object,
        // Spellings such as `M 8`, which do not look like datetimes at first.
        (b'M', 8) => DateTime,
        (b'm', 8) => TimeDelta,
        _ => return Some(None),
    };
    Some(Some(DType::builtin(num)))
}

/// `sctypeDict`: scalar type names, C names and Python type names. (`float128` and the like
/// are missing because `longdouble` has 64 bits here.)
fn from_name(name: &str) -> Option<DType> {
    use TypeNum::*;
    Some(DType::builtin(match name {
        "bool" | "bool_" => Bool,
        "int8" | "byte" => Byte,
        "uint8" | "ubyte" => UByte,
        "int16" | "short" => Short,
        "uint16" | "ushort" => UShort,
        "int32" | "intc" => Int,
        "uint32" | "uintc" => UInt,
        "int64" | "long" | "int" | "int_" | "intp" => Long,
        "uint64" | "ulong" | "uint" | "uintp" => ULong,
        "longlong" => LongLong,
        "ulonglong" => ULongLong,
        "float16" | "half" => Half,
        "float32" | "single" => Float,
        "float64" | "double" | "float" => Double,
        "longdouble" => LongDouble,
        "complex64" | "csingle" => CFloat,
        "complex128" | "cdouble" | "complex" => CDouble,
        "clongdouble" => CLongDouble,
        "object" | "object_" => Object,
        "bytes" | "bytes_" => String,
        "str" | "str_" | "unicode" => Unicode,
        "void" => Void,
        "datetime64" => DateTime,
        "timedelta64" => TimeDelta,
        _ => return None,
    }))
}

// --- comma strings --------------------------------------------------------------

const fn is_order(c: u8) -> bool {
    matches!(c, b'>' | b'<' | b'|' | b'=')
}

/// Does the text start with a repeat count or shape, or is there a comma outside of brackets
/// (`_check_for_commastring`)?
fn is_comma_string(text: &[u8]) -> bool {
    match text {
        [b'0'..=b'9', ..] | [b'(', b')', ..] | [b'>' | b'<' | b'|' | b'=', b'0'..=b'9', ..] => {
            return true;
        }
        [o, b'(', b')', _, ..] if is_order(*o) => return true,
        _ => {}
    }
    let mut depth = 0i64;
    for c in text {
        match c {
            b',' if depth == 0 => return true,
            b'[' => depth += 1,
            b']' => depth -= 1,
            _ => {}
        }
    }
    false
}

/// Repeat count in front of a type.
enum Repeats {
    Int(PyInt),
    Tuple(Vec<PyInt>),
}

/// `_convert_from_commastring`: the items become fields `f0`, `f1`, ...; a single item
/// without a comma stands for itself.
fn from_comma_string(text: &str, align: bool) -> Result<DType> {
    let (items, is_list) = split_comma_string(text)?;
    let convert = |(typ, repeats): &(String, Option<Repeats>)| -> Result<DType> {
        let dtype = DType::from_text(typ, align)?;
        match repeats {
            None => Ok(dtype),
            Some(Repeats::Int(n)) => DType::from_tuple(dtype, TupleArg::Int(n)),
            Some(Repeats::Tuple(dims)) => DType::from_tuple(dtype, TupleArg::Ints(dims)),
        }
    };
    if !is_list {
        return convert(&items[0]);
    }
    let mut items = &items[..];
    if let [rest @ .., (typ, None)] = items
        && typ.is_empty()
    {
        items = rest;
    }
    if items.is_empty() {
        bail!(Value, "Expected at least one field name");
    }
    let mut b = StructBuilder::new(align);
    for (i, item) in items.iter().enumerate() {
        // Unlike a list of fields this may contain a StringDType.
        b.push_at(&format!("f{i}"), None, convert(item)?, None)?;
    }
    b.finish()
}

/// `_internal._commastring`: types with their repeat counts, and whether there was a comma.
fn split_comma_string(text: &str) -> Result<(Vec<(String, Option<Repeats>)>, bool)> {
    let mut rest = text;
    let mut items = Vec::new();
    let mut is_list = false;
    while !rest.is_empty() {
        let order1 = take_order(&mut rest);
        let repeats = take(&mut rest, repeats_len);
        let order2 = take_order(&mut rest);
        let typ = take(&mut rest, type_len);
        if !rest.is_empty() {
            let after = rest.trim_start_matches(|c| is_space(c as u32));
            if after.is_empty() {
                rest = after;
            } else if let Some(after) = after.strip_prefix(',') {
                rest = after.trim_start_matches(|c| is_space(c as u32));
                is_list = true;
            } else {
                bail!(Value, "format number {} of \"{text}\" is not recognized", items.len() + 1);
            }
        }
        let order = match (order1, order2) {
            (o, "") | ("", o) => o,
            (a, b) => {
                let explicit = |o| if o == "=" { NATIVE } else { o };
                let (a, b) = (explicit(a), explicit(b));
                if a != b {
                    bail!(Value, "inconsistent byte-order specification {a} and {b}");
                }
                a
            }
        };
        let order = if order == NATIVE || order == "=" || order == "|" { "" } else { order };
        let repeats = if repeats.is_empty() { None } else { Some(parse_repeats(repeats)?) };
        items.push((format!("{order}{typ}"), repeats));
    }
    Ok((items, is_list))
}

const NATIVE: &str = if cfg!(target_endian = "little") { "<" } else { ">" };

/// Cut off as many bytes from the front as `len` says.
fn take<'a>(rest: &mut &'a str, len: fn(&[u8]) -> usize) -> &'a str {
    let (head, tail) = rest.split_at(len(rest.as_bytes()));
    *rest = tail;
    head
}
fn take_order<'a>(rest: &mut &'a str) -> &'a str {
    take(rest, |s| usize::from(s.first().is_some_and(|&c| is_order(c))))
}
fn count(s: &[u8], f: impl Fn(u8) -> bool) -> usize {
    s.iter().take_while(|&&c| f(c)).count()
}
/// ` *[(]?[ ,0-9]*[)]? *`
fn repeats_len(s: &[u8]) -> usize {
    let mut n = count(s, |c| c == b' ');
    n += usize::from(s.get(n) == Some(&b'('));
    n += count(&s[n..], |c| matches!(c, b' ' | b',' | b'0'..=b'9'));
    n += usize::from(s.get(n) == Some(&b')'));
    n + count(&s[n..], |c| c == b' ')
}
/// `[A-Za-z0-9.?]*(?:\[[a-zA-Z0-9,.]+\])?`
fn type_len(s: &[u8]) -> usize {
    let n = count(s, |c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'?'));
    if s.get(n) == Some(&b'[') {
        let m = count(&s[n + 1..], |c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b','));
        if m > 0 && s.get(n + 1 + m) == Some(&b']') {
            return n + m + 2;
        }
    }
    n
}

/// Python refuses to convert longer decimal numbers.
const MAX_DIGITS: usize = 4300;

/// `ast.literal_eval` of what [`repeats_len`] accepts: digits, commas, spaces and at most one
/// pair of parentheses around everything.
fn parse_repeats(text: &str) -> Result<Repeats> {
    let has_comma = text.contains(',');
    if let Some(inner) = text.strip_prefix('(').and_then(|t| t.strip_suffix(')'))
        && !has_comma
        && inner.bytes().any(|c| c != b' ')
    {
        warn(
            Category::Deprecation,
            "Passing in a parenthesized single number for repeats is deprecated; pass either a \
             single number or indicate a tuple with a comma, like \"(2,)\".",
        )?;
    }
    let syntax = |what: &str, line| err!(Syntax, "{what} (<unknown>, line {line})");
    let s = text.trim_matches(' ');
    if s.is_empty() {
        return Err(syntax("invalid syntax", 0));
    }
    let opened = s.starts_with('(');
    let mut body = s.strip_prefix('(').unwrap_or(s);
    let closed = opened && body.ends_with(')');
    let mut tokens = Vec::new();
    // The tokenizer runs first, and it finds bad numbers and stray parentheses.
    while let Some(c) = body.bytes().next() {
        let len =
            if c.is_ascii_digit() { count(body.as_bytes(), |c| c.is_ascii_digit()) } else { 1 };
        let (token, tail) = body.split_at(len);
        body = tail;
        if c == b'0' && token.bytes().any(|c| c != b'0') {
            return Err(syntax(
                "leading zeros in decimal integer literals are not permitted; use an 0o prefix \
                 for octal integers",
                1,
            ));
        }
        match c {
            b' ' => {}
            b')' if !opened => return Err(syntax("unmatched ')'", 1)),
            b')' => {}
            _ => tokens.push(token),
        }
    }
    let mut numbers = Vec::new();
    let mut after_number = false;
    for (i, &token) in tokens.iter().enumerate() {
        if token == "," {
            if !after_number {
                return Err(syntax("invalid syntax", 1));
            }
            after_number = false;
        } else if !after_number {
            numbers.push(token);
            after_number = true;
        } else if !opened {
            return Err(syntax("invalid syntax", 1));
        } else if !closed && i + 1 == tokens.len() {
            break;
        } else {
            return Err(syntax("invalid syntax. Perhaps you forgot a comma?", 1));
        }
    }
    if opened && !closed {
        return Err(syntax("'(' was never closed", 1));
    }
    let numbers = numbers
        .into_iter()
        .map(|digits| {
            if digits.len() > MAX_DIGITS {
                let what = format!(
                    "Exceeds the limit ({MAX_DIGITS} digits) for integer string conversion: \
                     value has {} digits; use sys.set_int_max_str_digits() to increase the limit \
                     - Consider hexadecimal for huge integer literals to avoid decimal \
                     conversion limits.",
                    digits.len()
                );
                return Err(syntax(&what, 1));
            }
            let value: num_bigint::BigInt = digits.parse().map_err(Error::foreign)?;
            Ok(PyInt::from(value))
        })
        .collect::<Result<Vec<_>>>()?;
    match &numbers[..] {
        [n] if !has_comma => Ok(Repeats::Int(n.clone())),
        _ => Ok(Repeats::Tuple(numbers)),
    }
}
