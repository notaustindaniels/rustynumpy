//! Parsing dtype strings such as `<f8`, `S10`, `float32` and `datetime64[ns]`.
//!
//! Ported from `_convert_from_str` in `multiarray/descriptor.c`. The names are
//! those of `sctypeDict` in `_core/_type_aliases.py`.

use super::{ByteOrder, ByteOrderChange, DType, TypeNum};
use crate::error::{Error, Result};
use rnp_datetime::error::TimeKind;
use rnp_datetime::meta::parse_dtype_from_datetime_typestr;
use rnp_format::pyrepr::repr_str;
use std::str::FromStr;

impl FromStr for DType {
    type Err = Error;
    fn from_str(s: &str) -> Result<DType> {
        DType::parse(s)
    }
}

impl DType {
    /// Parses a string that describes one type: a byte order and a type code with
    /// an optional size or unit, or a type name.
    ///
    /// Strings with several types or repeat counts, such as `"i4,(2,3)f8"`, are
    /// taken apart by Python code in NumPy. They give a `NotImplementedError` here;
    /// ask [`is_comma_string`](DType::is_comma_string) beforehand.
    pub fn parse(text: &str) -> Result<DType> {
        if DType::is_comma_string(text) {
            return Err(Error::not_implemented(format!(
                "{} describes several fields or a sub-array",
                repr_str(text)
            )));
        }
        let not_understood =
            || Error::type_(format!("data type {} not understood", repr_str(text)));
        match DType::parse_code(text)? {
            TypeCode::DType(dtype) => Ok(dtype),
            TypeCode::Invalid => Err(not_understood()),
            TypeCode::Name => match type_name(text) {
                Some(num) => Ok(DType::builtin(num)),
                None if is_removed(text) => Err(Error::type_(format!(
                    "Alias {} was removed in NumPy 2.0. Use a name without a digit at the end.",
                    repr_str(text)
                ))),
                None => Err(not_understood()),
            },
        }
    }

    /// Like [`parse`](Self::parse), but does not look for names.
    pub fn parse_code(text: &str) -> Result<TypeCode> {
        let (order, body) = split_order(text);
        let order = match order {
            // Not `ByteOrder::Explicit`: "<f8" is another name of the common dtype.
            Some(order) if order == ByteOrder::NATIVE_CHAR => ByteOrderChange::Native,
            Some(b'<') => ByteOrderChange::Little,
            Some(b'>') => ByteOrderChange::Big,
            _ => ByteOrderChange::Native,
        };
        if body.is_empty() {
            return Ok(TypeCode::Invalid);
        }
        if ["M8", "m8", "datetime64", "timedelta64"]
            .iter()
            .any(|prefix| body.starts_with(prefix))
        {
            let parsed = parse_dtype_from_datetime_typestr(body.as_bytes())?;
            let meta = parsed.meta.into();
            let dtype = match parsed.kind {
                TimeKind::Datetime => DType::datetime64(meta),
                TimeKind::Timedelta => DType::timedelta64(meta),
            };
            return Ok(TypeCode::DType(match order {
                ByteOrderChange::Native => dtype,
                order => dtype.new_byteorder(order),
            }));
        }
        Ok(match parse_unordered(body) {
            TypeCode::DType(dtype) => TypeCode::DType(dtype.new_byteorder(order)),
            code => code,
        })
    }

    /// Whether a string lists several types or gives a type a shape
    /// (`_check_for_commastring`): it starts with a number, has a comma outside of
    /// brackets, or contains an empty tuple.
    pub fn is_comma_string(text: &str) -> bool {
        let bytes = text.as_bytes();
        let (order, body) = split_order(text);
        if body.starts_with(|first: char| first.is_ascii_digit()) {
            return true;
        }
        if body.starts_with("()") && (order.is_none() || bytes.len() > 3) {
            return true;
        }
        let mut depth = 0;
        bytes.iter().any(|byte| {
            match byte {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            *byte == b',' && depth == 0
        })
    }
}

/// What a string that describes one type is; see [`DType::parse_code`].
pub enum TypeCode {
    /// A type character, or a kind with a size or unit.
    DType(DType),
    /// None of these, so it may be the name of a type.
    Name,
    /// Something that is not looked up as a name.
    Invalid,
}

/// The names with a zero that NumPy 2.0 dropped, and `bool8`.
pub fn is_removed(name: &str) -> bool {
    let removed = [
        "int0", "uint0", "void0", "object0", "str0", "bytes0", "bool8",
    ];
    removed.contains(&split_order(name).1)
}

/// Takes the character for the byte order off.
fn split_order(text: &str) -> (Option<u8>, &str) {
    match text.as_bytes().first() {
        Some(&order @ (b'<' | b'>' | b'=' | b'|')) => (Some(order), &text[1..]),
        _ => (None, text),
    }
}

/// A type character, or a kind with a size.
fn parse_unordered(body: &str) -> TypeCode {
    // Type numbers are accepted in place of a character, which is an accident.
    let known = |num: Option<TypeNum>| {
        num.map_or(TypeCode::Name, |num| TypeCode::DType(DType::builtin(num)))
    };
    if let [code] = body.as_bytes() {
        return match code {
            b'c' => TypeCode::DType(DType::bytes(1)),
            &code if (code as usize) < TypeNum::NTYPES_LEGACY => {
                known(TypeNum::from_number(code as i32))
            }
            &code => known(TypeNum::from_char(code)),
        };
    }
    // The first character can be longer than a byte, but is no type code then.
    let mut chars = body.chars();
    let code = chars.next();
    let size = match parse_size(chars.as_str()) {
        Size::Valid(size) => size,
        Size::OutOfRange => return TypeCode::Invalid,
        Size::None => return TypeCode::Name,
    };
    match (code, size) {
        (Some('S'), n) => TypeCode::DType(DType::bytes(n)),
        (Some('V'), n) => TypeCode::DType(DType::void(n)),
        (Some('U'), n) if n > i32::MAX as usize / 4 => TypeCode::Invalid,
        (Some('U'), n) => TypeCode::DType(DType::unicode(n)),
        (Some(kind), size) => known(sized_type(kind, size)),
        (None, _) => TypeCode::Name,
    }
}

enum Size {
    Valid(usize),
    OutOfRange,
    /// There is something else than a number, or something else after it.
    None,
}

/// `strtol`, which skips blanks and accepts a sign.
fn parse_size(text: &str) -> Size {
    let is_space = |c: char| c.is_ascii_whitespace() || c == '\x0b';
    let text = text.trim_start_matches(is_space);
    let (negative, unsigned) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let end = unsigned
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(unsigned.len());
    let digits = unsigned[..end].trim_start_matches('0');
    if end == 0 {
        return Size::None;
    }
    let size = digits
        .parse()
        .ok()
        .filter(|&size: &usize| size <= i32::MAX as usize);
    match if digits.is_empty() { Some(0) } else { size } {
        // The range is checked before anything after the number.
        Some(size) if !negative || size == 0 => {
            if end == unsigned.len() {
                Size::Valid(size)
            } else {
                Size::None
            }
        }
        _ => Size::OutOfRange,
    }
}

/// `PyArray_TypestrConvert`: with a size, the letter is a kind rather than a type
/// character.
fn sized_type(kind: char, size: usize) -> Option<TypeNum> {
    match (kind, size) {
        ('b', 1) => Some(TypeNum::Bool),
        ('i', size) => TypeNum::integer(size, true),
        ('u', size) => TypeNum::integer(size, false),
        ('f', 2) => Some(TypeNum::Half),
        ('f', 4) => Some(TypeNum::Float),
        ('f', 8) => Some(TypeNum::Double),
        ('c', 8) => Some(TypeNum::CFloat),
        ('c', 16) => Some(TypeNum::CDouble),
        ('f', 16) if rnp_math::NATIVE_EXTENDED => Some(TypeNum::LongDouble),
        ('c', 32) if rnp_math::NATIVE_EXTENDED => Some(TypeNum::CLongDouble),
        ('O', 4 | 8) => Some(TypeNum::Object),
        // `M8` itself, which can have a unit, is read elsewhere. This is for `M 8` or `M08`.
        ('M', 8) => Some(TypeNum::Datetime),
        ('m', 8) => Some(TypeNum::Timedelta),
        _ => None,
    }
}

/// `np.sctypeDict`
fn type_name(name: &str) -> Option<TypeNum> {
    Some(match name {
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
        "float128" if rnp_math::NATIVE_EXTENDED => TypeNum::LongDouble,
        "complex256" if rnp_math::NATIVE_EXTENDED => TypeNum::CLongDouble,
        "longdouble" => TypeNum::LongDouble,
        "complex64" | "csingle" => TypeNum::CFloat,
        "complex128" | "complex" | "cdouble" => TypeNum::CDouble,
        "clongdouble" => TypeNum::CLongDouble,
        "object" | "object_" => TypeNum::Object,
        "bytes" | "bytes_" => TypeNum::String,
        "str" | "str_" | "unicode" => TypeNum::Unicode,
        "void" => TypeNum::Void,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_round_trip() {
        for s in [
            "<f8", ">i4", "|S10", "<U5", "|V3", "|b1", "|u1", "<c16", "|O", "<M8[ns]", "<m8[25s]",
        ] {
            assert_eq!(DType::parse(s).unwrap().typestr(), s);
        }
    }

    #[test]
    fn native_order_gives_the_common_dtypes() {
        let native = char::from(ByteOrder::NATIVE_CHAR);
        for order in [native, '=', '|'] {
            let dtype = DType::parse(&format!("{order}f8")).unwrap();
            assert!(dtype.ptr_eq(&DType::of::<f64>()), "{order}");
            let time = DType::parse(&format!("{order}M8[s]")).unwrap();
            assert_eq!(time.byteorder(), ByteOrder::Native);
        }
    }

    #[test]
    fn accepted() {
        // np.dtype(text).str
        for (text, expected) in [
            ("\x01", "|i1"),
            ("\0", "|b1"),
            ("|c", "|S1"),
            ("S", "|S0"),
            (">S5", "|S5"),
            ("S 5", "|S5"),
            ("S+5", "|S5"),
            ("f08", "<f8"),
            ("=i4", "<i4"),
            ("|i4", "<i4"),
            (">b1", "|b1"),
            (">O8", "|O"),
            ("O4", "|O"),
            (">datetime64[ns]", ">M8[ns]"),
            ("timedelta64[2h]", "<m8[2h]"),
            ("M8[D/12]", "<M8[2h]"),
            ("<M", "<M8"),
            ("M 8", "<M8"),
            (">m08", ">m8"),
            ("unicode", "<U0"),
            ("float", "<f8"),
            (">T", "StringDType()"),
        ] {
            assert_eq!(DType::parse(text).unwrap().typestr(), expected, "{text:?}");
        }
        assert_eq!(DType::parse("p").unwrap().num(), TypeNum::INTP);
        assert_eq!(DType::parse("U536870911").unwrap().itemsize(), 2147483644);
    }

    #[test]
    fn rejected() {
        let error = |text: &str| DType::parse(text).unwrap_err().message().to_string();
        for text in [
            "",
            "<",
            "|",
            ">()",
            "<<i4",
            "\x18",
            "c1",
            "a",
            "a5",
            "S-5",
            "S5 ",
            "f8\n",
            "b8",
            "f0",
            "f3",
            "i0",
            "<float32",
            "w",
            " i4",
            "i4\0",
            "\u{e9}t\u{e9}",
            "T5",
            "S2147483648",
            "U536870912",
            "S99999999999999999999",
            "i4[2,3]",
            "it's",
        ] {
            assert_eq!(
                error(text),
                format!("data type {} not understood", repr_str(text))
            );
        }
        assert_eq!(error("it's"), "data type \"it's\" not understood");
        assert_eq!(
            error("<int0"),
            "Alias '<int0' was removed in NumPy 2.0. Use a name without a digit at the end."
        );
        assert_eq!(error("M8["), "Invalid datetime metadata string \"[\"");
        assert_eq!(
            error("M8[x]"),
            "Invalid datetime unit in metadata string \"[x]\""
        );
        assert_eq!(error("m81"), "Invalid datetime metadata string \"1\"");
    }

    #[test]
    fn comma_strings() {
        for text in [
            "i4,i4", "3i4", "()i4", "<3i4", "(2,)i4", "M8[s],i4", ">()i4", "3",
        ] {
            assert!(DType::is_comma_string(text), "{text:?}");
            assert_eq!(
                DType::parse(text).unwrap_err().kind(),
                crate::ErrorKind::NotImplemented
            );
        }
        for text in ["i4", "i4[2,3]", ">()", "", ">", "(i4)"] {
            assert!(!DType::is_comma_string(text), "{text:?}");
        }
    }
}
