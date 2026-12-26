//! Conversion of fields to elements, ported from `textreading/conversions.c`,
//! `textreading/str_to_int.c` and `textreading/field_types.c`.

use super::number::string_to_double;
use crate::error::{Error, Result};
use crate::unicode::is_space;

/// Element types that the reader converts itself, and all others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    /// `bool`: integers other than zero are true.
    Bool,
    /// `int8`
    Int8,
    /// `int16`
    Int16,
    /// `int32`
    Int32,
    /// `int64`
    Int64,
    /// `uint8`
    UInt8,
    /// `uint16`
    UInt16,
    /// `uint32`
    UInt32,
    /// `uint64`
    UInt64,
    /// `float32`
    Float32,
    /// `float64`
    Float64,
    /// `complex64`
    Complex64,
    /// `complex128`
    Complex128,
    /// `S` with the given number of bytes; the text has to be Latin-1.
    Bytes(usize),
    /// `U` with the given number of characters.
    Unicode(usize),
    /// Any other dtype with the given item size, for example `object`,
    /// `float16` or `datetime64`, which [`Converters::convert`] handles.
    ///
    /// This includes `longdouble` and `clongdouble` even if they have the same
    /// size as `float64` and `complex128`: NumPy assigns a string to them, and
    /// for example `longdouble` accepts `0x10`.
    ///
    /// [`Converters::convert`]: super::Converters::convert
    Other(usize),
}

impl ElementKind {
    /// Size of an element in bytes.
    pub fn size(self) -> usize {
        match self {
            ElementKind::Bool | ElementKind::Int8 | ElementKind::UInt8 => 1,
            ElementKind::Int16 | ElementKind::UInt16 => 2,
            ElementKind::Int32 | ElementKind::UInt32 | ElementKind::Float32 => 4,
            ElementKind::Int64
            | ElementKind::UInt64
            | ElementKind::Float64
            | ElementKind::Complex64 => 8,
            ElementKind::Complex128 => 16,
            ElementKind::Bytes(size) | ElementKind::Other(size) => size,
            ElementKind::Unicode(chars) => 4 * chars,
        }
    }
}

/// An element of a row (`field_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldType {
    /// The type of the element.
    pub kind: ElementKind,
    /// Whether the byte order is not the native one.
    pub swapped: bool,
    /// Position in the row in bytes; zero if the dtype is not structured.
    pub offset: usize,
}

impl FieldType {
    /// An element in native byte order at the start of the row.
    pub fn new(kind: ElementKind) -> Self {
        FieldType {
            kind,
            swapped: false,
            offset: 0,
        }
    }

    /// `str(dtype)`, except for [`ElementKind::Other`].
    pub fn name(&self) -> String {
        let native = match self.kind {
            ElementKind::Bool => "bool",
            ElementKind::Int8 => "int8",
            ElementKind::UInt8 => "uint8",
            ElementKind::Int16 => "int16",
            ElementKind::Int32 => "int32",
            ElementKind::Int64 => "int64",
            ElementKind::UInt16 => "uint16",
            ElementKind::UInt32 => "uint32",
            ElementKind::UInt64 => "uint64",
            ElementKind::Float32 => "float32",
            ElementKind::Float64 => "float64",
            ElementKind::Complex64 => "complex64",
            ElementKind::Complex128 => "complex128",
            ElementKind::Bytes(size) => return format!("|S{size}"),
            ElementKind::Unicode(chars) => return format!("{}U{chars}", self.byte_order()),
            ElementKind::Other(size) => return format!("|V{size}"),
        };
        if !self.swapped || self.kind.size() == 1 {
            return native.to_owned();
        }
        // The first letter of the name happens to be the kind character.
        format!("{}{}{}", self.byte_order(), &native[..1], self.kind.size())
    }

    fn byte_order(&self) -> char {
        if self.swapped == cfg!(target_endian = "little") {
            '>'
        } else {
            '<'
        }
    }

    /// `set_from_ucs4`: converts `text` and stores the result in `item`.
    ///
    /// The error is the exception that causes the failure, if there is one.
    ///
    /// # Panics
    /// If the size of `item` is wrong or if the kind is [`ElementKind::Other`].
    #[inline]
    pub fn convert(
        &self,
        text: &[u32],
        item: &mut [u8],
        imaginary_unit: Option<u32>,
    ) -> std::result::Result<(), Option<Error>> {
        macro_rules! signed {
            ($t:ty) => {{
                let value = to_int64(text, <$t>::MIN.into(), <$t>::MAX.into()).ok_or(None)?;
                self.store(item, (value as $t).to_ne_bytes())
            }};
        }
        macro_rules! unsigned {
            ($t:ty) => {{
                let value = to_uint64(text, <$t>::MAX.into()).ok_or(None)?;
                self.store(item, (value as $t).to_ne_bytes())
            }};
        }
        match self.kind {
            ElementKind::Bool => {
                let value = to_int64(text, i64::MIN, i64::MAX).ok_or(None)?;
                self.store(item, [u8::from(value != 0)]);
            }
            ElementKind::Int8 => signed!(i8),
            ElementKind::Int16 => signed!(i16),
            ElementKind::Int32 => signed!(i32),
            ElementKind::Int64 => signed!(i64),
            ElementKind::UInt8 => unsigned!(u8),
            ElementKind::UInt16 => unsigned!(u16),
            ElementKind::UInt32 => unsigned!(u32),
            ElementKind::UInt64 => unsigned!(u64),
            ElementKind::Float32 => {
                self.store(item, (to_double(text)? as f32).to_ne_bytes());
            }
            ElementKind::Float64 => self.store(item, to_double(text)?.to_ne_bytes()),
            ElementKind::Complex64 => {
                let (re, im) = to_complex(text, imaginary_unit)?;
                let (re_item, im_item) = item.split_at_mut(4);
                self.store(re_item, (re as f32).to_ne_bytes());
                self.store(im_item, (im as f32).to_ne_bytes());
            }
            ElementKind::Complex128 => {
                let (re, im) = to_complex(text, imaginary_unit)?;
                let (re_item, im_item) = item.split_at_mut(8);
                self.store(re_item, re.to_ne_bytes());
                self.store(im_item, im.to_ne_bytes());
            }
            ElementKind::Bytes(size) => {
                // Characters that do not fit are not looked at.
                assert_eq!(item.len(), size);
                let len = text.len().min(size);
                if text[..len].iter().any(|&c| c > 0xFF) {
                    return Err(None);
                }
                for (byte, &c) in item.iter_mut().zip(text) {
                    *byte = c as u8;
                }
                item[len..].fill(0);
            }
            ElementKind::Unicode(chars) => {
                assert_eq!(item.len(), 4 * chars);
                let (used, padding) = item.split_at_mut(4 * text.len().min(chars));
                let used = used.as_chunks_mut::<4>().0.iter_mut().zip(text);
                if self.swapped {
                    used.for_each(|(bytes, c)| {
                        bytes.copy_from_slice(&c.swap_bytes().to_ne_bytes())
                    });
                } else {
                    used.for_each(|(bytes, c)| bytes.copy_from_slice(&c.to_ne_bytes()));
                }
                padding.fill(0);
            }
            ElementKind::Other(_) => panic!("other dtypes need a converter"),
        }
        Ok(())
    }

    #[inline(always)]
    fn store<const N: usize>(&self, item: &mut [u8], mut value: [u8; N]) {
        if self.swapped {
            value.reverse();
        }
        item.copy_from_slice(&value);
    }
}

/// The character at `i`, or NUL at the end.
#[inline(always)]
fn at(text: &[u32], i: usize) -> u32 {
    text.get(i).copied().unwrap_or(0)
}

#[inline]
fn skip_spaces(text: &[u32], mut i: usize) -> usize {
    while is_space(at(text, i)) {
        i += 1;
    }
    i
}

/// The value of the digits at the start of `text`, which may only be followed by
/// spaces.
#[inline]
fn to_magnitude(text: &[u32]) -> Option<u64> {
    /// Numbers with this many digits always fit.
    const SAFE_DIGITS: usize = 19;

    let digit = |c: u32| c.wrapping_sub(u32::from(b'0'));
    let mut value = 0u64;
    for (i, &c) in text.iter().enumerate() {
        let d = digit(c);
        if d >= 10 {
            return (i > 0 && text[i..].iter().all(|&c| is_space(c))).then_some(value);
        }
        value = if i < SAFE_DIGITS {
            value * 10 + u64::from(d)
        } else {
            value.checked_mul(10)?.checked_add(u64::from(d))?
        };
    }
    (!text.is_empty()).then_some(value)
}

/// `text` without the spaces at the start.
#[inline(always)]
fn trim_start(text: &[u32]) -> &[u32] {
    match text.first() {
        Some(&c) if is_space(c) => &text[skip_spaces(text, 1)..],
        _ => text,
    }
}

/// `str_to_int64`: an integer from `min` to `max`, surrounded by any number of
/// spaces.
#[inline]
pub fn to_int64(text: &[u32], min: i64, max: i64) -> Option<i64> {
    let text = trim_start(text);
    let (negative, text) = match text.split_first() {
        Some((&c, rest)) if c == u32::from(b'-') => (true, rest),
        Some((&c, rest)) if c == u32::from(b'+') => (false, rest),
        _ => (false, text),
    };
    let magnitude = to_magnitude(text)?;
    let value = if negative {
        0i64.checked_sub_unsigned(magnitude)?
    } else {
        i64::try_from(magnitude).ok()?
    };
    (min <= value && value <= max).then_some(value)
}

/// `str_to_uint64`: an integer up to `max`, surrounded by any number of spaces.
/// There must not be a minus sign.
#[inline]
pub fn to_uint64(text: &[u32], max: u64) -> Option<u64> {
    let text = trim_start(text);
    let text = match text.split_first() {
        Some((&c, rest)) if c == u32::from(b'+') => rest,
        _ => text,
    };
    to_magnitude(text).filter(|&value| value <= max)
}

/// `double_from_ucs4`: parses the number at the start of `text` and returns its
/// end.  The error is the exception that Python's parser raises, if it was
/// called.
#[inline]
fn double_prefix(text: &[u32]) -> std::result::Result<(f64, usize), Option<Error>> {
    if text.is_empty() {
        return Err(None);
    }
    // The parser needs ASCII.  Numbers are rarely long.
    let mut buffer = [0; 64];
    if text.len() <= buffer.len() {
        let mut len = 0;
        for (byte, &c) in buffer.iter_mut().zip(text) {
            if c >= 128 {
                break;
            }
            *byte = c as u8;
            len += 1;
        }
        parse_ascii(&buffer[..len])
    } else {
        let ascii = text.iter().take_while(|&&c| c < 128);
        parse_ascii(&ascii.map(|&c| c as u8).collect::<Vec<_>>())
    }
}

#[inline]
fn parse_ascii(ascii: &[u8]) -> std::result::Result<(f64, usize), Option<Error>> {
    string_to_double(ascii).ok_or_else(|| Some(not_a_float(ascii)))
}

/// The error of `PyOS_string_to_double`.
#[cold]
fn not_a_float(ascii: &[u8]) -> Error {
    let text: String = ascii
        .iter()
        .take_while(|&&c| c != 0)
        .take(200)
        .map(|&c| char::from(c))
        .collect();
    Error::value(format!("could not convert string to float: '{text}'"))
}

/// `npy_to_double`: a number surrounded by any number of spaces.
#[inline]
pub fn to_double(text: &[u32]) -> std::result::Result<f64, Option<Error>> {
    let text = trim_start(text);
    let (value, end) = double_prefix(text)?;
    if skip_spaces(text, end) == text.len() {
        Ok(value)
    } else {
        Err(None)
    }
}

/// `to_complex_int`: a complex number such as `1`, `2j`, `(1+2j)` or `1+-2j`,
/// surrounded by any number of spaces.
///
/// There may also be spaces next to the parentheses, but not within the number.
pub fn to_complex(
    text: &[u32],
    imaginary_unit: Option<u32>,
) -> std::result::Result<(f64, f64), Option<Error>> {
    let is_unit = |i: usize| i < text.len() && Some(text[i]) == imaginary_unit;

    let mut start = skip_spaces(text, 0);
    let parentheses = at(text, start) == u32::from(b'(');
    if parentheses {
        start = skip_spaces(text, start + 1);
    }
    let (mut re, len) = double_prefix(&text[start..])?;
    let mut end = start + len;
    if end == text.len() {
        // There is only a real part, and the parenthesis was not closed.
        return if parentheses {
            Err(None)
        } else {
            Ok((re, 0.0))
        };
    }
    let mut im = 0.0;
    if is_unit(end) {
        (re, im) = (0.0, re);
        end += 1;
    } else if at(text, end) == u32::from(b'+') || at(text, end) == u32::from(b'-') {
        if at(text, end) == u32::from(b'+') {
            // This also allows `+-` and `++`.
            end += 1;
        }
        let (value, len) = double_prefix(&text[end..])?;
        im = value;
        end += len;
        if !is_unit(end) {
            return Err(None);
        }
        end += 1;
    }
    if parentheses {
        end = skip_spaces(text, end);
        if at(text, end) != u32::from(b')') {
            return Err(None);
        }
        end += 1;
    }
    if skip_spaces(text, end) == text.len() {
        Ok((re, im))
    } else {
        Err(None)
    }
}

/// What [`field_types`] has to know about a dtype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout<D> {
    /// A dtype without fields and without a shape.
    Element {
        /// The type.
        kind: ElementKind,
        /// Whether the byte order is not the native one.
        swapped: bool,
    },
    /// A dtype with a shape.
    Subarray {
        /// The dtype of the elements.
        base: D,
        /// Item size of `base` in bytes.
        base_size: usize,
        /// Number of elements.
        count: usize,
    },
    /// A structured dtype: the dtypes and offsets of its fields in the order of
    /// their names.
    Fields(Vec<(D, usize)>),
}

/// The elements of a row, i.e. what is converted from one field of the text
/// each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowType {
    /// The elements.
    pub fields: Vec<FieldType>,
    /// Item size of the dtype in bytes.
    pub item_size: usize,
    /// Whether the dtype is not structured.  Then there is a single field, rows
    /// have any number of elements, and the result is two-dimensional.
    pub homogeneous: bool,
}

impl RowType {
    /// Rows with any number of elements of the same type.
    pub fn homogeneous(field: FieldType) -> Self {
        RowType {
            fields: vec![field],
            item_size: field.kind.size(),
            homogeneous: true,
        }
    }
}

/// `field_types_create`: finds the elements of a possibly nested dtype with item
/// size `item_size`.
///
/// Returns the row type together with the dtype of each element.  A dtype that
/// is a subarray itself is a `TypeError`.
pub fn field_types<D: Clone>(
    dtype: D,
    item_size: usize,
    mut layout: impl FnMut(&D) -> Layout<D>,
) -> Result<(RowType, Vec<D>)> {
    fn flatten<D: Clone>(
        dtype: D,
        this: Layout<D>,
        offset: usize,
        layout: &mut impl FnMut(&D) -> Layout<D>,
        fields: &mut Vec<FieldType>,
        dtypes: &mut Vec<D>,
    ) {
        match this {
            Layout::Element { kind, swapped } => {
                fields.push(FieldType {
                    kind,
                    swapped,
                    offset,
                });
                dtypes.push(dtype);
            }
            Layout::Subarray {
                base,
                base_size,
                count,
            } => {
                for i in 0..count {
                    let element = layout(&base);
                    let offset = offset + i * base_size;
                    flatten(base.clone(), element, offset, layout, fields, dtypes);
                }
            }
            Layout::Fields(children) => {
                for (child, child_offset) in children {
                    let element = layout(&child);
                    let offset = offset + child_offset;
                    flatten(child, element, offset, layout, fields, dtypes);
                }
            }
        }
    }

    let top = layout(&dtype);
    let homogeneous = match top {
        Layout::Element { .. } => true,
        Layout::Fields(_) => false,
        Layout::Subarray { .. } => {
            return Err(Error::type_error(
                "file reader does not support subarray dtypes.  You can put the dtype into a \
                 structured one using `np.dtype(('name', dtype))` to avoid this limitation.",
            ));
        }
    };
    let mut fields = Vec::with_capacity(4);
    let mut dtypes = Vec::with_capacity(4);
    flatten(dtype, top, 0, &mut layout, &mut fields, &mut dtypes);
    let row_type = RowType {
        fields,
        item_size,
        homogeneous,
    };
    Ok((row_type, dtypes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }

    fn int(text: &str) -> Option<i64> {
        to_int64(&chars(text), i64::MIN, i64::MAX)
    }

    #[test]
    fn integers() {
        assert_eq!(int("\u{2003} -0012 \t"), Some(-12));
        assert_eq!(int("+5"), Some(5));
        assert_eq!(int("9223372036854775807"), Some(i64::MAX));
        assert_eq!(int("-9223372036854775808"), Some(i64::MIN));
        for text in [
            "",
            " ",
            "-",
            "+-1",
            "- 1",
            "1 2",
            "1.0",
            "1\0",
            "\u{0661}",
            "9223372036854775808",
            "-9223372036854775809",
            "99999999999999999999999",
        ] {
            assert_eq!(int(text), None, "{text:?}");
        }
        assert_eq!(to_int64(&chars("-129"), -128, 127), None);
        assert_eq!(to_int64(&chars("-128"), -128, 127), Some(-128));
        assert_eq!(to_int64(&chars("128"), -128, 127), None);

        let uint = |text| to_uint64(&chars(text), u64::MAX);
        assert_eq!(uint(" +18446744073709551615 "), Some(u64::MAX));
        assert_eq!(uint("18446744073709551616"), None);
        assert_eq!(uint("-0"), None);
        assert_eq!(to_uint64(&chars("256"), 255), None);
    }

    #[test]
    fn floats() {
        assert_eq!(to_double(&chars("\u{A0}1.5e2 \n")), Ok(150.0));
        assert_eq!(
            to_double(&chars(&"1".repeat(100))),
            Ok("1".repeat(100).parse().unwrap())
        );
        assert_eq!(to_double(&chars("-inf")), Ok(f64::NEG_INFINITY));
        for text in ["", "  ", "1.5x", "1 2", "1_0", "1\u{0661}"] {
            assert_eq!(to_double(&chars(text)), Err(None), "{text:?}");
        }
        for (text, shown) in [
            (" xyz ", "xyz ".to_string()),
            ("a\u{E9}b", "a".to_string()),
            ("a\0b", "a".to_string()),
            ("\u{E9}", String::new()),
            (&"x".repeat(300), "x".repeat(200)),
        ] {
            let message = format!("could not convert string to float: '{shown}'");
            assert_eq!(to_double(&chars(text)), Err(Some(Error::value(message))));
        }
    }

    #[test]
    fn complex_numbers() {
        let parse = |text| to_complex(&chars(text), Some(u32::from('j')));
        for (text, value) in [
            ("1", (1.0, 0.0)),
            (" 1 ", (1.0, 0.0)),
            ("2.5j", (0.0, 2.5)),
            (" ( 1+2j ) ", (1.0, 2.0)),
            ("1-2j", (1.0, -2.0)),
            ("1+-2j ", (1.0, -2.0)),
            ("1++2j", (1.0, 2.0)),
            ("(1 )", (1.0, 0.0)),
            ("-inf+infj", (f64::NEG_INFINITY, f64::INFINITY)),
        ] {
            assert_eq!(parse(text), Ok(value), "{text:?}");
        }
        for text in [
            "", "(", "1 +2j", "1+ 2j", "1+2 j", "1+-+3", "(1j", "(1", "(1+2j", "1+2j)", "1+2",
            "1--2j", "1+2i", "1+2jj", "((1))", "1+",
        ] {
            assert!(parse(text).is_err(), "{text:?}");
        }
        assert_eq!(
            to_complex(&chars("1+2i"), Some(u32::from('i'))),
            Ok((1.0, 2.0))
        );
        assert_eq!(to_complex(&chars("1+2"), None), Err(None));
        // The end of the text is not a NUL character.
        assert_eq!(to_complex(&chars("1+2"), Some(0)), Err(None));
    }

    #[test]
    fn stored_elements() {
        let convert = |kind, swapped, text| {
            let field = FieldType {
                kind,
                swapped,
                offset: 0,
            };
            let mut item = vec![0xAA; kind.size()];
            let result = field.convert(&chars(text), &mut item, Some(u32::from('j')));
            result.map(|()| item)
        };
        assert_eq!(convert(ElementKind::Bool, false, "-3"), Ok(vec![1]));
        assert_eq!(convert(ElementKind::Bool, false, "True"), Err(None));
        assert_eq!(
            convert(ElementKind::Int16, false, "-2"),
            Ok((-2i16).to_ne_bytes().to_vec())
        );
        assert_eq!(
            convert(ElementKind::UInt32, true, "258"),
            Ok(258u32.swap_bytes().to_ne_bytes().to_vec())
        );
        let mut bytes = 1f32.to_bits().swap_bytes().to_ne_bytes().to_vec();
        bytes.extend((-2f32).to_bits().swap_bytes().to_ne_bytes());
        assert_eq!(convert(ElementKind::Complex64, true, "1-2j"), Ok(bytes));
        assert_eq!(
            convert(ElementKind::Float32, false, "1e300"),
            Ok(f32::INFINITY.to_ne_bytes().to_vec())
        );
        assert_eq!(
            convert(ElementKind::Bytes(4), false, "a\u{E9}"),
            Ok(vec![b'a', 0xE9, 0, 0])
        );
        assert_eq!(
            convert(ElementKind::Bytes(2), false, "ab\u{100}"),
            Ok(b"ab".to_vec())
        );
        assert_eq!(
            convert(ElementKind::Bytes(3), false, "ab\u{100}"),
            Err(None)
        );
        let swapped = [u32::from('a').swap_bytes(), 0];
        assert_eq!(
            convert(ElementKind::Unicode(2), true, "a"),
            Ok(swapped.iter().flat_map(|c| c.to_ne_bytes()).collect())
        );
    }

    #[test]
    fn names() {
        let name = |kind, swapped| {
            let field = FieldType {
                kind,
                swapped,
                offset: 0,
            };
            field.name()
        };
        assert_eq!(name(ElementKind::Int32, false), "int32");
        assert_eq!(name(ElementKind::UInt8, true), "uint8");
        assert_eq!(name(ElementKind::Bytes(0), false), "|S0");
        if cfg!(target_endian = "little") {
            assert_eq!(name(ElementKind::Int32, true), ">i4");
            assert_eq!(name(ElementKind::Complex128, true), ">c16");
            assert_eq!(name(ElementKind::Unicode(5), false), "<U5");
        }
    }

    #[test]
    fn nested_dtypes() {
        #[derive(Debug, Clone, PartialEq)]
        enum Dtype {
            F8,
            Pair,
            Nested,
            Matrix,
        }
        let layout = |dtype: &Dtype| match dtype {
            Dtype::F8 => Layout::Element {
                kind: ElementKind::Float64,
                swapped: false,
            },
            Dtype::Pair => Layout::Fields(vec![(Dtype::F8, 8), (Dtype::F8, 0)]),
            Dtype::Matrix => Layout::Subarray {
                base: Dtype::Pair,
                base_size: 16,
                count: 2,
            },
            Dtype::Nested => Layout::Fields(vec![(Dtype::F8, 0), (Dtype::Matrix, 8)]),
        };
        let (row, dtypes) = field_types(Dtype::Nested, 40, layout).unwrap();
        let offsets: Vec<_> = row.fields.iter().map(|f| f.offset).collect();
        assert_eq!(offsets, [0, 16, 8, 32, 24]);
        assert_eq!(dtypes, vec![Dtype::F8; 5]);
        assert!(!row.homogeneous);
        let (row, _) = field_types(Dtype::F8, 8, layout).unwrap();
        assert_eq!(
            row,
            RowType::homogeneous(FieldType::new(ElementKind::Float64))
        );
        assert_eq!(
            field_types(Dtype::Matrix, 32, layout)
                .unwrap_err()
                .message(),
            "file reader does not support subarray dtypes.  You can put the dtype into a \
             structured one using `np.dtype(('name', dtype))` to avoid this limitation."
        );
    }
}
