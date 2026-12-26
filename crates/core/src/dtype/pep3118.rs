//! Format strings of the buffer protocol (PEP 3118): `_buffer_format_string` and
//! `_descriptor_from_pep3118_format` in `buffer.c`, `_dtype_from_pep3118` in
//! `_core/_internal.py`.

use std::collections::HashSet;

use super::names::repr_str;
use super::{
    ByteOrder, DType, ExtKind, Field, NATIVE_ORDER_CHAR, StructBuilder, TupleArg, TypeNum,
};
use crate::array::{ArrayFlags, NdArray};
use crate::error::{Error, Result};
use crate::pyint::PyInt;
use crate::pytext::int_from_str;
use crate::strings::unicode::is_digit;
use crate::{bail, err};

// --- export -----------------------------------------------------------------------

/// Where the elements of a buffer are, which decides whether native alignment (`@`) can be
/// promised.
#[derive(Clone, Copy, Debug)]
pub enum Placement<'a> {
    /// A NumPy scalar: always aligned.
    Scalar,
    Array {
        /// Address of the first element.
        address: usize,
        shape: &'a [usize],
        strides: &'a [isize],
        /// The array's `ALIGNED` flag.
        aligned: bool,
    },
}

impl<'a> Placement<'a> {
    /// The placement of the elements of `a`.
    pub fn of(a: &'a NdArray) -> Placement<'a> {
        Placement::Array {
            address: a.data_ptr() as usize,
            shape: a.shape(),
            strides: a.strides(),
            aligned: a.flags().contains(ArrayFlags::ALIGNED),
        }
    }

    /// Are all parts of type `dtype` at `offset` in the elements aligned
    /// (`_is_natively_aligned_at`)?
    fn is_aligned(&self, dtype: &DType, offset: usize, is_whole: bool) -> bool {
        let Placement::Array { address, shape, strides, aligned } = *self else {
            return true;
        };
        if is_whole {
            return aligned;
        }
        let align = dtype.alignment();
        address.is_multiple_of(align)
            && offset.is_multiple_of(align)
            && dtype.itemsize().is_multiple_of(align)
            && shape
                .iter()
                .zip(strides)
                .all(|(&n, &s)| n <= 1 || s.unsigned_abs().is_multiple_of(align))
    }
}

/// The format string for elements of `dtype`, as in `memoryview(array).format`.
///
/// Datetimes, `StringDType` and user dtypes have none; neither have overlapping or unordered
/// fields.
pub fn format_of(dtype: &DType, placement: Placement) -> Result<String> {
    let mut writer = Writer { out: String::new(), placement, order: '@', offset: 0 };
    writer.write(dtype, true)?;
    // Buffers hand the text over as a C string, which a NUL in a field name ends.
    if let Some(end) = writer.out.find('\0') {
        writer.out.truncate(end);
    }
    Ok(writer.out)
}

struct Writer<'a> {
    out: String,
    placement: Placement<'a>,
    /// Byte order character in effect.
    order: char,
    /// Bytes of the element described so far.
    offset: usize,
}

impl Writer<'_> {
    fn write(&mut self, dtype: &DType, is_whole: bool) -> Result<()> {
        match dtype.ext_kind() {
            ExtKind::SubArray { base, shape } => {
                let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
                self.out.push_str(&format!("({})", dims.join(",")));
                let start = self.offset;
                self.write(base, false)?;
                let count: usize = shape.iter().product();
                self.offset = start + (self.offset - start) * count;
                Ok(())
            }
            ExtKind::Struct { fields, .. } => self.write_fields(fields),
            _ => self.write_simple(dtype, is_whole),
        }
    }

    fn write_fields(&mut self, fields: &[Field]) -> Result<()> {
        let start = self.offset;
        self.out.push_str("T{");
        for f in fields {
            let offset = start + f.offset;
            if self.offset > offset {
                bail!(
                    Value,
                    "dtypes with overlapping or out-of-order fields are not representable as \
                     buffers. Consider reordering the fields."
                );
            }
            self.out.extend(std::iter::repeat_n('x', offset - self.offset));
            self.offset = offset;
            self.write(&f.dtype, false)?;
            if f.name.contains(':') {
                bail!(Value, "':' is not an allowed character in buffer field names");
            }
            self.out.push_str(&format!(":{}:", f.name));
        }
        self.out.push('}');
        Ok(())
    }

    fn set_order(&mut self, order: char) {
        if self.order != order {
            self.out.push(order);
            self.order = order;
        }
    }

    fn write_simple(&mut self, dtype: &DType, is_whole: bool) -> Result<()> {
        let num = dtype.num();
        let aligned = self.placement.is_aligned(dtype, self.offset, is_whole);
        // C does not say how a long double looks like on other machines.
        let native_only = matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble);
        self.offset += dtype.itemsize();
        let mut standard_size = true;
        match dtype.byteorder_char() {
            '=' if aligned => {
                standard_size = false;
                self.set_order('@');
            }
            '=' if native_only => {
                standard_size = false;
                self.set_order('^');
            }
            '=' => self.set_order('='),
            '|' => {}
            order => {
                self.set_order(order);
                if native_only {
                    bail!(
                        Value,
                        "cannot expose native-only dtype '{}' in non-native byte order '{order}' \
                         via buffer interface",
                        dtype.char()
                    );
                }
            }
        }
        let size = dtype.itemsize();
        match num {
            // `l` has four bytes in standard sizes.
            TypeNum::Long if standard_size => self.out.push('q'),
            TypeNum::ULong if standard_size => self.out.push('Q'),
            TypeNum::CFloat => self.out.push_str("Zf"),
            TypeNum::CDouble => self.out.push_str("Zd"),
            TypeNum::CLongDouble => self.out.push_str("Zg"),
            TypeNum::String => self.out.push_str(&format!("{size}s")),
            TypeNum::Unicode => self.out.push_str(&format!("{}w", size / 4)),
            TypeNum::Void => self.out.push_str(&format!("{size}x")),
            TypeNum::DateTime | TypeNum::TimeDelta => {
                bail!(Value, "cannot include dtype '{}' in a buffer", dtype.char())
            }
            TypeNum::VString | TypeNum::User => match dtype.class() {
                super::DTypeClass::User(u) if u.get().is_legacy() => {
                    bail!(Value, "cannot include dtype '{}' in a buffer", dtype.char())
                }
                super::DTypeClass::User(u) => {
                    bail!(Value, "cannot include dtype '{}' in a buffer", u.get().class_name())
                }
                _ => bail!(Value, "cannot include dtype 'numpy.dtypes.StringDType' in a buffer"),
            },
            num => self.out.push(num.char()),
        }
        Ok(())
    }
}

// --- import -----------------------------------------------------------------------

/// The dtype of a buffer with this format string. Buffers without a format consist of signed
/// bytes.
pub fn parse(format: Option<&str>) -> Result<DType> {
    let Some(format) = format else {
        return Ok(DType::I8);
    };
    if let Some(dtype) = parse_single(format) {
        return Ok(dtype);
    }
    let mut in_name = false;
    let spec: String = format
        .chars()
        .filter(|&c| {
            in_name ^= c == ':';
            in_name || !matches!(c, ' ' | '\t'..='\r')
        })
        .collect();
    dtype_from_spec(&spec).map_err(|cause| {
        err!(Value, "'{spec}' is not a valid PEP 3118 buffer format string").with_cause(cause)
    })
}

/// A single number with any byte orders around it (`_descriptor_from_pep3118_format_fast`).
fn parse_single(format: &str) -> Option<DType> {
    let mut native = true;
    let mut order = '=';
    let mut found = None;
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        match c {
            '@' | '^' => (native, order) = (true, '='),
            '=' | '<' => (native, order) = (false, c),
            '>' | '!' => (native, order) = (false, '>'),
            _ if found.is_some() => return None,
            'Z' => found = Some(number(chars.next()?, native, true)?),
            _ => found = Some(number(c, native, false)?),
        }
    }
    let dtype = DType::builtin(found?);
    match order {
        '<' => dtype.newbyteorder("<").ok(),
        '>' => dtype.newbyteorder(">").ok(),
        _ => Some(dtype),
    }
}

fn number(letter: char, native: bool, is_complex: bool) -> Option<TypeNum> {
    use TypeNum::*;
    Some(match letter {
        'l' if !native => Int,
        'L' if !native => UInt,
        'q' if !native => Long,
        'Q' if !native => ULong,
        'n' | 'N' | 'g' if !native => return None,
        'f' if is_complex => CFloat,
        'd' if is_complex => CDouble,
        'g' if is_complex => CLongDouble,
        '?' | 'b' | 'B' | 'h' | 'H' | 'i' | 'I' | 'l' | 'L' | 'q' | 'Q' | 'n' | 'N' | 'e' | 'f'
        | 'd' | 'g' => TypeNum::from_char(letter)?,
        _ => return None,
    })
}

/// The dtype for a format string without white space (`_dtype_from_pep3118`). Errors are
/// those of the Python function; [`parse`] wraps them.
pub fn dtype_from_spec(spec: &str) -> Result<DType> {
    let mut stream = Stream { rest: spec, order: '@' };
    Ok(parse_fields(&mut stream, 0)?.0)
}

struct Stream<'a> {
    rest: &'a str,
    order: char,
}

impl<'a> Stream<'a> {
    fn consume(&mut self, text: &str) -> bool {
        match self.rest.strip_prefix(text) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }
    fn consume_until(&mut self, c: char) -> Result<&'a str> {
        let (head, tail) =
            self.rest.split_once(c).ok_or_else(|| Error::value("substring not found"))?;
        self.rest = tail;
        Ok(head)
    }
    fn next(&self) -> Result<char> {
        self.rest.chars().next().ok_or_else(|| Error::index("string index out of range"))
    }
}

/// Type string for a letter; native ones have the sizes of C.
fn type_string(letter: &str, native: bool) -> Option<&'static str> {
    Some(match letter {
        "?" => "?",
        "c" => "S1",
        "b" => "b",
        "B" => "B",
        "h" => "h",
        "H" => "H",
        "i" => "i",
        "I" => "I",
        "l" if native => "l",
        "L" if native => "L",
        "l" => "i",
        "L" => "I",
        "q" if native => "q",
        "Q" if native => "Q",
        "q" => "l",
        "Q" => "L",
        "e" => "e",
        "f" => "f",
        "d" => "d",
        "g" if native => "g",
        "Zf" => "F",
        "Zd" => "D",
        "Zg" if native => "G",
        "s" => "S",
        "w" => "U",
        "O" => "O",
        "x" => "V",
        _ => return None,
    })
}

struct Item {
    name: Option<String>,
    dtype: DType,
    offset: usize,
}

/// Add up sizes. Sums beyond a C `int` are found when the structured dtype is made, after
/// errors in the rest of the text.
fn add(a: usize, b: usize) -> usize {
    a.saturating_add(b).min(isize::MAX as usize / 2)
}

fn check_itemsize(size: usize) -> Result<()> {
    if size > i32::MAX as usize {
        bail!(Value, "integer won't fit into a C int");
    }
    Ok(())
}

/// How deeply structures may be nested, so that the stack suffices. In NumPy Python's recursion
/// limit has the same effect, though only near 1000.
const MAX_DEPTH: usize = 250;

/// Parse up to the end of the text or of the structure, giving the dtype and its alignment.
/// `depth` is the number of structures around this one.
fn parse_fields(stream: &mut Stream, depth: usize) -> Result<(DType, usize)> {
    if depth > MAX_DEPTH {
        bail!(Recursion, "maximum recursion depth exceeded");
    }
    let mut items: Vec<Item> = Vec::new();
    let mut names = HashSet::new();
    let mut offset = 0usize;
    let mut itemsize = 0usize;
    let mut common_alignment = 1usize;
    while !stream.rest.is_empty() {
        if stream.consume("}") {
            break;
        }
        let shape = if stream.consume("(") {
            let text = stream.consume_until(')')?;
            Some(text.split(',').map(parse_int).collect::<Result<Vec<PyInt>>>()?)
        } else {
            None
        };
        if let c @ ('@' | '=' | '<' | '>' | '^' | '!') = stream.next()? {
            stream.rest = &stream.rest[1..];
            stream.order = if c == '!' { '>' } else { c };
        }
        let native = matches!(stream.order, '@' | '^');
        let end = stream.rest.find(|c| !is_digit(c as u32)).unwrap_or(stream.rest.len());
        let (count, rest) = stream.rest.split_at(end);
        stream.rest = rest;
        let mut count = if count.is_empty() { PyInt::from(1i64) } else { parse_int(count)? };

        let mut is_padding = false;
        let (mut value, align);
        if stream.consume("T{") {
            (value, align) = parse_fields(stream, depth + 1)?;
        } else {
            let next = stream.next()?;
            let len = if next == 'Z' {
                next.len_utf8() + stream.rest[1..].chars().next().map_or(0, char::len_utf8)
            } else {
                next.len_utf8()
            };
            let letter = &stream.rest[..len];
            let known = next == 'Z' || type_string(letter, native).is_some();
            if !known {
                return Err(unknown_letter(next, stream.rest));
            }
            // Of `Z` and an unknown letter Python only sees a missing dict entry.
            let code = type_string(letter, native).ok_or_else(|| err!(Key, "{letter}"))?;
            stream.rest = &stream.rest[len..];
            is_padding = letter == "x";
            let dtype: DType = code.parse()?;
            value = if matches!(code, "U" | "S" | "V") {
                let size = std::mem::replace(&mut count, PyInt::from(1i64));
                // Python puts the number into a type string.
                DType::from_tuple(dtype, TupleArg::Int(&size)).map_err(|_| {
                    let order = if native { '=' } else { stream.order };
                    err!(Type, "data type '{order}{code}{size}' not understood")
                })?
            } else {
                dtype
            };
            let swapped = !native && stream.order != '=' && stream.order != NATIVE_ORDER_CHAR;
            if swapped {
                value = value.with_byteorder(ByteOrder::Swapped);
            }
            align = value.alignment();
        }

        // `@` promises that the element starts at an aligned address.
        let mut extra = 0;
        if stream.order == '@' {
            offset = offset.next_multiple_of(align);
            let padding = value.itemsize().next_multiple_of(align) - value.itemsize();
            if padding != 0 {
                let repeats = shape.iter().flatten().try_fold(1i64, |n, d| {
                    // Any overflow stands for "more than one".
                    d.as_i64().map(|d| n.checked_mul(d).unwrap_or(i64::MAX))
                });
                if count.cmp_i64(1).is_gt() || repeats.is_none_or(|n| n > 1) {
                    value = add_trailing_padding(&value, padding)?;
                } else {
                    // The item appears only once, so that the gap can follow later.
                    extra = padding;
                }
            }
            common_alignment = lcm(align, common_alignment);
        }
        if count != PyInt::from(1i64) {
            value = DType::from_tuple(value, TupleArg::Ints(std::slice::from_ref(&count)))?;
        }
        if let Some(shape) = &shape {
            value = DType::from_tuple(value, TupleArg::Ints(shape))?;
        }
        let name = if stream.consume(":") { Some(stream.consume_until(':')?) } else { None };
        let size = value.itemsize();
        if !(is_padding && name.is_none()) {
            if let Some(name) = name
                && !names.insert(name.to_owned())
            {
                bail!(Runtime, "Duplicate field name '{name}' in PEP3118 format");
            }
            items.push(Item { name: name.map(str::to_owned), dtype: value, offset });
        }
        offset = add(add(offset, size), extra);
        itemsize = offset;
    }
    if stream.order == '@' {
        itemsize = offset.next_multiple_of(common_alignment);
    }
    if let [Item { name: None, dtype, offset: 0 }] = &items[..]
        && itemsize == dtype.itemsize()
        && depth == 0
    {
        return Ok((dtype.clone(), common_alignment));
    }
    check_itemsize(itemsize)?;
    let mut next_number = 0;
    let mut b = StructBuilder::new(false);
    for item in items {
        // Fields without a name get the next free one (`_fix_names`).
        let name = item.name.unwrap_or_else(|| {
            loop {
                let name = format!("f{next_number}");
                next_number += 1;
                if !names.contains(&name) {
                    break name;
                }
            }
        });
        b.push_at(&name, None, item.dtype, Some(&PyInt::from(item.offset)))?;
    }
    Ok((b.finish_with(Some(&PyInt::from(itemsize)))?, common_alignment))
}

/// `int(text)` for a dimension.
fn parse_int(text: &str) -> Result<PyInt> {
    let text: Vec<u32> = text.chars().map(u32::from).collect();
    Ok(PyInt::from(int_from_str(&text, 10)?))
}

fn unknown_letter(letter: char, rest: &str) -> Error {
    let what = match letter {
        'u' => "UCS-2 strings",
        '&' => "pointers",
        't' => "bitfields",
        'X' => "function pointers",
        _ => {
            let rest = repr_str(rest);
            return err!(Value, "Unknown PEP 3118 data type specifier {rest}");
        }
    };
    err!(NotImplemented, "Unrepresentable PEP 3118 data type '{letter}' ({what})")
}

/// Same dtype with `padding` unused bytes at the end (`_add_trailing_padding`).
fn add_trailing_padding(value: &DType, padding: usize) -> Result<DType> {
    let size = add(value.itemsize(), padding);
    check_itemsize(size)?;
    let mut b = StructBuilder::new(false);
    match value.fields() {
        None => b.push_at("f0", None, value.clone(), Some(&PyInt::from(0i64)))?,
        Some(fields) => {
            for f in fields {
                let offset = PyInt::from(f.offset);
                b.push_at(&f.name, f.title.clone(), f.dtype.clone(), Some(&offset))?;
            }
        }
    }
    b.finish_with(Some(&PyInt::from(size)))
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a.checked_div(x).map_or(1, |n| n * b)
}
