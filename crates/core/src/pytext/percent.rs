//! `format % args`: `PyUnicode_Format` of CPython's `Objects/unicodeobject.c`.

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Signed, ToPrimitive};

use super::number::{FloatFlags, FloatStyle, write_float, write_int};
use super::spec::int_to_float;
use super::{FormatArg, Text, code_points, push_escape, reserve};
use crate::error::Result;
use crate::{bail, err};

/// `fmt % args`, where `args` is a tuple. For example
/// `percent_format("%10.5f", &[FormatArg::Float(x)])`.
///
/// Errors have the type and message of Python's.
pub fn percent_format(fmt: &str, args: &[FormatArg]) -> Result<String> {
    format(&code_points(fmt), args)?.into_string()
}

/// [`percent_format`] on code points, for text with lone surrogates.
pub fn percent_format_u32(fmt: &[u32], args: &[FormatArg]) -> Result<Vec<u32>> {
    format(fmt, args)?.into_code_points()
}

/// One conversion: `%[flags][width][.precision][length]type`
#[derive(Default)]
struct Conversion {
    left: bool,
    sign: bool,
    blank: bool,
    alternate: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
    kind: u32,
}

/// Position in the format string.
struct Reader<'a> {
    fmt: &'a [u32],
    at: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Result<u32> {
        let c = self.fmt.get(self.at).ok_or_else(|| err!(Value, "incomplete format"))?;
        self.at += 1;
        Ok(*c)
    }

    /// The number that starts with `c`; also returns the character after it.
    fn number(&mut self, mut c: u32, max: usize, message: &str) -> Result<(usize, u32)> {
        let mut value = 0usize;
        while let Some(digit) = char::from_u32(c).and_then(|c| c.to_digit(10)) {
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit as usize))
                .filter(|&v| v <= max)
                .ok_or_else(|| err!(Value, "{message}"))?;
            c = self.next()?;
        }
        Ok((value, c))
    }
}

struct Args<'a, 'b> {
    args: &'b [FormatArg<'a>],
}

impl<'a, 'b> Args<'a, 'b> {
    fn next(&mut self) -> Result<&'b FormatArg<'a>> {
        let Some((first, rest)) = self.args.split_first() else {
            bail!(Type, "not enough arguments for format string");
        };
        self.args = rest;
        Ok(first)
    }

    /// The value for a `*`.
    fn next_int(&mut self) -> Result<BigInt> {
        self.next()?.as_int().ok_or_else(|| err!(Type, "* wants int"))
    }
}

fn format(fmt: &[u32], args: &[FormatArg]) -> Result<Text> {
    let mut out = Text::default();
    let mut args = Args { args };
    let mut reader = Reader { fmt, at: 0 };
    while reader.at < fmt.len() {
        let rest = &fmt[reader.at..];
        let plain = rest.iter().position(|&c| c == '%' as u32).unwrap_or(rest.len());
        out.extend(&rest[..plain]);
        reader.at += plain;
        if reader.at < fmt.len() {
            reader.at += 1;
            // Only a bare `%%` is a percent sign, `%5%` is an error.
            if fmt.get(reader.at) == Some(&('%' as u32)) {
                reader.at += 1;
                out.0.push(b'%');
            } else {
                let conversion = parse_conversion(&mut reader, &mut args)?;
                convert(&mut out, &conversion, args.next()?, reader.at)?;
            }
        }
    }
    if !args.args.is_empty() {
        bail!(Type, "not all arguments converted during string formatting");
    }
    Ok(out)
}

fn parse_conversion(reader: &mut Reader, args: &mut Args) -> Result<Conversion> {
    let mut spec = Conversion::default();
    let mut c = reader.next()?;
    if c == '(' as u32 {
        bail!(Type, "format requires a mapping");
    }
    loop {
        match char::from_u32(c) {
            Some('-') => spec.left = true,
            Some('+') => spec.sign = true,
            Some(' ') => spec.blank = true,
            Some('#') => spec.alternate = true,
            Some('0') => spec.zero = true,
            _ => break,
        }
        c = reader.next()?;
    }

    if c == '*' as u32 {
        let width = args.next_int()?;
        let Some(width) = width.to_i64() else {
            bail!(Overflow, "Python int too large to convert to C ssize_t");
        };
        spec.left |= width < 0;
        // In C the smallest width stays negative, which means no width.
        spec.width = width.wrapping_abs().max(0) as usize;
        c = reader.next()?;
    } else {
        (spec.width, c) = reader.number(c, isize::MAX as usize, "width too big")?;
    }

    if c == '.' as u32 {
        c = reader.next()?;
        if c == '*' as u32 {
            let precision = args.next_int()?;
            let Some(precision) = precision.to_i32() else {
                bail!(Overflow, "Python int too large to convert to C int");
            };
            spec.precision = Some(precision.max(0) as usize);
            c = reader.next()?;
        } else {
            let (precision, next) = reader.number(c, i32::MAX as usize, "precision too big")?;
            spec.precision = Some(precision);
            c = next;
        }
    }

    // C length modifiers mean nothing.
    if matches!(char::from_u32(c), Some('h' | 'l' | 'L')) {
        c = reader.next()?;
    }
    spec.kind = c;
    Ok(spec)
}

fn convert(out: &mut Text, spec: &Conversion, arg: &FormatArg, end: usize) -> Result<()> {
    let kind = u8::try_from(spec.kind).unwrap_or(0);
    let mut text = Text::default();
    let mut numeric = true;
    match kind {
        b's' | b'r' | b'a' => {
            numeric = false;
            match kind {
                b's' => arg.write_str(&mut text)?,
                b'r' => arg.write_repr(&mut text)?,
                _ => {
                    let mut repr = Text::default();
                    arg.write_repr(&mut repr)?;
                    for c in repr.into_code_points()? {
                        if c < 0x80 { text.0.push(c as u8) } else { push_escape(&mut text.0, c) }
                    }
                }
            }
            if let Some(precision) = spec.precision {
                truncate(&mut text, precision);
            }
        }
        b'i' | b'd' | b'u' | b'o' | b'x' | b'X' => write_integer(&mut text, spec, kind, arg)?,
        b'e' | b'E' | b'f' | b'F' | b'g' | b'G' => {
            let v = match arg {
                FormatArg::Float(v) => *v,
                _ => match arg.as_int() {
                    Some(i) => int_to_float(&i)?,
                    None => bail!(Type, "must be real number, not {}", arg.type_name()),
                },
            };
            let style = match kind.to_ascii_lowercase() {
                b'e' => FloatStyle::Exponent,
                b'f' => FloatStyle::Fixed,
                _ => FloatStyle::General,
            };
            let flags = FloatFlags {
                alternate: spec.alternate,
                upper: kind.is_ascii_uppercase(),
                ..FloatFlags::default()
            };
            write_float(&mut text.0, v, style, spec.precision.unwrap_or(6) as u32, flags)?;
        }
        b'c' => {
            numeric = false;
            text.push(character(arg)?);
        }
        _ => {
            let shown = if (31..=126).contains(&spec.kind) { spec.kind as u8 as char } else { '?' };
            bail!(
                Value,
                "unsupported format character '{shown}' ({:#x}) at index {}",
                spec.kind,
                end - 1
            )
        }
    }
    write_padded(out, spec, &text, numeric)
}

/// Keep the first `count` characters.
fn truncate(text: &mut Text, count: usize) {
    let starts = text.0.iter().enumerate().filter(|&(_, &b)| b & 0xc0 != 0x80);
    if let Some((end, _)) = starts.map(|(i, b)| (i, *b)).nth(count) {
        text.0.truncate(end);
    }
}

fn write_padded(out: &mut Text, spec: &Conversion, text: &Text, numeric: bool) -> Result<()> {
    let mut body = &text.0[..];
    let mut sign = None;
    let mut prefix: &[u8] = b"";
    if numeric {
        if let [first @ (b'-' | b'+'), rest @ ..] = body {
            (sign, body) = (Some(*first), rest);
        } else if spec.sign {
            sign = Some(b'+');
        } else if spec.blank {
            sign = Some(b' ');
        }
        if spec.alternate && matches!(spec.kind as u8, b'x' | b'X' | b'o') {
            (prefix, body) = body.split_at(2);
        }
    }
    let len = if numeric { body.len() } else { body.iter().filter(|&&b| b & 0xc0 != 0x80).count() };
    let padding = spec.width.saturating_sub(len + sign.is_some() as usize + prefix.len());
    // Zeros go between sign and digits, spaces in front of the sign.
    let zeros = numeric && spec.zero && !spec.left;
    reserve(&mut out.0, padding.saturating_add(text.0.len() + 1))?;
    if !zeros && !spec.left {
        out.fill(' ' as u32, padding)?;
    }
    out.0.extend(sign);
    out.0.extend_from_slice(prefix);
    if zeros {
        out.fill('0' as u32, padding)?;
    }
    out.0.extend_from_slice(body);
    if spec.left {
        out.fill(' ' as u32, padding)?;
    }
    Ok(())
}

/// `%d`, `%i`, `%u`, `%o`, `%x` and `%X`, with sign and, if asked for, prefix.
fn write_integer(out: &mut Text, spec: &Conversion, kind: u8, arg: &FormatArg) -> Result<()> {
    let based = matches!(kind, b'o' | b'x' | b'X');
    let value = match (arg, arg.as_int()) {
        (_, Some(i)) => i,
        (FormatArg::Float(v), _) if !based => match BigInt::from_f64(*v) {
            Some(i) => i,
            None if v.is_nan() => bail!(Value, "cannot convert float NaN to integer"),
            None => bail!(Overflow, "cannot convert float infinity to integer"),
        },
        _ => {
            let wanted = if based { "an integer" } else { "a real number" };
            bail!(Type, "%{} format: {wanted} is required, not {}", kind as char, arg.type_name())
        }
    };
    if spec.precision.is_some_and(|precision| precision > i32::MAX as usize - 3) {
        bail!(Overflow, "precision too large");
    }
    let (base, prefix): (u32, &[u8]) = match kind {
        b'o' => (8, b"0o"),
        b'x' => (16, b"0x"),
        b'X' => (16, b"0X"),
        _ => (10, b""),
    };
    let mut digits = Vec::new();
    write_int(&mut digits, &value.abs(), base)?;
    if kind == b'X' {
        digits.make_ascii_uppercase();
    }
    if value.is_negative() {
        out.0.push(b'-');
    }
    if spec.alternate {
        out.0.extend_from_slice(prefix);
    }
    let zeros = spec.precision.unwrap_or(0).saturating_sub(digits.len());
    reserve(&mut out.0, zeros + digits.len())?;
    out.fill('0' as u32, zeros)?;
    out.0.append(&mut digits);
    Ok(())
}

/// `%c`: a string of length one or a code point.
fn character(arg: &FormatArg) -> Result<u32> {
    if let FormatArg::Str(s) = arg {
        if let [c] = s {
            return Ok(*c);
        }
    } else if let Some(i) = arg.as_int() {
        return match i.to_u32() {
            Some(c) if c <= 0x10ffff => Ok(c),
            _ => bail!(Overflow, "%c arg not in range(0x110000)"),
        };
    }
    bail!(Type, "%c requires int or char")
}
