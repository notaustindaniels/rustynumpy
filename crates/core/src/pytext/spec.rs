//! `format(value, spec)`: CPython's `Python/formatter_unicode.c`.

use num_traits::ToPrimitive;

use super::number::{FloatFlags, FloatStyle, write_float, write_int, write_shortest};
use super::parse::decimal_value;
use super::{FormatArg, Text, code_points, reserve};
use crate::element::c128;
use crate::error::Result;
use crate::{bail, err};

/// `format(value, spec)`, for example `format_spec(&FormatArg::Float(x), "10.3e")`.
///
/// Errors have the type and message of Python's.
pub fn format_spec(v: &FormatArg, spec: &str) -> Result<String> {
    format(v, &code_points(spec))?.into_string()
}

/// [`format_spec`] on code points, for text with lone surrogates.
pub fn format_spec_u32(v: &FormatArg, spec: &[u32]) -> Result<Vec<u32>> {
    format(v, spec)?.into_code_points()
}

fn format(v: &FormatArg, spec: &[u32]) -> Result<Text> {
    let mut out = Text::default();
    if spec.is_empty() {
        v.write_str(&mut out)?;
        return Ok(out);
    }
    let name = v.type_name();
    match v {
        FormatArg::Int(_) | FormatArg::Bool(_) => {
            let i = v.as_int().expect("matched above");
            let spec = Spec::parse(spec, name, 'd', Align::Right)?;
            match spec.ascii_type() {
                b'b' | b'c' | b'd' | b'o' | b'x' | b'X' | b'n' => format_int(&mut out, &i, &spec)?,
                b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'%' => {
                    format_float(&mut out, int_to_float(&i)?, &spec)?
                }
                _ => return unknown_type(&spec, name),
            }
        }
        FormatArg::Float(x) => {
            let spec = Spec::parse(spec, name, '\0', Align::Right)?;
            match spec.ascii_type() {
                0 | b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'n' | b'%' => {
                    format_float(&mut out, *x, &spec)?
                }
                _ => return unknown_type(&spec, name),
            }
        }
        FormatArg::Complex(z) => {
            let spec = Spec::parse(spec, name, '\0', Align::Right)?;
            match spec.ascii_type() {
                0 | b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'n' => {
                    format_complex(&mut out, *z, &spec)?
                }
                _ => return unknown_type(&spec, name),
            }
        }
        FormatArg::Str(s) => {
            let spec = Spec::parse(spec, name, 's', Align::Left)?;
            match spec.ascii_type() {
                b's' => format_str(&mut out, s, &spec)?,
                _ => return unknown_type(&spec, name),
            }
        }
        FormatArg::Bytes(_) | FormatArg::Object { .. } => {
            bail!(Type, "unsupported format string passed to {name}.__format__")
        }
    }
    Ok(out)
}

/// `float(i)`
pub(super) fn int_to_float(i: &num_bigint::BigInt) -> Result<f64> {
    match i.to_f64() {
        Some(v) if v.is_finite() => Ok(v),
        _ => bail!(Overflow, "int too large to convert to float"),
    }
}

fn unknown_type(spec: &Spec, name: &str) -> Result<Text> {
    bail!(Value, "Unknown format code '{}' for object of type '{name}'", show(spec.kind))
}

/// A character of the format in an error message.
fn show(c: u32) -> String {
    match c {
        0x21..0x80 => (c as u8 as char).to_string(),
        _ => format!("\\x{c:x}"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Align {
    Left,
    Right,
    Center,
    /// Fill between the sign and the digits.
    AfterSign,
}

impl Align {
    fn from_code_point(c: u32) -> Option<Align> {
        Some(match char::from_u32(c)? {
            '<' => Align::Left,
            '>' => Align::Right,
            '^' => Align::Center,
            '=' => Align::AfterSign,
            _ => return None,
        })
    }
}

/// `[[fill]align][sign][z][#][0][width][grouping][.precision][type]`
struct Spec {
    fill: u32,
    align: Align,
    /// `+`, `-` or space, or 0.
    sign: u8,
    no_negative_zero: bool,
    alternate: bool,
    width: Option<usize>,
    /// `,` or `_`, or 0.
    separator: u8,
    precision: Option<usize>,
    kind: u32,
}

impl Spec {
    fn parse(text: &[u32], type_name: &str, default_type: char, align: Align) -> Result<Spec> {
        let mut spec = Spec {
            fill: ' ' as u32,
            align,
            sign: 0,
            no_negative_zero: false,
            alternate: false,
            width: None,
            separator: 0,
            precision: None,
            kind: default_type as u32,
        };
        let mut rest = text;
        let accept = |rest: &mut &[u32], c: char| match rest.split_first() {
            Some((&first, tail)) if first == c as u32 => {
                *rest = tail;
                true
            }
            _ => false,
        };

        let (mut has_fill, mut has_align) = (false, false);
        if let [fill, align, tail @ ..] = rest
            && let Some(align) = Align::from_code_point(*align)
        {
            (spec.fill, spec.align, rest) = (*fill, align, tail);
            (has_fill, has_align) = (true, true);
        } else if let [align, tail @ ..] = rest
            && let Some(align) = Align::from_code_point(*align)
        {
            (spec.align, rest) = (align, tail);
            has_align = true;
        }

        for sign in ['+', '-', ' '] {
            if accept(&mut rest, sign) {
                spec.sign = sign as u8;
                break;
            }
        }
        spec.no_negative_zero = accept(&mut rest, 'z');
        spec.alternate = accept(&mut rest, '#');
        if !has_fill && accept(&mut rest, '0') {
            spec.fill = '0' as u32;
            if !has_align && align == Align::Right {
                spec.align = Align::AfterSign;
            }
        }

        spec.width = parse_integer(&mut rest)?;
        if accept(&mut rest, ',') {
            spec.separator = b',';
        }
        if accept(&mut rest, '_') {
            if spec.separator != 0 {
                bail!(Value, "Cannot specify both ',' and '_'.");
            }
            spec.separator = b'_';
        }
        if spec.separator == b'_' && accept(&mut rest, ',') {
            bail!(Value, "Cannot specify both ',' and '_'.");
        }

        if accept(&mut rest, '.') {
            spec.precision = parse_integer(&mut rest)?;
            if spec.precision.is_none() {
                bail!(Value, "Format specifier missing precision");
            }
        }

        match rest {
            [] => {}
            [kind] => spec.kind = *kind,
            _ => {
                // Error messages cannot hold lone surrogates.
                let shown: String = text
                    .iter()
                    .map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect();
                bail!(Value, "Invalid format specifier '{shown}' for object of type '{type_name}'")
            }
        }

        if spec.separator != 0 {
            match spec.ascii_type() {
                0 | b'd' | b'e' | b'f' | b'g' | b'E' | b'G' | b'%' | b'F' => {}
                b'b' | b'o' | b'x' | b'X' if spec.separator == b'_' => {}
                _ => bail!(
                    Value,
                    "Cannot specify '{}' with '{}'.",
                    spec.separator as char,
                    show(spec.kind)
                ),
            }
        }
        Ok(spec)
    }

    /// The type, or a byte that is not a type for anything but ASCII.
    fn ascii_type(&self) -> u8 {
        u8::try_from(self.kind).unwrap_or(0xff)
    }

    /// Sign to print in front of a number.
    fn sign_for(&self, negative: bool) -> Option<u8> {
        match self.sign {
            _ if negative => Some(b'-'),
            sign @ (b'+' | b' ') => Some(sign),
            _ => None,
        }
    }

    fn float_flags(&self) -> FloatFlags {
        FloatFlags {
            alternate: self.alternate,
            no_negative_zero: self.no_negative_zero,
            upper: matches!(self.ascii_type(), b'E'..=b'G'),
            ..FloatFlags::default()
        }
    }

    /// Precision of a float, which C stores in an `int`.
    fn float_precision(&self) -> Result<Option<u32>> {
        match self.precision {
            Some(n) if n > i32::MAX as usize => bail!(Value, "precision too big"),
            n => Ok(n.map(|n| n as u32)),
        }
    }

    /// Spaces to the left and right of something `len` characters long.
    fn padding(&self, len: usize) -> (usize, usize) {
        let total = self.width.unwrap_or(0).saturating_sub(len);
        match self.align {
            Align::Right => (total, 0),
            Align::Center => (total / 2, total - total / 2),
            Align::Left | Align::AfterSign => (0, total),
        }
    }
}

/// A run of decimal digits, `None` if there is none.
fn parse_integer(rest: &mut &[u32]) -> Result<Option<usize>> {
    let mut value = None;
    while let Some((&c, tail)) = rest.split_first()
        && let Some(digit) = decimal_value(c)
    {
        value = value
            .unwrap_or(0usize)
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit as usize))
            .filter(|&v| v <= isize::MAX as usize)
            .map(Some)
            .ok_or_else(|| err!(Value, "Too many decimal digits in format string"))?;
        *rest = tail;
    }
    Ok(value)
}

/// A number without its sign: `<prefix><digits>[.<rest>]`, where only the digits are grouped.
struct Body<'a> {
    sign: Option<u8>,
    prefix: &'a [u8],
    digits: &'a [u8],
    rest: &'a [u8],
}

impl<'a> Body<'a> {
    /// Split the text of a float; infinities and NaN have no digits.
    fn from_float(text: &'a [u8], spec: &Spec) -> Self {
        let negative = text.first() == Some(&b'-');
        let text = &text[negative as usize..];
        let digits = text.iter().take_while(|c| c.is_ascii_digit()).count();
        let (digits, rest) = text.split_at(digits);
        Body { sign: spec.sign_for(negative), prefix: b"", digits, rest }
    }

    /// Append with grouping, padding and fill.
    fn write(&self, out: &mut Text, spec: &Spec) -> Result<()> {
        let others = self.sign.is_some() as usize + self.prefix.len() + self.rest.len();
        let zero_fill = spec.fill == '0' as u32 && spec.align == Align::AfterSign;
        let min_width = if zero_fill { spec.width.unwrap_or(0).saturating_sub(others) } else { 0 };
        let mut buffer = Vec::new();
        let digits = if self.digits.is_empty() || spec.separator == 0 && min_width == 0 {
            self.digits
        } else {
            let group = match spec.ascii_type() {
                _ if spec.separator == 0 => usize::MAX,
                b'b' | b'o' | b'x' | b'X' => 4,
                _ => 3,
            };
            group_digits(&mut buffer, self.digits, min_width, spec.separator, group)?;
            &buffer
        };

        let len = others + digits.len();
        let (left, right) = spec.padding(len);
        let after_sign = if spec.align == Align::AfterSign { right } else { 0 };
        out.fill(spec.fill, left)?;
        reserve(&mut out.0, digits.len() + self.prefix.len() + self.rest.len() + 1)?;
        out.0.extend(self.sign);
        out.0.extend_from_slice(self.prefix);
        out.fill(spec.fill, after_sign)?;
        reserve(&mut out.0, digits.len() + self.rest.len())?;
        out.0.extend_from_slice(digits);
        out.0.extend_from_slice(self.rest);
        out.fill(spec.fill, right - after_sign)
    }
}

/// `_PyUnicode_InsertThousandsGrouping`: separate groups of `group` digits, adding zeros on
/// the left until the result, separators included, has at least `min_width` characters.
fn group_digits(
    out: &mut Vec<u8>,
    digits: &[u8],
    min_width: usize,
    separator: u8,
    group: usize,
) -> Result<()> {
    reserve(out, min_width.max(digits.len() + digits.len() / group.min(3)).saturating_add(1))?;
    // From right to left.
    let mut digits = digits.iter().rev();
    let mut missing = min_width;
    loop {
        let len = group.min(digits.len().max(missing)).max(1);
        for _ in 0..len {
            out.push(digits.next().copied().unwrap_or(b'0'));
        }
        missing = missing.saturating_sub(len);
        if digits.len() == 0 && missing == 0 {
            break;
        }
        missing = missing.saturating_sub(1);
        out.push(separator);
    }
    out.reverse();
    Ok(())
}

fn format_int(out: &mut Text, i: &num_bigint::BigInt, spec: &Spec) -> Result<()> {
    if spec.precision.is_some() {
        bail!(Value, "Precision not allowed in integer format specifier");
    }
    if spec.no_negative_zero {
        bail!(Value, "Negative zero coercion (z) not allowed in integer format specifier");
    }
    let kind = spec.ascii_type();
    if kind == b'c' {
        if spec.sign != 0 {
            bail!(Value, "Sign not allowed with integer format specifier 'c'");
        }
        if spec.alternate {
            bail!(Value, "Alternate form (#) not allowed with integer format specifier 'c'");
        }
        let Some(c) = i.to_i64() else {
            bail!(Overflow, "Python int too large to convert to C long");
        };
        if !(0..=0x10ffff).contains(&c) {
            bail!(Overflow, "%c arg not in range(0x110000)");
        }
        // `=` pads on the left: there is no sign.
        let (left, right) = spec.padding(1);
        let (left, right) = if spec.align == Align::AfterSign { (right, 0) } else { (left, right) };
        out.fill(spec.fill, left)?;
        out.push(c as u32);
        return out.fill(spec.fill, right);
    }

    let (base, prefix): (u32, &[u8]) = match kind {
        b'b' => (2, b"0b"),
        b'o' => (8, b"0o"),
        b'x' => (16, b"0x"),
        b'X' => (16, b"0X"),
        _ => (10, b""),
    };
    let mut text = Vec::new();
    write_int(&mut text, i, base)?;
    if kind == b'X' {
        text.make_ascii_uppercase();
    }
    let negative = text[0] == b'-';
    Body {
        sign: spec.sign_for(negative),
        prefix: if spec.alternate { prefix } else { b"" },
        digits: &text[negative as usize..],
        rest: b"",
    }
    .write(out, spec)
}

/// Write a float as its type and precision demand. `add_dot_0` is for types that are not
/// given, which only complex numbers print without a point.
fn write_by_type(out: &mut Vec<u8>, v: f64, spec: &Spec, add_dot_0: bool) -> Result<()> {
    let flags = spec.float_flags();
    let precision = spec.float_precision()?;
    let kind = spec.ascii_type();
    if kind == 0 {
        let flags = FloatFlags { add_dot_0, ..flags };
        return match precision {
            None => {
                write_shortest(out, v, flags);
                Ok(())
            }
            Some(n) => write_float(out, v, FloatStyle::General, n, flags),
        };
    }
    let style = match kind.to_ascii_lowercase() {
        b'e' => FloatStyle::Exponent,
        b'f' | b'%' => FloatStyle::Fixed,
        _ => FloatStyle::General,
    };
    let v = if kind == b'%' { v * 100.0 } else { v };
    write_float(out, v, style, precision.unwrap_or(6), flags)?;
    if kind == b'%' {
        out.push(b'%');
    }
    Ok(())
}

fn format_float(out: &mut Text, v: f64, spec: &Spec) -> Result<()> {
    if spec.width.is_none() && spec.separator == 0 && matches!(spec.sign, 0 | b'-') {
        return write_by_type(&mut out.0, v, spec, true);
    }
    let mut text = Vec::new();
    write_by_type(&mut text, v, spec, true)?;
    Body::from_float(&text, spec).write(out, spec)
}

fn format_complex(out: &mut Text, z: c128, spec: &Spec) -> Result<()> {
    spec.float_precision()?;
    if spec.fill == '0' as u32 {
        bail!(Value, "Zero padding is not allowed in complex format specifier");
    }
    if spec.align == Align::AfterSign {
        bail!(Value, "'=' alignment flag is not allowed in complex format specifier");
    }
    // Without a type the result looks like `str(z)`.
    let bare = spec.ascii_type() == 0;
    let skip_real = bare && z.re == 0.0 && z.re.is_sign_positive();

    let (mut re, mut im) = (Vec::new(), Vec::new());
    write_by_type(&mut re, z.re, spec, false)?;
    write_by_type(&mut im, z.im, spec, false)?;

    let part = Spec { width: None, align: Align::Left, ..*spec };
    let mut text = Text::default();
    if bare && !skip_real {
        text.0.push(b'(');
    }
    if skip_real {
        Body::from_float(&im, &part).write(&mut text, &part)?;
    } else {
        Body::from_float(&re, &part).write(&mut text, &part)?;
        let signed = Spec { sign: b'+', ..part };
        Body::from_float(&im, &signed).write(&mut text, &signed)?;
    }
    text.0.push(b'j');
    if bare && !skip_real {
        text.0.push(b')');
    }

    let (left, right) = spec.padding(text.0.len());
    out.fill(spec.fill, left)?;
    out.0.append(&mut text.0);
    out.fill(spec.fill, right)
}

fn format_str(out: &mut Text, s: &[u32], spec: &Spec) -> Result<()> {
    match spec.sign {
        0 => {}
        b' ' => bail!(Value, "Space not allowed in string format specifier"),
        _ => bail!(Value, "Sign not allowed in string format specifier"),
    }
    if spec.no_negative_zero {
        bail!(Value, "Negative zero coercion (z) not allowed in string format specifier");
    }
    if spec.alternate {
        bail!(Value, "Alternate form (#) not allowed in string format specifier");
    }
    if spec.align == Align::AfterSign {
        bail!(Value, "'=' alignment not allowed in string format specifier");
    }
    let s = &s[..spec.precision.unwrap_or(s.len()).min(s.len())];
    let (left, right) = spec.padding(s.len());
    out.fill(spec.fill, left)?;
    out.extend(s);
    out.fill(spec.fill, right)
}
