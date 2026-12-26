//! The operator `%` of Python's strings.

use crate::args::Operand;
use crate::error::Result;
use crate::text::{characters, from_characters, read_all, to_string, unencodable};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, Kind, Value, calls, complex128, dtype};
use rustynumpy_core as engine;
use rustynumpy_core::format::scalar::{Conversion, ascii_format, bytes_str};
use rustynumpy_core::{Error, ErrorKind};
use std::cell::OnceCell;
use std::collections::BTreeMap;

/// The values that [`mod_`] puts into strings: an array or a number, or a tuple with one of these
/// for each placeholder.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be put into strings",
    label = "expected an array, a number, or a tuple with one of these for each placeholder"
)]
pub trait Values {
    #[doc(hidden)]
    fn values(&self) -> Given<'_>;
}

#[doc(hidden)]
#[derive(Debug)]
pub enum Given<'a> {
    One(Operand<'a>),
    Tuple(Vec<Operand<'a>>),
}

#[diagnostic::do_not_recommend]
impl<T: Value + ?Sized> Values for T {
    fn values(&self) -> Given<'_> {
        Given::One(self.value())
    }
}

macro_rules! tuples {
    ($($($name:ident)+;)*) => {$(
        impl<$($name: Value),+> Values for ($($name,)+) {
            #[allow(non_snake_case)]
            fn values(&self) -> Given<'_> {
                let ($($name,)+) = self;
                Given::Tuple(vec![$($name.value()),+])
            }
        }
    )*};
}

tuples! {
    A;
    A B;
    A B C;
    A B C D;
    A B C D E;
    A B C D E F;
    A B C D E F G;
    A B C D E F G H;
}

/// `np.strings.mod(a, values)`: puts values into strings, like Python's operator `%`.
///
/// ```
/// # use rustynumpy as np;
/// use np::strings::mod_;
/// assert_eq!(mod_("%.2f", [1.0, 2.345])?, ["1.00", "2.35"]);
/// assert_eq!(mod_(["%d apples", "%d pears"], [3, 4])?, ["3 apples", "4 pears"]);
///
/// let (names, ages) = (np::array(["Ada", "Alan"]), np::array([36, 41]));
/// assert_eq!(mod_("%-5s|%4d", (&names, &ages))?, ["Ada  |  36", "Alan |  41"]);
/// assert_eq!(mod_("%05.1f%%", 12.34)?, "012.3%");
/// # Ok::<(), np::Error>(())
/// ```
///
/// A placeholder begins with `%`. After it come, if they are needed:
/// - `(name)`: the field of a structured array that has the value;
/// - `-` to align to the left, `0` to fill up with zeros, `+` or a space for a sign of positive
///   numbers, `#` for a prefix like `0x`;
/// - the smallest width, and `.` and a precision. `*` takes them from the values.
///
/// The last character says what the value is: `d` an integer, `f`, `e` and `g` a float (`F`, `E`
/// and `G` with uppercase letters), `x`, `X` and `o` an integer with base 16 or 8, `s` anything as
/// text, and `c` a single character. `%%` is a percent sign.
///
/// In NumPy, more than one placeholder needs an array of tuples, which are Python objects. `%r` and
/// `%a` are missing here.
///
/// # Errors
/// If the first argument are no strings, a placeholder is wrong or does not fit to the value, there
/// are not as many values as placeholders, or the shapes do not fit together.
#[track_caller]
pub fn mod_(a: impl ArrayLike, values: impl Values) -> Result<Array> {
    Ok(filled(&a.asarray(), values.values())?)
}

fn filled(a: &ArrayView<'_>, values: Given<'_>) -> engine::Result<Array> {
    let (values, is_tuple) = match values {
        Given::One(value) => (vec![value.into_view()], false),
        Given::Tuple(values) => (values.into_iter().map(Operand::into_view).collect(), true),
    };
    let arrays: Vec<_> = std::iter::once(a).chain(&values).collect();
    let shape = calls::broadcast_shape(&arrays)?;
    let templates = characters(&calls::broadcast_to(a, &shape)?)?;
    let columns = values
        .iter()
        .map(|value| calls::broadcast_to(value, &shape));
    let columns = columns.collect::<engine::Result<_>>()?;
    let kind = a.dtype().kind();
    let templates = templates.iter().map(|template| &template[..]);
    let mut texts = fill_all(templates, kind == Kind::Bytes, columns, is_tuple)?;
    if kind == Kind::String {
        // NumPy makes strings of a fixed width first, which lose the zeros at the end.
        for text in &mut texts {
            let end = text.iter().rposition(|&code| code != 0);
            text.truncate(end.map_or(0, |i| i + 1));
        }
    }
    // Without any strings, the dtype stays the same.
    let length = texts.is_empty().then(|| match kind {
        Kind::Bytes => a.itemsize(),
        _ => a.itemsize() / 4,
    });
    from_characters(&texts, kind, length, &shape)
}

/// `format % row` for each row of a table with these columns.
pub(crate) fn format_rows(
    format: &str,
    columns: Vec<ArrayView<'_>>,
) -> engine::Result<Vec<String>> {
    let rows = columns.first().map_or(0, |column| column.size());
    let template: Vec<u32> = format.chars().map(u32::from).collect();
    let texts = fill_all(
        std::iter::repeat_n(&template[..], rows),
        false,
        columns,
        true,
    )?;
    texts.iter().map(|text| to_string(text)).collect()
}

/// Puts the elements of the arrays into the strings. `is_tuple` says whether this is
/// `template % (a, b)` rather than `template % a`.
fn fill_all<'a>(
    templates: impl ExactSizeIterator<Item = &'a [u32]>,
    is_bytes: bool,
    columns: Vec<ArrayView<'_>>,
    is_tuple: bool,
) -> engine::Result<Vec<Vec<u32>>> {
    let columns = columns.into_iter().map(Column::new);
    let mut values = Arguments {
        columns: columns.collect::<engine::Result<_>>()?,
        is_tuple,
        fields: BTreeMap::new(),
        row: 0,
        next: 0,
    };
    let mut texts = Vec::with_capacity(templates.len());
    for (row, template) in templates.enumerate() {
        (values.row, values.next) = (row, 0);
        let mut template = Template {
            chars: template,
            position: 0,
            is_bytes,
            result: Vec::with_capacity(template.len()),
        };
        template.fill(&mut values)?;
        texts.push(template.result);
    }
    Ok(texts)
}

/// The elements of one of the arrays with values.
struct Column<'a> {
    array: ArrayView<'a>,
    items: Items,
    /// The elements as text, for `%s`.
    texts: OnceCell<Vec<Vec<u32>>>,
}

enum Items {
    Bool(Vec<bool>),
    Int(Vec<i128>),
    Float(Vec<f64>),
    Complex(Vec<complex128>),
    Text(Vec<Vec<u32>>),
    Bytes(Vec<Vec<u32>>),
    /// Dates, and elements with fields.
    Other,
}

impl<'a> Column<'a> {
    fn new(array: ArrayView<'a>) -> engine::Result<Column<'a>> {
        let items = match array.dtype().kind() {
            Kind::Bool => Items::Bool(array.to_vec()?),
            Kind::SignedInteger => Items::Int(array.iter::<i64>()?.map(i128::from).collect()),
            Kind::UnsignedInteger => Items::Int(array.iter::<u64>()?.map(i128::from).collect()),
            Kind::Float => Items::Float(array.cast_to(dtype::float64.engine())?.to_vec()?),
            Kind::Complex => Items::Complex(array.cast_to(dtype::complex128.engine())?.to_vec()?),
            Kind::Str | Kind::String => Items::Text(characters(&array)?),
            Kind::Bytes => Items::Bytes(characters(&array)?),
            _ => Items::Other,
        };
        Ok(Column {
            array,
            items,
            texts: OnceCell::new(),
        })
    }

    /// The class of the elements in Python.
    fn class(&self) -> String {
        let dtype = self.array.dtype();
        match dtype.kind() {
            Kind::Str => "numpy.str_".to_owned(),
            Kind::String => "str".to_owned(),
            Kind::Bytes => "numpy.bytes_".to_owned(),
            Kind::Datetime => "numpy.datetime64".to_owned(),
            Kind::Timedelta => "numpy.timedelta64".to_owned(),
            Kind::Void => "numpy.void".to_owned(),
            _ => format!("numpy.{}", dtype.name()),
        }
    }

    /// What `str` makes of the elements.
    fn texts(&self) -> engine::Result<&[Vec<u32>]> {
        if let Items::Text(texts) = &self.items {
            return Ok(texts);
        }
        if let Some(texts) = self.texts.get() {
            return Ok(texts);
        }
        let codes = |text: String| text.chars().map(u32::from).collect();
        let texts = match &self.items {
            Items::Bytes(items) => {
                let texts = items.iter().map(|item| codes(bytes_str(&to_bytes(item))));
                texts.collect()
            }
            Items::Other => {
                let items = self.array.ravel()?;
                let text = |i| Ok(codes(items.get(i)?.to_string()));
                (0..items.size()).map(text).collect::<engine::Result<_>>()?
            }
            _ => read_all(&self.array)?.into_iter().map(codes).collect(),
        };
        Ok(self.texts.get_or_init(|| texts))
    }

    /// A value for `%f` and the like.
    fn float(&self, row: usize, is_bytes: bool) -> engine::Result<f64> {
        match &self.items {
            Items::Bool(items) => Ok(items[row].into()),
            Items::Int(items) => Ok(items[row] as f64),
            Items::Float(items) => Ok(items[row]),
            Items::Complex(items) => Ok(real_part(items[row])),
            _ if is_bytes => Err(Error::type_(format!(
                "float argument required, not {}",
                self.class()
            ))),
            _ => Err(Error::type_(format!(
                "must be real number, not {}",
                self.class()
            ))),
        }
    }

    /// The digits of a value for `%d`, `%i` or `%u`, and whether it is negative.
    fn decimal(&self, row: usize, conversion: char) -> engine::Result<(String, bool)> {
        let float = match &self.items {
            Items::Bool(items) => return Ok((u8::from(items[row]).to_string(), false)),
            Items::Int(items) => return Ok(self::digits(items[row], 'd')),
            Items::Float(items) => items[row],
            Items::Complex(items) => real_part(items[row]),
            _ => {
                return Err(Error::type_(format!(
                    "%{conversion} format: a real number is required, not {}",
                    self.class()
                )));
            }
        };
        if float.is_nan() {
            return Err(Error::value("cannot convert float NaN to integer"));
        }
        if float.is_infinite() {
            return Err(Error::overflow("cannot convert float infinity to integer"));
        }
        Ok((format!("{:.0}", float.trunc().abs()), float <= -1.0))
    }

    /// The digits of a value for `%x`, `%X` or `%o`, and whether it is negative.
    fn integer(&self, row: usize, conversion: char) -> engine::Result<(String, bool)> {
        match &self.items {
            Items::Int(items) => Ok(digits(items[row], conversion)),
            _ => Err(Error::type_(format!(
                "%{conversion} format: an integer is required, not {}",
                self.class()
            ))),
        }
    }

    /// A value for `%c`.
    fn character(&self, row: usize, is_bytes: bool) -> engine::Result<u32> {
        let limit = if is_bytes { 256 } else { 0x110000 };
        match &self.items {
            Items::Int(items) if (0..limit).contains(&items[row]) => Ok(items[row] as u32),
            Items::Int(_) => {
                let limit = if is_bytes { "256" } else { "0x110000" };
                Err(Error::overflow(format!("%c arg not in range({limit})")))
            }
            Items::Text(items) if items[row].len() == 1 && !is_bytes => Ok(items[row][0]),
            Items::Text(items) if is_bytes && items[row].len() == 1 && items[row][0] < 128 => {
                Ok(items[row][0])
            }
            Items::Bytes(items) if is_bytes && items[row].len() == 1 => Ok(items[row][0]),
            _ if is_bytes => Err(Error::type_(
                "%c requires an integer in range(256) or a single byte",
            )),
            _ => Err(Error::type_("%c requires int or char")),
        }
    }

    /// A value for `%s` in a byte string.
    fn bytes(&self, row: usize) -> engine::Result<&[u32]> {
        match &self.items {
            Items::Bytes(items) => Ok(&items[row]),
            // The text in a Rust program is no byte string, even if it is meant to be one.
            Items::Text(items) => match items[row].iter().position(|&code| code >= 128) {
                None => Ok(&items[row]),
                Some(i) => {
                    let reason = "ordinal not in range(128)";
                    Err(unencodable("ascii", &items[row], i..i + 1, reason))
                }
            },
            _ => Err(Error::type_(format!(
                "%b requires a bytes-like object, or an object that implements __bytes__, not '{}'",
                self.class()
            ))),
        }
    }
}

fn real_part(number: complex128) -> f64 {
    let message = "Casting complex values to real discards the imaginary part";
    warn(WarningKind::Complex, message);
    number.re
}

fn to_bytes(codes: &[u32]) -> Vec<u8> {
    codes.iter().map(|&code| code as u8).collect()
}

/// The digits of an integer, and whether it is negative.
fn digits(number: i128, conversion: char) -> (String, bool) {
    let size = number.unsigned_abs();
    let digits = match conversion {
        'x' => format!("{size:x}"),
        'X' => format!("{size:X}"),
        'o' => format!("{size:o}"),
        _ => size.to_string(),
    };
    (digits, number < 0)
}

/// The values, and which one is the next.
struct Arguments<'a> {
    columns: Vec<Column<'a>>,
    is_tuple: bool,
    /// The fields of a structured array that were needed already.
    fields: BTreeMap<String, Column<'a>>,
    /// Which elements of the arrays belong to the current string.
    row: usize,
    next: usize,
}

impl Arguments<'_> {
    fn next(&mut self) -> engine::Result<&Column<'_>> {
        let column = self.columns.get(self.next);
        self.next += 1;
        column.ok_or_else(|| Error::type_("not enough arguments for format string"))
    }

    /// The value of `*`.
    fn next_integer(&mut self) -> engine::Result<i128> {
        let row = self.row;
        match self.next()?.items {
            Items::Int(ref items) => Ok(items[row]),
            _ => Err(Error::type_("* wants int")),
        }
    }

    fn field(&mut self, name: String) -> engine::Result<&Column<'_>> {
        use std::collections::btree_map::Entry;
        let entry = match self.fields.entry(name) {
            Entry::Occupied(entry) => return Ok(entry.into_mut()),
            Entry::Vacant(entry) => entry,
        };
        let record = match &self.columns[..] {
            [record] if !self.is_tuple && record.array.dtype().names().is_some() => record,
            _ => return Err(Error::type_("format requires a mapping")),
        };
        let column = Column::new(record.array.field(entry.key())?)?;
        Ok(entry.insert(column))
    }

    /// Whether there are values left. Python only notices it if the value was a tuple or a string.
    fn are_left(&self, is_bytes: bool) -> bool {
        let is_checked = || match self.columns[0].items {
            Items::Text(_) => true,
            Items::Bytes(_) => is_bytes,
            _ => false,
        };
        self.next < self.columns.len() && (self.is_tuple || is_checked())
    }
}

/// What a placeholder says about the way a value is written.
#[derive(Default)]
struct Style {
    is_left: bool,
    has_zeros: bool,
    /// What comes before numbers that are not negative.
    sign: &'static str,
    is_alternative: bool,
    width: usize,
    precision: Option<usize>,
}

/// A string with placeholders.
struct Template<'a> {
    chars: &'a [u32],
    position: usize,
    is_bytes: bool,
    result: Vec<u32>,
}

impl Template<'_> {
    fn fill(&mut self, values: &mut Arguments<'_>) -> engine::Result<()> {
        while let Some(&code) = self.chars.get(self.position) {
            self.position += 1;
            if code != u32::from('%') {
                self.result.push(code);
            } else if self.peek() == Some('%') {
                self.position += 1;
                self.result.push(code);
            } else {
                self.placeholder(values)?;
            }
        }
        if values.are_left(self.is_bytes) && values.fields.is_empty() {
            let what = if self.is_bytes { "bytes" } else { "string" };
            return Err(Error::type_(format!(
                "not all arguments converted during {what} formatting"
            )));
        }
        Ok(())
    }

    /// The next character. All characters with a meaning are ASCII.
    fn peek(&self) -> Option<char> {
        let code = *self.chars.get(self.position)?;
        Some(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER))
    }

    fn next(&mut self) -> engine::Result<char> {
        let next = self
            .peek()
            .ok_or_else(|| Error::value("incomplete format"))?;
        self.position += 1;
        Ok(next)
    }

    /// Reads what comes after a `%`, and writes the value.
    fn placeholder(&mut self, values: &mut Arguments<'_>) -> engine::Result<()> {
        let name = match self.peek() {
            Some('(') => Some(self.name()?),
            _ => None,
        };
        let style = self.style(values)?;
        let mut conversion = self.next()?;
        if matches!(conversion, 'h' | 'l' | 'L') {
            // The size of a number in C, which has no meaning here.
            conversion = self.next()?;
        }
        let row = values.row;
        let is_known = match conversion {
            's' | 'c' | 'd' | 'i' | 'u' | 'x' | 'X' | 'o' => true,
            'e' | 'E' | 'f' | 'F' | 'g' | 'G' => true,
            'b' => self.is_bytes,
            _ => false,
        };
        // Python looks for the value first, whether there is such a conversion or not.
        let value = match name {
            Some(name) => values.field(name)?,
            None => values.next()?,
        };
        if !is_known {
            return Err(self.unsupported(conversion));
        }
        match conversion {
            's' | 'b' => {
                let text = match self.is_bytes {
                    true => value.bytes(row)?,
                    false => &value.texts()?[row],
                };
                let length = style
                    .precision
                    .map_or(text.len(), |max| max.min(text.len()));
                self.pad(&style, &text[..length])
            }
            'c' => self.pad(&style, &[value.character(row, self.is_bytes)?]),
            'd' | 'i' | 'u' | 'x' | 'X' | 'o' => {
                let (digits, is_negative) = match conversion {
                    'x' | 'X' | 'o' => value.integer(row, conversion)?,
                    // Python's messages for byte strings do the same.
                    'i' if self.is_bytes => value.decimal(row, 'd')?,
                    _ => value.decimal(row, conversion)?,
                };
                let prefix = match conversion {
                    'x' if style.is_alternative => "0x",
                    'X' if style.is_alternative => "0X",
                    'o' if style.is_alternative => "0o",
                    _ => "",
                };
                let zeros = style.precision.unwrap_or(0).saturating_sub(digits.len());
                self.number(&style, is_negative, prefix, zeros, &digits)
            }
            _ => {
                let number = value.float(row, self.is_bytes)?;
                let mut digits = float_digits(number.abs(), conversion, &style);
                if conversion.is_ascii_uppercase() {
                    digits.make_ascii_uppercase();
                }
                let is_negative = number.is_sign_negative() && !number.is_nan();
                self.number(&style, is_negative, "", 0, &digits)
            }
        }
    }

    /// The name of a field in parentheses, which may contain further ones.
    fn name(&mut self) -> engine::Result<String> {
        let begin = self.position + 1;
        let mut depth = 0;
        for (i, &code) in self.chars.iter().enumerate().skip(self.position) {
            match char::from_u32(code) {
                Some('(') => depth += 1,
                Some(')') => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                self.position = i + 1;
                return to_string(&self.chars[begin..i]);
            }
        }
        Err(Error::value("incomplete format key"))
    }

    fn style(&mut self, values: &mut Arguments<'_>) -> engine::Result<Style> {
        let mut style = Style::default();
        while let Some(flag) = self.peek() {
            match flag {
                '-' => style.is_left = true,
                '0' => style.has_zeros = true,
                '#' => style.is_alternative = true,
                '+' => style.sign = "+",
                ' ' if style.sign.is_empty() => style.sign = " ",
                ' ' => {}
                _ => break,
            }
            self.position += 1;
        }
        if self.peek() == Some('*') {
            self.position += 1;
            let width = values.next_integer()?;
            style.is_left |= width < 0;
            let width = isize::try_from(width.abs());
            style.width = width
                .map_err(|_| Error::value("width too big"))?
                .unsigned_abs();
        } else {
            style.width = self.number_of_format("width")?;
        }
        if self.peek() == Some('.') {
            self.position += 1;
            style.precision = Some(if self.peek() == Some('*') {
                self.position += 1;
                let precision = i32::try_from(values.next_integer()?.max(0));
                precision.map_err(|_| Error::value("precision too big"))? as usize
            } else {
                self.number_of_format("precision")?
            });
        }
        Ok(style)
    }

    /// The digits that come next, or 0.
    fn number_of_format(&mut self, what: &str) -> engine::Result<usize> {
        let limit = if what == "width" {
            isize::MAX as usize
        } else {
            i32::MAX as usize
        };
        let mut number: usize = 0;
        while let Some(digit) = self.peek().and_then(|char| char.to_digit(10)) {
            self.position += 1;
            number = number.saturating_mul(10).saturating_add(digit as usize);
            if number > limit {
                return Err(Error::value(format!("{what} too big")));
            }
        }
        Ok(number)
    }

    fn unsupported(&self, conversion: char) -> Error {
        let shown = if matches!(conversion, ' '..='~') {
            conversion
        } else {
            '?'
        };
        Error::value(format!(
            "unsupported format character '{shown}' ({:#x}) at index {}",
            u32::from(conversion),
            self.position - 1
        ))
    }

    /// Writes a number with this many zeros before its digits.
    fn number(
        &mut self,
        style: &Style,
        is_negative: bool,
        prefix: &str,
        zeros: usize,
        digits: &str,
    ) -> engine::Result<()> {
        let sign = if is_negative { "-" } else { style.sign };
        let length = sign.len() + prefix.len() + digits.len();
        let zeros = match style.has_zeros && !style.is_left {
            true => zeros.max(style.width.saturating_sub(length)),
            false => zeros,
        };
        let mut text = Vec::new();
        reserve(&mut text, length.saturating_add(zeros))?;
        text.extend(sign.chars().chain(prefix.chars()).map(u32::from));
        text.resize(text.len() + zeros, u32::from('0'));
        text.extend(digits.chars().map(u32::from));
        self.pad(style, &text)
    }

    /// Writes a text, with spaces if it is shorter than the width.
    fn pad(&mut self, style: &Style, text: &[u32]) -> engine::Result<()> {
        let spaces = style.width.saturating_sub(text.len());
        reserve(&mut self.result, text.len().saturating_add(spaces))?;
        if style.is_left {
            self.result.extend_from_slice(text);
        }
        self.result
            .resize(self.result.len() + spaces, u32::from(' '));
        if !style.is_left {
            self.result.extend_from_slice(text);
        }
        Ok(())
    }
}

/// Makes room for a text whose length the format says, which can be anything.
fn reserve(text: &mut Vec<u32>, additional: usize) -> engine::Result<()> {
    let result = text.try_reserve(additional);
    result.map_err(|_| Error::new(ErrorKind::Memory, "the text does not fit into the memory"))
}

/// The digits of a float that is not negative.
fn float_digits(number: f64, conversion: char, style: &Style) -> String {
    let precision = style.precision.unwrap_or(6);
    let write = |conversion, precision| ascii_format(number, conversion, precision, false);
    let text = match conversion.to_ascii_lowercase() {
        'e' => write(Conversion::Scientific, precision),
        'f' => write(Conversion::Fixed, precision),
        _ if !style.is_alternative || !number.is_finite() => write(Conversion::General, precision),
        _ => {
            // Like `%g`, but the zeros at the end stay.
            let digits = precision.max(1);
            let scientific = write(Conversion::Scientific, digits - 1);
            let (_, exponent) = scientific.split_once('e').expect("an exponent");
            let exponent: i64 = exponent.parse().expect("digits");
            match usize::try_from(exponent) {
                Ok(exponent) if exponent < digits => {
                    write(Conversion::Fixed, digits - 1 - exponent)
                }
                Err(_) if exponent >= -4 => write(
                    Conversion::Fixed,
                    digits - 1 + exponent.unsigned_abs() as usize,
                ),
                _ => scientific,
            }
        }
    };
    if !style.is_alternative || !number.is_finite() || text.contains('.') {
        return text;
    }
    // There always is a point.
    match text.split_once('e') {
        Some((digits, exponent)) => format!("{digits}.e{exponent}"),
        None => text + ".",
    }
}
