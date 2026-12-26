//! Numbers to text and back, exactly as Python's `str`, `repr`, `int`, `float` and `%` do it.
//!
//! This ports the CPython 3.13 functions NumPy calls (`Python/pystrtod.c`,
//! `Python/formatter_unicode.c`, parts of `Objects/unicodeobject.c`, `floatobject.c`,
//! `complexobject.c` and `longobject.c`), and `NumPyOS_ascii_strtod` of `common/numpyos.c`.
//! The locale is always "C".
//!
//! Text comes in as code points (`&[u32]`), because array memory can hold lone surrogates,
//! which `str` cannot. Functions that return a `String` fail with a `UnicodeEncodeError` if
//! the result would contain one; the `_u32` variants return code points instead.

mod number;
mod parse;
mod percent;
mod spec;
mod tables;

use std::borrow::Cow;
use std::fmt;

use num_bigint::BigInt;
use smallvec::SmallVec;

use crate::element::c128;
use crate::err;
use crate::error::{Error, Result};

pub use number::{FloatFlags, FloatStyle, write_float};
pub use parse::{
    ascii_strtod, complex_from_str, float_from_bytes, float_from_str, int_from_str, parse_complex,
    parse_float, parse_float_bytes, parse_int,
};
pub(crate) use parse::{decimal_value, string_to_double};
pub use percent::{percent_format, percent_format_bytes, percent_format_u32};
pub use spec::{format_spec, format_spec_u32};

/// What a format asks an object of another type than those of [`FormatArg`].
pub trait FormatObject: fmt::Debug {
    /// Name of the type in error messages.
    fn type_name(&self) -> Cow<'_, str>;
    /// `str(x)`
    fn str(&self) -> Result<Vec<u32>>;
    /// `repr(x)`
    fn repr(&self) -> Result<Vec<u32>>;
    /// `operator.index(x)`, if the object is an integer.
    fn index(&self) -> Option<BigInt>;
    /// `int(x)`, if the object is a number.
    fn int(&self) -> Option<Result<BigInt>>;
    /// `float(x)`
    fn float(&self) -> Result<f64>;
    /// `bytes(x)` for an object that gives access to its memory.
    fn bytes(&self) -> Option<Vec<u8>>;
    /// Is this a `bytes` object, and not just one that gives access to its memory?
    fn is_bytes(&self) -> bool {
        false
    }
    /// The characters of an object that is a `str`.
    fn text(&self) -> Option<Vec<u32>>;
}

/// A Python object to be formatted.
#[derive(Clone, Debug)]
pub enum FormatArg<'a> {
    Int(BigInt),
    Float(f64),
    Complex(c128),
    Bool(bool),
    /// `str`, as code points.
    Str(&'a [u32]),
    Bytes(&'a [u8]),
    Object(&'a dyn FormatObject),
}

impl FormatArg<'_> {
    /// Name of the Python type, as it appears in error messages.
    pub fn type_name(&self) -> Cow<'_, str> {
        Cow::Borrowed(match self {
            FormatArg::Int(_) => "int",
            FormatArg::Float(_) => "float",
            FormatArg::Complex(_) => "complex",
            FormatArg::Bool(_) => "bool",
            FormatArg::Str(_) => "str",
            FormatArg::Bytes(_) => "bytes",
            FormatArg::Object(v) => return v.type_name(),
        })
    }

    /// The value of an `int`, of which `bool` is a subclass.
    fn as_int(&self) -> Option<BigInt> {
        match self {
            FormatArg::Int(i) => Some(i.clone()),
            FormatArg::Bool(b) => Some(BigInt::from(*b as u8)),
            FormatArg::Object(v) => v.index(),
            _ => None,
        }
    }

    /// `str(x)`
    fn write_str(&self, out: &mut Text) -> Result<()> {
        match self {
            FormatArg::Int(i) => number::write_int(&mut out.0, i, 10)?,
            FormatArg::Float(v) => write_repr_f64(&mut out.0, *v),
            FormatArg::Complex(v) => write_repr_complex(&mut out.0, v.re, v.im),
            FormatArg::Bool(b) => out.0.extend_from_slice(if *b { b"True" } else { b"False" }),
            FormatArg::Str(s) => out.extend(s),
            FormatArg::Bytes(b) => write_repr_bytes(&mut out.0, b),
            FormatArg::Object(v) => out.extend(&v.str()?),
        }
        Ok(())
    }

    /// `repr(x)`
    fn write_repr(&self, out: &mut Text) -> Result<()> {
        match self {
            FormatArg::Str(s) => {
                write_repr_str(out, s);
                Ok(())
            }
            FormatArg::Object(v) => {
                out.extend(&v.repr()?);
                Ok(())
            }
            _ => self.write_str(out),
        }
    }
}

macro_rules! from_int {
    ($($t:ty)*) => {$(
        impl From<$t> for FormatArg<'_> {
            fn from(v: $t) -> Self {
                FormatArg::Int(v.into())
            }
        }
    )*};
}
from_int!(i8 i16 i32 i64 u8 u16 u32 u64 BigInt);

impl From<f64> for FormatArg<'_> {
    fn from(v: f64) -> Self {
        FormatArg::Float(v)
    }
}
impl From<c128> for FormatArg<'_> {
    fn from(v: c128) -> Self {
        FormatArg::Complex(v)
    }
}
impl From<bool> for FormatArg<'_> {
    fn from(v: bool) -> Self {
        FormatArg::Bool(v)
    }
}

/// Output buffer: UTF-8, except that lone surrogates are stored as if they were characters.
#[derive(Default)]
struct Text(Vec<u8>);

impl Text {
    /// Append a code point. Numbers that are not code points become U+FFFD.
    fn push(&mut self, c: u32) {
        match char::from_u32(c) {
            Some(ch) if c < 0x80 => self.0.push(ch as u8),
            Some(ch) => self.0.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes()),
            None if c <= 0x10ffff => {
                let low = |shift: u32| 0x80 | (c >> shift & 0x3f) as u8;
                self.0.extend_from_slice(&[0xe0 | (c >> 12) as u8, low(6), low(0)]);
            }
            None => self.0.extend_from_slice("\u{fffd}".as_bytes()),
        }
    }

    fn extend(&mut self, s: &[u32]) {
        self.0.reserve(s.len());
        for &c in s {
            self.push(c);
        }
    }

    /// Append `count` copies of `c`, or fail with a `MemoryError`.
    fn fill(&mut self, c: u32, count: usize) -> Result<()> {
        reserve(&mut self.0, count)?;
        if c < 0x80 {
            self.0.resize(self.0.len() + count, c as u8);
        } else {
            for _ in 0..count {
                self.push(c);
            }
        }
        Ok(())
    }

    fn into_string(self) -> Result<String> {
        String::from_utf8(self.0).map_err(|e| {
            let mut all = Vec::with_capacity(e.as_bytes().len());
            decode(e.as_bytes(), &mut all);
            let surrogate = |c: &u32| (0xd800..0xe000).contains(c);
            let start = all.iter().position(surrogate).unwrap_or(0);
            let run = all[start..].iter().take_while(|c| surrogate(c)).count().max(1);
            Error::unicode_encode("utf-8", &all, start, start + run, "surrogates not allowed")
        })
    }

    /// The code points, or a `MemoryError`.
    fn into_code_points(self) -> Result<Vec<u32>> {
        let count = self.0.iter().filter(|&&b| b & 0xc0 != 0x80).count();
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|_| err!(Memory, ""))?;
        decode(&self.0, &mut out);
        Ok(out)
    }
}

/// Undo what [`Text::push`] does.
fn decode(bytes: &[u8], out: &mut Vec<u32>) {
    for &b in bytes {
        match b {
            0x80..0xc0 => *out.last_mut().unwrap() = out.last().unwrap() << 6 | (b as u32 & 0x3f),
            0x00..0x80 => out.push(b as u32),
            0xc0..0xe0 => out.push(b as u32 & 0x1f),
            0xe0..0xf0 => out.push(b as u32 & 0x0f),
            _ => out.push(b as u32 & 0x07),
        }
    }
}

/// Make room for text whose size the caller of a public function controls.
fn reserve(out: &mut Vec<u8>, additional: usize) -> Result<()> {
    out.try_reserve(additional).map_err(|_| err!(Memory, ""))
}

/// Format strings are short.
type Pattern = SmallVec<[u32; 32]>;

fn code_points(s: &str) -> Pattern {
    s.chars().map(u32::from).collect()
}

/// Collect what a writer of ASCII produces.
fn ascii_string(write: impl FnOnce(&mut Vec<u8>)) -> String {
    let mut out = Vec::new();
    write(&mut out);
    String::from_utf8(out).expect("numbers are formatted as ASCII")
}

/// `repr(v)`: the shortest digits that identify the number.
pub fn repr_f64(v: f64) -> String {
    ascii_string(|out| write_repr_f64(out, v))
}

/// Append [`repr_f64`] to ASCII or UTF-8 text.
pub fn write_repr_f64(out: &mut Vec<u8>, v: f64) {
    number::write_shortest(out, v, FloatFlags { add_dot_0: true, ..FloatFlags::default() });
}

/// `repr(complex(re, im))`
pub fn repr_complex(re: f64, im: f64) -> String {
    ascii_string(|out| write_repr_complex(out, re, im))
}

/// Append [`repr_complex`] to ASCII or UTF-8 text.
pub fn write_repr_complex(out: &mut Vec<u8>, re: f64, im: f64) {
    if re == 0.0 && re.is_sign_positive() {
        // A real part of +0 is left out.
        number::write_shortest(out, im, FloatFlags::default());
        out.push(b'j');
    } else {
        out.push(b'(');
        number::write_shortest(out, re, FloatFlags::default());
        number::write_shortest(out, im, FloatFlags { sign: true, ..FloatFlags::default() });
        out.extend_from_slice(b"j)");
    }
}

/// `repr(s)` of a `str` given as code points.
pub fn repr_str(s: &[u32]) -> String {
    let mut out = Text::default();
    write_repr_str(&mut out, s);
    out.into_string().expect("surrogates are escaped")
}

fn write_repr_str(out: &mut Text, s: &[u32]) {
    let quote = quote_for(s.contains(&(b'\'' as u32)), s.contains(&(b'"' as u32)));
    out.0.reserve(s.len() + 2);
    out.0.push(quote);
    for &c in s {
        match c {
            0x00..0x80 => push_escaped_ascii(&mut out.0, c as u8, quote),
            _ if is_printable(c) => out.push(c),
            _ => push_escape(&mut out.0, c),
        }
    }
    out.0.push(quote);
}

/// `repr(b)` of a `bytes` object.
pub fn repr_bytes(b: &[u8]) -> String {
    ascii_string(|out| write_repr_bytes(out, b))
}

fn write_repr_bytes(out: &mut Vec<u8>, b: &[u8]) {
    let quote = quote_for(b.contains(&b'\''), b.contains(&b'"'));
    out.reserve(b.len() + 3);
    out.extend_from_slice(&[b'b', quote]);
    for &c in b {
        if c < 0x80 {
            push_escaped_ascii(out, c, quote);
        } else {
            push_escape(out, c as u32);
        }
    }
    out.push(quote);
}

fn quote_for(has_single: bool, has_double: bool) -> u8 {
    if has_single && !has_double { b'"' } else { b'\'' }
}

fn push_escaped_ascii(out: &mut Vec<u8>, c: u8, quote: u8) {
    match c {
        b'\t' => out.extend_from_slice(b"\\t"),
        b'\n' => out.extend_from_slice(b"\\n"),
        b'\r' => out.extend_from_slice(b"\\r"),
        b'\\' => out.extend_from_slice(b"\\\\"),
        _ if c == quote => out.extend_from_slice(&[b'\\', c]),
        b' '..0x7f => out.push(c),
        _ => push_escape(out, c as u32),
    }
}

/// `\xhh`, `\uhhhh` or `\Uhhhhhhhh`
fn push_escape(out: &mut Vec<u8>, c: u32) {
    let (kind, digits) = match c {
        0..0x100 => (b'x', 2),
        0x100..0x10000 => (b'u', 4),
        _ => (b'U', 8),
    };
    out.extend_from_slice(&[b'\\', kind]);
    for i in (0..digits).rev() {
        out.push(b"0123456789abcdef"[(c >> (4 * i) & 15) as usize]);
    }
}

/// `str.isprintable` for one code point.
pub fn is_printable(c: u32) -> bool {
    match c {
        0x20..0x7f => true,
        _ => tables::PRINTABLE_FLIPS.partition_point(|&flip| flip <= c) % 2 == 1,
    }
}
