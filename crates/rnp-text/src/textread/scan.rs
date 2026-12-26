//! The text mode of `numpy.fromstring` and `numpy.fromfile`, ported from
//! `array_from_text` in `_core/src/multiarray/ctors.c`, from the `fromstr` and
//! `scan` functions in `_core/src/multiarray/arraytypes.c.src` and from
//! `_core/src/common/numpyos.c`.
//!
//! Every type has a parser that takes the longest prefix that is a number, with
//! several peculiarities: integers wrap around, a string that only has
//! whitespace is the integer 0 and the number -1, and so on.

use std::io;

use super::number::{
    ascii_strtod, ascii_strtold, c_strtoll, c_strtoull, is_ascii_space, py_strtol, py_strtoul,
};
use super::rows::RowStorage;
use super::{ReadError, Result};
use crate::error::Error;

/// Types that can be read, by the name of the type number.  `long` is assumed to
/// have 64 bits.  `NPY_CLONGDOUBLE` is missing because NumPy cannot read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextType {
    /// `NPY_BOOL`: numbers other than zero are true.
    Bool,
    /// `NPY_BYTE`
    Byte,
    /// `NPY_UBYTE`
    UByte,
    /// `NPY_SHORT`
    Short,
    /// `NPY_USHORT`
    UShort,
    /// `NPY_INT`
    Int,
    /// `NPY_UINT`
    UInt,
    /// `NPY_LONG`
    Long,
    /// `NPY_ULONG`
    ULong,
    /// `NPY_LONGLONG`, for which strings are parsed in a slightly different way
    /// than for `Long`.
    LongLong,
    /// `NPY_ULONGLONG`, for which strings are parsed in a slightly different way
    /// than for `ULong`.
    ULongLong,
    /// `NPY_HALF`
    Half,
    /// `NPY_FLOAT`
    Float,
    /// `NPY_DOUBLE`
    Double,
    /// `NPY_LONGDOUBLE`, stored as `f64`.  Strings are parsed in a slightly
    /// different way than for `Double`.
    LongDouble,
    /// `NPY_CFLOAT`
    CFloat,
    /// `NPY_CDOUBLE`
    CDouble,
    /// `NPY_DATETIME` and `NPY_TIMEDELTA`, as integers.  Only strings can be
    /// read.
    Datetime,
}

impl TextType {
    /// `ValueError` for all other types that are read from a string.
    pub const NO_STRINGS: &'static str =
        "don't know how to read character strings with that array type";

    /// `ValueError` for all other types that are read from a file.
    pub const NO_FILES: &'static str = "Unable to read character files of that array type";

    /// Size of an element in bytes.
    pub fn size(self) -> usize {
        match self {
            TextType::Bool | TextType::Byte | TextType::UByte => 1,
            TextType::Short | TextType::UShort | TextType::Half => 2,
            TextType::Int | TextType::UInt | TextType::Float => 4,
            TextType::Long
            | TextType::ULong
            | TextType::LongLong
            | TextType::ULongLong
            | TextType::Double
            | TextType::LongDouble
            | TextType::CFloat
            | TextType::Datetime => 8,
            TextType::CDouble => 16,
        }
    }

    /// `fromstr`: parses the start of `text`, stores the value and returns its
    /// length, which is zero if there is no number.
    fn parse(self, text: &[u8], item: &mut [u8]) -> usize {
        match self {
            TextType::Byte | TextType::Short | TextType::Int | TextType::Long => {
                let (value, len) = py_strtol(text);
                self.store_integer(value as u64, item);
                len
            }
            TextType::UByte | TextType::UShort | TextType::UInt | TextType::ULong => {
                let (value, len) = py_strtoul(text);
                self.store_integer(value, item);
                len
            }
            TextType::LongLong | TextType::Datetime => {
                let (value, len) = c_strtoll(text);
                self.store_integer(value as u64, item);
                len
            }
            TextType::ULongLong => {
                let (value, len) = c_strtoull(text);
                self.store_integer(value, item);
                len
            }
            TextType::Bool | TextType::Half | TextType::Float | TextType::Double => {
                let (value, len) = ascii_strtod(text);
                self.store_real(value, item);
                len
            }
            TextType::LongDouble => {
                let (value, len) = ascii_strtold(text);
                self.store_real(value, item);
                len
            }
            TextType::CFloat | TextType::CDouble => {
                let (value, mut len) = ascii_strtod(text);
                let (mut re, mut im) = (value, 0.0);
                match text.get(len) {
                    Some(b'+' | b'-') => {
                        // The real part is stored even if the rest cannot be
                        // read, and so is the end of the second number.
                        let (value, imaginary_len) = ascii_strtod(&text[len..]);
                        len += imaginary_len;
                        if text.get(len) == Some(&b'j') {
                            im = value;
                            len += 1;
                        }
                    }
                    Some(b'j') => {
                        (re, im) = (0.0, value);
                        len += 1;
                    }
                    _ => {}
                }
                self.store_complex(re, im, item);
                len
            }
        }
    }

    /// `scanfunc`: reads a value from a file and stores it.
    fn scan<R: io::Read>(self, file: &mut CharReader<R>, item: &mut [u8]) -> Scanned {
        match self {
            TextType::Byte
            | TextType::Short
            | TextType::Int
            | TextType::Long
            | TextType::LongLong
            | TextType::Datetime => scan_integer(file, |negative, magnitude| {
                let value = match (negative, magnitude) {
                    (false, Some(value)) => i64::try_from(value).unwrap_or(i64::MAX),
                    (true, Some(value)) => 0i64.checked_sub_unsigned(value).unwrap_or(i64::MIN),
                    (false, None) => i64::MAX,
                    (true, None) => i64::MIN,
                };
                self.store_integer(value as u64, item);
            }),
            TextType::UByte
            | TextType::UShort
            | TextType::UInt
            | TextType::ULong
            | TextType::ULongLong => scan_integer(file, |negative, magnitude| {
                let value = match magnitude {
                    Some(value) if negative => value.wrapping_neg(),
                    Some(value) => value,
                    None => u64::MAX,
                };
                self.store_integer(value, item);
            }),
            TextType::Bool
            | TextType::Half
            | TextType::Float
            | TextType::Double
            | TextType::LongDouble => {
                let (scanned, value) = scan_float(file);
                self.store_real(value, item);
                scanned
            }
            TextType::CFloat | TextType::CDouble => {
                let (scanned, value) = scan_float(file);
                let (mut re, mut im) = (value, 0.0);
                match file.getc() {
                    sign @ Some(b'+' | b'-') => {
                        file.ungetc(sign);
                        let (scanned, value) = scan_float(file);
                        if file.getc() == Some(b'j') && scanned == Scanned::Value {
                            im = value;
                        } else {
                            // Let the next separator fail.
                            file.ungetc(Some(b'a'));
                        }
                    }
                    Some(b'j') => (re, im) = (0.0, value),
                    // The byte is stored in a `char`, so 0xFF is confused with
                    // `EOF` and gets lost.
                    next => file.ungetc(next.filter(|&c| c != 0xFF)),
                }
                self.store_complex(re, im, item);
                scanned
            }
        }
    }

    /// Stores the lowest bits of an integer.
    fn store_integer(self, value: u64, item: &mut [u8]) {
        match self.size() {
            1 => item.copy_from_slice(&(value as u8).to_ne_bytes()),
            2 => item.copy_from_slice(&(value as u16).to_ne_bytes()),
            4 => item.copy_from_slice(&(value as u32).to_ne_bytes()),
            _ => item.copy_from_slice(&value.to_ne_bytes()),
        }
    }

    fn store_real(self, value: f64, item: &mut [u8]) {
        match self {
            TextType::Bool => item[0] = u8::from(value != 0.0),
            TextType::Half => item.copy_from_slice(&half_bits(value).to_ne_bytes()),
            TextType::Float => item.copy_from_slice(&(value as f32).to_ne_bytes()),
            _ => item.copy_from_slice(&value.to_ne_bytes()),
        }
    }

    fn store_complex(self, re: f64, im: f64, item: &mut [u8]) {
        let part = match self {
            TextType::CFloat => TextType::Float,
            _ => TextType::Double,
        };
        let (re_item, im_item) = item.split_at_mut(part.size());
        part.store_real(re, re_item);
        part.store_real(im, im_item);
    }
}

/// `npy_double_to_half`, without floating point exceptions.
fn half_bits(value: f64) -> u16 {
    const BIAS_DIFFERENCE: u64 = 1023 - 15;

    let bits = value.to_bits();
    let sign = (bits >> 48) as u16 & 0x8000;
    let magnitude = bits & (u64::MAX >> 1);
    let exponent = magnitude >> 52;
    if value.is_nan() {
        return sign | 0x7C00 | (((magnitude >> 42) & 0x3FF) as u16).max(1);
    }
    let (significand, shift) = match exponent {
        // Less than half of the smallest number.
        0..998 => return sign,
        // Subnormal numbers are multiples of 2^-24.
        998..=BIAS_DIFFERENCE => (magnitude & ((1 << 52) - 1) | 1 << 52, 1051 - exponent),
        1009..1039 => (magnitude - (BIAS_DIFFERENCE << 52), 42),
        _ => return sign | 0x7C00,
    };
    let quotient = (significand >> shift) as u16;
    let remainder = significand & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    // Rounding up can carry into the exponent, up to infinity.
    let up = remainder > half || (remainder == half && quotient % 2 == 1);
    sign | (quotient + u16::from(up))
}

/// Result of a scan function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scanned {
    /// A number was read (1).
    Value,
    /// There is something else (0).
    Mismatch,
    /// There is nothing (`EOF`).
    EndOfFile,
}

/// Reads bytes and can put one of them back, like a `FILE` of the C library.
///
/// All bytes are read through a buffer.  [`position`](Self::position) tells how
/// many have been used, so that the file can be set to the right position
/// afterwards.
#[derive(Debug)]
pub struct CharReader<R> {
    file: R,
    buffer: Vec<u8>,
    next: usize,
    put_back: Option<u8>,
    position: u64,
    at_end: bool,
    error: Option<io::Error>,
}

impl<R: io::Read> CharReader<R> {
    /// Starts at the current position of `file`.
    pub fn new(file: R) -> Self {
        CharReader {
            file,
            buffer: Vec::new(),
            next: 0,
            put_back: None,
            position: 0,
            at_end: false,
            error: None,
        }
    }

    /// Number of bytes that have been used.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// The error that ended the file, if there is one.  NumPy ignores errors.
    pub fn take_error(&mut self) -> Option<io::Error> {
        self.error.take()
    }

    /// The next byte, or `None` at the end or after an error.
    #[inline]
    fn getc(&mut self) -> Option<u8> {
        let c = match self.put_back.take() {
            Some(c) => c,
            None => {
                if self.next == self.buffer.len() {
                    self.fill();
                }
                let c = *self.buffer.get(self.next)?;
                self.next += 1;
                c
            }
        };
        self.position += 1;
        Some(c)
    }

    #[cold]
    fn fill(&mut self) {
        const BUFFER_SIZE: usize = 1 << 15;
        self.next = 0;
        self.buffer.clear();
        if self.at_end {
            return;
        }
        self.buffer.resize(BUFFER_SIZE, 0);
        let len = loop {
            match self.file.read(&mut self.buffer) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => {
                    self.error = Some(error);
                    break 0;
                }
                Ok(len) => break len,
            }
        };
        self.at_end = len == 0;
        self.buffer.truncate(len);
    }

    /// Puts back a byte, which can be a different one.  Does nothing for `None`.
    #[inline]
    fn ungetc(&mut self, c: Option<u8>) {
        if c.is_some() {
            self.put_back = c;
            self.position = self.position.saturating_sub(1);
        }
    }

    /// The first byte that is not whitespace.
    #[inline]
    fn skip_spaces(&mut self) -> Option<u8> {
        loop {
            let c = self.getc();
            if !c.is_some_and(is_ascii_space) {
                return c;
            }
        }
    }
}

/// `fscanf` with `%ld` or `%lu`.  Passes on the sign and the absolute value,
/// which is `None` if it is too large.
fn scan_integer<R: io::Read>(
    file: &mut CharReader<R>,
    store: impl FnOnce(bool, Option<u64>),
) -> Scanned {
    let mut c = file.skip_spaces();
    if c.is_none() {
        return Scanned::EndOfFile;
    }
    let negative = c == Some(b'-');
    if matches!(c, Some(b'+' | b'-')) {
        c = file.getc();
    }
    let mut magnitude = Some(0u64);
    let mut any = false;
    while let Some(digit @ b'0'..=b'9') = c {
        magnitude = magnitude
            .and_then(|value| value.checked_mul(10))
            .and_then(|value| value.checked_add(u64::from(digit - b'0')));
        any = true;
        c = file.getc();
    }
    file.ungetc(c);
    if !any {
        return Scanned::Mismatch;
    }
    store(negative, magnitude);
    Scanned::Value
}

/// `NumPyOS_ascii_ftolf`, and also `NumPyOS_ascii_ftoLf`: only decimal numbers
/// are read, for which both parsers give the same.
fn scan_float<R: io::Read>(file: &mut CharReader<R>) -> (Scanned, f64) {
    // `fscanf` only fails with `EOF` if there is not even whitespace.
    let first = file.getc();
    if first.is_none() {
        return (Scanned::EndOfFile, 0.0);
    }
    file.ungetc(first);

    let mut number = NumberLike {
        next: file.skip_spaces(),
        file,
        text: [0; _],
        len: 0,
    };
    // This is `None` at the first character that does not match.
    let _ = number.read();
    let NumberLike {
        next, text, len, ..
    } = number;
    file.ungetc(next);
    match ascii_strtod(&text[..len]) {
        (_, 0) => (Scanned::Mismatch, 0.0),
        (value, _) => (Scanned::Value, value),
    }
}

/// State of `read_numberlike_string`.
struct NumberLike<'a, R> {
    file: &'a mut CharReader<R>,
    /// The next byte of the file.
    next: Option<u8>,
    /// Everything that was read.  Longer numbers are split.
    text: [u8; 120],
    len: usize,
}

impl<R: io::Read> NumberLike<'_, R> {
    /// Reads the longest text that can be the start of a number, i.e. that
    /// matches the beginning of
    ///
    /// ```text
    /// [+-]? ( [0-9]*(\.[0-9]+)?([eE][+-]?[0-9]+)? | nan(\([:alphanum:_]*\))? | infinity )
    /// ```
    ///
    /// in upper or lower case.
    fn read(&mut self) -> Option<()> {
        self.one_or_none(|c| matches!(c, b'+' | b'-'))?;
        match self.next {
            Some(b'n' | b'N') => {
                self.word(b"nan")?;
                if self.next == Some(b'(') {
                    self.take()?;
                    self.zero_or_more(|c| c.is_ascii_alphanumeric() || c == b'_')?;
                    self.one_or_none(|c| c == b')')?;
                }
                return Some(());
            }
            Some(b'i' | b'I') => return self.word(b"infinity"),
            _ => {}
        }
        self.zero_or_more(|c| c.is_ascii_digit())?;
        if self.next == Some(b'.') {
            self.take()?;
            self.one_or_more(|c| c.is_ascii_digit())?;
        }
        if matches!(self.next, Some(b'e' | b'E')) {
            self.take()?;
            self.one_or_none(|c| matches!(c, b'+' | b'-'))?;
            self.one_or_more(|c| c.is_ascii_digit())?;
        }
        Some(())
    }

    /// Moves the next byte to the text, or returns `None` if it is full.
    fn take(&mut self) -> Option<()> {
        let c = self.next?;
        *self.text.get_mut(self.len)? = c;
        self.len += 1;
        self.next = self.file.getc();
        Some(())
    }

    fn matches(&self, condition: impl Fn(u8) -> bool) -> bool {
        self.next.is_some_and(condition)
    }

    fn one_or_none(&mut self, condition: impl Fn(u8) -> bool) -> Option<()> {
        if self.matches(condition) {
            self.take()?;
        }
        Some(())
    }

    fn zero_or_more(&mut self, condition: impl Fn(u8) -> bool) -> Option<()> {
        while self.matches(&condition) {
            self.take()?;
        }
        Some(())
    }

    fn one_or_more(&mut self, condition: impl Fn(u8) -> bool) -> Option<()> {
        let any = self.matches(&condition);
        self.zero_or_more(condition)?;
        any.then_some(())
    }

    fn word(&mut self, word: &[u8]) -> Option<()> {
        for expected in word {
            if !self.matches(|c| c.eq_ignore_ascii_case(expected)) {
                return None;
            }
            self.take()?;
        }
        Some(())
    }
}

/// Result of reading an element or a separator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    /// There is more to read (0).
    Continue,
    /// The end was reached (-1).
    End,
    /// The text does not match (-2).
    Unmatched,
}

/// A source of elements and separators.
trait Source {
    fn next_element(&mut self, item: &mut [u8]) -> Progress;
    fn skip_separator(&mut self, separator: &[u8]) -> Progress;
}

struct StringSource<'a> {
    text: &'a [u8],
    position: usize,
    text_type: TextType,
}

impl Source for StringSource<'_> {
    /// `fromstr_next_element`
    fn next_element(&mut self, item: &mut [u8]) -> Progress {
        let rest = &self.text[self.position..];
        let len = self.text_type.parse(rest, item);
        self.position += len;
        if len > 0 {
            Progress::Continue
        } else if rest.is_empty() {
            Progress::End
        } else {
            Progress::Unmatched
        }
    }

    /// `fromstr_skip_separator`: skips the separator, which has to be the next
    /// thing in the text.
    ///
    /// A space in the separator stands for any amount of whitespace.  If there
    /// are only spaces, there has to be some.
    fn skip_separator(&mut self, separator: &[u8]) -> Progress {
        let start = self.position;
        let mut separator = separator;
        loop {
            let Some(&c) = self.text.get(self.position) else {
                return Progress::End;
            };
            match separator.split_first() {
                None if self.position != start => return Progress::Continue,
                None => return Progress::Unmatched,
                Some((b' ', rest)) => {
                    if !is_ascii_space(c) {
                        separator = rest;
                        continue;
                    }
                }
                Some((&expected, rest)) if expected == c => separator = rest,
                Some(_) => return Progress::Unmatched,
            }
            self.position += 1;
        }
    }
}

struct FileSource<'a, R> {
    file: &'a mut CharReader<R>,
    text_type: TextType,
}

impl<R: io::Read> Source for FileSource<'_, R> {
    /// `fromfile_next_element`
    fn next_element(&mut self, item: &mut [u8]) -> Progress {
        match self.text_type.scan(self.file, item) {
            Scanned::Value => Progress::Continue,
            Scanned::EndOfFile => Progress::End,
            Scanned::Mismatch => Progress::Unmatched,
        }
    }

    /// `fromfile_skip_separator`, which has the same rules as the one for
    /// strings.  But bytes above 127 never match, since a `char` is compared with
    /// the result of `fgetc`.
    fn skip_separator(&mut self, separator: &[u8]) -> Progress {
        let mut position = 0;
        // Differs from the position if anything was skipped.
        let mut start = 0isize;
        loop {
            let Some(c) = self.file.getc() else {
                return Progress::End;
            };
            match separator.get(position) {
                None => {
                    self.file.ungetc(Some(c));
                    return if position as isize != start {
                        Progress::Continue
                    } else {
                        Progress::Unmatched
                    };
                }
                Some(b' ') => {
                    if !is_ascii_space(c) {
                        position += 1;
                        start += 1;
                        self.file.ungetc(Some(c));
                    } else if position as isize == start {
                        start -= 1;
                    }
                }
                Some(&expected) if expected == c && c.is_ascii() => position += 1,
                Some(_) => {
                    self.file.ungetc(Some(c));
                    return Progress::Unmatched;
                }
            }
        }
    }
}

/// `swab_separator`: replaces any whitespace by a single space and adds a space
/// at the beginning.  A space at the end is doubled, which has no effect.
fn normalized_separator(separator: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(separator.len() + 2);
    if separator.first().is_some_and(|&c| !is_ascii_space(c)) {
        result.push(b' ');
    }
    let mut after_space = false;
    // The separator is a C string.
    for &c in separator.iter().take_while(|&&c| c != 0) {
        let space = is_ascii_space(c);
        if !space {
            result.push(c);
        } else if !after_space {
            result.push(b' ');
        }
        after_space = space;
    }
    if after_space {
        result.push(b' ');
    }
    result
}

/// `array_from_text`: reads elements until the end or until there are `count`.
///
/// Returns the number of elements.  The storage has at least that many.
fn array_from_text<E>(
    source: &mut impl Source,
    item_size: usize,
    count: Option<usize>,
    separator: &[u8],
    storage: &mut (impl RowStorage<E> + ?Sized),
) -> Result<usize, E> {
    const BUFFER_SIZE: usize = 4096;

    let separator = normalized_separator(separator);
    let mut allocated = count.unwrap_or(BUFFER_SIZE);
    storage.allocate(allocated, 1, item_size)?;
    let mut read = 0;
    let mut progress = Progress::Continue;
    while count.is_none_or(|count| read < count) {
        let item = &mut storage.data()[read * item_size..][..item_size];
        progress = source.next_element(item);
        if progress != Progress::Continue {
            break;
        }
        read += 1;
        if count.is_none() && read == allocated {
            // NumPy always adds the same amount.
            let additional = (allocated / 4).max(BUFFER_SIZE);
            allocated = allocated
                .checked_add(additional)
                .ok_or_else(|| Error::memory(""))?;
            storage.resize(allocated)?;
        }
        progress = source.skip_separator(&separator);
        if progress != Progress::Continue {
            if count == Some(read) {
                // There does not have to be a separator at the end.
                progress = Progress::End;
            }
            break;
        }
    }
    if progress == Progress::Unmatched {
        return Err(ReadError::Error(Error::value(
            "string or file could not be read to its end due to unmatched data",
        )));
    }
    if count.is_none() {
        storage.resize(read)?;
    }
    Ok(read)
}

/// The text mode of `PyArray_FromString`, i.e. `numpy.fromstring`: reads `count`
/// elements or, if that is `None`, all.
///
/// `separator` must not be empty, since that would mean binary data.  Whitespace
/// in it matches any whitespace in the text, and whitespace in front of the
/// separator is always allowed.
///
/// Returns the number of elements that were read.  If `count` is larger, the
/// size of the storage is still `count`, and the content of the remaining
/// elements depends on the storage.  (In NumPy it is undefined.)  Elements are
/// stored in native byte order, which NumPy does even if the dtype is different.
///
/// Text that does not match is a `ValueError`; that used to be a deprecation.
pub fn from_string<E>(
    text: &[u8],
    text_type: TextType,
    count: Option<usize>,
    separator: &[u8],
    storage: &mut (impl RowStorage<E> + ?Sized),
) -> Result<usize, E> {
    let mut source = StringSource {
        text,
        position: 0,
        text_type,
    };
    array_from_text(&mut source, text_type.size(), count, separator, storage)
}

/// The text mode of `PyArray_FromFile`, i.e. `numpy.fromfile` with a separator.
///
/// See [`from_string`].  But here the storage is always reduced to the elements
/// that were read, and there is no way to read [`TextType::Datetime`].
pub fn from_file<E>(
    file: &mut CharReader<impl io::Read>,
    text_type: TextType,
    count: Option<usize>,
    separator: &[u8],
    storage: &mut (impl RowStorage<E> + ?Sized),
) -> Result<usize, E> {
    if text_type == TextType::Datetime {
        return Err(ReadError::Error(Error::value(TextType::NO_FILES)));
    }
    let mut source = FileSource { file, text_type };
    let read = array_from_text(&mut source, text_type.size(), count, separator, storage)?;
    if count.is_some_and(|count| read < count) {
        storage.resize(read)?;
    }
    Ok(read)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textread::VecStorage;

    const UNMATCHED: &str =
        "ValueError: string or file could not be read to its end due to unmatched data";

    /// Reads from a string.
    fn string(
        text: &str,
        text_type: TextType,
        count: Option<usize>,
        separator: &str,
    ) -> std::result::Result<Vec<u8>, String> {
        let mut storage = VecStorage::default();
        let (text, separator) = (text.as_bytes(), separator.as_bytes());
        let read = from_string::<Error>(text, text_type, count, separator, &mut storage)
            .map_err(|error| error.to_string())?;
        let mut data = storage.into_bytes();
        data.truncate(read * text_type.size());
        Ok(data)
    }

    /// Reads from a file and returns its position, too.
    fn file(
        text: &str,
        text_type: TextType,
        count: Option<usize>,
        separator: &str,
    ) -> (std::result::Result<Vec<u8>, String>, u64) {
        let mut storage = VecStorage::default();
        let mut reader = CharReader::new(text.as_bytes());
        let separator = separator.as_bytes();
        let read = from_file::<Error>(&mut reader, text_type, count, separator, &mut storage);
        let result = match read {
            Ok(read) => {
                let data = storage.into_bytes();
                assert_eq!(data.len(), read * text_type.size());
                Ok(data)
            }
            Err(error) => Err(error.to_string()),
        };
        (result, reader.position())
    }

    fn integers(values: &[i64]) -> std::result::Result<Vec<u8>, String> {
        Ok(values.iter().flat_map(|v| v.to_ne_bytes()).collect())
    }

    fn doubles(values: &[f64]) -> std::result::Result<Vec<u8>, String> {
        Ok(values.iter().flat_map(|v| v.to_ne_bytes()).collect())
    }

    fn unmatched<T>() -> std::result::Result<T, String> {
        Err(UNMATCHED.to_string())
    }

    /// Whitespace is a number, but only in strings.
    #[test]
    fn text_without_numbers() {
        assert_eq!(string("", TextType::Double, None, ","), doubles(&[]));
        assert_eq!(file("", TextType::Double, None, ","), (doubles(&[]), 0));
        assert_eq!(string(" ", TextType::Double, None, ","), doubles(&[-1.0]));
        assert_eq!(file(" ", TextType::Double, None, ","), (unmatched(), 1));
        assert_eq!(
            string(" ", TextType::LongDouble, None, ","),
            doubles(&[0.0])
        );
        assert_eq!(file(" ", TextType::LongDouble, None, ","), (unmatched(), 1));
        assert_eq!(string(" ", TextType::Long, None, ","), integers(&[0]));
        assert_eq!(file(" ", TextType::Long, None, ","), (integers(&[]), 1));
    }

    #[test]
    fn separators() {
        for (text, separator, expected) in [
            ("1, 2 ,3,", ",", Some(&[1, 2, 3][..])),
            ("1 2", ",", None),
            ("1 2\n 3\t", " ", Some(&[1, 2, 3])),
            ("1 2", "\t\n", Some(&[1, 2])),
            ("1,2", " ", None),
            ("1--2", "--", Some(&[1, 2])),
            ("1 -- 2", "--", Some(&[1, 2])),
            ("1- -2", "--", None),
            // A space in the separator is optional if there is something else.
            ("1 a b2", "a b", Some(&[1, 2])),
            ("1ab2", "a b", Some(&[1, 2])),
            ("1a \n b2", "a b", Some(&[1, 2])),
            ("1ax2", "a b", None),
            // Separators end at a NUL.
            ("1,2", ",\0x", Some(&[1, 2])),
        ] {
            let expected = expected.map_or_else(unmatched, integers);
            assert_eq!(
                string(text, TextType::Long, None, separator),
                expected,
                "{text}"
            );
            assert_eq!(
                file(text, TextType::Long, None, separator).0,
                expected,
                "{text}"
            );
        }
        assert_eq!(normalized_separator(b","), b" ,");
        assert_eq!(normalized_separator(b" \t,\n"), b" ,  ");
        assert_eq!(normalized_separator(b"  "), b"  ");
        assert_eq!(normalized_separator(b""), b"");
    }

    #[test]
    fn a_limited_number_of_elements() {
        // There does not have to be a separator after the last one.
        assert_eq!(
            string("1,2x", TextType::Long, Some(2), ","),
            integers(&[1, 2])
        );
        assert_eq!(
            file("1,2x", TextType::Long, Some(2), ","),
            (integers(&[1, 2]), 3)
        );
        assert_eq!(
            file("1,2,3", TextType::Long, Some(2), ","),
            (integers(&[1, 2]), 4)
        );
        assert_eq!(string("1,x", TextType::Long, Some(0), ","), integers(&[]));
        assert_eq!(string("1,x", TextType::Long, Some(2), ","), unmatched());

        // Fewer elements: `from_string` does not change the size.
        let mut storage = VecStorage::default();
        let read = from_string::<Error>(b"1 2", TextType::Byte, Some(5), b" ", &mut storage);
        assert_eq!(read, Ok(2));
        assert_eq!(storage.into_bytes(), [1, 2, 0, 0, 0]);
        assert_eq!(
            file("1 2", TextType::Byte, Some(5), " "),
            (Ok(vec![1, 2]), 3)
        );
    }

    /// `long` uses Python's parser, but `long long` that of the C library, and
    /// files are read with `fscanf`.
    #[test]
    fn integers_that_are_too_large() {
        let text = "99999999999999999999,-99999999999999999999";
        let clipped = integers(&[i64::MAX, i64::MIN]);
        assert_eq!(
            string(text, TextType::Long, None, ","),
            integers(&[i64::MAX, i64::MAX])
        );
        assert_eq!(string(text, TextType::LongLong, None, ","), clipped);
        assert_eq!(file(text, TextType::Long, None, ","), (clipped, 42));

        assert_eq!(string("-1", TextType::ULong, None, ","), unmatched());
        assert_eq!(
            string("-1", TextType::ULongLong, None, ","),
            integers(&[-1])
        );
        assert_eq!(file("-1", TextType::ULong, None, ","), (integers(&[-1]), 2));

        // Smaller types keep the lowest bits.
        assert_eq!(
            string("300,-1", TextType::Byte, None, ","),
            Ok(vec![44, 255])
        );
        assert_eq!(
            file("300,-1", TextType::UByte, None, ","),
            (Ok(vec![44, 255]), 6)
        );
    }

    #[test]
    fn other_types() {
        assert_eq!(
            string("0,2,-0.0,nan", TextType::Bool, None, ","),
            Ok(vec![0, 1, 0, 1])
        );
        assert_eq!(
            string("5 6", TextType::Datetime, None, " "),
            integers(&[5, 6])
        );
        let error = Err(format!("ValueError: {}", TextType::NO_FILES));
        assert_eq!(file("5 6", TextType::Datetime, None, " "), (error, 0));

        // Only `strtold` reads hexadecimal numbers.
        let text = "0x1p4,1e1";
        assert_eq!(
            string(text, TextType::LongDouble, None, ","),
            doubles(&[16.0, 10.0])
        );
        assert_eq!(string(text, TextType::Double, None, ","), unmatched());
        assert_eq!(
            file(text, TextType::LongDouble, None, ","),
            (unmatched(), 1)
        );

        let numbers = doubles(&[1.0, 2.0, 0.0, 3.0, -4.0, 0.0]);
        let text = "1+2j,3j,-4";
        assert_eq!(string(text, TextType::CDouble, None, ","), numbers);
        assert_eq!(file(text, TextType::CDouble, None, ","), (numbers, 10));
        // The second number is lost without an error, but only in strings.
        assert_eq!(
            string("1+2 3", TextType::CDouble, None, " "),
            doubles(&[1.0, 0.0, 3.0, 0.0])
        );
        assert_eq!(
            file("1+2 3", TextType::CDouble, None, " "),
            (unmatched(), 3)
        );
    }

    #[test]
    fn many_elements() {
        // More than one block of elements, and more than one buffer of the file.
        let values: Vec<i64> = (0..20_000).map(|i| i * 12_345).collect();
        let text = values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        assert!(text.len() > 1 << 16);
        assert_eq!(string(&text, TextType::Long, None, ","), integers(&values));
        let expected = (integers(&values), text.len() as u64);
        assert_eq!(file(&text, TextType::Long, None, ","), expected);

        let values: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        assert_eq!(string(&text, TextType::Double, None, ","), doubles(&values));
        let expected = (doubles(&values), text.len() as u64);
        assert_eq!(file(&text, TextType::Double, None, ","), expected);
    }

    #[test]
    fn numbers_in_files_have_a_limited_length() {
        // The rest of a number with more than 120 characters is the next one.
        let text = "1".repeat(120) + "2.5";
        assert_eq!(file(&text, TextType::Double, Some(1), ",").1, 120);
        // Letters that cannot continue a number are still read.
        assert_eq!(file("1e+x", TextType::Double, Some(1), ",").1, 3);
        assert_eq!(
            file("nax", TextType::Double, Some(1), ","),
            (unmatched(), 2)
        );
    }

    /// A file that ends with an error.
    struct Broken<'a>(&'a [u8]);

    impl io::Read for Broken<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.0.is_empty() {
                return Err(io::Error::other("broken"));
            }
            // One byte at a time.
            io::Read::read(&mut self.0, &mut buffer[..1])
        }
    }

    #[test]
    fn errors_end_the_file() {
        let mut reader = CharReader::new(Broken(b"12, 3"));
        let mut storage = VecStorage::default();
        let read = from_file::<Error>(&mut reader, TextType::Byte, None, b",", &mut storage);
        assert_eq!(read, Ok(2));
        assert_eq!(storage.into_bytes(), [12, 3]);
        assert_eq!(reader.position(), 5);
        assert_eq!(reader.take_error().unwrap().to_string(), "broken");
        assert!(reader.take_error().is_none());
    }

    #[test]
    fn put_back() {
        let mut reader = CharReader::new(&b"ab"[..]);
        assert_eq!(reader.getc(), Some(b'a'));
        reader.ungetc(Some(b'x'));
        assert_eq!(reader.position(), 0);
        assert_eq!([reader.getc(), reader.getc()], [Some(b'x'), Some(b'b')]);
        assert_eq!([reader.getc(), reader.getc()], [None, None]);
        assert_eq!(reader.position(), 2);
        reader.ungetc(None);
        assert_eq!(reader.position(), 2);
    }

    #[test]
    fn half_precision() {
        let value = |bits: u16| match bits >> 10 {
            0 => f64::from(bits) * 2f64.powi(-24),
            exponent => f64::from(bits & 0x3FF | 0x400) * 2f64.powi(i32::from(exponent) - 25),
        };
        for bits in 0..0x7C00u16 {
            let (x, next) = (value(bits), value(bits + 1));
            assert_eq!(half_bits(x), bits);
            assert_eq!(half_bits(-x), bits | 0x8000);
            // Ties go to the even number, and the largest one is followed by
            // infinity.
            let middle = (x + next) / 2.0;
            assert_eq!(half_bits(middle.next_down()), bits);
            assert_eq!(half_bits(middle), bits + (bits & 1));
            assert_eq!(half_bits(middle.next_up()), bits + 1);
        }
        assert_eq!(half_bits(f64::INFINITY), 0x7C00);
        assert_eq!(half_bits(-1e300), 0xFC00);
        assert_eq!(half_bits(f64::MIN_POSITIVE), 0);
        assert_eq!(half_bits(-0.0), 0x8000);
        assert_eq!(half_bits(f64::from_bits(0x7FF8 << 48)), 0x7E00);
        // A payload that would be lost must not turn NaN into infinity.
        assert_eq!(half_bits(f64::from_bits(0xFFF0 << 48 | 1)), 0xFC01);
    }
}
