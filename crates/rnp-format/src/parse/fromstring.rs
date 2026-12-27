//! The text mode of `np.fromstring` and `np.fromfile`.
//!
//! Port of the `*_fromstr` and `*_scan` functions in
//! `numpy/_core/src/multiarray/arraytypes.c.src` and of `array_from_text` with its
//! helpers in `numpy/_core/src/multiarray/ctors.c`.

use super::is_space;
use super::numpyos::{
    ByteStream, ScanError, ascii_ftolf, ascii_ftolf_long, ascii_strtod, ascii_strtold, pyos_strtol,
    pyos_strtoul, scan_signed, scan_unsigned, strtoll, strtoull,
};
use crate::error::Error;
use rnp_math::{Complex, f16};

/// A dtype that can be read from text.
///
/// `i64` and `u64` are C's `long` and `unsigned long`.  Use [`LongLong`],
/// [`ULongLong`] and [`LongDouble`] for the dtypes `q`, `Q` and `g`, which follow
/// different rules.
pub trait TextNumber: Copy {
    /// `*_fromstr`: parses the start of the text and returns the value and the number
    /// of bytes consumed.  If nothing was consumed, there is no number.
    fn from_text(text: &[u8]) -> (Self, usize);

    /// `*_scan`: reads a value from a stream.
    fn scan<S: ByteStream>(stream: &mut S) -> Result<Self, ScanError>;
}

macro_rules! text_integer {
    ($parse:ident, $scan:ident: $($type:ident),*) => {
        $(impl TextNumber for $type {
            // Values that are out of range are truncated, like in C.
            fn from_text(text: &[u8]) -> ($type, usize) {
                let (value, len) = $parse(text);
                (value as $type, len)
            }

            fn scan<S: ByteStream>(stream: &mut S) -> Result<$type, ScanError> {
                $scan(stream).map(|value| value as $type)
            }
        })*
    };
}

text_integer!(pyos_strtol, scan_signed: i8, i16, i32, i64);
text_integer!(pyos_strtoul, scan_unsigned: u8, u16, u32, u64);

/// An element of the dtype `np.longlong`.  Also used for `datetime64` and
/// `timedelta64` in `np.fromstring`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct LongLong(pub i64);

impl TextNumber for LongLong {
    fn from_text(text: &[u8]) -> (LongLong, usize) {
        let (value, len) = strtoll(text);
        (LongLong(value), len)
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<LongLong, ScanError> {
        scan_signed(stream).map(LongLong)
    }
}

/// An element of the dtype `np.ulonglong`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct ULongLong(pub u64);

impl TextNumber for ULongLong {
    fn from_text(text: &[u8]) -> (ULongLong, usize) {
        let (value, len) = strtoull(text);
        (ULongLong(value), len)
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<ULongLong, ScanError> {
        scan_unsigned(stream).map(ULongLong)
    }
}

/// An element of the dtype `np.longdouble` on platforms where it is a double.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct LongDouble(pub f64);

impl TextNumber for LongDouble {
    fn from_text(text: &[u8]) -> (LongDouble, usize) {
        let result = ascii_strtold(text);
        (LongDouble(result.value), result.len)
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<LongDouble, ScanError> {
        ascii_ftolf_long(stream).map(LongDouble)
    }
}

/// An element of the target's native long double dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(transparent)]
pub struct NativeLongDouble(pub rnp_math::LongDouble);

impl TextNumber for NativeLongDouble {
    fn from_text(text: &[u8]) -> (Self, usize) {
        let result = super::numpyos::native_strtold(text);
        (Self(result.value), result.len)
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<Self, ScanError> {
        super::numpyos::scan_number(stream, Self::from_text)
    }
}

macro_rules! text_float {
    ($($type:ident => $convert:expr),*) => {
        $(impl TextNumber for $type {
            fn from_text(text: &[u8]) -> ($type, usize) {
                let (value, len) = ascii_strtod(text);
                ($convert(value), len)
            }

            fn scan<S: ByteStream>(stream: &mut S) -> Result<$type, ScanError> {
                ascii_ftolf(stream).map($convert)
            }
        })*
    };
}

text_float!(
    bool => |value: f64| value != 0.0,
    f16 => f16::from_f64,
    f32 => |value: f64| value as f32,
    f64 => |value: f64| value
);

impl TextNumber for Complex<f64> {
    fn from_text(text: &[u8]) -> (Complex<f64>, usize) {
        let (value, len) = ascii_strtod(text);
        match text.get(len) {
            Some(b'+' | b'-') => {
                let (imaginary, imaginary_len) = ascii_strtod(&text[len..]);
                let end = len + imaginary_len;
                if text.get(end) == Some(&b'j') {
                    (Complex::new(value, imaginary), end + 1)
                } else {
                    // The C code means to go back to the end of the real part, but does
                    // not: the text of the imaginary part is skipped.
                    (Complex::new(value, 0.0), end)
                }
            }
            Some(b'j') => (Complex::new(0.0, value), len + 1),
            _ => (Complex::new(value, 0.0), len),
        }
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<Complex<f64>, ScanError> {
        let first = ascii_ftolf(stream);
        // The C code goes on after a failure, which affects the state of the stream.
        let value = first.unwrap_or(0.0);
        let output = match stream.getc() {
            Some(sign @ (b'+' | b'-')) => {
                stream.ungetc(sign);
                let imaginary = ascii_ftolf(stream);
                match (imaginary, stream.getc()) {
                    (Ok(imaginary), Some(b'j')) => Complex::new(value, imaginary),
                    _ => {
                        // Push an invalid character to trigger the error for text that
                        // was not read entirely.
                        stream.ungetc(b'a');
                        Complex::new(value, 0.0)
                    }
                }
            }
            Some(b'j') => Complex::new(0.0, value),
            Some(other) => {
                // 0xff equals EOF as a signed char, which cannot be pushed back.
                if other != 0xff {
                    stream.ungetc(other);
                }
                Complex::new(value, 0.0)
            }
            None => Complex::new(value, 0.0),
        };
        first.map(|_| output)
    }
}

impl TextNumber for Complex<f32> {
    fn from_text(text: &[u8]) -> (Complex<f32>, usize) {
        let (value, len) = Complex::<f64>::from_text(text);
        (Complex::new(value.re as f32, value.im as f32), len)
    }

    fn scan<S: ByteStream>(stream: &mut S) -> Result<Complex<f32>, ScanError> {
        let value = Complex::<f64>::scan(stream)?;
        Ok(Complex::new(value.re as f32, value.im as f32))
    }
}

/// `swab_separator`: replaces each run of whitespace in the separator by a single
/// space and adds a space to both ends.
///
/// This simplifies the functions that skip separators.  To be exact, the space at the
/// end is only added if there is one already, which makes no difference.
fn clean_separator(separator: &[u8]) -> Vec<u8> {
    let separator = &separator[..separator
        .iter()
        .position(|&ch| ch == 0)
        .unwrap_or(separator.len())];
    let mut clean = Vec::with_capacity(separator.len() + 2);
    if separator.first().is_some_and(|&ch| !is_space(ch)) {
        clean.push(b' ');
    }
    let mut skip_space = false;
    for &ch in separator {
        if !is_space(ch) {
            clean.push(ch);
        } else if !skip_space {
            clean.push(b' ');
        }
        skip_space = is_space(ch);
    }
    if clean.last() == Some(&b' ') {
        clean.push(b' ');
    }
    clean
}

/// Why reading stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The end was reached: -1 in C.
    End,
    /// The text could not be read: -2 in C.
    Mismatch,
}

/// A source of elements and separators.
trait Source<T> {
    fn next_element(&mut self) -> Result<T, Stop>;
    /// Skips a separator prepared by [`clean_separator`].  Single spaces in it match
    /// any amount of whitespace, but a separator that consists of spaces only needs at
    /// least one.
    fn skip_separator(&mut self, separator: &[u8]) -> Result<(), Stop>;
}

/// The rest of a string.
struct Text<'a>(&'a [u8]);

impl<T: TextNumber> Source<T> for Text<'_> {
    /// `fromstr_next_element`.
    fn next_element(&mut self) -> Result<T, Stop> {
        match T::from_text(self.0) {
            (_, 0) if self.0.is_empty() => Err(Stop::End),
            (_, 0) => Err(Stop::Mismatch),
            (value, len) => {
                self.0 = &self.0[len..];
                Ok(value)
            }
        }
    }

    /// `fromstr_skip_separator`.
    fn skip_separator(&mut self, mut separator: &[u8]) -> Result<(), Stop> {
        let mut pos = 0;
        let result = loop {
            let Some(&ch) = self.0.get(pos) else {
                break Err(Stop::End);
            };
            match separator.split_first() {
                None if pos > 0 => break Ok(()),
                // The separator was whitespace that did not match.
                None => break Err(Stop::Mismatch),
                Some((b' ', rest)) => {
                    if !is_space(ch) {
                        separator = rest;
                        continue;
                    }
                }
                Some((&expected, rest)) => {
                    if expected != ch {
                        break Err(Stop::Mismatch);
                    }
                    separator = rest;
                }
            }
            pos += 1;
        };
        self.0 = &self.0[pos..];
        result
    }
}

struct File<'a, S>(&'a mut S);

impl<T: TextNumber, S: ByteStream> Source<T> for File<'_, S> {
    /// `fromfile_next_element`.
    fn next_element(&mut self) -> Result<T, Stop> {
        T::scan(self.0).map_err(|error| match error {
            ScanError::EndOfFile => Stop::End,
            ScanError::Mismatch => Stop::Mismatch,
        })
    }

    /// `fromfile_skip_separator`.
    fn skip_separator(&mut self, mut separator: &[u8]) -> Result<(), Stop> {
        // Whether anything was skipped.
        let mut matched = false;
        loop {
            let Some(ch) = self.0.getc() else {
                return Err(Stop::End);
            };
            match separator.split_first() {
                None => {
                    self.0.ungetc(ch);
                    return if matched { Ok(()) } else { Err(Stop::Mismatch) };
                }
                Some((b' ', rest)) => {
                    if is_space(ch) {
                        matched = true;
                    } else {
                        separator = rest;
                        self.0.ungetc(ch);
                    }
                }
                Some((&expected, rest)) => {
                    // fgetc returns an unsigned byte as int, whereas
                    // NumPy reads the separator through a C char pointer.
                    // On signed-char platforms these differ for non-ASCII
                    // bytes. In-memory parsing compares like types.
                    if i32::from(expected as std::ffi::c_char) != i32::from(ch) {
                        self.0.ungetc(ch);
                        return Err(Stop::Mismatch);
                    }
                    separator = rest;
                    matched = true;
                }
            }
        }
    }
}

/// `array_from_text`.
fn read_all<T>(
    source: &mut impl Source<T>,
    separator: &[u8],
    count: Option<usize>,
) -> Result<Vec<T>, Error> {
    let separator = clean_separator(separator);
    let mut items = Vec::new();
    while count.is_none_or(|count| items.len() < count) {
        let result = source.next_element().and_then(|item| {
            items.push(item);
            match source.skip_separator(&separator) {
                // If we read as much as requested the separator is optional.
                Err(_) if count == Some(items.len()) => Err(Stop::End),
                result => result,
            }
        });
        match result {
            Ok(()) => {}
            Err(Stop::End) => break,
            Err(Stop::Mismatch) => {
                return Err(Error::value(
                    "string or file could not be read to its end due to unmatched data",
                ));
            }
        }
    }
    Ok(items)
}

/// `np.fromstring` with a separator.
///
/// Reads up to `count` elements, or all of them.  There may be fewer elements than
/// requested.  The separator must not be empty, as this selects the binary mode in
/// NumPy.
///
/// ```
/// use rnp_format::parse::fromstring::from_string;
/// assert_eq!(from_string::<i32>(b"1, 2 ,3", b",", None).unwrap(), [1, 2, 3]);
/// assert_eq!(from_string::<f64>(b"1 2\n3", b" ", Some(2)).unwrap(), [1.0, 2.0]);
/// assert_eq!(
///     from_string::<f64>(b"1;2", b",", None).unwrap_err().message(),
///     "string or file could not be read to its end due to unmatched data"
/// );
/// ```
pub fn from_string<T: TextNumber>(
    text: &[u8],
    separator: &[u8],
    count: Option<usize>,
) -> Result<Vec<T>, Error> {
    read_all(&mut Text(text), separator, count)
}

/// `np.fromfile` with a separator.
///
/// See [`from_string`], but note that the accepted syntax is not entirely the same.
pub fn from_file<T: TextNumber, S: ByteStream>(
    stream: &mut S,
    separator: &[u8],
    count: Option<usize>,
) -> Result<Vec<T>, Error> {
    read_all(&mut File(stream), separator, count)
}

#[cfg(test)]
mod tests {
    use super::super::numpyos::ReadStream;
    use super::*;

    const UNMATCHED: &str = "string or file could not be read to its end due to unmatched data";

    /// Reads all elements both ways, which have to agree.
    fn read<T: TextNumber + PartialEq + std::fmt::Debug>(
        text: &str,
        separator: &str,
    ) -> Result<Vec<T>, Error> {
        let result = from_string(text.as_bytes(), separator.as_bytes(), None);
        let mut stream = ReadStream::new(text.as_bytes());
        assert_eq!(
            from_file(&mut stream, separator.as_bytes(), None),
            result,
            "{text}"
        );
        result
    }

    #[test]
    fn separators() {
        for (text, separator) in [
            ("1 2 3", " "),
            ("1\n\t2  3 ", " "),
            ("1,2,3", ","),
            ("1 , 2,\n3", ","),
            ("1,2,3,", ","),
            ("1 - 2 -  3", "-"),
            ("1 a b 2a  b3", " a   b"),
            ("1ab2ab3", "ab"),
        ] {
            assert_eq!(read(text, separator), Ok(vec![1.0, 2.0, 3.0]), "{text}");
        }
        for (text, separator) in [
            ("1 2", ","),
            ("1,2", " "),
            ("1,,2", ","),
            ("1a2", "ab"),
            ("1x", " "),
        ] {
            assert_eq!(
                read::<f64>(text, separator).unwrap_err().message(),
                UNMATCHED,
                "{text}"
            );
        }
        assert_eq!(read::<f64>("", ","), Ok(vec![]));
    }

    #[test]
    fn count() {
        let read = |count| from_string::<i64>(b"1 2 3 x", b" ", Some(count));
        assert_eq!(read(0), Ok(vec![]));
        assert_eq!(read(2), Ok(vec![1, 2]));
        assert_eq!(read(3), Ok(vec![1, 2, 3]));
        assert_eq!(read(4).unwrap_err().message(), UNMATCHED);
        // Fewer elements than requested.
        assert_eq!(from_string::<i64>(b"1 2", b" ", Some(5)), Ok(vec![1, 2]));
        // The separator behind the last element is optional.
        assert_eq!(from_string::<i64>(b"1,2;", b",", Some(2)), Ok(vec![1, 2]));
    }

    #[test]
    fn integers_wrap() {
        assert_eq!(read("300 -1", " "), Ok(vec![44i8, -1]));
        assert_eq!(read("70000", " "), Ok(vec![4464u16]));
        assert_eq!(read("-1", " "), Ok(vec![LongLong(-1)]));
        assert_eq!(read("-1", " "), Ok(vec![ULongLong(u64::MAX)]));
        // Only the functions for files accept negative numbers for unsigned types.
        assert!(from_string::<u8>(b"-1", b" ", None).is_err());
        let mut stream = ReadStream::new(&b"-1"[..]);
        assert_eq!(from_file::<u8, _>(&mut stream, b" ", None), Ok(vec![255]));
    }

    #[test]
    fn other_types() {
        assert_eq!(read("0 1 0.5 nan", " "), Ok(vec![false, true, true, true]));
        assert_eq!(
            read("1.5 1e6", " "),
            Ok(vec![f16::from_f64(1.5), f16::INFINITY])
        );
        assert_eq!(read("0.1", " "), Ok(vec![0.1f32]));
        assert_eq!(read("0.1", " "), Ok(vec![LongDouble(0.1)]));
        assert_eq!(from_string(b"0x10", b" ", None), Ok(vec![LongDouble(16.0)]));
    }

    #[test]
    fn complex_numbers() {
        let wanted = [(1.0, 0.0), (0.0, 2.0), (1.0, -2.0)];
        assert_eq!(
            read("1 2j 1-2j", " "),
            Ok(wanted.map(|(re, im)| Complex::new(re, im)).to_vec())
        );
        assert_eq!(
            read("1+2j,3", ","),
            Ok(vec![Complex::new(1f32, 2.0), Complex::new(3.0, 0.0)])
        );
        // An incomplete imaginary part is skipped in a string, but an error in a file.
        assert_eq!(
            from_string(b"1+2 3", b" ", None),
            Ok(vec![Complex::new(1.0, 0.0), Complex::new(3.0, 0.0)])
        );
        let mut stream = ReadStream::new(&b"1+2 3"[..]);
        let error = from_file::<Complex<f64>, _>(&mut stream, b" ", None).unwrap_err();
        assert_eq!(error.message(), UNMATCHED);
    }
}
