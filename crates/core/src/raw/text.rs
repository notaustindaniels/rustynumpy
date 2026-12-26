//! Reading numbers and separators from text (`multiarray/ctors.c`, the `fromstr` and `scan`
//! functions of `multiarray/arraytypes.c.src`, `common/numpyos.c`).
//!
//! NumPy reads strings with the functions of Python and files with `fscanf` or its own
//! scanner. They differ in what they accept and in what they skip, which is why there are two
//! of everything here.

use std::io::{self, Read};

use rustynumpy_math::real::ldexp;

use crate::element::c128;
use crate::pytext::ascii_strtod;

/// `isspace` in the C locale.
pub(super) fn is_space(c: u8) -> bool {
    matches!(c, b'\t'..=b'\r' | b' ')
}

fn count_spaces(s: &[u8]) -> usize {
    s.iter().take_while(|&&c| is_space(c)).count()
}

/// Why reading stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stop {
    /// All text was read.
    End,
    /// The rest is no number or not the separator.
    Unmatched,
}

/// The separator with every run of white space replaced by one space, with a space in front
/// and, if it ends with one, a second one (`swab_separator`).
pub(super) fn clean_separator(sep: &str) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(sep.len() + 2);
    if sep.as_bytes().first().is_some_and(|&c| !is_space(c)) {
        out.push(b' ');
    }
    let mut in_space = false;
    for &c in sep.as_bytes() {
        let space = is_space(c);
        if !space {
            out.push(c);
        } else if !in_space {
            out.push(b' ');
        }
        in_space = space;
    }
    if out.last() == Some(&b' ') {
        out.push(b' ');
    }
    out
}

// --------------------------------------------------------------------- //
// Strings
// --------------------------------------------------------------------- //

/// Skip the separator that must come next (`fromstr_skip_separator`). Spaces in it stand for
/// any white space, also none at all unless there is nothing else in the separator.
pub(super) fn skip_separator(text: &mut &[u8], sep: &[u8]) -> Result<(), Stop> {
    let mut rest = *text;
    let mut sep = sep.iter();
    let mut wanted = sep.next();
    let result = loop {
        let Some(&c) = rest.first() else { break Err(Stop::End) };
        match wanted {
            None if rest.len() < text.len() => break Ok(()),
            None => break Err(Stop::Unmatched),
            Some(b' ') if is_space(c) => {}
            Some(b' ') => {
                wanted = sep.next();
                continue;
            }
            Some(&s) if s == c => wanted = sep.next(),
            Some(_) => break Err(Stop::Unmatched),
        }
        rest = &rest[1..];
    };
    *text = rest;
    result
}

/// A number at the start of a string: its value, and how many bytes were read. The value
/// counts even if there are no digits, as long as something was read.
type Parsed<T> = (T, usize);

/// Decimal digits, or `None` if the number does not fit.
fn digits(s: &[u8]) -> Parsed<Option<u64>> {
    let len = s.iter().take_while(|c| c.is_ascii_digit()).count();
    let value =
        s[..len].iter().try_fold(0u64, |v, &c| v.checked_mul(10)?.checked_add(u64::from(c - b'0')));
    (value, len)
}

/// `PyOS_strtoul`: no sign is allowed.
pub(super) fn py_unsigned(s: &[u8]) -> Parsed<u64> {
    let start = count_spaces(s);
    let (value, len) = digits(&s[start..]);
    (value.unwrap_or(u64::MAX), start + len)
}

/// `PyOS_strtol`: there may be spaces after the sign, and numbers that are too small become
/// the largest one.
pub(super) fn py_signed(s: &[u8]) -> Parsed<i64> {
    let start = count_spaces(s);
    let sign = s.get(start).copied().filter(|c| matches!(c, b'+' | b'-'));
    let start = start + sign.is_some() as usize;
    let (magnitude, len) = py_unsigned(&s[start..]);
    let negative = sign == Some(b'-');
    let value = match i64::try_from(magnitude) {
        Ok(v) if negative => -v,
        Ok(v) => v,
        Err(_) if negative && magnitude == i64::MIN.unsigned_abs() => i64::MIN,
        Err(_) => i64::MAX,
    };
    (value, start + len)
}

/// Sign and digits as C reads them. Without digits, nothing is read.
fn c_integer(s: &[u8]) -> Option<(bool, Option<u64>, usize)> {
    let start = count_spaces(s);
    let sign = s.get(start).copied().filter(|c| matches!(c, b'+' | b'-'));
    let start = start + sign.is_some() as usize;
    let (magnitude, len) = digits(&s[start..]);
    (len > 0).then_some((sign == Some(b'-'), magnitude, start + len))
}

fn to_signed(negative: bool, magnitude: Option<u64>) -> i64 {
    match magnitude.map(i64::try_from) {
        Some(Ok(v)) if negative => -v,
        Some(Ok(v)) => v,
        _ if negative => i64::MIN,
        _ => i64::MAX,
    }
}

fn to_unsigned(negative: bool, magnitude: Option<u64>) -> u64 {
    match magnitude {
        Some(v) if negative => v.wrapping_neg(),
        Some(v) => v,
        None => u64::MAX,
    }
}

/// `strtoll`
pub(super) fn c_signed(s: &[u8]) -> Parsed<i64> {
    c_integer(s).map_or((0, 0), |(negative, v, len)| (to_signed(negative, v), len))
}

/// `strtoull`, which accepts negative numbers and wraps them.
pub(super) fn c_unsigned(s: &[u8]) -> Parsed<u64> {
    c_integer(s).map_or((0, 0), |(negative, v, len)| (to_unsigned(negative, v), len))
}

/// `NumPyOS_ascii_strtold`: like `ascii_strtod`, but text without a number is 0, and numbers
/// can be hexadecimal because `strtold` of the C library does the work.
pub(super) fn long_double(s: &[u8]) -> Parsed<f64> {
    let start = count_spaces(s);
    let sign = matches!(s.get(start), Some(b'+' | b'-')) as usize;
    if let Some((v, len)) = hexadecimal(&s[start + sign..]) {
        return (if s[start] == b'-' { -v } else { v }, start + sign + len);
    }
    let (v, len) = ascii_strtod(s);
    // Only white space was read.
    if len == start { (0.0, len) } else { (v, len) }
}

/// `0x1.8p3`, rounded once. The digits after `0x` are missing in other numbers.
fn hexadecimal(s: &[u8]) -> Option<Parsed<f64>> {
    if !matches!(s, [b'0', b'x' | b'X', ..]) {
        return None;
    }
    let (mut mantissa, mut exponent, mut sticky) = (0u64, 0i64, false);
    let (mut at, mut any, mut fraction) = (2, false, false);
    while let Some(&c) = s.get(at) {
        if c == b'.' && !fraction {
            fraction = true;
        } else if let Some(digit) = char::from(c).to_digit(16) {
            any = true;
            if mantissa >> 60 == 0 {
                mantissa = mantissa << 4 | u64::from(digit);
                exponent -= if fraction { 4 } else { 0 };
            } else {
                sticky |= digit != 0;
                exponent += if fraction { 0 } else { 4 };
            }
        } else {
            break;
        }
        at += 1;
    }
    if !any {
        return None;
    }
    if let Some(b'p' | b'P') = s.get(at) {
        let rest = &s[at + 1..];
        let sign = matches!(rest.first(), Some(b'+' | b'-')) as usize;
        let (value, len) = digits(&rest[sign..]);
        if len > 0 {
            // More is always 0 or infinite, because texts are shorter than that.
            let value = value.map_or(i64::MAX / 4, |v| v.min(i64::MAX as u64 / 4) as i64);
            exponent += if rest[0] == b'-' { -value } else { value };
            at += 1 + sign + len;
        }
    }
    if mantissa == 0 {
        return Some((0.0, at));
    }
    // Keep 53 bits, or fewer for subnormal numbers, and round to even.
    let bits = 64 - i64::from(mantissa.leading_zeros());
    let drop = (bits - 53).max(-1074 - exponent).max(0);
    let mut kept = if drop > 64 { 0 } else { (u128::from(mantissa) >> drop) as u64 };
    if drop > 0 && drop <= 64 {
        let half = 1u128 << (drop - 1);
        let rest = u128::from(mantissa) & ((1u128 << drop) - 1);
        let odd = kept & 1 == 1;
        kept += (rest > half || rest == half && (sticky || odd)) as u64;
    }
    let exponent = (exponent + drop).clamp(-10_000, 10_000) as i32;
    Some((ldexp(kept as f64, exponent), at))
}

/// `CDOUBLE_fromstr`: `1`, `1+2j` or `2j`.
pub(super) fn complex(s: &[u8]) -> Parsed<c128> {
    let (first, len) = ascii_strtod(s);
    match s.get(len) {
        Some(b'+' | b'-') => {
            let (second, more) = ascii_strtod(&s[len..]);
            let end = len + more;
            // Without a `j`, no separator can follow: that is an error, but not one of ours.
            match s.get(end) {
                Some(b'j') => (c128::new(first, second), end + 1),
                _ => (c128::new(first, 0.0), end),
            }
        }
        Some(b'j') => (c128::new(0.0, first), len + 1),
        _ => (c128::new(first, 0.0), len),
    }
}

// --------------------------------------------------------------------- //
// Files
// --------------------------------------------------------------------- //

/// The characters of a file, one of which can be put back (`FILE`).
pub(super) struct Stream<R> {
    reader: R,
    buffer: Box<[u8]>,
    len: usize,
    at: usize,
    /// Comes before the rest of the buffer: a character that was put back, but is not the one
    /// that was read last.
    pushed: Option<u8>,
    error: Option<io::Error>,
}

/// What a scan function returns: a value, or why there is none.
type Scanned<T> = Result<T, Stop>;

impl<R: Read> Stream<R> {
    pub fn new(reader: R) -> Self {
        let buffer = vec![0; 1 << 16].into();
        Stream { reader, buffer, len: 0, at: 0, pushed: None, error: None }
    }

    /// How many bytes were read but not used, and what went wrong. A character that was put
    /// back counts even if it was never in the file, as `ftell` has it.
    pub fn finish(self) -> (u64, io::Result<()>) {
        let unused = self.len - self.at + self.pushed.is_some() as usize;
        (unused as u64, self.error.map_or(Ok(()), Err))
    }

    fn fill(&mut self) {
        while self.error.is_none() {
            match self.reader.read(&mut self.buffer) {
                Ok(n) => {
                    (self.at, self.len) = (0, n);
                    return;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => self.error = Some(e),
            }
        }
        (self.at, self.len) = (0, 0);
    }

    #[inline]
    fn get(&mut self) -> Option<u8> {
        if let Some(c) = self.pushed.take() {
            return Some(c);
        }
        if self.at == self.len {
            self.fill();
        }
        let c = self.buffer[..self.len].get(self.at).copied();
        self.at += c.is_some() as usize;
        c
    }

    /// Put a character back, normally the one that [`Stream::get`] just returned (`ungetc`).
    #[inline]
    fn unget(&mut self, c: Option<u8>) {
        if c.is_none() {
            return;
        }
        if self.at > 0 && c == Some(self.buffer[self.at - 1]) {
            self.at -= 1;
        } else {
            self.pushed = c;
        }
    }

    /// `fromfile_skip_separator`. It differs from [`skip_separator`]: white space is matched if
    /// any was skipped since the last other character.
    pub fn skip_separator(&mut self, sep: &[u8]) -> Result<(), Stop> {
        let (mut at, mut start) = (0isize, 0isize);
        loop {
            let c = self.get();
            let Some(c) = c else { return Err(Stop::End) };
            match sep.get(at as usize) {
                None => {
                    self.unget(Some(c));
                    return if at != start { Ok(()) } else { Err(Stop::Unmatched) };
                }
                Some(b' ') if !is_space(c) => {
                    at += 1;
                    start += 1;
                    self.unget(Some(c));
                }
                Some(b' ') => {
                    if at == start {
                        start -= 1;
                    }
                }
                // In C, separators that are not ASCII are negative and never found.
                Some(&s) if s == c && s.is_ascii() => at += 1,
                Some(_) => {
                    self.unget(Some(c));
                    return Err(Stop::Unmatched);
                }
            }
        }
    }

    /// Sign, whether that is a minus, and digits (`fscanf` with `%ld` and `%lu`).
    fn integer(&mut self) -> Scanned<(bool, Option<u64>)> {
        let mut c = self.get();
        while c.is_some_and(is_space) {
            c = self.get();
        }
        if c.is_none() {
            return Err(Stop::End);
        }
        let negative = c == Some(b'-');
        if matches!(c, Some(b'+' | b'-')) {
            c = self.get();
        }
        let (mut value, mut any) = (Some(0u64), false);
        while let Some(digit) = c.filter(u8::is_ascii_digit) {
            value = value.and_then(|v| v.checked_mul(10)?.checked_add(u64::from(digit - b'0')));
            any = true;
            c = self.get();
        }
        self.unget(c);
        if any { Ok((negative, value)) } else { Err(Stop::Unmatched) }
    }

    pub fn signed(&mut self) -> Scanned<i64> {
        self.integer().map(|(negative, v)| to_signed(negative, v))
    }

    pub fn unsigned(&mut self) -> Scanned<u64> {
        self.integer().map(|(negative, v)| to_unsigned(negative, v))
    }

    /// `NumPyOS_ascii_ftolf`
    pub fn float(&mut self) -> Scanned<f64> {
        let text = self.number_text()?;
        let (value, len) = ascii_strtod(text.as_bytes());
        if len == 0 { Err(Stop::Unmatched) } else { Ok(value) }
    }

    /// `CDOUBLE_scan`
    pub fn complex(&mut self) -> Scanned<c128> {
        let first = self.float();
        // NumPy takes the next character even if there was no number.
        let next = self.get();
        // It also mistakes this one for the end of the file.
        let next = next.filter(|&c| c != 0xff);
        let value = |v: &Scanned<f64>| v.unwrap_or(0.0);
        let real = value(&first);
        let result = match next {
            Some(b'+' | b'-') => {
                self.unget(next);
                let second = self.float();
                let end = self.get();
                if second.is_ok() && end == Some(b'j') {
                    c128::new(real, value(&second))
                } else {
                    // NumPy puts an `a` in place of the next character, even if there is none.
                    // This is no number and rarely a separator.
                    self.unget(Some(b'a'));
                    c128::new(real, 0.0)
                }
            }
            Some(b'j') => c128::new(0.0, real),
            _ => {
                self.unget(next);
                c128::new(real, 0.0)
            }
        };
        first.map(|_| result)
    }

    /// The characters that can be the start of a number (`read_numberlike_string`). At most 120
    /// are read, so that longer numbers are not understood.
    fn number_text(&mut self) -> Scanned<NumberText> {
        let mut c = self.get();
        if c.is_none() {
            return Err(Stop::End);
        }
        while c.is_some_and(is_space) {
            c = self.get();
        }
        let mut text = NumberText { bytes: [0; 120], len: 0 };
        self.match_number(&mut c, &mut text);
        self.unget(c);
        if text.len == 0 { Err(Stop::Unmatched) } else { Ok(text) }
    }

    /// Move characters from `next` to `text` until one does not fit.
    fn match_number(&mut self, next: &mut Option<u8>, text: &mut NumberText) -> Option<()> {
        /// Take characters while they are as wanted. How many were there?
        fn many<R: Read>(
            stream: &mut Stream<R>,
            next: &mut Option<u8>,
            text: &mut NumberText,
            wanted: impl Fn(u8) -> bool,
        ) -> Option<usize> {
            let before = text.len;
            while let Some(c) = next.filter(|&c| wanted(c)) {
                text.push(c)?;
                *next = stream.get();
            }
            Some(text.len - before)
        }
        /// Take one character if it is as wanted.
        fn one<R: Read>(
            stream: &mut Stream<R>,
            next: &mut Option<u8>,
            text: &mut NumberText,
            wanted: impl Fn(u8) -> bool,
        ) -> Option<bool> {
            let Some(c) = next.filter(|&c| wanted(c)) else { return Some(false) };
            text.push(c)?;
            *next = stream.get();
            Some(true)
        }
        let is_sign = |c| matches!(c, b'+' | b'-');
        let is_digit = |c: u8| c.is_ascii_digit();

        one(self, next, text, is_sign)?;
        for word in [b"nan".as_slice(), b"infinity"] {
            if next.is_some_and(|c| c.eq_ignore_ascii_case(&word[0])) {
                for w in word {
                    if !one(self, next, text, |c| c.eq_ignore_ascii_case(w))? {
                        return None;
                    }
                }
                if word.len() == 3 && one(self, next, text, |c| c == b'(')? {
                    many(self, next, text, |c| c.is_ascii_alphanumeric() || c == b'_')?;
                    one(self, next, text, |c| c == b')')?;
                }
                return None;
            }
        }
        many(self, next, text, is_digit)?;
        if one(self, next, text, |c| c == b'.')? && many(self, next, text, is_digit)? == 0 {
            return None;
        }
        if one(self, next, text, |c| c.eq_ignore_ascii_case(&b'e'))? {
            one(self, next, text, is_sign)?;
            many(self, next, text, is_digit)?;
        }
        None
    }
}

struct NumberText {
    bytes: [u8; 120],
    len: usize,
}

impl NumberText {
    /// `None` if there is no room left.
    fn push(&mut self, c: u8) -> Option<()> {
        *self.bytes.get_mut(self.len)? = c;
        self.len += 1;
        Some(())
    }
    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}
