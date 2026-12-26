//! Numbers in texts and files for `fromstring` and `fromfile` (`fromstr_next_element` and its
//! companions in `_core/src/multiarray/ctors.c`, `*_fromstr` and `*_scan` in `arraytypes.c.src`,
//! `read_numberlike_string` in `_core/src/common/numpyos.c`).

use std::io::Read;

use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::element::{Complex, f16};
use rustynumpy_core::pytext::ascii_strtod;

/// Why reading stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stop {
    End,
    /// Something else follows.
    Mismatch,
}

/// A place from which numbers can be read.
pub trait Source {
    /// Write the next number to `at`.
    ///
    /// # Safety
    /// `at` must have room for an element of the type.
    unsafe fn number(&mut self, num: TypeNum, at: *mut u8) -> Result<(), Stop>;

    /// Go to the next number. A space in the separator stands for any amount of white space.
    fn separator(&mut self, sep: &[u8]) -> Result<(), Stop>;
}

/// Can numbers of this type be read?
pub fn is_readable(num: TypeNum, from_file: bool) -> bool {
    let is_date = matches!(num, TypeNum::DateTime | TypeNum::TimeDelta);
    (num.is_number() && num != TypeNum::CLongDouble) || num.is_bool() || (is_date && !from_file)
}

/// The separator with white space around it, and one space for each run of it (`swab_separator`).
pub fn normal_separator(sep: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sep.len() + 2);
    if sep.first().is_some_and(|&c| !is_space(c)) {
        out.push(b' ');
    }
    let mut after_space = false;
    for &c in sep {
        if !is_space(c) {
            out.push(c);
        } else if !after_space {
            out.push(b' ');
        }
        after_space = is_space(c);
    }
    // NumPy adds a space here only if there is one already, which changes nothing.
    out
}

/// `isspace` of C
fn is_space(c: u8) -> bool {
    matches!(c, b'\t'..=b'\r' | b' ')
}

/// The start of a text as a whole number, and its end. Too large numbers are saturated.
struct Digits {
    negative: bool,
    value: u64,
    overflow: bool,
    /// Were there any?
    found: bool,
    end: usize,
}

fn digits(text: &[u8], start: usize) -> (u64, bool, usize) {
    let (mut value, mut overflow, mut end) = (0u64, false, start);
    while let Some(digit) = text.get(end).map(|c| c.wrapping_sub(b'0')).filter(|&d| d < 10) {
        let next = value.checked_mul(10).and_then(|v| v.checked_add(digit.into()));
        overflow |= next.is_none();
        value = next.unwrap_or(u64::MAX);
        end += 1;
    }
    (value, overflow, end)
}

fn skip_space(text: &[u8], start: usize) -> usize {
    start + text[start..].iter().take_while(|&&c| is_space(c)).count()
}

fn whole_number(text: &[u8]) -> Digits {
    let start = skip_space(text, 0);
    let sign = text.get(start).copied().filter(|c| matches!(c, b'+' | b'-'));
    let first = start + sign.is_some() as usize;
    let (value, overflow, end) = digits(text, first);
    let found = end > first;
    let end = if found { end } else { 0 };
    Digits { negative: sign == Some(b'-'), value, overflow, found, end }
}

impl Digits {
    /// `strtoll`
    fn signed(&self) -> i64 {
        const LOWEST: u64 = 1 << 63;
        match (self.negative, self.value) {
            (false, value) => i64::try_from(value).unwrap_or(i64::MAX),
            (true, value) if value < LOWEST => -(value as i64),
            (true, _) => i64::MIN,
        }
    }
    /// `strtoull`
    fn unsigned(&self) -> u64 {
        match self.negative && !self.overflow {
            true => self.value.wrapping_neg(),
            false => self.value,
        }
    }
}

/// `PyOS_strtol`, which unlike `strtoll` takes a text without digits for a zero that ends after
/// the white space and the sign.
fn python_signed(text: &[u8]) -> (i64, usize) {
    let start = skip_space(text, 0);
    let sign = text.get(start).copied().filter(|c| matches!(c, b'+' | b'-'));
    let (value, end) = python_unsigned(text, start + sign.is_some() as usize);
    let negative = sign == Some(b'-');
    (Digits { negative, value, overflow: false, found: true, end }.signed_or_max(), end)
}

impl Digits {
    /// Too low numbers become the highest one in `PyOS_strtol`.
    fn signed_or_max(&self) -> i64 {
        match self.value > 1 << 63 {
            true => i64::MAX,
            false => self.signed(),
        }
    }
}

/// `PyOS_strtoul`
fn python_unsigned(text: &[u8], start: usize) -> (u64, usize) {
    let (value, _, end) = digits(text, skip_space(text, start));
    (value, end)
}

/// Write an integer as an element of the type, without the bits that do not fit.
///
/// # Safety
/// `at` must have room for an element of the type.
unsafe fn write_integer(num: TypeNum, at: *mut u8, bits: u64) {
    // SAFETY: passed on.
    unsafe {
        match num.itemsize() {
            1 => at.write(bits as u8),
            2 => at.cast::<u16>().write_unaligned(bits as u16),
            4 => at.cast::<u32>().write_unaligned(bits as u32),
            _ => at.cast::<u64>().write_unaligned(bits),
        }
    }
}

/// Write a floating point number as an element of the type.
///
/// # Safety
/// As above.
unsafe fn write_float(num: TypeNum, at: *mut u8, value: f64) {
    // SAFETY: passed on.
    unsafe {
        match num {
            TypeNum::Bool => at.write((value != 0.0) as u8),
            TypeNum::Half => {
                at.cast::<f16>().write_unaligned(rustynumpy_math::half::from_f64(value))
            }
            TypeNum::Float => at.cast::<f32>().write_unaligned(value as f32),
            _ => at.cast::<f64>().write_unaligned(value),
        }
    }
}

/// # Safety
/// As above.
unsafe fn write_complex(num: TypeNum, at: *mut u8, re: f64, im: f64) {
    // SAFETY: passed on.
    unsafe {
        match num {
            TypeNum::CFloat => {
                at.cast::<Complex<f32>>().write_unaligned(Complex::new(re as f32, im as f32));
            }
            _ => at.cast::<Complex<f64>>().write_unaligned(Complex::new(re, im)),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// texts

/// A text that has not been read yet.
pub struct Text<'a>(pub &'a [u8]);

impl Source for Text<'_> {
    unsafe fn number(&mut self, num: TypeNum, at: *mut u8) -> Result<(), Stop> {
        let text = self.0;
        // SAFETY: passed on.
        let end = unsafe {
            match num {
                TypeNum::LongLong | TypeNum::DateTime | TypeNum::TimeDelta => {
                    let read = whole_number(text);
                    write_integer(num, at, read.signed() as u64);
                    read.end
                }
                TypeNum::ULongLong => {
                    let read = whole_number(text);
                    write_integer(num, at, read.unsigned());
                    read.end
                }
                num if num.is_signed() => {
                    let (value, end) = python_signed(text);
                    write_integer(num, at, value as u64);
                    end
                }
                num if num.is_unsigned() => {
                    let (value, end) = python_unsigned(text, 0);
                    write_integer(num, at, value);
                    end
                }
                num if num.is_complex() => {
                    let (first, mut end) = ascii_strtod(text);
                    let (mut re, mut im) = (first, 0.0);
                    match text.get(end) {
                        Some(b'+' | b'-') => {
                            let (second, length) = ascii_strtod(&text[end..]);
                            end += length;
                            // Without `j` the text cannot be read any further.
                            if text.get(end) == Some(&b'j') {
                                im = second;
                                end += 1;
                            }
                        }
                        Some(b'j') => {
                            (re, im) = (0.0, first);
                            end += 1;
                        }
                        _ => {}
                    }
                    write_complex(num, at, re, im);
                    end
                }
                _ => {
                    let (value, end) = ascii_strtod(text);
                    write_float(num, at, value);
                    end
                }
            }
        };
        if end == 0 {
            return Err(if text.is_empty() { Stop::End } else { Stop::Mismatch });
        }
        self.0 = &text[end..];
        Ok(())
    }

    fn separator(&mut self, sep: &[u8]) -> Result<(), Stop> {
        let mut sep = sep;
        let mut at = 0;
        let result = loop {
            let Some(&c) = self.0.get(at) else { break Err(Stop::End) };
            match sep {
                [] if at > 0 => break Ok(()),
                // The separator is white space, and there is none.
                [] => break Err(Stop::Mismatch),
                [b' ', rest @ ..] => {
                    if !is_space(c) {
                        sep = rest;
                        continue;
                    }
                }
                [first, rest @ ..] if *first == c => sep = rest,
                _ => break Err(Stop::Mismatch),
            }
            at += 1;
        };
        self.0 = &self.0[at..];
        result
    }
}

// ---------------------------------------------------------------------------------------------
// files

/// A file with the one character that `ungetc` can put back.
pub struct Characters<R> {
    reader: R,
    back: Option<u8>,
    /// How many characters were taken out.
    pub position: u64,
}

/// NumPy reads no more characters of a number than this.
const LONGEST: usize = 120;

impl<R: Read> Characters<R> {
    /// `reader` should have a buffer.
    pub fn new(reader: R) -> Self {
        Characters { reader, back: None, position: 0 }
    }

    /// `getc`. Errors end the file.
    fn next(&mut self) -> Option<u8> {
        let c = self.back.take().or_else(|| {
            let mut one = [0];
            self.reader.read_exact(&mut one).ok().map(|()| one[0])
        });
        self.position += c.is_some() as u64;
        c
    }

    /// `ungetc`
    fn put_back(&mut self, c: Option<u8>) {
        if c.is_some() {
            self.back = c;
            self.position = self.position.saturating_sub(1);
        }
    }

    /// The first character after white space, or an error if there was nothing at all to read.
    fn after_space(&mut self) -> Result<Option<u8>, Stop> {
        let mut c = Some(self.next().ok_or(Stop::End)?);
        while c.is_some_and(is_space) {
            c = self.next();
        }
        Ok(c)
    }

    /// `fscanf(file, "%ld")`
    fn whole_number(&mut self) -> Result<Digits, Stop> {
        let mut c = self.after_space()?;
        if c.is_none() {
            return Err(Stop::End);
        }
        let mut text = Vec::new();
        while let Some(new) = c
            && (new.is_ascii_digit() || (text.is_empty() && matches!(new, b'+' | b'-')))
        {
            text.push(new);
            c = self.next();
        }
        self.put_back(c);
        let read = whole_number(&text);
        if read.found { Ok(read) } else { Err(Stop::Mismatch) }
    }

    /// `NumPyOS_ascii_ftolf`
    fn float(&mut self) -> Result<f64, Stop> {
        let c = self.after_space()?;
        let mut number = Number { source: self, c, text: Vec::new() };
        // Whatever fits is tried, even if the number is not complete.
        let _ = number.read();
        let Number { c, text, .. } = number;
        self.put_back(c);
        match ascii_strtod(&text) {
            (_, 0) => Err(Stop::Mismatch),
            (value, _) => Ok(value),
        }
    }
}

/// The characters of a floating point number (`read_numberlike_string`).
struct Number<'a, R> {
    source: &'a mut Characters<R>,
    c: Option<u8>,
    text: Vec<u8>,
}

impl<R: Read> Number<'_, R> {
    /// Take the next character if there is one that fits.
    fn take(&mut self, fits: impl Fn(u8) -> bool) -> Option<bool> {
        let Some(c) = self.c.filter(|&c| fits(c)) else { return Some(false) };
        if self.text.len() >= LONGEST {
            return None;
        }
        self.text.push(c);
        self.c = self.source.next();
        Some(true)
    }
    fn take_all(&mut self, fits: impl Fn(u8) -> bool) -> Option<usize> {
        let mut count = 0;
        while self.take(&fits)? {
            count += 1;
        }
        Some(count)
    }
    fn word(&mut self, word: &[u8]) -> Option<()> {
        word.iter().try_for_each(|w| self.take(|c| c.eq_ignore_ascii_case(w))?.then_some(()))
    }

    fn read(&mut self) -> Option<()> {
        let is_sign = |c| matches!(c, b'+' | b'-');
        let is_digit = |c: u8| c.is_ascii_digit();
        self.take(is_sign)?;
        if self.take(|c| matches!(c, b'n' | b'N'))? {
            self.word(b"an")?;
            if self.take(|c| c == b'(')? {
                self.take_all(|c| c.is_ascii_alphanumeric() || c == b'_')?;
                self.take(|c| c == b')')?;
            }
            return Some(());
        }
        if self.take(|c| matches!(c, b'i' | b'I'))? {
            return self.word(b"nfinity");
        }
        self.take_all(is_digit)?;
        if self.take(|c| c == b'.')? && self.take_all(is_digit)? == 0 {
            return None;
        }
        if self.take(|c| matches!(c, b'e' | b'E'))? {
            self.take(is_sign)?;
            self.take_all(is_digit)?;
        }
        Some(())
    }
}

impl<R: Read> Source for Characters<R> {
    unsafe fn number(&mut self, num: TypeNum, at: *mut u8) -> Result<(), Stop> {
        // SAFETY: passed on.
        unsafe {
            if num.is_signed() {
                write_integer(num, at, self.whole_number()?.signed() as u64);
            } else if num.is_unsigned() {
                write_integer(num, at, self.whole_number()?.unsigned());
            } else if num.is_complex() {
                // Even without a number, what looks like the rest of one is taken out of the file.
                let found = self.float();
                let first = *found.as_ref().unwrap_or(&0.0);
                let (mut re, mut im) = (first, 0.0);
                match self.next() {
                    sign @ Some(b'+' | b'-') => {
                        self.put_back(sign);
                        let second = self.float();
                        match (second, self.next()) {
                            (Ok(second), Some(b'j')) => im = second,
                            // Lets the next separator fail.
                            _ => self.put_back(Some(b'a')),
                        }
                    }
                    Some(b'j') => (re, im) = (0.0, first),
                    other => self.put_back(other),
                }
                found?;
                write_complex(num, at, re, im);
            } else {
                write_float(num, at, self.float()?);
            }
        }
        Ok(())
    }

    fn separator(&mut self, sep: &[u8]) -> Result<(), Stop> {
        let mut sep = sep;
        // The separator is white space that does not have to be there if something else preceded.
        let mut matched = false;
        loop {
            let c = self.next();
            let Some(value) = c else { return Err(Stop::End) };
            match sep {
                [] => {
                    self.put_back(c);
                    return if matched { Ok(()) } else { Err(Stop::Mismatch) };
                }
                [b' ', rest @ ..] => {
                    if is_space(value) {
                        matched = true;
                    } else {
                        sep = rest;
                        self.put_back(c);
                    }
                }
                [first, rest @ ..] if *first == value => {
                    (sep, matched) = (rest, true);
                }
                _ => {
                    self.put_back(c);
                    return Err(Stop::Mismatch);
                }
            }
        }
    }
}
