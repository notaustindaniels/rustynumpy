//! Where text comes from: lines, strings, streams of bytes and files (`stream_pyobject.c`, and
//! the parts of Python's `io` module that NumPy uses).

use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use super::encoding::{Decoded, Decoder, Encoding};
use crate::error::Result;
use crate::io::npy::{DataFile, DataSource, from_io};
use crate::{bail, err, pytext};

/// A piece of text or of bytes that are yet to be decoded.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum TextChunk<'a> {
    Str(&'a str),
    /// Encoded text.
    Bytes(&'a [u8]),
    /// Characters below U+0100, one byte each.
    Latin1(&'a [u8]),
    /// Characters below U+10000. Surrogates are characters of their own.
    Ucs2(&'a [u16]),
    /// Code points, surrogates included.
    Ucs4(&'a [u32]),
}

impl TextChunk<'_> {
    /// The number of characters or bytes is zero.
    pub fn is_empty(&self) -> bool {
        match self {
            TextChunk::Str(s) => s.is_empty(),
            TextChunk::Bytes(s) | TextChunk::Latin1(s) => s.is_empty(),
            TextChunk::Ucs2(s) => s.is_empty(),
            TextChunk::Ucs4(s) => s.is_empty(),
        }
    }

    /// Append the code points to `out`; bytes are decoded.
    pub(super) fn append_to(&self, out: &mut Vec<u32>, encoding: Encoding) -> Result<()> {
        match self {
            TextChunk::Str(s) if s.is_ascii() => out.extend(s.bytes().map(u32::from)),
            TextChunk::Str(s) => out.extend(s.chars().map(u32::from)),
            TextChunk::Latin1(s) => out.extend(s.iter().map(|&c| u32::from(c))),
            TextChunk::Ucs2(s) => out.extend(s.iter().map(|&c| u32::from(c))),
            TextChunk::Ucs4(s) => out.extend_from_slice(s),
            TextChunk::Bytes(s) => match encoding.decode(s)? {
                Decoded::Narrow(s) => out.extend(s.into_iter().map(u32::from)),
                Decoded::Wide(s) => out.extend(s),
            },
        }
        Ok(())
    }
}

/// Text that [`loadtxt_source`](super::loadtxt_source) and the other readers can read: a file
/// that was opened already, or any iterator over lines.
///
/// [`Lines`], [`Text`], [`ByteLines`] and [`TextFile`] implement it.
pub trait TextSource {
    /// The next line including its end, `None` after the last one. The last line may lack the
    /// `\n`; so may the items of a list, which are lines all the same.
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>>;

    /// The next part of a file: any number of characters but zero, `None` at the end.
    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        self.next_line()
    }

    /// The encoding of [`TextChunk::Bytes`], if the source knows it.
    fn encoding(&self) -> Option<&str> {
        None
    }

    /// What `str(file)` is in Python, for messages.
    fn name(&self) -> String {
        "<text>".to_owned()
    }
}

impl<T: TextSource + ?Sized> TextSource for &mut T {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        (**self).next_line()
    }
    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        (**self).next_chunk()
    }
    fn encoding(&self) -> Option<&str> {
        (**self).encoding()
    }
    fn name(&self) -> String {
        (**self).name()
    }
}

impl<T: TextSource + ?Sized> TextSource for Box<T> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        (**self).next_line()
    }
    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        (**self).next_chunk()
    }
    fn encoding(&self) -> Option<&str> {
        (**self).encoding()
    }
    fn name(&self) -> String {
        (**self).name()
    }
}

/// An item of a list of lines: `str`, `bytes` or code points.
pub trait Line {
    #[doc(hidden)]
    fn as_chunk(&self) -> TextChunk<'_>;
}

impl Line for str {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Str(self)
    }
}
impl Line for String {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Str(self)
    }
}
impl Line for [u8] {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Bytes(self)
    }
}
impl Line for Vec<u8> {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Bytes(self)
    }
}
impl Line for [u32] {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Ucs4(self)
    }
}
impl Line for Vec<u32> {
    fn as_chunk(&self) -> TextChunk<'_> {
        TextChunk::Ucs4(self)
    }
}
impl<L: Line + ?Sized> Line for &L {
    fn as_chunk(&self) -> TextChunk<'_> {
        (**self).as_chunk()
    }
}

/// The items of an iterator as lines: `np.loadtxt(["1 2", "3 4"])`.
#[derive(Debug)]
pub struct Lines<I: Iterator> {
    iter: I,
    current: Option<I::Item>,
    name: String,
}

impl<I: Iterator<Item: Line>> Lines<I> {
    pub fn new(lines: impl IntoIterator<IntoIter = I>) -> Lines<I> {
        Lines { iter: lines.into_iter(), current: None, name: "<lines>".to_owned() }
    }

    /// Set what messages call this source.
    pub fn named(mut self, name: impl Into<String>) -> Lines<I> {
        self.name = name.into();
        self
    }
}

impl<'a, L: Line> Lines<std::slice::Iter<'a, L>> {
    /// A list, which messages show as Python does.
    pub fn list(lines: &'a [L]) -> Self {
        let items: Vec<String> = lines
            .iter()
            .map(|line| match line.as_chunk() {
                TextChunk::Bytes(s) => pytext::repr_bytes(s),
                text => {
                    let mut codes = Vec::new();
                    // Only bytes can fail.
                    let _ = text.append_to(&mut codes, Encoding::Latin1);
                    pytext::repr_str(&codes)
                }
            })
            .collect();
        Lines::new(lines).named(format!("[{}]", items.join(", ")))
    }
}

impl<I: Iterator<Item: Line>> TextSource for Lines<I> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        self.current = self.iter.next();
        Ok(self.current.as_ref().map(Line::as_chunk))
    }
    fn name(&self) -> String {
        self.name.clone()
    }
}

/// A string as a file, like Python's `StringIO`: only `\n` ends a line.
#[derive(Clone, Debug)]
pub struct Text<'a> {
    rest: &'a str,
}

impl<'a> Text<'a> {
    pub fn new(text: &'a str) -> Text<'a> {
        Text { rest: text }
    }
}

impl TextSource for Text<'_> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        let end = self.rest.find('\n').map_or(self.rest.len(), |i| i + 1);
        let (line, rest) = self.rest.split_at(end);
        self.rest = rest;
        Ok(Some(TextChunk::Str(line)))
    }
    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        let text = std::mem::take(&mut self.rest);
        Ok((!text.is_empty()).then_some(TextChunk::Str(text)))
    }
    fn name(&self) -> String {
        "<_io.StringIO object>".to_owned()
    }
}

/// A stream of bytes, like a file that Python opened in binary mode: only `\n` ends a line, and
/// the reader chooses the encoding.
#[derive(Debug)]
pub struct ByteLines<R> {
    stream: BufReader<R>,
    buffer: Vec<u8>,
}

impl<R: Read> ByteLines<R> {
    pub fn new(stream: R) -> ByteLines<R> {
        ByteLines { stream: BufReader::new(stream), buffer: Vec::new() }
    }
}

impl<R: Read> TextSource for ByteLines<R> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        self.buffer.clear();
        self.stream.read_until(b'\n', &mut self.buffer).map_err(from_io)?;
        Ok((!self.buffer.is_empty()).then_some(TextChunk::Bytes(&self.buffer)))
    }
    fn name(&self) -> String {
        "<_io.BufferedReader>".to_owned()
    }
}

/// Characters that are read at once.
const READ_CHUNK_SIZE: usize = 1 << 14;
/// Bytes that Python's text files decode at once at least.
const DECODE_SIZE: usize = 8192;

/// A stream of encoded text, like a file that Python opened in text mode: `\r\n` and `\r` end
/// lines too and become `\n`.
#[derive(Debug)]
pub struct TextFile<R> {
    stream: R,
    decoder: Decoder,
    encoding: String,
    name: String,
    /// Decoded text; everything before `at` was returned already.
    text: Decoded,
    at: usize,
    /// The last character was a `\r`, whose `\n` may follow.
    pending_cr: bool,
    /// Bytes per character so far.
    ratio: f64,
    ended: bool,
    bytes: Vec<u8>,
}

impl TextFile<DataFile> {
    /// Open a file by name with a [`DataSource`], which also finds and unpacks compressed ones.
    /// The default encoding is UTF-8.
    pub fn open(path: impl AsRef<Path>, encoding: Option<&str>) -> Result<TextFile<DataFile>> {
        let path = path_str(path.as_ref())?;
        if encoding.is_some_and(|name| name.contains('\0')) {
            bail!(Value, "embedded null character");
        }
        let file = DataSource::new(Some("."))?.open(path, "rt")?;
        let mut out = TextFile::new(file, encoding)?;
        out.name = path.to_owned();
        Ok(out)
    }
}

/// The names of files go through `DataSource`, which works on text.
pub(super) fn path_str(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| err!(Value, "names of text files must be valid UTF-8"))
}

impl<R: Read> TextFile<R> {
    /// The default encoding is UTF-8.
    pub fn new(stream: R, encoding: Option<&str>) -> Result<TextFile<R>> {
        let name = encoding.unwrap_or("UTF-8");
        Ok(TextFile {
            stream,
            decoder: Decoder::new(name.parse()?),
            encoding: name.to_owned(),
            name: "<_io.TextIOWrapper>".to_owned(),
            text: Decoded::Narrow(Vec::new()),
            at: 0,
            pending_cr: false,
            ratio: 0.0,
            ended: false,
            bytes: Vec::new(),
        })
    }

    /// `textiowrapper_read_chunk`: decode more bytes, enough for about `wanted` characters.
    fn read_more(&mut self, wanted: usize) -> Result<()> {
        let size = DECODE_SIZE.max((self.ratio.max(1.0) * wanted as f64) as usize);
        self.bytes.resize(size, 0);
        let count = loop {
            match self.stream.read(&mut self.bytes) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                result => break result.map_err(from_io)?,
            }
        };
        self.ended = count == 0;
        let new = self.decoder.decode(&self.bytes[..count.min(size)], self.ended)?;
        let decoded = new.len();
        self.ratio = if decoded > 0 { count as f64 / decoded as f64 } else { 0.0 };
        self.forget_returned();
        self.append(new);
        Ok(())
    }

    fn forget_returned(&mut self) {
        let at = std::mem::take(&mut self.at);
        match &mut self.text {
            Decoded::Narrow(v) => drop(v.drain(..at)),
            Decoded::Wide(v) => drop(v.drain(..at)),
        }
    }

    /// Append text with its line ends translated (`IncrementalNewlineDecoder`).
    fn append(&mut self, new: Decoded) {
        match (&mut self.text, new) {
            (Decoded::Narrow(out), Decoded::Narrow(new)) => {
                translate(out, &new, &mut self.pending_cr);
            }
            (Decoded::Wide(out), Decoded::Wide(new)) => translate(out, &new, &mut self.pending_cr),
            (Decoded::Wide(out), new) => {
                translate(out, &new.into_code_points(), &mut self.pending_cr);
            }
            (old, Decoded::Wide(new)) => {
                let mut out = std::mem::replace(old, Decoded::Wide(vec![])).into_code_points();
                translate(&mut out, &new, &mut self.pending_cr);
                *old = Decoded::Wide(out);
            }
        }
    }

    /// The next `count` characters.
    fn take(&mut self, count: usize) -> TextChunk<'_> {
        let start = self.at;
        self.at += count;
        match &self.text {
            Decoded::Narrow(v) => TextChunk::Latin1(&v[start..self.at]),
            Decoded::Wide(v) => TextChunk::Ucs4(&v[start..self.at]),
        }
    }
}

/// Append `new` with `\r\n` and `\r` replaced by `\n`. A `\r` at the end is replaced at once, and
/// a `\n` that starts the next piece is left out then.
fn translate<T: Copy + Eq + From<u8>>(out: &mut Vec<T>, new: &[T], pending_cr: &mut bool) {
    let (cr, lf) = (T::from(b'\r'), T::from(b'\n'));
    let Some((&first, &last)) = new.first().zip(new.last()) else { return };
    let mut rest = if *pending_cr && first == lf { &new[1..] } else { new };
    *pending_cr = last == cr;
    // Much faster than looking for positions.
    if !rest.contains(&cr) {
        return out.extend_from_slice(rest);
    }
    while let Some(i) = rest.iter().position(|&c| c == cr) {
        out.extend_from_slice(&rest[..i]);
        out.push(lf);
        rest = &rest[i + 1..];
        rest = if rest.first() == Some(&lf) { &rest[1..] } else { rest };
    }
    out.extend_from_slice(rest);
}

impl<R: Read> TextSource for TextFile<R> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        let mut searched = 0;
        loop {
            let from = self.at + searched;
            let end = match &self.text {
                Decoded::Narrow(v) => v[from..].iter().position(|&c| c == b'\n'),
                Decoded::Wide(v) => v[from..].iter().position(|&c| c == '\n' as u32),
            };
            if let Some(i) = end {
                return Ok(Some(self.take(searched + i + 1)));
            }
            searched = self.text.len() - self.at;
            if self.ended {
                return Ok((searched > 0).then(|| self.take(searched)));
            }
            self.read_more(0)?;
        }
    }

    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        loop {
            let available = self.text.len() - self.at;
            if available >= READ_CHUNK_SIZE || self.ended {
                let count = available.min(READ_CHUNK_SIZE);
                return Ok((count > 0).then(|| self.take(count)));
            }
            self.read_more(READ_CHUNK_SIZE - available)?;
        }
    }

    fn encoding(&self) -> Option<&str> {
        Some(&self.encoding)
    }
    fn name(&self) -> String {
        self.name.clone()
    }
}
