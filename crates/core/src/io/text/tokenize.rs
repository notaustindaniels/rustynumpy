//! Splits text into rows and fields (`tokenize.cpp`).
//!
//! A field that starts with the quote character is quoted: up to the next quote character,
//! delimiters, comments and line ends are part of it, and two quote characters stand for one. What
//! follows the closing quote belongs to the field too, but is no longer quoted. Quote characters
//! elsewhere are ordinary.

use super::encoding::{Decoded, Encoding};
use super::growth::grow;
use super::source::{TextChunk, TextSource};
use crate::error::Result;
use crate::strings::unicode;
use crate::{bail, err};

/// What `_load_from_filelike` calls control characters, and other options of the parser.
#[derive(Clone, Debug)]
pub(super) struct ParserConfig {
    /// `None` splits at white space, like `str.split()`.
    pub delimiter: Option<char>,
    pub quote: Option<char>,
    pub comment: Option<char>,
    pub imaginary_unit: Option<char>,
    /// Converters of the user get `bytes`.
    pub byte_converters: bool,
    /// Values for other dtypes than numbers and strings are stored as `bytes`.
    pub c_byte_converters: bool,
}

/// `Py_UNICODE_ISSPACE`
#[inline]
pub(super) fn is_space(c: u32) -> bool {
    match c {
        0..128 => matches!(c, 9..=13 | 28..=32),
        _ => unicode::is_space(c),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Start a new field.
    Init,
    /// At the beginning of a field, which may be quoted.
    CheckQuoted,
    Unquoted,
    Quoted,
    /// After a quote character inside of a quoted field.
    QuotedCheckDoubleQuote,
    /// In a comment or a line to skip.
    GotoLineEnd,
    /// After a `\r`.
    EatCrlf,
    LineEnd,
}

/// What is known about the current buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufferKind {
    MayContainNewline,
    /// The buffer is one line.
    IsLineEnd,
}

#[derive(Clone, Copy, Debug)]
struct Field {
    start: usize,
    quoted: bool,
}

/// The text that is being split.
#[derive(Debug, Default)]
struct Buffer {
    narrow: Vec<u8>,
    medium: Vec<u16>,
    wide: Vec<u32>,
    kind: Width,
    at: usize,
}

#[derive(Clone, Copy, Debug, Default)]
enum Width {
    #[default]
    Narrow,
    Medium,
    Wide,
}

impl Buffer {
    fn load(&mut self, chunk: TextChunk, encoding: &str) -> Result<()> {
        self.at = 0;
        self.narrow.clear();
        self.medium.clear();
        self.wide.clear();
        self.kind = Width::Narrow;
        match chunk {
            TextChunk::Str(s) if s.is_ascii() => self.narrow.extend_from_slice(s.as_bytes()),
            TextChunk::Latin1(s) => self.narrow.extend_from_slice(s),
            TextChunk::Ucs2(s) => {
                self.kind = Width::Medium;
                self.medium.extend_from_slice(s);
            }
            // Python does not even look at the encoding then.
            TextChunk::Bytes([]) => {}
            TextChunk::Bytes(s) => match encoding.parse::<Encoding>()?.decode(s)? {
                Decoded::Narrow(s) => self.narrow = s,
                Decoded::Wide(s) => {
                    self.kind = Width::Wide;
                    self.wide = s;
                }
            },
            TextChunk::Str(_) | TextChunk::Ucs4(_) => {
                self.kind = Width::Wide;
                chunk.append_to(&mut self.wide, Encoding::Utf8)?;
            }
        }
        Ok(())
    }

    fn len(&self) -> usize {
        match self.kind {
            Width::Narrow => self.narrow.len(),
            Width::Medium => self.medium.len(),
            Width::Wide => self.wide.len(),
        }
    }

    fn is_finished(&self) -> bool {
        self.at >= self.len()
    }
}

/// How the parser reads its source.
pub(super) struct Input<'a> {
    pub source: &'a mut dyn TextSource,
    /// The encoding of bytes. It may be unknown if there are none.
    pub encoding: &'a str,
    /// Read large chunks instead of lines.
    pub filelike: bool,
}

pub(super) struct Tokenizer {
    state: State,
    buffer_kind: BufferKind,
    buffer: Buffer,
    row: Row,
    /// Which characters below U+0100 end unquoted text.
    is_special: [bool; 256],
    classes: Classes,
    quote: u32,
}

/// The characters that end unquoted text.
struct Classes {
    delimiter: u32,
    comment: u32,
    is_whitespace: bool,
}

impl Classes {
    /// The state after this character of an unquoted field.
    fn classify(&self, c: u32) -> Option<State> {
        let is_delimiter = if self.is_whitespace { is_space(c) } else { c == self.delimiter };
        match c {
            0x0d => Some(State::EatCrlf),
            0x0a => Some(State::LineEnd),
            _ if is_delimiter => Some(State::Init),
            _ if c == self.comment => Some(State::GotoLineEnd),
            _ => None,
        }
    }
}

/// The fields of a row, one after the other.
#[derive(Debug, Default)]
struct Row {
    /// Each field ends with a null character, which conversions rely on. The length is the memory
    /// that there is: only the first `used` characters mean anything.
    text: Vec<u32>,
    used: usize,
    /// One more than there are fields, so that each has an end.
    fields: Vec<Field>,
}

impl Row {
    fn clear(&mut self) {
        self.used = 0;
        self.fields.clear();
    }

    #[inline]
    fn add_field(&mut self) -> Result<()> {
        if self.used == self.text.len() {
            self.reserve(1)?;
        }
        self.text[self.used] = 0;
        self.used += 1;
        if self.fields.len() == self.fields.capacity() {
            self.reserve_field()?;
        }
        self.fields.push(Field { start: self.used, quoted: false });
        Ok(())
    }

    fn push<T: Copy + Into<u32>>(&mut self, text: &[T]) -> Result<()> {
        if self.text.len() - self.used < text.len() {
            self.reserve(text.len())?;
        }
        for (out, &c) in self.text[self.used..].iter_mut().zip(text) {
            *out = c.into();
        }
        self.used += text.len();
        Ok(())
    }

    /// Append `text` up to the first character for which `ends` is true, and return its position.
    #[inline]
    fn push_until<T: Copy + Into<u32>>(
        &mut self,
        text: &[T],
        ends: impl Fn(u32) -> bool,
    ) -> Result<Option<usize>> {
        let mut done = 0;
        while done < text.len() {
            if self.used == self.text.len() {
                self.reserve(1)?;
            }
            let mut count = 0;
            for (out, &c) in self.text[self.used..].iter_mut().zip(&text[done..]) {
                let c = c.into();
                if ends(c) {
                    self.used += count;
                    return Ok(Some(done + count));
                }
                *out = c;
                count += 1;
            }
            self.used += count;
            done += count;
        }
        Ok(None)
    }

    #[cold]
    fn reserve(&mut self, count: usize) -> Result<()> {
        let (size, _) = self
            .used
            .checked_add(count)
            .and_then(|size| grow(size, 32, size_of::<u32>()))
            .ok_or_else(|| err!(Value, "line too long to handle while reading file."))?;
        self.text.try_reserve_exact(size - self.text.len()).map_err(|_| err!(Memory, ""))?;
        self.text.resize(size, 0);
        Ok(())
    }

    #[cold]
    fn reserve_field(&mut self) -> Result<()> {
        let (size, _) = grow(self.fields.len(), 4, size_of::<Field>())
            .ok_or_else(|| err!(Value, "too many columns found; cannot read file."))?;
        self.fields.try_reserve_exact(size - self.fields.len()).map_err(|_| err!(Memory, ""))
    }
}

/// No character: numbers above U+10FFFF never match one.
const NONE: u32 = u32::MAX;

impl Tokenizer {
    pub fn new(config: &ParserConfig) -> Tokenizer {
        let code = |c: Option<char>| c.map_or(NONE, u32::from);
        let mut out = Tokenizer {
            state: State::Init,
            buffer_kind: BufferKind::MayContainNewline,
            buffer: Buffer::default(),
            row: Row::default(),
            is_special: [false; 256],
            classes: Classes {
                delimiter: code(config.delimiter),
                comment: code(config.comment),
                is_whitespace: config.delimiter.is_none(),
            },
            quote: code(config.quote),
        };
        for c in 0..256u32 {
            out.is_special[c as usize] = out.classes.classify(c).is_some();
        }
        out
    }

    pub fn num_fields(&self) -> usize {
        // The last entry is only the end of the one before.
        self.row.fields.len().saturating_sub(1)
    }

    /// The text of a field.
    #[inline]
    pub fn field(&self, i: usize) -> &[u32] {
        let (start, end) = (self.row.fields[i].start, self.row.fields[i + 1].start - 1);
        &self.row.text[start..end]
    }

    /// Skip a line. Returns true at the end of the file.
    pub fn skip_line(&mut self, input: &mut Input) -> Result<bool> {
        self.state = State::GotoLineEnd;
        self.next_row(input)
    }

    /// `npy_tokenize`: read the next row, which has no fields if it is empty. Returns true if the
    /// file ended.
    pub fn next_row(&mut self, input: &mut Input) -> Result<bool> {
        self.row.clear();
        let mut finished = false;
        loop {
            let at_line_end = match self.buffer.kind {
                Width::Narrow => {
                    let text = std::mem::take(&mut self.buffer.narrow);
                    let result = self.scan(&text);
                    self.buffer.narrow = text;
                    result
                }
                Width::Medium => {
                    let text = std::mem::take(&mut self.buffer.medium);
                    let result = self.scan(&text);
                    self.buffer.medium = text;
                    result
                }
                Width::Wide => {
                    let text = std::mem::take(&mut self.buffer.wide);
                    let result = self.scan(&text);
                    self.buffer.wide = text;
                    result
                }
            }?;
            // The end of an item of a list ends a row even without `\n`, but not inside of quotes:
            // `['"a', 'b"']` is `ab`, as for Python's `csv` module.
            let is_line = self.buffer_kind == BufferKind::IsLineEnd;
            if at_line_end || is_line && self.state != State::Quoted {
                break;
            }
            let chunk = if input.filelike {
                input.source.next_chunk()?
            } else {
                input.source.next_line()?
            };
            let Some(chunk) = chunk else {
                finished = true;
                self.buffer_kind = BufferKind::MayContainNewline;
                break;
            };
            self.buffer.load(chunk, input.encoding)?;
            if input.filelike {
                self.buffer_kind = BufferKind::MayContainNewline;
                finished = self.buffer.is_finished();
            } else {
                self.buffer_kind = BufferKind::IsLineEnd;
            }
            if self.buffer.is_finished() {
                break;
            }
        }

        if std::mem::replace(&mut self.buffer_kind, BufferKind::MayContainNewline)
            == BufferKind::IsLineEnd
            && !self.buffer.is_finished()
        {
            bail!(
                Value,
                "Found an unquoted embedded newline within a single line of input.  This is \
                 currently not supported."
            );
        }

        self.row.add_field()?;
        // A single empty field is an empty line, and white space at the end of a line starts no
        // field if it is the delimiter.
        let count = self.num_fields();
        if (count == 1 || count > 0 && self.classes.is_whitespace)
            && !self.row.fields[0].quoted
            && self.field(count - 1).is_empty()
        {
            self.row.fields.pop();
        }
        self.state = State::Init;
        Ok(finished)
    }

    /// `tokenizer_core`: go on until the row ends, which returns true, or the buffer does.
    fn scan<T: Copy + Into<u32>>(&mut self, text: &[T]) -> Result<bool> {
        let at = |i: usize| -> u32 { text[i].into() };
        let mut pos = self.buffer.at.min(text.len());
        let mut state = self.state;
        let result = loop {
            if state == State::Init {
                self.row.add_field()?;
                state = State::CheckQuoted;
            }
            if pos == text.len() {
                break false;
            }
            match state {
                State::Init | State::LineEnd => unreachable!("handled at the end of each step"),
                State::CheckQuoted => {
                    if self.classes.is_whitespace {
                        let is_blank = |c: u32| is_space(c) && c != 0x0a && c != 0x0d;
                        while pos < text.len() && is_blank(at(pos)) {
                            pos += 1;
                        }
                        if pos == text.len() {
                            break false;
                        }
                    }
                    if at(pos) == self.quote {
                        if let Some(field) = self.row.fields.last_mut() {
                            field.quoted = true;
                        }
                        state = State::Quoted;
                        pos += 1;
                    } else {
                        state = State::Unquoted;
                    }
                }
                State::Unquoted => {
                    let rest = &text[pos..];
                    let (is_special, classes) = (&self.is_special, &self.classes);
                    let end = self.row.push_until(rest, |c| match is_special.get(c as usize) {
                        Some(is_special) => *is_special,
                        None => classes.classify(c).is_some(),
                    })?;
                    pos = match end {
                        Some(end) => {
                            if let Some(next) = self.classes.classify(rest[end].into()) {
                                state = next;
                            }
                            pos + end + 1
                        }
                        None => text.len(),
                    };
                }
                State::Quoted => {
                    let rest = &text[pos..];
                    let end = rest.iter().position(|&c| c.into() == self.quote);
                    self.row.push(&rest[..end.unwrap_or(rest.len())])?;
                    pos = match end {
                        Some(end) => {
                            state = State::QuotedCheckDoubleQuote;
                            pos + end + 1
                        }
                        None => text.len(),
                    };
                }
                State::QuotedCheckDoubleQuote => {
                    if at(pos) == self.quote {
                        self.row.push(&[self.quote])?;
                        state = State::Quoted;
                        pos += 1;
                    } else {
                        state = State::Unquoted;
                    }
                }
                State::GotoLineEnd => {
                    if self.buffer_kind == BufferKind::IsLineEnd {
                        pos = text.len();
                        state = State::LineEnd;
                    } else {
                        while pos < text.len() && !matches!(at(pos), 0x0a | 0x0d) {
                            pos += 1;
                        }
                        if pos < text.len() {
                            state = if at(pos) == 0x0d { State::EatCrlf } else { State::LineEnd };
                            pos += 1;
                        }
                    }
                }
                State::EatCrlf => {
                    pos += (at(pos) == 0x0a) as usize;
                    state = State::LineEnd;
                }
            }
            if state == State::LineEnd {
                break true;
            }
        };
        self.state = state;
        self.buffer.at = pos;
        Ok(result)
    }
}
