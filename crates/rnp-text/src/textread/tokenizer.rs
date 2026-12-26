//! Splits lines into fields, ported from `textreading/tokenize.cpp`.
//!
//! For quoting to be activated, the first character of a field has to be the
//! quote character, after leading whitespace if that is ignored.  While quoting
//! is active, delimiters and newlines are part of the field, and two quote
//! characters stand for one.  A single quote character ends quoting, and the
//! rest of the field is treated as if it was not quoted.  With the delimiter
//! `,` and the quote character `"` the fields of
//!
//! ```text
//! 12.3,"New York, NY","3'2""","ABC"DEF,XY"Z
//! ```
//!
//! are `12.3`, `New York, NY`, `3'2"`, `ABCDEF` and `XY"Z`.

use super::ReadError;
use super::config::ParserConfig;
use super::growth::grow_size_and_multiply;
use super::stream::{BufferState, Chunk, Stream};
use crate::error::Error;
use crate::unicode::is_space;

/// Stands for a control character that is not used.  It is not a valid
/// character.
const UNUSED: u32 = u32::MAX;

const CR: u32 = b'\r' as u32;
const LF: u32 = b'\n' as u32;

/// `tokenizer_parsing_state`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before a field.
    Init,
    CheckQuoted,
    Unquoted,
    UnquotedWhitespace,
    Quoted,
    QuotedCheckDoubleQuote,
    LineEnd,
    /// After a `\r`, which may be followed by a `\n`.
    EatCrLf,
    /// In a comment or a line that is skipped.
    GotoLineEnd,
}

/// `field_info`
#[derive(Debug, Clone, Copy)]
struct Field {
    offset: usize,
    quoted: bool,
}

/// Result of reading a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    /// There may be more rows.
    More,
    /// The end of the file was reached.  The last row may still have fields.
    Finished,
}

/// Splits the text of a stream into rows and fields (`tokenizer_state`).
///
/// All fields of the current row are copied.  That makes it easy to use columns
/// in any order, counted from the start or the end.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    delimiter: u32,
    quote: u32,
    comment: u32,
    ignore_leading_whitespace: bool,
    /// Either `Unquoted` or `UnquotedWhitespace`.
    unquoted_state: State,
    state: State,
    buffer_state: BufferState,
    /// Position in the current buffer of the stream.
    position: usize,
    /// The fields of the current row.  There is a NUL before each of them and
    /// at the end.
    text: Vec<u32>,
    /// The start of every field and, as an additional field, the end of the last
    /// one plus one.
    fields: Vec<Field>,
    num_fields: usize,
}

impl Tokenizer {
    /// Creates a tokenizer for a stream that has not been read yet.
    pub fn new(config: &ParserConfig) -> Self {
        let whitespace = config.delimiter.is_none();
        Tokenizer {
            delimiter: config.delimiter.unwrap_or(UNUSED),
            quote: config.quote.unwrap_or(UNUSED),
            comment: config.comment.unwrap_or(UNUSED),
            ignore_leading_whitespace: whitespace,
            unquoted_state: if whitespace {
                State::UnquotedWhitespace
            } else {
                State::Unquoted
            },
            state: State::Init,
            buffer_state: BufferState::MayContainNewline,
            position: 0,
            text: Vec::with_capacity(32),
            fields: Vec::with_capacity(4),
            num_fields: 0,
        }
    }

    /// Number of fields in the current row, zero if it is empty.
    #[inline]
    pub fn num_fields(&self) -> usize {
        self.num_fields
    }

    /// The characters of a field.
    ///
    /// # Panics
    /// If `index` is not less than [`num_fields`](Self::num_fields).
    #[inline]
    pub fn field(&self, index: usize) -> &[u32] {
        assert!(index < self.num_fields);
        &self.text[self.fields[index].offset..self.fields[index + 1].offset - 1]
    }

    /// Skips a line, including quoted newlines.
    pub fn skip_line<E>(
        &mut self,
        stream: &mut (impl Stream<E> + ?Sized),
    ) -> Result<RowStatus, ReadError<E>> {
        self.state = State::GotoLineEnd;
        self.next_row(stream)
    }

    /// `npy_tokenize`: reads the next row.  All calls have to use the same
    /// stream.
    ///
    /// After an error there are no fields.  The next call continues behind it, so
    /// that part of a row may be missing.
    pub fn next_row<E>(
        &mut self,
        stream: &mut (impl Stream<E> + ?Sized),
    ) -> Result<RowStatus, ReadError<E>> {
        let mut status = RowStatus::More;
        self.text.clear();
        self.fields.clear();
        self.num_fields = 0;

        if self.state == State::Init {
            self.start_field()?;
        }

        // Read buffers until the row ends, typically at the end of a line or of
        // the file.
        let mut chunk = stream.chunk();
        loop {
            if self.position >= chunk.len() {
                if self.buffer_state == BufferState::IsLineEnd && self.state != State::Quoted {
                    // The line is finished.  If a quoted field is not closed and
                    // the "line" does not end with a newline, the field will
                    // not have one either: ['"a', 'b"'] has a single field `ab`,
                    // as for Python's `csv.reader`.
                    break;
                }
                self.buffer_state = stream.next_buffer().map_err(ReadError::External)?;
                self.position = 0;
                chunk = stream.chunk();
                if self.buffer_state == BufferState::IsFileEnd {
                    status = RowStatus::Finished;
                    self.position = chunk.len();
                    break;
                }
                if chunk.is_empty() {
                    // An empty line.
                    break;
                }
            }

            match chunk {
                Chunk::Ucs1(s) => self.read_buffer(s),
                Chunk::Ucs2(s) => self.read_buffer(s),
                Chunk::Ucs4(s) => self.read_buffer(s),
            }?;
            if self.state == State::LineEnd {
                break;
            }
        }

        self.state = State::Init;

        if self.buffer_state == BufferState::IsLineEnd {
            // Make sure that this line is not touched again.
            self.buffer_state = BufferState::MayContainNewline;
            let finished = self.position >= chunk.len();
            self.position = chunk.len();
            if !finished {
                return Err(ReadError::Error(Error::value(
                    "Found an unquoted embedded newline within a single line of input.  \
                     This is currently not supported.",
                )));
            }
        }

        self.add_field()?;
        self.num_fields = self.fields.len() - 1;

        // A field is started at the beginning of a row and after each delimiter.
        // The last one has to be ignored if it is empty and either the only one,
        // because the line is empty, or if the fields are split at whitespace.
        // (Like the original, this looks whether the *first* field is quoted.)
        if self.num_fields == 1
            || (self.num_fields > 0 && self.unquoted_state == State::UnquotedWhitespace)
        {
            let last = self.fields[self.num_fields - 1].offset;
            let end = self.fields[self.num_fields].offset;
            if !self.fields[0].quoted && end - last == 1 {
                self.num_fields -= 1;
            }
        }
        Ok(status)
    }

    /// Begins a field after the start of a row or a delimiter.
    #[inline]
    fn start_field<E>(&mut self) -> Result<(), ReadError<E>> {
        self.add_field()?;
        self.state = State::CheckQuoted;
        Ok(())
    }

    /// `add_field`: ends the previous field and adds a new one.
    #[inline]
    fn add_field<E>(&mut self) -> Result<(), ReadError<E>> {
        reserve(&mut self.text, 1, 32, LINE_TOO_LONG)?;
        self.text.push(0);
        reserve(&mut self.fields, 1, 4, TOO_MANY_COLUMNS)?;
        self.fields.push(Field {
            offset: self.text.len(),
            quoted: false,
        });
        Ok(())
    }

    /// Reads the current buffer until it or the row ends.
    fn read_buffer<E, U: Copy + Into<u32>>(&mut self, chunk: &[U]) -> Result<(), ReadError<E>> {
        while let Some(rest @ [_, ..]) = chunk.get(self.position..) {
            self.advance(rest)?;
            match self.state {
                State::Init => self.start_field()?,
                State::LineEnd => break,
                _ => {}
            }
        }
        Ok(())
    }

    /// Copies characters to the current field (`copy_to_field_buffer`) up to the
    /// first one for which `next_state` returns a state, and skips that one.
    ///
    /// This may also stop earlier.
    #[inline(always)]
    fn copy_until<E, U: Copy + Into<u32>>(
        &mut self,
        rest: &[U],
        next_state: impl Fn(u32) -> Option<State>,
    ) -> Result<(), ReadError<E>> {
        /// Maximum number of characters to make room for in advance.
        const BLOCK_SIZE: usize = 1024;

        let block = &rest[..rest.len().min(BLOCK_SIZE)];
        reserve(&mut self.text, block.len(), 32, LINE_TOO_LONG)?;
        let mut copied = 0;
        let mut found = None;
        for (slot, &c) in self.text.spare_capacity_mut().iter_mut().zip(block) {
            let c = c.into();
            found = next_state(c);
            if found.is_some() {
                break;
            }
            slot.write(c);
            copied += 1;
        }
        // SAFETY: the first `copied` elements of the spare capacity have been
        // initialized.
        unsafe { self.text.set_len(self.text.len() + copied) };
        self.position += copied;
        if let Some(state) = found {
            self.state = state;
            self.position += 1;
        }
        Ok(())
    }

    /// `tokenizer_core`: reads at least one of the characters that are left or
    /// changes the state.
    #[inline(always)]
    fn advance<E, U: Copy + Into<u32>>(&mut self, rest: &[U]) -> Result<(), ReadError<E>> {
        let mut rest = rest;
        if self.state == State::CheckQuoted {
            if self.ignore_leading_whitespace {
                let skipped = rest
                    .iter()
                    .position(|&c| {
                        let c = c.into();
                        !is_space(c) || c == CR || c == LF
                    })
                    .unwrap_or(rest.len());
                rest = &rest[skipped..];
                self.position += skipped;
            }
            let Some(&first) = rest.first() else {
                return Ok(());
            };
            if first.into() == self.quote {
                if let Some(field) = self.fields.last_mut() {
                    field.quoted = true;
                }
                self.state = State::Quoted;
                self.position += 1;
                rest = &rest[1..];
            } else {
                self.state = self.unquoted_state;
            }
        }

        let (delimiter, quote, comment) = (self.delimiter, self.quote, self.comment);
        match self.state {
            State::Unquoted => self.copy_until(rest, |c| {
                if c == CR {
                    Some(State::EatCrLf)
                } else if c == LF {
                    Some(State::LineEnd)
                } else if c == delimiter {
                    Some(State::Init)
                } else if c == comment {
                    Some(State::GotoLineEnd)
                } else {
                    None
                }
            })?,

            State::UnquotedWhitespace => self.copy_until(rest, |c| {
                if c == CR {
                    Some(State::EatCrLf)
                } else if c == LF {
                    Some(State::LineEnd)
                } else if is_space(c) {
                    Some(State::Init)
                } else if c == comment {
                    Some(State::GotoLineEnd)
                } else {
                    None
                }
            })?,

            State::Quoted => self.copy_until(rest, |c| {
                (c == quote).then_some(State::QuotedCheckDoubleQuote)
            })?,

            State::QuotedCheckDoubleQuote => {
                if rest.first().is_some_and(|&c| c.into() == quote) {
                    reserve(&mut self.text, 1, 32, LINE_TOO_LONG)?;
                    self.text.push(quote);
                    self.state = State::Quoted;
                    self.position += 1;
                } else {
                    // Continue as if the field was not quoted.
                    self.state = self.unquoted_state;
                }
            }

            State::GotoLineEnd => {
                let end = if self.buffer_state == BufferState::MayContainNewline {
                    rest.iter().position(|&c| matches!(c.into(), CR | LF))
                } else {
                    // The rest of the buffer belongs to this line.
                    self.state = State::LineEnd;
                    None
                };
                match end {
                    Some(i) => {
                        self.state = if rest[i].into() == CR {
                            State::EatCrLf
                        } else {
                            State::LineEnd
                        };
                        self.position += i + 1;
                    }
                    None => self.position += rest.len(),
                }
            }

            State::EatCrLf => {
                self.state = State::LineEnd;
                if rest.first().is_some_and(|&c| c.into() == LF) {
                    self.position += 1;
                }
            }

            State::Init | State::CheckQuoted | State::LineEnd => {
                unreachable!("the state is changed before")
            }
        }
        Ok(())
    }
}

const LINE_TOO_LONG: &str = "line too long to handle while reading file.";
const TOO_MANY_COLUMNS: &str = "too many columns found; cannot read file.";

/// Makes room for `additional` elements, using NumPy's growth policy.
#[inline]
fn reserve<T, E>(
    buffer: &mut Vec<T>,
    additional: usize,
    min_grow: usize,
    message: &'static str,
) -> Result<(), ReadError<E>> {
    #[cold]
    fn grow<T>(
        buffer: &mut Vec<T>,
        additional: usize,
        min_grow: usize,
        message: &'static str,
    ) -> Result<(), Error> {
        let size = buffer.len().checked_add(additional);
        let size = size.and_then(|size| grow_size_and_multiply(size, min_grow, size_of::<T>()));
        let (size, _) = size.ok_or_else(|| Error::value(message))?;
        buffer
            .try_reserve_exact(size - buffer.len())
            .map_err(|_| Error::memory(""))
    }

    if buffer.capacity() - buffer.len() < additional {
        grow(buffer, additional, min_grow, message)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::stream::{ChunkStream, LineStream};
    use super::*;

    type Row = Vec<String>;

    fn config(delimiter: Option<char>, quote: Option<char>) -> ParserConfig {
        ParserConfig {
            delimiter: delimiter.map(u32::from),
            quote: quote.map(u32::from),
            ..ParserConfig::default()
        }
    }

    fn rows(config: &ParserConfig, stream: &mut dyn Stream<Error>) -> Result<Vec<Row>, String> {
        let mut tokenizer = Tokenizer::new(config);
        let mut rows = Vec::new();
        loop {
            let status = tokenizer
                .next_row(stream)
                .map_err(|e| Error::from(e).to_string())?;
            rows.push(
                (0..tokenizer.num_fields())
                    .map(|i| {
                        let field = tokenizer.field(i).iter();
                        field.map(|&c| char::from_u32(c).unwrap()).collect()
                    })
                    .collect(),
            );
            if status == RowStatus::Finished {
                return Ok(rows);
            }
        }
    }

    /// Reads a file, once as a whole and once character by character.
    fn file(config: &ParserConfig, text: &str) -> Vec<Row> {
        let whole = rows(config, &mut ChunkStream::from_text(text)).unwrap();
        let chars = text.chars().map(|c| Ok(c.to_string()));
        assert_eq!(rows(config, &mut ChunkStream::new(chars)).unwrap(), whole);
        whole
    }

    fn lines(config: &ParserConfig, lines: &[&'static str]) -> Result<Vec<Row>, String> {
        rows(config, &mut LineStream::new(lines.iter().map(|&s| Ok(s))))
    }

    #[test]
    fn quoting() {
        let config = config(Some(','), Some('"'));
        assert_eq!(
            file(
                &config,
                "12.3,\"New York, NY\",\"3'2\"\"\",\"ABC\"DEF,XY\"Z"
            ),
            [["12.3", "New York, NY", "3'2\"", "ABCDEF", "XY\"Z"]]
        );
        assert_eq!(file(&config, "\"a\r\n#b\",c"), [["a\r\n#b", "c"]]);
        assert_eq!(file(&config, "\"\""), [[""]]);
        assert_eq!(file(&config, " \"a\""), [[" \"a\""]]);
    }

    #[test]
    fn newlines_and_comments() {
        let config = config(Some(','), None);
        let empty: Row = vec![];
        assert_eq!(
            file(&config, "1,2\r\n3\r4 # 5\n\n6,#7\r\n"),
            [
                vec!["1".to_string(), "2".into()],
                vec!["3".into()],
                vec!["4 ".into()],
                empty.clone(),
                vec!["6".into(), "".into()],
                empty,
            ]
        );
    }

    #[test]
    fn whitespace() {
        let config = config(None, Some('"'));
        let empty: Row = vec![];
        assert_eq!(
            file(&config, "  1 \u{2003}2\t \n \n \"a b\"c \"\" 3"),
            [
                vec!["1".to_string(), "2".into()],
                empty,
                vec!["a bc".into(), "".into(), "3".into()],
            ]
        );
        // The quirk: a quoted first field keeps the empty field at the end.
        assert_eq!(file(&config, "\"1\" 2 "), [["1", "2", ""]]);
    }

    #[test]
    fn lines_of_an_iterable() {
        let config = config(Some(','), Some('"'));
        assert_eq!(
            lines(&config, &["1,2", "3,4\n", "\"a", "b\",5\r\n"]).unwrap()[..3],
            [["1", "2"], ["3", "4"], ["ab", "5"]]
        );
        assert_eq!(
            lines(&config, &["1\n2"]).unwrap_err(),
            "ValueError: Found an unquoted embedded newline within a single line of input.  This \
             is currently not supported."
        );
    }

    #[test]
    fn rows_after_an_error() {
        let read_line = |tokenizer: &mut Tokenizer, stream: &mut dyn Stream<Error>| {
            let status = tokenizer.next_row(stream).map_err(Error::from);
            status.map(|status| (status, tokenizer.num_fields()))
        };

        // The rest of a line with an embedded newline is skipped.
        let mut stream = LineStream::new(["1\n2,3,4", "5,6"].into_iter().map(Ok::<_, Error>));
        let mut tokenizer = Tokenizer::new(&config(Some(','), None));
        assert!(read_line(&mut tokenizer, &mut stream).is_err());
        assert_eq!(tokenizer.num_fields(), 0);
        let status = read_line(&mut tokenizer, &mut stream).unwrap();
        assert_eq!(status, (RowStatus::More, 2));
        let status = read_line(&mut tokenizer, &mut stream).unwrap();
        assert_eq!(status, (RowStatus::Finished, 0));

        // The stream can fail in every state.
        let text = "\"a\"\"b\"c ,d\r\n#e\n f";
        for delimiter in [Some(','), None] {
            for position in 0..=text.len() {
                let error = Error::new(crate::error::ErrorKind::Os, "failed");
                let chars = |s: &str| s.chars().map(|c| Ok(c.to_string())).collect::<Vec<_>>();
                let (before, after) = text.split_at(position);
                let chunks = [chars(before), vec![Err(error)], chars(after)].concat();
                let mut stream = ChunkStream::new(chunks.into_iter());
                let mut tokenizer = Tokenizer::new(&config(delimiter, Some('"')));
                let mut errors = 0;
                loop {
                    match read_line(&mut tokenizer, &mut stream) {
                        Ok((RowStatus::More, _)) => {}
                        Ok((RowStatus::Finished, _)) => break,
                        Err(_) => errors += 1,
                    }
                }
                assert_eq!(errors, 1);
            }
        }
    }

    #[test]
    fn skipped_lines() {
        let mut stream = ChunkStream::from_text("\"a\nb\"\r\nc");
        let mut tokenizer = Tokenizer::new(&config(Some(','), Some('"')));
        for _ in 0..2 {
            let status = tokenizer.skip_line::<Error>(&mut stream).unwrap();
            assert_eq!((status, tokenizer.num_fields()), (RowStatus::More, 0));
        }
        let status = tokenizer.next_row::<Error>(&mut stream).unwrap();
        assert_eq!(status, RowStatus::Finished);
        assert_eq!(tokenizer.field(0), [u32::from(b'c')]);
    }
}
