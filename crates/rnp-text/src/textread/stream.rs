//! Sources of text for the tokenizer, ported from
//! `textreading/stream.h` and `textreading/stream_pyobject.c`.

/// Characters of a buffer in one of the three representations of Python's `str`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chunk<'a> {
    /// Characters up to U+00FF (`PyUnicode_1BYTE_KIND`).
    Ucs1(&'a [u8]),
    /// Characters up to U+FFFF (`PyUnicode_2BYTE_KIND`).
    Ucs2(&'a [u16]),
    /// Any characters (`PyUnicode_4BYTE_KIND`).
    Ucs4(&'a [u32]),
}

impl Chunk<'_> {
    /// Number of characters.
    pub fn len(&self) -> usize {
        match self {
            Chunk::Ucs1(s) => s.len(),
            Chunk::Ucs2(s) => s.len(),
            Chunk::Ucs4(s) => s.len(),
        }
    }

    /// Whether there are no characters.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// What a stream knows about its current buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    /// `BUFFER_MAY_CONTAIN_NEWLINE`: any part of the text, but not empty.
    MayContainNewline,
    /// `BUFFER_IS_LINEND`: exactly one line, with or without the newline.
    IsLineEnd,
    /// `BUFFER_IS_FILEEND`: there is no more text and the buffer is empty.
    IsFileEnd,
}

/// Provides text piece by piece.  `E` is the error type of the source, for
/// example a Python exception.
///
/// File objects are read in chunks: `next_buffer` calls `read(16384)` and
/// returns [`MayContainNewline`](BufferState::MayContainNewline), or
/// [`IsFileEnd`](BufferState::IsFileEnd) for an empty result.  Other iterables
/// provide lines, i.e. [`IsLineEnd`](BufferState::IsLineEnd), until they are
/// exhausted.  See also [`NON_STRING`] and [`NOT_ITERABLE`].
pub trait Stream<E> {
    /// Moves on to the next buffer.
    fn next_buffer(&mut self) -> Result<BufferState, E>;

    /// The current buffer.
    fn chunk(&self) -> Chunk<'_>;
}

impl<E, S: Stream<E> + ?Sized> Stream<E> for &mut S {
    fn next_buffer(&mut self) -> Result<BufferState, E> {
        (**self).next_buffer()
    }

    fn chunk(&self) -> Chunk<'_> {
        (**self).chunk()
    }
}

/// Number of characters that are requested from a file object at once.
pub const READ_CHUNK_SIZE: usize = 1 << 14;

/// `TypeError` for items that are neither `str` nor `bytes`.
pub const NON_STRING: &str = "non-string returned while reading data";

/// `TypeError` for objects that are not an iterator.
pub const NOT_ITERABLE: &str = "error reading from object, expected an iterable.";

/// Text stored like a Python `str`, in the smallest type that can hold all of
/// its characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Text {
    /// Characters up to U+00FF.
    Ucs1(Vec<u8>),
    /// Characters up to U+FFFF.
    Ucs2(Vec<u16>),
    /// Any characters.
    Ucs4(Vec<u32>),
}

impl Text {
    /// Collects characters.
    pub fn from_chars(chars: impl Iterator<Item = u32> + Clone) -> Self {
        match chars.clone().fold(0, |all, c| all | c) {
            0..=0xFF => Text::Ucs1(chars.map(|c| c as u8).collect()),
            0x100..=0xFFFF => Text::Ucs2(chars.map(|c| c as u16).collect()),
            _ => Text::Ucs4(chars.collect()),
        }
    }

    /// The characters.
    pub fn as_chunk(&self) -> Chunk<'_> {
        match self {
            Text::Ucs1(s) => Chunk::Ucs1(s),
            Text::Ucs2(s) => Chunk::Ucs2(s),
            Text::Ucs4(s) => Chunk::Ucs4(s),
        }
    }
}

impl Default for Text {
    fn default() -> Self {
        Text::Ucs1(Vec::new())
    }
}

impl From<&str> for Text {
    fn from(s: &str) -> Self {
        if s.is_ascii() {
            Text::Ucs1(s.as_bytes().to_vec())
        } else {
            Text::from_chars(s.chars().map(u32::from))
        }
    }
}

impl From<String> for Text {
    fn from(s: String) -> Self {
        if s.is_ascii() {
            Text::Ucs1(s.into_bytes())
        } else {
            Text::from(s.as_str())
        }
    }
}

/// A file: an iterator of pieces of text that may contain newlines.  An empty
/// piece ends the file.
#[derive(Debug, Clone)]
pub struct ChunkStream<I> {
    chunks: I,
    current: Text,
}

impl<I> ChunkStream<I> {
    /// Reads the given pieces.
    pub fn new(chunks: I) -> Self {
        ChunkStream {
            chunks,
            current: Text::default(),
        }
    }
}

impl<E> ChunkStream<std::iter::Once<Result<Text, E>>> {
    /// Reads text that is in memory.
    pub fn from_text(text: impl Into<Text>) -> Self {
        ChunkStream::new(std::iter::once(Ok(text.into())))
    }
}

impl<E, T: Into<Text>, I: Iterator<Item = Result<T, E>>> Stream<E> for ChunkStream<I> {
    fn next_buffer(&mut self) -> Result<BufferState, E> {
        self.current = match self.chunks.next() {
            Some(chunk) => chunk?.into(),
            None => Text::default(),
        };
        Ok(if self.current.as_chunk().is_empty() {
            BufferState::IsFileEnd
        } else {
            BufferState::MayContainNewline
        })
    }

    fn chunk(&self) -> Chunk<'_> {
        self.current.as_chunk()
    }
}

/// An iterator of lines, with or without newlines at their ends.
#[derive(Debug, Clone)]
pub struct LineStream<I> {
    lines: I,
    current: Text,
}

impl<I> LineStream<I> {
    /// Reads the given lines.
    pub fn new(lines: I) -> Self {
        LineStream {
            lines,
            current: Text::default(),
        }
    }
}

impl<E, T: Into<Text>, I: Iterator<Item = Result<T, E>>> Stream<E> for LineStream<I> {
    fn next_buffer(&mut self) -> Result<BufferState, E> {
        match self.lines.next() {
            Some(line) => {
                self.current = line?.into();
                Ok(BufferState::IsLineEnd)
            }
            None => {
                self.current = Text::default();
                Ok(BufferState::IsFileEnd)
            }
        }
    }

    fn chunk(&self) -> Chunk<'_> {
        self.current.as_chunk()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_uses_the_smallest_type() {
        assert_eq!(Text::from("aé"), Text::Ucs1(vec![b'a', 0xE9]));
        assert_eq!(Text::from("a\u{100}"), Text::Ucs2(vec![0x61, 0x100]));
        assert_eq!(Text::from("a\u{1F600}"), Text::Ucs4(vec![0x61, 0x1F600]));
        assert_eq!(Text::from(String::from("ab")), Text::Ucs1(b"ab".to_vec()));
        assert_eq!(Text::from(""), Text::default());
    }

    #[test]
    fn end_of_streams() {
        let chunks = [Ok("ab"), Ok(""), Ok("c")];
        let mut stream = ChunkStream::new(chunks.into_iter());
        let mut next = || Stream::<()>::next_buffer(&mut stream).unwrap();
        assert_eq!(next(), BufferState::MayContainNewline);
        assert_eq!(next(), BufferState::IsFileEnd);

        let mut stream = LineStream::new([Ok("ab"), Ok(""), Err(())].into_iter());
        assert_eq!(stream.next_buffer(), Ok(BufferState::IsLineEnd));
        assert_eq!(stream.chunk().len(), 2);
        assert_eq!(stream.next_buffer(), Ok(BufferState::IsLineEnd));
        assert!(stream.chunk().is_empty());
        assert_eq!(stream.next_buffer(), Err(()));
        assert_eq!(stream.next_buffer(), Ok(BufferState::IsFileEnd));
    }
}
