//! Layout of the elements in rows and lines: `_formatArray` of `_core/arrayprint.py`.

use super::Legacy;
use super::python::{char_len, push_spaces, rstrip, splitlines};
use crate::array::NdArray;
use crate::bail;
use crate::error::Result;

/// What [`Layout::rows`] needs to know, apart from the elements.
pub(super) struct Layout<'a> {
    pub separator: &'a str,
    pub edgeitems: isize,
    /// Leave out the elements in the middle of long axes.
    pub summarise: bool,
    pub legacy: Legacy,
}

/// The rows of the last axis, broken into lines.
struct Lines<'a> {
    done: String,
    line: String,
    /// Characters in `line`.
    len: usize,
    /// Every line starts with that many spaces.
    indent: usize,
    layout: &'a Layout<'a>,
}

impl Lines<'_> {
    fn push(&mut self, text: &str) {
        self.line.push_str(text);
        self.len += char_len(text);
    }

    /// Finish the line and start one with `indent` spaces.
    fn wrap(&mut self, indent: usize) {
        self.done.push_str(rstrip(&self.line));
        self.done.push('\n');
        self.line.clear();
        push_spaces(&mut self.line, indent);
        self.len = indent;
    }

    /// `_extendLine`
    fn word(&mut self, word: &str, width: isize) {
        let too_long = (self.len + char_len(word)) as isize > width;
        // Newer versions do not break a line that would not get shorter.
        if too_long && (self.layout.legacy <= Legacy::V1_13 || self.len > self.indent) {
            self.wrap(self.indent);
        }
        self.push(word);
    }

    /// `_extendLine_pretty`: `text` may have several lines, which stay below each other.
    fn block(&mut self, text: &str, width: isize) -> Result<()> {
        if self.layout.legacy <= Legacy::V1_13 {
            self.word(text, width);
            return Ok(());
        }
        let words = splitlines(text);
        let (first, rest) = match &words[..] {
            [] => bail!(Value, "max() iterable argument is empty"),
            [_] => {
                self.word(text, width);
                return Ok(());
            }
            [first, rest @ ..] => (first, rest),
        };
        let longest = words.iter().map(|w| char_len(w)).max().unwrap_or(0);
        if (self.len + longest) as isize > width && self.len > self.indent {
            self.wrap(self.indent);
        }
        let indent = self.len;
        self.push(first);
        for word in rest {
            self.wrap(indent);
            self.push(word);
        }
        let last = rest.last().map_or(0, |w| char_len(w));
        push_spaces(&mut self.line, longest - last);
        self.len += longest - last;
        Ok(())
    }
}

/// `'[' + s[n:] + ']'`
fn bracketed(s: &str, n: usize) -> String {
    let start = s.char_indices().nth(n).map_or(s.len(), |(at, _)| at);
    let mut out = String::with_capacity(s.len() - start + 2);
    out.push('[');
    out.push_str(&s[start..]);
    out.push(']');
    out
}

impl Layout<'_> {
    /// Text of `a` from `axis` on, where `p` is the address of the first element. `element`
    /// makes the text of one element. Lines start with `indent` spaces and have `width`
    /// characters.
    pub fn rows(
        &self,
        a: &NdArray,
        axis: usize,
        p: *mut u8,
        indent: usize,
        width: isize,
        element: &mut dyn FnMut(*mut u8) -> Result<String>,
    ) -> Result<String> {
        if axis == a.ndim() {
            return element(p);
        }
        let old = self.legacy <= Legacy::V1_13;
        let next_width = if old { width } else { width.saturating_sub(1) };
        let (n, stride) = (a.shape()[axis] as isize, a.strides()[axis]);
        let at = |i: isize| p.wrapping_offset(i * stride);
        let summary = self.summarise && self.edgeitems.saturating_mul(2) < n;
        let (leading, trailing) =
            if summary { (0..self.edgeitems, self.edgeitems) } else { (0..0, n) };
        // The last element comes on its own, whatever `edgeitems` is.
        let middle = (2..=trailing).rev().map(|i| n - i);

        if axis + 1 == a.ndim() {
            let separator = char_len(rstrip(self.separator)) as isize;
            let element_width =
                width.saturating_sub(if old { separator } else { separator.max(1) });
            let mut line = String::new();
            push_spaces(&mut line, indent);
            let mut lines = Lines { done: String::new(), line, len: indent, indent, layout: self };
            for i in leading {
                lines.block(&element(at(i))?, element_width)?;
                lines.push(self.separator);
            }
            if summary {
                lines.word("...", element_width);
                lines.push(if old { ", " } else { self.separator });
            }
            for i in middle {
                lines.block(&element(at(i))?, element_width)?;
                lines.push(self.separator);
            }
            lines.block(&element(at(n - 1))?, if old { width } else { element_width })?;
            lines.done.push_str(&lines.line);
            return Ok(bracketed(&lines.done, indent));
        }

        let mut end = rstrip(self.separator).to_owned();
        end.extend(std::iter::repeat_n('\n', a.ndim() - axis - 1));
        let mut out = String::new();
        let mut row = |out: &mut String, i| -> Result<()> {
            push_spaces(out, indent);
            out.push_str(&self.rows(a, axis + 1, at(i), indent + 1, next_width, element)?);
            Ok(())
        };
        for i in leading {
            row(&mut out, i)?;
            out.push_str(&end);
        }
        if summary {
            push_spaces(&mut out, indent);
            out.push_str("...");
            out.push_str(if old { ", \n" } else { &end });
        }
        for i in middle {
            row(&mut out, i)?;
            out.push_str(&end);
        }
        row(&mut out, n - 1)?;
        Ok(bracketed(&out, indent))
    }
}
