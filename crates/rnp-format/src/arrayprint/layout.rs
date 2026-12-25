//! Arrangement of the elements in brackets and lines: `_formatArray`.

use super::elements::{char_count, has_middle};
use crate::error::Error;
use crate::scalar::LegacyMode;
use crate::unicode::{is_linebreak, is_space};

/// Python's `str.rstrip`.
pub(super) fn trim_end(text: &str) -> &str {
    text.trim_end_matches(|ch| is_space(ch as u32))
}

/// Python's `str.splitlines`.
fn split_lines(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let line = rest;
        let mut chars = rest.char_indices();
        let end = chars.find(|&(_, ch)| is_linebreak(ch as u32));
        let Some((end, ch)) = end else {
            rest = "";
            return Some(line);
        };
        rest = chars.as_str();
        if ch == '\r' {
            rest = rest.strip_prefix('\n').unwrap_or(rest);
        }
        Some(&line[..end])
    })
}

/// Whether [`split_lines`] would return exactly one line, for the usual case of short
/// ASCII text without control characters.
fn is_simple_line(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|ch| (b' '..=b'~').contains(&ch))
}

/// The text of a row of elements: `s` and `line` in the Python code.
struct Row<'a> {
    layout: &'a Layout<'a>,
    /// The number of spaces that every line starts with.
    indent: usize,
    /// All lines including the current one.
    text: String,
    /// Where the current line starts.
    line_start: usize,
    /// The number of characters in the current line.
    line_len: usize,
}

impl Row<'_> {
    fn push_spaces(&mut self, count: usize) {
        self.text.extend(std::iter::repeat_n(' ', count));
        self.line_len += count;
    }

    fn push(&mut self, text: &str) {
        self.text.push_str(text);
        self.line_len += char_count(text);
    }

    /// Ends the current line and starts one with the given number of spaces.
    fn break_line(&mut self, indent: usize) {
        let len = trim_end(&self.text[self.line_start..]).len();
        self.text.truncate(self.line_start + len);
        self.text.push('\n');
        self.line_start = self.text.len();
        self.line_len = 0;
        self.push_spaces(indent);
    }

    /// `_extendLine`.
    fn extend(&mut self, word: &str, width: isize) {
        // Don't wrap lines if it won't help.
        let can_wrap = self.layout.legacy <= LegacyMode::V1_13 || self.line_len > self.indent;
        if can_wrap && (self.line_len + char_count(word)) as isize > width {
            self.break_line(self.indent);
        }
        self.push(word);
    }

    /// `_extendLine_pretty`: extends the line with text that can have multiple lines,
    /// which are aligned with the first one.
    fn extend_pretty(&mut self, word: &str, width: isize) -> Result<(), Error> {
        if self.layout.legacy <= LegacyMode::V1_13
            || is_simple_line(word)
            || split_lines(word).take(2).count() == 1
        {
            self.extend(word, width);
            return Ok(());
        }
        let Some(max_len) = split_lines(word).map(char_count).max() else {
            // This is what Python reports for an empty string.
            return Err(Error::value("max() iterable argument is empty"));
        };
        let mut indent = self.line_len;
        if (self.line_len + max_len) as isize > width && self.line_len > self.indent {
            indent = self.indent;
            self.break_line(indent);
        }
        let mut last_len = 0;
        for (i, line) in split_lines(word).enumerate() {
            if i > 0 {
                self.break_line(indent);
            }
            self.push(line);
            last_len = char_count(line);
        }
        self.push_spaces(max_len - last_len);
        Ok(())
    }
}

/// The arguments of `_formatArray` that do not change in the recursion.
pub(super) struct Layout<'a> {
    pub(super) shape: &'a [usize],
    pub(super) separator: &'a str,
    pub(super) edge_items: usize,
    /// Whether to leave out elements in the middle of long dimensions.
    pub(super) summarize: bool,
    pub(super) legacy: LegacyMode,
}

impl Layout<'_> {
    /// Appends everything that belongs to the given index, which has less entries than
    /// the array has dimensions.
    ///
    /// Lines after the first start with `hanging_indent` spaces.  `write_element`
    /// appends an element.
    pub(super) fn write(
        &self,
        out: &mut String,
        index: &mut Vec<usize>,
        hanging_indent: usize,
        width: isize,
        write_element: &mut dyn FnMut(&mut String, &[usize]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let Some((&len, rest)) = self.shape[index.len()..].split_first() else {
            return write_element(out, index);
        };
        let legacy = self.legacy <= LegacyMode::V1_13;
        let separator_end = trim_end(self.separator);
        let show_summary = self.summarize && has_middle(len, self.edge_items);
        let (leading, trailing) = if show_summary {
            (self.edge_items, self.edge_items)
        } else {
            (0, len)
        };
        // The last item is always shown.
        let trailing = len - trailing.max(1).min(len)..len;

        out.push('[');
        if rest.is_empty() {
            // Last axis (rows): wrap elements if they would not fit on one line.
            let separator_width = char_count(separator_end) as isize;
            // The length up until the beginning of the separator / bracket.
            let mut element_width = width
                - if legacy {
                    separator_width
                } else {
                    separator_width.max(1)
                };
            let mut row = Row {
                layout: self,
                indent: hanging_indent,
                text: String::new(),
                line_start: 0,
                line_len: 0,
            };
            row.push_spaces(hanging_indent);
            let mut word = String::new();
            let mut extend = |row: &mut Row<'_>, i: usize, width: isize| {
                word.clear();
                index.push(i);
                write_element(&mut word, index)?;
                index.pop();
                row.extend_pretty(&word, width)
            };
            for i in 0..leading {
                extend(&mut row, i, element_width)?;
                row.push(self.separator);
            }
            if show_summary {
                row.extend("...", element_width);
                row.push(if legacy { ", " } else { self.separator });
            }
            for i in trailing {
                if i + 1 == len {
                    if legacy {
                        // The width of the separator is not considered on 1.13.
                        element_width = width;
                    }
                    extend(&mut row, i, element_width)?;
                } else {
                    extend(&mut row, i, element_width)?;
                    row.push(self.separator);
                }
            }
            // Remove the hanging indent of the first line.  If that line was wrapped
            // while it was blank, this removes the line break instead.
            let start = row.text.char_indices().nth(hanging_indent);
            out.push_str(&row.text[start.map_or(row.text.len(), |(start, _)| start)..]);
        } else {
            // Other axes: insert newlines between rows.
            let newlines = rest.len();
            let push_newlines = |out: &mut String, count: usize| {
                out.extend(std::iter::repeat_n('\n', count));
                out.extend(std::iter::repeat_n(' ', hanging_indent));
            };
            // When recursing, add a space to align with the [ added, and reduce the
            // length of the line by 1.
            let next_width = if legacy { width } else { width - 1 };
            let mut item = |out: &mut String, i: usize| {
                index.push(i);
                self.write(out, index, hanging_indent + 1, next_width, write_element)?;
                index.pop();
                Ok(())
            };
            for i in 0..leading {
                item(out, i)?;
                out.push_str(separator_end);
                push_newlines(out, newlines);
            }
            if show_summary {
                out.push_str("...");
                if legacy {
                    // Trailing space, fixed number of newlines, and fixed separator.
                    out.push_str(", ");
                    push_newlines(out, 1);
                } else {
                    out.push_str(separator_end);
                    push_newlines(out, newlines);
                }
            }
            for i in trailing {
                item(out, i)?;
                if i + 1 != len {
                    out.push_str(separator_end);
                    push_newlines(out, newlines);
                }
            }
        }
        out.push(']');
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trimming() {
        assert_eq!(trim_end("a b \t\n"), "a b");
        assert_eq!(trim_end(" \u{a0}\u{2003}\x1f"), "");
        // Zero width spaces are no whitespace for Python.
        assert_eq!(trim_end("a\u{200b}"), "a\u{200b}");
        assert_eq!(trim_end(""), "");
    }

    #[test]
    fn lines() {
        let lines = |text| split_lines(text).collect::<Vec<_>>();
        assert_eq!(lines(""), [""; 0]);
        assert_eq!(lines("a"), ["a"]);
        assert_eq!(lines("a\n"), ["a"]);
        assert_eq!(lines("\n"), [""]);
        assert_eq!(lines("a\nb\r\nc\rd\n\re"), ["a", "b", "c", "d", "", "e"]);
        assert_eq!(
            lines("a\x0bb\x0cc\x1cd\x1de\x1ef\u{85}g\u{2028}h\u{2029}i"),
            ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
        );
        // Only the unit separator is whitespace but does not break lines.
        assert_eq!(lines("a\x1fb"), ["a\x1fb"]);
    }

    #[test]
    fn simple_lines_are_single_lines() {
        for text in ["", " ", "a", "~", "\x7f", "\t", "a\nb", "é", "\r"] {
            if is_simple_line(text) {
                assert_eq!(split_lines(text).count(), 1, "{text:?}");
            }
        }
        assert!(is_simple_line("1.5, 'a'"));
    }

    fn write(layout: &Layout<'_>, prefix_len: usize, width: isize) -> String {
        let mut out = String::new();
        layout
            .write(
                &mut out,
                &mut Vec::new(),
                prefix_len + 1,
                width,
                &mut |out, index| {
                    out.extend(
                        index
                            .iter()
                            .map(|i| char::from_digit(*i as u32, 10).unwrap()),
                    );
                    Ok(())
                },
            )
            .unwrap();
        out
    }

    #[test]
    fn nesting() {
        let mut layout = Layout {
            shape: &[2, 2, 2],
            separator: ", ",
            edge_items: 3,
            summarize: false,
            legacy: LegacyMode::Off,
        };
        assert_eq!(
            write(&layout, 2, 75),
            "[[[000, 001],\n    [010, 011]],\n\n   [[100, 101],\n    [110, 111]]]"
        );
        layout.shape = &[];
        assert_eq!(write(&layout, 0, 75), "");
    }

    #[test]
    fn summaries() {
        let mut layout = Layout {
            shape: &[5],
            separator: " ",
            edge_items: 1,
            summarize: true,
            legacy: LegacyMode::Off,
        };
        assert_eq!(write(&layout, 0, 75), "[0 ... 4]");
        layout.edge_items = 2;
        assert_eq!(write(&layout, 0, 75), "[0 1 ... 3 4]");
        layout.edge_items = 3;
        assert_eq!(write(&layout, 0, 75), "[0 1 2 3 4]");
        // The last item is printed in any case.
        layout.edge_items = 0;
        assert_eq!(write(&layout, 0, 75), "[... 4]");
        layout.shape = &[5, 1];
        assert_eq!(write(&layout, 0, 75), "[...\n [... 40]]");
    }

    /// The hanging indent of the first line is replaced by the bracket, even if the
    /// line was wrapped before anything was written to it.
    #[test]
    fn wrapping_of_an_empty_line() {
        let layout = Layout {
            shape: &[2],
            separator: "",
            edge_items: 3,
            summarize: false,
            legacy: LegacyMode::V1_13,
        };
        assert_eq!(write(&layout, 0, 1), "[ 0\n 1]");
        let layout = Layout {
            legacy: LegacyMode::Off,
            ..layout
        };
        assert_eq!(write(&layout, 0, 1), "[0\n 1]");
        // No width at all, and a negative one.
        assert_eq!(write(&layout, 0, 0), "[0\n 1]");
        assert_eq!(write(&layout, 0, -5), "[0\n 1]");
    }
}
