//! Tokens of Python expressions, as far as `.npy` headers need them (`Parser/lexer/lexer.c` and
//! `Lib/tokenize.py` of CPython, as `_filter_header` uses them).

use crate::error::{Error, ErrorKind};
use crate::pytext;

/// Brackets inside of brackets that Python accepts. It also bounds the recursion of the parser.
const MAX_NESTING: usize = 200;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Name,
    Number,
    /// A string literal with its prefix.
    Str,
    /// Any operator or character that has no other meaning.
    Op,
    /// The end of a line outside of brackets that has other tokens.
    Newline,
    /// Any other end of a line.
    BlankNewline,
    Comment,
    Indent,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Token {
    pub kind: Kind,
    /// Position in the text.
    pub start: usize,
    pub end: usize,
    /// Number of the line, from one.
    pub line: usize,
    /// For a number with a keyword right behind it, which Python warns about: what number it is.
    pub glued: Option<&'static str>,
}

/// Why a text has no tokens: a message and the position Python reports with it.
#[derive(Debug)]
pub(super) struct LexError {
    message: String,
    line: usize,
    column: usize,
}

impl LexError {
    /// `tokenize.TokenError(message, (line, column))`
    pub fn into_token_error(self) -> Error {
        let message: Vec<u32> = self.message.chars().map(u32::from).collect();
        let text = format!("({}, ({}, {}))", pytext::repr_str(&message), self.line, self.column);
        Error::new(ErrorKind::Token, text)
    }
}

/// How strict to be.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// Like `ast.parse`.
    Parse,
    /// Like `tokenize.generate_tokens`, which accepts more.
    Tokenize,
}

fn is_blank(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\x0c')
}
fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || !c.is_ascii()
}
fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit()
}

struct Lexer<'a> {
    text: &'a [char],
    mode: Mode,
    pos: usize,
    line: usize,
    line_start: usize,
    brackets: Vec<char>,
    tokens: Vec<Token>,
}

type Lex<T> = Result<T, LexError>;

/// The tokens of `text`, up to the first error if there is one.
pub(super) fn tokens(text: &[char], mode: Mode) -> (Vec<Token>, Lex<()>) {
    // `tokenize` reads line by line, so errors in lines before a null byte come first.
    let null = text.iter().position(|&c| c == '\0');
    let readable = null.map_or(text.len(), |null| {
        text[..null].iter().rposition(|&c| c == '\n').map_or(0, |newline| newline + 1)
    });
    let mut lexer = Lexer {
        text: &text[..readable],
        mode,
        pos: 0,
        line: 1,
        line_start: 0,
        brackets: Vec::new(),
        tokens: Vec::new(),
    };
    let mut end = lexer.run();
    let ends_too_early = |e: &LexError| e.message.contains("EOF in multi-line");
    if null.is_some() && end.as_ref().err().is_none_or(ends_too_early) {
        lexer.line = 1 + lexer.text.iter().filter(|&&c| c == '\n').count();
        end = lexer.fail("source code cannot contain null bytes", 0);
    }
    (lexer.tokens, end)
}

impl Lexer<'_> {
    fn peek(&self) -> Option<char> {
        self.text.get(self.pos).copied()
    }
    fn at(&self, ahead: usize) -> Option<char> {
        self.text.get(self.pos + ahead).copied()
    }

    fn fail<T>(&self, message: impl Into<String>, column: usize) -> Lex<T> {
        Err(LexError { message: message.into(), line: self.line, column })
    }
    /// Fail at the current position.
    fn fail_here<T>(&self, message: impl Into<String>) -> Lex<T> {
        self.fail(message, self.pos - self.line_start)
    }

    /// Length of the current line, with the newline that Python adds if it is missing.
    fn line_length(&self) -> usize {
        let rest = &self.text[self.line_start..];
        rest.iter().position(|&c| c == '\n').unwrap_or(rest.len()) + 1
    }

    fn push(&mut self, kind: Kind, start: usize, line: usize) {
        self.tokens.push(Token { kind, start, end: self.pos, line, glued: None });
    }

    /// Length of the line end at the position `ahead` of the current one, or zero. A `\r` alone
    /// ends lines for the parser of Python, but for `tokenize` only the last one.
    fn newline_at(&self, ahead: usize) -> usize {
        match (self.at(ahead), self.at(ahead + 1)) {
            (Some('\r'), Some('\n')) => 2,
            (Some('\n'), _) => 1,
            (Some('\r'), next) if self.mode == Mode::Parse || next.is_none() => 1,
            _ => 0,
        }
    }

    fn next_line(&mut self) {
        self.line += 1;
        self.line_start = self.pos;
    }

    fn run(&mut self) -> Lex<()> {
        let mut line_begins = true;
        // Has the current line tokens other than comments?
        let mut filled = false;
        loop {
            let start = self.pos;
            while self.peek().is_some_and(is_blank) {
                self.pos += 1;
            }
            let line = self.line;
            let newline = self.newline_at(0);
            if std::mem::take(&mut line_begins)
                && self.pos > start
                // A form feed begins the line anew.
                && self.text[self.pos - 1] != '\x0c'
                && self.brackets.is_empty()
                && newline == 0
                && self.peek() != Some('#')
                && (self.peek().is_some() || self.mode == Mode::Parse)
            {
                self.push(Kind::Indent, start, line);
            }
            let start = self.pos;
            let Some(c) = self.peek() else { break };
            if newline > 0 {
                self.pos += newline;
                let ends_line = filled && self.brackets.is_empty();
                let kind = if ends_line { Kind::Newline } else { Kind::BlankNewline };
                self.push(kind, start, line);
                self.next_line();
                line_begins = true;
                filled &= !ends_line;
                continue;
            }
            match c {
                '#' => {
                    while self.peek().is_some_and(|c| !matches!(c, '\r' | '\n')) {
                        self.pos += 1;
                    }
                    self.push(Kind::Comment, start, line);
                    continue;
                }
                '\\' => {
                    self.continuation()?;
                    continue;
                }
                _ => {}
            }
            filled = true;
            let mut glued = None;
            let kind = match c {
                // `tokenize` puts a single `\r` in front of the next token. Names and comments are
                // recognised before that, so of them it takes one character only.
                '\r' if self.mode == Mode::Tokenize => {
                    self.pos += 1;
                    match self.peek() {
                        // `newline_at` has found those at the end.
                        None => Kind::Newline,
                        Some(c) if is_blank(c) || is_name_start(c) || c == '#' => {
                            self.pos += 1;
                            Kind::Op
                        }
                        Some('0'..='9') => {
                            self.number()?;
                            Kind::Number
                        }
                        Some('"' | '\'') => {
                            self.string(start)?;
                            Kind::Str
                        }
                        Some(c) => {
                            self.operator(c)?;
                            Kind::Op
                        }
                    }
                }
                '0'..='9' => {
                    glued = self.number()?;
                    Kind::Number
                }
                '.' if self.at(1).is_some_and(|c| c.is_ascii_digit()) => {
                    glued = self.number()?;
                    Kind::Number
                }
                '"' | '\'' => {
                    self.string(start)?;
                    Kind::Str
                }
                c if is_name_start(c) => self.name()?,
                c => {
                    self.operator(c)?;
                    Kind::Op
                }
            };
            self.tokens.push(Token { kind, start, end: self.pos, line, glued });
        }
        if !self.brackets.is_empty() {
            let ends_with_newline = matches!(self.text.last(), Some('\n' | '\r'));
            self.line -= usize::from(ends_with_newline);
            return self.fail("unexpected EOF in multi-line statement", 0);
        }
        Ok(())
    }

    /// A backslash at the end of a line.
    fn continuation(&mut self) -> Lex<()> {
        let newline = self.newline_at(1);
        if self.pos + 1 + newline == self.text.len() {
            // Python counts bytes here.
            let bytes = |line: &[char]| line.iter().map(|c| c.len_utf8()).sum::<usize>();
            let line = &self.text[self.line_start..self.line_start + self.line_length() - 1];
            let column = if self.pos == self.line_start { 0 } else { bytes(line) + 1 };
            return self.fail("unexpected EOF in multi-line statement", column);
        }
        if newline == 0 {
            let message = "unexpected character after line continuation character";
            return self.fail(message, self.line_length());
        }
        self.pos += 1 + newline;
        self.next_line();
        Ok(())
    }

    /// A name, or a string with a prefix.
    fn name(&mut self) -> Lex<Kind> {
        let start = self.pos;
        let (mut b, mut u, mut r, mut f) = (false, false, false, false);
        while let Some(c) = self.peek() {
            match c {
                'b' | 'B' if !(b || u || f) => b = true,
                'u' | 'U' if !(b || u || r || f) => u = true,
                'r' | 'R' if !(r || u) => r = true,
                'f' | 'F' if !(f || b || u) => f = true,
                '"' | '\'' => {
                    self.string(start)?;
                    if f && self.mode == Mode::Tokenize {
                        self.check_format(start, self.pos)?;
                    }
                    return Ok(Kind::Str);
                }
                _ => break,
            }
            self.pos += 1;
        }
        while self.peek().is_some_and(is_name_char) {
            self.pos += 1;
        }
        let name = &self.text[start..self.pos];
        let known = |&c: &char| c.is_ascii() || c.is_alphanumeric();
        if self.mode == Mode::Parse
            && !(name.iter().all(known) && (name[0] == '_' || name[0].is_alphabetic()))
        {
            return self.fail("invalid character", start - self.line_start);
        }
        Ok(Kind::Name)
    }

    /// Check the braces of an f-string on one line.
    fn check_format(&self, start: usize, end: usize) -> Lex<()> {
        let mut depth = 0;
        let mut i = start;
        while i < end {
            let c = self.text[i];
            let doubled = depth == 0 && i + 1 < end && self.text[i + 1] == c;
            match c {
                '{' | '}' if doubled => i += 1,
                '{' => depth += 1,
                '}' if depth == 0 => {
                    let column = i + 1 - self.line_start.min(i);
                    return self.fail("f-string: single '}' is not allowed", column);
                }
                '}' => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        if depth > 0 {
            let column = end - self.line_start.min(end);
            return self.fail("f-string: expecting '}'", column);
        }
        Ok(())
    }

    /// The rest of a string whose token begins at `start`, from its quote on.
    fn string(&mut self, start: usize) -> Lex<()> {
        let (line, column) = (self.line, start - self.line_start + 1);
        let quote = self.text[self.pos];
        let formatted = self.text[start..self.pos].iter().any(|c| matches!(c, 'f' | 'F'));
        let triple = self.at(1) == Some(quote) && self.at(2) == Some(quote);
        if !triple && self.at(1) == Some(quote) {
            self.pos += 2;
            return Ok(());
        }
        let quotes = if triple { 3 } else { 1 };
        self.pos += quotes;
        let mut escaped_quote = false;
        loop {
            let newline = self.newline_at(0);
            if self.pos >= self.text.len() || (!triple && newline > 0) {
                let last = self.line;
                self.line = line;
                let mut message = match (formatted, triple) {
                    (false, true) => "EOF in multi-line string".to_owned(),
                    (false, false) => "unterminated string literal".to_owned(),
                    (true, false) => "unterminated f-string literal".to_owned(),
                    (true, true) => "unterminated triple-quoted f-string literal".to_owned(),
                };
                if formatted || !triple {
                    message.push_str(&format!(" (detected at line {last})"));
                }
                if escaped_quote && !triple && !formatted {
                    message.push_str("; perhaps you escaped the end quote?");
                }
                return self.fail(message, column);
            }
            let c = self.text[self.pos];
            if c == quote && (!triple || (self.at(1) == Some(quote) && self.at(2) == Some(quote))) {
                self.pos += quotes;
                return Ok(());
            }
            if c == '\\' {
                self.pos += 1;
                escaped_quote |= self.peek() == Some(quote);
            }
            let newline = self.newline_at(0);
            // A line end counts only if there is another line.
            self.pos = (self.pos + newline.max(1)).min(self.text.len());
            if newline > 0 && self.pos < self.text.len() {
                self.next_line();
            }
        }
    }

    /// Digits of a base with single underscores between them. An underscore may come first if
    /// `leading` allows it.
    fn digits(&mut self, digit: fn(char) -> bool, leading: bool, what: &str) -> Lex<()> {
        let mut group = leading;
        loop {
            if group && self.peek() == Some('_') {
                self.pos += 1;
            }
            if !self.peek().is_some_and(digit) {
                return self.fail_here(format!("invalid {what} literal"));
            }
            while self.peek().is_some_and(digit) {
                self.pos += 1;
            }
            if self.peek() != Some('_') {
                return Ok(());
            }
            group = true;
        }
    }

    fn decimals(&mut self) -> Lex<()> {
        self.digits(|c| c.is_ascii_digit(), false, "decimal")
    }

    /// A number. If there is a keyword right behind it, this gives the kind of the number.
    fn number(&mut self) -> Lex<Option<&'static str>> {
        let base = match (self.peek(), self.at(1)) {
            (Some('0'), Some('x' | 'X')) => 16,
            (Some('0'), Some('o' | 'O')) => 8,
            (Some('0'), Some('b' | 'B')) => 2,
            _ => 10,
        };
        if base != 10 {
            self.pos += 2;
            let what = match base {
                16 => "hexadecimal",
                8 => "octal",
                _ => "binary",
            };
            match base {
                16 => self.digits(|c| c.is_ascii_hexdigit(), true, what)?,
                8 => self.small_base(what, '7')?,
                _ => self.small_base(what, '1')?,
            }
            return self.number_end(what);
        }
        let start = self.pos;
        let mut integer = true;
        let mut what = "decimal";
        if self.peek() != Some('.') {
            self.decimals()?;
        }
        if self.peek() == Some('.') {
            integer = false;
            self.pos += 1;
            if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.decimals()?;
            }
        }
        if let Some('e' | 'E') = self.peek() {
            match (self.at(1), self.at(2)) {
                (Some('+' | '-'), _) => {
                    self.pos += 2;
                    self.decimals()?;
                    integer = false;
                }
                (Some('0'..='9'), _) => {
                    self.pos += 1;
                    self.decimals()?;
                    integer = false;
                }
                // The letter begins a name.
                _ => {}
            }
        }
        if let Some('j' | 'J') = self.peek() {
            self.pos += 1;
            integer = false;
            what = "imaginary";
        }
        let text = &self.text[start..self.pos];
        let zeros = text.iter().all(|&c| matches!(c, '0' | '_'));
        if self.mode == Mode::Parse && integer && text[0] == '0' && !zeros {
            return self.fail_here("leading zeros in decimal integer literals are not permitted");
        }
        self.number_end(what)
    }

    fn small_base(&mut self, what: &str, last: char) -> Lex<()> {
        let digit = |c: char| ('0'..=last).contains(&c);
        loop {
            if self.peek() == Some('_') {
                self.pos += 1;
            }
            let mut any = false;
            while self.peek().is_some_and(digit) {
                self.pos += 1;
                any = true;
            }
            match self.peek() {
                Some(c) if c.is_ascii_digit() => {
                    self.pos += 1;
                    return self.fail_here(format!("invalid digit '{c}' in {what} literal"));
                }
                _ if !any => return self.fail_here(format!("invalid {what} literal")),
                Some('_') => {}
                _ => return Ok(()),
            }
        }
    }

    /// Python rejects a name right after a number. A keyword that can follow a number only gives
    /// a warning, which is `what` here.
    fn number_end(&self, what: &'static str) -> Lex<Option<&'static str>> {
        const KEYWORDS: [&str; 5] = ["and", "else", "for", "or", "not"];
        // Python does not look further than this.
        const BEGINNINGS: [&str; 3] = ["if", "in", "is"];
        if self.mode == Mode::Tokenize || !self.peek().is_some_and(is_name_char) {
            return Ok(None);
        }
        let rest = &self.text[self.pos..];
        let begins =
            |word: &&str| word.len() <= rest.len() && word.chars().zip(rest).all(|(a, &b)| a == b);
        let follows =
            |word: &&str| begins(word) && !rest.get(word.len()).is_some_and(|&c| is_name_char(c));
        if KEYWORDS.iter().any(follows) || BEGINNINGS.iter().any(begins) {
            return Ok(Some(what));
        }
        self.fail_here("invalid number literal")
    }

    fn operator(&mut self, c: char) -> Lex<()> {
        // Of the longer operators only those matter that begin like a part of a literal.
        const LONG: [&str; 5] = ["...", "->", ":=", "+=", "-="];
        let rest = &self.text[self.pos..];
        let long = LONG
            .iter()
            .find(|op| op.len() <= rest.len() && op.chars().zip(rest).all(|(a, &b)| a == b));
        self.pos += long.map_or(1, |op| op.len());
        match c {
            '\0'..=' ' | '\x7f' => {
                return self
                    .fail_here(format!("invalid non-printable character U+{:04X}", u32::from(c)));
            }
            '(' | '[' | '{' => {
                if self.brackets.len() >= MAX_NESTING {
                    return self.fail_here("too many nested parentheses");
                }
                self.brackets.push(c);
            }
            ')' | ']' | '}' => {
                let open = self.brackets.pop();
                let expected = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if self.mode == Mode::Parse && open != Some(expected) {
                    return self.fail_here(format!("unmatched '{c}'"));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// The text without the `L` that Python 2 wrote after long integers (`_filter_header`).
/// Whitespace changes a little on the way, as it does in Python.
pub(super) fn without_long_suffixes(text: &[char]) -> Lex<Vec<char>> {
    let mut out = Vec::with_capacity(text.len());
    let mut end = 0;
    let mut indent: &[char] = &[];
    let mut line_begins = false;
    let mut after_number = false;
    let (tokens, end_of_text) = tokens(text, Mode::Tokenize);
    end_of_text?;
    for token in tokens {
        let word = match &text[token.start..token.end] {
            // Python gives an empty token for a `\r` at the end of the text.
            ['\r'] if token.kind == Kind::BlankNewline => &[],
            word => word,
        };
        if token.kind == Kind::Indent {
            if indent.is_empty() {
                indent = word;
            }
            continue;
        }
        if after_number && token.kind == Kind::Name && word == ['L'] {
            continue;
        }
        push_gap(&mut out, &text[end..token.start], if line_begins { indent } else { &[] });
        out.extend_from_slice(word);
        end = token.end;
        after_number = token.kind == Kind::Number;
        line_begins = matches!(token.kind, Kind::Newline | Kind::BlankNewline);
    }
    // An empty token ends the text.
    push_gap(&mut out, &text[end..], if line_begins { indent } else { &[] });
    Ok(out)
}

/// The space between two tokens: blanks become spaces, continued lines stay.
fn push_gap(out: &mut Vec<char>, gap: &[char], indent: &[char]) {
    if let Some(backslash) = gap.iter().position(|&c| c == '\\') {
        // Python collects the blanks before the backslash from right to left and leaves them so.
        out.extend(gap[..backslash].iter().rev().take_while(|&&c| is_blank(c)));
        for i in (0..gap.len()).filter(|&i| gap[i] == '\\') {
            out.push('\\');
            if gap.get(i + 1) == Some(&'\r') && gap.get(i + 2) == Some(&'\n') {
                out.push('\r');
            }
            out.push('\n');
        }
        let last = gap.iter().rposition(|c| matches!(c, '\n' | '\r')).map_or(gap.len(), |i| i + 1);
        out.extend(gap[last..].iter().map(|_| ' '));
    } else if gap.len() >= indent.len() {
        out.extend_from_slice(indent);
        out.extend(gap[indent.len()..].iter().map(|_| ' '));
    } else {
        out.extend(gap.iter().map(|_| ' '));
    }
}
