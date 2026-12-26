//! The headers of `.npy` files are Python literals. This reads and writes the few that occur
//! there: `ast.literal_eval` and `repr`.

use rustynumpy_core::format::pyrepr::repr_str;
use std::fmt;
use std::iter::Peekable;
use std::str::CharIndices;

/// A Python literal without floats, bytes and sets, which no header has.
#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Tuple(Vec<Literal>),
    List(Vec<Literal>),
    Dict(Vec<(Literal, Literal)>),
}

/// How deep literals can be nested. Python has a limit, too.
const MAX_DEPTH: usize = 100;

/// Reads text that is one literal and nothing else.
///
/// `python2` also accepts the integers of Python 2, like `3L`. `None` if there is anything else
/// in the text than a literal, or a literal of another type.
pub fn parse(text: &str, python2: bool) -> Option<Literal> {
    let mut parser = Parser {
        chars: text.char_indices().peekable(),
        text,
        python2,
    };
    let literal = parser.value(MAX_DEPTH)?;
    parser.skip_spaces();
    parser.chars.next().is_none().then_some(literal)
}

struct Parser<'a> {
    text: &'a str,
    chars: Peekable<CharIndices<'a>>,
    python2: bool,
}

impl<'a> Parser<'a> {
    fn skip_spaces(&mut self) {
        while self
            .next_if(|char| matches!(char, ' ' | '\t' | '\n' | '\r'))
            .is_some()
        {}
    }

    fn next_if(&mut self, condition: impl Fn(char) -> bool) -> Option<char> {
        self.chars
            .next_if(|&(_, char)| condition(char))
            .map(|(_, char)| char)
    }

    /// Whether this character is next, after any number of spaces. Skips it.
    fn eat(&mut self, expected: char) -> bool {
        self.skip_spaces();
        self.next_if(|char| char == expected).is_some()
    }

    fn value(&mut self, depth: usize) -> Option<Literal> {
        let depth = depth.checked_sub(1)?;
        self.skip_spaces();
        match self.chars.peek()?.1 {
            '\'' | '"' => self.string().map(Literal::Str),
            '0'..='9' | '-' => self.integer().map(Literal::Int),
            '(' => self.parentheses(depth),
            '[' => {
                self.chars.next();
                let (items, _) = self.items(']', |parser| parser.value(depth))?;
                Some(Literal::List(items))
            }
            '{' => {
                self.chars.next();
                let entry = |parser: &mut Self| {
                    let key = parser.value(depth)?;
                    let value = parser.eat(':').then(|| parser.value(depth))??;
                    Some((key, value))
                };
                Some(Literal::Dict(self.items('}', entry)?.0))
            }
            _ => match self.word() {
                "None" => Some(Literal::None),
                "True" => Some(Literal::Bool(true)),
                "False" => Some(Literal::Bool(false)),
                // Python 2 marks strings that are not bytes.
                "u" if matches!(self.chars.peek()?.1, '\'' | '"') => {
                    self.string().map(Literal::Str)
                }
                _ => None,
            },
        }
    }

    fn word(&mut self) -> &'a str {
        let start = self.position();
        while self.next_if(|char| char.is_ascii_alphanumeric()).is_some() {}
        let end = self.position();
        &self.text[start..end]
    }

    fn position(&mut self) -> usize {
        self.chars.peek().map_or(self.text.len(), |&(i, _)| i)
    }

    /// Items with commas between them, and maybe one after the last. Also returns whether there
    /// was a comma at all.
    fn items<T>(
        &mut self,
        end: char,
        mut item: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<(Vec<T>, bool)> {
        let mut items = Vec::new();
        let mut has_comma = false;
        while !self.eat(end) {
            items.push(item(self)?);
            if self.eat(',') {
                has_comma = true;
            } else if self.eat(end) {
                break;
            } else {
                return None;
            }
        }
        Some((items, has_comma))
    }

    /// A tuple, or a value in parentheses.
    fn parentheses(&mut self, depth: usize) -> Option<Literal> {
        self.chars.next();
        let (mut items, has_comma) = self.items(')', |parser| parser.value(depth))?;
        match items.len() {
            1 if !has_comma => items.pop(),
            _ => Some(Literal::Tuple(items)),
        }
    }

    fn integer(&mut self) -> Option<i64> {
        let start = self.position();
        self.next_if(|char| char == '-');
        while self.next_if(|char| char.is_ascii_digit()).is_some() {}
        let end = self.position();
        let text = &self.text[start..end];
        let digits = text.trim_start_matches('-');
        if digits.starts_with('0') && digits.bytes().any(|digit| digit != b'0') {
            return None;
        }
        if self.python2 {
            self.next_if(|char| char == 'L');
        }
        // `1.5`, `1e5`, `1j` and the like
        let is_end = |char: char| !char.is_alphanumeric() && char != '.' && char != '_';
        match self.chars.peek() {
            Some(&(_, char)) if !is_end(char) => None,
            _ => text.parse().ok(),
        }
    }

    fn string(&mut self) -> Option<String> {
        let (_, quote) = self.chars.next()?;
        let mut text = String::new();
        loop {
            match self.chars.next()?.1 {
                char if char == quote => return Some(text),
                '\n' => return None,
                '\\' => text.push(self.escape()?),
                char => text.push(char),
            }
        }
    }

    fn escape(&mut self) -> Option<char> {
        let digits = match self.chars.next()?.1 {
            char @ ('\\' | '\'' | '"') => return Some(char),
            'n' => return Some('\n'),
            'r' => return Some('\r'),
            't' => return Some('\t'),
            'x' => 2,
            'u' => 4,
            'U' => 8,
            // `repr` writes no others.
            _ => return None,
        };
        let mut code = 0;
        for _ in 0..digits {
            code = code * 16 + self.chars.next()?.1.to_digit(16)?;
        }
        char::from_u32(code)
    }
}

/// `repr(literal)`
impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn list(f: &mut fmt::Formatter<'_>, items: &[Literal]) -> fmt::Result {
            for (i, item) in items.iter().enumerate() {
                let comma = if i > 0 { ", " } else { "" };
                write!(f, "{comma}{item}")?;
            }
            Ok(())
        }
        match self {
            Literal::None => f.write_str("None"),
            Literal::Bool(true) => f.write_str("True"),
            Literal::Bool(false) => f.write_str("False"),
            Literal::Int(number) => write!(f, "{number}"),
            Literal::Str(text) => f.write_str(&repr_str(text)),
            Literal::Tuple(items) => {
                f.write_str("(")?;
                list(f, items)?;
                f.write_str(if items.len() == 1 { ",)" } else { ")" })
            }
            Literal::List(items) => {
                f.write_str("[")?;
                list(f, items)?;
                f.write_str("]")
            }
            Literal::Dict(items) => {
                f.write_str("{")?;
                for (i, (key, value)) in items.iter().enumerate() {
                    let comma = if i > 0 { ", " } else { "" };
                    write!(f, "{comma}{key}: {value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        for (text, repr) in [
            (
                "{'a': (1, 2), 'b': [True]}  \n",
                "{'a': (1, 2), 'b': [True]}",
            ),
            ("(1)", "1"),
            ("(1,)", "(1,)"),
            ("()", "()"),
            ("[ ]", "[]"),
            ("[-1, None ,]", "[-1, None]"),
            (r#""it's" "#, r#""it's""#),
            (r"'\x41\u00e9\n\\'", r"'Aé\n\\'"),
            ("u'x'", "'x'"),
            ("00", "0"),
        ] {
            assert_eq!(parse(text, false).unwrap().to_string(), repr, "{text}");
        }
    }

    #[test]
    fn no_literals() {
        let deep = "[".repeat(100_000);
        for text in [
            "",
            "(",
            "(,)",
            "(1 2)",
            "[1, , 2]",
            "{'a'}",
            "{1: }",
            "'a",
            "'a\nb'",
            r"'\ud800'",
            "1.5",
            "1e5",
            "1j",
            "01",
            "1_0",
            "1 2",
            "3L",
            "9223372036854775808",
            "-",
            "--1",
            "nan",
            "__import__('os')",
            "TrueTrue",
            "b'x'",
            r"'\q'",
            "[1]]",
            &deep,
        ] {
            assert_eq!(parse(text, false), None, "{text:.20}");
        }
    }

    #[test]
    fn python2_integers() {
        let shape = Literal::Tuple(vec![Literal::Int(3), Literal::Int(4)]);
        assert_eq!(parse("(3L, 4)", true), Some(shape));
        assert_eq!(parse("3LL", true), None);
    }
}
