//! Values of Python literals and their parser (`ast.literal_eval`), for the headers of `.npy`
//! files.

use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::str::FromStr;

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Num};

use super::lexer::{Kind, Mode, Token, tokens};
use crate::dtype::{Descr, DescrField, Title};
use crate::error::{Error, Result};
use crate::pyint::PyInt;
use crate::pytext;
use crate::warnings::{Category, warn};
use crate::{bail, err};

/// Digits that Python converts between `int` and `str` (`sys.set_int_max_str_digits`).
const MAX_STR_DIGITS: usize = 4300;

/// The value of a Python literal, as `ast.literal_eval` gives it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Literal {
    None,
    Ellipsis,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(f64, f64),
    /// Code points: Python strings may hold single surrogates.
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    Tuple(Vec<Literal>),
    List(Vec<Literal>),
    /// Different elements in the order of the text.
    Set(Vec<Literal>),
    /// Entries with different keys in the order of the text.
    Dict(Vec<(Literal, Literal)>),
}

impl From<&str> for Literal {
    fn from(s: &str) -> Literal {
        Literal::Str(s.chars().map(u32::from).collect())
    }
}
impl From<i64> for Literal {
    fn from(n: i64) -> Literal {
        Literal::Int(PyInt::from(n))
    }
}

/// `ast.literal_eval(text)`. All texts that Python refuses with a `SyntaxError` have the same
/// message here.
impl FromStr for Literal {
    type Err = Error;
    fn from_str(text: &str) -> Result<Literal> {
        literal_eval(&text.chars().collect::<Vec<_>>()).map_err(|e| match e {
            ParseError::Error(e) => e,
            ParseError::Syntax => err!(Syntax, "invalid syntax (<unknown>, line 1)"),
        })
    }
}

impl TryFrom<&Descr> for Literal {
    type Error = Error;
    /// The Python object that a dtype description stands for. Metadata and titles that are no
    /// strings have no literal.
    fn try_from(descr: &Descr) -> Result<Literal> {
        Ok(match descr {
            Descr::Type(text, None) => Literal::from(text.as_str()),
            Descr::Type(_, Some(_)) => {
                bail!(NotImplemented, "the metadata of a dtype cannot be written as a literal")
            }
            Descr::Fields(fields) => {
                Literal::List(fields.iter().map(field_literal).collect::<Result<_>>()?)
            }
            Descr::SubArray(base, shape) => {
                Literal::Tuple(vec![Literal::try_from(&**base)?, shape_literal(shape)])
            }
        })
    }
}

fn shape_literal(shape: &[usize]) -> Literal {
    Literal::Tuple(shape.iter().map(|&n| Literal::Int(PyInt::from(n))).collect())
}

fn field_literal(field: &DescrField) -> Result<Literal> {
    let name = Literal::from(field.name.as_str());
    let name = match &field.title {
        None => name,
        Some(Title::Str(title)) => Literal::Tuple(vec![Literal::from(title.as_str()), name]),
        Some(Title::Object(_)) => {
            bail!(NotImplemented, "field titles that are no strings cannot be written as literals")
        }
    };
    Ok(Literal::Tuple(match &field.descr {
        Descr::SubArray(base, shape) => {
            vec![name, Literal::try_from(&**base)?, shape_literal(shape)]
        }
        descr => vec![name, Literal::try_from(descr)?],
    }))
}

/// Dictionary keys that Python considers equal have the same `Key`.
#[derive(PartialEq, Eq, Hash)]
enum Key {
    None,
    Ellipsis,
    Int(PyInt),
    Float(u64),
    Complex(u64, u64),
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    Tuple(Vec<Key>),
}

impl Key {
    fn float(v: f64) -> Key {
        match BigInt::from_f64(v) {
            Some(n) if v.fract() == 0.0 => Key::Int(PyInt::from(n)),
            _ => Key::Float(v.to_bits()),
        }
    }
}

impl Literal {
    /// `type(value).__name__`
    pub fn type_name(&self) -> &'static str {
        match self {
            Literal::None => "NoneType",
            Literal::Ellipsis => "ellipsis",
            Literal::Bool(_) => "bool",
            Literal::Int(_) => "int",
            Literal::Float(_) => "float",
            Literal::Complex(..) => "complex",
            Literal::Str(_) => "str",
            Literal::Bytes(_) => "bytes",
            Literal::Tuple(_) => "tuple",
            Literal::List(_) => "list",
            Literal::Set(_) => "set",
            Literal::Dict(_) => "dict",
        }
    }

    /// The text of a `str` without single surrogates.
    pub fn as_str(&self) -> Option<String> {
        match self {
            Literal::Str(s) => s.iter().map(|&c| char::from_u32(c)).collect(),
            _ => None,
        }
    }

    /// The value for a string key of a `dict`.
    pub fn get(&self, key: &str) -> Option<&Literal> {
        let Literal::Dict(entries) = self else { return None };
        let key = Literal::from(key);
        entries.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
    }

    /// `repr(value)`. Integers of more than 4300 digits are a `ValueError`, as in Python. Sets
    /// keep the order of their elements.
    pub fn repr(&self) -> Result<String> {
        let list = |items: &[Literal]| -> Result<String> {
            Ok(items.iter().map(Literal::repr).collect::<Result<Vec<_>>>()?.join(", "))
        };
        Ok(match self {
            Literal::None => "None".to_owned(),
            Literal::Ellipsis => "Ellipsis".to_owned(),
            Literal::Bool(true) => "True".to_owned(),
            Literal::Bool(false) => "False".to_owned(),
            Literal::Int(n) => {
                let text = n.to_string();
                if text.trim_start_matches('-').len() > MAX_STR_DIGITS {
                    bail!(
                        Value,
                        "Exceeds the limit ({MAX_STR_DIGITS} digits) for integer string \
                         conversion; use sys.set_int_max_str_digits() to increase the limit"
                    );
                }
                text
            }
            Literal::Float(v) => pytext::repr_f64(*v),
            Literal::Complex(re, im) => pytext::repr_complex(*re, *im),
            Literal::Str(s) => pytext::repr_str(s),
            Literal::Bytes(b) => pytext::repr_bytes(b),
            Literal::Tuple(items) if items.len() == 1 => format!("({},)", items[0].repr()?),
            Literal::Tuple(items) => format!("({})", list(items)?),
            Literal::List(items) => format!("[{}]", list(items)?),
            Literal::Set(items) if items.is_empty() => "set()".to_owned(),
            Literal::Set(items) => format!("{{{}}}", list(items)?),
            Literal::Dict(entries) => {
                let entries: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| Ok(format!("{}: {}", k.repr()?, v.repr()?)))
                    .collect::<Result<_>>()?;
                format!("{{{}}}", entries.join(", "))
            }
        })
    }

    fn key(&self) -> Result<Key> {
        Ok(match self {
            Literal::None => Key::None,
            Literal::Ellipsis => Key::Ellipsis,
            Literal::Bool(b) => Key::Int(PyInt::from(i32::from(*b))),
            Literal::Int(n) => Key::Int(n.clone()),
            Literal::Float(v) => Key::float(*v),
            Literal::Complex(re, im) if *im == 0.0 => Key::float(*re),
            Literal::Complex(re, im) => Key::Complex((re + 0.0).to_bits(), im.to_bits()),
            Literal::Str(s) => Key::Str(s.clone()),
            Literal::Bytes(b) => Key::Bytes(b.clone()),
            Literal::Tuple(items) => {
                Key::Tuple(items.iter().map(Literal::key).collect::<Result<_>>()?)
            }
            Literal::List(_) | Literal::Set(_) | Literal::Dict(_) => {
                bail!(Type, "unhashable type: '{}'", self.type_name())
            }
        })
    }

    /// `sorted(items)`, which fails for values that Python cannot compare.
    pub(super) fn sorted(items: &[&Literal]) -> Result<Vec<Literal>> {
        let mut out: Vec<&Literal> = Vec::with_capacity(items.len());
        let mut rest = items.iter().copied().peekable();
        // The beginning that is in descending order gets reversed, then binary insertion: this
        // is how Python meets pairs in short lists, so the same pair fails.
        out.extend(rest.next());
        if let Some(&second) = rest.peek() {
            let descending = less(second, out[0])?;
            out.extend(rest.next());
            while let Some(&item) = rest.peek() {
                if less(item, out[out.len() - 1])? != descending {
                    break;
                }
                out.extend(rest.next());
            }
            if descending {
                out.reverse();
            }
        }
        for item in rest {
            let (mut low, mut high) = (0, out.len());
            while low < high {
                let middle = low + (high - low) / 2;
                if less(item, out[middle])? {
                    high = middle;
                } else {
                    low = middle + 1;
                }
            }
            out.insert(low, item);
        }
        Ok(out.into_iter().cloned().collect())
    }
}

/// An `int`, `bool` or `float`.
enum Real {
    Int(BigInt),
    Float(f64),
}

fn real(v: &Literal) -> Option<Real> {
    match v {
        Literal::Bool(b) => Some(Real::Int(BigInt::from(i32::from(*b)))),
        Literal::Int(n) => Some(Real::Int(n.to_bigint())),
        Literal::Float(v) => Some(Real::Float(*v)),
        _ => None,
    }
}

fn compare_real(a: &Real, b: &Real) -> Ordering {
    match (a, b) {
        (Real::Int(a), Real::Int(b)) => a.cmp(b),
        // No literal is a NaN.
        (Real::Float(a), Real::Float(b)) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
        (Real::Float(_), Real::Int(_)) => compare_real(b, a).reverse(),
        (Real::Int(n), Real::Float(v)) => match BigInt::from_f64(v.trunc()) {
            Some(whole) => n
                .cmp(&whole)
                .then_with(|| 0.0f64.partial_cmp(&(v - v.trunc())).unwrap_or(Ordering::Equal)),
            None if *v > 0.0 => Ordering::Less,
            None => Ordering::Greater,
        },
    }
}

/// `a < b`
fn less(a: &Literal, b: &Literal) -> Result<bool> {
    if let (Some(a), Some(b)) = (real(a), real(b)) {
        return Ok(compare_real(&a, &b) == Ordering::Less);
    }
    match (a, b) {
        (Literal::Str(a), Literal::Str(b)) => return Ok(a < b),
        (Literal::Bytes(a), Literal::Bytes(b)) => return Ok(a < b),
        (Literal::Tuple(a), Literal::Tuple(b)) => {
            for (a, b) in a.iter().zip(b) {
                if a.key()? != b.key()? {
                    return less(a, b);
                }
            }
            return Ok(a.len() < b.len());
        }
        _ => {}
    }
    bail!(
        Type,
        "'<' not supported between instances of '{}' and '{}'",
        a.type_name(),
        b.type_name()
    )
}

// ----------------------------------------------------------------------- //
// Parser
// ----------------------------------------------------------------------- //

/// Why a text is no literal.
#[derive(Debug)]
pub(super) enum ParseError {
    /// Python raises a `SyntaxError`. This includes expressions that are valid in Python but
    /// that no literal can have, such as `f(x)` and `a * b`.
    Syntax,
    Error(Error),
}

impl From<Error> for ParseError {
    fn from(e: Error) -> ParseError {
        ParseError::Error(e)
    }
}

type Parse<T> = std::result::Result<T, ParseError>;

struct Node {
    kind: NodeKind,
    line: usize,
}

enum NodeKind {
    Constant(Literal),
    Sign {
        minus: bool,
        operand: Box<Node>,
    },
    Sum {
        minus: bool,
        left: Box<Node>,
        right: Box<Node>,
    },
    Tuple(Vec<Node>),
    List(Vec<Node>),
    Set(Vec<Node>),
    Dict(Vec<(Node, Node)>),
    EmptySet,
    /// An expression of this class of `ast` that is no literal.
    Other(&'static str),
}

/// Words that cannot be names.
const KEYWORDS: [&str; 32] = [
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif",
    "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
    "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
];

struct Parser<'a> {
    text: &'a [char],
    tokens: Vec<Token>,
    next: usize,
    /// A warning was turned into an error, which is a `SyntaxError` here.
    refused: bool,
}

/// `ast.literal_eval(text)`
pub(super) fn literal_eval(text: &[char]) -> Parse<Literal> {
    let blanks = text.iter().take_while(|&&c| matches!(c, ' ' | '\t')).count();
    let text = &text[blanks..];
    let (mut tokens, end) = tokens(text, Mode::Parse);
    tokens.retain(|t| !matches!(t.kind, Kind::Comment | Kind::BlankNewline));
    while tokens.last().is_some_and(|t| t.kind == Kind::Newline) {
        tokens.pop();
    }
    let mut parser = Parser { text, tokens, next: 0, refused: false };
    parser.check_number();
    let node = parser.expressions();
    // Python reads one token ahead, and warns about escapes in that one too.
    if parser.peek().is_some_and(|t| t.kind == Kind::Str) {
        parser.strings()?;
        return Err(ParseError::Syntax);
    }
    let node = node?;
    if end.is_err() || parser.refused || parser.next != parser.tokens.len() {
        return Err(ParseError::Syntax);
    }
    Ok(convert(&node)?)
}

impl Parser<'_> {
    fn peek(&self) -> Option<Token> {
        self.tokens.get(self.next).copied()
    }
    fn advance(&mut self) {
        self.next += 1;
        self.check_number();
    }
    /// Python warns about numbers like that in `1if` when it reads them, which is one token ahead.
    fn check_number(&mut self) {
        if let Some(what) = self.peek().and_then(|t| t.glued) {
            self.refused |= warn(Category::Syntax, &format!("invalid {what} literal")).is_err();
        }
    }
    fn word(&self, token: Token) -> &[char] {
        &self.text[token.start..token.end]
    }
    fn line(&self) -> usize {
        self.peek().map_or(1, |t| t.line)
    }

    fn next_is(&self, op: char) -> bool {
        self.peek().is_some_and(|t| t.kind == Kind::Op && self.word(t) == [op])
    }
    fn accept(&mut self, op: char) -> bool {
        let found = self.next_is(op);
        if found {
            self.advance();
        }
        found
    }
    fn expect(&mut self, op: char) -> Parse<()> {
        if self.accept(op) { Ok(()) } else { Err(ParseError::Syntax) }
    }

    /// Expressions with commas between them make a tuple.
    fn expressions(&mut self) -> Parse<Node> {
        let line = self.line();
        let first = self.sum()?;
        if !self.next_is(',') {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.accept(',') {
            if self.peek().is_none() || self.next_is(')') {
                break;
            }
            items.push(self.sum()?);
        }
        Ok(Node { kind: NodeKind::Tuple(items), line })
    }

    fn sum(&mut self) -> Parse<Node> {
        let line = self.line();
        let mut left = self.signed()?;
        loop {
            let minus = self.next_is('-');
            if !minus && !self.next_is('+') {
                return Ok(left);
            }
            self.advance();
            let right = Box::new(self.signed()?);
            let kind = match left.kind {
                // Only the sum of two numbers is a literal. Longer ones do not get deeper.
                NodeKind::Sum { .. } => NodeKind::Other("BinOp"),
                _ => NodeKind::Sum { minus, left: Box::new(left), right },
            };
            left = Node { kind, line };
        }
    }

    fn signed(&mut self) -> Parse<Node> {
        let mut line = self.line();
        let mut signs = 0usize;
        let mut minus = false;
        while self.next_is('-') || self.next_is('+') {
            if signs == 1 {
                // Python complains about what follows the first sign.
                line = self.line();
            }
            minus = self.next_is('-');
            self.advance();
            signs += 1;
        }
        let operand = self.atom()?;
        let kind = match signs {
            0 => return Ok(operand),
            1 => NodeKind::Sign { minus, operand: Box::new(operand) },
            _ => NodeKind::Other("UnaryOp"),
        };
        Ok(Node { kind, line })
    }

    fn atom(&mut self) -> Parse<Node> {
        let token = self.peek().ok_or(ParseError::Syntax)?;
        let line = token.line;
        let kind = match token.kind {
            Kind::Number => {
                self.advance();
                NodeKind::Constant(number(self.word(token))?)
            }
            Kind::Str => self.strings()?,
            Kind::Name => self.name(token)?,
            Kind::Op => {
                let op = self.word(token);
                let kind = match op {
                    ['.', '.', '.'] => {
                        self.advance();
                        return Ok(Node { kind: NodeKind::Constant(Literal::Ellipsis), line });
                    }
                    &[op] => op,
                    _ => return Err(ParseError::Syntax),
                };
                self.advance();
                match kind {
                    '(' if self.accept(')') => NodeKind::Tuple(Vec::new()),
                    '(' => {
                        let mut inner = self.expressions()?;
                        self.expect(')')?;
                        if let NodeKind::Tuple(_) = inner.kind {
                            inner.line = inner.line.min(line);
                        }
                        return Ok(inner);
                    }
                    '[' => NodeKind::List(self.items(Vec::new(), ']')?),
                    '{' => self.braces()?,
                    _ => return Err(ParseError::Syntax),
                }
            }
            _ => return Err(ParseError::Syntax),
        };
        Ok(Node { kind, line })
    }

    /// Items with commas between them up to the bracket `close`.
    fn items(&mut self, mut items: Vec<Node>, close: char) -> Parse<Vec<Node>> {
        while !self.accept(close) {
            items.push(self.sum()?);
            if !self.accept(',') {
                self.expect(close)?;
                break;
            }
        }
        Ok(items)
    }

    fn braces(&mut self) -> Parse<NodeKind> {
        if self.accept('}') {
            return Ok(NodeKind::Dict(Vec::new()));
        }
        let first = self.sum()?;
        if !self.accept(':') {
            if self.accept(',') {
                return Ok(NodeKind::Set(self.items(vec![first], '}')?));
            }
            self.expect('}')?;
            return Ok(NodeKind::Set(vec![first]));
        }
        let mut entries = vec![(first, self.sum()?)];
        while self.accept(',') {
            if self.next_is('}') {
                break;
            }
            let key = self.sum()?;
            self.expect(':')?;
            entries.push((key, self.sum()?));
        }
        self.expect('}')?;
        Ok(NodeKind::Dict(entries))
    }

    fn name(&mut self, token: Token) -> Parse<NodeKind> {
        let word: String = self.word(token).iter().collect();
        self.advance();
        Ok(match word.as_str() {
            "None" => NodeKind::Constant(Literal::None),
            "True" => NodeKind::Constant(Literal::Bool(true)),
            "False" => NodeKind::Constant(Literal::Bool(false)),
            word if KEYWORDS.contains(&word) => return Err(ParseError::Syntax),
            word if self.accept('(') => {
                self.expect(')')?;
                if word == "set" { NodeKind::EmptySet } else { NodeKind::Other("Call") }
            }
            _ => NodeKind::Other("Name"),
        })
    }

    /// One or more string literals next to each other.
    fn strings(&mut self) -> Parse<NodeKind> {
        let (mut text, mut bytes) = (Vec::new(), Vec::new());
        let (mut any_text, mut any_bytes, mut any_format) = (false, false, false);
        while let Some(token) = self.peek().filter(|t| t.kind == Kind::Str) {
            let word = self.word(token);
            let quote = word.iter().position(|&c| matches!(c, '"' | '\'')).unwrap_or(0);
            let has = |c: char| word[..quote].iter().any(|p| p.eq_ignore_ascii_case(&c));
            let raw = has('r');
            let quotes =
                if word.len() >= quote + 6 && word[quote + 1] == word[quote] { 3 } else { 1 };
            let body = &word[quote + quotes..word.len() - quotes];
            if has('f') {
                (any_format, any_text) = (true, true);
                format_string(body, raw)?;
            } else if has('b') {
                any_bytes = true;
                if body.iter().any(|c| !c.is_ascii()) {
                    return Err(ParseError::Syntax);
                }
                unescape(body, raw, true, |c| bytes.push(c as u8))?;
            } else {
                any_text = true;
                unescape(body, raw, false, |c| text.push(c))?;
            }
            self.advance();
        }
        Ok(match (any_text, any_bytes) {
            (true, true) => return Err(ParseError::Syntax),
            _ if any_format => NodeKind::Other("JoinedStr"),
            (true, _) => NodeKind::Constant(Literal::Str(text)),
            _ => NodeKind::Constant(Literal::Bytes(bytes)),
        })
    }
}

/// Check the text between the quotes of an f-string: its fixed parts and its braces.
fn format_string(body: &[char], raw: bool) -> Parse<()> {
    let mut start = 0;
    let mut i = 0;
    while let Some(&c) = body.get(i) {
        let doubled = body.get(i + 1) == Some(&c);
        match c {
            '{' | '}' if doubled => i += 2,
            '}' => return Err(ParseError::Syntax),
            '{' => {
                unescape(&body[start..i], raw, false, |_| {})?;
                let mut depth = 0;
                let inside = body[i..].iter().position(|c| {
                    depth += i32::from(*c == '{') - i32::from(*c == '}');
                    depth == 0
                });
                let inside = inside.ok_or(ParseError::Syntax)?;
                if body[i + 1..i + inside].iter().all(|c| c.is_whitespace()) {
                    return Err(ParseError::Syntax);
                }
                i += inside + 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    unescape(&body[start..], raw, false, |_| {})
}

/// The characters of the text between quotes. Python warns about the first backslash that has no
/// meaning, and keeps it.
fn unescape(body: &[char], raw: bool, bytes: bool, mut push: impl FnMut(u32)) -> Parse<()> {
    let mut wrong_escape = None;
    let mut i = 0;
    while let Some(&c) = body.get(i) {
        i += 1;
        // Python reads every kind of line end as `\n`.
        if c == '\r' {
            i += usize::from(body.get(i) == Some(&'\n'));
            push(u32::from('\n'));
            continue;
        }
        if c != '\\' || raw {
            push(u32::from(c));
            continue;
        }
        let Some(&escape) = body.get(i) else { return Err(ParseError::Syntax) };
        i += 1;
        let digits = match escape {
            'x' => 2,
            'u' if !bytes => 4,
            'U' if !bytes => 8,
            _ => 0,
        };
        if digits > 0 {
            let hex = body.get(i..i + digits).ok_or(ParseError::Syntax)?;
            let value = hex.iter().try_fold(0u32, |v, c| Some(v << 4 | c.to_digit(16)?));
            push(value.filter(|&v| v <= 0x10ffff).ok_or(ParseError::Syntax)?);
            i += digits;
            continue;
        }
        match escape {
            '\n' => {}
            '\r' => i += usize::from(body.get(i) == Some(&'\n')),
            '\\' | '\'' | '"' => push(u32::from(escape)),
            'a' => push(7),
            'b' => push(8),
            't' => push(9),
            'n' => push(10),
            'v' => push(11),
            'f' => push(12),
            'r' => push(13),
            '0'..='7' => {
                let start = i;
                let mut value = escape as u32 - u32::from('0');
                for _ in 0..2 {
                    let Some(digit) = body.get(i).and_then(|c| c.to_digit(8)) else { break };
                    value = value * 8 + digit;
                    i += 1;
                }
                if value > 0o377 && wrong_escape.is_none() {
                    let digits: String = body[start - 1..i].iter().collect();
                    wrong_escape = Some(format!("invalid octal escape sequence '\\{digits}'"));
                }
                push(value);
            }
            'N' if !bytes => return Err(ParseError::Syntax),
            _ => {
                if escape.is_ascii() && wrong_escape.is_none() {
                    wrong_escape = Some(format!("invalid escape sequence '\\{escape}'"));
                }
                push(u32::from('\\'));
                push(u32::from(escape));
            }
        }
    }
    if let Some(message) = wrong_escape {
        warn(Category::Syntax, &message)?;
    }
    Ok(())
}

fn number(word: &[char]) -> Parse<Literal> {
    let text: String = word.iter().filter(|&&c| c != '_').map(char::to_ascii_lowercase).collect();
    let radix = match text.get(..2) {
        Some("0x") => 16,
        Some("0o") => 8,
        Some("0b") => 2,
        _ => 10,
    };
    if radix != 10 {
        let n = BigInt::from_str_radix(&text[2..], radix).map_err(|_| ParseError::Syntax)?;
        return Ok(Literal::Int(PyInt::from(n)));
    }
    if let Some(imaginary) = text.strip_suffix('j') {
        return Ok(Literal::Complex(0.0, imaginary.parse().map_err(|_| ParseError::Syntax)?));
    }
    if text.contains(['.', 'e']) {
        return Ok(Literal::Float(text.parse().map_err(|_| ParseError::Syntax)?));
    }
    if text.len() > MAX_STR_DIGITS {
        return Err(ParseError::Syntax);
    }
    let n = BigInt::from_str_radix(&text, 10).map_err(|_| ParseError::Syntax)?;
    Ok(Literal::Int(PyInt::from(n)))
}

fn malformed<T>(node: &Node) -> Result<T> {
    let class = match &node.kind {
        NodeKind::Constant(_) => "Constant",
        NodeKind::Sign { .. } => "UnaryOp",
        NodeKind::Sum { .. } => "BinOp",
        NodeKind::Tuple(_) => "Tuple",
        NodeKind::List(_) => "List",
        NodeKind::Set(_) => "Set",
        NodeKind::Dict(_) => "Dict",
        NodeKind::EmptySet => "Call",
        NodeKind::Other(class) => class,
    };
    bail!(Value, "malformed node or string on line {}: <ast.{class} object>", node.line)
}

fn convert_number(node: &Node) -> Result<Literal> {
    match &node.kind {
        NodeKind::Constant(v @ (Literal::Int(_) | Literal::Float(_) | Literal::Complex(..))) => {
            Ok(v.clone())
        }
        _ => malformed(node),
    }
}

fn convert_signed_number(node: &Node) -> Result<Literal> {
    let NodeKind::Sign { minus, operand } = &node.kind else { return convert_number(node) };
    Ok(match convert_number(operand)? {
        Literal::Int(n) if *minus => Literal::Int(PyInt::from(-n.to_bigint())),
        Literal::Float(v) if *minus => Literal::Float(-v),
        Literal::Complex(re, im) if *minus => Literal::Complex(-re, -im),
        value => value,
    })
}

fn convert(node: &Node) -> Result<Literal> {
    let all = |items: &[Node]| items.iter().map(convert).collect::<Result<Vec<_>>>();
    Ok(match &node.kind {
        NodeKind::Constant(value) => value.clone(),
        NodeKind::Tuple(items) => Literal::Tuple(all(items)?),
        NodeKind::List(items) => Literal::List(all(items)?),
        NodeKind::EmptySet => Literal::Set(Vec::new()),
        NodeKind::Set(items) => {
            let mut seen = HashSet::new();
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let item = convert(item)?;
                if seen.insert(item.key()?) {
                    out.push(item);
                }
            }
            Literal::Set(out)
        }
        NodeKind::Dict(entries) => {
            let mut places: HashMap<Key, usize> = HashMap::new();
            let mut out: Vec<(Literal, Literal)> = Vec::with_capacity(entries.len());
            for (key, value) in entries {
                let (key, value) = (convert(key)?, convert(value)?);
                // An equal key keeps its first form and gets the new value.
                match places.entry(key.key()?) {
                    Entry::Occupied(place) => {
                        out[*place.get()].1 = value;
                    }
                    Entry::Vacant(place) => {
                        place.insert(out.len());
                        out.push((key, value));
                    }
                }
            }
            Literal::Dict(out)
        }
        NodeKind::Sum { minus, left, right } => {
            let left = convert_signed_number(left)?;
            let right = convert_number(right)?;
            let left = match left {
                Literal::Int(n) if matches!(right, Literal::Complex(..)) => n.to_f64()?,
                Literal::Float(v) => v,
                _ => return malformed(node),
            };
            let Literal::Complex(re, im) = right else { return malformed(node) };
            if *minus {
                Literal::Complex(left - re, 0.0 - im)
            } else {
                Literal::Complex(left + re, 0.0 + im)
            }
        }
        NodeKind::Sign { .. } | NodeKind::Other(_) => convert_signed_number(node)?,
    })
}
