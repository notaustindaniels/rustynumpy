//! `re.search` (`re/_parser.py` of Python 3.13), for the patterns of `assert_raises_regex`.
//!
//! Only whether there is a match is of interest. Then it does not matter in which order the
//! alternatives are tried, so that all can be followed at the same time, and the time is
//! proportional to the length of the text.

use rustynumpy_core::strings::unicode;
use rustynumpy_core::{Error, Result, bail};

use super::text::quoted;

/// Larger programs, which come from nested repetitions, are refused.
const MAX_INSTRUCTIONS: usize = 1_000_000;
/// The nesting that is allowed. The parser calls itself for each level.
const MAX_DEPTH: usize = 200;

/// A compiled regular expression.
pub(super) struct Regex(Program);

type Program = Vec<Instruction>;

#[derive(Debug)]
enum Instruction {
    Char(Set),
    Assert(Assertion),
    /// Does (or with `negate` does not) the program match here? With a width it must match the
    /// characters before this position.
    Look {
        program: Program,
        behind: Option<usize>,
        negate: bool,
    },
    Split(usize, usize),
    Jump(usize),
    Match,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Assertion {
    Start,
    LineStart,
    /// At the end or before the last line end
    End,
    LineEnd,
    TextEnd,
    Boundary,
    NoBoundary,
}

/// Characters that match at one position.
#[derive(Clone, Debug)]
struct Set {
    items: Vec<SetItem>,
    negate: bool,
}

#[derive(Clone, Debug)]
enum SetItem {
    Range(char, char),
    /// One of `d`, `s` and `w`, or its complement
    Category(char, bool),
}

impl Set {
    fn contains(&self, c: char) -> bool {
        let is_in = |item: &SetItem| match *item {
            SetItem::Range(first, last) => (first..=last).contains(&c),
            SetItem::Category(category, negate) => {
                let is_in = match category {
                    'd' => unicode::is_decimal(c.into()),
                    's' => unicode::is_space(c.into()),
                    _ => is_word(c),
                };
                is_in != negate
            }
        };
        self.items.iter().any(is_in) != self.negate
    }
}

fn is_word(c: char) -> bool {
    c == '_' || unicode::is_alnum(c.into())
}

#[derive(Clone, Debug)]
enum Node {
    Char(Set),
    Assert(Assertion),
    Look { node: Box<Node>, behind: bool, negate: bool },
    Sequence(Vec<Node>),
    Alternatives(Vec<Node>),
    Repeat(Box<Node>, usize, Option<usize>),
}

impl Node {
    fn literal(c: char) -> Node {
        Node::Char(Set { items: vec![SetItem::Range(c, c)], negate: false })
    }

    /// The number of characters it matches, if that is always the same.
    fn width(&self) -> Option<usize> {
        match self {
            Node::Char(_) => Some(1),
            Node::Assert(_) | Node::Look { .. } => Some(0),
            Node::Sequence(nodes) => nodes.iter().map(Node::width).sum(),
            Node::Alternatives(nodes) => {
                let width = nodes[0].width()?;
                nodes.iter().all(|node| node.width() == Some(width)).then_some(width)
            }
            Node::Repeat(node, min, max) => match node.width()? {
                0 => Some(0),
                width => (*max == Some(*min)).then_some(width.checked_mul(*min)?),
            },
        }
    }

    fn compile(&self, program: &mut Program) -> Result<()> {
        if program.len() > MAX_INSTRUCTIONS {
            bail!(NotImplemented, "the regular expression is too large");
        }
        match self {
            Node::Char(set) => program.push(Instruction::Char(set.clone())),
            Node::Assert(assertion) => program.push(Instruction::Assert(*assertion)),
            Node::Look { node, behind, negate } => {
                let Some(width) = (if *behind { node.width() } else { Some(0) }) else {
                    bail!(Value, "look-behind requires fixed-width pattern");
                };
                let program_of_node = compile(node)?;
                program.push(Instruction::Look {
                    program: program_of_node,
                    behind: behind.then_some(width),
                    negate: *negate,
                });
            }
            Node::Sequence(nodes) => {
                for node in nodes {
                    node.compile(program)?;
                }
            }
            Node::Alternatives(nodes) => {
                let mut ends = Vec::new();
                for (i, node) in nodes.iter().enumerate() {
                    if i + 1 == nodes.len() {
                        node.compile(program)?;
                        break;
                    }
                    let split = program.len();
                    program.push(Instruction::Match);
                    node.compile(program)?;
                    ends.push(program.len());
                    program.push(Instruction::Match);
                    program[split] = Instruction::Split(split + 1, program.len());
                }
                for end in ends {
                    program[end] = Instruction::Jump(program.len());
                }
            }
            Node::Repeat(node, min, max) => {
                for _ in 0..*min {
                    node.compile(program)?;
                }
                let mut splits = Vec::new();
                for _ in *min..max.unwrap_or(*min + 1) {
                    splits.push(program.len());
                    program.push(Instruction::Match);
                    node.compile(program)?;
                }
                if max.is_none() {
                    program.push(Instruction::Jump(splits[0]));
                }
                for split in splits {
                    program[split] = Instruction::Split(split + 1, program.len());
                }
            }
        }
        Ok(())
    }
}

fn compile(node: &Node) -> Result<Program> {
    let mut program = Vec::new();
    node.compile(&mut program)?;
    program.push(Instruction::Match);
    Ok(program)
}

impl Regex {
    /// Fails with a `ValueError` where Python raises `re.PatternError`.
    pub(super) fn new(pattern: &str) -> Result<Regex> {
        let mut parser = Parser {
            pattern: pattern.chars().collect(),
            at: 0,
            flags: Flags::default(),
            depth: 0,
            groups: 0,
            names: Vec::new(),
        };
        parser.check_end()?;
        let node = parser.alternatives(true)?;
        if parser.peek().is_some() {
            return Err(parser.error("unbalanced parenthesis", 0));
        }
        compile(&node).map(Regex)
    }

    /// `bool(re.search(pattern, text))`
    pub(super) fn is_match(&self, text: &str) -> bool {
        run(&self.0, &text.chars().collect::<Vec<_>>(), 0, true, None)
    }
}

/// Does the program match at `start`, or with `search` anywhere behind it? The match has to end
/// at `end`, if that is given.
fn run(program: &Program, text: &[char], start: usize, search: bool, end: Option<usize>) -> bool {
    let mut current = Vec::new();
    // The last position at which an instruction was reached, plus one
    let mut seen = vec![0; program.len()];
    let mut stack = Vec::new();
    for at in start..=text.len() {
        if at == start || search {
            current.push(0);
        }
        if current.is_empty() || end.is_some_and(|end| at > end) {
            return false;
        }
        let mut next = Vec::new();
        for pc in current {
            stack.push(pc);
            while let Some(pc) = stack.pop() {
                if std::mem::replace(&mut seen[pc], at + 1) == at + 1 {
                    continue;
                }
                match &program[pc] {
                    Instruction::Char(set) => {
                        if text.get(at).is_some_and(|&c| set.contains(c)) {
                            next.push(pc + 1);
                        }
                    }
                    Instruction::Assert(assertion) => {
                        if holds(*assertion, text, at) {
                            stack.push(pc + 1);
                        }
                    }
                    Instruction::Look { program, behind, negate } => {
                        let is_match = match behind {
                            None => run(program, text, at, false, None),
                            Some(width) => at
                                .checked_sub(*width)
                                .is_some_and(|start| run(program, text, start, false, Some(at))),
                        };
                        if is_match != *negate {
                            stack.push(pc + 1);
                        }
                    }
                    Instruction::Split(a, b) => stack.extend([*b, *a]),
                    Instruction::Jump(to) => stack.push(*to),
                    Instruction::Match => {
                        if end.is_none_or(|end| at == end) {
                            return true;
                        }
                    }
                }
            }
        }
        current = next;
    }
    false
}

fn holds(assertion: Assertion, text: &[char], at: usize) -> bool {
    let is_boundary = || {
        let before = at > 0 && is_word(text[at - 1]);
        before != text.get(at).is_some_and(|&c| is_word(c))
    };
    match assertion {
        Assertion::Start => at == 0,
        Assertion::LineStart => at == 0 || text[at - 1] == '\n',
        Assertion::End => at == text.len() || at + 1 == text.len() && text[at] == '\n',
        Assertion::LineEnd => at == text.len() || text[at] == '\n',
        Assertion::TextEnd => at == text.len(),
        // Before Python 3.14 neither of them matches in an empty text.
        Assertion::Boundary => !text.is_empty() && is_boundary(),
        Assertion::NoBoundary => !text.is_empty() && !is_boundary(),
    }
}

#[derive(Clone, Copy, Default)]
struct Flags {
    multiline: bool,
    dot_all: bool,
}

struct Parser {
    pattern: Vec<char>,
    at: usize,
    flags: Flags,
    depth: usize,
    groups: usize,
    names: Vec<(String, usize)>,
}

/// What a backslash stands for.
enum Escape {
    Char(char),
    Category(char, bool),
    Assert(Assertion),
}

impl Parser {
    /// An error that is `back` characters before the next one.
    fn error(&self, message: impl std::fmt::Display, back: usize) -> Error {
        Error::value(format!("{message} at position {}", self.at - back))
    }

    fn unsupported(&self, what: &str) -> Error {
        Error::not_implemented(format!("{what} in regular expressions"))
    }

    fn peek(&self) -> Option<char> {
        self.pattern.get(self.at).copied()
    }

    /// A backslash cannot be the last character. Python notices that one character ahead.
    fn check_end(&self) -> Result<()> {
        if self.at + 1 == self.pattern.len() && self.pattern[self.at] == '\\' {
            return Err(self.error("bad escape (end of pattern)", 0));
        }
        Ok(())
    }

    /// The next character, or a backslash and the character behind it.
    fn next(&mut self) -> Result<Option<(char, Option<char>)>> {
        let Some(c) = self.peek() else { return Ok(None) };
        self.at += 1;
        let escaped = if c == '\\' { self.peek() } else { None };
        self.at += usize::from(escaped.is_some());
        self.check_end()?;
        Ok(Some((c, escaped)))
    }

    fn eat(&mut self, c: char) -> Result<bool> {
        let found = self.peek() == Some(c) && c != '\\';
        if found {
            self.next()?;
        }
        Ok(found)
    }

    fn eat_while(&mut self, max: usize, accept: impl Fn(char) -> bool) -> Result<String> {
        let mut text = String::new();
        while text.len() < max
            && let Some(c) = self.peek().filter(|&c| accept(c))
        {
            text.push(c);
            self.next()?;
        }
        Ok(text)
    }

    /// Everything until a closing parenthesis or the end.
    fn alternatives(&mut self, is_top: bool) -> Result<Node> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            bail!(Recursion, "maximum recursion depth exceeded");
        }
        let mut nodes = Vec::new();
        loop {
            nodes.push(self.sequence(is_top && nodes.is_empty())?);
            if !self.eat('|')? {
                break;
            }
        }
        self.depth -= 1;
        Ok(if nodes.len() == 1 { nodes.remove(0) } else { Node::Alternatives(nodes) })
    }

    fn sequence(&mut self, is_first: bool) -> Result<Node> {
        let mut nodes = Vec::new();
        while let Some(c) = self.peek().filter(|c| !matches!(c, '|' | ')')) {
            let start = self.at;
            let Some((_, escaped)) = self.next()? else { break };
            let node = match c {
                '\\' => match self.escape(escaped.unwrap_or_default(), false)? {
                    Escape::Char(c) => Node::literal(c),
                    Escape::Assert(assertion) => Node::Assert(assertion),
                    Escape::Category(category, negate) => Node::Char(Set {
                        items: vec![SetItem::Category(category, negate)],
                        negate: false,
                    }),
                },
                '[' => self.set(start)?,
                '*' | '+' | '?' | '{' => {
                    let Some((min, max)) = self.quantifier(c)? else {
                        nodes.push(Node::literal(c));
                        continue;
                    };
                    let back = self.at - start;
                    match nodes.last() {
                        None | Some(Node::Assert(_)) => {
                            return Err(self.error("nothing to repeat", back));
                        }
                        Some(Node::Repeat(..)) => return Err(self.error("multiple repeat", back)),
                        Some(_) => {}
                    }
                    // Whether it prefers short matches does not matter.
                    if !self.eat('?')? && self.eat('+')? {
                        return Err(self.unsupported("possessive quantifiers"));
                    }
                    let node = nodes.pop().unwrap_or(Node::Sequence(Vec::new()));
                    Node::Repeat(Box::new(node), min, max)
                }
                '.' => {
                    let items =
                        if self.flags.dot_all { vec![] } else { vec![SetItem::Range('\n', '\n')] };
                    Node::Char(Set { items, negate: true })
                }
                '^' if self.flags.multiline => Node::Assert(Assertion::LineStart),
                '^' => Node::Assert(Assertion::Start),
                '$' if self.flags.multiline => Node::Assert(Assertion::LineEnd),
                '$' => Node::Assert(Assertion::End),
                '(' => match self.group(start, is_first && nodes.is_empty())? {
                    Some(node) => node,
                    None => continue,
                },
                c => Node::literal(c),
            };
            nodes.push(node);
        }
        Ok(Node::Sequence(nodes))
    }

    /// The numbers of a quantifier. A brace that does not start one gives `None`.
    fn quantifier(&mut self, c: char) -> Result<Option<(usize, Option<usize>)>> {
        match c {
            '?' => return Ok(Some((0, Some(1)))),
            '*' => return Ok(Some((0, None))),
            '+' => return Ok(Some((1, None))),
            _ => {}
        }
        let start = self.at;
        if self.peek() == Some('}') {
            return Ok(None);
        }
        let is_digit = |c: char| c.is_ascii_digit();
        let low = self.eat_while(usize::MAX, is_digit)?;
        let high = if self.eat(',')? { self.eat_while(usize::MAX, is_digit)? } else { low.clone() };
        if !self.eat('}')? {
            self.at = start;
            return Ok(None);
        }
        let number = |text: &str| match text.parse::<u32>() {
            _ if text.is_empty() => Ok(None),
            Ok(v) if v < u32::MAX => Ok(Some(v as usize)),
            _ => Err(Error::overflow("the repetition number is too large")),
        };
        let (min, max) = (number(&low)?.unwrap_or(0), number(&high)?);
        if max.is_some_and(|max| max < min) {
            let back = self.at - start;
            return Err(self.error("min repeat greater than max repeat", back));
        }
        Ok(Some((min, max)))
    }

    /// What follows an opening bracket at `start`.
    fn set(&mut self, start: usize) -> Result<Node> {
        let mut items = Vec::new();
        let negate = self.eat('^')?;
        loop {
            let Some(first) = self.next()? else {
                let back = self.at - start;
                return Err(self.error("unterminated character set", back));
            };
            if first.0 == ']' && !items.is_empty() {
                break;
            }
            let item = self.set_item(first)?;
            if !self.eat('-')? {
                items.push(item);
                continue;
            }
            let Some(last) = self.next()? else {
                let back = self.at - start;
                return Err(self.error("unterminated character set", back));
            };
            if last.0 == ']' {
                items.extend([item, SetItem::Range('-', '-')]);
                break;
            }
            let other = self.set_item(last)?;
            match (&item, &other) {
                (&SetItem::Range(first, _), &SetItem::Range(last, _)) if first <= last => {
                    items.push(SetItem::Range(first, last));
                }
                _ => {
                    let text = |(c, escaped): (char, Option<char>)| {
                        std::iter::once(c).chain(escaped).collect::<String>()
                    };
                    let range = format!("{}-{}", text(first), text(last));
                    let back = range.chars().count();
                    return Err(self.error(format!("bad character range {range}"), back));
                }
            }
        }
        Ok(Node::Char(Set { items, negate }))
    }

    fn set_item(&mut self, (c, escaped): (char, Option<char>)) -> Result<SetItem> {
        let Some(escaped) = escaped else { return Ok(SetItem::Range(c, c)) };
        Ok(match self.escape(escaped, true)? {
            Escape::Category(category, negate) => SetItem::Category(category, negate),
            Escape::Char(c) => SetItem::Range(c, c),
            Escape::Assert(_) => return Err(self.error(format!("bad escape \\{escaped}"), 2)),
        })
    }

    /// The meaning of a backslash and the character `c`, which have been read.
    fn escape(&mut self, c: char, in_set: bool) -> Result<Escape> {
        let octal = |c: char| matches!(c, '0'..='7');
        let char =
            |c: u32| Ok(Escape::Char(char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)));
        Ok(match c {
            'd' | 's' | 'w' => Escape::Category(c, false),
            'D' | 'S' | 'W' => Escape::Category(c.to_ascii_lowercase(), true),
            'A' if !in_set => Escape::Assert(Assertion::Start),
            'Z' if !in_set => Escape::Assert(Assertion::TextEnd),
            'B' if !in_set => Escape::Assert(Assertion::NoBoundary),
            'b' if !in_set => Escape::Assert(Assertion::Boundary),
            'b' => Escape::Char('\x08'),
            'a' => Escape::Char('\x07'),
            'f' => Escape::Char('\x0c'),
            'n' => Escape::Char('\n'),
            'r' => Escape::Char('\r'),
            't' => Escape::Char('\t'),
            'v' => Escape::Char('\x0b'),
            'x' | 'u' | 'U' => {
                let count = match c {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let digits = self.eat_while(count, |c| c.is_ascii_hexdigit())?;
                let back = digits.len() + 2;
                if digits.len() < count {
                    return Err(self.error(format!("incomplete escape \\{c}{digits}"), back));
                }
                match u32::from_str_radix(&digits, 16) {
                    // A surrogate is not equal to any character of the text.
                    Ok(v) if v <= 0x10ffff => {
                        if char::from_u32(v).is_none() {
                            return Err(self.unsupported("surrogates"));
                        }
                        return char(v);
                    }
                    _ => return Err(self.error(format!("bad escape \\{c}{digits}"), back)),
                }
            }
            'N' => return Err(self.unsupported("names of characters")),
            '0'..='7' if in_set || c == '0' => {
                let digits = format!("{c}{}", self.eat_while(2, octal)?);
                return self.octal(&digits);
            }
            '1'..='9' if !in_set => {
                let mut digits = c.to_string();
                digits += &self.eat_while(1, |c| c.is_ascii_digit())?;
                if digits.len() == 2 && digits.chars().all(octal) && self.peek().is_some_and(octal)
                {
                    digits += &self.eat_while(1, octal)?;
                    return self.octal(&digits);
                }
                if digits.parse().is_ok_and(|group: usize| group <= self.groups) {
                    return Err(self.unsupported("references to groups"));
                }
                let message = format!("invalid group reference {digits}");
                return Err(self.error(message, digits.len()));
            }
            c if c.is_ascii_alphanumeric() => {
                return Err(self.error(format!("bad escape \\{c}"), 2));
            }
            c => Escape::Char(c),
        })
    }

    fn octal(&self, digits: &str) -> Result<Escape> {
        match u8::from_str_radix(digits, 8) {
            Ok(v) => Ok(Escape::Char(v.into())),
            Err(_) => {
                let message = format!("octal escape value \\{digits} outside of range 0-0o377");
                Err(self.error(message, digits.len() + 1))
            }
        }
    }

    /// What follows an opening parenthesis at `start`; comments and flags are no nodes.
    fn group(&mut self, start: usize, may_set_flags: bool) -> Result<Option<Node>> {
        let outer = self.flags;
        if self.eat('?')? {
            let Some((c, _)) = self.next()? else {
                return Err(self.error("unexpected end of pattern", 0));
            };
            match c {
                ':' => {}
                'P' if self.eat('<')? => {
                    let name = self.name('>')?;
                    let is_start = |c: char| c == '_' || unicode::is_alpha(c.into());
                    if !name.starts_with(is_start) || !name.chars().all(is_word) {
                        let message = format!("bad character in group name {}", quoted(&name));
                        return Err(self.error(message, name.chars().count() + 1));
                    }
                    self.groups += 1;
                    if let Some((_, number)) = self.names.iter().find(|known| known.0 == name) {
                        let message = format!(
                            "redefinition of group name {} as group {}; was group {number}",
                            quoted(&name),
                            self.groups
                        );
                        return Err(self.error(message, name.chars().count() + 1));
                    }
                    self.names.push((name, self.groups));
                }
                'P' if self.eat('=')? => {
                    let name = self.name(')')?;
                    if self.names.iter().any(|known| known.0 == name) {
                        return Err(self.unsupported("references to groups"));
                    }
                    let message = format!("unknown group name {}", quoted(&name));
                    return Err(self.error(message, name.chars().count() + 1));
                }
                'P' => {
                    let Some((c, _)) = self.next()? else {
                        return Err(self.error("unexpected end of pattern", 0));
                    };
                    return Err(self.error(format!("unknown extension ?P{c}"), 3));
                }
                '#' => loop {
                    match self.next()? {
                        Some((')', _)) => return Ok(None),
                        Some(_) => {}
                        None => {
                            let back = self.at - start;
                            return Err(self.error("missing ), unterminated comment", back));
                        }
                    }
                },
                '=' | '!' | '<' => {
                    let behind = c == '<';
                    let kind = if behind { self.next()?.map(|token| token.0) } else { Some(c) };
                    let negate = match kind {
                        Some('=') => false,
                        Some('!') => true,
                        Some(c) => {
                            return Err(self.error(format!("unknown extension ?<{c}"), 3));
                        }
                        None => return Err(self.error("unexpected end of pattern", 0)),
                    };
                    let node = Box::new(self.alternatives(false)?);
                    self.close(start)?;
                    return Ok(Some(Node::Look { node, behind, negate }));
                }
                '(' => return Err(self.unsupported("conditions")),
                '>' => return Err(self.unsupported("atomic groups")),
                'a' | 'i' | 'L' | 'm' | 's' | 'u' | 'x' | '-' => {
                    let is_global = self.set_flags(c)?;
                    if is_global {
                        if !may_set_flags {
                            let back = self.at - start;
                            let message = "global flags not at the start of the expression";
                            return Err(self.error(message, back));
                        }
                        return Ok(None);
                    }
                }
                c => return Err(self.error(format!("unknown extension ?{c}"), 2)),
            }
        } else {
            self.groups += 1;
        }
        let node = self.alternatives(false)?;
        self.close(start)?;
        self.flags = outer;
        // So that a repetition in the group is not one that the group cannot be repeated by.
        Ok(Some(Node::Sequence(vec![node])))
    }

    fn close(&mut self, start: usize) -> Result<()> {
        if self.eat(')')? {
            return Ok(());
        }
        let back = self.at - start;
        Err(self.error("missing ), unterminated subpattern", back))
    }

    /// The name of a group, which ends with `end`.
    fn name(&mut self, end: char) -> Result<String> {
        let mut name = String::new();
        loop {
            match self.next()? {
                Some((c, None)) if c == end => break,
                Some((c, escaped)) => name.extend(std::iter::once(c).chain(escaped)),
                None if name.is_empty() => return Err(self.error("missing group name", 0)),
                None => {
                    let message = format!("missing {end}, unterminated name");
                    return Err(self.error(message, name.chars().count()));
                }
            }
        }
        if name.is_empty() {
            return Err(self.error("missing group name", 1));
        }
        Ok(name)
    }

    /// Inline flags, of which `c` is the first. Do they hold for the whole expression?
    fn set_flags(&mut self, first: char) -> Result<bool> {
        const FLAGS: &str = "iLmsxau";
        let mut on = String::new();
        let mut off = String::new();
        let mut c = first;
        while c != '-' {
            if c == 'L' {
                let message = "bad inline flags: cannot use 'L' flag with a str pattern";
                return Err(self.error(message, 0));
            }
            on.push(c);
            if on.contains('a') && on.contains('u') {
                let message = "bad inline flags: flags 'a', 'u' and 'L' are incompatible";
                return Err(self.error(message, 0));
            }
            c = self.flag("missing -, : or )")?;
            if matches!(c, ')' | '-' | ':') {
                break;
            }
            if !FLAGS.contains(c) {
                return Err(self.no_flag(c, "missing -, : or )"));
            }
        }
        if c == '-' {
            c = self.flag("missing flag")?;
            if !FLAGS.contains(c) {
                return Err(self.no_flag(c, "missing flag"));
            }
            while c != ':' {
                if matches!(c, 'a' | 'u' | 'L') {
                    let message = "bad inline flags: cannot turn off flags 'a', 'u' and 'L'";
                    return Err(self.error(message, 0));
                }
                off.push(c);
                c = self.flag("missing :")?;
                if c != ':' && !FLAGS.contains(c) {
                    return Err(self.no_flag(c, "missing :"));
                }
            }
        }
        if on.chars().any(|c| off.contains(c)) {
            return Err(self.error("bad inline flags: flag turned on and off", 1));
        }
        if on.contains(['i', 'x', 'a']) {
            return Err(self.unsupported("the flags i, x and a"));
        }
        self.flags.multiline = (self.flags.multiline || on.contains('m')) && !off.contains('m');
        self.flags.dot_all = (self.flags.dot_all || on.contains('s')) && !off.contains('s');
        Ok(c == ')')
    }

    fn flag(&mut self, missing: &str) -> Result<char> {
        match self.next()? {
            Some((c, _)) => Ok(c),
            None => Err(self.error(missing, 0)),
        }
    }

    fn no_flag(&self, c: char, missing: &str) -> Error {
        let message = if unicode::is_alpha(c.into()) { "unknown flag" } else { missing };
        self.error(message, 1)
    }
}
