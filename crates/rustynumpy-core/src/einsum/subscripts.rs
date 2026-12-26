//! Parsing strings like `"ij,jk->ik"` (`parse_operand_subscripts` and
//! `parse_output_subscripts` in `einsum.cpp`).

use crate::dims::MAXDIMS;
use crate::error::{Error, Result};
use smallvec::SmallVec;

/// What the subscripts say about an axis of an operand or of the result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Label {
    /// It belongs to the ellipsis.
    Broadcast,
    /// It has this letter.
    Letter(u8),
}

pub(super) type Labels = SmallVec<[Label; 8]>;

/// The meaning of a string of subscripts for operands with given numbers of axes.
#[derive(Debug)]
pub(super) struct Subscripts {
    /// One label for each axis of each operand.
    pub operands: SmallVec<[Labels; 4]>,
    /// One label for each axis of the result. No letter occurs twice.
    pub output: Labels,
    /// The letters that occur in operands but not in the result, in alphabetical order.
    /// The products are summed over them.
    pub summed: SmallVec<[u8; 8]>,
}

impl Subscripts {
    /// `ndims` are the numbers of axes of the operands, of which there is at least one.
    pub fn parse(mut text: &[u8], ndims: &[usize]) -> Result<Subscripts> {
        let mut operands = SmallVec::new();
        let last = ndims.len() - 1;
        for (iop, &ndim) in ndims.iter().enumerate() {
            let length = text
                .iter()
                .position(|c| matches!(c, b',' | b'-'))
                .unwrap_or(text.len());
            // It sounds the wrong way round, but NumPy says so.
            let problem = match (iop == last, text.get(length) == Some(&b',')) {
                (true, true) => Some("more"),
                (false, false) => Some("fewer"),
                _ => None,
            };
            if let Some(more) = problem {
                return Err(Error::value(format!(
                    "{more} operands provided to einstein sum function than specified in the \
                     subscripts string"
                )));
            }
            operands.push(parse_operand(&text[..length], ndim, iop)?);
            text = &text[length + usize::from(iop < last)..];
        }

        let mut counts = [0usize; 128];
        for &label in operands.iter().flat_map(|labels: &Labels| labels) {
            if let Label::Letter(letter) = label {
                counts[letter as usize] += 1;
            }
        }
        let used = |count: fn(usize) -> bool| {
            (b'A'..=b'z').filter(move |&letter| count(counts[letter as usize]))
        };
        let ndim_broadcast = operands
            .iter()
            .map(|labels: &Labels| labels.iter().filter(|&&l| l == Label::Broadcast).count())
            .max()
            .unwrap_or(0);

        let output = if text.is_empty() {
            // The result has all letters that occur just once, and the ellipsis on the left.
            let mut output = Labels::from_elem(Label::Broadcast, ndim_broadcast);
            output.extend(used(|n| n == 1).map(Label::Letter));
            if output.len() > MAXDIMS {
                return Err(Error::value(
                    "einstein sum subscript string has too many distinct labels",
                ));
            }
            output
        } else if let Some(text) = text.strip_prefix(b"->") {
            parse_output(text, ndim_broadcast, |letter| counts[letter as usize] > 0)?
        } else {
            return Err(Error::value(
                "einstein sum subscript string does not contain proper '->' output specified",
            ));
        };
        let summed = used(|n| n > 0)
            .filter(|&letter| !output.contains(&Label::Letter(letter)))
            .collect();
        Ok(Subscripts {
            operands,
            output,
            summed,
        })
    }
}

/// A part of the string: a letter, an ellipsis, or a dot that is not part of one.
enum Token {
    Letter(u8),
    Ellipsis,
    StrayDot,
}

/// The parts of the subscripts of an operand or of the result, without spaces.
fn tokens(text: &[u8]) -> impl Iterator<Item = Result<Token>> {
    let mut at = 0;
    std::iter::from_fn(move || {
        while text.get(at) == Some(&b' ') {
            at += 1;
        }
        let c = *text.get(at)?;
        at += 1;
        Some(match c {
            b'.' if text[at..].starts_with(b"..") => {
                at += 2;
                Ok(Token::Ellipsis)
            }
            b'.' => Ok(Token::StrayDot),
            c if c.is_ascii_alphabetic() => Ok(Token::Letter(c)),
            c => Err(invalid(c)),
        })
    })
}

#[cold]
fn invalid(c: u8) -> Error {
    if !c.is_ascii() {
        // What Python makes of a negative `char` in a message.
        return Error::new(
            crate::ErrorKind::Overflow,
            "character argument not in range(0x110000)",
        );
    }
    Error::value(format!(
        "invalid subscript '{}' in einstein sum subscripts string, subscripts must be letters",
        c as char
    ))
}

fn parse_operand(text: &[u8], ndim: usize, iop: usize) -> Result<Labels> {
    let mut labels = Labels::new();
    let mut ellipsis = None;
    for token in tokens(text) {
        match token? {
            Token::Letter(_) if labels.len() >= ndim => {
                return Err(Error::value(format!(
                    "einstein sum subscripts string contains too many subscripts for operand {iop}"
                )));
            }
            Token::Letter(letter) => labels.push(Label::Letter(letter)),
            Token::Ellipsis if ellipsis.is_none() => ellipsis = Some(labels.len()),
            Token::Ellipsis | Token::StrayDot => {
                return Err(Error::value(format!(
                    "einstein sum subscripts string contains a '.' that is not part of an \
                     ellipsis ('...') in operand {iop}"
                )));
            }
        }
    }
    let missing = ndim - labels.len();
    match ellipsis {
        Some(at) => labels.insert_many(at, std::iter::repeat_n(Label::Broadcast, missing)),
        None if missing > 0 => {
            return Err(Error::value(
                "operand has more dimensions than subscripts given in einstein sum, but no '...' \
                 ellipsis provided to broadcast the extra dimensions.",
            ));
        }
        None => {}
    }
    Ok(labels)
}

fn parse_output(
    text: &[u8],
    ndim_broadcast: usize,
    is_used: impl Fn(u8) -> bool,
) -> Result<Labels> {
    let too_many = || {
        Error::value("einstein sum subscripts string contains too many subscripts in the output")
    };
    let mut labels = Labels::new();
    let mut has_ellipsis = false;
    let mut rest = text.iter();
    for token in tokens(text) {
        match token? {
            Token::Letter(letter) => {
                // NumPy looks at the rest of the string, before it knows that it is valid.
                rest.by_ref().find(|&&c| c == letter);
                if rest.as_slice().contains(&letter) {
                    return Err(Error::value(format!(
                        "einstein sum subscripts string includes output subscript '{}' multiple \
                         times",
                        letter as char
                    )));
                }
                if !is_used(letter) {
                    return Err(Error::value(format!(
                        "einstein sum subscripts string included output subscript '{}' which \
                         never appeared in an input",
                        letter as char
                    )));
                }
                if labels.len() >= MAXDIMS {
                    return Err(too_many());
                }
                labels.push(Label::Letter(letter));
            }
            Token::Ellipsis if !has_ellipsis => {
                if labels.len() + ndim_broadcast > MAXDIMS {
                    return Err(too_many());
                }
                has_ellipsis = true;
                labels.extend(std::iter::repeat_n(Label::Broadcast, ndim_broadcast));
            }
            Token::Ellipsis | Token::StrayDot => {
                return Err(Error::value(
                    "einstein sum subscripts string contains a '.' that is not part of an \
                     ellipsis ('...') in the output",
                ));
            }
        }
    }
    if !has_ellipsis && ndim_broadcast > 0 {
        return Err(Error::value(
            "output has more dimensions than subscripts given in einstein sum, but no '...' \
             ellipsis provided to broadcast the extra dimensions.",
        ));
    }
    Ok(labels)
}
