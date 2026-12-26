//! What the subscripts of `einsum` mean for the operands (`_parse_einsum_input`).

use super::{Size, invalid};
use crate::ArrayView;
use rustynumpy_core::Result;
use std::collections::BTreeSet;

/// A set of letters.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Letters(u64);

impl Letters {
    pub fn of(term: &str) -> Letters {
        term.bytes().fold(Letters::default(), |set, letter| {
            Letters(set.0 | 1 << (letter - b'A'))
        })
    }

    pub fn iter(self) -> impl Iterator<Item = char> {
        let letters = (0..64).filter(move |i| self.0 >> i & 1 == 1);
        letters.map(|i| char::from(b'A' + i))
    }

    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn and(self, other: Letters) -> Letters {
        Letters(self.0 & other.0)
    }

    pub fn or(self, other: Letters) -> Letters {
        Letters(self.0 | other.0)
    }

    pub fn without(self, other: Letters) -> Letters {
        Letters(self.0 & !other.0)
    }
}

/// The lengths of the axes.
pub(super) struct Sizes([Size; 64]);

impl Sizes {
    pub fn get(&self, letter: char) -> Size {
        self.0[usize::from(letter as u8 - b'A')]
    }

    /// The size of an array with these axes.
    pub fn product(&self, letters: impl IntoIterator<Item = char>) -> Size {
        let sizes = letters.into_iter().map(|letter| self.get(letter));
        sizes.fold(1, Size::saturating_mul)
    }

    /// Finds the lengths, and checks that the operands agree about them.
    pub fn new(terms: &[String], operands: &[ArrayView<'_>]) -> Result<Sizes> {
        let mut sizes: [Option<Size>; 64] = [None; 64];
        for (i, (term, operand)) in terms.iter().zip(operands).enumerate() {
            if term.len() != operand.ndim() {
                return Err(invalid(format!(
                    "Einstein sum subscript {term} does not contain the correct number of indices \
                     for operand {i}."
                )));
            }
            for (letter, &len) in term.chars().zip(operand.shape()) {
                let len = len as Size;
                let size = &mut sizes[usize::from(letter as u8 - b'A')];
                match *size {
                    // The other lengths are those of axes that are broadcast.
                    None | Some(1) => *size = Some(len),
                    Some(known) if len != 1 && len != known => {
                        return Err(invalid(format!(
                            "Size of label '{letter}' for operand {i} ({known}) does not match \
                             previous terms ({len})."
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(Sizes(sizes.map(|size| size.unwrap_or(1))))
    }
}

/// The subscripts with an output, and with letters instead of the ellipses.
pub(super) struct Terms {
    pub inputs: Vec<String>,
    pub output: String,
}

impl Terms {
    pub fn parse(subscripts: &str, operands: &[ArrayView<'_>]) -> Result<Terms> {
        let subscripts = subscripts.replace(' ', "");
        let is_valid = |c: char| c.is_ascii_alphabetic() || ".,->".contains(c);
        if let Some(c) = subscripts.chars().find(|&c| !is_valid(c)) {
            return Err(invalid(format!("Character {c} is not a valid symbol.")));
        }
        let arrows = subscripts.matches("->").count();
        if subscripts.contains(['-', '>'])
            && (arrows != 1 || subscripts.matches(['-', '>']).count() != 2)
        {
            return Err(invalid("Subscripts can only contain one '->'."));
        }
        let (inputs, output) = match subscripts.split_once("->") {
            Some((inputs, output)) => (inputs, Some(output)),
            None => (&subscripts[..], None),
        };
        let mut inputs: Vec<String> = inputs.split(',').map(str::to_owned).collect();
        if inputs.len() != operands.len() {
            return Err(invalid(
                "Number of einsum subscripts must be equal to the number of operands.",
            ));
        }
        let ellipsis = replace_ellipses(&mut inputs, &subscripts, operands)?;
        let output = match output {
            Some(output) => output.replace("...", &ellipsis),
            None => {
                let letters: String = inputs.concat();
                let once = BTreeSet::from_iter(letters.chars())
                    .into_iter()
                    .filter(|&c| letters.matches(c).count() == 1 && !ellipsis.contains(c));
                ellipsis.chars().chain(once).collect()
            }
        };
        for c in output.chars() {
            if output.matches(c).count() != 1 {
                return Err(invalid(format!(
                    "Output character {c} appeared more than once in the output."
                )));
            }
            if !inputs.iter().any(|term| term.contains(c)) {
                return Err(invalid(format!(
                    "Output character {c} did not appear in the input"
                )));
            }
        }
        Ok(Terms { inputs, output })
    }
}

/// Gives letters to the axes that `...` stands for, and returns those of the longest one.
fn replace_ellipses(
    inputs: &mut [String],
    subscripts: &str,
    operands: &[ArrayView<'_>],
) -> Result<String> {
    let unused = ('A'..='Z').chain('a'..='z');
    let unused: String = unused.filter(|&c| !subscripts.contains(c)).collect();
    let mut longest = "";
    for (term, operand) in inputs.iter_mut().zip(operands) {
        if !term.contains('.') {
            continue;
        }
        if term.matches('.').count() != 3 || !term.contains("...") {
            return Err(invalid("Invalid Ellipses."));
        }
        let ndim = operand.ndim();
        let others = term.len() - 3;
        if ndim < others && ndim > 0 {
            return Err(invalid("Ellipses lengths do not match."));
        }
        // The last axes are the same for all operands.
        let count = ndim.saturating_sub(others);
        let start = unused.len().checked_sub(count);
        let start = start.ok_or_else(|| invalid("There are not enough letters for all axes."))?;
        let letters = &unused[start..];
        if letters.len() > longest.len() {
            longest = letters;
        }
        *term = term.replace("...", letters);
    }
    Ok(longest.to_owned())
}
