//! Core dimensions of generalised ufuncs: `(n?,k),(k,m?)->(n?,m?)`
//! (`_parse_signature` in `ufunc_object.c`).

use crate::error::{Error, Result};
use smallvec::SmallVec;
use std::str::FromStr;

/// A distinct core dimension.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoreDim {
    /// The name, or the digits of a fixed size.
    pub name: String,
    /// The size if it is part of the signature, as in `(3),(3)->(3)`.
    pub fixed: Option<isize>,
    /// `?`: operands may lack this dimension.
    pub optional: bool,
}

/// A parsed signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoreSignature {
    /// The text as given to the parser.
    pub text: String,
    /// Distinct dimensions in order of appearance.
    pub dims: Vec<CoreDim>,
    /// For every operand, its core dimensions as indices into `dims`.
    pub operands: Vec<SmallVec<[usize; 2]>>,
    pub nin: usize,
}

impl FromStr for CoreSignature {
    type Err = Error;

    /// Parses a signature and takes the number of inputs and outputs from it.
    fn from_str(text: &str) -> Result<CoreSignature> {
        let (inputs, outputs) = text.split_once("->").unwrap_or((text, ""));
        let count = |part: &str| part.matches('(').count();
        CoreSignature::parse(text, count(inputs), count(outputs))
    }
}

impl CoreSignature {
    /// Parses the signature of a ufunc with `nin` inputs and `nout` outputs.
    pub fn parse(text: &str, nin: usize, nout: usize) -> Result<CoreSignature> {
        let mut signature = CoreSignature {
            text: text.to_owned(),
            dims: Vec::new(),
            operands: Vec::new(),
            nin,
        };
        let mut cursor = Cursor {
            text: text.as_bytes(),
            pos: 0,
        };
        signature
            .parse_operands(&mut cursor, nin + nout)
            .map_err(|problem| {
                Error::value(format!(
                    "{problem} at position {} in \"{text}\"",
                    cursor.pos
                ))
            })?;
        Ok(signature)
    }

    /// Reads all operands. On failure, the cursor is where the problem is.
    fn parse_operands(
        &mut self,
        cursor: &mut Cursor<'_>,
        nargs: usize,
    ) -> Result<(), &'static str> {
        cursor.skip_spaces(0);
        while cursor.peek(0) != 0 {
            if self.operands.len() == self.nin {
                if cursor.peek(0) != b'-' || cursor.peek(1) != b'>' {
                    return Err("expect '->'");
                }
                cursor.skip_spaces(2);
            }
            if cursor.peek(0) != b'(' {
                return Err("expect '('");
            }
            cursor.skip_spaces(1);
            let operand = self.parse_operand(cursor)?;
            self.operands.push(operand);
            cursor.skip_spaces(1);
            if self.operands.len() != self.nin && self.operands.len() != nargs {
                if cursor.peek(0) != b',' {
                    return Err("expect ','");
                }
                cursor.skip_spaces(1);
            }
        }
        if self.operands.len() != nargs {
            return Err("incomplete signature: not all arguments found");
        }
        Ok(())
    }

    /// Reads the core dimensions of one operand, up to the closing parenthesis.
    fn parse_operand(
        &mut self,
        cursor: &mut Cursor<'_>,
    ) -> Result<SmallVec<[usize; 2]>, &'static str> {
        let mut operand = SmallVec::new();
        while cursor.peek(0) != b')' {
            if cursor.peek(0) == 0 {
                return Err("unexpected end of signature string");
            }
            let fixed = if is_name_start(cursor.peek(0)) {
                None
            } else {
                Some(
                    cursor
                        .fixed_size()
                        .ok_or("expect dimension name or non-zero frozen size")?,
                )
            };
            let name = cursor.name();
            let optional = cursor.peek(name.len()) == b'?';
            let known = self.dims.iter().position(|dim| match fixed {
                Some(_) => dim.fixed == fixed,
                None => dim.name.as_bytes() == name,
            });
            let index = match known {
                None => {
                    let name = String::from_utf8_lossy(name).into_owned();
                    self.dims.push(CoreDim {
                        name,
                        fixed,
                        optional,
                    });
                    self.dims.len() - 1
                }
                Some(index) => match (optional, self.dims[index].optional) {
                    (true, false) => return Err("? cannot be used, name already seen without ?"),
                    (false, true) => return Err("? must be used, name already seen with ?"),
                    _ => index,
                },
            };
            operand.push(index);
            cursor.skip_spaces(name.len() + optional as usize);
            match cursor.peek(0) {
                b')' => {}
                b',' => {
                    cursor.skip_spaces(1);
                    if cursor.peek(0) == b')' {
                        return Err("',' must not be followed by ')'");
                    }
                }
                _ => return Err("expect ',' or ')'"),
            }
        }
        Ok(operand)
    }
}

fn is_name_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

/// A position in the text, which reads as if a NUL followed it.
struct Cursor<'a> {
    text: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn peek(&self, offset: usize) -> u8 {
        self.text.get(self.pos + offset).copied().unwrap_or(0)
    }

    /// Advances by `offset`, and then over blanks.
    fn skip_spaces(&mut self, offset: usize) {
        self.pos += offset;
        while matches!(self.peek(0), b' ' | b'\t') {
            self.pos += 1;
        }
    }

    /// The letters, digits and underscores that follow.
    fn name(&self) -> &'a [u8] {
        let rest = self.text.get(self.pos..).unwrap_or_default();
        let end = rest
            .iter()
            .position(|&b| !is_name_start(b) && !b.is_ascii_digit());
        &rest[..end.unwrap_or(rest.len())]
    }

    /// A positive number that is not the beginning of a name (`_get_size`).
    fn fixed_size(&self) -> Option<isize> {
        let sign = (self.peek(0) == b'+') as usize;
        let digits = Cursor {
            pos: self.pos + sign,
            ..*self
        }
        .name();
        if !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(digits)
            .ok()?
            .parse()
            .ok()
            .filter(|&size| size > 0 && size < isize::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn operands(text: &str) -> Vec<Vec<usize>> {
        let signature: CoreSignature = text.parse().unwrap();
        signature
            .operands
            .iter()
            .map(|operand| operand.to_vec())
            .collect()
    }

    #[test]
    fn dimensions_are_numbered_by_appearance() {
        assert_eq!(operands("(i),(i)->()"), [vec![0], vec![0], vec![]]);
        assert_eq!(
            operands("(n?,k),(k,m?)->(n?,m?)"),
            [vec![0, 1], vec![1, 2], vec![0, 2]]
        );
        assert_eq!(
            operands(" ( i1 ,\ti2 ) , ( J_1 )  ->  (_kAB) "),
            [vec![0, 1], vec![2], vec![3]]
        );
        assert_eq!(
            operands("(3),(03),(x)->(3,x)"),
            [vec![0], vec![0], vec![1], vec![0, 1]]
        );
        assert_eq!(operands("(),()->()"), vec![vec![]; 3]);
        assert_eq!(operands("->(n)"), [vec![0]]);

        let signature: CoreSignature = "(3?,n),(n)->(3?)".parse().unwrap();
        assert_eq!(signature.nin, 2);
        assert_eq!(
            signature.dims[0],
            CoreDim {
                name: "3".into(),
                fixed: Some(3),
                optional: true
            }
        );
        assert_eq!(
            signature.dims[1],
            CoreDim {
                name: "n".into(),
                fixed: None,
                optional: false
            }
        );
    }

    /// Messages of `_umath_tests.test_signature`.
    #[test]
    fn mistakes_are_located() {
        let error = |nin, nout, text| {
            CoreSignature::parse(text, nin, nout)
                .unwrap_err()
                .message()
                .to_owned()
        };
        for (nin, nout, text, expected) in [
            (
                2,
                1,
                "(i),(i)",
                "incomplete signature: not all arguments found at position 7 in \"(i),(i)\"",
            ),
            (
                2,
                1,
                "(i,(i)->()",
                "expect dimension name or non-zero frozen size at position 3 in \"(i,(i)->()\"",
            ),
            (
                2,
                1,
                "(i),(i-)->()",
                "expect ',' or ')' at position 6 in \"(i),(i-)->()\"",
            ),
            (
                2,
                1,
                "((i),(i)->()",
                "expect dimension name or non-zero frozen size at position 1 in \"((i),(i)->()\"",
            ),
            (
                2,
                1,
                "(i)),(i)->()",
                "expect ',' at position 3 in \"(i)),(i)->()\"",
            ),
            (
                2,
                1,
                "i),(i)->()",
                "expect '(' at position 0 in \"i),(i)->()\"",
            ),
            (
                2,
                1,
                "(i),(i)->()()",
                "expect ',' at position 13 in \"(i),(i)->()()\"",
            ),
            (1, 0, "(i)->()", "expect ',' at position 7 in \"(i)->()\""),
            (
                2,
                1,
                "(i),(i)-()",
                "expect '->' at position 7 in \"(i),(i)-()\"",
            ),
            (
                2,
                1,
                "(i),(i)->(",
                "unexpected end of signature string at position 10 in \"(i),(i)->(\"",
            ),
            (
                1,
                1,
                "(i,)->()",
                "',' must not be followed by ')' at position 3 in \"(i,)->()\"",
            ),
            (
                1,
                1,
                "(0)->()",
                "expect dimension name or non-zero frozen size at position 1 in \"(0)->()\"",
            ),
            (
                1,
                1,
                "(3i)->()",
                "expect dimension name or non-zero frozen size at position 1 in \"(3i)->()\"",
            ),
            (
                1,
                1,
                "(i)->(i?)",
                "? cannot be used, name already seen without ? at position 6 in \"(i)->(i?)\"",
            ),
            (
                1,
                1,
                "(i?)->(i)",
                "? must be used, name already seen with ? at position 7 in \"(i?)->(i)\"",
            ),
            (
                1,
                1,
                "(i)->(i),(j)",
                "expect '(' at position 8 in \"(i)->(i),(j)\"",
            ),
            (
                1,
                1,
                "(+3)->()",
                "expect ',' or ')' at position 1 in \"(+3)->()\"",
            ),
        ] {
            assert_eq!(error(nin, nout, text), expected);
        }
    }
}
