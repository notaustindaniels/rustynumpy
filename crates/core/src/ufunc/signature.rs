//! Signatures of generalized ufuncs, e.g. `(m?,n),(n,p?)->(m?,p?)`.

use std::fmt;

use crate::error::{Error, Result};

/// A core dimension.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoreDim {
    pub name: String,
    /// The size, if the signature fixes it: `(3),(3)->(3)`.
    pub size: Option<usize>,
    /// Written with `?`: the dimension may be missing in all operands.
    pub optional: bool,
}

/// Parsed signature of a generalized ufunc.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoreSignature {
    text: String,
    /// The distinct dimensions in order of appearance.
    pub dims: Vec<CoreDim>,
    /// For every operand, inputs first: the indices of its dimensions in `dims`.
    pub operands: Vec<Vec<usize>>,
}

impl CoreSignature {
    /// Parse a signature for `nin` inputs and `nout` outputs. Follows
    /// `_parse_signature` in `ufunc_object.c` step by step, because its messages
    /// contain positions.
    pub fn parse(text: &str, nin: usize, nout: usize) -> Result<CoreSignature> {
        let mut dims: Vec<CoreDim> = Vec::new();
        let mut operands: Vec<Vec<usize>> = Vec::new();
        // A NUL marks the end, as in C.
        let s: Vec<u8> = text.bytes().chain([0]).collect();
        let skip = |mut i: usize| {
            while matches!(s[i], b' ' | b'\t') {
                i += 1;
            }
            i
        };
        let mut i = skip(0);
        let fail = |what: &str, i: usize| {
            Err(Error::value(format!("{what} at position {i} in \"{text}\"")))
        };
        while s[i] != 0 {
            if operands.len() == nin {
                if !s[i..].starts_with(b"->") {
                    return fail("expect '->'", i);
                }
                i = skip(i + 2);
            }
            if s[i] != b'(' {
                return fail("expect '('", i);
            }
            i = skip(i + 1);
            let mut own = Vec::new();
            while s[i] != b')' {
                if s[i] == 0 {
                    return fail("unexpected end of signature string", i);
                }
                let word = |c: &u8| *c == b'_' || c.is_ascii_alphanumeric();
                let mut end = i + s[i..].iter().take_while(|c| word(c)).count();
                let name = &text[i..end];
                let size = if s[i] == b'_' || s[i].is_ascii_alphabetic() {
                    None
                } else {
                    match frozen_size(&text[i..]) {
                        None => return fail("expect dimension name or non-zero frozen size", i),
                        size => size,
                    }
                };
                let optional = s[end] == b'?';
                end += optional as usize;
                let same =
                    |d: &CoreDim| if size.is_some() { d.size == size } else { d.name == name };
                match dims.iter().position(same) {
                    Some(k) if optional && !dims[k].optional => {
                        return fail("? cannot be used, name already seen without ?", i);
                    }
                    Some(k) if !optional && dims[k].optional => {
                        return fail("? must be used, name already seen with ?", i);
                    }
                    Some(k) => own.push(k),
                    None => {
                        own.push(dims.len());
                        dims.push(CoreDim { name: name.to_owned(), size, optional });
                    }
                }
                i = skip(end);
                match s[i] {
                    b',' => {
                        i = skip(i + 1);
                        if s[i] == b')' {
                            return fail("',' must not be followed by ')'", i);
                        }
                    }
                    b')' => {}
                    _ => return fail("expect ',' or ')'", i),
                }
            }
            operands.push(own);
            i = skip(i + 1);
            if operands.len() != nin && operands.len() != nin + nout {
                if s[i] != b',' {
                    return fail("expect ','", i);
                }
                i = skip(i + 1);
            }
        }
        if operands.len() != nin + nout {
            return fail("incomplete signature: not all arguments found", i);
        }
        Ok(CoreSignature { text: text.to_owned(), dims, operands })
    }

    /// Does no operand have core dimensions?
    pub fn is_scalar(&self) -> bool {
        self.operands.iter().all(Vec::is_empty)
    }
}

/// The number at the start of a text, if it can be the size of a dimension (`_get_size`). As for
/// `strtoll`, white space and a sign can come before it.
fn frozen_size(text: &str) -> Option<usize> {
    let text = text.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let text = text.strip_prefix('+').unwrap_or(text);
    let end = text.bytes().take_while(u8::is_ascii_digit).count();
    let (digits, rest) = text.split_at(end);
    if rest.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic()) {
        return None;
    }
    // The largest number stands for all that are too large.
    digits.parse().ok().filter(|&size| size > 0 && size < isize::MAX as usize)
}

/// The text given to [`CoreSignature::parse`] (`ufunc.signature`).
impl fmt::Display for CoreSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signatures() {
        let s = CoreSignature::parse("(n?,k),(k,m?)->(n?,m?)", 2, 1).unwrap();
        assert_eq!(s.operands, [vec![0, 1], vec![1, 2], vec![0, 2]]);
        assert_eq!(s.dims.iter().map(|d| d.optional).collect::<Vec<_>>(), [true, false, true]);
        let s = CoreSignature::parse(" ( 3 ) , (n1) -> () ", 2, 1).unwrap();
        assert_eq!((s.dims[0].size, s.operands[2].len()), (Some(3), 0));
        assert!(!s.is_scalar() && CoreSignature::parse("(),()->()", 2, 1).unwrap().is_scalar());
        for (bad, message) in [
            ("(n),(n)", "incomplete signature: not all arguments found at position 7"),
            ("(n)(n)->()", "expect ',' at position 3"),
            ("(n),(n->()", "expect ',' or ')' at position 6"),
            ("(0),()->()", "expect dimension name or non-zero frozen size at position 1"),
            (
                "(9223372036854775807),()->()",
                "expect dimension name or non-zero frozen size at position 1",
            ),
            ("(3a),()->()", "expect dimension name or non-zero frozen size at position 1"),
            ("(n),(n?)->()", "? cannot be used, name already seen without ? at position 5"),
            ("(n?),(n)->()", "? must be used, name already seen with ? at position 6"),
            ("(n),(n);()", "expect '->' at position 7"),
            ("(n,),(n)->()", "',' must not be followed by ')' at position 3"),
            ("(n", "expect ',' or ')' at position 2"),
            ("(n),(n)->()?", "expect '(' at position 11"),
            ("(n),(n)->(),()", "expect '(' at position 11"),
            ("(n),(n)->()(n)", "expect ',' at position 14"),
        ] {
            let e = CoreSignature::parse(bad, 2, 1).unwrap_err();
            assert_eq!(e.message(), format!("{message} in \"{bad}\""));
        }
    }
}
