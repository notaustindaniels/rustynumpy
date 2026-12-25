//! Core dimensions of generalised ufuncs: `(n?,k),(k,m?)->(n?,m?)`.

use crate::error::Result;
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
    type Err = crate::Error;

    /// `_parse_signature`
    fn from_str(_text: &str) -> Result<CoreSignature> {
        todo!("ufunc signatures")
    }
}
