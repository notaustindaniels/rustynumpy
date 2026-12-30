//! Finding loops without calling them: `ufunc.resolve_dtypes`,
//! `ufunc._resolve_dtypes_and_context` and `ufunc._get_strided_loop`
//! (`py_resolve_dtypes_generic` and `py_get_strided_loop` in `ufunc_object.c`).

use super::dispatch::{self, Classes};
use super::operands::{self, LoopDtypes, Operand, Operands, Selection};
use super::reduction::find_loop;
use super::{ArrayMethod, Loop, Ufunc};
use crate::dtype::{DType, DTypeClass};
use crate::error::{Error, Result};
use crate::flags::Casting;
use smallvec::{SmallVec, smallvec};

/// What is known about an operand.
#[derive(Clone, Debug)]
pub enum OperandSpec {
    /// `None`: an output for the ufunc to choose, or the first operand of a
    /// reduction.
    Open,
    DType(DType),
    /// Python's `int`, `float` or `complex`, given by one of the abstract classes.
    Scalar(DTypeClass),
}

impl OperandSpec {
    fn operand(&self) -> Operand<'static> {
        match self {
            OperandSpec::Open => Operand::Open,
            OperandSpec::DType(dtype) => Operand::Type(dtype.clone(), DTypeClass::Num(dtype.num())),
            OperandSpec::Scalar(class) => {
                Operand::Type(DType::builtin(class.default_num()), *class)
            }
        }
    }

    /// The dtype as an array.
    fn dtype(&self) -> Option<DType> {
        match self {
            OperandSpec::Open => None,
            OperandSpec::DType(dtype) => Some(dtype.clone()),
            OperandSpec::Scalar(class) => Some(DType::builtin(class.default_num())),
        }
    }
}

/// The dtypes that a call works with, and where to get the loop for them.
pub struct Resolved<'a> {
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: LoopDtypes<'a>,
}

impl<'a> Resolved<'a> {
    /// The method selected during resolution, before a strided loop is bound.
    pub fn method(&self) -> &'a ArrayMethod {
        self.method
    }

    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    /// The inner loop for aligned operands, given the strides that are the same for
    /// every call.
    ///
    /// Fails if there is no such loop. This can only happen if a signature was given
    /// for datetimes.
    pub fn bind(&self, steps: &[Option<isize>]) -> Result<Loop<'a>> {
        Loop::new(self.ufunc, self.method, &self.dtypes, steps)
    }
}

/// Finds the loop that a call or a reduction with such operands would use.
///
/// `signature` has the class of every operand for which it is fixed, or is empty.
/// For a reduction the first operand is the output, the second one the array.
pub fn resolve_dtypes<'a>(
    ufunc: &'a Ufunc,
    given: &[OperandSpec],
    signature: &[Option<DTypeClass>],
    casting: Casting,
    is_reduction: bool,
) -> Result<Resolved<'a>> {
    if is_reduction && (ufunc.nin, ufunc.nout) != (2, 1) {
        return Err(Error::value(
            "ufunc is not compatible with reduction operations.",
        ));
    }
    let nargs = ufunc.nargs();
    if given.len() != nargs {
        return Err(Error::type_(
            "resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.",
        ));
    }
    let mut classes: Classes = match signature {
        [] => smallvec![None; nargs],
        signature => signature.into(),
    };
    if classes.len() != nargs {
        return Err(Error::value(format!(
            "a type-tuple must be specified of length {nargs} for ufunc '{}'",
            ufunc.name
        )));
    }
    let is_missing = |i: usize| matches!(given[i], OperandSpec::Open) && !(is_reduction && i == 0);
    if (0..ufunc.nin).any(is_missing) {
        return Err(Error::type_(
            "All input dtypes must be provided (except the first one in reductions)",
        ));
    }

    if let ([out, array, last], true) = (given, is_reduction) {
        if classes[2].is_some() {
            return Err(Error::value(
                "Reduction signature must end with None, instead pass the first DType in the \
                 signature.",
            ));
        }
        if !matches!(last, OperandSpec::Open) {
            return Err(Error::type_(
                "Output dtype must not be passed for reductions, pass the first input instead.",
            ));
        }
        let Some(array) = array.dtype() else {
            return Err(Error::type_("the dtype of the array is missing"));
        };
        let classes = [classes[0], classes[1]];
        let name = "resolve_dtypes";
        let out = out.dtype();
        let (method, dtypes) =
            find_loop(ufunc, &array, out.as_ref(), classes, false, casting, name)?;
        return Ok(Resolved {
            ufunc,
            method,
            dtypes: LoopDtypes::Owned(dtypes.into_iter().collect()),
        });
    }
    let mut operands: Operands<'_> = given.iter().map(OperandSpec::operand).collect();
    let method = {
        let types: SmallVec<[_; 4]> = operands.iter().map(Operand::op_type).collect();
        dispatch::find_method(ufunc, &types, &mut classes, false)?
    };
    let Selection { method, dtypes, .. } =
        operands::resolve(ufunc, method, &mut operands, signature, casting)?;
    let types: SmallVec<[_; 4]> = operands.iter().map(Operand::op_type).collect();
    operands::validate_casting(ufunc, method, &types, &dtypes, casting)?;
    Ok(Resolved {
        ufunc,
        method,
        dtypes,
    })
}
