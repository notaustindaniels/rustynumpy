//! May operands be converted to the dtypes of a loop? (`PyUFunc_ValidateCasting`,
//! `PyArray_CanCastArrayTo`, `can_cast_pyscalar_scalar_to`)

use super::super::UFunc;
use super::errors::{input_casting_error, output_casting_error};
use super::result_type::number_class;
use crate::args::Casting;
use crate::dtype::{DType, can_cast_dtypes, can_cast_weak};
use crate::error::Result;

/// Can the inputs be converted to the dtypes of the loop, and its results to the
/// dtypes of the outputs that were given (`PyUFunc_ValidateCasting`)?
///
/// `operands` and `weak` are those of a [`TypeQuery`](super::super::TypeQuery), `dtypes`
/// has one entry per operand.
pub fn validate_casting(
    ufunc: &UFunc,
    casting: Casting,
    operands: &[Option<DType>],
    weak: &[bool],
    dtypes: &[DType],
) -> Result<()> {
    for (i, (op, to)) in operands.iter().zip(dtypes).enumerate().take(ufunc.nin()) {
        let Some(from) = op else { continue };
        let weak = weak.get(i).is_some_and(|&w| w);
        if !can_cast_operand(from, weak, to, casting) {
            return Err(input_casting_error(ufunc, casting, from, to, i));
        }
    }
    validate_output_casting(ufunc, casting, operands, dtypes)
}

/// The part of [`validate_casting`] about outputs (`PyUFunc_ValidateOutCasting`).
pub fn validate_output_casting(
    ufunc: &UFunc,
    casting: Casting,
    operands: &[Option<DType>],
    dtypes: &[DType],
) -> Result<()> {
    for (i, (op, from)) in operands.iter().zip(dtypes).enumerate().skip(ufunc.nin()) {
        let Some(to) = op else { continue };
        if !can_cast_dtypes(from, to, casting) {
            return Err(output_casting_error(ufunc, casting, from, to, i));
        }
    }
    Ok(())
}

/// Can an input be converted (`PyArray_CanCastArrayTo`)? A plain number goes into
/// every number dtype of its kind or a higher one.
pub(super) fn can_cast_operand(from: &DType, weak: bool, to: &DType, casting: Casting) -> bool {
    if weak {
        can_cast_weak(number_class(from), to, casting)
    } else {
        can_cast_dtypes(from, to, casting)
    }
}
