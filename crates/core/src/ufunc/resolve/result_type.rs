//! Common dtype of the inputs of a ufunc (`PyArray_ResultType`).

use super::super::TypeQuery;
use crate::dtype::{DType, DTypeClass, ResultArg, result_type};
use crate::element::c128;
use crate::error::Result;
use crate::operand::WeakScalar;

/// Class of a plain number that is given by its default dtype.
pub(super) fn number_class(dtype: &DType) -> DTypeClass {
    match dtype.num() {
        n if n.is_complex() => DTypeClass::PyComplex,
        n if n.is_float() => DTypeClass::PyFloat,
        _ => DTypeClass::PyInt,
    }
}

/// Dtype for the values of the first `nin` operands.
pub(super) fn common_dtype(query: &TypeQuery, nin: usize) -> Result<DType> {
    let arg = |(i, d): (usize, &DType)| match number_class(d) {
        _ if !query.is_weak(i) => ResultArg::Array(d.clone()),
        DTypeClass::PyComplex => ResultArg::Weak(WeakScalar::Complex(c128::new(0., 0.))),
        DTypeClass::PyFloat => ResultArg::Weak(WeakScalar::Float(0.)),
        _ => ResultArg::Weak(WeakScalar::Int(0.into())),
    };
    let inputs = query.operands.iter().take(nin).enumerate();
    result_type(inputs.filter_map(|(i, d)| Some(arg((i, d.as_ref()?)))))
}
