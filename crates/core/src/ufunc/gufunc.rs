//! Generalized ufuncs: core dimensions, `axes=`, `axis=`, `keepdims=`.

use rustynumpy_math::fpe::FpFlags;

use super::call::Outputs;
use super::{UFunc, UFuncOpts};
use crate::bail;
use crate::error::Result;
use crate::operand::Operand;

/// Call a ufunc with core dimensions. Returns the outputs and the floating point errors
/// of the loop.
pub(super) fn call(
    ufunc: &UFunc,
    _inputs: &[Operand],
    _opts: &UFuncOpts,
) -> Result<(Outputs, FpFlags)> {
    bail!(NotImplemented, "generalized ufunc '{}' cannot be called yet", ufunc.name())
}
