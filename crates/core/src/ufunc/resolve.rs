//! Which dtypes a loop runs on: the resolvers of [`LoopDef`](super::LoopDef)s
//! and the old style type resolution (`ufunc_type_resolution.c`).

use smallvec::SmallVec;

use super::{ResolveArgs, Resolved, TypeQuery, UFunc};
use crate::dtype::DType;
use crate::error::Result;

/// [`ResolveFn`](super::ResolveFn) for dtypes without parameters: every operand
/// gets the native dtype of its class, whatever was given.
pub fn fixed(args: &ResolveArgs) -> Result<Resolved> {
    Ok(Resolved::new(args.def.types.iter().map(|c| c.default_dtype())))
}

macro_rules! type_resolvers {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(ufunc: &UFunc, query: &TypeQuery) -> Result<SmallVec<[DType; 4]>> {
            let _ = query;
            crate::bail!(NotImplemented, "type resolution of '{}' is not implemented yet", ufunc.name)
        }
    )*};
}
type_resolvers! {
    /// First row that all inputs can be cast to safely
    /// (`PyUFunc_DefaultTypeResolver`).
    default;
    /// Comparisons, `logical_*`.
    simple_binary_comparison;
    /// All operands have the promoted dtype of the inputs.
    simple_uniform_operation;
    /// `sign`
    sign;
    absolute;
    negative;
    ones_like;
    is_nat;
    is_finite;
    addition;
    subtraction;
    multiplication;
    /// `floor_divide`
    division;
    true_division;
    remainder;
    divmod;
}
