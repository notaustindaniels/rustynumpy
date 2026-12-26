//! Errors of the search for loops (`_core/_exceptions.py`) and the casting checks
//! that raise them (`PyUFunc_ValidateCasting`, `ufunc_type_resolution.c`).

use super::super::UFunc;
use crate::args::Casting;
use crate::dtype::{DType, TypeArg};
use crate::error::{Detail, Error, ErrorKind};
use crate::pytext::repr_str;

/// `repr` of the name.
fn quoted(ufunc: &UFunc) -> String {
    repr_str(&ufunc.name().chars().map(u32::from).collect::<Vec<_>>())
}

/// `repr` of a tuple of dtypes, or of its only element.
fn unpacked(dtypes: &[Option<TypeArg>]) -> String {
    let text = |t: &Option<TypeArg>| t.as_ref().map_or("None".to_owned(), |t| t.to_string());
    match dtypes {
        [one] => text(one),
        all => format!("({})", all.iter().map(text).collect::<Vec<_>>().join(", ")),
    }
}

/// `_UFuncNoLoopError`: no loop for these classes or dtypes. There is one entry
/// per operand; `None` where nothing is known.
#[cold]
pub fn no_loop_error(ufunc: &UFunc, dtypes: impl IntoIterator<Item = Option<TypeArg>>) -> Error {
    let mut dtypes: Vec<Option<TypeArg>> = dtypes.into_iter().collect();
    dtypes.resize(ufunc.nargs(), None);
    let (inputs, outputs) = dtypes.split_at(ufunc.nin());
    let message = format!(
        "ufunc {} did not contain a loop with signature matching types {} -> {}",
        quoted(ufunc),
        unpacked(inputs),
        unpacked(outputs)
    );
    let detail = Detail::UFuncTypes { ufunc: ufunc.name().to_owned(), dtypes };
    Error::with_detail(ErrorKind::UFuncNoLoop, message, detail)
}

/// `_UFuncBinaryResolutionError`: the operation makes no sense for this pair of
/// dtypes, such as the sum of two dates.
#[cold]
pub fn binary_type_error(ufunc: &UFunc, a: &DType, b: &DType) -> Error {
    let message = format!("ufunc {} cannot use operands with types {a:?} and {b:?}", quoted(ufunc));
    let detail = Detail::UFuncTypes {
        ufunc: ufunc.name().to_owned(),
        dtypes: [a, b].map(|d| Some(TypeArg::Instance(d.clone()))).into(),
    };
    Error::with_detail(ErrorKind::UFuncBinaryResolution, message, detail)
}

/// `_UFuncInputCastingError`: input `index` cannot be converted to the dtype of
/// the loop.
#[cold]
pub fn input_casting_error(
    ufunc: &UFunc,
    casting: Casting,
    from: &DType,
    to: &DType,
    index: usize,
) -> Error {
    let which = if ufunc.nin() != 1 { format!("input {index}") } else { "input".to_owned() };
    casting_error(ErrorKind::UFuncInputCasting, ufunc, casting, from, to, index, &which)
}

/// `_UFuncOutputCastingError`: the result cannot be converted to the dtype of
/// operand `index`, counted from the first input.
#[cold]
pub fn output_casting_error(
    ufunc: &UFunc,
    casting: Casting,
    from: &DType,
    to: &DType,
    index: usize,
) -> Error {
    let which = if ufunc.nout() != 1 { format!("output {index}") } else { "output".to_owned() };
    casting_error(ErrorKind::UFuncOutputCasting, ufunc, casting, from, to, index, &which)
}

fn casting_error(
    kind: ErrorKind,
    ufunc: &UFunc,
    casting: Casting,
    from: &DType,
    to: &DType,
    index: usize,
    which: &str,
) -> Error {
    let message = format!(
        "Cannot cast ufunc {} {which} from {from:?} to {to:?} with casting rule '{casting}'",
        quoted(ufunc)
    );
    let detail = Detail::UFuncCast {
        ufunc: ufunc.name().to_owned(),
        casting,
        from: from.clone(),
        to: to.clone(),
        index,
    };
    Error::with_detail(kind, message, detail)
}
