//! Questions about array types (`lib/_type_check_impl.py`).

use super::python_repr;
use crate::bail;
use crate::dtype::{DType, ResultArg, TypeNum, result_type};
use crate::error::Result;
use crate::operand::Operand;
use crate::warnings::{Category, warn};

/// Floating point or complex type for calculations with all `arrays` (`np.common_type`).
///
/// Integers count as `double`; without arguments it is `half`. Everything that is not a
/// number, and also `bool`, is a `TypeError`. Numbers without a dtype count with their
/// default dtype.
pub fn common_type<A: Into<ResultArg>>(arrays: impl IntoIterator<Item = A>) -> Result<DType> {
    const REAL: [TypeNum; 4] =
        [TypeNum::Half, TypeNum::Float, TypeNum::Double, TypeNum::LongDouble];
    const COMPLEX: [TypeNum; 4] =
        [TypeNum::CFloat, TypeNum::CFloat, TypeNum::CDouble, TypeNum::CLongDouble];
    let (mut precision, mut is_complex) = (0, false);
    for a in arrays {
        let dtype = result_type([a])?;
        let num = dtype.num();
        is_complex |= num.is_complex();
        let level = match REAL.iter().position(|&real| real == num.real_part()) {
            Some(level) => level,
            None if num.is_integer() || num == TypeNum::TimeDelta => 2,
            None => bail!(Type, "can't get common type for non-numeric array"),
        };
        precision = precision.max(level);
    }
    Ok(DType::builtin(if is_complex { COMPLEX } else { REAL }[precision]))
}

/// [`mintypecode_with`] for the types `GDFgdf` and the default `d`.
pub fn mintypecode(typechars: &[&str]) -> Result<String> {
    mintypecode_with(typechars, "GDFgdf", "d")
}

/// Character of the smallest type to which the given ones can be cast safely
/// (`np.mintypecode`), of those that occur in `typeset`. Gives `default` if none of them do.
///
/// For arrays pass `dtype.char()`. As in NumPy a longer text counts as one type character,
/// and a character of `typeset` that is not a number type is a `ValueError`.
pub fn mintypecode_with(typechars: &[&str], typeset: &str, default: &str) -> Result<String> {
    const BY_SIZE: &str = "GDFgdfQqLlIiHhBb?";
    let mut smallest: Option<(usize, &str)> = None;
    let mut complex_and_double = [false; 2];
    let mut unknown = false;
    for &char in typechars {
        // The type of an empty string is `U`.
        let char = if char.is_empty() { "U" } else { char };
        if !typeset.contains(char) {
            continue;
        }
        complex_and_double[0] |= char == "F";
        complex_and_double[1] |= char == "d";
        let rank = BY_SIZE.find(char).unwrap_or(usize::MAX);
        unknown |= rank == usize::MAX;
        if smallest.is_none_or(|(best, _)| rank < best) {
            smallest = Some((rank, char));
        }
    }
    match smallest {
        None => Ok(default.to_owned()),
        // Together they need more than either.
        Some(_) if complex_and_double == [true, true] => Ok("D".to_owned()),
        Some(_) if unknown => bail!(Value, "substring not found"),
        Some((_, char)) => Ok(char.to_owned()),
    }
}

/// Description of a type character (`np.typename`), for example `short` for `h`. Unknown
/// ones are a `KeyError`. NumPy deprecated this function: it issues a `DeprecationWarning`.
pub fn typename(char: &str) -> Result<&'static str> {
    warn(Category::Deprecation, "numpy.typename is deprecated. Use numpy.dtype.name instead.")?;
    Ok(match char {
        "S1" => "character",
        "?" => "bool",
        "b" => "signed char",
        "B" => "unsigned char",
        "h" => "short",
        "H" => "unsigned short",
        "i" => "integer",
        "I" => "unsigned integer",
        "l" => "long integer",
        "L" => "unsigned long integer",
        "q" => "long long integer",
        "Q" => "unsigned long long integer",
        "f" => "single precision",
        "d" => "double precision",
        "g" => "long precision",
        "F" => "complex single precision",
        "D" => "complex double precision",
        "G" => "complex long double precision",
        "S" => "string",
        "U" => "unicode",
        "V" => "void",
        "O" => "object",
        _ => bail!(Key, "{}", python_repr(char)),
    })
}

/// Is the type of the array or number complex (`np.iscomplexobj`)? The values do not matter.
pub fn iscomplexobj(x: impl Into<Operand>) -> bool {
    match x.into() {
        Operand::Array(a) => a.dtype().num().is_complex(),
        Operand::Weak(number) => number.discovered_dtype().num().is_complex(),
    }
}

/// Is the type of the array or number not complex (`np.isrealobj`)? True for strings and
/// objects, too.
pub fn isrealobj(x: impl Into<Operand>) -> bool {
    !iscomplexobj(x)
}
