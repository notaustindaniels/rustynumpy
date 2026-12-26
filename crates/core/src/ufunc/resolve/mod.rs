//! Which dtypes a loop runs on: the resolvers of [`LoopDef`](super::LoopDef)s
//! (`legacy_array_method.c`) and the old style type resolution
//! (`ufunc_type_resolution.c`).
//!
//! A ufunc of the table has a [`TypeResolver`](super::TypeResolver), one of the functions
//! below. It is asked twice: for the classes of the loop, if neither an exact match nor a
//! promoter gave them, and for the dtypes of loops with datetimes and structures, by
//! way of [`by_type_resolver`].

mod casting;
mod errors;
mod result_type;
mod search;

use smallvec::{SmallVec, smallvec};

use super::{ResolveArgs, Resolved, TypeQuery, UFunc};
use crate::args::Casting;
use crate::bail;
use crate::dtype::{DType, DTypeClass, TypeArg, TypeNum, promote_types};
use crate::error::Result;

pub use casting::{validate_casting, validate_output_casting};
pub use errors::{binary_type_error, input_casting_error, no_loop_error, output_casting_error};
pub use search::StructLoop;

use result_type::common_dtype;
use search::specified;

/// One dtype per operand, inputs first.
type Dtypes = SmallVec<[DType; 4]>;

/// [`ResolveFn`](super::ResolveFn) for classes without parameters: every operand gets the
/// native dtype of its class (`simple_legacy_resolve_descriptors`). Metadata of the
/// operands is kept, that of the first one also for outputs of the same class.
pub fn fixed(args: &ResolveArgs) -> Result<Resolved> {
    let types = &args.def.types[..];
    let given = |i: usize| args.given.get(i).and_then(Option::as_ref);
    // `a += b` and reductions: the first input is the output and has its dtype.
    if let (&[a, b, out], Some(dtype), (2, 1)) =
        (types, given(2), (args.ufunc.nin, args.ufunc.nout))
        && a == out
    {
        let dtype = dtype.canonical()?;
        let second = match given(1) {
            Some(d) if b != out => d.canonical()?,
            None if b != out => b.default_dtype(),
            _ => dtype.clone(),
        };
        return Ok(Resolved::new([dtype.clone(), second, dtype]));
    }
    let mut dtypes = Dtypes::new();
    for (i, class) in types.iter().enumerate() {
        dtypes.push(match given(i) {
            Some(dtype) => dtype.canonical()?,
            None if i > 0 && *class == types[0] => dtypes[0].clone(),
            None => class.default_dtype(),
        });
    }
    Ok(Resolved::new(dtypes))
}

/// [`ResolveFn`](super::ResolveFn) that asks the type resolver of the ufunc: for old style
/// loops with datetimes or structures (`wrapped_legacy_resolve_descriptors`). The
/// resolver has checked `casting` already.
pub fn by_type_resolver(args: &ResolveArgs) -> Result<Resolved> {
    let query = TypeQuery {
        casting: args.casting,
        operands: args.original,
        weak: args.weak,
        signature: &[],
    };
    let dtypes = (args.ufunc.resolver)(args.ufunc, &query)?;
    Ok(Resolved { by_type_resolver: true, ..Resolved::new(dtypes) })
}

/// The dtype of input `i`.
fn input<'a>(ufunc: &UFunc, query: &TypeQuery<'a>, i: usize) -> Result<&'a DType> {
    match query.operands.get(i) {
        Some(Some(dtype)) => Ok(dtype),
        _ => bail!(Runtime, "ufunc {} needs the dtype of input {i}", ufunc.name),
    }
}

/// The two inputs, which must not be anything the old rules leave alone.
fn inputs<'a>(ufunc: &UFunc, query: &TypeQuery<'a>) -> Result<(&'a DType, &'a DType)> {
    Ok((input(ufunc, query, 0)?, input(ufunc, query, 1)?))
}

/// Does the search through the rows have to decide: objects and classes that the
/// promotion of builtin dtypes does not know?
fn needs_search(d: &DType) -> bool {
    d.num() == TypeNum::Object || matches!(d.class(), DTypeClass::User(_)) || !d.num().is_legacy()
}

fn is_integer_or_bool(n: TypeNum) -> bool {
    n.is_integer() || n.is_bool()
}

/// Return `dtypes` if the operands can be converted to them.
fn validated(ufunc: &UFunc, query: &TypeQuery, dtypes: Dtypes) -> Result<Dtypes> {
    validate_casting(ufunc, query.casting, query.operands, query.weak, &dtypes)?;
    Ok(dtypes)
}

/// `timedelta64` with the unit of a datetime dtype.
fn timedelta_like(d: &DType) -> DType {
    DType::timedelta(d.datetime_meta())
}

/// The first row all inputs can be converted to safely
/// (`PyUFunc_DefaultTypeResolver`), or the first one with the classes asked for.
pub fn default(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    search::default(ufunc, query)
}

/// Everything is an object (`object_ufunc_type_resolver`): functions made by `frompyfunc`.
pub fn object(ufunc: &UFunc, _: &TypeQuery) -> Result<Dtypes> {
    Ok(smallvec![DType::OBJECT; ufunc.nargs()])
}

/// Comparisons and `logical_*`: the common dtype of the inputs, except that signed and
/// unsigned integers are compared without going through floats
/// (`PyUFunc_SimpleBinaryComparisonTypeResolver`).
pub fn simple_binary_comparison(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    if (ufunc.nin, ufunc.nout) != (2, 1) {
        bail!(
            Runtime,
            "ufunc {} is configured to use binary comparison type resolution but has the wrong \
             number of inputs or outputs",
            ufunc.name
        );
    }
    let (a, b) = inputs(ufunc, query)?;
    if needs_search(a) || needs_search(b) || specified(ufunc, query)?.is_some() {
        return default(ufunc, query);
    }
    let (n, m) = (a.num(), b.num());
    if n.is_datetime() && m.is_datetime() && n != m {
        // Not left to the casts: `==` relies on this error to answer False.
        return Err(binary_type_error(ufunc, a, b));
    }
    let (first, second) = if n.is_flexible() || m.is_flexible() {
        // There is no loop for these.
        (a.clone(), b.clone())
    } else {
        let common = common_dtype(query, 2)?;
        if n.is_integer() && m.is_integer() && !common.num().is_integer() {
            let (signed, unsigned) = (DType::LONGLONG, DType::ULONGLONG);
            if n.is_signed() { (signed, unsigned) } else { (unsigned, signed) }
        } else {
            (common.clone(), common)
        }
    };
    validated(ufunc, query, smallvec![first, second, DType::BOOL])
}

/// All operands have the common dtype of the inputs
/// (`PyUFunc_SimpleUniformOperationTypeResolver`).
pub fn simple_uniform_operation(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    if ufunc.nin < 1 {
        bail!(
            Runtime,
            "ufunc {} is configured to use uniform operation type resolution but has no inputs",
            ufunc.name
        );
    }
    let first = input(ufunc, query, 0)?;
    let mut has_flexible = false;
    for i in 0..ufunc.nin {
        let d = input(ufunc, query, i)?;
        if needs_search(d) {
            return default(ufunc, query);
        }
        has_flexible |= d.num().is_flexible();
    }
    let dtype = match specified(ufunc, query)? {
        None if ufunc.nin == 1 => first.canonical()?,
        None if has_flexible => {
            let types = query.operands.iter().take(ufunc.nin);
            return Err(no_loop_error(ufunc, types.map(|d| d.clone().map(TypeArg::Instance))));
        }
        None => common_dtype(query, ufunc.nin)?,
        Some(signature) => {
            // If all classes asked for are the same and those of the outputs are given,
            // it is clear what is meant: `nextafter(1., inf, dtype=float32)`.
            let (inputs, outputs) = signature.split_at(ufunc.nin);
            let mut classes =
                outputs.iter().copied().chain(inputs.iter().copied().filter(Option::is_some));
            match classes.next().flatten() {
                Some(class) if classes.all(|c| c == Some(class)) => {
                    // Keep the metadata of the operand.
                    if class == first.class() { first.canonical()? } else { class.default_dtype() }
                }
                _ => return default(ufunc, query),
            }
        }
    };
    validated(ufunc, query, smallvec![dtype; ufunc.nargs()])
}

/// `negative`: not for `bool` (`PyUFunc_NegativeTypeResolver`).
pub fn negative(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let dtypes = simple_uniform_operation(ufunc, query)?;
    if dtypes[0].num().is_bool() {
        bail!(
            Type,
            "The numpy boolean negative, the `-` operator, is not supported, use the `~` \
             operator or the logical_not function instead."
        );
    }
    Ok(dtypes)
}

/// `sign`, which is a float for timedeltas (`PyUFunc_SignTypeResolver`).
pub fn sign(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let d = input(ufunc, query, 0)?;
    if d.num() == TypeNum::TimeDelta {
        return Ok(smallvec![d.canonical()?, DType::F64]);
    }
    simple_uniform_operation(ufunc, query)
}

/// `ones_like` as a ufunc: accepts any conversion (`PyUFunc_OnesLikeTypeResolver`).
pub fn ones_like(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    simple_uniform_operation(ufunc, &TypeQuery { casting: Casting::Unsafe, ..*query })
}

/// `absolute`, which is real for complex numbers (`PyUFunc_AbsoluteTypeResolver`).
pub fn absolute(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    if input(ufunc, query, 0)?.num().is_complex() {
        return default(ufunc, query);
    }
    simple_uniform_operation(ufunc, query)
}

/// `isnat` (`PyUFunc_IsNaTTypeResolver`).
pub fn is_nat(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let d = input(ufunc, query, 0)?;
    if !d.num().is_datetime() {
        bail!(Type, "ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.");
    }
    Ok(smallvec![d.canonical()?, DType::BOOL])
}

/// `isfinite`, `isinf`, `isnan`: datetimes keep their unit (`PyUFunc_IsFiniteTypeResolver`).
pub fn is_finite(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let d = input(ufunc, query, 0)?;
    if !d.num().is_datetime() {
        return default(ufunc, query);
    }
    Ok(smallvec![d.canonical()?, DType::BOOL])
}

/// `add` (`PyUFunc_AdditionTypeResolver`). Integers count in the unit of the other
/// operand:
///
/// * `m8[a] + m8[b]` and `M8[a] + m8[b]`: common unit
/// * `m8[a] + int`, `M8[a] + int` and the reverse: `[a]`
/// * strings: only the class matters, their loops find out the length
pub fn addition(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    use TypeNum::{DateTime, String, TimeDelta, Unicode};
    let (a, b) = inputs(ufunc, query)?;
    let (n, m) = (a.num(), b.num());
    let is_string = |n| matches!(n, String | Unicode);
    if !n.is_datetime() && !m.is_datetime() && !(is_string(n) && is_string(m)) {
        return simple_uniform_operation(ufunc, query);
    }
    let dtypes: Dtypes = match (n, m) {
        (String, String) | (Unicode, Unicode) => smallvec![DType::builtin(n); 3],
        (TimeDelta, TimeDelta) => smallvec![promote_types(a, b)?; 3],
        (TimeDelta, DateTime) => {
            let date = promote_types(a, b)?;
            smallvec![timedelta_like(&date), date.clone(), date]
        }
        (DateTime, TimeDelta) => {
            let date = promote_types(a, b)?;
            smallvec![date.clone(), timedelta_like(&date), date]
        }
        (TimeDelta, m) if is_integer_or_bool(m) => smallvec![a.canonical()?; 3],
        (n, TimeDelta) if is_integer_or_bool(n) => smallvec![b.canonical()?; 3],
        (DateTime, m) if is_integer_or_bool(m) => {
            smallvec![a.canonical()?, timedelta_like(a), a.canonical()?]
        }
        (n, DateTime) if is_integer_or_bool(n) => {
            smallvec![timedelta_like(b), b.canonical()?, b.canonical()?]
        }
        _ => return Err(binary_type_error(ufunc, a, b)),
    };
    validated(ufunc, query, dtypes)
}

/// `subtract` (`PyUFunc_SubtractionTypeResolver`): not for `bool`; datetimes as in
/// [`addition`], and `M8[a] - M8[b]` is a timedelta in the common unit.
pub fn subtraction(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    use TypeNum::{DateTime, TimeDelta};
    let (a, b) = inputs(ufunc, query)?;
    let (n, m) = (a.num(), b.num());
    if !n.is_datetime() && !m.is_datetime() {
        let dtypes = simple_uniform_operation(ufunc, query)?;
        if dtypes[0].num().is_bool() {
            bail!(
                Type,
                "numpy boolean subtract, the `-` operator, is not supported, use the \
                 bitwise_xor, the `^` operator, or the logical_xor function instead."
            );
        }
        return Ok(dtypes);
    }
    let dtypes: Dtypes = match (n, m) {
        (TimeDelta, TimeDelta) => smallvec![promote_types(a, b)?; 3],
        (TimeDelta, m) if is_integer_or_bool(m) => smallvec![a.canonical()?; 3],
        (n, TimeDelta) if is_integer_or_bool(n) => smallvec![b.canonical()?; 3],
        (DateTime, TimeDelta) => {
            let date = promote_types(a, b)?;
            smallvec![date.clone(), timedelta_like(&date), date]
        }
        (DateTime, m) if is_integer_or_bool(m) => {
            smallvec![a.canonical()?, timedelta_like(a), a.canonical()?]
        }
        (DateTime, DateTime) => {
            let date = promote_types(a, b)?;
            smallvec![date.clone(), date.clone(), timedelta_like(&date)]
        }
        _ => return Err(binary_type_error(ufunc, a, b)),
    };
    validated(ufunc, query, dtypes)
}

/// `multiply` (`PyUFunc_MultiplicationTypeResolver`): a timedelta times an integer or a
/// float keeps its unit; a string times an integer repeats it.
pub fn multiplication(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    use TypeNum::{String, TimeDelta, Unicode};
    let (a, b) = inputs(ufunc, query)?;
    let (n, m) = (a.num(), b.num());
    let is_string = |n| matches!(n, String | Unicode);
    let repeats = is_string(n) && m.is_integer() || n.is_integer() && is_string(m);
    if !n.is_datetime() && !m.is_datetime() && !repeats {
        return simple_uniform_operation(ufunc, query);
    }
    // `int64` for everything exact, `float64` for floats.
    let factor = |n: TypeNum| {
        if is_integer_or_bool(n) {
            Some(DType::LONGLONG)
        } else {
            n.is_float().then_some(DType::F64)
        }
    };
    // A string times a datetime comes here, too, and fails in the check of the casts.
    let dtypes: Dtypes = if is_string(n) {
        smallvec![a.canonical()?, DType::I64, a.canonical()?]
    } else if is_string(m) {
        smallvec![DType::I64, b.canonical()?, b.canonical()?]
    } else {
        match (n, m, factor(n), factor(m)) {
            (TimeDelta, _, _, Some(factor)) => smallvec![a.canonical()?, factor, a.canonical()?],
            (_, TimeDelta, Some(factor), _) => smallvec![factor, b.canonical()?, b.canonical()?],
            _ => return Err(binary_type_error(ufunc, a, b)),
        }
    };
    validated(ufunc, query, dtypes)
}

/// `floor_divide` and, for datetimes, `divide` (`PyUFunc_DivisionTypeResolver`): a
/// timedelta by a number is a timedelta, by a timedelta a number.
pub fn division(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    use TypeNum::{Object, TimeDelta};
    let (a, b) = inputs(ufunc, query)?;
    let (n, m) = (a.num(), b.num());
    if !n.is_datetime() && !m.is_datetime() || n == Object || m == Object {
        return default(ufunc, query);
    }
    let dtypes: Dtypes = match (n, m) {
        (TimeDelta, TimeDelta) => {
            let common = promote_types(a, b)?;
            let floor = ufunc.name == "floor_divide";
            let quotient = if floor { DType::LONGLONG } else { DType::F64 };
            smallvec![common.clone(), common, quotient]
        }
        (TimeDelta, m) if m.is_integer() => {
            smallvec![a.canonical()?, DType::LONGLONG, a.canonical()?]
        }
        (TimeDelta, m) if m.is_float() => smallvec![a.canonical()?, DType::F64, a.canonical()?],
        _ => return Err(binary_type_error(ufunc, a, b)),
    };
    validated(ufunc, query, dtypes)
}

/// `divide`: integers of any size give `float64` (`PyUFunc_TrueDivisionTypeResolver`).
pub fn true_division(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let (a, b) = inputs(ufunc, query)?;
    let exact = is_integer_or_bool(a.num()) && is_integer_or_bool(b.num());
    if exact && specified(ufunc, query)?.is_none() {
        let signature = [Some(TypeNum::Double.into()); 3];
        return default(ufunc, &TypeQuery { signature: &signature, ..*query });
    }
    division(ufunc, query)
}

/// `remainder`: of timedeltas in their common unit (`PyUFunc_RemainderTypeResolver`).
pub fn remainder(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let (a, b) = inputs(ufunc, query)?;
    if !a.num().is_datetime() && !b.num().is_datetime() {
        return default(ufunc, query);
    }
    if (a.num(), b.num()) != (TypeNum::TimeDelta, TypeNum::TimeDelta) {
        return Err(binary_type_error(ufunc, a, b));
    }
    validated(ufunc, query, smallvec![promote_types(a, b)?; 3])
}

/// `divmod`: of timedeltas an integer and a timedelta (`PyUFunc_DivmodTypeResolver`).
pub fn divmod(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let (a, b) = inputs(ufunc, query)?;
    if !a.num().is_datetime() && !b.num().is_datetime() {
        return default(ufunc, query);
    }
    if (a.num(), b.num()) != (TypeNum::TimeDelta, TypeNum::TimeDelta) {
        return Err(binary_type_error(ufunc, a, b));
    }
    let common = promote_types(a, b)?;
    validated(ufunc, query, smallvec![common.clone(), common.clone(), DType::LONGLONG, common])
}
