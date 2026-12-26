//! Comparisons, `minimum`, `maximum` and questions about single strings for `StringDType`
//! (`stringdtype_ufuncs.cpp`).

use std::cmp::Ordering;

use smallvec::SmallVec;

use super::{
    Element, Late, Missing, Text, UFunc, buffer, each, get, inputs, method, pattern,
    resolve_common, string_loop,
};
use crate::dtype::{DTypeClass, TypeNum};
use crate::element::Element as _;
use crate::error::Result;
use crate::ufunc::{Classes, LoopCtx, LoopData, LoopFlags, UFuncBuilder};
use crate::{bail, err};

pub(super) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    use TypeNum::*;
    match ufunc {
        "equal" => comparison(b, EQUAL),
        "not_equal" => comparison(b, NOT_EQUAL),
        "less" => comparison(b, LESS),
        "less_equal" => comparison(b, EQUAL | LESS),
        "greater" => comparison(b, GREATER),
        "greater_equal" => comparison(b, EQUAL | GREATER),
        "minimum" => {
            let def = method([VString; 3], extremum::<false>, resolve_common);
            b.method(def.flags(LoopFlags::LATE_ERRORS));
        }
        "maximum" => {
            let def = method([VString; 3], extremum::<true>, resolve_common);
            b.method(def.flags(LoopFlags::LATE_ERRORS));
        }
        "isnan" => {
            b.method(method([VString, Bool], is_missing, resolve_common));
        }
        "str_len" => {
            let def = method([VString, Long], length, resolve_common);
            b.method(def.flags(LoopFlags::LATE_ERRORS));
        }
        _ => {
            if let Some(i) = QUESTIONS.iter().position(|(name, _)| *name == ufunc) {
                let def = method([VString, Bool], question, resolve_common);
                b.method(def.data(LoopData::Int(i as i64)));
            }
        }
    }
}

// Outcomes for which a comparison is true.
const EQUAL: i64 = 1;
const LESS: i64 = 2;
const GREATER: i64 = 4;
const NOT_EQUAL: i64 = LESS | GREATER;

fn comparison(b: &mut UFuncBuilder, wanted: i64) {
    use TypeNum::*;
    let func = match wanted {
        EQUAL => compare::<EQUAL>,
        NOT_EQUAL => compare::<NOT_EQUAL>,
        LESS => compare::<LESS>,
        GREATER => compare::<GREATER>,
        _ if wanted == EQUAL | LESS => compare::<{ EQUAL | LESS }>,
        _ => compare::<{ EQUAL | GREATER }>,
    };
    b.method(method([VString, VString, Bool], func, resolve_common));
    b.promoter(pattern("TU?"), string_loop);
    b.promoter(pattern("UT?"), string_loop);
    b.promoter(pattern("TO?"), objects_to_bool);
    b.promoter(pattern("OT?"), objects_to_bool);
}

/// `string_object_bool_output_promoter`
fn objects_to_bool(
    ufunc: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let nin = ufunc.nin();
    let inputs = signature[..nin].iter().map(|c| c.or(Some(TypeNum::Object.into())));
    let outputs = operands[nin..].iter().map(|c| c.or(Some(TypeNum::Bool.into())));
    Ok(Some(inputs.chain(outputs).collect::<SmallVec<_>>()))
}

/// `string_comparison_strided_loop`
unsafe fn compare<const WANTED: i64>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let result = match (get(a), get(b)) {
                (Some(a), Some(b)) => is_wanted::<WANTED>(a, b),
                _ if missing.is_nan() => false,
                (a, b) => match (missing.text(a), missing.text(b)) {
                    (Some(a), Some(b)) => is_wanted::<WANTED>(a, b),
                    // Missing values are equal to each other, and to empty strings.
                    _ if matches!(WANTED, EQUAL | NOT_EQUAL) => {
                        is_wanted::<WANTED>(a.unwrap_or(""), b.unwrap_or(""))
                    }
                    _ => bail!(
                        Value,
                        "'{}' not supported for null values that are not nan-like or strings.",
                        ctx.ufunc.name()
                    ),
                },
            };
            bool::write(out, result);
            Ok(())
        })
    }
}

#[inline(always)]
fn is_wanted<const WANTED: i64>(a: &str, b: &str) -> bool {
    if WANTED == EQUAL {
        return a == b;
    }
    if WANTED == NOT_EQUAL {
        return a != b;
    }
    let outcome = match a.cmp(b) {
        Ordering::Equal => EQUAL,
        Ordering::Less => LESS,
        Ordering::Greater => GREATER,
    };
    WANTED & outcome != 0
}

/// `minimum_maximum_strided_loop`: the second one of two equal strings for the minimum, the
/// first one for the maximum.
unsafe fn extremum<const MAX: bool>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    let mut late = Late::default();
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let (first, second) = (get(a), get(b));
            // As `_compare` of `dtype.c` does it for `StringDType`.
            let order = match (missing.text(first), missing.text(second)) {
                (Some(x), Some(y)) => x.cmp(y),
                (x, _) if missing.is_nan() => {
                    if x.is_none() {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
                _ => {
                    late.set(err!(Value, "Cannot compare null that is not a nan-like value"));
                    Ordering::Equal
                }
            };
            if order.is_eq() && (a == out || b == out) {
                return Ok(());
            }
            let (source, chosen) = if order.is_lt() != MAX { (a, first) } else { (b, second) };
            if source != out {
                Element::new(chosen).store(out);
            }
            Ok(())
        })?;
    }
    late.finish()
}

/// `string_isnan_strided_loop`
unsafe fn is_missing(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let is_nan = Missing::of(inputs(ctx)).is_nan();
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[a, out]| {
            bool::write(out, is_nan && get(a).is_none());
            Ok(())
        })
    }
}

/// `string_strlen_strided_loop`
unsafe fn length(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    let mut late = Late::default();
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[a, out]| {
            match missing.text_only(get(a)) {
                Some(text) => i64::write(out, buffer(text).num_codepoints() as i64),
                None => late.set(err!(Value, "The length of a null string is undefined")),
            }
            Ok(())
        })?;
    }
    late.finish()
}

type Question = fn(&Text<'_>) -> bool;

static QUESTIONS: [(&str, Question); 9] = [
    ("isalpha", |text| text.is_alpha()),
    ("isdecimal", |text| text.is_decimal()),
    ("isdigit", |text| text.is_digit()),
    ("isnumeric", |text| text.is_numeric()),
    ("isspace", |text| text.is_space()),
    ("isalnum", |text| text.is_alnum()),
    ("istitle", |text| text.is_title()),
    ("isupper", |text| text.is_upper()),
    ("islower", |text| text.is_lower()),
];

/// `string_bool_output_unary_strided_loop`
unsafe fn question(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let LoopData::Int(index) = *ctx.static_data else { unreachable!("set in `register`") };
    let (name, holds) = QUESTIONS[index as usize];
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller.
    unsafe {
        each(args, dims, steps, |[a, out]| {
            let result = match missing.text_only(get(a)) {
                Some(text) => holds(&buffer(text)),
                None if missing.is_nan() => false,
                None => bail!(
                    Value,
                    "Cannot use the {name} function with a null that is not a nan-like value"
                ),
            };
            bool::write(out, result);
            Ok(())
        })
    }
}
