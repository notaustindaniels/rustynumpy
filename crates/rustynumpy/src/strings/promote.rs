//! Which loops the string ufuncs use for operands of other dtypes than the loops
//! have: the promoters of `umath/string_ufuncs.cpp` and
//! `umath/stringdtype_ufuncs.cpp`.

use crate::dtype::{DTypeClass, TypeNum};
use crate::error::Result;
use crate::ufunc::{ClassPattern, PromoterFn, Ufunc};
use smallvec::SmallVec;

const UNICODE: DTypeClass = DTypeClass::Num(TypeNum::Unicode);
const VSTRING: DTypeClass = DTypeClass::Num(TypeNum::VString);
const OBJECT: DTypeClass = DTypeClass::Num(TypeNum::Object);
const BOOL: DTypeClass = DTypeClass::Num(TypeNum::Bool);
const INT64: DTypeClass = DTypeClass::Num(TypeNum::INT64);
const UINT64: DTypeClass = DTypeClass::Num(TypeNum::UINT64);
const INTP: DTypeClass = DTypeClass::Num(TypeNum::INTP);

type Classes = [Option<DTypeClass>];
type Promoted = Result<Option<SmallVec<[DTypeClass; 4]>>>;

/// One operand of the loop to use.
#[derive(Clone, Copy)]
enum To {
    /// The class of an operand of the call.
    Same(usize),
    Class(DTypeClass),
}
use To::{Class, Same};

/// The classes that `to` describes. There are none if they depend on an operand
/// that is missing. (NumPy does not check this and crashes for `_zfill.reduce`.)
fn promoted(classes: &Classes, to: &[To]) -> Promoted {
    let class = |to: &To| match *to {
        Same(i) => classes[i],
        Class(class) => Some(class),
    };
    Ok(to.iter().map(class).collect())
}

/// Adds the promoters for `S` and `U`. They leave strings alone, and make
/// integers of the numbers.
pub(super) fn register_fixed(ufunc: &mut Ufunc) {
    let promoter: PromoterFn = match &*ufunc.name {
        "find" | "rfind" | "index" | "rindex" | "count" => |_, classes, _| {
            let int = Class(INT64);
            promoted(classes, &[Same(0), Same(1), int, int, Class(INTP)])
        },
        "startswith" | "endswith" => |_, classes, _| {
            let int = Class(INT64);
            promoted(classes, &[Same(0), Same(1), int, int, Class(BOOL)])
        },
        "_replace" => {
            |_, classes, _| promoted(classes, &[Same(0), Same(1), Same(2), Class(INT64), Same(0)])
        }
        "_expandtabs_length" => {
            |_, classes, _| promoted(classes, &[Same(0), Class(INT64), Class(INTP)])
        }
        "_expandtabs" | "_zfill" => {
            |_, classes, _| promoted(classes, &[Same(0), Class(INT64), Same(0)])
        }
        "_center" | "_ljust" | "_rjust" => {
            |_, classes, _| promoted(classes, &[Same(0), Class(INT64), Same(0), Same(0)])
        }
        "_partition_index" | "_rpartition_index" => |_, classes, _| {
            promoted(
                classes,
                &[Same(0), Same(1), Class(INT64), Same(0), Same(0), Same(0)],
            )
        },
        "_slice" => slice,
        _ => return,
    };
    let pattern = vec![ClassPattern::Any; ufunc.nargs()];
    ufunc.add_promoter(&pattern, promoter);
}

fn slice(_: &Ufunc, classes: &Classes, _: &Classes) -> Promoted {
    let int = Class(INTP);
    promoted(classes, &[Same(0), int, int, int, Same(0)])
}

/// Adds the promoters to the loops for `StringDType`, which other strings are cast
/// to.
pub(super) fn register_variable(ufunc: &mut Ufunc) {
    const T: ClassPattern = ClassPattern::Class(VSTRING);
    const U: ClassPattern = ClassPattern::Class(UNICODE);
    const O: ClassPattern = ClassPattern::Class(OBJECT);
    const BOOL_: ClassPattern = ClassPattern::Class(BOOL);
    const INT: ClassPattern = ClassPattern::AnyInteger;

    let name = ufunc.name.clone();
    let mut add = |patterns: &[&[ClassPattern]], promoter: PromoterFn| {
        for pattern in patterns {
            ufunc.add_promoter(pattern, promoter);
        }
    };
    match &*name {
        "equal" | "not_equal" | "less" | "less_equal" | "greater_equal" | "greater" => {
            add(
                &[&[T, U, BOOL_], &[U, T, BOOL_]],
                |ufunc, classes, signature| inputs_to(ufunc, classes, signature, VSTRING),
            );
            add(
                &[&[T, O, BOOL_], &[O, T, BOOL_]],
                |ufunc, classes, signature| inputs_to(ufunc, classes, signature, OBJECT),
            );
        }
        "add" => add(&[&[T, U, T], &[U, T, T], &[U, U, T]], all_strings),
        "_lstrip_chars" | "_rstrip_chars" | "_strip_chars" => {
            add(&[&[T, U, T], &[U, T, T]], all_strings);
        }
        "multiply" => add(&[&[T, INT, T], &[INT, T, T]], integers_to_int64),
        "_expandtabs" | "_zfill" => add(&[&[T, INT, T]], integers_to_int64),
        "find" | "rfind" | "index" | "rindex" | "count" => {
            add(
                &[&[T, U, INT, INT, INT], &[U, T, INT, INT, INT]],
                |_, classes, _| {
                    let (text, int) = (Class(VSTRING), Class(INT64));
                    promoted(classes, &[text, text, int, int, Class(INTP)])
                },
            );
        }
        "startswith" | "endswith" => {
            add(
                &[&[T, U, INT, INT, BOOL_], &[U, T, INT, INT, BOOL_]],
                |_, classes, _| {
                    let (text, int) = (Class(VSTRING), Class(INT64));
                    promoted(classes, &[text, text, int, int, Class(BOOL)])
                },
            );
        }
        "_replace" => {
            let patterns: [&[ClassPattern]; 6] = [
                &[T, U, U, INT, T],
                &[U, T, U, INT, T],
                &[U, U, T, INT, T],
                &[T, T, U, INT, T],
                &[T, U, T, INT, T],
                &[U, T, T, INT, T],
            ];
            add(&patterns, |_, classes, _| {
                let text = Class(VSTRING);
                promoted(classes, &[text, text, text, Class(INT64), text])
            });
        }
        "_center" | "_ljust" | "_rjust" => {
            let patterns: [&[ClassPattern]; 3] =
                [&[T, INT, T, T], &[T, INT, U, T], &[U, INT, T, T]];
            add(&patterns, |_, classes, _| {
                let text = Class(VSTRING);
                promoted(classes, &[text, Class(INT64), text, text])
            });
        }
        "_slice" => add(&[&[T, INT, INT, INT, T]], slice),
        _ => {}
    }
}

/// `string_inputs_promoter`: casts all inputs to `class` whose class the user did
/// not ask for, to give a bool.
fn inputs_to(ufunc: &Ufunc, classes: &Classes, signature: &Classes, class: DTypeClass) -> Promoted {
    let inputs = signature[..ufunc.nin]
        .iter()
        .map(|fixed| fixed.unwrap_or(class));
    let outputs = classes[ufunc.nin..]
        .iter()
        .map(|output| output.unwrap_or(BOOL));
    Ok(Some(inputs.chain(outputs).collect()))
}

/// `all_strings_promoter`
fn all_strings(_: &Ufunc, classes: &Classes, signature: &Classes) -> Promoted {
    if !classes.contains(&Some(VSTRING)) {
        // `dtype=StringDType` leads here for two unicode strings, but the output
        // does not count.
        return promoted(classes, &[Class(UNICODE); 3]);
    }
    if signature.iter().all(|&class| class == Some(UNICODE)) {
        return Ok(None);
    }
    promoted(classes, &[Class(VSTRING); 3])
}

/// `string_multiply_promoter`
fn integers_to_int64(ufunc: &Ufunc, classes: &Classes, signature: &Classes) -> Promoted {
    let input = |(class, fixed): (&Option<DTypeClass>, &Option<DTypeClass>)| match (fixed, class) {
        (Some(fixed), _) => *fixed,
        (None, Some(DTypeClass::PyInt)) => INT64,
        // There are loops for these.
        (None, &Some(class @ (INT64 | UINT64))) => class,
        (None, Some(DTypeClass::Num(num))) if num.is_integer() => INT64,
        (None, &Some(class)) => class,
        (None, None) => VSTRING,
    };
    let inputs = classes.iter().zip(signature).take(ufunc.nin).map(input);
    let outputs = classes[ufunc.nin..]
        .iter()
        .map(|output| output.unwrap_or(VSTRING));
    Ok(Some(inputs.chain(outputs).collect()))
}
