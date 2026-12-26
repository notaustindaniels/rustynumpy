//! Dtypes of the string loops: resolvers and promoters (`umath/string_ufuncs.cpp`).

use smallvec::{SmallVec, smallvec};

use crate::bail;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::Result;
use crate::ufunc::{Classes, PromoteFn, ResolveArgs, Resolved, UFunc};

pub(super) const INT64: DTypeClass = DTypeClass::Concrete(TypeNum::Long);
pub(super) const BOOL: DTypeClass = DTypeClass::Concrete(TypeNum::Bool);

/// The given dtypes of the first `n` operands in canonical form.
fn canonical(args: &ResolveArgs, n: usize) -> Result<SmallVec<[DType; 4]>> {
    let default = |i: usize| args.def.types[i].default_dtype();
    (0..n)
        .map(|i| match args.given.get(i) {
            Some(Some(dtype)) => dtype.canonical(),
            _ => Ok(default(i)),
        })
        .collect()
}

fn is_given(args: &ResolveArgs, i: usize) -> bool {
    matches!(args.given.get(i), Some(Some(_)))
}

/// `add`: room for both strings.
pub(super) fn addition(args: &ResolveArgs) -> Result<Resolved> {
    let mut dtypes = canonical(args, 2)?;
    let (a, b) = (&dtypes[0], &dtypes[1]);
    // The length in the message is in bytes for `U`, too, as in NumPy.
    let size = a.itemsize().saturating_add(b.itemsize());
    if size > i32::MAX as usize {
        bail!(Type, "addition result string of length {size} is too large to store inside array.");
    }
    let sum = match a.num() {
        TypeNum::Unicode => DType::str_(size / 4),
        _ => DType::bytes(size),
    };
    dtypes.push(sum.with_metadata(a.metadata().cloned()));
    Ok(Resolved::new(dtypes))
}

/// The output has the dtype of the first input, even if another one was given: for the
/// `_strip` functions.
pub(super) fn like_input(args: &ResolveArgs) -> Result<Resolved> {
    let mut dtypes = canonical(args, args.ufunc.nin())?;
    dtypes.push(dtypes[0].clone());
    Ok(Resolved::new(dtypes))
}

/// All dtypes as given. The outputs decide how long the results can get.
fn with_outputs(args: &ResolveArgs) -> Result<Resolved> {
    Ok(Resolved::new(canonical(args, args.ufunc.nargs())?))
}

fn missing_output(args: &ResolveArgs) -> bool {
    (args.ufunc.nin()..args.ufunc.nargs()).any(|i| !is_given(args, i))
}

pub(super) fn multiply(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(
            Type,
            "The 'out' kwarg is necessary when using the string multiply ufunc directly. Use \
             numpy.strings.multiply to multiply strings without specifying 'out'."
        );
    }
    with_outputs(args)
}

pub(super) fn replace(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(Value, "out kwarg should be given");
    }
    with_outputs(args)
}

pub(super) fn expandtabs(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(Type, "The 'out' kwarg is necessary. Use numpy.strings.expandtabs without it.");
    }
    with_outputs(args)
}

pub(super) fn pad(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(Type, "The 'out' kwarg is necessary. Use the version in numpy.strings without it.");
    }
    with_outputs(args)
}

pub(super) fn zfill(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(Type, "The 'out' kwarg is necessary. Use numpy.strings.zfill without it.");
    }
    with_outputs(args)
}

pub(super) fn partition(args: &ResolveArgs) -> Result<Resolved> {
    if missing_output(args) {
        bail!(
            Type,
            "The 'templated_string_{}' ufunc requires the 'out' keyword to be set. The python \
             wrapper in numpy.strings can be used without the out keyword.",
            args.ufunc.name()
        );
    }
    with_outputs(args)
}

pub(super) fn slice(args: &ResolveArgs) -> Result<Resolved> {
    if is_given(args, 4) {
        bail!(
            Type,
            "The 'templated_string_{}' ufunc does not currently support the 'out' keyword",
            args.ufunc.name()
        );
    }
    like_input(args)
}

/// What a promoter does with the class of one operand.
#[derive(Clone, Copy)]
enum To {
    /// Nothing.
    Same,
    /// It becomes that of the first operand.
    First,
    Int,
    Bool,
}

/// Other ints than `int64`, and anything else that is no string, get the class that the
/// loops of the ufunc want at that place.
macro_rules! promoters {
    ($($name:ident: $($to:ident),*;)*) => {$(
        fn $name(
            _: &UFunc,
            operands: &[Option<DTypeClass>],
            _: &[Option<DTypeClass>],
        ) -> Result<Option<Classes>> {
            Ok(Some(promoted(&[$(To::$to),*], operands)))
        }
    )*};
}
promoters! {
    findlike: Same, Same, Int, Int, Int;
    startswith: Same, Same, Int, Int, Bool;
    replaces: Same, Same, Same, Int, First;
    with_int: Same, Int, Int;
    sized: Same, Int, First;
    padded: Same, Int, First, First;
    parts: Same, Same, Int, First, First, First;
    sliced: Same, Int, Int, Int, First;
}

fn promoted(rules: &[To], operands: &[Option<DTypeClass>]) -> Classes {
    let mut classes: Classes = smallvec![];
    for (rule, class) in rules.iter().zip(operands) {
        classes.push(match rule {
            To::Same => *class,
            To::First => operands[0],
            To::Int => Some(INT64),
            To::Bool => Some(BOOL),
        });
    }
    classes
}

/// The promoter for calls whose classes match no loop exactly.
pub(super) fn promoter(ufunc: &str) -> Option<PromoteFn> {
    Some(match ufunc {
        "find" | "rfind" | "index" | "rindex" | "count" => findlike,
        "startswith" | "endswith" => startswith,
        "_replace" => replaces,
        "_expandtabs_length" => with_int,
        "_expandtabs" | "_zfill" => sized,
        "_center" | "_ljust" | "_rjust" => padded,
        "_partition_index" | "_rpartition_index" => parts,
        "_slice" => sliced,
        _ => return None,
    })
}
