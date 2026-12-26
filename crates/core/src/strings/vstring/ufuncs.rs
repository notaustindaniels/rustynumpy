//! Ufunc loops for `StringDType` (`stringdtype_ufuncs.cpp`).
//!
//! What missing values mean depends on the dtypes of the inputs: see [`Missing`].

mod compare;
mod edit;
mod search;

use smallvec::SmallVec;

use super::element::{Element, get};
use crate::dtype::{ClassPattern, DType, DTypeClass, NaKind, NaObject, TypeNum, VStringParams};
use crate::error::Result;
use crate::object::runtime;
use crate::strings::buffer::{Buffer, Utf8};
use crate::ufunc::{
    Classes, LoopCtx, LoopDef, LoopFlags, LoopFn, ResolveArgs, ResolveFn, Resolved, UFunc,
    UFuncBuilder,
};
use crate::{bail, dtype::TypeNum::VString};

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    compare::register(ufunc, b);
    edit::register(ufunc, b);
    search::register(ufunc, b);
}

type Text<'a> = Buffer<'a, Utf8>;

fn buffer(text: &str) -> Text<'_> {
    Buffer::new(text.as_bytes())
}

/// What missing values among the inputs of a loop stand for.
#[derive(Clone, Copy)]
struct Missing<'a> {
    kind: Option<&'a NaKind>,
    /// The missing value as text: empty unless the missing-value object is a string.
    text: &'a str,
}

impl<'a> Missing<'a> {
    /// The rules of the first of the `StringDType`s that has a missing-value object
    /// (`stringdtype_effective_na_descr`).
    fn of(inputs: &'a [DType]) -> Missing<'a> {
        let mut strings = inputs.iter().filter(|d| d.num() == VString);
        let kind = strings.find_map(|d| d.vstring_params().na.as_deref()).map(|na| &na.kind);
        let text = if let Some(NaKind::Str(text)) = kind { text } else { "" };
        Missing { kind, text }
    }

    /// The missing-value object is a string.
    fn is_text(&self) -> bool {
        matches!(self.kind, Some(NaKind::Str(_)))
    }

    /// Missing values propagate.
    fn is_nan(&self) -> bool {
        matches!(self.kind, Some(NaKind::Nan))
    }

    /// The text of an element, where missing ones only have one if the missing-value object
    /// is a string.
    fn text_only(&self, element: Option<&'a str>) -> Option<&'a str> {
        element.or(self.is_text().then_some(self.text))
    }

    /// Like [`Missing::text_only`], but missing values of a dtype without a missing-value
    /// object count as empty strings.
    fn text(&self, element: Option<&'a str>) -> Option<&'a str> {
        element.or((self.is_text() || self.kind.is_none()).then_some(self.text))
    }
}

/// Call `f` with pointers to the operands of each iteration.
///
/// # Safety
/// As for [`LoopFn`]: `f` gets valid elements.
#[inline(always)]
unsafe fn each<const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    mut f: impl FnMut([*mut u8; N]) -> Result<()>,
) -> Result<()> {
    let mut at: [*mut u8; N] = std::array::from_fn(|i| args[i]);
    let steps: [isize; N] = std::array::from_fn(|i| steps[i]);
    for _ in 0..dims[0] {
        f(at)?;
        for (p, step) in at.iter_mut().zip(steps) {
            *p = p.wrapping_offset(step);
        }
    }
    Ok(())
}

/// NumPy sets an error and goes on with the next element in a few loops. The first error
/// is the one to report at the end.
#[derive(Default)]
struct Late(Option<crate::Error>);

impl Late {
    fn set(&mut self, error: crate::Error) {
        self.0.get_or_insert(error);
    }
    fn finish(self) -> Result<()> {
        self.0.map_or(Ok(()), Err)
    }
}

/// Definition of a loop with these classes.
fn method(types: impl IntoIterator<Item = TypeNum>, func: LoopFn, resolve: ResolveFn) -> LoopDef {
    let types = types.into_iter().map(DTypeClass::from);
    LoopDef::new(types, func).resolve(resolve).flags(LoopFlags::NO_FPE)
}

// --------------------------------------------------------------------- //
// Dtypes
// --------------------------------------------------------------------- //

/// Parameters for the result of an operation on these inputs (`stringdtype_common_na_coerce`).
fn common_params(args: &ResolveArgs) -> Result<VStringParams> {
    let mut common = VStringParams::default();
    let inputs = args.given[..args.ufunc.nin()].iter().flatten();
    for dtype in inputs.filter(|d| d.num() == VString) {
        let params = dtype.vstring_params();
        common.no_coerce |= params.no_coerce;
        match (&common.na, &params.na) {
            (Some(a), Some(b)) if a != b => {
                bail!(
                    Type,
                    "Cannot find a compatible null string value for null strings '{}' and '{}'",
                    na_repr(a),
                    na_repr(b)
                )
            }
            (None, Some(na)) => common.na = Some(na.clone()),
            _ => {}
        }
    }
    Ok(common)
}

/// `repr` of a missing-value object.
fn na_repr(na: &NaObject) -> String {
    match &na.kind {
        NaKind::Str(text) => {
            crate::pytext::repr_str(&text.chars().map(u32::from).collect::<Vec<_>>())
        }
        _ => runtime().metadata_repr(&na.object),
    }
}

/// The dtypes of the inputs; outputs are what was given, or have the common parameters of the
/// inputs if they are strings.
fn resolve_common(args: &ResolveArgs) -> Result<Resolved> {
    let params = common_params(args)?;
    let result = |(given, class): (&Option<DType>, &DTypeClass)| match given {
        Some(dtype) => dtype.clone(),
        None if *class == VString => DType::vstring(params.clone()),
        None => class.default_dtype(),
    };
    Ok(Resolved::new(args.given.iter().zip(&args.def.types).map(result)))
}

/// Like [`resolve_common`] for loops that NumPy cannot run with `out=`.
fn resolve_without_out(args: &ResolveArgs) -> Result<Resolved> {
    if args.given[args.ufunc.nin()..].iter().any(Option::is_some) {
        bail!(
            Type,
            "The StringDType 'string_{}' ufunc does not currently support the 'out' keyword",
            args.ufunc.name()
        );
    }
    resolve_common(args)
}

// --------------------------------------------------------------------- //
// Promotion
// --------------------------------------------------------------------- //

/// Class pattern of a type character: `T`, `U` and `?`, or `i` for all integers.
fn pattern(types: &str) -> SmallVec<[ClassPattern; 5]> {
    let class = |c| match c {
        'i' => ClassPattern::AnyInteger,
        c => ClassPattern::Is(TypeNum::from_char(c).expect("a type character").into()),
    };
    types.chars().map(class).collect()
}

/// The classes of the only loop for `StringDType` with one output, whatever the operands are.
fn string_loop(
    ufunc: &UFunc,
    _: &[Option<DTypeClass>],
    _: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let def = ufunc.methods.iter().find(|def| def.types[0] == VString);
    Ok(def.map(|def| def.types.iter().copied().map(Some).collect()))
}

/// `all_strings_promoter`
fn all_strings(
    _: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let is = |class: &Option<DTypeClass>, num: TypeNum| class.is_some_and(|c| c == num);
    let class = if !operands.iter().any(|c| is(c, VString)) {
        // `dtype=` may have been the reason to come here.
        TypeNum::Unicode
    } else if signature.iter().all(|c| is(c, TypeNum::Unicode)) {
        return Ok(None);
    } else {
        VString
    };
    Ok(Some(SmallVec::from_elem(Some(class.into()), 3)))
}

/// `string_multiply_promoter`: integers become `int64`, except `uint64`.
fn text_and_integer(
    ufunc: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let string = Some(DTypeClass::from(VString));
    let input = |i: usize| {
        let becomes_int64 = operands[i].is_some_and(|c| {
            ClassPattern::AnyInteger.matches(c) && c != TypeNum::Long && c != TypeNum::ULong
        });
        let class = if becomes_int64 { Some(TypeNum::Long.into()) } else { operands[i] };
        signature[i].or(class).or(string)
    };
    let nin = ufunc.nin();
    let outputs = operands[nin..].iter().map(|c| c.or(string));
    Ok(Some((0..nin).map(input).chain(outputs).collect()))
}

/// The dtypes of a loop.
fn inputs<'a>(ctx: &LoopCtx<'a>) -> &'a [DType] {
    &ctx.dtypes[..ctx.ufunc.nin()]
}
