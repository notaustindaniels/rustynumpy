//! The string ufuncs for `StringDType` (`umath/stringdtype_ufuncs.cpp`).
//!
//! What becomes of the characters is up to [`rnp_text::vstring::ops`], and
//! [`NullPolicy`] knows what missing values mean to a ufunc. The loops here read and
//! write elements. An output can be the same array as any of the inputs, so they
//! compute an element completely before they replace the old one.

use super::fixed;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::ufunc::{
    ArrayMethod, LoopCtx, LoopFlags, LoopFn, Resolution, ResolveFn, StridedLoop, Ufunc,
};
use crate::vstring::{self, VString, VStringInfo};
use rnp_text::strings::loops::{CompareOp, OperandKind};
use rnp_text::strings::{Justify, Side, Strip};
use rnp_text::vstring::nulls::{NullAction, NullPolicy};
use rnp_text::vstring::ops;
use smallvec::SmallVec;
use std::cmp::Ordering;

/// Adds the loops for `StringDType` to a built-in ufunc.
pub(super) fn register(ufunc: &mut Ufunc) {
    for &(name, nin, operands, resolve, func) in LOOPS {
        if name != ufunc.name {
            continue;
        }
        let classes: SmallVec<[DTypeClass; 5]> =
            operands.iter().map(|&kind| fixed::class(kind)).collect();
        // Holding the interpreter lock keeps other threads from freeing the strings.
        // NumPy has the locks of the allocators for that.
        let mut flags = LoopFlags::NEEDS_HOST | LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK;
        if matches!(name, "str_len" | "minimum" | "maximum") {
            // These go on after a missing string.
            flags |= LoopFlags::DEFERS_ERRORS;
        }
        let method = ArrayMethod {
            flags,
            resolve,
            func: Some(LoopFn::Strided(func)),
            ..ArrayMethod::new(format!("string_{name}"), nin, &classes)
        };
        // SAFETY: the table has the operands of each loop.
        unsafe { ufunc.add_method(method) };
    }
}

type Loop = (
    &'static str,
    usize,
    &'static [OperandKind],
    ResolveFn,
    StridedLoop,
);

/// Name, number of inputs, operands, resolver and loop.
static LOOPS: &[Loop] = {
    use OperandKind::{Bool, Int64, Intp, UInt64, VString as T};

    const FIND: &[OperandKind] = &[T, T, Int64, Int64, Intp];
    const TAIL_MATCH: &[OperandKind] = &[T, T, Int64, Int64, Bool];
    const PAD: &[OperandKind] = &[T, Int64, T, T];
    const PARTITION: &[OperandKind] = &[T; 5];

    &[
        ("equal", 2, &[T, T, Bool], resolve, equal),
        ("not_equal", 2, &[T, T, Bool], resolve, not_equal),
        ("less", 2, &[T, T, Bool], resolve, less),
        ("less_equal", 2, &[T, T, Bool], resolve, less_equal),
        ("greater_equal", 2, &[T, T, Bool], resolve, greater_equal),
        ("greater", 2, &[T, T, Bool], resolve, greater),
        ("isnan", 1, &[T, Bool], resolve, isnan),
        ("isalpha", 1, &[T, Bool], resolve, isalpha),
        ("isdecimal", 1, &[T, Bool], resolve, isdecimal),
        ("isdigit", 1, &[T, Bool], resolve, isdigit),
        ("isnumeric", 1, &[T, Bool], resolve, isnumeric),
        ("isspace", 1, &[T, Bool], resolve, isspace),
        ("isalnum", 1, &[T, Bool], resolve, isalnum),
        ("istitle", 1, &[T, Bool], resolve, istitle),
        ("isupper", 1, &[T, Bool], resolve, isupper),
        ("islower", 1, &[T, Bool], resolve, islower),
        ("str_len", 1, &[T, Intp], resolve, str_len),
        ("minimum", 2, &[T, T, T], resolve, minimum),
        ("maximum", 2, &[T, T, T], resolve, maximum),
        ("add", 2, &[T, T, T], resolve, add),
        ("multiply", 2, &[T, Int64, T], resolve, multiply_by_i64),
        ("multiply", 2, &[Int64, T, T], resolve, multiply_i64_by),
        ("multiply", 2, &[T, UInt64, T], resolve, multiply_by_u64),
        ("multiply", 2, &[UInt64, T, T], resolve, multiply_u64_by),
        ("find", 4, FIND, resolve, find),
        ("rfind", 4, FIND, resolve, rfind),
        ("index", 4, FIND, resolve, index),
        ("rindex", 4, FIND, resolve, rindex),
        ("count", 4, FIND, resolve, count),
        ("startswith", 4, TAIL_MATCH, resolve, startswith),
        ("endswith", 4, TAIL_MATCH, resolve, endswith),
        ("_lstrip_whitespace", 1, &[T, T], resolve, lstrip_whitespace),
        ("_rstrip_whitespace", 1, &[T, T], resolve, rstrip_whitespace),
        ("_strip_whitespace", 1, &[T, T], resolve, strip_whitespace),
        ("_lstrip_chars", 2, &[T, T, T], resolve, lstrip_chars),
        ("_rstrip_chars", 2, &[T, T, T], resolve, rstrip_chars),
        ("_strip_chars", 2, &[T, T, T], resolve, strip_chars),
        ("_replace", 4, &[T, T, T, Int64, T], resolve, replace),
        ("_expandtabs", 2, &[T, Int64, T], resolve, expandtabs),
        ("_center", 3, PAD, resolve, center),
        ("_ljust", 3, PAD, resolve, ljust),
        ("_rjust", 3, PAD, resolve, rjust),
        ("_zfill", 2, &[T, Int64, T], resolve, zfill),
        ("_partition", 2, PARTITION, resolve_without_out, partition),
        ("_rpartition", 2, PARTITION, resolve_without_out, rpartition),
        (
            "_slice",
            4,
            &[T, Intp, Intp, Intp, T],
            resolve_without_out,
            slice,
        ),
    ]
};

/// Checks that the missing values of all strings go together. The results are new
/// instances with the parameters that the inputs have in common, unless there are
/// outputs already.
fn resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    let mut common: Option<VStringInfo> = None;
    for info in given[..method.nin]
        .iter()
        .flatten()
        .filter_map(DType::vstring_info)
    {
        common = Some(match common {
            None => info.clone(),
            Some(common) => common.common(info)?,
        });
    }
    let dtype = |(given, class): (&Option<DType>, &DTypeClass)| match (given, class) {
        (Some(dtype), _) => dtype.to_native(),
        (None, DTypeClass::Num(TypeNum::VString)) => {
            DType::vstring(common.clone().unwrap_or_default())
        }
        (None, class) => class.default_dtype(),
    };
    let dtypes = given.iter().zip(&method.classes).map(dtype).collect();
    Ok(Resolution {
        dtypes,
        casting: Casting::No,
    })
}

fn resolve_without_out(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    if given[method.nin..].iter().any(Option::is_some) {
        return Err(Error::type_(format!(
            "The StringDType '{}' ufunc does not currently support the 'out' keyword",
            method.name
        )));
    }
    resolve(method, given)
}

/// One operand of a loop.
///
/// The methods that access element `i` are safe to call as long as it is one that
/// the loop was called for, of the type that the operand has. A text may only be
/// used until the element it is from is replaced.
#[derive(Clone, Copy)]
struct Operand {
    base: *mut u8,
    step: isize,
}

impl Operand {
    #[inline(always)]
    fn at(self, i: isize) -> *mut u8 {
        self.base.wrapping_offset(i.wrapping_mul(self.step))
    }

    /// The string `i` without the ownership.
    ///
    /// # Safety
    /// See [`Operand`].
    #[inline(always)]
    unsafe fn load(self, i: isize) -> VString {
        // SAFETY: guaranteed by the caller.
        unsafe { vstring::load(self.at(i)) }
    }

    /// The text of the string `i`, `None` if it is missing.
    ///
    /// # Safety
    /// See [`Operand`].
    #[inline(always)]
    unsafe fn text<'a>(self, i: isize) -> Option<&'a [u8]> {
        // SAFETY: guaranteed by the caller.
        unsafe { vstring::text(self.at(i)) }
    }

    /// Replaces the string `i`.
    ///
    /// # Safety
    /// See [`Operand`].
    #[inline(always)]
    unsafe fn store(self, i: isize, value: VString) {
        // SAFETY: guaranteed by the caller.
        unsafe { vstring::store(self.at(i), value) }
    }

    /// The number `i`.
    ///
    /// # Safety
    /// See [`Operand`].
    #[inline(always)]
    unsafe fn get<V: Copy>(self, i: isize) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe { self.at(i).cast::<V>().read_unaligned() }
    }

    /// Sets the number `i`.
    ///
    /// # Safety
    /// See [`Operand`].
    #[inline(always)]
    unsafe fn set<V: Copy>(self, i: isize, value: V) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.at(i).cast::<V>().write_unaligned(value) }
    }
}

/// The call of a loop with `N` operands.
struct Call<'a, const N: usize> {
    operands: [Operand; N],
    /// The number of elements.
    n: isize,
    /// How to treat the missing values of all operands.
    nulls: NullPolicy<'a>,
}

impl<'a, const N: usize> Call<'a, N> {
    fn new(ctx: &LoopCtx<'a>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Self {
        let inputs = ctx.dtypes[..ctx.method.nin].iter();
        Call {
            operands: std::array::from_fn(|k| Operand {
                base: args[k],
                step: steps[k],
            }),
            n: dims[0],
            nulls: NullPolicy::effective(
                inputs
                    .filter_map(DType::vstring_info)
                    .map(VStringInfo::null_policy),
            ),
        }
    }
}

/// The strings to work with if some may be missing: `None` if the result is missing
/// as well, or false.
#[inline(always)]
fn present<'a, const K: usize>(
    nulls: &NullPolicy<'a>,
    texts: [Option<&'a [u8]>; K],
    action: impl FnOnce(&NullPolicy<'a>) -> NullAction,
) -> Result<Option<[&'a [u8]; K]>> {
    if texts.iter().any(Option::is_none) {
        match action(nulls) {
            NullAction::UseDefault => {}
            NullAction::Null | NullAction::False => return Ok(None),
            NullAction::Fail(error) => return Err(error.into()),
        }
    }
    Ok(Some(texts.map(|text| nulls.or_default(text))))
}

#[cold]
fn no_memory(ufunc: &str) -> Error {
    Error::memory(format!("Failed to allocate string in {ufunc}"))
}

/// Makes an element of a text.
///
/// # Safety
/// The text must be valid UTF-8, like the elements and what [`ops`] makes of them.
#[inline]
unsafe fn string(text: &[u8], ufunc: &str) -> Result<VString> {
    // SAFETY: guaranteed by the caller.
    unsafe { VString::from_utf8_unchecked(text) }.map_err(|_| no_memory(ufunc))
}

macro_rules! loops {
    ($(
        $(#[$doc:meta])*
        fn $name:ident($call:ident: $n:literal) $body:block
    )*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// See [`StridedLoop`].
        unsafe fn $name(
            ctx: &LoopCtx<'_>,
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> Result<()> {
            let $call = Call::<$n>::new(ctx, args, dims, steps);
            // SAFETY: the caller guarantees that the elements are what the dtypes
            // say.
            unsafe { $body }
        }
    )*};
}

loops! {
    /// `equal`: string, string -> bool.
    fn equal(call: 3) { compare(call, CompareOp::Eq, |a, b| vstring::equal_present(a, b)) }
    /// `not_equal`: string, string -> bool.
    fn not_equal(call: 3) { compare(call, CompareOp::Ne, |a, b| !vstring::equal_present(a, b)) }
    /// `less`: string, string -> bool.
    fn less(call: 3) {
        compare(call, CompareOp::Lt, |a, b| vstring::compare_present(a, b).is_lt())
    }
    /// `less_equal`: string, string -> bool.
    fn less_equal(call: 3) {
        compare(call, CompareOp::Le, |a, b| vstring::compare_present(a, b).is_le())
    }
    /// `greater_equal`: string, string -> bool.
    fn greater_equal(call: 3) {
        compare(call, CompareOp::Ge, |a, b| vstring::compare_present(a, b).is_ge())
    }
    /// `greater`: string, string -> bool.
    fn greater(call: 3) {
        compare(call, CompareOp::Gt, |a, b| vstring::compare_present(a, b).is_gt())
    }

    /// `isnan`: string -> bool.
    fn isnan(call: 2) {
        let [s, out] = call.operands;
        let nan_like = call.nulls.is_nan(true);
        for i in 0..call.n {
            out.set(i, nan_like && s.load(i).is_missing());
        }
        Ok(())
    }

    /// `isalpha`: string -> bool.
    fn isalpha(call: 2) { predicate(call, "isalpha", ops::isalpha) }
    /// `isdecimal`: string -> bool.
    fn isdecimal(call: 2) { predicate(call, "isdecimal", ops::isdecimal) }
    /// `isdigit`: string -> bool.
    fn isdigit(call: 2) { predicate(call, "isdigit", ops::isdigit) }
    /// `isnumeric`: string -> bool.
    fn isnumeric(call: 2) { predicate(call, "isnumeric", ops::isnumeric) }
    /// `isspace`: string -> bool.
    fn isspace(call: 2) { predicate(call, "isspace", ops::isspace) }
    /// `isalnum`: string -> bool.
    fn isalnum(call: 2) { predicate(call, "isalnum", ops::isalnum) }
    /// `istitle`: string -> bool.
    fn istitle(call: 2) { predicate(call, "istitle", ops::istitle) }
    /// `isupper`: string -> bool.
    fn isupper(call: 2) { predicate(call, "isupper", ops::isupper) }
    /// `islower`: string -> bool.
    fn islower(call: 2) { predicate(call, "islower", ops::islower) }

    /// `str_len`: string -> `intp`.
    fn str_len(call: 2) {
        let [s, out] = call.operands;
        let mut result = Ok(());
        for i in 0..call.n {
            match present(&call.nulls, [s.text(i)], NullPolicy::str_len) {
                Ok(Some([s])) => out.set(i, ops::str_len(s) as isize),
                Ok(None) => {}
                // NumPy sets the error, but goes on.
                Err(error) => result = Err(error),
            }
        }
        result
    }

    /// `minimum`: string, string -> string.
    fn minimum(call: 3) { extremum(call, "minimum", false) }
    /// `maximum`: string, string -> string.
    fn maximum(call: 3) { extremum(call, "maximum", true) }

    /// `add`: string, string -> string.
    fn add(call: 3) {
        let [a, b, out] = call.operands;
        let mut first = 0;
        if a.base == out.base && a.step == 0 && out.step == 0 && call.n > 4 {
            first = append_all(a, b, call.n, &call.nulls)?;
        }
        for i in first..call.n {
            let (x, y) = (a.load(i), b.load(i));
            let sum = if !x.is_missing() && !y.is_missing() {
                VString::join(&x, &y)
            } else {
                match present(&call.nulls, [a.text(i), b.text(i)], NullPolicy::add)? {
                    Some([x, y]) => VString::concat(x, y),
                    None => Ok(VString::MISSING),
                }
            };
            out.store(i, sum.map_err(|_| no_memory("add"))?);
        }
        Ok(())
    }

    /// `multiply`: string, `int64` -> string.
    fn multiply_by_i64(call: 3) {
        let [s, factor, out] = call.operands;
        multiply([s, factor, out], call.n, call.nulls, |factor: i64| factor.max(0) as u64)
    }
    /// `multiply`: `int64`, string -> string.
    fn multiply_i64_by(call: 3) {
        let [factor, s, out] = call.operands;
        multiply([s, factor, out], call.n, call.nulls, |factor: i64| factor.max(0) as u64)
    }
    /// `multiply`: string, `uint64` -> string.
    fn multiply_by_u64(call: 3) {
        let [s, factor, out] = call.operands;
        multiply([s, factor, out], call.n, call.nulls, |factor: u64| factor)
    }
    /// `multiply`: `uint64`, string -> string.
    fn multiply_u64_by(call: 3) {
        let [factor, s, out] = call.operands;
        multiply([s, factor, out], call.n, call.nulls, |factor: u64| factor)
    }

    /// `find`: string, string, `int64`, `int64` -> `intp`.
    fn find(call: 5) {
        search(call, "find", |s, sub, start, end| Ok(ops::find(s, sub, start, end)))
    }
    /// `rfind`: string, string, `int64`, `int64` -> `intp`.
    fn rfind(call: 5) {
        search(call, "rfind", |s, sub, start, end| Ok(ops::rfind(s, sub, start, end)))
    }
    /// `index`: string, string, `int64`, `int64` -> `intp`.
    fn index(call: 5) { search(call, "index", ops::index) }
    /// `rindex`: string, string, `int64`, `int64` -> `intp`.
    fn rindex(call: 5) { search(call, "rindex", ops::rindex) }
    /// `count`: string, string, `int64`, `int64` -> `intp`.
    fn count(call: 5) {
        search(call, "count", |s, sub, start, end| Ok(ops::count(s, sub, start, end)))
    }

    /// `startswith`: string, string, `int64`, `int64` -> bool.
    fn startswith(call: 5) { tail_match(call, "startswith", Side::Front) }
    /// `endswith`: string, string, `int64`, `int64` -> bool.
    fn endswith(call: 5) { tail_match(call, "endswith", Side::Back) }

    /// `_lstrip_whitespace`: string -> string.
    fn lstrip_whitespace(call: 2) { strip_space(call, "_lstrip_whitespace", Strip::Left) }
    /// `_rstrip_whitespace`: string -> string.
    fn rstrip_whitespace(call: 2) { strip_space(call, "_rstrip_whitespace", Strip::Right) }
    /// `_strip_whitespace`: string -> string.
    fn strip_whitespace(call: 2) { strip_space(call, "_strip_whitespace", Strip::Both) }
    /// `_lstrip_chars`: string, string -> string.
    fn lstrip_chars(call: 3) { strip_set(call, "_lstrip_chars", Strip::Left) }
    /// `_rstrip_chars`: string, string -> string.
    fn rstrip_chars(call: 3) { strip_set(call, "_rstrip_chars", Strip::Right) }
    /// `_strip_chars`: string, string -> string.
    fn strip_chars(call: 3) { strip_set(call, "_strip_chars", Strip::Both) }

    /// `_replace`: string, string, string, `int64` -> string.
    fn replace(call: 5) {
        let [s, old, new, count, out] = call.operands;
        let mut buffer = Vec::new();
        for i in 0..call.n {
            let texts = [s.text(i), old.text(i), new.text(i)];
            let pattern_is_missing = texts[1..].contains(&None);
            let value = match present(&call.nulls, texts, |nulls| nulls.replace(pattern_is_missing))? {
                Some([s, old, new]) => {
                    ops::replace(s, old, new, count.get(i), &mut buffer)?;
                    string(&buffer, "replace")?
                }
                None => VString::MISSING,
            };
            out.store(i, value);
        }
        Ok(())
    }

    /// `_expandtabs`: string, `int64` -> string.
    fn expandtabs(call: 3) {
        let [s, tabsize, out] = call.operands;
        let mut buffer = Vec::new();
        for i in 0..call.n {
            let value = match present(&call.nulls, [s.text(i)], NullPolicy::expandtabs)? {
                Some([s]) => {
                    ops::expandtabs(s, tabsize.get(i), &mut buffer)?;
                    string(&buffer, "expandtabs")?
                }
                None => VString::MISSING,
            };
            out.store(i, value);
        }
        Ok(())
    }

    /// `_center`: string, `int64`, string -> string.
    fn center(call: 4) { pad(call, "_center", Justify::Center) }
    /// `_ljust`: string, `int64`, string -> string.
    fn ljust(call: 4) { pad(call, "_ljust", Justify::Left) }
    /// `_rjust`: string, `int64`, string -> string.
    fn rjust(call: 4) { pad(call, "_rjust", Justify::Right) }

    /// `_zfill`: string, `int64` -> string.
    fn zfill(call: 3) {
        let [s, width, out] = call.operands;
        let mut buffer = Vec::new();
        for i in 0..call.n {
            let value = match present(&call.nulls, [s.text(i)], NullPolicy::zfill)? {
                Some([s]) => {
                    ops::zfill(s, width.get(i), &mut buffer)?;
                    string(&buffer, "zfill")?
                }
                None => VString::MISSING,
            };
            out.store(i, value);
        }
        Ok(())
    }

    /// `_partition`: string, string -> string, string, string.
    fn partition(call: 5) { split_at_separator(call, "_partition", Side::Front) }
    /// `_rpartition`: string, string -> string, string, string.
    fn rpartition(call: 5) { split_at_separator(call, "_rpartition", Side::Back) }

    /// `_slice`: string, `intp`, `intp`, `intp` -> string.
    fn slice(call: 5) {
        let [s, start, stop, step, out] = call.operands;
        let (mut offsets, mut buffer) = (Vec::new(), Vec::new());
        for i in 0..call.n {
            let step: isize = step.get(i);
            if step == 0 {
                // Even if the string is missing.
                return Err(Error::value("slice step cannot be zero"));
            }
            if let Some([s]) = present(&call.nulls, [s.text(i)], NullPolicy::slice)? {
                ops::slice(s, start.get(i), stop.get(i), step, &mut offsets, &mut buffer)?;
                out.store(i, string(&buffer, "slice")?);
            }
        }
        Ok(())
    }
}

/// # Safety
/// See [`StridedLoop`]. `holds` gets elements that are not missing.
#[inline(always)]
unsafe fn compare(
    call: Call<'_, 3>,
    op: CompareOp,
    holds: impl Fn(&VString, &VString) -> bool,
) -> Result<()> {
    let [a, b, out] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (x, y) = (a.load(i), b.load(i));
            let result = if !x.is_missing() && !y.is_missing() {
                holds(&x, &y)
            } else {
                match present(&call.nulls, [a.text(i), b.text(i)], |nulls| {
                    nulls.comparison(op)
                })? {
                    Some([x, y]) => op.holds(x.cmp(y)),
                    None => false,
                }
            };
            out.set(i, result);
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
#[inline(always)]
unsafe fn predicate(
    call: Call<'_, 2>,
    ufunc: &'static str,
    test: impl Fn(&[u8]) -> bool,
) -> Result<()> {
    let [s, out] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let text = present(&call.nulls, [s.text(i)], |nulls| nulls.predicate(ufunc))?;
            out.set(i, text.is_some_and(|[s]| test(s)));
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
unsafe fn extremum(call: Call<'_, 3>, ufunc: &'static str, maximum: bool) -> Result<()> {
    let [a, b, out] = call.operands;
    let mut result = Ok(());
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (x, y) = (a.load(i), b.load(i));
            let ordering = if !x.is_missing() && !y.is_missing() {
                vstring::compare_present(&x, &y)
            } else {
                call.nulls
                    .compare(a.text(i), b.text(i))
                    .unwrap_or_else(|error| {
                        // NumPy sets the error, but goes on.
                        result = Err(error.into());
                        Ordering::Equal
                    })
            };
            // If they are equal, the output may be either.
            let in_place = |input: Operand| input.at(i) == out.at(i);
            if ordering.is_eq() && (in_place(a) || in_place(b)) {
                continue;
            }
            let winner = if ordering.is_lt() != maximum { a } else { b };
            if !in_place(winner) {
                let value = vstring::duplicate(winner.at(i)).map_err(|_| no_memory(ufunc))?;
                out.store(i, value);
            }
        }
    }
    result
}

/// `add.reduce` for all elements before the first one that makes the result missing:
/// appends to one string, instead of copying all of it for every element. Returns
/// the number of elements that are done.
///
/// # Safety
/// `total` must be one string and `items` have `n` of them, all valid.
unsafe fn append_all(
    total: Operand,
    items: Operand,
    n: isize,
    nulls: &NullPolicy<'_>,
) -> Result<isize> {
    let mut joined = Vec::new();
    let append = |joined: &mut Vec<u8>, text: Option<&[u8]>| -> Result<bool> {
        if text.is_none() && !matches!(nulls.add(), NullAction::UseDefault) {
            return Ok(false);
        }
        let text = nulls.or_default(text);
        joined
            .try_reserve(text.len())
            .map_err(|_| no_memory("add"))?;
        joined.extend_from_slice(text);
        Ok(true)
    };
    // SAFETY: guaranteed by the caller.
    unsafe {
        if !append(&mut joined, total.text(0))? {
            return Ok(0);
        }
        let mut i = 0;
        while i < n && append(&mut joined, items.text(i))? {
            i += 1;
        }
        total.store(0, string(&joined, "add")?);
        Ok(i)
    }
}

/// # Safety
/// See [`StridedLoop`]. The operands are the string, the factor of type `F` and the
/// output.
#[inline(always)]
unsafe fn multiply<F: Copy>(
    [s, factor, out]: [Operand; 3],
    n: isize,
    nulls: NullPolicy<'_>,
    to_u64: impl Fn(F) -> u64,
) -> Result<()> {
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let value = match present(&nulls, [s.text(i)], NullPolicy::multiply)? {
                Some([s]) => repeat(s, to_u64(factor.get(i)))?,
                None => VString::MISSING,
            };
            out.store(i, value);
        }
    }
    Ok(())
}

fn repeat(text: &[u8], factor: u64) -> Result<VString> {
    if factor == 0 || text.is_empty() {
        return Ok(VString::EMPTY);
    }
    let len = usize::try_from(factor)
        .ok()
        .and_then(|factor| text.len().checked_mul(factor))
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or_else(|| Error::overflow("Overflow encountered in string multiply"))?;
    // SAFETY: the first copy comes from the text, and the others from the ones that
    // are there already. `len` is a multiple of the length of the text.
    let repeated = unsafe {
        VString::with_len(len, |out| {
            if let &[c] = text {
                out.write_bytes(c, len);
                return;
            }
            out.copy_from_nonoverlapping(text.as_ptr(), text.len());
            let mut done = text.len();
            while done < len {
                let n = done.min(len - done);
                out.add(done).copy_from_nonoverlapping(out, n);
                done += n;
            }
        })
    };
    repeated.map_err(|_| no_memory("multiply"))
}

/// # Safety
/// See [`StridedLoop`].
#[inline(always)]
unsafe fn search(
    call: Call<'_, 5>,
    ufunc: &'static str,
    function: impl Fn(&[u8], &[u8], i64, i64) -> rnp_text::Result<isize>,
) -> Result<()> {
    let [s, sub, start, end, out] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let texts = [s.text(i), sub.text(i)];
            if let Some([s, sub]) = present(&call.nulls, texts, |nulls| nulls.find(ufunc))? {
                out.set(i, function(s, sub, start.get(i), end.get(i))?);
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
#[inline(always)]
unsafe fn tail_match(call: Call<'_, 5>, ufunc: &'static str, side: Side) -> Result<()> {
    let [s, affix, start, end, out] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let texts = [s.text(i), affix.text(i)];
            let texts = present(&call.nulls, texts, |nulls| nulls.tailmatch(ufunc))?;
            let result = texts
                .is_some_and(|[s, affix]| ops::tailmatch(s, affix, start.get(i), end.get(i), side));
            out.set(i, result);
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
#[inline(always)]
unsafe fn strip_space(call: Call<'_, 2>, ufunc: &'static str, strip: Strip) -> Result<()> {
    let [s, out] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let value = match present(&call.nulls, [s.text(i)], NullPolicy::strip_whitespace)? {
                Some([s]) => string(ops::strip_whitespace(s, strip), ufunc)?,
                None => VString::MISSING,
            };
            out.store(i, value);
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
#[inline(always)]
unsafe fn strip_set(call: Call<'_, 3>, ufunc: &'static str, strip: Strip) -> Result<()> {
    let [s, chars, out] = call.operands;
    let mut result = Ok(());
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let mut texts = [s.text(i), chars.text(i)];
            if texts[1].is_none() && call.nulls.is_nan(true) {
                // NumPy sets the error, but goes on without characters.
                if let NullAction::Fail(error) = call.nulls.strip_chars(ufunc, true) {
                    result = Err(error.into());
                }
                texts[1] = Some(&[]);
            }
            let value = match present(&call.nulls, texts, |nulls| nulls.strip_chars(ufunc, false))?
            {
                Some([s, chars]) => string(ops::strip_chars(s, chars, strip), ufunc)?,
                None => VString::MISSING,
            };
            out.store(i, value);
        }
    }
    result
}

/// # Safety
/// See [`StridedLoop`].
unsafe fn pad(call: Call<'_, 4>, ufunc: &'static str, justify: Justify) -> Result<()> {
    let [s, width, fill, out] = call.operands;
    let mut buffer = Vec::new();
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let value = match present(&call.nulls, [s.text(i), fill.text(i)], |nulls| {
                nulls.pad(ufunc)
            })? {
                Some([s, fill]) => {
                    ops::pad(s, width.get(i), fill, justify, &mut buffer)?;
                    string(&buffer, ufunc)?
                }
                None => VString::MISSING,
            };
            out.store(i, value);
        }
    }
    Ok(())
}

/// # Safety
/// See [`StridedLoop`].
unsafe fn split_at_separator(call: Call<'_, 5>, ufunc: &'static str, side: Side) -> Result<()> {
    let [s, separator, outs @ ..] = call.operands;
    for i in 0..call.n {
        // SAFETY: guaranteed by the caller. There are no outputs but new ones, so
        // that the text stays where it is.
        unsafe {
            let texts = [s.text(i), separator.text(i)];
            if let Some([s, separator]) =
                present(&call.nulls, texts, |nulls| nulls.partition(ufunc))?
            {
                for (out, part) in outs.iter().zip(ops::partition(s, separator, side)?) {
                    out.store(i, string(part, ufunc)?);
                }
            }
        }
    }
    Ok(())
}
