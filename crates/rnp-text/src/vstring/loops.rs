//! Strided inner loops for StringDType, ported from
//! `_core/src/umath/stringdtype_ufuncs.cpp`, and the table of the ufuncs they
//! belong to.
//!
//! All loops have the type [`VStringLoop`].  They are generic over the
//! [`Storage`] of the elements.

use super::nulls::{NullAction, NullKind, NullPolicy};
use super::ops;
use super::storage::{Storage, StorageError};
use crate::error::{Error, Result};
use crate::strings::loops::{CompareOp, OperandKind};
use crate::strings::{Justify, Side, Strip};

/// A strided inner loop over StringDType elements.
///
/// `args` are the operand pointers, inputs first, `dims[0]` is the number of
/// elements and `steps` the stride of each operand in bytes.  `storage` has the
/// storage of every operand that is a string; operands may share one.  For
/// NumPy's storage this is [`OperandGuards::storage`].  `nulls` tells how to
/// treat null operands, see [`NullPolicy::effective`].
///
/// Integers are `i64` or `u64` (`isize` for the arguments of `_slice` and all
/// integer results), booleans one byte.
///
/// The loops stop at the first error, except where NumPy goes on and raises it
/// at the end: `str_len`, `minimum` and `maximum` for nulls that are an error,
/// and `_strip_chars` and the like for NaN-like `chars`.
///
/// # Safety
/// * `args`, `steps` and `storage` have an entry for every operand.
/// * For every `i` in `0..dims[0]`, `args[k] + i * steps[k]` is aligned and
///   points to an element that is valid for reads (inputs) or writes (outputs).
///   Outputs have to be valid elements, too, because their old value is freed.
/// * String elements belong to the `storage` of the operand.
/// * Nothing else accesses the operands or their storage during the call.  An
///   [`Allocator`] has to be locked.
/// * An output may only overlap an input if the overlapping elements have the
///   same index, as is the case for in-place operations.
///
/// # Panics
/// If `storage` is `None` for a string operand.
///
/// [`OperandGuards::storage`]: super::storage::OperandGuards::storage
/// [`Allocator`]: super::storage::Allocator
pub type VStringLoop<S> = unsafe fn(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    storage: &[Option<&S>],
    nulls: NullPolicy<'_>,
) -> Result<()>;

/// The operands of a loop call.
struct Operands<'a, S> {
    args: &'a [*mut u8],
    steps: &'a [isize],
    storage: &'a [Option<&'a S>],
    nulls: NullPolicy<'a>,
    n: isize,
}

impl<'a, S: Storage> Operands<'a, S> {
    /// String operand `k` of the ufunc `ufunc`, whose name is needed for
    /// messages.
    #[inline]
    fn string(&self, k: usize, ufunc: &'static str) -> Strings<'a, S> {
        Strings {
            elements: self.scalar(k),
            storage: self.storage[k].expect("string operands need a storage"),
            ufunc,
        }
    }

    #[inline]
    fn scalar<V>(&self, k: usize) -> Elements<V> {
        Elements {
            base: self.args[k],
            step: self.steps[k],
            value: std::marker::PhantomData,
        }
    }
}

/// An operand that is not a string.
struct Elements<V> {
    base: *mut u8,
    step: isize,
    value: std::marker::PhantomData<V>,
}

impl<V: Copy> Elements<V> {
    #[inline]
    fn at(&self, i: isize) -> *mut u8 {
        self.base.wrapping_offset(i.wrapping_mul(self.step))
    }

    /// # Safety
    /// See [`VStringLoop`].
    #[inline]
    unsafe fn get(&self, i: isize) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe { self.at(i).cast::<V>().read() }
    }

    /// # Safety
    /// See [`VStringLoop`].
    #[inline]
    unsafe fn set(&self, i: isize, value: V) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.at(i).cast::<V>().write(value) }
    }
}

/// A string operand.
struct Strings<'a, S> {
    elements: Elements<u8>,
    storage: &'a S,
    ufunc: &'static str,
}

impl<'a, S: Storage> Strings<'a, S> {
    #[inline]
    fn at(&self, i: isize) -> *mut u8 {
        self.elements.at(i)
    }

    /// # Safety
    /// See [`VStringLoop`].  The text must not be used after one of the other
    /// methods is called for an operand that may share memory.
    #[inline]
    unsafe fn load(&self, i: isize) -> Result<Option<&'a [u8]>> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.storage.load(self.at(i)) }.map_err(|e| e.in_ufunc(self.ufunc))
    }

    /// # Safety
    /// See [`VStringLoop`] and [`Storage::store`].
    #[inline]
    unsafe fn store(&self, i: isize, text: &[u8]) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.storage.store(self.at(i), text) }.map_err(|e| e.in_ufunc(self.ufunc))
    }

    /// # Safety
    /// See [`VStringLoop`] and [`Storage::store_null`].
    #[inline]
    unsafe fn store_null(&self, i: isize) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.storage.store_null(self.at(i)) }.map_err(|e| e.in_ufunc(self.ufunc))
    }

    /// Stores text that may be part of the storage, using `buffer`.
    ///
    /// # Safety
    /// See [`VStringLoop`].
    #[inline]
    unsafe fn store_copy(&self, i: isize, text: &[u8], buffer: &mut Vec<u8>) -> Result<()> {
        buffer.clear();
        buffer
            .try_reserve(text.len())
            .map_err(|_| StorageError::Allocate.in_ufunc(self.ufunc))?;
        buffer.extend_from_slice(text);
        // SAFETY: guaranteed by the caller; the text is no longer used.
        unsafe { self.store(i, buffer) }
    }
}

/// Operands after the null handling.
enum Resolved<T> {
    /// The strings to compute the result from.
    Strings(T),
    /// The result is null or, for boolean results, `False`.
    Null,
}

impl<'a> NullPolicy<'a> {
    /// Applies the null handling of a ufunc to the string operands.
    #[inline]
    fn resolve<const N: usize>(
        &self,
        operands: [Option<&'a [u8]>; N],
        action: impl FnOnce(&Self) -> NullAction,
    ) -> Result<Resolved<[&'a [u8]; N]>> {
        if operands.iter().any(Option::is_none) {
            match action(self) {
                NullAction::UseDefault => {}
                NullAction::Null | NullAction::False => return Ok(Resolved::Null),
                NullAction::Fail(error) => return Err(error),
            }
        }
        Ok(Resolved::Strings(operands.map(|s| self.or_default(s))))
    }
}

macro_rules! loops {
    ($(
        $(#[$doc:meta])*
        fn $name:ident($ops:ident) $body:block
    )*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// See [`VStringLoop`].
        pub unsafe fn $name<S: Storage>(
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
            storage: &[Option<&S>],
            nulls: NullPolicy<'_>,
        ) -> Result<()> {
            let $ops = Operands { args, steps, storage, nulls, n: dims[0] };
            // SAFETY: the element accesses are covered by the contract of
            // `VStringLoop`.
            unsafe { $body }
        }
    )*};
}

/// # Safety
/// See [`VStringLoop`].
#[inline]
unsafe fn comparison<S: Storage>(
    ops: Operands<'_, S>,
    op: CompareOp,
    holds: impl Fn(&[u8], &[u8]) -> bool,
) -> Result<()> {
    let ufunc = op.ufunc_name();
    let (a, b) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let out = ops.scalar::<bool>(2);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let operands = [a.load(i)?, b.load(i)?];
            let result = match ops.nulls.resolve(operands, |nulls| nulls.comparison(op))? {
                Resolved::Strings([a, b]) => holds(a, b),
                Resolved::Null => false,
            };
            out.set(i, result);
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
#[inline]
unsafe fn predicate<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    predicate: impl Fn(&[u8]) -> bool,
) -> Result<()> {
    let s = ops.string(0, ufunc);
    let out = ops.scalar::<bool>(1);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let result = match ops
                .nulls
                .resolve([s.load(i)?], |nulls| nulls.predicate(ufunc))?
            {
                Resolved::Strings([s]) => predicate(s),
                Resolved::Null => false,
            };
            out.set(i, result);
        }
    }
    Ok(())
}

/// `minimum` and `maximum`.
///
/// # Safety
/// See [`VStringLoop`].
unsafe fn extremum<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    maximum: bool,
) -> Result<()> {
    let (a, b) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let out = ops.string(2, ufunc);
    let mut buffer = Vec::new();
    let mut result = Ok(());
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let (a_value, b_value) = (a.load(i)?, b.load(i)?);
            let ordering = ops.nulls.compare(a_value, b_value).unwrap_or_else(|error| {
                // The error is set, but the loop goes on.
                result = Err(error);
                std::cmp::Ordering::Equal
            });
            let (in_a, in_b) = (a.at(i) == out.at(i), b.at(i) == out.at(i));
            if ordering.is_eq() && (in_a || in_b) {
                continue;
            }
            let (value, in_place) = if ordering.is_lt() != maximum {
                (a_value, in_a)
            } else {
                (b_value, in_b)
            };
            if !in_place {
                match value {
                    Some(text) => out.store_copy(i, text, &mut buffer)?,
                    None => out.store_null(i)?,
                }
            }
        }
    }
    result
}

/// `multiply`
///
/// # Safety
/// See [`VStringLoop`].
unsafe fn multiply<S: Storage, F: Copy>(
    ops: Operands<'_, S>,
    string: usize,
    factor: usize,
    to_factor: impl Fn(F) -> u64,
) -> Result<()> {
    let s = ops.string(string, "multiply");
    let factor = ops.scalar::<F>(factor);
    let out = ops.string(2, "multiply");
    let mut buffer = Vec::new();
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            match ops.nulls.resolve([s.load(i)?], NullPolicy::multiply)? {
                Resolved::Strings([s]) => {
                    ops::multiply(s, to_factor(factor.get(i)), &mut buffer)?;
                    out.store(i, &buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
#[inline]
unsafe fn find_like<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    function: impl Fn(&[u8], &[u8], i64, i64) -> Result<isize>,
) -> Result<()> {
    let (s, sub) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let (start, end) = (ops.scalar::<i64>(2), ops.scalar::<i64>(3));
    let out = ops.scalar::<isize>(4);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let operands = [s.load(i)?, sub.load(i)?];
            // `NullPolicy::find` never makes the result null.
            if let Resolved::Strings([s, sub]) =
                ops.nulls.resolve(operands, |nulls| nulls.find(ufunc))?
            {
                out.set(i, function(s, sub, start.get(i), end.get(i))?);
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
#[inline]
unsafe fn tailmatch<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    side: Side,
) -> Result<()> {
    let (s, affix) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let (start, end) = (ops.scalar::<i64>(2), ops.scalar::<i64>(3));
    let out = ops.scalar::<bool>(4);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let operands = [s.load(i)?, affix.load(i)?];
            let result = match ops
                .nulls
                .resolve(operands, |nulls| nulls.tailmatch(ufunc))?
            {
                Resolved::Strings([s, affix]) => {
                    ops::tailmatch(s, affix, start.get(i), end.get(i), side)
                }
                Resolved::Null => false,
            };
            out.set(i, result);
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
unsafe fn strip_whitespace<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    strip: Strip,
) -> Result<()> {
    let s = ops.string(0, ufunc);
    let out = ops.string(1, ufunc);
    let mut buffer = Vec::new();
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            match ops
                .nulls
                .resolve([s.load(i)?], NullPolicy::strip_whitespace)?
            {
                Resolved::Strings([s]) => {
                    out.store_copy(i, ops::strip_whitespace(s, strip), &mut buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
unsafe fn strip_chars<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    strip: Strip,
) -> Result<()> {
    let (s, chars) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let out = ops.string(2, ufunc);
    let mut buffer = Vec::new();
    let mut result = Ok(());
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let (s, mut chars) = (s.load(i)?, chars.load(i)?);
            if chars.is_none()
                && ops.nulls.kind() == NullKind::NanLike
                && let NullAction::Fail(error) = ops.nulls.strip_chars(ufunc, true)
            {
                // The error is set, but the loop goes on.
                result = Err(error);
                chars = Some(&[]);
            }
            match ops.nulls.resolve([s, chars], |nulls| {
                nulls.strip_chars(ufunc, chars.is_none())
            })? {
                Resolved::Strings([s, chars]) => {
                    out.store_copy(i, ops::strip_chars(s, chars, strip), &mut buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
    }
    result
}

/// # Safety
/// See [`VStringLoop`].
unsafe fn pad<S: Storage>(ops: Operands<'_, S>, justify: Justify) -> Result<()> {
    let ufunc = ops::pad_ufunc(justify);
    let s = ops.string(0, ufunc);
    let width = ops.scalar::<i64>(1);
    let fill = ops.string(2, ufunc);
    let out = ops.string(3, ufunc);
    let mut buffer = Vec::new();
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let operands = [s.load(i)?, fill.load(i)?];
            match ops.nulls.resolve(operands, |nulls| nulls.pad(ufunc))? {
                Resolved::Strings([s, fill]) => {
                    ops::pad(s, width.get(i), fill, justify, &mut buffer)?;
                    out.store(i, &buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`VStringLoop`].
unsafe fn partition<S: Storage>(
    ops: Operands<'_, S>,
    ufunc: &'static str,
    side: Side,
) -> Result<()> {
    let (s, sep) = (ops.string(0, ufunc), ops.string(1, ufunc));
    let outs = [2, 3, 4].map(|k| ops.string(k, ufunc));
    let mut buffer = Vec::new();
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `VStringLoop`.
        unsafe {
            let operands = [s.load(i)?, sep.load(i)?];
            // `NullPolicy::partition` never makes the results null.
            let Resolved::Strings([s, sep]) = ops
                .nulls
                .resolve(operands, |nulls| nulls.partition(ufunc))?
            else {
                continue;
            };
            let parts = ops::partition(s, sep, side)?;
            // Collect all parts before the first one is stored.
            buffer.clear();
            let size = parts.iter().map(|part| part.len()).sum();
            buffer
                .try_reserve(size)
                .map_err(|_| StorageError::Allocate.in_ufunc(ufunc))?;
            let ends = parts.map(|part| {
                buffer.extend_from_slice(part);
                buffer.len()
            });
            let mut start = 0;
            for (out, end) in outs.iter().zip(ends) {
                out.store(i, &buffer[start..end])?;
                start = end;
            }
        }
    }
    Ok(())
}

loops! {
    /// `equal`: string, string -> bool.
    fn equal_loop(ops) { comparison(ops, CompareOp::Eq, |a, b| a == b) }
    /// `not_equal`: string, string -> bool.
    fn not_equal_loop(ops) { comparison(ops, CompareOp::Ne, |a, b| a != b) }
    /// `less`: string, string -> bool.
    fn less_loop(ops) { comparison(ops, CompareOp::Lt, |a, b| a < b) }
    /// `less_equal`: string, string -> bool.
    fn less_equal_loop(ops) { comparison(ops, CompareOp::Le, |a, b| a <= b) }
    /// `greater`: string, string -> bool.
    fn greater_loop(ops) { comparison(ops, CompareOp::Gt, |a, b| a > b) }
    /// `greater_equal`: string, string -> bool.
    fn greater_equal_loop(ops) { comparison(ops, CompareOp::Ge, |a, b| a >= b) }

    /// `isnan`: string -> bool.
    fn isnan_loop(ops) {
        let s = ops.string(0, "isnan");
        let out = ops.scalar::<bool>(1);
        if ops.nulls.is_nan(true) {
            for i in 0..ops.n {
                out.set(i, s.storage.is_null(s.at(i)));
            }
        } else {
            for i in 0..ops.n {
                out.set(i, false);
            }
        }
        Ok(())
    }

    /// `isalpha`: string -> bool.
    fn isalpha_loop(ops) { predicate(ops, "isalpha", ops::isalpha) }
    /// `isdecimal`: string -> bool.
    fn isdecimal_loop(ops) { predicate(ops, "isdecimal", ops::isdecimal) }
    /// `isdigit`: string -> bool.
    fn isdigit_loop(ops) { predicate(ops, "isdigit", ops::isdigit) }
    /// `isnumeric`: string -> bool.
    fn isnumeric_loop(ops) { predicate(ops, "isnumeric", ops::isnumeric) }
    /// `isspace`: string -> bool.
    fn isspace_loop(ops) { predicate(ops, "isspace", ops::isspace) }
    /// `isalnum`: string -> bool.
    fn isalnum_loop(ops) { predicate(ops, "isalnum", ops::isalnum) }
    /// `istitle`: string -> bool.
    fn istitle_loop(ops) { predicate(ops, "istitle", ops::istitle) }
    /// `isupper`: string -> bool.
    fn isupper_loop(ops) { predicate(ops, "isupper", ops::isupper) }
    /// `islower`: string -> bool.
    fn islower_loop(ops) { predicate(ops, "islower", ops::islower) }

    /// `str_len`: string -> `isize`.
    fn str_len_loop(ops) {
        let s = ops.string(0, "str_len");
        let out = ops.scalar::<isize>(1);
        let mut result = Ok(());
        for i in 0..ops.n {
            match ops.nulls.resolve([s.load(i)?], NullPolicy::str_len) {
                Ok(Resolved::Strings([s])) => out.set(i, ops::str_len(s) as isize),
                Ok(Resolved::Null) => {}
                // The error is set, but the loop goes on.
                Err(error) => result = Err(error),
            }
        }
        result
    }

    /// `minimum`: string, string -> string.
    fn minimum_loop(ops) { extremum(ops, "minimum", false) }
    /// `maximum`: string, string -> string.
    fn maximum_loop(ops) { extremum(ops, "maximum", true) }

    /// `add`: string, string -> string.
    fn add_loop(ops) {
        let (a, b) = (ops.string(0, "add"), ops.string(1, "add"));
        let out = ops.string(2, "add");
        let mut buffer = Vec::new();
        for i in 0..ops.n {
            match ops.nulls.resolve([a.load(i)?, b.load(i)?], NullPolicy::add)? {
                Resolved::Strings([a, b]) => {
                    ops::add(a, b, &mut buffer)?;
                    out.store(i, &buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
        Ok(())
    }

    /// `multiply`: string, `i64` -> string.
    fn multiply_string_i64_loop(ops) { multiply(ops, 0, 1, |f: i64| f.max(0) as u64) }
    /// `multiply`: `i64`, string -> string.
    fn multiply_i64_string_loop(ops) { multiply(ops, 1, 0, |f: i64| f.max(0) as u64) }
    /// `multiply`: string, `u64` -> string.
    fn multiply_string_u64_loop(ops) { multiply(ops, 0, 1, |f: u64| f) }
    /// `multiply`: `u64`, string -> string.
    fn multiply_u64_string_loop(ops) { multiply(ops, 1, 0, |f: u64| f) }

    /// `find`: string, string, `i64`, `i64` -> `isize`.
    fn find_loop(ops) {
        find_like(ops, "find", |s, sub, start, end| Ok(ops::find(s, sub, start, end)))
    }
    /// `rfind`: string, string, `i64`, `i64` -> `isize`.
    fn rfind_loop(ops) {
        find_like(ops, "rfind", |s, sub, start, end| Ok(ops::rfind(s, sub, start, end)))
    }
    /// `index`: string, string, `i64`, `i64` -> `isize`.
    fn index_loop(ops) { find_like(ops, "index", ops::index) }
    /// `rindex`: string, string, `i64`, `i64` -> `isize`.
    fn rindex_loop(ops) { find_like(ops, "rindex", ops::rindex) }
    /// `count`: string, string, `i64`, `i64` -> `isize`.
    fn count_loop(ops) {
        find_like(ops, "count", |s, sub, start, end| Ok(ops::count(s, sub, start, end)))
    }

    /// `startswith`: string, string, `i64`, `i64` -> bool.
    fn startswith_loop(ops) { tailmatch(ops, "startswith", Side::Front) }
    /// `endswith`: string, string, `i64`, `i64` -> bool.
    fn endswith_loop(ops) { tailmatch(ops, "endswith", Side::Back) }

    /// `_lstrip_whitespace`: string -> string.
    fn lstrip_whitespace_loop(ops) { strip_whitespace(ops, "_lstrip_whitespace", Strip::Left) }
    /// `_rstrip_whitespace`: string -> string.
    fn rstrip_whitespace_loop(ops) { strip_whitespace(ops, "_rstrip_whitespace", Strip::Right) }
    /// `_strip_whitespace`: string -> string.
    fn strip_whitespace_loop(ops) { strip_whitespace(ops, "_strip_whitespace", Strip::Both) }
    /// `_lstrip_chars`: string, string -> string.
    fn lstrip_chars_loop(ops) { strip_chars(ops, "_lstrip_chars", Strip::Left) }
    /// `_rstrip_chars`: string, string -> string.
    fn rstrip_chars_loop(ops) { strip_chars(ops, "_rstrip_chars", Strip::Right) }
    /// `_strip_chars`: string, string -> string.
    fn strip_chars_loop(ops) { strip_chars(ops, "_strip_chars", Strip::Both) }

    /// `_replace`: string, string, string, `i64` -> string.
    fn replace_loop(ops) {
        let [s, old, new] = [0, 1, 2].map(|k| ops.string(k, "replace"));
        let count = ops.scalar::<i64>(3);
        let out = ops.string(4, "replace");
        let mut buffer = Vec::new();
        for i in 0..ops.n {
            let operands = [s.load(i)?, old.load(i)?, new.load(i)?];
            let pattern_is_null = operands[1..].contains(&None);
            match ops.nulls.resolve(operands, |nulls| nulls.replace(pattern_is_null))? {
                Resolved::Strings([s, old, new]) => {
                    ops::replace(s, old, new, count.get(i), &mut buffer)?;
                    out.store(i, &buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
        Ok(())
    }

    /// `_expandtabs`: string, `i64` -> string.
    fn expandtabs_loop(ops) {
        let s = ops.string(0, "expandtabs");
        let tabsize = ops.scalar::<i64>(1);
        let out = ops.string(2, "expandtabs");
        let mut buffer = Vec::new();
        for i in 0..ops.n {
            // `NullPolicy::expandtabs` never makes the result null.
            if let Resolved::Strings([s]) =
                ops.nulls.resolve([s.load(i)?], NullPolicy::expandtabs)?
            {
                ops::expandtabs(s, tabsize.get(i), &mut buffer)?;
                out.store(i, &buffer)?;
            }
        }
        Ok(())
    }

    /// `_center`: string, `i64`, string -> string.
    fn center_loop(ops) { pad(ops, Justify::Center) }
    /// `_ljust`: string, `i64`, string -> string.
    fn ljust_loop(ops) { pad(ops, Justify::Left) }
    /// `_rjust`: string, `i64`, string -> string.
    fn rjust_loop(ops) { pad(ops, Justify::Right) }

    /// `_zfill`: string, `i64` -> string.
    fn zfill_loop(ops) {
        let s = ops.string(0, "zfill");
        let width = ops.scalar::<i64>(1);
        let out = ops.string(2, "zfill");
        let mut buffer = Vec::new();
        for i in 0..ops.n {
            match ops.nulls.resolve([s.load(i)?], NullPolicy::zfill)? {
                Resolved::Strings([s]) => {
                    ops::zfill(s, width.get(i), &mut buffer)?;
                    out.store(i, &buffer)?;
                }
                Resolved::Null => out.store_null(i)?,
            }
        }
        Ok(())
    }

    /// `_partition`: string, string -> string, string, string.
    fn partition_loop(ops) { partition(ops, "_partition", Side::Front) }
    /// `_rpartition`: string, string -> string, string, string.
    fn rpartition_loop(ops) { partition(ops, "_rpartition", Side::Back) }

    /// `_slice`: string, `isize`, `isize`, `isize` -> string.
    fn slice_loop(ops) {
        let s = ops.string(0, "slice");
        let [start, stop, step] = [1, 2, 3].map(|k| ops.scalar::<isize>(k));
        let out = ops.string(4, "slice");
        let mut offsets = Vec::new();
        let mut buffer = Vec::new();
        for i in 0..ops.n {
            // A zero step is noticed before a null string.
            let step = step.get(i);
            if step == 0 {
                return Err(crate::strings::ops::zero_step());
            }
            // `NullPolicy::slice` never makes the result null.
            if let Resolved::Strings([s]) = ops.nulls.resolve([s.load(i)?], NullPolicy::slice)? {
                ops::slice(s, start.get(i), stop.get(i), step, &mut offsets, &mut buffer)?;
                out.store(i, &buffer)?;
            }
        }
        Ok(())
    }
}

/// How the dtype instances of the string outputs of a loop are chosen: the
/// `resolve_descriptors` functions of `stringdtype_ufuncs.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputRule {
    /// There are no string outputs.
    NoStrings,
    /// An output that was passed is used as it is.  Otherwise there is a new
    /// instance with the `na_object` that the string inputs have in common (see
    /// [`super::nulls::incompatible_nulls`]) and that coerces if all of them do.
    New,
    /// Like `New`, but passing `out` is an error.
    NewWithoutOut,
}

/// One loop of a string ufunc.
pub struct VStringLoopSpec<S> {
    /// Name of the ufunc in `numpy._core.umath`.
    pub ufunc: &'static str,
    /// Number of inputs.
    pub nin: usize,
    /// The operands, inputs first.
    pub operands: &'static [OperandKind],
    /// The dtype instances of the outputs.
    pub outputs: OutputRule,
    /// The loop.
    pub inner_loop: VStringLoop<S>,
}

impl<S> Clone for VStringLoopSpec<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for VStringLoopSpec<S> {}

impl<S> VStringLoopSpec<S> {
    /// Name of the ArrayMethod.
    pub fn method(&self) -> String {
        format!("string_{}", self.ufunc)
    }

    /// Checks the rule for passing outputs.
    pub fn check_out(&self, out_given: bool) -> Result<()> {
        if out_given && self.outputs == OutputRule::NewWithoutOut {
            return Err(Error::type_error(format!(
                "The StringDType '{}' ufunc does not currently support the 'out' keyword",
                self.method()
            )));
        }
        Ok(())
    }
}

/// All loops that `init_stringdtype_ufuncs` registers, in the same order.
pub fn loop_specs<S: Storage>() -> Vec<VStringLoopSpec<S>> {
    use OperandKind::{Bool, Int64, Intp, UInt64, VString as T};
    use OutputRule::{New, NewWithoutOut, NoStrings};

    fn spec<S>(
        ufunc: &'static str,
        nin: usize,
        operands: &'static [OperandKind],
        outputs: OutputRule,
        inner_loop: VStringLoop<S>,
    ) -> VStringLoopSpec<S> {
        VStringLoopSpec {
            ufunc,
            nin,
            operands,
            outputs,
            inner_loop,
        }
    }

    const COMPARISON: &[OperandKind] = &[T, T, Bool];
    const PREDICATE: &[OperandKind] = &[T, Bool];
    const FIND: &[OperandKind] = &[T, T, Int64, Int64, Intp];
    const TAILMATCH: &[OperandKind] = &[T, T, Int64, Int64, Bool];
    const UNARY: &[OperandKind] = &[T, T];
    const BINARY: &[OperandKind] = &[T, T, T];
    const WITH_INT: &[OperandKind] = &[T, Int64, T];
    const PAD: &[OperandKind] = &[T, Int64, T, T];
    const PARTITION: &[OperandKind] = &[T, T, T, T, T];

    vec![
        spec("equal", 2, COMPARISON, NoStrings, equal_loop),
        spec("not_equal", 2, COMPARISON, NoStrings, not_equal_loop),
        spec("less", 2, COMPARISON, NoStrings, less_loop),
        spec("less_equal", 2, COMPARISON, NoStrings, less_equal_loop),
        spec(
            "greater_equal",
            2,
            COMPARISON,
            NoStrings,
            greater_equal_loop,
        ),
        spec("greater", 2, COMPARISON, NoStrings, greater_loop),
        spec("isnan", 1, PREDICATE, NoStrings, isnan_loop),
        spec("isalpha", 1, PREDICATE, NoStrings, isalpha_loop),
        spec("isdecimal", 1, PREDICATE, NoStrings, isdecimal_loop),
        spec("isdigit", 1, PREDICATE, NoStrings, isdigit_loop),
        spec("isnumeric", 1, PREDICATE, NoStrings, isnumeric_loop),
        spec("isspace", 1, PREDICATE, NoStrings, isspace_loop),
        spec("isalnum", 1, PREDICATE, NoStrings, isalnum_loop),
        spec("istitle", 1, PREDICATE, NoStrings, istitle_loop),
        spec("isupper", 1, PREDICATE, NoStrings, isupper_loop),
        spec("islower", 1, PREDICATE, NoStrings, islower_loop),
        spec("str_len", 1, &[T, Intp], NoStrings, str_len_loop),
        spec("minimum", 2, BINARY, New, minimum_loop),
        spec("maximum", 2, BINARY, New, maximum_loop),
        spec("add", 2, BINARY, New, add_loop),
        spec("multiply", 2, WITH_INT, New, multiply_string_i64_loop),
        spec("multiply", 2, &[Int64, T, T], New, multiply_i64_string_loop),
        spec(
            "multiply",
            2,
            &[T, UInt64, T],
            New,
            multiply_string_u64_loop,
        ),
        spec(
            "multiply",
            2,
            &[UInt64, T, T],
            New,
            multiply_u64_string_loop,
        ),
        spec("find", 4, FIND, NoStrings, find_loop),
        spec("rfind", 4, FIND, NoStrings, rfind_loop),
        spec("index", 4, FIND, NoStrings, index_loop),
        spec("rindex", 4, FIND, NoStrings, rindex_loop),
        spec("count", 4, FIND, NoStrings, count_loop),
        spec("startswith", 4, TAILMATCH, NoStrings, startswith_loop),
        spec("endswith", 4, TAILMATCH, NoStrings, endswith_loop),
        spec("_lstrip_whitespace", 1, UNARY, New, lstrip_whitespace_loop),
        spec("_rstrip_whitespace", 1, UNARY, New, rstrip_whitespace_loop),
        spec("_strip_whitespace", 1, UNARY, New, strip_whitespace_loop),
        spec("_lstrip_chars", 2, BINARY, New, lstrip_chars_loop),
        spec("_rstrip_chars", 2, BINARY, New, rstrip_chars_loop),
        spec("_strip_chars", 2, BINARY, New, strip_chars_loop),
        spec("_replace", 4, &[T, T, T, Int64, T], New, replace_loop),
        spec("_expandtabs", 2, WITH_INT, New, expandtabs_loop),
        spec("_center", 3, PAD, New, center_loop),
        spec("_ljust", 3, PAD, New, ljust_loop),
        spec("_rjust", 3, PAD, New, rjust_loop),
        spec("_zfill", 2, WITH_INT, New, zfill_loop),
        spec("_partition", 2, PARTITION, NewWithoutOut, partition_loop),
        spec("_rpartition", 2, PARTITION, NewWithoutOut, rpartition_loop),
        spec(
            "_slice",
            4,
            &[T, Intp, Intp, Intp, T],
            NewWithoutOut,
            slice_loop,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// Elements that hold up to seven bytes, the last byte being the size.
    /// 0xFF stands for null, 0xFE for an element that cannot be loaded and 0xFD
    /// for one that cannot be freed.
    #[derive(Default)]
    struct Inline {
        stored: Cell<usize>,
    }

    // SAFETY: the storage does not own anything.
    unsafe impl Storage for Inline {
        unsafe fn load(&self, element: *const u8) -> Result<Option<&[u8]>, StorageError> {
            // SAFETY: elements have eight bytes.
            let bytes = unsafe { &*element.cast::<[u8; 8]>() };
            match bytes[7] {
                0xFF => Ok(None),
                0xFE => Err(StorageError::Load),
                size => Ok(Some(&bytes[..usize::from(size)])),
            }
        }

        unsafe fn store(&self, element: *mut u8, text: &[u8]) -> Result<(), StorageError> {
            // SAFETY: as above, and `text` is not part of an element.
            let bytes = unsafe { &mut *element.cast::<[u8; 8]>() };
            if bytes[7] == 0xFD {
                return Err(StorageError::Free);
            }
            let place = bytes[..7]
                .get_mut(..text.len())
                .ok_or(StorageError::Allocate)?;
            place.copy_from_slice(text);
            bytes[7] = text.len() as u8;
            self.stored.set(self.stored.get() + 1);
            Ok(())
        }

        unsafe fn store_null(&self, element: *mut u8) -> Result<(), StorageError> {
            // SAFETY: as above.
            unsafe { element.add(7).write(0xFF) };
            Ok(())
        }
    }

    fn text(s: &str) -> [u8; 8] {
        let mut element = [0; 8];
        element[..s.len()].copy_from_slice(s.as_bytes());
        element[7] = s.len() as u8;
        element
    }

    const NULL: [u8; 8] = [0xFF; 8];
    const BROKEN: [u8; 8] = [0xFE; 8];
    const STUCK: [u8; 8] = [0xFD; 8];

    /// Adds strings and returns the outputs.
    fn add(
        a: &[[u8; 8]],
        b: &[[u8; 8]],
        out: [u8; 8],
        nulls: NullPolicy<'_>,
    ) -> (Vec<[u8; 8]>, usize, Result<()>) {
        let mut out = vec![out; a.len()];
        let args = [
            a.as_ptr().cast::<u8>().cast_mut(),
            b.as_ptr().cast::<u8>().cast_mut(),
            out.as_mut_ptr().cast(),
        ];
        let storage = Inline::default();
        // SAFETY: arrays of `n` elements of this storage.
        let result = unsafe {
            add_loop(
                &args,
                &[a.len() as isize],
                &[8; 3],
                &[Some(&storage); 3],
                nulls,
            )
        };
        (out, storage.stored.get(), result)
    }

    #[test]
    fn any_storage_works() {
        let (out, stored, result) = add(
            &[text("a"), NULL, text("")],
            &[text("bc"), text("d"), text("e")],
            text("old"),
            NullPolicy::NAN_LIKE,
        );
        assert_eq!(result, Ok(()));
        assert_eq!(out[0][..2], *b"ab");
        assert_eq!((out[0][7], out[1], out[2][7]), (3, text_null(b"old"), 1));
        assert_eq!(stored, 2);
    }

    /// An element that became null keeps its other bytes.
    fn text_null(old: &[u8]) -> [u8; 8] {
        let mut element = [0; 8];
        element[..old.len()].copy_from_slice(old);
        element[7] = 0xFF;
        element
    }

    #[test]
    fn errors_name_the_ufunc() {
        let message = |a, b, out| {
            let (_, _, result) = add(&[a], &[b], out, NullPolicy::OTHER);
            result.unwrap_err().to_string()
        };
        let (a, old) = (text("abcd"), text("old"));
        assert_eq!(
            message(BROKEN, a, old),
            "MemoryError: Failed to load string in add"
        );
        assert_eq!(
            message(a, a, old),
            "MemoryError: Failed to allocate string in add"
        );
        assert_eq!(
            message(a, text(""), STUCK),
            "MemoryError: Failed to deallocate string in add"
        );
        assert_eq!(
            message(a, NULL, old),
            "ValueError: Cannot add null that is not a nan-like value"
        );
    }

    #[test]
    fn loops_stop_at_the_first_error() {
        let (a, x) = (text("a"), text("x"));
        let (out, stored, result) = add(&[a, NULL, a], &[x; 3], text("old"), NullPolicy::OTHER);
        assert!(result.is_err());
        assert_eq!(stored, 1);
        assert_eq!(out[2], text("old"));
    }

    #[test]
    fn some_loops_go_on_after_an_error() {
        // `str_len` leaves out the element.
        let s = [text("a"), NULL, text("abc")];
        let mut len = [-1isize; 3];
        let args = [s.as_ptr().cast::<u8>().cast_mut(), len.as_mut_ptr().cast()];
        let storage = Inline::default();
        // SAFETY: arrays of three elements.
        let result = unsafe {
            str_len_loop(
                &args,
                &[3],
                &[8, 8],
                &[Some(&storage), None],
                NullPolicy::UNSET,
            )
        };
        let error = result.unwrap_err();
        assert_eq!(error.message(), "The length of a null string is undefined");
        assert_eq!(len, [1, -1, 3]);
    }

    #[test]
    fn empty_calls() {
        for spec in loop_specs::<Inline>() {
            let k = spec.operands.len();
            let args = vec![std::ptr::dangling_mut(); k];
            let storage = Inline::default();
            // SAFETY: there are no elements.
            unsafe {
                (spec.inner_loop)(
                    &args,
                    &[0],
                    &vec![0; k],
                    &vec![Some(&storage); k],
                    NullPolicy::OTHER,
                )
            }
            .unwrap();
        }
    }
}
