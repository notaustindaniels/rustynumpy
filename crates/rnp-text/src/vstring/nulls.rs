//! How StringDType's ufuncs treat null strings: the null branches of the loops
//! in `_core/src/umath/stringdtype_ufuncs.cpp`, and `_compare` and `nonzero`
//! of `_core/src/multiarray/stringdtype/dtype.c`.
//!
//! What a null means depends on the `na_object` of the dtype, see
//! [`NullKind`], and on the ufunc.  The methods of [`NullPolicy`] tell what
//! has to happen when at least one operand of a ufunc is null.

use std::cmp::Ordering;

use crate::error::{Error, Result};
use crate::strings::loops::CompareOp;

/// The kinds of `na_object` that NumPy distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NullKind {
    /// No `na_object` was given.  Nulls count as empty strings.
    #[default]
    Unset,
    /// A value that is not equal to itself, or whose comparison has no truth
    /// value: `float("nan")`, `pandas.NA`.
    NanLike,
    /// A string.  Nulls behave like that string.
    String,
    /// Any other object, for example `None`.  Most operations fail.
    Other,
}

/// The null handling of a StringDType instance: `na_object`, `has_nan_na`,
/// `has_string_na` and `default_string` of `PyArray_StringDTypeObject`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NullPolicy<'a> {
    kind: NullKind,
    default_string: &'a [u8],
}

/// What to do with an element that has null operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NullAction {
    /// Compute the result as usual, using [`NullPolicy::default_string`] for
    /// the null operands.
    UseDefault,
    /// The result is null.
    Null,
    /// The result is `False`.
    False,
    /// The ufunc fails.
    Fail(Error),
}
use NullAction::{Fail, False, Null, UseDefault};

impl<'a> NullPolicy<'a> {
    /// The policy without an `na_object`.
    pub const UNSET: NullPolicy<'static> = NullPolicy::without_string(NullKind::Unset);
    /// The policy for NaN-like values.
    pub const NAN_LIKE: NullPolicy<'static> = NullPolicy::without_string(NullKind::NanLike);
    /// The policy for objects that are neither strings nor NaN-like.
    pub const OTHER: NullPolicy<'static> = NullPolicy::without_string(NullKind::Other);

    const fn without_string(kind: NullKind) -> NullPolicy<'static> {
        NullPolicy {
            kind,
            default_string: &[],
        }
    }

    /// The policy for a string.
    pub const fn string(value: &'a [u8]) -> Self {
        NullPolicy {
            kind: NullKind::String,
            default_string: value,
        }
    }

    /// The kind of `na_object`.
    #[inline]
    pub fn kind(&self) -> NullKind {
        self.kind
    }

    /// What nulls are replaced with if they are treated as strings.
    #[inline]
    pub fn default_string(&self) -> &'a [u8] {
        self.default_string
    }

    /// The policy of an operation with several string operands: the first one
    /// with an `na_object`, if any (`stringdtype_effective_na_descr`).
    ///
    /// The `na_object`s have to be compatible, which the caller checks.
    pub fn effective(operands: impl IntoIterator<Item = Self>) -> Self {
        operands
            .into_iter()
            .find(|policy| policy.kind != NullKind::Unset)
            .unwrap_or_default()
    }

    /// `has_string_na || !has_null`
    #[inline]
    fn like_string(&self) -> bool {
        matches!(self.kind, NullKind::Unset | NullKind::String)
    }

    /// Replaces null by the default string.
    #[inline]
    pub fn or_default<'s>(&self, value: Option<&'s [u8]>) -> &'s [u8]
    where
        'a: 's,
    {
        value.unwrap_or(self.default_string)
    }

    /// Nulls that propagate if they are NaN-like.
    #[inline]
    fn propagate(&self, error: impl FnOnce() -> Error) -> NullAction {
        match self.kind {
            NullKind::NanLike => Null,
            NullKind::Unset | NullKind::String => UseDefault,
            NullKind::Other => Fail(error()),
        }
    }

    /// `add`
    pub fn add(&self) -> NullAction {
        self.propagate(|| Error::value("Cannot add null that is not a nan-like value"))
    }

    /// `multiply`
    pub fn multiply(&self) -> NullAction {
        self.propagate(|| Error::type_error("Cannot multiply null that is not a nan-like value"))
    }

    /// `_center`, `_ljust` and `_rjust`; `ufunc` is the name.
    pub fn pad(&self, ufunc: &str) -> NullAction {
        self.propagate(|| {
            Error::value(format!(
                "Cannot {ufunc} null that is not a nan-like value"
            ))
        })
    }

    /// `_zfill`
    pub fn zfill(&self) -> NullAction {
        self.propagate(|| {
            Error::type_error("Cannot zfill null string that is not a nan-like value")
        })
    }

    /// `_lstrip_whitespace`, `_rstrip_whitespace` and `_strip_whitespace`.
    pub fn strip_whitespace(&self) -> NullAction {
        self.propagate(|| {
            Error::value("Can only strip null values that are strings or NaN-like values")
        })
    }

    /// `_lstrip_chars`, `_rstrip_chars` and `_strip_chars`; `ufunc` is the
    /// name.
    ///
    /// NumPy does not stop when NaN-like `chars` are an error: the result for
    /// such an element is `s`, and the exception is raised at the end.
    pub fn strip_chars(&self, ufunc: &str, chars_is_null: bool) -> NullAction {
        if self.kind == NullKind::NanLike && chars_is_null {
            return Fail(Error::value(format!(
                "Cannot use a null string that is not a string as the {ufunc} delimiter"
            )));
        }
        self.strip_whitespace()
    }

    /// The six comparison ufuncs.
    ///
    /// Comparisons with NaN-like nulls are false, including `!=`.  `==` and
    /// `!=` treat other nulls like empty strings, so that null and the empty
    /// string are equal.
    pub fn comparison(&self, op: CompareOp) -> NullAction {
        match self.kind {
            NullKind::NanLike => False,
            NullKind::Unset | NullKind::String => UseDefault,
            NullKind::Other if matches!(op, CompareOp::Eq | CompareOp::Ne) => UseDefault,
            NullKind::Other => Fail(neither_nan_nor_string(op.ufunc_name())),
        }
    }

    /// `isalpha`, `isdecimal`, `isdigit`, `isnumeric`, `isspace`, `isalnum`,
    /// `istitle`, `isupper` and `islower`; `ufunc` is the name.
    pub fn predicate(&self, ufunc: &str) -> NullAction {
        match self.kind {
            NullKind::NanLike => False,
            NullKind::String => UseDefault,
            NullKind::Unset | NullKind::Other => Fail(Error::value(format!(
                "Cannot use the {ufunc} function with a null that is not a nan-like value"
            ))),
        }
    }

    /// `str_len`
    ///
    /// NumPy does not stop at an error.  It leaves out the element and raises
    /// the exception at the end.
    pub fn str_len(&self) -> NullAction {
        match self.kind {
            NullKind::String => UseDefault,
            _ => Fail(Error::value("The length of a null string is undefined")),
        }
    }

    /// `find`, `rfind`, `index`, `rindex` and `count`; `ufunc` is the name.
    pub fn find(&self, ufunc: &str) -> NullAction {
        if self.like_string() {
            return UseDefault;
        }
        Fail(Error::value(format!(
            "'{ufunc}' not supported for null values that are not strings."
        )))
    }

    /// `startswith` and `endswith`; `ufunc` is the name.
    pub fn tailmatch(&self, ufunc: &str) -> NullAction {
        match self.kind {
            NullKind::NanLike => False,
            NullKind::Unset | NullKind::String => UseDefault,
            NullKind::Other => Fail(neither_nan_nor_string(ufunc)),
        }
    }

    /// `_replace`; `pattern_is_null` tells whether the search pattern or the
    /// replacement is null.
    pub fn replace(&self, pattern_is_null: bool) -> NullAction {
        if self.like_string() {
            UseDefault
        } else if pattern_is_null {
            Fail(Error::value(
                "Null values are not supported as search patterns or \
                 replacement strings for replace",
            ))
        } else if self.kind == NullKind::NanLike {
            Null
        } else {
            Fail(Error::value(
                "Only string or NaN-like null strings can be used as search \
                 strings for replace",
            ))
        }
    }

    /// `_expandtabs`
    pub fn expandtabs(&self) -> NullAction {
        match self.kind {
            NullKind::String => UseDefault,
            _ => Fail(Error::value(
                "Null values are not supported arguments for expandtabs",
            )),
        }
    }

    /// `_partition` and `_rpartition`; `ufunc` is the name.
    pub fn partition(&self, ufunc: &str) -> NullAction {
        match self.kind {
            NullKind::String => UseDefault,
            _ => Fail(Error::value(format!(
                "Null values are not supported in {ufunc}"
            ))),
        }
    }

    /// `_slice`, which never accepts nulls.
    pub fn slice(&self) -> NullAction {
        Fail(Error::type_error("Cannot slice null string"))
    }

    /// `isnan`
    #[inline]
    pub fn is_nan(&self, is_null: bool) -> bool {
        is_null && self.kind == NullKind::NanLike
    }

    /// Truth value of an element (`nonzero`).  NaN-like values are true, as in
    /// Python.
    #[inline]
    pub fn is_truthy(&self, value: Option<&[u8]>) -> bool {
        match value {
            Some(text) => !text.is_empty(),
            None => self.kind == NullKind::NanLike,
        }
    }

    /// The order used by sorting, searching, `minimum` and `maximum`
    /// (`_compare`).
    ///
    /// NaN-like values are larger than all strings.  Of two of them, the first
    /// one is larger.
    #[inline]
    pub fn compare(&self, a: Option<&[u8]>, b: Option<&[u8]>) -> Result<Ordering> {
        if let (Some(a), Some(b)) = (a, b) {
            return Ok(a.cmp(b));
        }
        match self.kind {
            NullKind::NanLike if a.is_none() => Ok(Ordering::Greater),
            NullKind::NanLike => Ok(Ordering::Less),
            NullKind::Unset | NullKind::String => Ok(self.or_default(a).cmp(self.or_default(b))),
            NullKind::Other => Err(Error::value(
                "Cannot compare null that is not a nan-like value",
            )),
        }
    }
}

#[cold]
fn neither_nan_nor_string(ufunc: &str) -> Error {
    Error::value(format!(
        "'{ufunc}' not supported for null values that are not nan-like or strings."
    ))
}

/// Error for operands whose `na_object`s do not go together
/// (`stringdtype_compatible_na`), given their `repr`s.
pub fn incompatible_nulls(repr1: &str, repr2: &str) -> Error {
    Error::type_error(format!(
        "Cannot find a compatible null string value for null strings '{repr1}' and '{repr2}'"
    ))
}
