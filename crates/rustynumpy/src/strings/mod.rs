//! `np.strings`: functions for arrays of strings.
//!
//! They take arrays of all three kinds of strings, `U`, `S` and [`DType::string`], and Rust
//! strings and lists of them. The result has the same kind as the first argument, and its elements
//! are as long as necessary.
//!
//! ```
//! use rustynumpy as np;
//!
//! let names = np::strings::strip(["  ada lovelace", "alan turing ", "grace hopper"], ())?;
//! let names = np::strings::partition(np::strings::title(&names)?, " ")?;
//! assert_eq!(names.after, ["Lovelace", "Turing", "Hopper"]);
//! assert_eq!(np::strings::str_len(&names.before)?, [3, 4, 5]);
//!
//! let initials = np::strings::slice(&names.before, 1)?;
//! let labels = np::strings::mod_("%s. %s", (&initials, &names.after))?;
//! assert_eq!(labels, ["A. Lovelace", "A. Turing", "G. Hopper"]);
//! # Ok::<(), np::Error>(())
//! ```

mod codecs;
mod percent;
mod translate;

pub use crate::ufunc::functions::{
    add, equal, greater, greater_equal, less, less_equal, not_equal,
};
pub use codecs::{Codec, Encoding, OnError, decode, encode};
pub(crate) use percent::format_rows;
pub use percent::{Values, mod_};
pub use translate::{Table, maketrans, translate};

use crate::args::{Index, Item, Number, Operand, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Call, DType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::strings::CaseMethod;
use rustynumpy_core::ufunc::{Ufunc, registry};
use rustynumpy_core::{Error, dims::Dims};
use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

fn ufunc(name: &str) -> &'static Ufunc {
    registry::get(name).expect("the engine has this ufunc")
}

/// The result of a ufunc whose dtype follows from its operands.
fn call(name: &str, operands: &[Operand<'_>]) -> engine::Result<Array> {
    let mut results = calls::ufunc(ufunc(name), operands)?;
    Ok(results.pop().expect("there is one result"))
}

/// The result of a ufunc for fixed-width strings, which wants to know their length before:
/// that of the longest one in `lengths`.
fn call_with_length(
    name: &str,
    operands: &[Operand<'_>],
    shape: &Dims,
    a: &ArrayView<'_>,
    lengths: &Array,
) -> engine::Result<Array> {
    // Strings of length 0 only exist in the fields of a struct.
    let dtype = with_length(a, longest(lengths)?.max(1))?;
    let mut result = Array::zeroed(shape, &dtype)?;
    let target = result.elements_mut()?;
    calls::ufunc_into(ufunc(name), operands, &mut [target], &Call::default())?;
    Ok(result)
}

/// The largest element of an array of integers. NumPy fails here if there are no strings.
fn longest(lengths: &Array) -> engine::Result<i64> {
    lengths.max(())?.only_item()
}

/// The dtype of strings of the same kind with another length.
fn with_length(a: &ArrayView<'_>, length: i64) -> engine::Result<DType> {
    let kind = match a.dtype().kind() {
        Kind::Bytes => 'S',
        _ => 'U',
    };
    Ok(crate::dtype(&format!("{kind}{length}"))?)
}

fn str_len_of(a: &ArrayView<'_>) -> engine::Result<Array> {
    call("str_len", &[a.operand()])
}

/// Another argument as strings of the same kind as `a`.
///
/// NumPy converts them to the dtype of `a`, which cuts them off if they are longer.
fn like<'x>(a: &ArrayView<'_>, x: &'x ArrayView<'_>) -> engine::Result<ArrayView<'x>> {
    let kind = a.dtype().kind();
    if kind == x.dtype().kind() {
        return Ok(x.view());
    }
    match kind {
        Kind::Bytes => Ok(x.cast_to(&engine::DType::bytes(0))?.into()),
        Kind::Str => Ok(x.cast_to(&engine::DType::unicode(0))?.into()),
        Kind::String => Ok(x.cast_to(a.dtype().engine())?.into()),
        // The function will complain about it.
        _ => Ok(x.view()),
    }
}

/// Whether a function works with strings of any length, whose arrays need no other dtype if these
/// get longer.
fn has_any_length(operands: &[&ArrayView<'_>]) -> engine::Result<bool> {
    let operands: Vec<_> = operands.iter().map(|array| array.operand()).collect();
    Ok(calls::result_type(&operands)?.kind() == Kind::String)
}

/// Refuses numbers that are no integers.
fn check_integers(x: &ArrayView<'_>, name: &str) -> engine::Result<()> {
    match x.dtype().kind().is_integer() {
        true => Ok(()),
        false => Err(Error::type_(format!(
            "unsupported type {} for operand '{name}'",
            x.dtype()
        ))),
    }
}

macro_rules! tests {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If these are no strings.
        #[track_caller]
        pub fn $name(a: impl ArrayLike) -> Result<Array> {
            Ok(call(stringify!($name), &[a.operand()])?)
        }
    )*};
}

tests! {
    /// `np.strings.isalnum(x)`: whether all characters are letters or digits, and there is at
    /// least one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isalnum(["abc", "a1", "a b", ""])?, [true, true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isalnum;
    /// `np.strings.isalpha(x)`: whether all characters are letters, and there is at least one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isalpha(["abc", "é", "a1", ""])?, [true, true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isalpha;
    /// `np.strings.isdecimal(x)`: whether all characters are decimal digits, also those of other
    /// scripts, and there is at least one. Not for byte strings.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isdecimal(["12", "٣", "1.5", "2²"])?, [true, true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isdecimal;
    /// `np.strings.isdigit(x)`: whether all characters are digits, including superscripts and
    /// the like, and there is at least one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isdigit(["12", "2²", "1.5", "-1"])?, [true, true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isdigit;
    /// `np.strings.islower(x)`: whether there are letters, and all of them are lowercase.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::islower(["abc 1", "Abc", "1"])?, [true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    islower;
    /// `np.strings.isnumeric(x)`: whether all characters are numbers, including fractions and
    /// the like, and there is at least one. Not for byte strings.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isnumeric(["12", "½", "五", "1.5"])?, [true, true, true, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isnumeric;
    /// `np.strings.isspace(x)`: whether all characters are whitespace, and there is at least one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isspace([" \t", "a ", ""])?, [true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isspace;
    /// `np.strings.istitle(x)`: whether every word begins with an uppercase letter, and has only
    /// lowercase ones after it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::istitle(["Numpy In Rust", "NumPy"])?, [true, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    istitle;
    /// `np.strings.isupper(x)`: whether there are letters, and all of them are uppercase.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::isupper(["ABC 1", "Abc", "1"])?, [true, false, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    isupper;
    /// `np.strings.str_len(x)`: the number of characters, or of bytes in byte strings.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::str_len(["Grace", "Zoë", ""])?, [5, 3, 0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    str_len;
}

/// `np.strings.multiply(a, i)`: repeats each string.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::strings::multiply(["ab", "-"], 3)?, ["ababab", "---"]);
/// assert_eq!(np::strings::multiply("*", [1, 2, 3])?, ["*", "**", "***"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Negative numbers count as 0.
///
/// # Errors
/// If these are no strings and integers, the shapes do not fit together, or the result is too
/// long.
#[track_caller]
pub fn multiply(a: impl ArrayLike, i: impl ArrayLike) -> Result<Array> {
    Ok(repeated(&a.asarray(), &i.asarray())?)
}

fn repeated(a: &ArrayView<'_>, i: &ArrayView<'_>) -> engine::Result<Array> {
    check_integers(i, "i")?;
    let i = crate::maximum(i, 0)?;
    if a.dtype().kind() == Kind::String {
        return call("multiply", &[a.operand(), i.operand()]);
    }
    let lengths = str_len_of(a)?;
    let limit = crate::divide(i64::MAX, crate::maximum(&i, 1)?)?;
    if crate::greater(&lengths, limit)?.any(())?.truth()? {
        return Err(Error::overflow("Overflow encountered in string multiply"));
    }
    let lengths = crate::multiply(lengths, &i)?;
    let shape = lengths.raw().shape.clone();
    call_with_length("multiply", &[a.operand(), i.operand()], &shape, a, &lengths)
}

options! {
    /// Where to look, for functions like [`find`] and [`count`]. Both ends mean the same as in a
    /// slice: negative ones count from the end.
    ///
    /// Instead of `StartEnd::new().start(2).end(5)`, functions accept the range `2..5` or the tuple
    /// `(2, 5)`, and `2` or `2..` for the start alone. All of these may be arrays with one number
    /// for each string.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let files = ["a.tar.gz", "b.txt"];
    /// assert_eq!(np::strings::find(files, ".", ())?, [1, 1]);
    /// assert_eq!(np::strings::find(files, ".", 2)?, [5, -1]);
    /// assert_eq!(np::strings::count(files, ".", ..-3)?, [1, 1]);
    /// assert_eq!(np::strings::find(files, "t", ([3, 2], [5, 4]))?, [-1, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    StartEnd from array(start) {
        /// `start=`: the first character to look at.
        start: array;
        /// `end=`: the character before which to stop.
        end: array;
    }
}

impl<A: ArrayLike, B: ArrayLike> From<(A, B)> for StartEnd {
    fn from((start, end): (A, B)) -> StartEnd {
        StartEnd::new().start(start).end(end)
    }
}

impl<A: ArrayLike> From<Range<A>> for StartEnd {
    fn from(range: Range<A>) -> StartEnd {
        StartEnd::from((range.start, range.end))
    }
}

impl<A: ArrayLike> From<RangeFrom<A>> for StartEnd {
    fn from(range: RangeFrom<A>) -> StartEnd {
        StartEnd::new().start(range.start)
    }
}

impl<A: ArrayLike> From<RangeTo<A>> for StartEnd {
    fn from(range: RangeTo<A>) -> StartEnd {
        StartEnd::new().end(range.end)
    }
}

/// `ufunc(a, x, start, end)`
fn search(
    name: &str,
    a: &impl ArrayLike,
    x: &impl ArrayLike,
    options: &StartEnd,
) -> engine::Result<Array> {
    let given = |bound: &'_ Option<Array>, default: i64| match bound {
        Some(bound) => Operand::View(bound.0.clone()),
        None => Operand::Number(Number::Int(default.into())),
    };
    let (start, end) = (given(&options.start, 0), given(&options.end, i64::MAX));
    call(name, &[a.operand(), x.operand(), start, end])
}

macro_rules! searches {
    ($($(#[$doc:meta])* $name:ident($x:ident);)*) => {$(
        $(#[$doc])*
        #[track_caller]
        pub fn $name(
            a: impl ArrayLike,
            $x: impl ArrayLike,
            options: impl Into<StartEnd>,
        ) -> Result<Array> {
            Ok(search(stringify!($name), &a, &$x, &options.into())?)
        }
    )*};
}

searches! {
    /// `np.strings.find(a, sub, start, end)`: where another string begins in each string for the
    /// first time, or -1.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array(["banana", "cherry"]);
    /// assert_eq!(np::strings::find(&a, "an", ())?, [1, -1]);
    /// assert_eq!(np::strings::find(&a, "an", 2)?, [3, -1]);
    /// assert_eq!(np::strings::find(&a, ["na", "r"], 0..4)?, [2, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no strings, or the shapes do not fit together.
    find(sub);
    /// `np.strings.rfind(a, sub, start, end)`: where another string begins in each string for the
    /// last time, or -1.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::rfind(["banana", "cherry"], "an", ())?, [3, -1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no strings, or the shapes do not fit together.
    rfind(sub);
    /// `np.strings.index(a, sub, start, end)`: like [`find`], but it fails if one of the strings
    /// does not contain the other one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::index(["key=1", "k=2"], "=", ())?, [3, 1]);
    /// assert!(np::strings::index(["key=1", "k"], "=", ()).is_err());
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a string is not found, these are no strings, or the shapes do not fit together.
    index(sub);
    /// `np.strings.rindex(a, sub, start, end)`: like [`rfind`], but it fails if one of the strings
    /// does not contain the other one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::rindex(["usr/lib/x", "etc/y"], "/", ())?, [7, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a string is not found, these are no strings, or the shapes do not fit together.
    rindex(sub);
    /// `np.strings.count(a, sub, start, end)`: how often another string is in each string. What
    /// overlaps only counts once.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::count(["banana", "aaaa"], "aa", ())?, [0, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no strings, or the shapes do not fit together.
    count(sub);
    /// `np.strings.startswith(a, prefix, start, end)`: whether each string begins with another one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array(["test_a", "main", "test_b"]);
    /// assert_eq!(a.get(np::strings::startswith(&a, "test_", ())?)?, ["test_a", "test_b"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no strings, or the shapes do not fit together.
    startswith(prefix);
    /// `np.strings.endswith(a, suffix, start, end)`: whether each string ends with another one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::endswith(["a.rs", "b.py"], ".rs", ())?, [true, false]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no strings, or the shapes do not fit together.
    endswith(suffix);
}

options! {
    /// The characters that [`strip`], [`lstrip`] and [`rstrip`] remove. They can be given directly.
    Strip from array(chars) {
        /// `chars=`: these characters, in any order. The default is whitespace.
        chars: array;
    }
}

macro_rules! strips {
    ($($(#[$doc:meta])* $name:ident: $whitespace:literal, $chars:literal;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If these are no strings.
        #[track_caller]
        pub fn $name(a: impl ArrayLike, options: impl Into<Strip>) -> Result<Array> {
            Ok(match options.into().chars {
                None => call($whitespace, &[a.operand()])?,
                Some(chars) => call($chars, &[a.operand(), chars.operand()])?,
            })
        }
    )*};
}

strips! {
    /// `np.strings.strip(a, chars)`: removes whitespace or other characters from both ends.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::strip([" a b\n", "\tc"], ())?, ["a b", "c"]);
    /// assert_eq!(np::strings::strip(["(x)", "[y]"], "[()]")?, ["x", "y"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    strip: "_strip_whitespace", "_strip_chars";
    /// `np.strings.lstrip(a, chars)`: removes whitespace or other characters from the start.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::lstrip(["007", "040"], "0")?, ["7", "40"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    lstrip: "_lstrip_whitespace", "_lstrip_chars";
    /// `np.strings.rstrip(a, chars)`: removes whitespace or other characters from the end.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::rstrip(["1.500", "2.050"], "0")?, ["1.5", "2.05"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    rstrip: "_rstrip_whitespace", "_rstrip_chars";
}

options! {
    /// Options of [`replace`]. The number can also be given directly.
    Replace from array(count) {
        /// `count=`: how many occurrences to replace in each string, from the start. All of them
        /// if it is negative, or not given.
        count: array;
    }
}

/// `np.strings.replace(a, old, new, count)`: replaces one string by another one, wherever it
/// occurs.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array(["1,234,567", "89"]);
/// assert_eq!(np::strings::replace(&a, ",", "", ())?, ["1234567", "89"]);
/// assert_eq!(np::strings::replace(&a, ",", " thousand ", 1)?, ["1 thousand 234,567", "89"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// In NumPy, `old` and `new` lose their end if they are longer than the longest string in `a`,
/// unless they are arrays. Not so here.
///
/// # Errors
/// If these are no strings, or the shapes do not fit together.
#[track_caller]
pub fn replace(
    a: impl ArrayLike,
    old: impl ArrayLike,
    new: impl ArrayLike,
    options: impl Into<Replace>,
) -> Result<Array> {
    let count = options.into().count.unwrap_or_else(|| crate::array(-1));
    Ok(replaced(
        &a.asarray(),
        &old.asarray(),
        &new.asarray(),
        &count,
    )?)
}

fn replaced(
    a: &ArrayView<'_>,
    old: &ArrayView<'_>,
    new: &ArrayView<'_>,
    count: &ArrayView<'_>,
) -> engine::Result<Array> {
    check_integers(count, "count")?;
    if has_any_length(&[a, old, new])? {
        let operands = [a.operand(), old.operand(), new.operand(), count.operand()];
        return call("_replace", &operands);
    }
    let (old, new) = (like(a, old)?, like(a, new)?);
    let found = search("count", a, &old, &StartEnd::default())?;
    let fewer = crate::minimum(&found, count)?;
    let found = crate::where_(crate::less(count, 0)?, found, fewer)?;
    let difference = crate::subtract(str_len_of(&new)?, str_len_of(&old)?)?;
    let lengths = crate::add(str_len_of(a)?, crate::multiply(&found, difference)?)?;
    let operands = [a.operand(), old.operand(), new.operand(), found.operand()];
    let shape = lengths.raw().shape.clone();
    call_with_length("_replace", &operands, &shape, a, &lengths)
}

options! {
    /// Options of [`expandtabs`]. The size can also be given directly.
    ExpandTabs from array(tabsize) {
        /// `tabsize=`: the distance between two positions where a tab ends, which is 8 by default.
        tabsize: array;
    }
}

/// `np.strings.expandtabs(a, tabsize)`: replaces tabs by spaces up to the next column that is a
/// multiple of 8, or of another number.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::strings::expandtabs(["a\tb", "abc\td"], 4)?, ["a   b", "abc d"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings, or the shapes do not fit together.
#[track_caller]
pub fn expandtabs(a: impl ArrayLike, options: impl Into<ExpandTabs>) -> Result<Array> {
    let tabsize = options.into().tabsize.unwrap_or_else(|| crate::array(8));
    Ok(expanded(&a.asarray(), &tabsize)?)
}

fn expanded(a: &ArrayView<'_>, tabsize: &ArrayView<'_>) -> engine::Result<Array> {
    let operands = [a.operand(), tabsize.operand()];
    if a.dtype().kind() == Kind::String {
        return call("_expandtabs", &operands);
    }
    let lengths = call("_expandtabs_length", &operands)?;
    let shape = lengths.raw().shape.clone();
    call_with_length("_expandtabs", &operands, &shape, a, &lengths)
}

options! {
    /// Options of [`center`], [`ljust`] and [`rjust`]. The character can also be given directly.
    Justify from array(fillchar) {
        /// `fillchar=`: the character to fill the strings up with, which is a space by default.
        fillchar: array;
    }
}

macro_rules! justify {
    ($($(#[$doc:meta])* $name:ident: $ufunc:literal;)*) => {$(
        $(#[$doc])*
        ///
        /// Strings that are longer stay as they are.
        ///
        /// # Errors
        /// If these are no strings, the shapes do not fit together, or there is not exactly one
        /// character to fill them up with.
        #[track_caller]
        pub fn $name(
            a: impl ArrayLike,
            width: impl ArrayLike,
            options: impl Into<Justify>,
        ) -> Result<Array> {
            let fillchar = options.into().fillchar.unwrap_or_else(|| crate::array(" "));
            Ok(justified($ufunc, &a.asarray(), &width.asarray(), &fillchar)?)
        }
    )*};
}

justify! {
    /// `np.strings.center(a, width, fillchar)`: fills strings up on both sides.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::center(["a", "abc"], 5, ())?, ["  a  ", " abc "]);
    /// assert_eq!(np::strings::center("title", 11, "=")?, "===title===");
    /// # Ok::<(), np::Error>(())
    /// ```
    center: "_center";
    /// `np.strings.ljust(a, width, fillchar)`: fills strings up behind the text.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::ljust(["a", "abc"], 4, ".")?, ["a...", "abc."]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ljust: "_ljust";
    /// `np.strings.rjust(a, width, fillchar)`: fills strings up before the text.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::rjust(["7", "42"], 3, ())?, ["  7", " 42"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    rjust: "_rjust";
}

fn justified(
    name: &str,
    a: &ArrayView<'_>,
    width: &ArrayView<'_>,
    fillchar: &ArrayView<'_>,
) -> engine::Result<Array> {
    check_integers(width, "width")?;
    if crate::not_equal(str_len_of(fillchar)?, 1)?
        .any(())?
        .truth()?
    {
        return Err(Error::type_(
            "The fill character must be exactly one character long",
        ));
    }
    if has_any_length(&[a, fillchar])? {
        return call(name, &[a.operand(), width.operand(), fillchar.operand()]);
    }
    let fillchar = like(a, fillchar)?;
    let width = crate::maximum(str_len_of(a)?, width)?;
    let shape = calls::broadcast_shape(&[a, &width, &fillchar])?;
    let operands = [a.operand(), width.operand(), fillchar.operand()];
    call_with_length(name, &operands, &shape, a, &width)
}

/// `np.strings.zfill(a, width)`: fills numbers up with zeros, which come after a sign.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::strings::zfill(["7", "-7", "+1.5"], 4)?, ["0007", "-007", "+1.5"]);
/// let numbers = np::arange((8, 12))?.astype(np::str_)?;
/// assert_eq!(np::strings::zfill(numbers, 3)?, ["008", "009", "010", "011"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings and integers, or the shapes do not fit together.
#[track_caller]
pub fn zfill(a: impl ArrayLike, width: impl ArrayLike) -> Result<Array> {
    Ok(zero_filled(&a.asarray(), &width.asarray())?)
}

fn zero_filled(a: &ArrayView<'_>, width: &ArrayView<'_>) -> engine::Result<Array> {
    check_integers(width, "width")?;
    if a.dtype().kind() == Kind::String {
        return call("_zfill", &[a.operand(), width.operand()]);
    }
    let width = crate::maximum(str_len_of(a)?, width)?;
    let shape = width.raw().shape.clone();
    call_with_length("_zfill", &[a.operand(), width.operand()], &shape, a, &width)
}

/// What [`partition`] and [`rpartition`] return.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Partition {
    /// What is before the separator.
    pub before: Array,
    /// The separator, or an empty string if there is none.
    pub sep: Array,
    /// What comes after it.
    pub after: Array,
}

/// `np.strings.partition(a, sep)`: splits each string at the first separator. Strings without a
/// separator are completely in `before`.
///
/// ```
/// # use rustynumpy as np;
/// let pairs = np::strings::partition(["host=a", "url=b?c=d", "x"], "=")?;
/// assert_eq!(pairs.before, ["host", "url", "x"]);
/// assert_eq!(pairs.sep, ["=", "=", ""]);
/// assert_eq!(pairs.after, ["a", "b?c=d", ""]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings, a separator is empty, or the shapes do not fit together.
#[track_caller]
pub fn partition(a: impl ArrayLike, sep: impl ArrayLike) -> Result<Partition> {
    Ok(split_in_three(&a.asarray(), &sep.asarray(), true)?)
}

/// `np.strings.rpartition(a, sep)`: splits each string at the last separator. Strings without a
/// separator are completely in `after`.
///
/// ```
/// # use rustynumpy as np;
/// let path = np::strings::rpartition(["usr/lib/x.so", "y"], "/")?;
/// assert_eq!(path.before, ["usr/lib", ""]);
/// assert_eq!(path.after, ["x.so", "y"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings, a separator is empty, or the shapes do not fit together.
#[track_caller]
pub fn rpartition(a: impl ArrayLike, sep: impl ArrayLike) -> Result<Partition> {
    Ok(split_in_three(&a.asarray(), &sep.asarray(), false)?)
}

fn split_in_three(
    a: &ArrayView<'_>,
    sep: &ArrayView<'_>,
    at_first: bool,
) -> engine::Result<Partition> {
    let common = calls::result_type(&[a.operand(), sep.operand()])?;
    if common.kind() == Kind::String {
        let name = if at_first {
            "_partition"
        } else {
            "_rpartition"
        };
        // Unlike the other functions, these do not convert the strings themselves.
        let (a, sep) = (a.astype(&common)?, sep.astype(&common)?);
        let mut results = calls::ufunc(ufunc(name), &[a.operand(), sep.operand()])?.into_iter();
        let mut next = || results.next().expect("there are three results");
        return Ok(Partition {
            before: next(),
            sep: next(),
            after: next(),
        });
    }
    let sep = like(a, sep)?;
    let (find, name) = match at_first {
        true => ("find", "_partition_index"),
        false => ("rfind", "_rpartition_index"),
    };
    let position = search(find, a, &sep, &StartEnd::default())?;
    let (len, sep_len) = (str_len_of(a)?, str_len_of(&sep)?);

    let is_missing = crate::less(&position, 0)?;
    let behind = crate::subtract(crate::subtract(&len, &position)?, &sep_len)?;
    let (before, behind) = match at_first {
        true => (
            crate::where_(&is_missing, &len, &position)?,
            crate::where_(&is_missing, 0, behind)?,
        ),
        false => (
            crate::where_(&is_missing, 0, &position)?,
            crate::where_(&is_missing, &len, behind)?,
        ),
    };
    let before = longest(&before)?;
    let middle = match is_missing.all(())?.truth()? {
        true => 1,
        false => longest(&sep_len)?,
    };
    let behind = longest(&behind)?;

    let shape = calls::broadcast_shape(&[a, &sep])?;
    let new = |length| Array::zeroed(&shape, &with_length(a, length)?);
    let mut parts = Partition {
        before: new(before)?,
        sep: new(middle)?,
        after: new(behind)?,
    };
    calls::ufunc_into(
        ufunc(name),
        &[a.operand(), sep.operand(), position.operand()],
        &mut [
            parts.before.elements_mut()?,
            parts.sep.elements_mut()?,
            parts.after.elements_mut()?,
        ],
        &Call::default(),
    )?;
    Ok(parts)
}

options! {
    /// Which part of each string [`slice()`] takes.
    ///
    /// Functions accept ranges like `1..4`, and slices with a step like [`s![::-1]`](crate::s).
    /// A number alone is the end, as in Python's `slice(3)`. `(start, stop)` and
    /// `(start, stop, step)` can also be arrays, with one number for each string.
    SliceBounds from array(stop) {
        /// `start`: the first character. Negative numbers count from the end.
        start: array;
        /// `stop`: the character before which it ends.
        stop: array;
        /// `step`: the distance between two characters.
        step: array;
        /// Whether these were indices for something else than one axis.
        is_no_slice: hidden(bool);
    }
}

impl<A: ArrayLike, B: ArrayLike> From<(A, B)> for SliceBounds {
    fn from((start, stop): (A, B)) -> SliceBounds {
        SliceBounds::new().start(start).stop(stop)
    }
}

impl<A: ArrayLike, B: ArrayLike, C: ArrayLike> From<(A, B, C)> for SliceBounds {
    fn from((start, stop, step): (A, B, C)) -> SliceBounds {
        SliceBounds::from((start, stop)).step(step)
    }
}

impl<A: ArrayLike> From<Range<A>> for SliceBounds {
    fn from(range: Range<A>) -> SliceBounds {
        SliceBounds::from((range.start, range.end))
    }
}

impl<A: ArrayLike> From<RangeFrom<A>> for SliceBounds {
    fn from(range: RangeFrom<A>) -> SliceBounds {
        SliceBounds::new().start(range.start)
    }
}

impl<A: ArrayLike> From<RangeTo<A>> for SliceBounds {
    fn from(range: RangeTo<A>) -> SliceBounds {
        SliceBounds::new().stop(range.end)
    }
}

impl From<RangeFull> for SliceBounds {
    fn from(_: RangeFull) -> SliceBounds {
        SliceBounds::new()
    }
}

impl From<crate::Slice> for SliceBounds {
    fn from(slice: crate::Slice) -> SliceBounds {
        SliceBounds {
            start: slice.start.map(crate::array),
            stop: slice.stop.map(crate::array),
            step: slice.step.map(crate::array),
            is_no_slice: false,
        }
    }
}

/// What `s![1:5]` makes.
impl From<Index<'_>> for SliceBounds {
    fn from(index: Index<'_>) -> SliceBounds {
        match index.items() {
            [Item::Slice(slice)] => (*slice).into(),
            _ => SliceBounds {
                is_no_slice: true,
                ..SliceBounds::default()
            },
        }
    }
}

/// `np.strings.slice(a, start, stop, step)`: a part of each string.
///
/// ```
/// # use rustynumpy as np;
/// use np::s;
/// let a = np::array(["2024-05-17", "1999-12-31"]);
/// assert_eq!(np::strings::slice(&a, ..4)?, ["2024", "1999"]);
/// assert_eq!(np::strings::slice(&a, 5..7)?, ["05", "12"]);
/// assert_eq!(np::strings::slice(&a, -2..)?, ["17", "31"]);
/// assert_eq!(np::strings::slice(&a, s![::-1])?, ["71-50-4202", "13-21-9991"]);
/// // From 5 on in the first string, and from 8 on in the second one.
/// assert_eq!(np::strings::slice(&a, ([5, 8], 10))?, ["05-17", "31"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings and integers, the step is 0, or the shapes do not fit together.
#[track_caller]
pub fn slice(a: impl ArrayLike, bounds: impl Into<SliceBounds>) -> Result<Array> {
    Ok(sliced(&a, bounds.into())?)
}

fn sliced(a: &impl ArrayLike, bounds: SliceBounds) -> engine::Result<Array> {
    if bounds.is_no_slice {
        return Err(Error::type_("expected one slice, like `s![1:5]`"));
    }
    let step = bounds.step.unwrap_or_else(|| crate::array(1));
    check_integers(&step, "step")?;
    if crate::equal(&step, 0)?.any(())?.truth()? {
        return Err(Error::value("slice step cannot be zero"));
    }
    let backwards = crate::less(&step, 0)?;
    let start = match bounds.start {
        Some(start) => start,
        None => crate::where_(&backwards, i64::MAX, 0)?,
    };
    let stop = match bounds.stop {
        Some(stop) => stop,
        None => crate::where_(&backwards, i64::MIN, i64::MAX)?,
    };
    let operands = [a.operand(), start.operand(), stop.operand(), step.operand()];
    call("_slice", &operands)
}

macro_rules! cases {
    ($($(#[$doc:meta])* $name:ident: $method:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If these are no strings.
        #[track_caller]
        pub fn $name(a: impl ArrayLike) -> Result<Array> {
            Ok(calls::map_case(&a.asarray(), CaseMethod::$method)?)
        }
    )*};
}

cases! {
    /// `np.strings.upper(a)`: with uppercase letters.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::upper(["abc", "Zoë"])?, ["ABC", "ZOË"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The strings do not get longer than the longest one in `a`: `"ß"` becomes `"S"`, since `"SS"`
    /// does not fit. Those of the dtype `StringDType` can get longer.
    upper: Upper;
    /// `np.strings.lower(a)`: with lowercase letters.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::lower(["ABC", "Zoë"])?, ["abc", "zoë"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    lower: Lower;
    /// `np.strings.swapcase(a)`: with lowercase letters instead of uppercase ones, and the other
    /// way round.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::swapcase(["abC", "Zoë"])?, ["ABc", "zOË"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    swapcase: SwapCase;
    /// `np.strings.capitalize(a)`: with an uppercase letter at the start, and lowercase ones after
    /// it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::capitalize(["new york", "ROME"])?, ["New york", "Rome"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    capitalize: Capitalize;
    /// `np.strings.title(a)`: with an uppercase letter at the start of each word, and lowercase
    /// ones after it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::strings::title(["new york", "ROME"])?, ["New York", "Rome"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    title: Title;
}
