//! Operations on single fixed-width strings, ported from
//! `_core/src/umath/string_buffer.h` and the element functions of
//! `_core/src/umath/string_ufuncs.cpp`.
//!
//! A string is the slice of all code units of the array element.  Trailing
//! NULs are padding and never count as part of the string; embedded NULs are
//! ordinary characters.

use std::cmp::Ordering;

use super::fastsearch;
use super::unit::{CodeUnit, is_ascii_space};
use super::writer::FieldWriter;
use crate::error::{Error, Result};

/// Which end of a string an operation works on (`STARTPOSITION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// `startswith`, `partition`.
    Front,
    /// `endswith`, `rpartition`.
    Back,
}

/// Which ends to strip (`STRIPTYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strip {
    /// `lstrip`
    Left,
    /// `rstrip`
    Right,
    /// `strip`
    Both,
}

/// Where padding places the string (`JUSTPOSITION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Justify {
    /// `center`
    Center,
    /// `ljust`
    Left,
    /// `rjust`
    Right,
}

/// Length without trailing NULs, `numpy.strings.str_len`.
#[inline]
pub fn str_len<T: CodeUnit>(s: &[T]) -> usize {
    T::trimmed_len(s)
}

/// The string without its padding.
#[inline]
pub fn trimmed<T: CodeUnit>(s: &[T]) -> &[T] {
    &s[..str_len(s)]
}

/// Removes trailing ASCII whitespace and NULs, as `compare_chararrays` does
/// before comparing.
#[inline]
fn rstrip_for_comparison<T: CodeUnit>(s: &[T]) -> &[T] {
    let len = s
        .iter()
        .rposition(|&c| c != T::NUL && !is_ascii_space(c.to_u32()))
        .map_or(0, |i| i + 1);
    &s[..len]
}

/// Compares two strings by code unit value.
///
/// With `rstrip`, trailing ASCII whitespace is ignored (the `rstrip` argument
/// of `numpy.char.compare_chararrays`).
#[inline]
pub fn compare<T: CodeUnit>(a: &[T], b: &[T], rstrip: bool) -> Ordering {
    let (a, b) = if rstrip {
        (rstrip_for_comparison(a), rstrip_for_comparison(b))
    } else {
        (a, b)
    };
    let common = a.len().min(b.len());
    let has_chars = |s: &[T]| s.iter().any(|&c| c != T::NUL);
    a[..common].cmp(&b[..common]).then_with(|| {
        // At most one of the two tails is not empty.
        has_chars(&a[common..]).cmp(&has_chars(&b[common..]))
    })
}

/// Whether `compare` would return `Equal`, but faster.
#[inline]
pub fn equal<T: CodeUnit>(a: &[T], b: &[T], rstrip: bool) -> bool {
    let (a, b) = if rstrip {
        (rstrip_for_comparison(a), rstrip_for_comparison(b))
    } else {
        (a, b)
    };
    let common = a.len().min(b.len());
    a[..common] == b[..common]
        && a[common..].iter().all(|&c| c == T::NUL)
        && b[common..].iter().all(|&c| c == T::NUL)
}

#[inline]
fn all_chars<T: CodeUnit>(s: &[T], predicate: impl Fn(T) -> bool) -> bool {
    let s = trimmed(s);
    !s.is_empty() && s.iter().all(|&c| predicate(c))
}

/// `numpy.strings.isalpha`
#[inline]
pub fn isalpha<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_alpha)
}

/// `numpy.strings.isdecimal`.  NumPy has no loop for `S`.
#[inline]
pub fn isdecimal<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_decimal)
}

/// `numpy.strings.isdigit`
#[inline]
pub fn isdigit<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_digit)
}

/// `numpy.strings.isnumeric`.  NumPy has no loop for `S`.
#[inline]
pub fn isnumeric<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_numeric)
}

/// `numpy.strings.isspace`
#[inline]
pub fn isspace<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_space)
}

/// `numpy.strings.isalnum`
#[inline]
pub fn isalnum<T: CodeUnit>(s: &[T]) -> bool {
    all_chars(s, T::is_alnum)
}

/// `numpy.strings.islower`
#[inline]
pub fn islower<T: CodeUnit>(s: &[T]) -> bool {
    let mut cased = false;
    for &c in trimmed(s) {
        if c.is_upper() || c.is_title() {
            return false;
        }
        cased = cased || c.is_lower();
    }
    cased
}

/// `numpy.strings.isupper`
#[inline]
pub fn isupper<T: CodeUnit>(s: &[T]) -> bool {
    let mut cased = false;
    for &c in trimmed(s) {
        if c.is_lower() || c.is_title() {
            return false;
        }
        cased = cased || c.is_upper();
    }
    cased
}

/// `numpy.strings.istitle`
#[inline]
pub fn istitle<T: CodeUnit>(s: &[T]) -> bool {
    istitle_chars(trimmed(s).iter().copied())
}

#[inline]
pub(crate) fn istitle_chars<T: CodeUnit>(chars: impl Iterator<Item = T>) -> bool {
    let mut cased = false;
    let mut previous_is_cased = false;
    for c in chars {
        if c.is_upper() || c.is_title() {
            if previous_is_cased {
                return false;
            }
            previous_is_cased = true;
            cased = true;
        } else if c.is_lower() {
            if !previous_is_cased {
                return false;
            }
            cased = true;
        } else {
            previous_is_cased = false;
        }
    }
    cased
}

/// Applies Python's rules for the `start` and `end` arguments of `str.find`
/// and friends to a string of `len` characters.
///
/// `end` is in `0..=len` afterwards, `start` is not negative but may be larger
/// than `len`.
#[inline]
pub(crate) fn adjust_offsets(mut start: i64, mut end: i64, len: usize) -> (i64, i64) {
    let len = len as i64;
    if end > len {
        end = len;
    } else if end < 0 {
        end = (end + len).max(0);
    }
    if start < 0 {
        start = (start + len).max(0);
    }
    (start, end)
}

/// The search window as a range, or `None` if it is shorter than `min_len`.
#[inline]
pub(crate) fn window(
    start: i64,
    end: i64,
    len: usize,
    min_len: usize,
) -> Option<std::ops::Range<usize>> {
    let (start, end) = adjust_offsets(start, end, len);
    // With `end >= start` both are within the string.
    (end - start >= min_len as i64).then_some(start as usize..end as usize)
}

/// `numpy.strings.find`: position of the first `sub` in `s[start:end]`, or -1.
#[inline]
pub fn find<T: CodeUnit>(s: &[T], sub: &[T], start: i64, end: i64) -> isize {
    let (s, sub) = (trimmed(s), trimmed(sub));
    let Some(range) = window(start, end, s.len(), sub.len()) else {
        return -1;
    };
    let start = range.start;
    if sub.is_empty() {
        return start as isize;
    }
    fastsearch::find(&s[range], sub).map_or(-1, |i| (start + i) as isize)
}

/// `numpy.strings.rfind`: position of the last `sub` in `s[start:end]`, or -1.
#[inline]
pub fn rfind<T: CodeUnit>(s: &[T], sub: &[T], start: i64, end: i64) -> isize {
    let (s, sub) = (trimmed(s), trimmed(sub));
    let Some(range) = window(start, end, s.len(), sub.len()) else {
        return -1;
    };
    if sub.is_empty() {
        return range.end as isize;
    }
    let start = range.start;
    fastsearch::rfind(&s[range], sub).map_or(-1, |i| (start + i) as isize)
}

/// Error of `index` and `rindex`.
#[cold]
pub(crate) fn substring_not_found() -> Error {
    Error::value("substring not found")
}

/// `numpy.strings.index`: like [`find`], but a missing substring is an error.
#[inline]
pub fn index<T: CodeUnit>(s: &[T], sub: &[T], start: i64, end: i64) -> Result<isize> {
    match find(s, sub, start, end) {
        -1 => Err(substring_not_found()),
        i => Ok(i),
    }
}

/// `numpy.strings.rindex`: like [`rfind`], but a missing substring is an error.
#[inline]
pub fn rindex<T: CodeUnit>(s: &[T], sub: &[T], start: i64, end: i64) -> Result<isize> {
    match rfind(s, sub, start, end) {
        -1 => Err(substring_not_found()),
        i => Ok(i),
    }
}

/// `numpy.strings.count`: non-overlapping occurrences of `sub` in
/// `s[start:end]`.
#[inline]
pub fn count<T: CodeUnit>(s: &[T], sub: &[T], start: i64, end: i64) -> isize {
    let (s, sub) = (trimmed(s), trimmed(sub));
    let Some(range) = window(start, end, s.len(), sub.len()) else {
        return 0;
    };
    if sub.is_empty() {
        return range.len() as isize + 1;
    }
    fastsearch::count(&s[range], sub, usize::MAX) as isize
}

/// `numpy.strings.startswith` and `numpy.strings.endswith` (`tailmatch`).
#[inline]
pub fn tailmatch<T: CodeUnit>(s: &[T], affix: &[T], start: i64, end: i64, side: Side) -> bool {
    let (s, affix) = (trimmed(s), trimmed(affix));
    let Some(range) = window(start, end, s.len(), affix.len()) else {
        return false;
    };
    match side {
        Side::Front => equal_ends(&s[range.start..range.start + affix.len()], affix),
        Side::Back => equal_ends(&s[range.end - affix.len()..range.end], affix),
    }
}

/// `a == b` for slices of the same length.  Most of the time one of the ends
/// differs, or there is nothing between them, so that no call is needed.
#[inline]
pub(crate) fn equal_ends<T: CodeUnit>(a: &[T], b: &[T]) -> bool {
    match (a, b) {
        ([a_first, a_mid @ .., a_last], [b_first, b_mid @ .., b_last]) => {
            a_first == b_first && a_last == b_last && (a_mid.is_empty() || a_mid == b_mid)
        }
        _ => a == b,
    }
}

/// `numpy.strings.startswith`
#[inline]
pub fn startswith<T: CodeUnit>(s: &[T], prefix: &[T], start: i64, end: i64) -> bool {
    tailmatch(s, prefix, start, end, Side::Front)
}

/// `numpy.strings.endswith`
#[inline]
pub fn endswith<T: CodeUnit>(s: &[T], suffix: &[T], start: i64, end: i64) -> bool {
    tailmatch(s, suffix, start, end, Side::Back)
}

#[inline]
fn strip_where<T: CodeUnit>(s: &[T], strip: Strip, left: impl Fn(T) -> bool) -> &[T] {
    strip_where_both(s, strip, &left, &left)
}

#[inline]
fn strip_where_both<T: CodeUnit>(
    mut s: &[T],
    strip: Strip,
    left: impl Fn(T) -> bool,
    right: impl Fn(T) -> bool,
) -> &[T] {
    if strip != Strip::Right {
        let skip = s.iter().position(|&c| !left(c)).unwrap_or(s.len());
        s = &s[skip..];
    }
    if strip != Strip::Left {
        let keep = s.iter().rposition(|&c| !right(c)).map_or(0, |i| i + 1);
        s = &s[..keep];
    }
    s
}

/// The part of `s` that `strip`, `lstrip` or `rstrip` without a `chars`
/// argument keeps.
///
/// On the right, embedded NULs that end up at the end are removed as well.
#[inline]
pub fn stripped_whitespace<T: CodeUnit>(s: &[T], strip: Strip) -> &[T] {
    strip_where_both(trimmed(s), strip, T::is_space, |c| {
        c.is_space() || c == T::NUL
    })
}

/// The part of `s` that `strip`, `lstrip` or `rstrip` keeps when removing the
/// characters in `chars`.
#[inline]
pub fn stripped_chars<'a, T: CodeUnit>(s: &'a [T], chars: &[T], strip: Strip) -> &'a [T] {
    let chars = trimmed(chars);
    strip_where(trimmed(s), strip, |c| {
        fastsearch::find_char(chars, c).is_some()
    })
}

/// `strip`, `lstrip` and `rstrip` without a `chars` argument.
#[inline]
pub fn strip_whitespace<'o, T: CodeUnit>(
    s: &[T],
    strip: Strip,
    out: impl Into<FieldWriter<'o, T>>,
) {
    out.into().push_slice(stripped_whitespace(s, strip));
}

/// `strip`, `lstrip` and `rstrip` with a `chars` argument.
#[inline]
pub fn strip_chars<'o, T: CodeUnit>(
    s: &[T],
    chars: &[T],
    strip: Strip,
    out: impl Into<FieldWriter<'o, T>>,
) {
    out.into().push_slice(stripped_chars(s, chars, strip));
}

/// `numpy.strings.add`
#[inline]
pub fn add<'o, T: CodeUnit>(a: &[T], b: &[T], out: impl Into<FieldWriter<'o, T>>) {
    let mut out = out.into();
    out.push_slice(trimmed(a));
    out.push_slice(trimmed(b));
}

/// Error of [`multiply`].
#[cold]
fn multiply_overflow() -> Error {
    Error::overflow("Overflow detected in string multiply")
}

/// `numpy.strings.multiply`.  The result is cut off at the end of `out`, which
/// is what in-place multiplication relies on.
///
/// Fails, without touching `out`, if the length of the full result does not
/// fit into `isize`.
#[inline]
pub fn multiply<'o, T: CodeUnit>(
    s: &[T],
    reps: i64,
    out: impl Into<FieldWriter<'o, T>>,
) -> Result<()> {
    let s = trimmed(s);
    let out = out.into();
    if s.len() > 1 && reps > 0 {
        let new_len = (reps as u64).checked_mul(s.len() as u64);
        if new_len.is_none_or(|n| n > isize::MAX as u64) {
            // Nothing is written in this case, not even padding.
            std::mem::forget(out);
            return Err(multiply_overflow());
        }
    }
    repeat(s, reps, out);
    Ok(())
}

#[inline]
fn repeat<T: CodeUnit>(s: &[T], reps: i64, mut out: FieldWriter<'_, T>) {
    if reps < 1 || s.is_empty() {
        return;
    }
    if let [c] = *s {
        out.fill(c, usize::try_from(reps).unwrap_or(usize::MAX));
        return;
    }
    for _ in 0..reps {
        if out.room() == 0 {
            break;
        }
        out.push_slice(s);
    }
}

/// `numpy.strings.replace` with an explicit count; nothing is replaced if
/// `count` is not positive.
///
/// An empty `old` matches between all characters.
#[inline]
pub fn replace<'o, T: CodeUnit>(
    s: &[T],
    old: &[T],
    new: &[T],
    count: i64,
    out: impl Into<FieldWriter<'o, T>>,
) {
    let (s, old, new) = (trimmed(s), trimmed(old), trimmed(new));
    let mut out = out.into();
    let mut rest = s;

    let impossible =
        count <= 0 || s.len() < old.len() || (old.is_empty() && new.is_empty()) || old == new;
    if !impossible && !old.is_empty() {
        for _ in 0..count {
            let Some(pos) = fastsearch::find(rest, old) else {
                break;
            };
            out.push_slice(&rest[..pos]);
            out.push_slice(new);
            rest = &rest[pos + old.len()..];
        }
    } else if !impossible {
        // Interleave.
        let mut count = count;
        loop {
            out.push_slice(new);
            count -= 1;
            if count == 0 {
                break;
            }
            // NumPy relies on `count` not being larger than the number of
            // matches here.
            let Some((&c, tail)) = rest.split_first() else {
                break;
            };
            out.push(c);
            rest = tail;
        }
    }
    out.push_slice(rest);
}

/// `_expandtabs_length`: the length NumPy allocates for `expandtabs`.
///
/// For `U` this counts four for every character that is not a tab, because
/// NumPy adds up byte lengths; the results only determine the itemsize of the
/// output array.
#[inline]
pub fn expandtabs_length<T: CodeUnit>(s: &[T], tabsize: i64) -> Result<isize> {
    let mut new_len = 0i64;
    for_expanded_tabs(trimmed(s), tabsize, <[T]>::len, |piece| {
        new_len = new_len.wrapping_add(match piece {
            Piece::Text(text) => size_of_val(text) as i64,
            Piece::Spaces(count) => count,
        });
        if new_len > i64::from(i32::MAX) || new_len < 0 {
            return Err(expandtabs_too_long());
        }
        Ok(())
    })?;
    Ok(new_len as isize)
}

/// A part of a string whose tabs are expanded.
pub(crate) enum Piece<'a, T> {
    /// Characters that stay as they are.
    Text(&'a [T]),
    /// A tab, replaced by this number of spaces.
    Spaces(i64),
}

/// Calls `f` for the parts of the expanded string.  `width` counts the
/// characters of a text.
#[inline]
pub(crate) fn for_expanded_tabs<T: CodeUnit>(
    s: &[T],
    tabsize: i64,
    width: impl Fn(&[T]) -> usize,
    mut f: impl FnMut(Piece<'_, T>) -> Result<()>,
) -> Result<()> {
    // Start of the characters that `f` has not seen yet, and its position in
    // the line.  Huge tabs can overflow the latter if `f` does not stop.
    let mut start = 0;
    let mut line_pos = 0i64;
    for (i, &c) in s.iter().enumerate() {
        if c > T::from_ascii(b'\r') {
            continue;
        }
        if c == T::from_ascii(b'\t') {
            let text = &s[start..i];
            line_pos = line_pos.wrapping_add(width(text) as i64);
            f(Piece::Text(text))?;
            start = i + 1;
            if tabsize > 0 {
                let spaces = tabsize.wrapping_sub(line_pos % tabsize);
                line_pos = line_pos.wrapping_add(spaces);
                f(Piece::Spaces(spaces))?;
            }
        } else if c == T::from_ascii(b'\n') || c == T::from_ascii(b'\r') {
            f(Piece::Text(&s[start..=i]))?;
            start = i + 1;
            line_pos = 0;
        }
    }
    f(Piece::Text(&s[start..]))
}

/// Error of `expandtabs`.
#[cold]
pub(crate) fn expandtabs_too_long() -> Error {
    Error::overflow("new string is too long")
}

/// `numpy.strings.expandtabs`
#[inline]
pub fn expandtabs<'o, T: CodeUnit>(s: &[T], tabsize: i64, out: impl Into<FieldWriter<'o, T>>) {
    let mut out = out.into();
    let written = for_expanded_tabs(trimmed(s), tabsize, <[T]>::len, |piece| {
        match piece {
            Piece::Text(text) => out.push_slice(text),
            Piece::Spaces(count) => out.fill(
                T::from_ascii(b' '),
                usize::try_from(count).unwrap_or(usize::MAX),
            ),
        }
        Ok(())
    });
    debug_assert!(written.is_ok());
}

/// Splits `pad` fill characters into those on the left and those on the right
/// of a string that is padded to `width`.
#[inline]
pub(crate) fn split_padding(pad: usize, width: usize, justify: Justify) -> (usize, usize) {
    let left = match justify {
        Justify::Center => pad / 2 + (pad & width & 1),
        Justify::Left => 0,
        Justify::Right => pad,
    };
    (left, pad - left)
}

/// `numpy.strings.center`, `ljust` and `rjust`.
#[inline]
pub fn pad<'o, T: CodeUnit>(
    s: &[T],
    width: i64,
    fill: T,
    justify: Justify,
    out: impl Into<FieldWriter<'o, T>>,
) {
    let s = trimmed(s);
    let mut out = out.into();
    let width = usize::try_from(width.max(0)).unwrap_or(usize::MAX);
    let (left, right) = split_padding(width.saturating_sub(s.len()), width, justify);
    out.fill(fill, left);
    out.push_slice(s);
    out.fill(fill, right);
}

/// `numpy.strings.zfill`
#[inline]
pub fn zfill<'o, T: CodeUnit>(s: &[T], width: i64, out: impl Into<FieldWriter<'o, T>>) {
    let s = trimmed(s);
    let mut out = out.into();
    let width = usize::try_from(width.max(0)).unwrap_or(usize::MAX);
    let zeros = width.saturating_sub(s.len());
    let is_sign = |c: &T| *c == T::from_ascii(b'+') || *c == T::from_ascii(b'-');
    let sign_len = usize::from(s.first().is_some_and(is_sign));
    let (sign, digits) = s.split_at(sign_len);
    out.push_slice(sign);
    out.fill(T::from_ascii(b'0'), zeros);
    out.push_slice(digits);
}

/// Error of `partition` and `rpartition`.
#[cold]
pub(crate) fn empty_separator() -> Error {
    Error::value("empty separator")
}

/// `_partition_index` and `_rpartition_index`: splits `s` around the separator
/// found at position `index`, or not found if `index` is negative.
#[inline]
pub fn partition_index<'s, T: CodeUnit>(
    s: &'s [T],
    sep: &'s [T],
    index: i64,
    side: Side,
) -> Result<[&'s [T]; 3]> {
    let (s, sep) = (trimmed(s), trimmed(sep));
    if sep.is_empty() {
        return Err(empty_separator());
    }
    Ok(match usize::try_from(index) {
        // The bounds only matter if `index` is not the position of `sep`.
        Ok(index) => {
            let index = index.min(s.len());
            let after = index.saturating_add(sep.len()).min(s.len());
            [&s[..index], sep, &s[after..]]
        }
        Err(_) if side == Side::Front => [s, &[], &[]],
        Err(_) => [&[], &[], s],
    })
}

/// `PySlice_AdjustIndices`: clips a slice to a sequence of `len` items.
/// Returns the start and the number of items selected.
///
/// `step` must not be zero.
#[inline]
pub(crate) fn adjust_slice(
    len: usize,
    mut start: isize,
    mut stop: isize,
    step: isize,
) -> (isize, usize) {
    let len = len as isize;
    let clip = |i: &mut isize| {
        if *i < 0 {
            *i += len;
            if *i < 0 {
                *i = if step < 0 { -1 } else { 0 };
            }
        } else if *i >= len {
            *i = if step < 0 { len - 1 } else { len };
        }
    };
    clip(&mut start);
    clip(&mut stop);
    let count = if step < 0 && stop < start {
        // Limited so that it can be negated.
        (start - stop - 1) / -step.max(-isize::MAX) + 1
    } else if step > 0 && start < stop {
        (stop - start - 1) / step + 1
    } else {
        0
    };
    (start, count as usize)
}

/// Error of `slice`.
#[cold]
pub(crate) fn zero_step() -> Error {
    Error::value("slice step cannot be zero")
}

/// `numpy.strings.slice`: `s[start:stop:step]`.
#[inline]
pub fn slice<'o, T: CodeUnit>(
    s: &[T],
    start: isize,
    stop: isize,
    step: isize,
    out: impl Into<FieldWriter<'o, T>>,
) -> Result<()> {
    let s = trimmed(s);
    let mut out = out.into();
    if step == 0 {
        std::mem::forget(out);
        return Err(zero_step());
    }
    let (start, count) = adjust_slice(s.len(), start, stop, step);
    if step == 1 {
        out.push_slice(&s[start as usize..start as usize + count]);
        return Ok(());
    }
    let mut i = start;
    for _ in 0..count {
        out.push(s[i as usize]);
        // An extreme step overflows after the last character.
        i = i.wrapping_add(step);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: i64 = i64::MAX;

    fn chars(s: &str) -> Vec<u32> {
        s.chars().map(u32::from).collect()
    }

    /// Runs `f` with an element of `len` characters.
    fn written<T: CodeUnit>(len: usize, f: impl FnOnce(&mut [T])) -> Vec<T> {
        let mut out = vec![T::from_ascii(b'?'); len];
        f(&mut out);
        out
    }

    #[test]
    fn padding_is_not_part_of_strings() {
        assert_eq!(str_len(b"ab\0c\0\0"), 4);
        assert_eq!(trimmed(b"ab\0c\0\0"), b"ab\0c");
        assert_eq!(compare(b"a\0\0", b"a", false), Ordering::Equal);
        assert_eq!(compare(b"a\0b", b"a", false), Ordering::Greater);
        assert!(equal(b"a", b"a\0\0", false));
        assert!(!equal(b"a", b"a\0b", false));
        assert!(!equal(b"a\0b", b"a", false));
    }

    #[test]
    fn comparison_without_trailing_whitespace() {
        // Results of `np.char.compare_chararrays`.
        let cases: [(&str, &str, Ordering); 9] = [
            ("a ", "a", Ordering::Equal),
            ("a\t\0 \n", "a", Ordering::Equal),
            ("a \r\n\u{b}\u{c}", "a", Ordering::Equal),
            ("", "  ", Ordering::Equal),
            (" a", "a", Ordering::Less),
            ("a\0b", "a", Ordering::Greater),
            ("a\u{1c}", "a", Ordering::Greater),
            ("a\u{2003}", "a", Ordering::Greater),
            ("\u{101}", "z", Ordering::Greater),
        ];
        for (a, b, expected) in cases {
            let (a, b) = (chars(a), chars(b));
            assert_eq!(compare(&a, &b, true), expected, "{a:?}");
            assert_eq!(compare(&b, &a, true), expected.reverse(), "{a:?}");
            assert_eq!(equal(&a, &b, true), expected.is_eq(), "{a:?}");
        }
        assert_eq!(compare(b"\xff", b"a", true), Ordering::Greater);
        assert_eq!(compare(b"a ", b"a", false), Ordering::Greater);
    }

    #[test]
    fn case_of_strings() {
        // U+01C5 is a title case letter, U+24D0 has the property Lowercase but
        // is not a letter.
        assert!(islower(&chars("a1")) && islower(&chars("\u{aa}")));
        assert!(islower(&chars("\u{24d0}")));
        assert!(!islower(&chars("\u{1c5}a")) && !islower(&chars("1")) && !islower::<u32>(&[]));
        assert!(isupper(&chars("A1")) && isupper(&chars("\u{24b6}")));
        assert!(!isupper(&chars("\u{1c5}")) && !isupper(&chars("1")));
        for title in ["\u{1c5}a", "Ab Cd", "A1B", "\u{1c5}"] {
            assert!(istitle(&chars(title)), "{title}");
        }
        for other in ["\u{1c5}A", "aB", "A1b", "", "1"] {
            assert!(!istitle(&chars(other)), "{other}");
        }
    }

    #[test]
    fn offsets_follow_the_rules_of_python() {
        assert_eq!(adjust_offsets(0, END, 3), (0, 3));
        assert_eq!(adjust_offsets(-2, -1, 3), (1, 2));
        assert_eq!(adjust_offsets(i64::MIN, i64::MIN, 3), (0, 0));
        assert_eq!(adjust_offsets(5, 4, 3), (5, 3));
        assert_eq!(window(4, END, 3, 0), None);
        assert_eq!(window(3, END, 3, 0), Some(3..3));
        assert_eq!(window(1, END, 3, 3), None);
    }

    #[test]
    fn empty_substrings_match_everywhere() {
        let s = chars("abc");
        assert_eq!(find(&s, &[], 3, END), 3);
        assert_eq!(find(&s, &[], 4, END), -1);
        assert_eq!(rfind(&s, &[], 0, END), 3);
        assert_eq!(rfind(&s, &[], 4, END), -1);
        assert_eq!(count(&s, &[], 0, END), 4);
        assert_eq!(count(&s, &[], 1, 2), 2);
        assert_eq!(count(&s, &[], 4, END), 0);
        assert!(startswith(&s, &[], 3, END) && !startswith(&s, &[], 4, END));
        assert!(endswith(&s, &[], 1, 1) && !endswith(&s, &[], 2, 1));
    }

    #[test]
    fn positions_count_from_the_start_of_the_string() {
        assert_eq!(find(b"abcabc", b"bc", 2, END), 4);
        assert_eq!(find(b"abcabc", b"bc", 2, -1), -1);
        assert_eq!(rfind(b"abcabc", b"bc", 0, 5), 1);
        assert_eq!(find(b"ab\0cd", b"\0c", 0, END), 2);
        // The substring is padded, too.
        assert_eq!(find(b"abc", b"b\0\0", 0, END), 1);
        assert_eq!(index(b"abcabc", b"bc", 2, END), Ok(4));
        let error = Error::value("substring not found");
        assert_eq!(index(b"abc", b"x", 0, END), Err(error.clone()));
        assert_eq!(rindex(b"abc", b"x", 0, END), Err(error));
        assert_eq!(count(b"aaaa", b"aa", 0, END), 2);
        assert!(endswith(b"abc", b"b", 0, -1));
    }

    #[test]
    fn strip() {
        assert_eq!(stripped_whitespace(b" \ta b\0 \n", Strip::Both), b"a b");
        assert_eq!(stripped_whitespace(b" a ", Strip::Left), b"a ");
        assert_eq!(stripped_whitespace(b" a ", Strip::Right), b" a");
        assert_eq!(stripped_whitespace(b" \0a", Strip::Left), b"\0a");
        assert_eq!(stripped_whitespace(b"  \0", Strip::Both), b"");
        assert_eq!(stripped_chars(b"xyaxy", b"yx", Strip::Both), b"a");
        assert_eq!(stripped_chars(b"xya", b"", Strip::Both), b"xya");
        // NULs only count as padding at the end of the element.
        assert_eq!(stripped_chars(b"a\0 ", b" ", Strip::Right), b"a\0");
        let s = [0x2003u32, 0x61, 0x3000];
        assert_eq!(stripped_whitespace(&s, Strip::Both), [0x61]);
        assert_eq!(
            written(3, |out| strip_whitespace(b" a ", Strip::Both, out)),
            b"a\0\0"
        );
        assert_eq!(
            written(3, |out| strip_chars(b"bab", b"b", Strip::Left, out)),
            b"ab\0"
        );
    }

    #[test]
    fn multiplication() {
        assert_eq!(
            written(5, |out| multiply(b"ab", 2, out).unwrap()),
            b"abab\0"
        );
        assert_eq!(written(3, |out| multiply(b"ab", 2, out).unwrap()), b"aba");
        assert_eq!(written(2, |out| multiply(b"ab", -1, out).unwrap()), b"\0\0");
        // Only the length of longer strings is checked.
        assert_eq!(
            written(3, |out| multiply(b"a", i64::MAX, out).unwrap()),
            b"aaa"
        );
        let mut out = *b"???";
        let error = Error::overflow("Overflow detected in string multiply");
        assert_eq!(multiply(b"ab", i64::MAX, &mut out[..]), Err(error));
        assert_eq!(&out, b"???");
    }

    #[test]
    fn replacement() {
        let replaced = |s: &[u8], old: &[u8], new: &[u8], count| {
            let out = written(9, |out| replace(s, old, new, count, out));
            trimmed(&out).to_vec()
        };
        assert_eq!(replaced(b"aXbXc", b"X", b"--", 9), b"a--b--c");
        assert_eq!(replaced(b"aXbXc", b"X", b"--", 1), b"a--bXc");
        assert_eq!(replaced(b"aXbXc", b"X", b"", 2), b"abc");
        assert_eq!(replaced(b"aXbXc", b"X", b"Y", 0), b"aXbXc");
        assert_eq!(replaced(b"aXbXc", b"X", b"Y", -1), b"aXbXc");
        assert_eq!(replaced(b"abc", b"", b"-", 4), b"-a-b-c-");
        assert_eq!(replaced(b"abc", b"", b"-", 2), b"-a-bc");
        assert_eq!(replaced(b"abc", b"", b"-", 99), b"-a-b-c-");
        assert_eq!(replaced(b"", b"", b"-", 1), b"-");
        assert_eq!(replaced(b"ab", b"abc", b"-", 1), b"ab");
    }

    #[test]
    fn tabs() {
        let s = chars("a\tb\n12\tc\r\tx");
        let expected = chars("a   b\n12  c\r    x");
        let out = written(expected.len(), |out| expandtabs(&s, 4, out));
        assert_eq!(out, expected);
        assert_eq!(written(3, |out| expandtabs(b"a\tb", 0, out)), b"ab\0");
        assert_eq!(expandtabs_length(b"a\tb", 8), Ok(9));
        // Four bytes for every character that is not a tab.
        assert_eq!(expandtabs_length(&chars("a\tb"), 8), Ok(15));
        let error = Error::overflow("new string is too long");
        assert_eq!(
            expandtabs_length(b"\t", i64::from(i32::MAX)),
            Ok(i32::MAX as isize)
        );
        assert_eq!(
            expandtabs_length(b"\t", i64::from(i32::MAX) + 1),
            Err(error.clone())
        );
        assert_eq!(expandtabs_length(b"a\t\t", i64::MAX), Err(error));
        // Too long for any array, but safe.
        assert_eq!(
            written(3, |out| expandtabs(b"a\t\t\n", i64::MAX, out)),
            b"a  "
        );
    }

    #[test]
    fn padding() {
        let padded = |s: &[u8], width, justify| {
            let out = written(7, |out| pad(s, width, b'*', justify, out));
            trimmed(&out).to_vec()
        };
        assert_eq!(padded(b"a", 4, Justify::Center), b"*a**");
        assert_eq!(padded(b"ab", 5, Justify::Center), b"**ab*");
        assert_eq!(padded(b"a", 5, Justify::Center), b"**a**");
        assert_eq!(padded(b"ab", 4, Justify::Center), b"*ab*");
        assert_eq!(padded(b"ab", 4, Justify::Left), b"ab**");
        assert_eq!(padded(b"ab", 4, Justify::Right), b"**ab");
        assert_eq!(padded(b"ab", 1, Justify::Right), b"ab");
        assert_eq!(padded(b"ab", i64::MIN, Justify::Right), b"ab");
        for (s, expected) in [
            ("", "00000"),
            ("+", "+0000"),
            ("-1", "-0001"),
            ("+-1", "+00-1"),
            ("a", "0000a"),
            ("12345", "12345"),
        ] {
            let out = written(5, |out| zfill(s.as_bytes(), 5, out));
            assert_eq!(out, expected.as_bytes());
        }
    }

    #[test]
    fn partitions() {
        let parts = |index, side| partition_index(b"a--b\0", b"--\0", index, side).unwrap();
        assert_eq!(parts(1, Side::Front), [&b"a"[..], b"--", b"b"]);
        assert_eq!(parts(1, Side::Back), [&b"a"[..], b"--", b"b"]);
        assert_eq!(parts(-1, Side::Front), [&b"a--b"[..], b"", b""]);
        assert_eq!(parts(-1, Side::Back), [&b""[..], b"", b"a--b"]);
        // Not the position of the separator, but harmless.
        assert_eq!(parts(3, Side::Front), [&b"a--"[..], b"--", b""]);
        assert_eq!(parts(i64::MAX, Side::Front), [&b"a--b"[..], b"--", b""]);
        assert_eq!(
            partition_index(b"a", b"\0", 0, Side::Front),
            Err(Error::value("empty separator"))
        );
    }

    #[test]
    fn slices_select_the_same_items_as_in_python() {
        let bounds = [isize::MIN, -4, -3, -1, 0, 1, 2, 3, 4, isize::MAX];
        let steps = [isize::MIN, -3, -2, -1, 1, 2, 3, isize::MAX];
        for len in 0..4isize {
            // The bound as a position, where `end` stands for the position
            // after the last item in the direction of the step.
            let position = |i: isize| if i < 0 { i.saturating_add(len) } else { i };
            for start in bounds {
                for stop in bounds {
                    for step in steps {
                        let mut expected = Vec::new();
                        let mut i = position(start);
                        i = if step > 0 { i.max(0) } else { i.min(len - 1) };
                        let stop_at = position(stop);
                        while (0..len).contains(&i)
                            && if step > 0 { i < stop_at } else { i > stop_at }
                        {
                            expected.push(i);
                            i = i.saturating_add(step);
                        }
                        let (first, count) = adjust_slice(len as usize, start, stop, step);
                        let actual: Vec<isize> = (0..count as isize)
                            .map(|k| first + k.wrapping_mul(step))
                            .collect();
                        assert_eq!(actual, expected, "{len} [{start}:{stop}:{step}]");
                    }
                }
            }
        }
    }

    #[test]
    fn slices() {
        let sliced = |start, stop, step| {
            let out = written(4, |out| slice(b"abcd", start, stop, step, out).unwrap());
            trimmed(&out).to_vec()
        };
        assert_eq!(sliced(1, 3, 1), b"bc");
        assert_eq!(sliced(-1, isize::MIN, -1), b"dcba");
        assert_eq!(sliced(0, 4, 3), b"ad");
        assert_eq!(sliced(3, 1, 1), b"");
        assert_eq!(sliced(0, 4, isize::MAX), b"a");
        let mut out = *b"??";
        let error = Error::value("slice step cannot be zero");
        assert_eq!(slice(b"ab", 0, 2, 0, &mut out[..]), Err(error));
        assert_eq!(&out, b"??");
    }
}
