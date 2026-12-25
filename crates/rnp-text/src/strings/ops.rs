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
    // Padding can be long, so skip it in blocks.
    const BLOCK: usize = 8;
    let mut rest = s;
    while let Some((head, block)) = rest.split_last_chunk::<BLOCK>() {
        if !block.iter().fold(true, |zero, &c| zero & (c == T::NUL)) {
            break;
        }
        rest = head;
    }
    rest.iter().rposition(|&c| c != T::NUL).map_or(0, |i| i + 1)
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
        Side::Front => s[range].starts_with(affix),
        Side::Back => s[range].ends_with(affix),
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
    let mut line_pos = 0i64;
    for &c in trimmed(s) {
        let c = c.to_u32();
        if c == u32::from(b'\t') {
            if tabsize > 0 {
                let incr = tabsize - line_pos % tabsize;
                line_pos = line_pos.wrapping_add(incr);
                new_len = new_len.wrapping_add(incr);
            }
        } else {
            line_pos += 1;
            new_len += size_of::<T>() as i64;
            if c == u32::from(b'\n') || c == u32::from(b'\r') {
                line_pos = 0;
            }
        }
        if new_len > i64::from(i32::MAX) || new_len < 0 {
            return Err(expandtabs_too_long());
        }
    }
    Ok(new_len as isize)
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
    let mut line_pos = 0i64;
    for &c in trimmed(s) {
        if c == T::from_ascii(b'\t') {
            if tabsize > 0 {
                let incr = tabsize.wrapping_sub(line_pos % tabsize);
                line_pos = line_pos.wrapping_add(incr);
                out.fill(
                    T::from_ascii(b' '),
                    usize::try_from(incr).unwrap_or(usize::MAX),
                );
            }
        } else {
            line_pos = line_pos.wrapping_add(1);
            out.push(c);
            if c == T::from_ascii(b'\n') || c == T::from_ascii(b'\r') {
                line_pos = 0;
            }
        }
    }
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
