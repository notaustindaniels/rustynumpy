//! Functions that look for one string in another.

use super::{Buffer, Encoding};
use crate::error::{Error, Result};
use crate::strings::search;

/// Which end of a string an operation starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartPosition {
    Front,
    Back,
}

/// Resolve `start` and `end` as Python does for `str.find` and friends: negative
/// values count from the end of the `len` characters. `start` may still exceed
/// `len`, and `end` may be less than `start`.
#[inline]
pub fn adjust_offsets(mut start: i64, mut end: i64, len: usize) -> (i64, i64) {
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

/// The part of `text` to search and the number of characters before it, or
/// `None` if `needle` is longer than that part.
#[inline]
fn window<'a, E: Encoding>(
    text: Buffer<'a, E>,
    needle_len: usize,
    start: i64,
    end: i64,
) -> Option<(Buffer<'a, E>, i64, i64)> {
    let len = E::count(text.units());
    let (start, end) = adjust_offsets(start, end, len);
    if end - start < needle_len as i64 {
        return None;
    }
    let (from, to) = if E::FIXED || len == text.width() {
        // All characters are single units.
        (start as usize, end as usize)
    } else {
        text.locate(start as usize, end as usize)
    };
    Some((text.sub(from, to), start, end))
}

/// Position of the first `needle` within the characters `start..end`, or -1.
pub fn find<E: Encoding>(text: Buffer<'_, E>, needle: Buffer<'_, E>, start: i64, end: i64) -> i64 {
    let needle = needle.trimmed();
    let m = E::count(needle.units());
    let Some((part, start, _)) = window(text.trimmed(), m, start, end) else { return -1 };
    if m == 0 {
        return start;
    }
    match search::find(part.units(), needle.units()) {
        Some(at) => start + chars_before(part, at),
        None => -1,
    }
}

/// Position of the last `needle` within the characters `start..end`, or -1.
pub fn rfind<E: Encoding>(text: Buffer<'_, E>, needle: Buffer<'_, E>, start: i64, end: i64) -> i64 {
    let needle = needle.trimmed();
    let m = E::count(needle.units());
    let Some((part, start, end)) = window(text.trimmed(), m, start, end) else { return -1 };
    if m == 0 {
        return end;
    }
    match search::rfind(part.units(), needle.units()) {
        Some(at) => start + chars_before(part, at),
        None => -1,
    }
}

fn chars_before<E: Encoding>(text: Buffer<'_, E>, unit: usize) -> i64 {
    E::count(&text.units()[..unit]) as i64
}

/// Like [`find`], but fails if there is no match.
pub fn index<E: Encoding>(
    text: Buffer<'_, E>,
    needle: Buffer<'_, E>,
    start: i64,
    end: i64,
) -> Result<i64> {
    found(find(text, needle, start, end))
}

/// Like [`rfind`], but fails if there is no match.
pub fn rindex<E: Encoding>(
    text: Buffer<'_, E>,
    needle: Buffer<'_, E>,
    start: i64,
    end: i64,
) -> Result<i64> {
    found(rfind(text, needle, start, end))
}

fn found(position: i64) -> Result<i64> {
    if position < 0 { Err(Error::value("substring not found")) } else { Ok(position) }
}

/// Number of non-overlapping `needle`s within the characters `start..end`. An
/// empty needle is found around every character.
pub fn count<E: Encoding>(text: Buffer<'_, E>, needle: Buffer<'_, E>, start: i64, end: i64) -> i64 {
    let needle = needle.trimmed();
    let m = E::count(needle.units());
    let Some((part, start, end)) = window(text.trimmed(), m, start, end) else { return 0 };
    if m == 0 {
        return end - start + 1;
    }
    search::count(part.units(), needle.units(), usize::MAX) as i64
}

/// Whether the characters `start..end` begin (`Front`) or end (`Back`) with `tail`.
pub fn tailmatch<E: Encoding>(
    text: Buffer<'_, E>,
    tail: Buffer<'_, E>,
    start: i64,
    end: i64,
    direction: StartPosition,
) -> bool {
    let tail = tail.trimmed();
    let m = E::count(tail.units());
    let Some((part, ..)) = window(text.trimmed(), m, start, end) else { return false };
    match direction {
        StartPosition::Front => part.units().starts_with(tail.units()),
        StartPosition::Back => part.units().ends_with(tail.units()),
    }
}

/// `str.startswith`
pub fn startswith<E: Encoding>(
    text: Buffer<'_, E>,
    prefix: Buffer<'_, E>,
    start: i64,
    end: i64,
) -> bool {
    tailmatch(text, prefix, start, end, StartPosition::Front)
}

/// `str.endswith`
pub fn endswith<E: Encoding>(
    text: Buffer<'_, E>,
    suffix: Buffer<'_, E>,
    start: i64,
    end: i64,
) -> bool {
    tailmatch(text, suffix, start, end, StartPosition::Back)
}
