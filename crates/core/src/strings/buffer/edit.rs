//! Functions that build new strings.
//!
//! Each writer has a companion that tells how many units it needs, so that the
//! destination can be allocated first. Companions return `None` if that size does
//! not fit into memory; what NumPy raises then depends on the ufunc.

use smallvec::SmallVec;

use super::find::{StartPosition, count};
use super::{Buffer, BufferMut, Encoding};
use crate::err;
use crate::error::{Error, Result};
use crate::strings::search::{self, Unit};

/// Which ends to strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripType {
    Left,
    Right,
    Both,
}

/// Where [`pad`] puts the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Justify {
    Center,
    Left,
    Right,
}

/// Limit of an allocation, like `PY_SSIZE_T_MAX`.
fn allocatable(size: usize) -> Option<usize> {
    (size <= isize::MAX as usize).then_some(size)
}

/// Units needed by [`concat()`].
pub fn concat_size<E: Encoding>(a: Buffer<'_, E>, b: Buffer<'_, E>) -> Option<usize> {
    allocatable(a.trimmed().len.checked_add(b.trimmed().len)?)
}

/// `a + b`
pub fn concat<E: Encoding>(
    a: Buffer<'_, E>,
    b: Buffer<'_, E>,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let (a, b) = (a.trimmed(), b.trimmed());
    let mut out = out.writer();
    out.put(a)?;
    out.put(b)?;
    Ok(out.finish())
}

/// Units needed by [`multiply`] to hold the whole product.
pub fn multiply_size<E: Encoding>(text: Buffer<'_, E>, reps: i64) -> Option<usize> {
    let len = text.trimmed().len;
    if len == 0 || reps < 1 {
        return Some(0);
    }
    allocatable(len.checked_mul(usize::try_from(reps).ok()?)?)
}

/// `text * reps`. As in NumPy, a fixed-width destination may be too short and
/// then receives the beginning of the product.
pub fn multiply<E: Encoding>(
    text: Buffer<'_, E>,
    reps: i64,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let text = text.trimmed();
    let width = out.width();
    let mut out = out.writer();
    if text.len == 0 || reps < 1 {
        return Ok(out.finish());
    }
    if E::FIXED && text.len == 1 {
        let code = E::code_at(text.units());
        out.fill(code, usize::try_from(reps).unwrap_or(usize::MAX).min(width))?;
        return Ok(out.finish());
    }
    let Some(size) = multiply_size(text, reps) else {
        return Err(Error::overflow(if E::FIXED {
            "Overflow detected in string multiply"
        } else {
            "Overflow encountered in string multiply"
        }));
    };
    let size = if E::FIXED { size.min(width) } else { size };
    for _ in 0..size / text.len {
        out.put(text)?;
    }
    out.put(text.sub(0, size % text.len))?;
    Ok(out.finish())
}

/// Unit positions of what is left of `text` after stripping the characters for
/// which `strip(character, units of the character, from the right)` holds.
fn strip_range<E: Encoding>(
    text: Buffer<'_, E>,
    kind: StripType,
    strip: impl Fn(u32, &[E::Unit], bool) -> bool,
) -> (usize, usize) {
    let units = text.units();
    let (mut start, mut stop) = (0, units.len());
    if kind != StripType::Right {
        while start < stop {
            let len = E::len_at(&units[start..]);
            if !strip(E::code_at(&units[start..]), &units[start..start + len], false) {
                break;
            }
            start += len;
        }
    }
    if kind != StripType::Left {
        while stop > start {
            let at = stop - E::len_before(&units[start..stop]);
            if !strip(E::code_at(&units[at..stop]), &units[at..stop], true) {
                break;
            }
            stop = at;
        }
    }
    (start, stop)
}

/// Remove whitespace. The result is never longer than `text`.
pub fn lrstrip_whitespace<E: Encoding>(
    text: Buffer<'_, E>,
    kind: StripType,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let text = text.trimmed();
    // NULs before trailing whitespace become trailing NULs, which fixed-width
    // strings cannot represent.
    let (start, stop) =
        strip_range(text, kind, |c, _, right| E::is_space(c) || (E::FIXED && right && c == 0));
    let mut out = out.writer();
    out.put(text.sub(start, stop))?;
    Ok(out.finish())
}

/// Remove the characters that occur in `chars`. The result is never longer than
/// `text`.
pub fn lrstrip_chars<E: Encoding>(
    text: Buffer<'_, E>,
    chars: Buffer<'_, E>,
    kind: StripType,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let (text, chars) = (text.trimmed(), chars.trimmed());
    let set = chars.units();
    // NumPy looks for one-byte characters only in as many bytes of the set as
    // the set has characters. That misses some if there are longer ones.
    let singles = &set[..E::count(set)];
    let (start, stop) = strip_range(text, kind, |_, units, _| match units {
        [single] => search::find_char(singles, *single).is_some(),
        _ => search::find(set, units).is_some(),
    });
    let mut out = out.writer();
    out.put(text.sub(start, stop))?;
    Ok(out.finish())
}

/// How often [`replace`] will replace `old` if asked for `limit` times, where a
/// negative limit means "always".
pub fn replace_count<E: Encoding>(text: Buffer<'_, E>, old: Buffer<'_, E>, limit: i64) -> i64 {
    let occurrences = count(text, old, 0, i64::MAX);
    if limit < 0 { occurrences } else { occurrences.min(limit) }
}

/// Units needed by [`replace`]. `count` must come from [`replace_count`].
pub fn replace_size<E: Encoding>(
    text: Buffer<'_, E>,
    old: Buffer<'_, E>,
    new: Buffer<'_, E>,
    count: i64,
) -> Option<usize> {
    let count = usize::try_from(count).unwrap_or(0);
    let kept = text.trimmed().len.checked_sub(count.checked_mul(old.trimmed().len)?)?;
    allocatable(count.checked_mul(new.trimmed().len)?.checked_add(kept)?)
}

/// Replace the first `count` occurrences of `old` by `new`; none if `count` is
/// not positive. An empty `old` is found around every character.
pub fn replace<E: Encoding>(
    text: Buffer<'_, E>,
    old: Buffer<'_, E>,
    new: Buffer<'_, E>,
    count: i64,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let (mut rest, old, new) = (text.trimmed(), old.trimmed(), new.trimmed());
    let mut out = out.writer();
    if old.len > 0 {
        for _ in 0..count {
            let Some(at) = search::find(rest.units(), old.units()) else { break };
            out.put(rest.sub(0, at))?;
            out.put(new)?;
            rest = rest.sub(at + old.len, rest.len);
        }
    } else if new.len > 0 {
        for i in 0..count {
            out.put(new)?;
            if i + 1 == count || rest.len == 0 {
                break;
            }
            let len = E::len_at(rest.units());
            out.put(rest.sub(0, len))?;
            rest = rest.sub(len, rest.len);
        }
    }
    out.put(rest)?;
    Ok(out.finish())
}

/// The size NumPy computes for the result of [`expandtabs`]: every tab counts its
/// spaces and every other character its *bytes*. For `Utf32` that is more than
/// the number of units, and `np.strings.expandtabs` returns such a dtype.
pub fn expandtabs_length<E: Encoding>(text: Buffer<'_, E>, tabsize: i64) -> Result<i64> {
    let mut rest = text.trimmed();
    let (mut new_len, mut line_pos) = (0i64, 0i64);
    while let Some(c) = rest.first() {
        if c == '\t' as u32 {
            if tabsize > 0 {
                let spaces = tabsize - line_pos % tabsize;
                line_pos = line_pos.wrapping_add(spaces);
                new_len = new_len.wrapping_add(spaces);
            }
        } else {
            line_pos = if is_line_end(c) { 0 } else { line_pos + 1 };
            new_len += rest.num_bytes_next_character() as i64;
        }
        // The previous length was small, so an overflow shows as a negative number.
        if new_len > i32::MAX as i64 || new_len < 0 {
            return Err(Error::overflow("new string is too long"));
        }
        rest.advance(1);
    }
    Ok(new_len)
}

fn is_line_end(c: u32) -> bool {
    c == '\n' as u32 || c == '\r' as u32
}

/// Replace tabs by spaces up to the next multiple of `tabsize`, or by nothing if
/// it is not positive.
pub fn expandtabs<E: Encoding>(
    text: Buffer<'_, E>,
    tabsize: i64,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let mut rest = text.trimmed();
    let mut out = out.writer();
    let mut line_pos = 0i64;
    // Units since the last tab, to be copied in one go.
    let mut at = 0;
    while at < rest.len {
        let c = E::code_at(&rest.units()[at..]);
        if c == '\t' as u32 {
            out.put(rest.sub(0, at))?;
            rest = rest.sub(at + 1, rest.len);
            at = 0;
            if tabsize > 0 {
                let spaces = tabsize - line_pos % tabsize;
                out.fill(' ' as u32, spaces as usize)?;
                // No overflow: that many spaces were just stored.
                line_pos += spaces;
            }
        } else {
            line_pos = if is_line_end(c) { 0 } else { line_pos + 1 };
            at += E::len_at(&rest.units()[at..]);
        }
    }
    out.put(rest)?;
    Ok(out.finish())
}

/// Characters to add so that `text` has `width` characters.
fn missing<E: Encoding>(text: Buffer<'_, E>, width: i64) -> usize {
    usize::try_from(width).unwrap_or(0).saturating_sub(E::count(text.units()))
}

/// Units needed by [`pad`], and with `fill = '0'` by [`zfill`].
pub fn pad_size<E: Encoding>(text: Buffer<'_, E>, width: i64, fill: u32) -> Option<usize> {
    let text = text.trimmed();
    let fill_len = E::encode(fill, &mut [E::Unit::NUL; 4]);
    allocatable(missing(text, width).checked_mul(fill_len)?.checked_add(text.len)?)
}

/// Checks a UTF-32 fill character that is to pad byte strings.
pub fn ascii_fill_char(fill: u32) -> Result<u32> {
    if fill > 0x7f {
        return Err(Error::value("non-ascii fill character is not allowed when buffer is ascii"));
    }
    Ok(fill)
}

/// Extend `text` with `fill` to `width` characters: `str.center`, `str.ljust`
/// and `str.rjust`.
pub fn pad<E: Encoding>(
    text: Buffer<'_, E>,
    width: i64,
    fill: u32,
    justify: Justify,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let text = text.trimmed();
    let pad = missing(text, width);
    let left = match justify {
        // An odd rest goes to the left if the width is odd.
        Justify::Center => pad / 2 + (pad & width as usize & 1),
        Justify::Left => 0,
        Justify::Right => pad,
    };
    let mut out = out.writer();
    out.fill(fill, left)?;
    out.put(text)?;
    out.fill(fill, pad - left)?;
    Ok(out.finish())
}

/// Fill with zeros on the left, behind a sign: `str.zfill`.
pub fn zfill<E: Encoding>(text: Buffer<'_, E>, width: i64, out: BufferMut<'_, E>) -> Result<usize> {
    let text = text.trimmed();
    let is_sign = |c: u32| c == '+' as u32 || c == '-' as u32;
    let sign_len = text.first().is_some_and(is_sign) as usize;
    let mut out = out.writer();
    out.put(text.sub(0, sign_len))?;
    out.fill('0' as u32, missing(text, width))?;
    out.put(text.sub(sign_len, text.len))?;
    Ok(out.finish())
}

/// The three parts of `text` around the separator at character `position`, which
/// is what [`find`](super::find()) (`Front`) or [`rfind`](super::rfind()) (`Back`)
/// returned for the whole text.
fn partition_parts<'a, E: Encoding>(
    text: Buffer<'a, E>,
    sep: Buffer<'a, E>,
    position: i64,
    direction: StartPosition,
) -> Result<[Buffer<'a, E>; 3]> {
    let (text, sep) = (text.trimmed(), sep.trimmed());
    let empty = text.sub(0, 0);
    if sep.len == 0 {
        return Err(Error::value("empty separator"));
    }
    let Ok(position) = usize::try_from(position) else {
        return Ok(match direction {
            StartPosition::Front => [text, empty, empty],
            StartPosition::Back => [empty, empty, text],
        });
    };
    let at = text.offset_of(position);
    if text.len - at < sep.len {
        return Err(err!(Value, "position {position} of the separator is out of range"));
    }
    Ok([text.sub(0, at), sep, text.sub(at + sep.len, text.len)])
}

/// Units needed by the three results of [`partition`].
pub fn partition_sizes<E: Encoding>(
    text: Buffer<'_, E>,
    sep: Buffer<'_, E>,
    position: i64,
    direction: StartPosition,
) -> Result<[usize; 3]> {
    Ok(partition_parts(text, sep, position, direction)?.map(|part| part.len))
}

/// `str.partition` (`Front`) and `str.rpartition` (`Back`). `position` is the
/// result of `find` or `rfind`; if it is negative, everything goes to the first
/// or the last part.
pub fn partition<E: Encoding>(
    text: Buffer<'_, E>,
    sep: Buffer<'_, E>,
    position: i64,
    direction: StartPosition,
    out: [BufferMut<'_, E>; 3],
) -> Result<[usize; 3]> {
    let parts = partition_parts(text, sep, position, direction)?;
    let mut sizes = [0; 3];
    for ((part, out), size) in parts.into_iter().zip(out).zip(&mut sizes) {
        let mut out = out.writer();
        out.put(part)?;
        *size = out.finish();
    }
    Ok(sizes)
}

/// `PySlice_AdjustIndices`: resolve `start` and `stop` for a sequence of `len`
/// elements and count the selected ones. `step` must not be 0.
pub fn adjust_slice_indices(len: usize, start: i64, stop: i64, step: i64) -> (i64, i64, usize) {
    let len = len as i64;
    let limit = |i: i64| {
        if i < 0 {
            if i + len < 0 { if step < 0 { -1 } else { 0 } } else { i + len }
        } else if i >= len {
            if step < 0 { len - 1 } else { len }
        } else {
            i
        }
    };
    let (start, stop) = (limit(start), limit(stop));
    let distance = if step < 0 { start - stop } else { stop - start };
    let count = if distance > 0 { (distance as u64 - 1) / step.unsigned_abs() + 1 } else { 0 };
    (start, stop, count as usize)
}

/// What `text[start:stop:step]` selects, as unit positions.
enum Selection {
    Range(usize, usize),
    /// Single units: the first one, the distance and the number.
    Units(usize, isize, usize),
    /// Characters of different lengths: the first one, the distance and the number.
    Characters(usize, isize, usize),
}

/// Where every character starts, followed by the end of the text.
type Offsets = SmallVec<[usize; 128]>;

/// Unit positions of the selected characters.
fn ranges(
    offsets: &Offsets,
    first: usize,
    step: isize,
    count: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..count).map(move |i| {
        // Without overflow even for an extreme step, because then `count` is 1.
        let index = first.wrapping_add_signed(i as isize * step);
        (offsets[index], offsets[index + 1])
    })
}

/// Fills `offsets` only if not all characters are single units.
fn select<E: Encoding>(
    text: Buffer<'_, E>,
    start: i64,
    stop: i64,
    step: i64,
    offsets: &mut Offsets,
) -> Result<Selection> {
    if step == 0 {
        return Err(Error::value("slice step cannot be zero"));
    }
    let units = text.units();
    let single = E::FIXED || units.iter().fold(true, |ascii, c| ascii & (c.code() < 0x80));
    if !single {
        let mut at = 0;
        while at < units.len() {
            offsets.push(at);
            at += E::len_at(&units[at..]);
        }
        offsets.push(at);
    }
    let len = if single { units.len() } else { offsets.len() - 1 };
    let (start, _, count) = adjust_slice_indices(len, start, stop, step);
    if count == 0 {
        return Ok(Selection::Range(0, 0));
    }
    let first = start as usize;
    Ok(match (single, step) {
        (true, 1) => Selection::Range(first, first + count),
        (true, _) => Selection::Units(first, step as isize, count),
        (false, 1) => Selection::Range(offsets[first], offsets[first + count]),
        (false, _) => Selection::Characters(first, step as isize, count),
    })
}

/// Units needed by [`slice()`].
pub fn slice_size<E: Encoding>(
    text: Buffer<'_, E>,
    start: i64,
    stop: i64,
    step: i64,
) -> Result<usize> {
    let mut offsets = Offsets::new();
    Ok(match select(text.trimmed(), start, stop, step, &mut offsets)? {
        Selection::Range(from, to) => to - from,
        Selection::Units(_, _, count) => count,
        Selection::Characters(first, step, count) => {
            ranges(&offsets, first, step, count).map(|(from, to)| to - from).sum()
        }
    })
}

/// `text[start:stop:step]` on characters. Use `i64::MIN` and `i64::MAX` for
/// omitted bounds, as `np.strings.slice` does.
pub fn slice<E: Encoding>(
    text: Buffer<'_, E>,
    start: i64,
    stop: i64,
    step: i64,
    out: BufferMut<'_, E>,
) -> Result<usize> {
    let text = text.trimmed();
    let mut out = out.writer();
    let mut offsets = Offsets::new();
    match select(text, start, stop, step, &mut offsets)? {
        Selection::Range(from, to) => out.put(text.sub(from, to))?,
        Selection::Units(first, step, count) => out.put_strided(text, first, step, count)?,
        Selection::Characters(first, step, count) => {
            for (from, to) in ranges(&offsets, first, step, count) {
                out.put(text.sub(from, to))?;
            }
        }
    }
    Ok(out.finish())
}
