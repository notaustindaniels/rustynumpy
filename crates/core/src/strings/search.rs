//! Substring search (`umath/string_fastsearch.h`).
//!
//! The same three algorithms as NumPy and CPython, chosen by the same rules: a
//! mix of Boyer-Moore-Horspool and a Bloom filter for short inputs, Crochemore
//! and Perrin's two-way algorithm for long ones, and in between a version of the
//! first that switches to the second when it makes slow progress. The worst case
//! of a forward search is therefore linear in the size of the text.

use std::cmp::Ordering;
use std::fmt;

/// One unit of stored text: a byte, or a UTF-32 code unit.
pub trait Unit: Copy + Eq + fmt::Debug + 'static {
    /// The unit that pads fixed-width strings.
    const NUL: Self;
    /// Numerical value.
    fn code(self) -> u32;
    /// The unit with the low bits of `code`.
    fn from_code(code: u32) -> Self;
    /// Lexicographic order by value.
    #[inline]
    fn compare(a: &[Self], b: &[Self]) -> Ordering {
        a.iter().map(|c| c.code()).cmp(b.iter().map(|c| c.code()))
    }
}

impl Unit for u8 {
    const NUL: u8 = 0;
    #[inline(always)]
    fn code(self) -> u32 {
        self as u32
    }
    #[inline(always)]
    fn from_code(code: u32) -> u8 {
        code as u8
    }
    #[inline]
    fn compare(a: &[u8], b: &[u8]) -> Ordering {
        // Most strings differ early, which is not worth a call of `memcmp`.
        if let (Some(a), Some(b)) = (a.first_chunk::<8>(), b.first_chunk::<8>()) {
            let (a, b) = (u64::from_be_bytes(*a), u64::from_be_bytes(*b));
            if a != b {
                return a.cmp(&b);
            }
        }
        a.cmp(b)
    }
}

impl Unit for u32 {
    const NUL: u32 = 0;
    #[inline(always)]
    fn code(self) -> u32 {
        self
    }
    #[inline(always)]
    fn from_code(code: u32) -> u32 {
        code
    }
}

/// A native-endian UTF-32 code unit without alignment requirement, because
/// array memory may be unaligned.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Ucs4([u8; 4]);

impl Unit for Ucs4 {
    const NUL: Ucs4 = Ucs4([0; 4]);
    #[inline(always)]
    fn code(self) -> u32 {
        u32::from_ne_bytes(self.0)
    }
    #[inline(always)]
    fn from_code(code: u32) -> Ucs4 {
        Ucs4(code.to_ne_bytes())
    }
}

impl fmt::Debug for Ucs4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U+{:04X}", self.code())
    }
}

/// What [`fastsearch`] looks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Number of non-overlapping occurrences (`FAST_COUNT`).
    Count,
    /// Position of the first occurrence (`FAST_SEARCH`).
    Search,
    /// Position of the last occurrence (`FAST_RSEARCH`).
    RSearch,
}

/// Search with NumPy's calling convention: -1 means "not found". When counting,
/// -1 means that no match is possible (needle empty or longer than the text, or
/// `max_count == 0`); a negative `max_count` means "no limit".
pub fn fastsearch<U: Unit>(s: &[U], p: &[U], max_count: isize, mode: Mode) -> isize {
    let (n, m) = (s.len(), p.len());
    if m == 0 || n < m || (mode == Mode::Count && max_count == 0) {
        return -1;
    }
    let position = |found: Option<usize>| found.map_or(-1, |i| i as isize);
    match mode {
        Mode::Search => position(find(s, p)),
        Mode::RSearch => position(rfind(s, p)),
        Mode::Count => {
            let limit = if max_count < 0 { usize::MAX } else { max_count as usize };
            count(s, p, limit) as isize
        }
    }
}

/// Position of the first occurrence of `p` in `s`; `None` for an empty needle.
pub fn find<U: Unit>(s: &[U], p: &[U]) -> Option<usize> {
    let (n, m) = (s.len(), p.len());
    if m == 0 || n < m {
        return None;
    }
    if m == 1 {
        return find_char(s, p[0]);
    }
    match Algorithm::choose(n, m) {
        Algorithm::Default => horspool::<U, false>(s, p, 1, Mode::Search),
        Algorithm::TwoWay => TwoWay::new(p).find(s),
        Algorithm::Adaptive => horspool::<U, true>(s, p, 1, Mode::Search),
    }
}

/// Number of non-overlapping occurrences of `p` in `s`, but at most `max_count`;
/// 0 for an empty needle.
pub fn count<U: Unit>(s: &[U], p: &[U], max_count: usize) -> usize {
    let (n, m) = (s.len(), p.len());
    if m == 0 || n < m || max_count == 0 {
        return 0;
    }
    if m == 1 {
        return count_char(s, p[0], max_count);
    }
    match Algorithm::choose(n, m) {
        Algorithm::Default => horspool::<U, false>(s, p, max_count, Mode::Count),
        Algorithm::TwoWay => Some(TwoWay::new(p).count(s, max_count)),
        Algorithm::Adaptive => horspool::<U, true>(s, p, max_count, Mode::Count),
    }
    .unwrap_or(0)
}

enum Algorithm {
    Default,
    TwoWay,
    Adaptive,
}

impl Algorithm {
    fn choose(n: usize, m: usize) -> Algorithm {
        if n < 2500 || (m < 100 && n < 30000) || m < 6 {
            Algorithm::Default
        } else if (m >> 2) * 3 < (n >> 2) {
            // The needle is short compared to the text, so the O(m) preparation
            // of the two-way algorithm surely pays off.
            Algorithm::TwoWay
        } else {
            Algorithm::Adaptive
        }
    }
}

/// Texts up to this length are scanned one by one.
const CHUNK_CUT_OFF: usize = 15;
const CHUNK: usize = 32;

#[inline]
fn chunk_contains<U: Unit>(chunk: &[U; CHUNK], ch: U) -> bool {
    // No early exit, so that the comparison is vectorised.
    chunk.iter().fold(false, |any, &c| any | (c == ch))
}

/// Position of the first `ch` in `s` (`memchr`).
pub fn find_char<U: Unit>(s: &[U], ch: U) -> Option<usize> {
    if s.len() <= CHUNK_CUT_OFF {
        return s.iter().position(|&c| c == ch);
    }
    let (chunks, tail) = s.as_chunks::<CHUNK>();
    for (k, chunk) in chunks.iter().enumerate() {
        if chunk_contains(chunk, ch) {
            return chunk.iter().position(|&c| c == ch).map(|i| k * CHUNK + i);
        }
    }
    tail.iter().position(|&c| c == ch).map(|i| chunks.len() * CHUNK + i)
}

/// Position of the last `ch` in `s` (`memrchr`).
pub fn rfind_char<U: Unit>(s: &[U], ch: U) -> Option<usize> {
    if s.len() <= CHUNK_CUT_OFF {
        return s.iter().rposition(|&c| c == ch);
    }
    let (head, chunks) = s.as_rchunks::<CHUNK>();
    for (k, chunk) in chunks.iter().enumerate().rev() {
        if chunk_contains(chunk, ch) {
            return chunk.iter().rposition(|&c| c == ch).map(|i| head.len() + k * CHUNK + i);
        }
    }
    head.iter().rposition(|&c| c == ch)
}

/// Number of `ch` in `s`, but at most `max_count`.
pub fn count_char<U: Unit>(s: &[U], ch: U, max_count: usize) -> usize {
    let mut count = 0;
    for chunk in s.chunks(4096) {
        count += chunk.iter().map(|&c| (c == ch) as usize).sum::<usize>();
        if count >= max_count {
            return max_count;
        }
    }
    count
}

/// Set of characters that answers "surely not in the needle" with one bit test.
#[derive(Clone, Copy)]
struct Bloom(u64);

impl Bloom {
    fn new<U: Unit>(p: &[U]) -> Bloom {
        Bloom(p.iter().fold(0, |mask, c| mask | 1 << (c.code() & 63)))
    }
    #[inline(always)]
    fn may_contain<U: Unit>(self, c: U) -> bool {
        self.0 >> (c.code() & 63) & 1 != 0
    }
}

/// Forward search or count for needles of at least 2 units.
///
/// With `ADAPTIVE`, the two-way algorithm takes over once the characters
/// compared in vain predict that its preparation is worth it.
fn horspool<U: Unit, const ADAPTIVE: bool>(
    s: &[U],
    p: &[U],
    max_count: usize,
    mode: Mode,
) -> Option<usize> {
    let (n, m) = (s.len(), p.len());
    let w = n - m;
    let mlast = m - 1;
    let last = p[mlast];
    let bloom = Bloom::new(p);
    // Distance to skip when the last character matched but the rest did not.
    let gap = p[..mlast].iter().rposition(|&c| c == last).map_or(mlast, |i| mlast - i - 1);

    let (mut count, mut hits) = (0, 0);
    let mut i = 0;
    while i <= w {
        let candidate = s[i + mlast] == last;
        if candidate {
            let j = s[i..i + mlast].iter().zip(p).take_while(|(a, b)| a == b).count();
            if j == mlast {
                if mode != Mode::Count {
                    return Some(i);
                }
                count += 1;
                if count == max_count {
                    return Some(max_count);
                }
                i += m;
                continue;
            }
            hits += j + 1;
            if ADAPTIVE && hits > m / 4 && w - i > 2000 {
                let two_way = TwoWay::new(p);
                return if mode == Mode::Search {
                    two_way.find(&s[i..]).map(|found| found + i)
                } else {
                    Some(count + two_way.count(&s[i..], max_count - count))
                };
            }
        }
        // The character behind the window must be part of the next match.
        if i == w || !bloom.may_contain(s[i + m]) {
            i += m;
        } else if candidate {
            i += gap;
        }
        i += 1;
    }
    (mode == Mode::Count).then_some(count)
}

/// Position of the last occurrence of `p` in `s`; `None` for an empty needle.
pub fn rfind<U: Unit>(s: &[U], p: &[U]) -> Option<usize> {
    let (n, m) = (s.len(), p.len());
    if m == 0 || n < m {
        return None;
    }
    let first = p[0];
    if m == 1 {
        return rfind_char(s, first);
    }
    let bloom = Bloom::new(p);
    let skip = p[1..].iter().position(|&c| c == first).unwrap_or(m - 1);

    let mut i = n - m;
    loop {
        let candidate = s[i] == first;
        if candidate && s[i + 1..i + m] == p[1..] {
            return Some(i);
        }
        let step = if i > 0 && !bloom.may_contain(s[i - 1]) {
            m + 1
        } else if candidate {
            skip + 1
        } else {
            1
        };
        i = i.checked_sub(step)?;
    }
}

const TABLE_SIZE: usize = 64;

#[inline(always)]
fn slot<U: Unit>(c: U) -> usize {
    c.code() as usize % TABLE_SIZE
}

/// A needle prepared for Crochemore and Perrin's two-way algorithm, combined
/// with a Boyer-Moore "bad character" table. Useful to search many texts.
pub struct TwoWay<'a, U> {
    needle: &'a [U],
    /// Critical factorization: the needle is `needle[..cut]` + `needle[cut..]`.
    cut: usize,
    /// The period of the needle if it is periodic, else a lower bound of it.
    period: usize,
    /// Distance from the last character to the previous one in the same slot.
    gap: usize,
    is_periodic: bool,
    /// How far the window can move given the text character at its end.
    table: [u8; TABLE_SIZE],
}

/// Start of the lexicographically largest suffix of `needle` and the period of
/// that suffix, for the normal or the reversed order of the alphabet.
fn largest_suffix<U: Unit>(needle: &[U], invert_alphabet: bool) -> (usize, usize) {
    let (mut max_suffix, mut candidate, mut k, mut period) = (0, 1, 0, 1);
    while candidate + k < needle.len() {
        let a = needle[candidate + k].code();
        let b = needle[max_suffix + k].code();
        if if invert_alphabet { b < a } else { a < b } {
            // The candidate is smaller, and so are the suffixes starting in what
            // was compared. All shorter periods are ruled out.
            candidate += k + 1;
            k = 0;
            period = candidate - max_suffix;
        } else if a == b {
            if k + 1 != period {
                k += 1;
            } else {
                candidate += period;
                k = 0;
            }
        } else {
            max_suffix = candidate;
            candidate += 1;
            k = 0;
            period = 1;
        }
    }
    (max_suffix, period)
}

impl<'a, U: Unit> TwoWay<'a, U> {
    /// Prepare `needle`, in time proportional to its length. Panics if it is empty.
    pub fn new(needle: &'a [U]) -> Self {
        let m = needle.len();
        assert!(m > 0, "empty needle");
        let (cut1, period1) = largest_suffix(needle, false);
        let (cut2, period2) = largest_suffix(needle, true);
        let (cut, mut period) = if cut1 > cut2 { (cut1, period1) } else { (cut2, period2) };

        let is_periodic = needle[..cut] == needle[period..period + cut];
        let mut gap = 0;
        if !is_periodic {
            period = cut.max(m - cut) + 1;
            let last = slot(needle[m - 1]);
            gap = needle[..m - 1].iter().rposition(|&c| slot(c) == last).map_or(m, |i| m - 1 - i);
        }

        let not_found_shift = m.min(u8::MAX as usize);
        let mut table = [not_found_shift as u8; TABLE_SIZE];
        for (shift, &c) in needle.iter().rev().enumerate().take(not_found_shift).rev() {
            table[slot(c)] = shift as u8;
        }
        TwoWay { needle, cut, period, gap, is_periodic, table }
    }

    /// Position of the first occurrence.
    pub fn find(&self, haystack: &[U]) -> Option<usize> {
        if self.is_periodic { self.find_periodic(haystack) } else { self.find_aperiodic(haystack) }
    }

    /// Number of non-overlapping occurrences, but at most `max_count`.
    pub fn count(&self, mut haystack: &[U], max_count: usize) -> usize {
        let mut count = 0;
        while count < max_count {
            let Some(at) = self.find(haystack) else { break };
            count += 1;
            haystack = &haystack[at + self.needle.len()..];
        }
        count
    }

    /// Move the end of the window to the next character that can end a match.
    #[inline]
    fn skip(&self, haystack: &[U], mut window_last: usize) -> Option<usize> {
        loop {
            let shift = self.table[slot(*haystack.get(window_last)?)] as usize;
            if shift == 0 {
                return Some(window_last);
            }
            window_last += shift;
        }
    }

    fn find_periodic(&self, haystack: &[U]) -> Option<usize> {
        let (needle, m, cut) = (self.needle, self.needle.len(), self.cut);
        // Length of the needle's prefix that is known to match already.
        let mut memory = 0;
        let mut window_last = self.skip(haystack, m - 1)?;
        loop {
            let window = &haystack[window_last + 1 - m..=window_last];
            let start = cut.max(memory);
            if let Some(i) = (start..m).find(|&i| needle[i] != window[i]) {
                memory = 0;
                window_last = self.skip(haystack, window_last + i - cut + 1)?;
                continue;
            }
            if (memory..cut).all(|i| needle[i] == window[i]) {
                return Some(window_last + 1 - m);
            }
            window_last += self.period;
            memory = m - self.period;
            let shift = self.table[slot(*haystack.get(window_last)?)] as usize;
            if shift != 0 {
                // The mismatch is to the right of where the comparison would
                // start, so jump at least as far as for one at that place.
                let jump = cut.max(memory) - cut + 1;
                memory = 0;
                window_last = self.skip(haystack, window_last + shift.max(jump))?;
            }
        }
    }

    fn find_aperiodic(&self, haystack: &[U]) -> Option<usize> {
        let (needle, m, cut, gap) = (self.needle, self.needle.len(), self.cut, self.gap);
        let period = gap.max(self.period);
        let gap_jump_end = m.min(cut + gap);
        let mut window_last = self.skip(haystack, m - 1)?;
        loop {
            let window = &haystack[window_last + 1 - m..=window_last];
            let jump = if (cut..gap_jump_end).any(|i| needle[i] != window[i]) {
                gap
            } else if let Some(i) = (gap_jump_end..m).find(|&i| needle[i] != window[i]) {
                i - cut + 1
            } else if needle[..cut] != window[..cut] {
                period
            } else {
                return Some(window_last + 1 - m);
            };
            window_last = self.skip(haystack, window_last + jump)?;
        }
    }
}
