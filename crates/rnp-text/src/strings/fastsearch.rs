//! Substring search, ported from `_core/src/umath/string_fastsearch.h`, which
//! is CPython's `stringlib/fastsearch.h`.
//!
//! Short searches use a mix of Boyer-Moore and Horspool, long ones Crochemore
//! and Perrin's two-way algorithm with a table of shifts, which bounds the
//! worst case to linear time.  See CPython's
//! `Objects/stringlib/stringlib_find_two_way_notes.txt`.

use super::unit::CodeUnit;

/// Finds the first occurrence of `needle`.  `None` if there is none or if
/// `needle` is empty (callers handle empty needles).
#[inline]
pub fn find<T: CodeUnit>(haystack: &[T], needle: &[T]) -> Option<usize> {
    let (n, m) = (haystack.len(), needle.len());
    if n < m || m == 0 {
        return None;
    }
    if m == 1 {
        return find_char(haystack, needle[0]);
    }
    if n < 2500 || (m < 100 && n < 30000) || m < 6 {
        default_find(haystack, needle)
    } else if (m >> 2) * 3 < (n >> 2) {
        // 33% threshold: the start-up cost of the two-way algorithm, linear
        // in the needle, pays off.
        two_way(haystack, &Prework::new(needle))
    } else {
        adaptive_find(haystack, needle)
    }
}

/// Finds the last occurrence of `needle`.  `None` if there is none or if
/// `needle` is empty.
#[inline]
pub fn rfind<T: CodeUnit>(haystack: &[T], needle: &[T]) -> Option<usize> {
    let (n, m) = (haystack.len(), needle.len());
    if n < m || m == 0 {
        return None;
    }
    if m == 1 {
        return rfind_char(haystack, needle[0]);
    }
    default_rfind(haystack, needle)
}

/// Counts non-overlapping occurrences of `needle`, stopping at `max_count`.
/// An empty needle is never counted.
#[inline]
pub fn count<T: CodeUnit>(haystack: &[T], needle: &[T], max_count: usize) -> usize {
    let (n, m) = (haystack.len(), needle.len());
    if n < m || m == 0 || max_count == 0 {
        return 0;
    }
    if m == 1 {
        return count_char(haystack, needle[0]).min(max_count);
    }
    if n < 2500 || (m < 100 && n < 30000) || m < 6 {
        default_count(haystack, needle, max_count)
    } else if (m >> 2) * 3 < (n >> 2) {
        two_way_count(haystack, needle, max_count)
    } else {
        adaptive_count(haystack, needle, max_count)
    }
}

/// Index of the first `ch` in `s`.
#[inline]
pub fn find_char<T: CodeUnit>(s: &[T], ch: T) -> Option<usize> {
    // Testing a whole block without an early exit is what lets the compiler
    // use vector instructions; NumPy calls `memchr`/`wmemchr` here.
    const BLOCK: usize = 32;
    let mut offset = 0;
    let mut rest = s;
    while let Some((block, tail)) = rest.split_first_chunk::<BLOCK>() {
        if block.iter().fold(false, |hit, &c| hit | (c == ch)) {
            break;
        }
        offset += BLOCK;
        rest = tail;
    }
    rest.iter().position(|&c| c == ch).map(|i| offset + i)
}

/// Index of the last `ch` in `s`.
#[inline]
pub fn rfind_char<T: CodeUnit>(s: &[T], ch: T) -> Option<usize> {
    const BLOCK: usize = 32;
    let mut rest = s;
    while let Some((head, block)) = rest.split_last_chunk::<BLOCK>() {
        if block.iter().fold(false, |hit, &c| hit | (c == ch)) {
            break;
        }
        rest = head;
    }
    rest.iter().rposition(|&c| c == ch)
}

#[inline]
fn count_char<T: CodeUnit>(s: &[T], ch: T) -> usize {
    s.iter().filter(|&&c| c == ch).count()
}

#[inline]
fn bloom_bit<T: CodeUnit>(c: T) -> u64 {
    1 << (c.to_u32() & 63)
}

/// Bloom filter of the needle's characters, and how far the needle can move
/// after a mismatch when its last character matched.
#[inline]
fn bloom_and_gap<T: CodeUnit>(needle: &[T]) -> (u64, usize) {
    let mlast = needle.len() - 1;
    let last = needle[mlast];
    let mut mask = bloom_bit(last);
    let mut gap = mlast;
    for (i, &c) in needle[..mlast].iter().enumerate() {
        mask |= bloom_bit(c);
        if c == last {
            gap = mlast - i - 1;
        }
    }
    (mask, gap)
}

/// What a search loop does with a match or a partial match.
trait Visitor {
    type Output;
    /// Called for a match at `i`; `Some` ends the search.
    fn matched(&mut self, i: usize) -> Option<Self::Output>;
    /// Called when the last character matched at `i` but only the first
    /// `prefix` other characters did; `Some` ends the search.
    fn mismatched(&mut self, i: usize, prefix: usize) -> Option<Self::Output>;
    /// Called when the haystack is exhausted.
    fn finished(self) -> Self::Output;
}

/// The loop shared by `default_find` and `adaptive_find`.
#[inline]
fn horspool<T: CodeUnit, V: Visitor>(s: &[T], p: &[T], mut visitor: V) -> V::Output {
    let (n, m) = (s.len(), p.len());
    assert!(2 <= m && m <= n);
    let w = n - m;
    let mlast = m - 1;
    let last = p[mlast];
    let (mask, gap) = bloom_and_gap(p);

    // Whether a character after the window can be part of a match.
    let possible = |next: T| mask & bloom_bit(next) != 0;

    let mut i = 0;
    while i < w {
        // SAFETY: i < w = n - m, hence i + m < n.
        let (window, next) = unsafe { (s.get_unchecked(i..i + m), *s.get_unchecked(i + m)) };
        if window[mlast] == last {
            let mismatch = window[..mlast].iter().zip(p).position(|(a, b)| a != b);
            match mismatch {
                None => {
                    if let Some(result) = visitor.matched(i) {
                        return result;
                    }
                    i += m;
                }
                Some(prefix) => {
                    if let Some(result) = visitor.mismatched(i, prefix) {
                        return result;
                    }
                    i += 1 + if possible(next) { gap } else { m };
                }
            }
        } else if possible(next) {
            i += 1;
        } else {
            i += 1 + m;
        }
    }
    // No character follows the last window.
    if i == w
        && s[w..] == *p
        && let Some(result) = visitor.matched(w)
    {
        return result;
    }
    visitor.finished()
}

struct First;

impl Visitor for First {
    type Output = Option<usize>;
    #[inline]
    fn matched(&mut self, i: usize) -> Option<Self::Output> {
        Some(Some(i))
    }
    #[inline]
    fn mismatched(&mut self, _: usize, _: usize) -> Option<Self::Output> {
        None
    }
    #[inline]
    fn finished(self) -> Self::Output {
        None
    }
}

fn default_find<T: CodeUnit>(s: &[T], p: &[T]) -> Option<usize> {
    horspool(s, p, First)
}

struct Count {
    count: usize,
    max_count: usize,
}

impl Visitor for Count {
    type Output = usize;
    #[inline]
    fn matched(&mut self, _: usize) -> Option<usize> {
        self.count += 1;
        (self.count == self.max_count).then_some(self.count)
    }
    #[inline]
    fn mismatched(&mut self, _: usize, _: usize) -> Option<usize> {
        None
    }
    #[inline]
    fn finished(self) -> usize {
        self.count
    }
}

fn default_count<T: CodeUnit>(s: &[T], p: &[T], max_count: usize) -> usize {
    let visitor = Count {
        count: 0,
        max_count,
    };
    horspool(s, p, visitor)
}

/// Decides when the comparisons spent on partial matches justify switching to
/// the two-way algorithm for the rest of the haystack.
struct Effort {
    hits: usize,
    needle: usize,
    last_start: usize,
}

impl Effort {
    fn new(n: usize, m: usize) -> Self {
        Effort {
            hits: 0,
            needle: m,
            last_start: n - m,
        }
    }

    #[inline]
    fn exceeded(&mut self, i: usize, prefix: usize) -> bool {
        self.hits += prefix + 1;
        self.hits > self.needle / 4 && self.last_start - i > 2000
    }
}

struct AdaptiveFirst<'a, T> {
    s: &'a [T],
    p: &'a [T],
    effort: Effort,
}

impl<T: CodeUnit> Visitor for AdaptiveFirst<'_, T> {
    type Output = Option<usize>;
    #[inline]
    fn matched(&mut self, i: usize) -> Option<Self::Output> {
        Some(Some(i))
    }
    #[inline]
    fn mismatched(&mut self, i: usize, prefix: usize) -> Option<Self::Output> {
        self.effort
            .exceeded(i, prefix)
            .then(|| two_way(&self.s[i..], &Prework::new(self.p)).map(|r| r + i))
    }
    #[inline]
    fn finished(self) -> Self::Output {
        None
    }
}

fn adaptive_find<T: CodeUnit>(s: &[T], p: &[T]) -> Option<usize> {
    let effort = Effort::new(s.len(), p.len());
    horspool(s, p, AdaptiveFirst { s, p, effort })
}

struct AdaptiveCount<'a, T> {
    s: &'a [T],
    p: &'a [T],
    effort: Effort,
    count: Count,
}

impl<T: CodeUnit> Visitor for AdaptiveCount<'_, T> {
    type Output = usize;
    #[inline]
    fn matched(&mut self, i: usize) -> Option<usize> {
        self.count.matched(i)
    }
    #[inline]
    fn mismatched(&mut self, i: usize, prefix: usize) -> Option<usize> {
        self.effort.exceeded(i, prefix).then(|| {
            let Count { count, max_count } = self.count;
            count + two_way_count(&self.s[i..], self.p, max_count - count)
        })
    }
    #[inline]
    fn finished(self) -> usize {
        self.count.count
    }
}

fn adaptive_count<T: CodeUnit>(s: &[T], p: &[T], max_count: usize) -> usize {
    let visitor = AdaptiveCount {
        s,
        p,
        effort: Effort::new(s.len(), p.len()),
        count: Count {
            count: 0,
            max_count,
        },
    };
    horspool(s, p, visitor)
}

fn default_rfind<T: CodeUnit>(s: &[T], p: &[T]) -> Option<usize> {
    let (n, m) = (s.len(), p.len());
    assert!(2 <= m && m <= n);
    let first = p[0];
    let mut mask = bloom_bit(first);
    let mut skip = m - 1;
    for i in (1..m).rev() {
        mask |= bloom_bit(p[i]);
        if p[i] == first {
            skip = i - 1;
        }
    }

    // One more than the start of the window, so that zero ends the loop.
    let mut end = n - m + 1;
    while end > 0 {
        let i = end - 1;
        // SAFETY: i <= n - m, because `end` only decreases.
        let window = unsafe { s.get_unchecked(i..i + m) };
        // Whether the character before the window can be part of a match.
        let previous_possible = || i == 0 || mask & bloom_bit(s[i - 1]) != 0;
        if window[0] == first {
            if window[1..].iter().zip(&p[1..]).all(|(a, b)| a == b) {
                return Some(i);
            }
            end = i.saturating_sub(if previous_possible() { skip } else { m });
        } else {
            end = i.saturating_sub(if previous_possible() { 0 } else { m });
        }
    }
    None
}

/// Finds the start of the lexicographically largest suffix of `needle`, and
/// the period of that suffix.  `inverted` reverses the order of characters.
fn lex_search<T: CodeUnit>(needle: &[T], inverted: bool) -> (usize, usize) {
    let mut max_suffix = 0;
    let mut candidate = 1;
    let mut k = 0;
    let mut period = 1;

    while candidate + k < needle.len() {
        // Every iteration increases candidate + k + max_suffix.
        let a = needle[candidate + k];
        let b = needle[max_suffix + k];
        if if inverted { b < a } else { a < b } {
            // Fell short of max_suffix.  The next k + 1 characters are
            // non-increasing from candidate, so they do not start a maximal
            // suffix, and any smaller period is ruled out.
            candidate += k + 1;
            k = 0;
            period = candidate - max_suffix;
        } else if a == b {
            if k + 1 != period {
                k += 1;
            } else {
                // Matched a whole period; start with the next one.
                candidate += period;
                k = 0;
            }
        } else {
            // Better than max_suffix, so replace it.
            max_suffix = candidate;
            candidate += 1;
            k = 0;
            period = 1;
        }
    }
    (max_suffix, period)
}

/// Critical factorization of the needle: the cut and the period of the right
/// half.
fn factorize<T: CodeUnit>(needle: &[T]) -> (usize, usize) {
    let (cut1, period1) = lex_search(needle, false);
    let (cut2, period2) = lex_search(needle, true);
    // Take the later cut.
    if cut1 > cut2 {
        (cut1, period1)
    } else {
        (cut2, period2)
    }
}

const TABLE_SIZE: usize = 64;
const MAX_SHIFT: usize = u8::MAX as usize;

#[inline]
fn table_index<T: CodeUnit>(c: T) -> usize {
    c.to_u32() as usize & (TABLE_SIZE - 1)
}

/// The preprocessed needle of the two-way search.
struct Prework<'a, T> {
    needle: &'a [T],
    cut: usize,
    period: usize,
    gap: usize,
    is_periodic: bool,
    table: [u8; TABLE_SIZE],
}

impl<'a, T: CodeUnit> Prework<'a, T> {
    fn new(needle: &'a [T]) -> Self {
        let m = needle.len();
        let (cut, mut period) = factorize(needle);
        debug_assert!(period + cut <= m);

        // The needle is periodic if its left half repeats the characters one
        // period further on.  NumPy passes the number of characters to
        // `memcmp` as if they were bytes, so for UCS4 it only looks at the
        // first quarter and may take a needle for periodic that is not.  The
        // search then trusts characters it never compared, and finds what is
        // not there.  Because it does so only in long strings, `replace` may
        // find less than `count` before it, and writes outside of the result.
        let is_periodic = needle[..cut] == needle[period..period + cut];

        let mut gap = 0;
        if !is_periodic {
            // A lower bound on the period.
            period = cut.max(m - cut) + 1;
            // Distance between the last character and the previous one that
            // falls into the same table slot.
            let last = table_index(needle[m - 1]);
            gap = needle[..m - 1]
                .iter()
                .rposition(|&c| table_index(c) == last)
                .map_or(m, |i| m - 1 - i);
        }

        // Compressed Boyer-Moore "bad character" table.
        let not_found_shift = m.min(MAX_SHIFT);
        let mut table = [not_found_shift as u8; TABLE_SIZE];
        for i in m - not_found_shift..m {
            table[table_index(needle[i])] = (m - 1 - i) as u8;
        }

        Prework {
            needle,
            cut,
            period,
            gap,
            is_periodic,
            table,
        }
    }
}

fn two_way<T: CodeUnit>(haystack: &[T], p: &Prework<'_, T>) -> Option<usize> {
    let n = haystack.len();
    let needle = p.needle;
    let m = needle.len();
    let cut = p.cut;
    let table = &p.table;
    // Index of the last character of the window.
    let mut window_last = m - 1;

    // Moves the window until its last character may match.
    let horspool_skip = |mut window_last: usize| loop {
        let shift = table[table_index(haystack[window_last])] as usize;
        if shift == 0 {
            return Some(window_last);
        }
        window_last += shift;
        if window_last >= n {
            return None;
        }
    };

    if p.is_periodic {
        let period = p.period;
        // Number of leading characters known to match already.
        let mut memory = 0;
        while window_last < n {
            if memory == 0 {
                window_last = horspool_skip(window_last)?;
            }
            let start = window_last + 1 - m;
            let window = &haystack[start..start + m];
            // Check the right half first.
            let from = cut.max(memory);
            let mismatch = (from..m).find(|&i| needle[i] != window[i]);
            if let Some(i) = mismatch {
                window_last += i - cut + 1;
                memory = 0;
                continue;
            }
            // Then the left half.
            if (memory..cut).any(|i| needle[i] != window[i]) {
                window_last += period;
                memory = m - period;
                if window_last >= n {
                    return None;
                }
                let shift = table[table_index(haystack[window_last])] as usize;
                if shift != 0 {
                    // There is a mismatch to the right of where the next
                    // comparison would start, so jump at least as far as if
                    // the first comparison had failed.
                    let mem_jump = cut.max(memory) - cut + 1;
                    memory = 0;
                    window_last += shift.max(mem_jump);
                }
                // Without a shift the window is compared as it is, using
                // `memory`.
                continue;
            }
            return Some(start);
        }
    } else {
        let gap = p.gap;
        let period = gap.max(p.period);
        let gap_jump_end = m.min(cut + gap);
        while window_last < n {
            window_last = horspool_skip(window_last)?;
            let start = window_last + 1 - m;
            let window = &haystack[start..start + m];
            if (cut..gap_jump_end).any(|i| needle[i] != window[i]) {
                window_last += gap;
                continue;
            }
            if let Some(i) = (gap_jump_end..m).find(|&i| needle[i] != window[i]) {
                window_last += i - cut + 1;
                continue;
            }
            if needle[..cut] != window[..cut] {
                window_last += period;
                continue;
            }
            return Some(start);
        }
    }
    None
}

fn two_way_count<T: CodeUnit>(haystack: &[T], needle: &[T], max_count: usize) -> usize {
    let p = Prework::new(needle);
    let mut index = 0;
    let mut count = 0;
    while haystack.len() - index >= needle.len() {
        let Some(result) = two_way(&haystack[index..], &p) else {
            break;
        };
        count += 1;
        if count == max_count {
            break;
        }
        index += result + needle.len();
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_find<T: CodeUnit>(s: &[T], sub: &[T]) -> Option<usize> {
        s.windows(sub.len()).position(|w| w == sub)
    }

    fn naive_count<T: CodeUnit>(mut s: &[T], sub: &[T]) -> usize {
        let mut count = 0;
        while let Some(i) = naive_find(s, sub) {
            s = &s[i + sub.len()..];
            count += 1;
        }
        count
    }

    fn check<T: CodeUnit>(s: &[T], sub: &[T]) {
        let first = naive_find(s, sub);
        let last = s.windows(sub.len()).rposition(|w| w == sub);
        let total = naive_count(s, sub);
        assert_eq!(find(s, sub), first, "{s:?} {sub:?}");
        assert_eq!(rfind(s, sub), last, "{s:?} {sub:?}");
        for max_count in 0..total + 2 {
            assert_eq!(count(s, sub, max_count), total.min(max_count));
        }
    }

    /// The `len` lowest bits of `bits` as characters.
    fn letters<T: CodeUnit>(bits: u32, len: usize) -> Vec<T> {
        (0..len)
            .map(|i| T::from_ascii(b'a' + (bits >> i & 1) as u8))
            .collect()
    }

    #[test]
    fn all_short_strings_of_two_letters() {
        for n in 1..=9 {
            for m in 1..=n.min(5) {
                for s in 0..1 << n {
                    for sub in 0..1 << m {
                        check::<u8>(&letters(s, n), &letters(sub, m));
                    }
                }
            }
        }
    }

    #[test]
    fn two_way_finds_all_short_needles() {
        // The public functions only use the algorithm for long strings.
        for n in 2..=9 {
            for m in 2..=n.min(6) {
                for s in 0..1 << n {
                    let s = letters::<u8>(s, n);
                    for sub in 0..1 << m {
                        let sub = letters::<u8>(sub, m);
                        let prework = Prework::new(&sub);
                        assert_eq!(two_way(&s, &prework), naive_find(&s, &sub));
                        assert_eq!(
                            two_way_count(&s, &sub, usize::MAX),
                            naive_count(&s, &sub),
                            "{s:?} {sub:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn single_characters_at_every_position() {
        for n in 0..100 {
            let mut s = vec![0u32; n];
            assert_eq!(find_char(&s, 1), None);
            assert_eq!(rfind_char(&s, 1), None);
            for i in 0..n {
                s[i] = 1;
                assert_eq!(find_char(&s, 1), Some(i));
                assert_eq!(rfind_char(&s, 1), Some(i));
                assert_eq!(count(&s, &[1], usize::MAX), 1);
                assert_eq!(count(&s, &[0], usize::MAX), n - 1);
                s[i] = 0;
            }
        }
    }

    #[test]
    fn nothing_to_search() {
        assert_eq!(find::<u8>(b"abc", b""), None);
        assert_eq!(rfind::<u8>(b"abc", b""), None);
        assert_eq!(count::<u8>(b"abc", b"", usize::MAX), 0);
        assert_eq!(find::<u8>(b"", b"a"), None);
        assert_eq!(find::<u8>(b"a", b"ab"), None);
        assert_eq!(rfind::<u8>(b"a", b"ab"), None);
        assert_eq!(count::<u8>(b"a", b"ab", usize::MAX), 0);
    }

    /// NumPy compares only a quarter of the characters to find out whether an
    /// UCS4 needle is periodic.
    #[test]
    fn needles_that_numpy_takes_for_periodic() {
        fn check_repeated<T: CodeUnit>(s: &[(&str, usize)], sub: &[(&str, usize)]) {
            let characters = |parts: &[(&str, usize)]| -> Vec<T> {
                let parts = parts.iter().map(|&(part, count)| part.repeat(count));
                parts
                    .collect::<String>()
                    .bytes()
                    .map(T::from_ascii)
                    .collect()
            };
            check(&characters(s), &characters(sub));
        }
        let s = [("ca", 1079), ("b", 3446)];
        let sub = [("ab", 21), ("abc", 27), ("ca", 12)];
        check_repeated::<u8>(&s, &sub);
        check_repeated::<u32>(&s, &sub);
        check_repeated::<u32>(&[s[0], sub[0], sub[1], sub[2], s[1]], &sub);
    }
}
