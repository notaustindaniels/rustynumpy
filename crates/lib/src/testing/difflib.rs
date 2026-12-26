//! `difflib.Differ` without junk (`difflib.py` of Python 3.13), for `assert_string_equal`.

use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Range;

use super::text::is_space;

/// What to do with a part of both sequences.
#[derive(Clone, Copy, PartialEq)]
enum Tag {
    Replace,
    Delete,
    Insert,
    Equal,
}

type Opcode = (Tag, Range<usize>, Range<usize>);

/// Finds the longest common parts of two sequences, of which it prepares the second one.
struct SequenceMatcher<'a, T> {
    b: &'a [T],
    /// Where the elements of `b` are, without those that are too frequent in long sequences.
    positions: HashMap<&'a T, Vec<usize>>,
    counts: HashMap<&'a T, isize>,
}

impl<'a, T: Eq + Hash> SequenceMatcher<'a, T> {
    fn new(b: &'a [T]) -> Self {
        let mut positions: HashMap<&T, Vec<usize>> = HashMap::new();
        for (i, v) in b.iter().enumerate() {
            positions.entry(v).or_default().push(i);
        }
        let counts = positions.iter().map(|(&v, all)| (v, all.len() as isize)).collect();
        if b.len() >= 200 {
            positions.retain(|_, all| all.len() <= b.len() / 100 + 1);
        }
        SequenceMatcher { b, positions, counts }
    }

    /// Start of the longest common part in both ranges, and its length. The first one wins.
    fn longest_match(&self, a: &[T], ra: Range<usize>, rb: Range<usize>) -> (usize, usize, usize) {
        let (mut i, mut j, mut size) = (ra.start, rb.start, 0);
        // Length of the common part that ends at an element of `b`
        let mut lengths: HashMap<usize, usize> = HashMap::new();
        for at in ra.clone() {
            let mut next = HashMap::new();
            for &pos in self.positions.get(&a[at]).into_iter().flatten() {
                if pos < rb.start {
                    continue;
                }
                if pos >= rb.end {
                    break;
                }
                let before = pos.checked_sub(1).and_then(|p| lengths.get(&p));
                let length = before.copied().unwrap_or(0) + 1;
                next.insert(pos, length);
                if length > size {
                    (i, j, size) = (at + 1 - length, pos + 1 - length, length);
                }
            }
            lengths = next;
        }
        // Frequent elements have been left out so far.
        while i > ra.start && j > rb.start && a[i - 1] == self.b[j - 1] {
            (i, j, size) = (i - 1, j - 1, size + 1);
        }
        while i + size < ra.end && j + size < rb.end && a[i + size] == self.b[j + size] {
            size += 1;
        }
        (i, j, size)
    }

    /// All common parts in their order. Adjacent ones are joined, and an empty one marks the end.
    fn matching_blocks(&self, a: &[T]) -> Vec<(usize, usize, usize)> {
        let mut queue = vec![(0..a.len(), 0..self.b.len())];
        let mut found = Vec::new();
        while let Some((ra, rb)) = queue.pop() {
            let (i, j, size) = self.longest_match(a, ra.clone(), rb.clone());
            if size == 0 {
                continue;
            }
            found.push((i, j, size));
            if ra.start < i && rb.start < j {
                queue.push((ra.start..i, rb.start..j));
            }
            if i + size < ra.end && j + size < rb.end {
                queue.push((i + size..ra.end, j + size..rb.end));
            }
        }
        found.sort_unstable();
        let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
        for (i, j, size) in found {
            match blocks.last_mut() {
                Some(last) if last.0 + last.2 == i && last.1 + last.2 == j => last.2 += size,
                _ => blocks.push((i, j, size)),
            }
        }
        blocks.push((a.len(), self.b.len(), 0));
        blocks
    }

    fn opcodes(&self, a: &[T]) -> Vec<Opcode> {
        let (mut i, mut j) = (0, 0);
        let mut codes = Vec::new();
        for (ai, bj, size) in self.matching_blocks(a) {
            let tag = match (i < ai, j < bj) {
                (true, true) => Some(Tag::Replace),
                (true, false) => Some(Tag::Delete),
                (false, true) => Some(Tag::Insert),
                (false, false) => None,
            };
            codes.extend(tag.map(|tag| (tag, i..ai, j..bj)));
            (i, j) = (ai + size, bj + size);
            if size > 0 {
                codes.push((Tag::Equal, ai..i, bj..j));
            }
        }
        codes
    }

    fn ratio_of(&self, a: &[T], matches: usize) -> f64 {
        match a.len() + self.b.len() {
            0 => 1.0,
            length => 2.0 * matches as f64 / length as f64,
        }
    }

    /// The similarity of the sequences, if it is larger than `limit`.
    fn ratio_above(&self, a: &[T], limit: f64) -> Option<f64> {
        // Two upper bounds, which are faster
        if self.ratio_of(a, a.len().min(self.b.len())) <= limit {
            return None;
        }
        let mut available: HashMap<&T, isize> = HashMap::new();
        let mut matches = 0;
        for v in a {
            let count =
                available.entry(v).or_insert_with(|| self.counts.get(v).copied().unwrap_or(0));
            matches += usize::from(*count > 0);
            *count -= 1;
        }
        if self.ratio_of(a, matches) <= limit {
            return None;
        }
        let matches = self.matching_blocks(a).iter().map(|block| block.2).sum();
        let ratio = self.ratio_of(a, matches);
        (ratio > limit).then_some(ratio)
    }
}

/// `Differ().compare(a, b)`: all lines with `- `, `+ `, `  ` or `? ` in front of them.
pub(super) fn compare_lines(a: &[&str], b: &[&str]) -> Vec<String> {
    let mut diff = Vec::new();
    for (tag, ra, rb) in SequenceMatcher::new(b).opcodes(a) {
        match tag {
            Tag::Replace => replace(a, ra, b, rb, &mut diff),
            Tag::Delete => dump("- ", &a[ra], &mut diff),
            Tag::Insert => dump("+ ", &b[rb], &mut diff),
            Tag::Equal => dump("  ", &a[ra], &mut diff),
        }
    }
    diff
}

fn dump(tag: &str, lines: &[&str], diff: &mut Vec<String>) {
    diff.extend(lines.iter().map(|line| format!("{tag}{line}")));
}

/// Different lines: finds the two that are most similar, marks their differences, and goes on
/// with the lines before and after them.
fn replace(a: &[&str], ra: Range<usize>, b: &[&str], rb: Range<usize>, diff: &mut Vec<String>) {
    enum Work {
        Lines(Range<usize>, Range<usize>),
        Done(Vec<String>),
    }
    let chars = |lines: &[&str]| lines.iter().map(|s| s.chars().collect()).collect();
    let (chars_a, chars_b): (Vec<Vec<char>>, Vec<Vec<char>>) = (chars(a), chars(b));
    let mut stack = vec![Work::Lines(ra, rb)];
    while let Some(work) = stack.pop() {
        let (ra, rb) = match work {
            Work::Done(lines) => {
                diff.extend(lines);
                continue;
            }
            Work::Lines(ra, rb) => (ra, rb),
        };
        if ra.is_empty() || rb.is_empty() {
            dump("- ", &a[ra], diff);
            dump("+ ", &b[rb], diff);
            continue;
        }
        let mut best_ratio = 0.74;
        let mut best = None;
        let mut identical = None;
        for j in rb.clone() {
            let matcher = SequenceMatcher::new(&chars_b[j]);
            for i in ra.clone() {
                if a[i] == b[j] {
                    identical = identical.or(Some((i, j)));
                } else if let Some(ratio) = matcher.ratio_above(&chars_a[i], best_ratio) {
                    (best_ratio, best) = (ratio, Some((i, j)));
                }
            }
        }
        let ((i, j), lines) = match (best.filter(|_| best_ratio >= 0.75), identical) {
            (Some((i, j)), _) => ((i, j), similar(a[i], b[j], &chars_a[i], &chars_b[j])),
            (None, Some((i, j))) => ((i, j), vec![format!("  {}", a[i])]),
            // The shorter part comes first.
            (None, None) if rb.len() < ra.len() => {
                dump("+ ", &b[rb], diff);
                dump("- ", &a[ra], diff);
                continue;
            }
            (None, None) => {
                dump("- ", &a[ra], diff);
                dump("+ ", &b[rb], diff);
                continue;
            }
        };
        stack.push(Work::Lines(i + 1..ra.end, j + 1..rb.end));
        stack.push(Work::Done(lines));
        stack.push(Work::Lines(ra.start..i, rb.start..j));
    }
}

/// Two similar lines with the marks of their differences.
fn similar(a: &str, b: &str, chars_a: &[char], chars_b: &[char]) -> Vec<String> {
    let (mut tags_a, mut tags_b) = (String::new(), String::new());
    let fill = |tags: &mut String, tag: char, n: usize| tags.extend(std::iter::repeat_n(tag, n));
    for (tag, ra, rb) in SequenceMatcher::new(chars_b).opcodes(chars_a) {
        let (for_a, for_b) = match tag {
            Tag::Replace => ('^', '^'),
            Tag::Delete => ('-', ' '),
            Tag::Insert => (' ', '+'),
            Tag::Equal => (' ', ' '),
        };
        fill(&mut tags_a, for_a, ra.len());
        fill(&mut tags_b, for_b, rb.len());
    }
    let marks = |line: &[char], tags: &str| {
        // Tabs stay tabs, so that the marks are below their characters.
        let keep = |(&c, tag)| if tag == ' ' && is_space(c) { c } else { tag };
        let tags: String = line.iter().zip(tags.chars()).map(keep).collect();
        let tags = tags.trim_end_matches(is_space);
        (!tags.is_empty()).then(|| format!("? {tags}\n"))
    };
    let mut lines = vec![format!("- {a}")];
    lines.extend(marks(chars_a, &tags_a));
    lines.push(format!("+ {b}"));
    lines.extend(marks(chars_b, &tags_b));
    lines
}
