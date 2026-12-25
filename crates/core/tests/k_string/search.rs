use std::cell::Cell;

use rustynumpy_core::strings::search::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::Checker;

use crate::text::units;

/// The generator of the same name in `gen_string_kernels.py`.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

fn recipe_text(seed: u64, letters: usize, period: i64, n: usize) -> Vec<u32> {
    if period == -1 {
        let (mut word, mut previous) = (vec![0], vec![1]);
        while word.len() < n {
            let longer = [&word[..], &previous].concat();
            previous = std::mem::replace(&mut word, longer);
        }
        word.truncate(n);
        return word;
    }
    if period == -2 {
        return (0..n).map(|i| i.count_ones() & 1).collect();
    }
    let mut r = Lcg(seed);
    if period == 0 {
        return (0..n).map(|_| r.below(letters) as u32).collect();
    }
    let unit: Vec<_> = (0..period).map(|_| r.below(letters) as u32).collect();
    let mut text: Vec<_> = unit.iter().copied().cycle().take(n).collect();
    for _ in 0..n / 1500 {
        let at = r.below(n);
        text[at] = r.below(letters) as u32;
    }
    text
}

fn recipe_needle(text: &[u32], at: usize, m: usize, change: i64) -> Vec<u32> {
    let own = &text[at..(at + m).min(text.len())];
    let mut needle: Vec<_> = own.iter().chain(text.iter().cycle()).copied().take(m).collect();
    needle.resize(m, 0);
    if change >= 0 {
        needle[change as usize] ^= 1;
    }
    needle
}

fn check_all<U: Unit>(check: &mut Checker, s: &[u32], p: &[u32], e: &[i64], label: &str) {
    let (s, p) = (units::<U>(s), units::<U>(p));
    let position = |found: Option<usize>| found.map_or(-1, |i| i as i64);
    let got = [position(find(&s, &p)), position(rfind(&s, &p)), count(&s, &p, usize::MAX) as i64];
    check.check(got == e, || format!("{label}: {got:?}, not {e:?}"));

    let found = fastsearch(&s, &p, -1, Mode::Search) as i64;
    check.check(found == e[0], || format!("{label}: fastsearch"));
    let found = fastsearch(&s, &p, -1, Mode::RSearch) as i64;
    check.check(found == e[1], || format!("{label}: fastsearch reverse"));
    for limit in [1, 2, 5, e[2], e[2] + 1] {
        let counted = count(&s, &p, limit as usize) as i64;
        check.check(counted == e[2].min(limit), || format!("{label}: count up to {limit}"));
        let expected = if p.len() > s.len() || limit == 0 { -1 } else { e[2].min(limit) };
        let counted = fastsearch(&s, &p, limit as isize, Mode::Count) as i64;
        check.check(counted == expected, || format!("{label}: fastsearch count up to {limit}"));
    }
}

#[test]
fn long_texts() {
    let mut check = Checker::new("search");
    for (i, case) in golden_records!("string_search").iter().enumerate() {
        let r: Vec<_> = case["r"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let e: Vec<_> = case["e"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let [seed, letters, period, n, at, m, change] = r[..] else { panic!() };
        let s = recipe_text(seed as u64, letters as usize, period, n as usize);
        let p = recipe_needle(&s, at as usize, m as usize, change);
        let map = |v: &[u32], first: u32, step: u32| -> Vec<u32> {
            v.iter().map(|c| first + c * step).collect()
        };
        let label = format!("{r:?}");
        check_all::<u8>(&mut check, &map(&s, 97, 1), &map(&p, 97, 1), &e, &label);
        check_all::<Ucs4>(&mut check, &map(&s, 0x4e00, 1), &map(&p, 0x4e00, 1), &e, &label);
        // Characters that the Bloom filter and the shift table cannot tell apart,
        // among them NUL, which stands for "behind the end" in the C code.
        check_all::<u8>(&mut check, &map(&s, 0, 64), &map(&p, 0, 64), &e, &label);
        if i % 4 == 0 {
            let (s, p) = (map(&s, 7, 0x10000), map(&p, 7, 0x10000));
            check_all::<u32>(&mut check, &s, &p, &e, &label);
        }
        // The two-way algorithm on every size, not only where it is chosen.
        let two_way = TwoWay::new(&p);
        let found = two_way.find(&s).map_or(-1, |i| i as i64);
        check.check(found == e[0], || format!("{label}: two-way found {found}"));
        let counted = two_way.count(&s, usize::MAX) as i64;
        check.check(counted == e[2], || format!("{label}: two-way counted {counted}"));
    }
    check.finish();
}

#[test]
fn single_characters() {
    for n in 0..100usize {
        for at in 0..n {
            for other in (0..n).step_by(7) {
                let mut s = vec![1u8; n];
                s[at] = 2;
                s[other] = 2;
                assert_eq!(find_char(&s, 2), Some(at.min(other)));
                assert_eq!(rfind_char(&s, 2), Some(at.max(other)));
                assert_eq!(count_char(&s, 2, usize::MAX), 1 + (at != other) as usize);
            }
        }
        assert_eq!(find_char(&vec![1u32; n], 2), None);
        assert_eq!(rfind_char(&vec![1u32; n], 2), None);
    }
    let s = [5u8; 9000];
    for limit in [0, 1, 4095, 4096, 4097, 8999, 9000, 9001] {
        assert_eq!(count_char(&s, 5, limit), limit.min(9000));
    }
}

#[test]
fn impossible_searches() {
    // The values are those of `fastsearch` in the C source for these branches.
    for mode in [Mode::Count, Mode::Search, Mode::RSearch] {
        assert_eq!(fastsearch::<u8>(b"abc", b"", -1, mode), -1);
        assert_eq!(fastsearch::<u8>(b"", b"", -1, mode), -1);
        assert_eq!(fastsearch::<u8>(b"abc", b"abcd", -1, mode), -1);
    }
    assert_eq!(fastsearch::<u8>(b"abc", b"b", 0, Mode::Count), -1);
    assert_eq!(fastsearch::<u8>(b"abc", b"d", -1, Mode::Count), 0);
    assert_eq!(find::<u8>(b"abc", b""), None);
    assert_eq!(rfind::<u8>(b"abc", b""), None);
    assert_eq!(count::<u8>(b"abc", b"", 9), 0);
}

thread_local!(static COMPARISONS: Cell<usize> = const { Cell::new(0) });

/// A byte that counts how often it is compared.
#[derive(Clone, Copy, Debug, Eq)]
struct Counting(u8);

impl PartialEq for Counting {
    fn eq(&self, other: &Self) -> bool {
        COMPARISONS.set(COMPARISONS.get() + 1);
        self.0 == other.0
    }
}
impl Unit for Counting {
    const NUL: Self = Counting(0);
    fn code(self) -> u32 {
        self.0 as u32
    }
    fn from_code(code: u32) -> Self {
        Counting(code as u8)
    }
}

/// A forward search never compares more than a few times the length of its input.
#[test]
fn worst_case_is_linear() {
    let n = 300_000;
    let text = vec![Counting(1); n];
    for m in [100, 1000, 20_000, 60_000, 140_000, 290_000] {
        for at in [0, 1, m / 2, m - 2, m - 1] {
            let mut needle = vec![Counting(1); m];
            needle[at] = Counting(2);
            for counting in [false, true] {
                COMPARISONS.set(0);
                if counting {
                    assert_eq!(count(&text, &needle, usize::MAX), 0);
                } else {
                    assert_eq!(find(&text, &needle), None);
                }
                let compared = COMPARISONS.get();
                assert!(compared < 6 * n, "{compared} comparisons, needle {m}, other at {at}");
            }
        }
        COMPARISONS.set(0);
        assert_eq!(count(&text, &text[..m], usize::MAX), n / m);
        assert!(COMPARISONS.get() < 6 * n);
    }
}
