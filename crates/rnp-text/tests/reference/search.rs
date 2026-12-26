//! Searches in long strings, which use all algorithms of `fastsearch`.

use rnp_text::strings::{CodeUnit, fastsearch, find, rfind};

struct Generator {
    state: u64,
}

impl Generator {
    fn below(&mut self, limit: usize) -> usize {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 33) as usize % limit
    }
}

fn strings<T: CodeUnit>(line: &[usize]) -> (Vec<T>, Vec<T>) {
    let &[seed, n, letters, period, noise, start, m, changes] = line else {
        panic!("wrong number of arguments: {line:?}");
    };
    let mut generator = Generator { state: seed as u64 };
    let mut haystack: Vec<usize> = (0..period).map(|_| generator.below(letters)).collect();
    for i in period..n {
        let mut c = haystack[i - period];
        if noise != 0 && generator.below(noise) == 0 {
            c = generator.below(letters);
        }
        haystack.push(c);
    }
    let mut needle = haystack[start..start + m].to_vec();
    for _ in 0..changes {
        let i = generator.below(m);
        needle[i] = generator.below(letters);
    }
    let units = |s: Vec<usize>| s.iter().map(|&c| T::from_code(97 + c as u32)).collect();
    (units(haystack), units(needle))
}

fn check<T: CodeUnit>(args: &[usize], expected: &[isize], line: &str) {
    let (s, sub) = strings::<T>(args);
    let count = fastsearch::count(&s, &sub, usize::MAX);
    let actual = [
        find(&s, &sub, 0, i64::MAX),
        rfind(&s, &sub, 0, i64::MAX),
        count as isize,
    ];
    assert_eq!(actual, expected, "{line}");
    for max_count in [1, 2, count.saturating_sub(1), count + 1] {
        let limited = fastsearch::count(&s, &sub, max_count);
        assert_eq!(limited, count.min(max_count), "{line}");
    }
}

#[test]
fn long_strings() {
    for line in include_str!("../data/search.txt").lines() {
        let (args, expected) = line.split_once(" > ").unwrap();
        let (kind, args) = args.split_once(' ').unwrap();
        let args: Vec<usize> = args.split(' ').map(|t| t.parse().unwrap()).collect();
        let expected: Vec<isize> = expected.split(' ').map(|t| t.parse().unwrap()).collect();
        match kind {
            "S" => check::<u8>(&args, &expected, line),
            _ => check::<u32>(&args, &expected, line),
        }
    }
}
