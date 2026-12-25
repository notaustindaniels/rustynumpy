//! Tests of the sorting kernels against records of real NumPy
//! (tools/golden/gen_k_sort.py) and with badly behaved comparisons.

#[path = "k_sort/bad_order.rs"]
mod bad_order;
#[path = "k_sort/data.rs"]
mod data;
#[path = "k_sort/fast.rs"]
mod fast;
#[path = "k_sort/memory.rs"]
mod memory;
#[path = "k_sort/search.rs"]
mod search;
#[path = "k_sort/select.rs"]
mod select;
#[path = "k_sort/speed.rs"]
mod speed;

use std::cmp::Ordering;

use data::{PATTERNS, build, combine, digest, digest_of, item_size, typed};
use rustynumpy_math::sorting::string::{self, Bytes, Chars, Ucs4};
use rustynumpy_math::sorting::*;
use rustynumpy_math::{c64, c128, f16};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

pub const DTYPES: [&str; 22] = [
    "?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8", "c8", "c16", "M8[s]",
    "m8[s]", "S1", "S3", "S8", "S20", "U1", "U4",
];

/// Call a generic function with the type a dtype stands for.
#[macro_export]
macro_rules! with_dtype {
    ($dtype:expr, $f:ident::<_>($($arg:expr),*), $s:ident::<_>($($sarg:expr),*)) => {
        match $dtype {
            "?" | "u1" => $f::<u8>($($arg),*),
            "i1" => $f::<i8>($($arg),*),
            "u2" => $f::<u16>($($arg),*),
            "i2" => $f::<i16>($($arg),*),
            "u4" => $f::<u32>($($arg),*),
            "i4" => $f::<i32>($($arg),*),
            "u8" => $f::<u64>($($arg),*),
            "i8" => $f::<i64>($($arg),*),
            "f2" => $f::<$crate::f16>($($arg),*),
            "f4" => $f::<f32>($($arg),*),
            "f8" => $f::<f64>($($arg),*),
            "c8" => $f::<$crate::c64>($($arg),*),
            "c16" => $f::<$crate::c128>($($arg),*),
            "M8[s]" => $f::<$crate::Datetime>($($arg),*),
            "m8[s]" => $f::<$crate::Timedelta>($($arg),*),
            s if s.starts_with('S') => $s::<$crate::Bytes>($($sarg),*),
            s if s.starts_with('U') => $s::<$crate::Ucs4>($($sarg),*),
            other => panic!("{other}"),
        }
    };
}

pub fn seed_of(dtype: &str, pattern: &str, n: usize) -> u64 {
    let t = DTYPES.iter().position(|&d| d == dtype).unwrap();
    let p = PATTERNS.iter().position(|&p| p == pattern).unwrap();
    (1000003 * t + 10007 * p + n) as u64
}

pub fn text<'a>(record: &'a Value, name: &str) -> &'a str {
    record[name].as_str().unwrap()
}

/// Hash of the results of an operation on a group of arrays.
pub fn group(arrays: &[Vec<u8>], op: &mut dyn FnMut(&[u8]) -> u64) -> u64 {
    arrays.iter().fold(0, |h, a| combine(h, op(a)))
}

/// Compares the hashes of all groups of a record.
struct Record<'a> {
    record: &'a Value,
    groups: &'a [Vec<Vec<u8>>],
    check: &'a mut Checker,
}

impl Record<'_> {
    fn check(&mut self, algorithm: &str, name: &str, mut op: impl FnMut(&[u8]) -> u64) {
        let expected = raw::vec::<u64>(&self.record[name]);
        assert_eq!(expected.len(), self.groups.len());
        for (arrays, expected) in self.groups.iter().zip(expected) {
            let n = arrays[0].len();
            self.check.check(group(arrays, &mut op) == expected, || {
                let (dtype, pattern) = (&self.record["dtype"], &self.record["pattern"]);
                format!("{algorithm} ({name}) of {dtype} {pattern}, arrays from {n} bytes on")
            });
        }
    }
}

pub fn identity(n: usize) -> Vec<i64> {
    (0..n as i64).collect()
}

fn sorted<T: Copy>(sort: impl Fn(&mut [T])) -> impl FnMut(&[u8]) -> u64 {
    move |a| {
        let mut v = typed::<T>(a);
        sort(&mut v);
        digest_of(&v)
    }
}

fn argsorted<T: Copy>(argsort: impl Fn(&[T], &mut [i64])) -> impl FnMut(&[u8]) -> u64 {
    move |a| {
        let v = typed::<T>(a);
        let mut idx = identity(v.len());
        argsort(&v, &mut idx);
        digest_of(&idx)
    }
}

fn check_numbers<T: SortKey>(record: &mut Record) {
    record.check("heapsort", "ha", sorted::<T>(|v| heapsort(v, false)));
    record.check("aheapsort", "aha", argsorted::<T>(|v, i| aheapsort(v, i, false)));
    for descending in [false, true] {
        let [quick, stable, aquick, astable] =
            if descending { ["qd", "sd", "aqd", "asd"] } else { ["qa", "sa", "aqa", "asa"] };
        record.check("quicksort", quick, sorted::<T>(|v| quicksort(v, descending)));
        record.check("aquicksort", aquick, argsorted::<T>(|v, i| aquicksort(v, i, descending)));
        record.check("timsort", stable, sorted::<T>(|v| timsort(v, descending).unwrap()));
        record.check(
            "atimsort",
            astable,
            argsorted::<T>(|v, i| atimsort(v, i, descending).unwrap()),
        );
        record.check("mergesort", stable, sorted::<T>(|v| mergesort(v, descending).unwrap()));
        record.check(
            "amergesort",
            astable,
            argsorted::<T>(|v, i| amergesort(v, i, descending).unwrap()),
        );
        for (kind, name, aname) in [
            (SortKind::Quick, quick, aquick),
            (SortKind::Heap, quick, aquick),
            (SortKind::Stable, stable, astable),
        ] {
            let argsort = argsort_kernel::<T>(kind, descending);
            record.check("argsort_kernel", aname, argsorted::<T>(|v, i| argsort(v, i).unwrap()));
            if kind == SortKind::Stable {
                let sort = sort_kernel::<T>(kind, descending);
                record.check("sort_kernel", name, sorted::<T>(|v| sort(v).unwrap()));
            }
        }
    }
}

fn check_radix<T: SortKey + RadixKey>(record: &mut Record) {
    for (descending, name, aname) in [(false, "sa", "asa"), (true, "sd", "asd")] {
        record.check("radixsort", name, |a| {
            let mut v = typed::<T>(a);
            radixsort(&mut v, descending).unwrap();
            digest_of(&v)
        });
        record.check("aradixsort", aname, |a| {
            let v = typed::<T>(a);
            let mut idx = identity(v.len());
            aradixsort(&v, &mut idx, descending).unwrap();
            digest_of(&idx)
        });
    }
}

type StringSort = unsafe fn(*mut u8, usize, usize, bool) -> Result<(), OutOfMemory>;
type StringArgSort = unsafe fn(*const u8, *mut i64, usize, usize, bool) -> Result<(), OutOfMemory>;

fn check_strings<C: Chars>(record: &mut Record) {
    let size = item_size(text(record.record, "dtype"));
    let sorts: [(&str, StringSort, StringArgSort, &str); 6] = [
        ("quicksort", string::quicksort::<C>, string::aquicksort::<C>, "q"),
        ("timsort", string::timsort::<C>, string::atimsort::<C>, "s"),
        ("mergesort", string::mergesort::<C>, string::amergesort::<C>, "s"),
        (
            "quick kernel",
            string::sort_kernel::<C>(SortKind::Quick),
            string::argsort_kernel::<C>(SortKind::Quick),
            "q",
        ),
        (
            "heap kernel",
            string::sort_kernel::<C>(SortKind::Heap),
            string::argsort_kernel::<C>(SortKind::Heap),
            "q",
        ),
        (
            "stable kernel",
            string::sort_kernel::<C>(SortKind::Stable),
            string::argsort_kernel::<C>(SortKind::Stable),
            "s",
        ),
    ];
    for (algorithm, sort, argsort, kind) in sorts {
        for descending in [false, true] {
            let name = format!("{kind}{}", if descending { "d" } else { "a" });
            record.check(algorithm, &name, |a| {
                let mut a = a.to_vec();
                unsafe { sort(a.as_mut_ptr(), a.len() / size, size, descending) }.unwrap();
                digest(&a)
            });
            record.check(algorithm, &format!("a{name}"), |a| {
                let mut idx = identity(a.len() / size);
                unsafe { argsort(a.as_ptr(), idx.as_mut_ptr(), idx.len(), size, descending) }
                    .unwrap();
                digest_of(&idx)
            });
        }
    }
    // Heapsort of strings is only reachable through quicksort. Equal strings are
    // identical, so the sorted array does not depend on the algorithm.
    for (descending, name) in [(false, "qa"), (true, "qd")] {
        record.check("heapsort", name, |a| {
            let mut a = a.to_vec();
            let n = a.len() / size;
            unsafe { string::heapsort::<C>(a.as_mut_ptr(), n, size, descending) }.unwrap();
            digest(&a)
        });
        record.check("aheapsort", name, |a| {
            let mut idx = identity(a.len() / size);
            let n = idx.len();
            unsafe { string::aheapsort::<C>(a.as_ptr(), idx.as_mut_ptr(), n, size, descending) }
                .unwrap();
            digest(
                &idx.iter()
                    .flat_map(|&i| a[i as usize * size..][..size].to_vec())
                    .collect::<Vec<_>>(),
            )
        });
    }
    // The generic versions with the same order.
    let cmp = &mut |a: *const u8, b: *const u8| Ok(unsafe { C::compare(a, b, size) });
    for (kind, name) in [(SortKind::Quick, "qa"), (SortKind::Heap, "qa"), (SortKind::Stable, "sa")]
    {
        record.check("generic sort", name, |a| {
            let mut a = a.to_vec();
            let done: Result<(), OutOfMemory> =
                unsafe { generic::sort(kind, a.as_mut_ptr(), a.len() / size, size, cmp) };
            done.unwrap();
            digest(&a)
        });
        record.check("generic argsort", &format!("a{name}"), |a| {
            let mut idx = identity(a.len() / size);
            let done: Result<(), OutOfMemory> = unsafe {
                generic::argsort(kind, a.as_ptr(), idx.as_mut_ptr(), idx.len(), size, cmp)
            };
            done.unwrap();
            digest_of(&idx)
        });
    }
}

/// Replay the records of some dtypes; there are several tests to use all cores.
fn check_sorts(dtypes: &[&str]) {
    let mut sizes: Vec<Vec<usize>> = (0..20).map(|g| (10 * g..10 * g + 10).collect()).collect();
    sizes.extend([vec![200, 257, 300], vec![1000], vec![10000]]);
    let mut check = Checker::new("sorts");
    for record in golden_records!("k_sort") {
        let (dtype, pattern) = (text(&record, "dtype"), text(&record, "pattern"));
        if !dtypes.contains(&dtype) {
            continue;
        }
        let groups: Vec<Vec<Vec<u8>>> = sizes
            .iter()
            .map(|g| {
                g.iter().map(|&n| build(dtype, pattern, n, seed_of(dtype, pattern, n))).collect()
            })
            .collect();
        let mut replay = Record { record: &record, groups: &groups, check: &mut check };
        replay.check("recipe", "input", digest);
        with_dtype!(dtype, check_numbers::<_>(&mut replay), check_strings::<_>(&mut replay));
        match dtype {
            "?" | "u1" => check_radix::<u8>(&mut replay),
            "i1" => check_radix::<i8>(&mut replay),
            "u2" => check_radix::<u16>(&mut replay),
            "i2" => check_radix::<i16>(&mut replay),
            "u4" => check_radix::<u32>(&mut replay),
            "i4" => check_radix::<i32>(&mut replay),
            "u8" => check_radix::<u64>(&mut replay),
            "i8" => check_radix::<i64>(&mut replay),
            _ => {}
        }
    }
    check.finish();
}

#[test]
fn sorts_small_integers() {
    check_sorts(&["?", "u1", "i1", "u2", "i2"]);
}
#[test]
fn sorts_integers() {
    check_sorts(&["u4", "i4", "u8", "i8"]);
}
#[test]
fn sorts_floats() {
    check_sorts(&["f2", "f4", "f8"]);
}
#[test]
fn sorts_complex_and_times() {
    check_sorts(&["c8", "c16", "M8[s]", "m8[s]"]);
}
#[test]
fn sorts_strings() {
    check_sorts(&["S1", "S3", "S8", "S20", "U1", "U4"]);
}

#[test]
fn algorithms_per_type() {
    use Algorithm::*;
    fn all<T: SortKey>() -> [Algorithm; 3] {
        [SortKind::Quick, SortKind::Heap, SortKind::Stable].map(algorithm::<T>)
    }
    for algorithms in [all::<u8>(), all::<i8>(), all::<u16>(), all::<i16>()] {
        assert_eq!(algorithms, [Introsort, Introsort, Radixsort]);
    }
    for algorithms in
        [all::<i32>(), all::<u64>(), all::<f16>(), all::<f64>(), all::<c64>(), all::<Datetime>()]
    {
        assert_eq!(algorithms, [Introsort, Introsort, Timsort]);
    }
    assert_eq!(string::algorithm(SortKind::Stable), Timsort);
    assert_eq!(string::algorithm(SortKind::Heap), Introsort);
}

/// Sorting part of the indices, in any order at first, as `np.lexsort` does.
#[test]
fn argsort_of_given_indices() {
    let v = [3.0, 1.0, f64::NAN, 1.0, 2.0, -1.0];
    for kind in [SortKind::Quick, SortKind::Stable] {
        let mut idx = [4, 3, 2, 1, 0];
        argsort_kernel::<f64>(kind, false)(&v, &mut idx).unwrap();
        assert_eq!(idx, [3, 1, 4, 0, 2]);
        argsort_kernel::<f64>(kind, true)(&v, &mut idx).unwrap();
        assert_eq!(idx, [0, 4, 3, 1, 2]);
    }
}

#[test]
fn bad_indices_panic() {
    let v = [1i16, 2];
    type Op = fn(&[i16], &mut [i64]);
    let ops: [Op; 7] = [
        |v, i| aquicksort(v, i, false),
        |v, i| aheapsort(v, i, false),
        |v, i| atimsort(v, i, false).unwrap(),
        |v, i| amergesort(v, i, false).unwrap(),
        |v, i| aradixsort(v, i, false).unwrap(),
        |v, i| aintroselect(v, i, 0, None),
        |v, i| argpartition(v, i, &[0]),
    ];
    for op in ops {
        for bad in [2, -1, i64::MIN, i64::MAX] {
            let result = std::panic::catch_unwind(|| op(&v, &mut [0, bad, 1]));
            assert!(result.is_err(), "index {bad} was accepted");
        }
        op(&v, &mut [1, 1, 0]);
    }
    // Without indices the array does not matter.
    aquicksort::<f64>(&[], &mut [], false);
}

/// Strings and items at odd addresses, and items without contents.
#[test]
fn unusual_strings() {
    let mut data = b"xccaabbz".to_vec();
    unsafe { string::quicksort::<Bytes>(data.as_mut_ptr().add(1), 3, 2, false) }.unwrap();
    assert_eq!(data, b"xaabbccz");
    let mut idx = [2, 0, 1];
    unsafe {
        string::quicksort::<Ucs4>(data.as_mut_ptr(), 3, 0, false).unwrap();
        string::atimsort::<Bytes>(data.as_ptr(), idx.as_mut_ptr(), 3, 0, false).unwrap();
        generic::mergesort::<OutOfMemory, _>(data.as_mut_ptr(), 3, 0, &mut |_, _| {
            unreachable!("nothing to compare")
        })
        .unwrap();
    }
    assert_eq!(idx, [2, 0, 1]);
    // Compared as unsigned numbers of 32 bits.
    let words: Vec<u8> =
        [0xFFFF_FFFFu32, 1, 0x0100_0000].iter().flat_map(|c| c.to_le_bytes()).collect();
    unsafe { string::aquicksort::<Ucs4>(words.as_ptr(), idx.as_mut_ptr(), 3, 4, false) }.unwrap();
    assert_eq!(idx, [1, 2, 0]);
    assert_eq!(unsafe { Bytes::compare([200u8].as_ptr(), [100u8].as_ptr(), 1) }, Ordering::Greater);
}

/// The radix sorts are open to other types. They trust the keys, so implementing
/// the trait takes `unsafe`.
#[test]
fn radix_sort_of_another_type() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Tagged(u32, char);
    // SAFETY: depends on the value only.
    unsafe impl RadixKey for Tagged {
        fn radix_key(self) -> u64 {
            self.0 as u64
        }
    }
    let v = [Tagged(70_000, 'a'), Tagged(3, 'b'), Tagged(70_000, 'c'), Tagged(256, 'd')];
    let mut sorted = v;
    radixsort(&mut sorted, false).unwrap();
    assert_eq!(sorted.map(|x| x.1), ['b', 'd', 'a', 'c']);
    let mut idx = [0, 1, 2, 3];
    aradixsort(&v, &mut idx, true).unwrap();
    assert_eq!(idx, [0, 2, 3, 1]);
}
