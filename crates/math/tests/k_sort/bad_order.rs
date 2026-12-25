//! The generic versions: the sequence of comparisons, and comparisons that are
//! inconsistent, fail, unwind or change the items.

use std::cell::Cell;
use std::cmp::Ordering;
use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_math::sorting::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::Checker;

use crate::data::{combine, digest_of, mix, noise, ranks};
use crate::{identity, text};

/// Stands for an object: a number for its identity and its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(C)]
struct Item {
    id: u64,
    value: u64,
}
const SIZE: usize = size_of::<Item>();

/// What the comparisons of `Item` in gen_k_sort.py return.
fn rule(name: &str, a: u64, b: u64, greater: bool) -> bool {
    let ordered = if greater { a > b } else { a < b };
    match name {
        "order" => ordered,
        "partial" => !a.is_multiple_of(7) && !b.is_multiple_of(7) && ordered,
        "always" => !greater,
        "never" => false,
        "greater" => greater,
        "chaos" => {
            let x = a.wrapping_mul(1000003).wrapping_add(b.wrapping_mul(7919));
            mix(x.wrapping_add(greater as u64)) % 5 < 2
        }
        _ => panic!("{name}"),
    }
}

#[derive(Default)]
struct Log {
    hash: u64,
    calls: u64,
}

/// `OBJECT_compare`, which asks for `<` first and then for `>`.
fn compare(name: &str, log: &mut Log, a: *const u8, b: *const u8) -> Ordering {
    let (a, b) = unsafe { (*a.cast::<Item>(), *b.cast::<Item>()) };
    let mut ask = |greater: bool| {
        log.calls += 1;
        log.hash = combine(log.hash, a.id << 33 | b.id << 1 | greater as u64);
        rule(name, a.value, b.value, greater)
    };
    if ask(false) {
        Ordering::Less
    } else if ask(true) {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

fn items(values: impl IntoIterator<Item = u64>, start: usize) -> Vec<Item> {
    values
        .into_iter()
        .enumerate()
        .map(|(i, value)| Item { id: (start + i) as u64, value })
        .collect()
}

#[test]
fn comparisons_happen_in_the_same_order() {
    let mut check = Checker::new("objects");
    let sizes = (0..40).chain([63, 64, 65, 100, 200, 300, 1000]);
    for record in golden_records!("k_sort_objects") {
        let (name, pattern) = (text(&record, "rule"), text(&record, "pattern"));
        let operations =
            ["quick", "stable", "aquick", "astable", "left", "right", "aleft", "aright"];
        let mut found = [(0u64, 0u64, 0u64); 8];
        for n in sizes.clone() {
            let mut values = ranks(pattern, n, n as u64);
            if pattern == "random" {
                values.iter_mut().for_each(|x| *x = x.rem_euclid(1000));
            }
            let a = items(values.iter().map(|&x| x as u64), 0);
            let more = a[..n / 2].iter().map(|x| x.value).chain([3, 500, 4]);
            let keys = items(more, n);
            let mut order = identity(n);
            atimsort(&values, &mut order, false).unwrap();
            for (operation, found) in operations.iter().zip(&mut found) {
                let mut log = Log::default();
                let mut cmp = |a: *const u8, b: *const u8| {
                    Ok::<_, OutOfMemory>(compare(name, &mut log, a, b))
                };
                let kind =
                    if operation.contains("quick") { SortKind::Quick } else { SortKind::Stable };
                let result = if operation.contains("ick") || operation.contains("stable") {
                    if operation.starts_with('a') {
                        let mut idx = identity(n);
                        let (data, idx_ptr) = (a.as_ptr().cast(), idx.as_mut_ptr());
                        unsafe { generic::argsort(kind, data, idx_ptr, n, SIZE, &mut cmp) }
                            .unwrap();
                        digest_of(&idx)
                    } else {
                        let mut a = a.clone();
                        unsafe { generic::sort(kind, a.as_mut_ptr().cast(), n, SIZE, &mut cmp) }
                            .unwrap();
                        digest_of(&a.iter().map(|x| x.id).collect::<Vec<_>>())
                    }
                } else {
                    let side = if operation.contains("left") { Side::Left } else { Side::Right };
                    let sorter = operation.starts_with('a').then_some(&order[..]);
                    digest_of(&search(side, &a, &keys, sorter, &mut cmp).unwrap())
                };
                found.0 = combine(found.0, result);
                found.1 = combine(found.1, log.hash);
                found.2 += log.calls;
            }
        }
        for (operation, found) in operations.iter().zip(found) {
            let expected = record[*operation].as_array().unwrap();
            let found = (format!("{:016x}", found.0), format!("{:016x}", found.1), found.2);
            let same = expected[0].as_str() == Some(&found.0)
                && expected[1].as_str() == Some(&found.1)
                && expected[2].as_u64() == Some(found.2);
            check.check(same, || {
                format!("{operation}, {name} {pattern}: {found:?}, expected {expected:?}")
            });
        }
    }
    check.finish();
}

type Compare<'a, E> = &'a mut dyn FnMut(*const u8, *const u8) -> Result<Ordering, E>;

fn search<E: std::fmt::Debug>(
    side: Side,
    arr: &[Item],
    keys: &[Item],
    sorter: Option<&[i64]>,
    cmp: Compare<E>,
) -> Result<Vec<i64>, ArgSearchError<E>> {
    let mut out = vec![-1i64; keys.len()];
    let step = SIZE as isize;
    let (a, k, o) = (arr.as_ptr().cast(), keys.as_ptr().cast(), out.as_mut_ptr().cast());
    let cell = std::cell::RefCell::new(cmp);
    let mut cmp1 = |x: *const u8, y: *const u8| (cell.borrow_mut())(x, y);
    let mut cmp2 = |x: *const u8, y: *const u8| (cell.borrow_mut())(x, y);
    let (n, m) = (arr.len(), keys.len());
    unsafe {
        match sorter {
            None => {
                generic::binsearch(side, a, step, n, k, step, m, o, 8, &mut cmp1, &mut cmp2)
                    .map_err(ArgSearchError::Compare)?;
            }
            Some(s) => {
                let s = s.as_ptr().cast();
                generic::argbinsearch(
                    side, a, step, n, k, step, m, s, 8, o, 8, &mut cmp1, &mut cmp2,
                )?;
            }
        }
    }
    Ok(out)
}

#[derive(Debug, PartialEq)]
enum Failure {
    Memory,
    Raised(u32),
}
impl From<OutOfMemory> for Failure {
    fn from(_: OutOfMemory) -> Self {
        Failure::Memory
    }
}

type Sort = unsafe fn(*mut Item, usize, Compare<Failure>) -> Result<(), Failure>;
type ArgSort = unsafe fn(*const Item, *mut i64, usize, Compare<Failure>) -> Result<(), Failure>;

const SORTS: [(&str, Sort, ArgSort); 5] = [
    (
        "quicksort",
        |a, n, c| unsafe { generic::quicksort(a.cast(), n, SIZE, c) },
        |a, i, n, c| unsafe { generic::aquicksort(a.cast(), i, n, SIZE, c) },
    ),
    (
        "heapsort",
        |a, n, c| unsafe { generic::heapsort(a.cast(), n, SIZE, c) },
        |a, i, n, c| unsafe { generic::aheapsort(a.cast(), i, n, SIZE, c) },
    ),
    (
        "mergesort",
        |a, n, c| unsafe { generic::mergesort(a.cast(), n, SIZE, c) },
        |a, i, n, c| unsafe { generic::amergesort(a.cast(), i, n, SIZE, c) },
    ),
    (
        "timsort",
        |a, n, c| unsafe { generic::timsort(a.cast(), n, SIZE, c) },
        |a, i, n, c| unsafe { generic::atimsort(a.cast(), i, n, SIZE, c) },
    ),
    (
        "introselect",
        |a, n, c| unsafe {
            let mut pivots = Pivots::new();
            for kth in [n / 3, n / 2, n - 1] {
                generic::introselect(a.cast(), n, SIZE, kth, Some(&mut pivots), c)?;
            }
            Ok(())
        },
        |a, i, n, c| unsafe {
            let mut pivots = Pivots::new();
            for kth in [n / 3, n / 2, n - 1] {
                generic::aintroselect(a.cast(), i, n, SIZE, kth, Some(&mut pivots), c)?;
            }
            Ok(())
        },
    ),
];

/// Few under miri, which is slow.
fn sizes() -> &'static [usize] {
    if cfg!(miri) { &[1, 2, 17, 40, 70] } else { &[1, 2, 3, 5, 16, 17, 21, 40, 100, 300, 1000] }
}

fn sorted<T: Ord + Clone>(v: &[T]) -> Vec<T> {
    let mut v = v.to_vec();
    v.sort();
    v
}

/// Whatever a comparison answers, wherever it fails or unwinds, all items are still
/// there and nothing outside is touched.
#[test]
fn bad_comparisons_leave_a_permutation() {
    const GUARD: Item = Item { id: u64::MAX, value: u64::MAX };
    for (name, sort, argsort) in SORTS {
        let rules = ["random", "always", "order", "partial", "never", "greater", "chaos"];
        for rule_name in &rules[..if cfg!(miri) { 2 } else { 7 }] {
            for &n in sizes() {
                let a = items(noise(n, n as u64).iter().map(|r| r % 50), 0);
                // First run to the end to learn how many comparisons there are, then
                // stop at some of them.
                let mut total = 0;
                for stop in (0..12).step_by(if cfg!(miri) { 4 } else { 1 }) {
                    for unwind in [false, true] {
                        let limit = if stop == 0 { u64::MAX } else { total * stop / 12 };
                        let calls = Cell::new(0);
                        let cmp = &mut |x: *const u8, y: *const u8| {
                            calls.set(calls.get() + 1);
                            if calls.get() > limit {
                                if unwind {
                                    // Not a panic, which would print a message.
                                    std::panic::resume_unwind(Box::new(5u32));
                                }
                                return Err(Failure::Raised(5));
                            }
                            if *rule_name == "random" {
                                return Ok(match mix(calls.get()) % 3 {
                                    0 => Ordering::Less,
                                    1 => Ordering::Equal,
                                    _ => Ordering::Greater,
                                });
                            }
                            Ok(compare(rule_name, &mut Log::default(), x, y))
                        };
                        let check = |result: std::thread::Result<Result<(), Failure>>| {
                            let what = format!("{name} {rule_name} {n}, stop at {limit}");
                            match result {
                                Ok(Ok(())) => assert!(calls.get() <= limit, "{what}"),
                                Ok(Err(e)) => {
                                    assert_eq!(e, Failure::Raised(5));
                                    assert_eq!(calls.get(), limit + 1, "{what}: did not stop");
                                }
                                Err(_) => assert!(unwind && calls.get() == limit + 1, "{what}"),
                            }
                        };

                        let mut data = a.clone();
                        data.insert(0, GUARD);
                        data.push(GUARD);
                        let ptr = unsafe { data.as_mut_ptr().add(1) };
                        check(catch_unwind(AssertUnwindSafe(|| unsafe { sort(ptr, n, cmp) })));
                        total = total.max(calls.get());
                        assert_eq!((data[0], data[n + 1]), (GUARD, GUARD));
                        assert_eq!(sorted(&data[1..=n]), a, "{name} {rule_name} {n} {limit}");

                        calls.set(0);
                        let mut idx = identity(n + 2);
                        let ptr = unsafe { idx.as_mut_ptr().add(1) };
                        // Indices 1..=n; there is one item too many.
                        check(catch_unwind(AssertUnwindSafe(|| unsafe {
                            argsort(data.as_ptr(), ptr, n, cmp)
                        })));
                        assert_eq!((idx[0], idx[n + 1]), (0, n as i64 + 1));
                        assert_eq!(sorted(&idx), identity(n + 2), "{name} {rule_name} {n} {limit}");
                    }
                }
            }
        }
    }
}

/// A consistent comparison sorts, also through a function pointer.
#[test]
fn good_comparisons_sort() {
    fn cmp(a: *const u8, b: *const u8) -> Result<Ordering, Failure> {
        Ok(unsafe { (*a.cast::<Item>()).value.cmp(&(*b.cast::<Item>()).value) })
    }
    for (name, sort, argsort) in &SORTS[..4] {
        for &n in sizes() {
            let a = items(noise(n, 77).iter().map(|r| r % 50), 0);
            let (mut data, mut idx) = (a.clone(), identity(n));
            unsafe {
                sort(data.as_mut_ptr(), n, &mut cmp).unwrap();
                argsort(a.as_ptr(), idx.as_mut_ptr(), n, &mut cmp).unwrap();
            }
            assert!(data.is_sorted_by_key(|x| x.value), "{name} {n}");
            assert!(idx.is_sorted_by_key(|&i| a[i as usize].value), "{name} {n}");
            if matches!(*name, "mergesort" | "timsort") {
                assert!(data.is_sorted_by_key(|x| (x.value, x.id)), "{name} {n} is not stable");
                assert!(idx.is_sorted_by_key(|&i| (a[i as usize].value, i)), "{name} {n}");
            }
        }
    }
}

/// A comparison may write to the items while they are sorted.
#[test]
fn comparisons_that_change_items() {
    for (name, sort, argsort) in SORTS {
        for &n in sizes() {
            let mut a = items(noise(n, 3).iter().map(|r| r % 50), 0);
            let ptr = a.as_mut_ptr();
            let mut calls = 0;
            let mut cmp = |x: *const u8, y: *const u8| {
                calls += 1;
                let r = mix(calls);
                // SAFETY: inside the array; nothing holds a reference to it.
                unsafe {
                    ptr.add((r >> 8) as usize % n).write(Item { id: 1, value: r % 50 });
                    ptr.add((r >> 16) as usize % n).swap(ptr.add((r >> 24) as usize % n));
                    Ok((*x.cast::<Item>()).value.cmp(&(*y.cast::<Item>()).value))
                }
            };
            unsafe { sort(ptr, n, &mut cmp) }.unwrap();
            let mut idx = identity(n);
            unsafe { argsort(ptr, idx.as_mut_ptr(), n, &mut cmp) }.unwrap();
            assert_eq!(sorted(&idx), identity(n), "{name} {n}");
            assert!(unsafe { std::slice::from_raw_parts(ptr, n) }.iter().all(|x| x.value < 50));
        }
    }
}

#[test]
fn searches_stop_at_errors() {
    let a = items(0..100, 0);
    let order = identity(100);
    for sorter in [None, Some(&order[..])] {
        for limit in 0..20 {
            let mut calls = 0;
            let mut cmp = |x: *const u8, y: *const u8| {
                calls += 1;
                if calls > limit {
                    return Err(Failure::Raised(calls));
                }
                Ok(compare("order", &mut Log::default(), x, y))
            };
            let result = search(Side::Right, &a, &a[50..60], sorter, &mut cmp);
            assert_eq!(result, Err(ArgSearchError::Compare(Failure::Raised(limit + 1))));
            assert_eq!(calls, limit + 1);
        }
    }
    let mut bad = order.clone();
    bad[50] = 100;
    let mut cmp =
        |x: *const u8, y: *const u8| Ok::<_, Failure>(compare("order", &mut Log::default(), x, y));
    let result = search(Side::Left, &a, &a[..1], Some(&bad), &mut cmp);
    assert_eq!(result, Err(ArgSearchError::SorterOutOfRange));
}
