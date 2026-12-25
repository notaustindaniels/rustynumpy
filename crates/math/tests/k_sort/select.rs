//! `np.partition` and `np.argpartition`.

use rustynumpy_math::sorting::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use crate::data::{build, combine, digest, digest_of, item_size, noise, typed};
use crate::string::{self, Chars};
use crate::{identity, seed_of, text, with_dtype};

fn kth_lists(n: usize) -> Vec<Vec<usize>> {
    let r: Vec<usize> = noise(70, n as u64 + 7).iter().map(|&r| (r % n as u64) as usize).collect();
    let mut lists = vec![
        vec![r[0]],
        vec![0],
        vec![n - 1],
        vec![(n / 2).max(1) - 1, n / 2],
        vec![r[1], r[2], n - 1],
        r[3..].to_vec(),
    ];
    lists.iter_mut().for_each(|l| l.sort());
    lists
}

fn check_numbers<T: SortKey>(a: &[u8], kths: &[usize]) -> (u64, u64) {
    let v = typed::<T>(a);
    let mut parted = v.clone();
    partition(&mut parted, kths);
    let mut idx = identity(v.len());
    argpartition(&v, &mut idx, kths);
    (digest_of(&parted), digest_of(&idx))
}

/// NumPy sorts the whole array.
fn check_strings<C: Chars>(a: &[u8], size: usize) -> (u64, u64) {
    let mut parted = a.to_vec();
    let mut idx = identity(a.len() / size);
    let n = idx.len();
    unsafe {
        string::quicksort::<C>(parted.as_mut_ptr(), n, size, false).unwrap();
        string::aquicksort::<C>(a.as_ptr(), idx.as_mut_ptr(), n, size, false).unwrap();
    }
    (digest(&parted), digest_of(&idx))
}

fn check_record(record: &Value, check: &mut Checker) {
    let (dtype, pattern) = (text(record, "dtype"), text(record, "pattern"));
    let mut sizes: Vec<Vec<usize>> =
        (0..10).map(|g| ((10 * g).max(1)..10 * g + 10).collect()).collect();
    sizes.extend([vec![150, 200, 257, 300, 513], vec![1000], vec![10000]]);
    let expected = ["input", "part", "argpart"].map(|name| raw::vec::<u64>(&record[name]));
    for (g, sizes) in sizes.iter().enumerate() {
        let (mut input, mut part, mut argpart) = (0, 0, 0);
        for &n in sizes {
            let a = build(dtype, pattern, n, seed_of(dtype, pattern, n));
            input = combine(input, digest(&a));
            for kths in kth_lists(n) {
                let (p, i) = with_dtype!(
                    dtype,
                    check_numbers::<_>(&a, &kths),
                    check_strings::<_>(&a, item_size(dtype))
                );
                (part, argpart) = (combine(part, p), combine(argpart, i));
            }
        }
        for (name, found, expected) in [
            ("input", input, &expected[0]),
            ("part", part, &expected[1]),
            ("argpart", argpart, &expected[2]),
        ] {
            check.check(found == expected[g], || {
                format!("{name} of {dtype} {pattern}, sizes {sizes:?}")
            });
        }
    }
}

fn check_partitions(dtypes: &[&str]) {
    let mut check = Checker::new("partitions");
    for record in golden_records!("k_sort_select") {
        if dtypes.contains(&text(&record, "dtype")) {
            check_record(&record, &mut check);
        }
    }
    check.finish();
}

#[test]
fn partitions_integers() {
    check_partitions(&["?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8"]);
}
#[test]
fn partitions_other_numbers() {
    check_partitions(&["f2", "f4", "f8", "c8", "c16"]);
}
#[test]
fn partitions_by_sorting() {
    check_partitions(&["M8[s]", "m8[s]", "S1", "S3", "S8", "S20", "U1", "U4"]);
}

/// Selecting in any order of `kth`, with pivots kept between the calls.
#[test]
fn unordered_selections() {
    let v = typed::<f64>(&build("f8", "random", 500, 3));
    let mut sorted = v.clone();
    quicksort(&mut sorted, false);
    let (mut a, mut idx) = (v.clone(), identity(500));
    let (mut pivots, mut apivots) = (Pivots::new(), Pivots::default());
    for r in noise(200, 11) {
        let kth = (r % 500) as usize;
        introselect(&mut a, kth, Some(&mut pivots));
        aintroselect(&v, &mut idx, kth, Some(&mut apivots));
        assert_eq!(a[kth].to_bits(), sorted[kth].to_bits());
        assert_eq!(v[idx[kth] as usize].to_bits(), sorted[kth].to_bits());
        assert!(a[..kth].iter().all(|&x| !SortKey::lt(a[kth], x)));
    }
    idx.sort();
    assert_eq!(idx, identity(500));
}

/// The generic selection has no counterpart in NumPy: check what it promises and
/// that it arranges items like the one for numbers.
#[test]
fn generic_selection() {
    let cmp = &mut |a: *const u8, b: *const u8| {
        Ok::<_, OutOfMemory>(unsafe { (*a.cast::<i64>()).cmp(&*b.cast::<i64>()) })
    };
    for pattern in crate::data::PATTERNS {
        for n in [1, 2, 3, 4, 5, 6, 7, 20, 100, 257, 1000, 3000] {
            for kths in kth_lists(n) {
                let v = typed::<i64>(&build("i8", pattern, n, n as u64));
                let (mut expected, mut found) = (v.clone(), v.clone());
                let (mut expected_idx, mut idx) = (identity(n), identity(n));
                partition(&mut expected, &kths);
                argpartition(&v, &mut expected_idx, &kths);
                let (mut pivots, mut apivots) = (Pivots::new(), Pivots::new());
                for kth in kths {
                    unsafe {
                        let data = found.as_mut_ptr().cast();
                        generic::introselect(data, n, 8, kth, Some(&mut pivots), cmp).unwrap();
                        let (data, idx) = (v.as_ptr().cast(), idx.as_mut_ptr());
                        generic::aintroselect(data, idx, n, 8, kth, Some(&mut apivots), cmp)
                            .unwrap();
                    }
                }
                assert_eq!(found, expected, "{pattern} {n}");
                assert_eq!(idx, expected_idx, "{pattern} {n}");
            }
        }
    }
}

#[test]
fn kth_out_of_bounds_panics() {
    for kth in [2, usize::MAX] {
        assert!(std::panic::catch_unwind(|| partition(&mut [1, 2], &[kth])).is_err());
        assert!(std::panic::catch_unwind(|| argpartition(&[1, 2], &mut [0, 1], &[kth])).is_err());
        // Dates are sorted as a whole, but NumPy checks `kth` all the same.
        let dates = [Datetime(1), Datetime(2)];
        assert!(std::panic::catch_unwind(|| partition(&mut dates.clone(), &[0, kth])).is_err());
        assert!(std::panic::catch_unwind(|| argpartition(&dates, &mut [0, 1], &[0, kth])).is_err());
    }
    assert!(std::panic::catch_unwind(|| introselect::<f64>(&mut [], 0, None)).is_err());
    // Pivots of a longer range must not lead out of a shorter one.
    let mut pivots = Pivots::new();
    introselect(&mut typed::<i32>(&build("i4", "random", 1000, 1)), 500, Some(&mut pivots));
    let result =
        std::panic::catch_unwind(move || introselect(&mut [3, 2, 1], 0, Some(&mut pivots)));
    assert!(result.is_err());
    partition::<f64>(&mut [], &[]);
}
