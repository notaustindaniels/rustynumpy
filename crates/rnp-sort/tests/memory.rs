//! What happens if there is not enough memory for the work buffers.
//!
//! NumPy raises a `MemoryError` then. The functions of this crate turn to an algorithm that
//! needs less memory if there is one, whose result has to be the same, and otherwise return
//! `NoMemory` without losing any element.

use core::fmt::Debug;
use rnp_math::{c64, c128, f16};
use rnp_sort::cpu::{SimdLevel, set_max_level};
use rnp_sort::lexsort::{self, ByteOrder};
use rnp_sort::strings::{self, Chars};
use rnp_sort::{
    Datetime64, NoMemory, SortError, SortKey, SortKind, argpartition, argsort, generic, partition,
    sort,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// Larger allocations fail in this thread.
    static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
    static REFUSED: Cell<usize> = const { Cell::new(0) };
}

struct Limited;

// SAFETY: forwards everything to the allocator of the system or fails.
unsafe impl GlobalAlloc for Limited {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > LIMIT.get() {
            REFUSED.set(REFUSED.get() + 1);
            return core::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Limited = Limited;

/// Counts what became of the calls that had to do with less memory than they wanted.
#[derive(Default, Debug)]
struct Outcomes {
    fell_back: usize,
    gave_up: usize,
}

impl Outcomes {
    /// Runs `f` while allocations of more than `limit` bytes fail.
    fn run<R>(&mut self, limit: usize, f: impl FnOnce() -> Result<R, NoMemory>) -> Option<R> {
        REFUSED.set(0);
        LIMIT.set(limit);
        let result = f();
        LIMIT.set(usize::MAX);
        let refused = REFUSED.get() != 0;
        match result {
            Ok(x) => {
                self.fell_back += refused as usize;
                Some(x)
            }
            Err(NoMemory) => {
                assert!(refused, "gave up without a reason");
                self.gave_up += 1;
                None
            }
        }
    }
}

const N: usize = 3000;
/// From nothing at all to enough for all but the last of several buffers.
const LIMITS: [usize; 9] = [0, 100, N / 2, N, 2 * N, 4 * N, 8 * N, 12 * N, 16 * N];
const KINDS: [SortKind; 3] = [SortKind::Quick, SortKind::Heap, SortKind::Stable];

fn random(n: usize) -> impl Iterator<Item = u64> {
    (1..=n as u64).map(|i| {
        let z = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z ^ (z >> 27)
    })
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: none of the types has padding.
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Checks that `b` has the same elements of `size` bytes as `a` in some order.
fn assert_permutation(a: &[u8], b: &[u8], size: usize) {
    let sorted = |v: &[u8]| {
        let mut elements: Vec<Vec<u8>> = v.chunks(size).map(<[u8]>::to_vec).collect();
        elements.sort();
        elements
    };
    assert_eq!(sorted(a), sorted(b));
}

fn assert_indices(perm: &[isize]) {
    let mut perm = perm.to_vec();
    perm.sort();
    assert!(perm.iter().enumerate().all(|(i, &p)| p == i as isize));
}

fn check_numbers<T: SortKey + Debug>(outcomes: &mut Outcomes, v: &[T]) {
    let n = v.len();
    for limit in LIMITS {
        for kind in KINDS {
            for descending in [false, true] {
                let mut expected = v.to_vec();
                sort(&mut expected, kind, descending).unwrap();
                let mut a = v.to_vec();
                match outcomes.run(limit, || sort(&mut a, kind, descending)) {
                    Some(()) => assert_eq!(bytes(&a), bytes(&expected), "{limit} {kind:?}"),
                    None => {
                        assert_eq!(kind, SortKind::Stable);
                        assert_permutation(bytes(v), bytes(&a), size_of::<T>());
                    }
                }

                let mut expected = vec![0; n];
                argsort(v, &mut expected, kind, descending).unwrap();
                let mut perm = vec![0; n];
                match outcomes.run(limit, || argsort(v, &mut perm, kind, descending)) {
                    Some(()) => assert_eq!(perm, expected, "{limit} {kind:?}"),
                    None => {
                        assert_eq!(kind, SortKind::Stable);
                        assert_indices(&perm);
                    }
                }
            }
        }
        for kth in [&[n / 2][..], &[3, n / 4, n - 1]] {
            let mut expected = v.to_vec();
            partition(&mut expected, kth);
            let mut a = v.to_vec();
            outcomes.run(limit, || {
                partition(&mut a, kth);
                Ok(())
            });
            assert_eq!(bytes(&a), bytes(&expected), "{limit} {kth:?}");

            let mut expected = vec![0; n];
            argpartition(v, &mut expected, kth);
            let mut perm = vec![0; n];
            outcomes.run(limit, || {
                argpartition(v, &mut perm, kth);
                Ok(())
            });
            assert_eq!(perm, expected, "{limit} {kth:?}");
        }
    }
}

/// Floats including zeros of both signs and several NaN, all of which need buffers.
fn floats<T>(new: impl Fn(f64) -> T) -> Vec<T> {
    let number = |x: u64| match x % 11 {
        0 => f64::NAN,
        1 => -f64::NAN,
        2 => 0.0,
        3 => -0.0,
        _ => (x >> 8) as i32 as f64 / 65536.0,
    };
    random(N).map(|x| new(number(x))).collect()
}

#[test]
fn numbers() {
    let mut outcomes = Outcomes::default();
    for level in [SimdLevel::Scalar, SimdLevel::Avx2, SimdLevel::Avx512Spr] {
        set_max_level(level);
        let o = &mut outcomes;
        check_numbers(o, &random(N).map(|x| x % 3 == 0).collect::<Vec<bool>>());
        check_numbers(o, &random(N).map(|x| x as u8).collect::<Vec<_>>());
        check_numbers(o, &random(N).map(|x| x as i16 % 1000).collect::<Vec<_>>());
        check_numbers(o, &random(N).map(|x| x as i32 % 1000).collect::<Vec<_>>());
        check_numbers(o, &random(N).map(|x| x as i64 % 1000).collect::<Vec<_>>());
        let nat = |x: u64| {
            if x.is_multiple_of(9) {
                Datetime64::NAT
            } else {
                Datetime64(x as i64 >> 50)
            }
        };
        check_numbers(o, &random(N).map(nat).collect::<Vec<_>>());
        check_numbers(o, &floats(f16::from_f64));
        check_numbers(o, &floats(|x| x as f32));
        check_numbers(o, &floats(|x| x));
        check_numbers(o, &floats(|x| c64::new(x as f32, 1.0)));
        check_numbers(o, &floats(|x| c128::new(1.0, x)));
        // without zeros and NaN, which rule out some algorithms
        let whole = |x: u64| (x % 1000) as f64 + 1.0;
        check_numbers(o, &random(N).map(whole).collect::<Vec<_>>());
        check_numbers(
            o,
            &random(N)
                .map(|x| c128::new(whole(x), whole(x >> 20)))
                .collect::<Vec<_>>(),
        );
    }
    assert!(
        outcomes.fell_back > 1000 && outcomes.gave_up > 100,
        "{outcomes:?}"
    );
}

#[test]
fn elements_of_any_size() {
    let mut outcomes = Outcomes::default();
    for size in [1, 4, 8, 12, 16, 24] {
        let v: Vec<u8> = random(N * size).map(|x| (x % 3) as u8).collect();
        for (limit, kind) in LIMITS
            .iter()
            .flat_map(|&limit| KINDS.map(|kind| (limit, kind)))
        {
            let cmp = |a: *const u8, b: *const u8| {
                // SAFETY: only called with pointers to strings.
                Ok::<_, ()>(unsafe { strings::compare(a, b, size, Chars::Bytes) })
            };
            let no_memory = |e| match e {
                SortError::NoMemory => NoMemory,
                SortError::Compare(()) => unreachable!(),
            };
            // SAFETY: there are `N` strings, and as many indices.
            let sorts: [&dyn Fn(&mut [u8]) -> Result<(), NoMemory>; 3] = unsafe {
                [
                    &|a| strings::sort(a.as_mut_ptr(), N, size, Chars::Bytes, kind, true),
                    &|a| generic::sort(a.as_mut_ptr(), N, size, kind, cmp).map_err(no_memory),
                    &|a| generic::mergesort(a.as_mut_ptr(), N, size, cmp).map_err(no_memory),
                ]
            };
            for sort in sorts {
                let mut expected = v.clone();
                sort(&mut expected).unwrap();
                let mut a = v.clone();
                match outcomes.run(limit, || sort(&mut a)) {
                    Some(()) => assert_eq!(a, expected, "{size} {limit} {kind:?}"),
                    None => assert_permutation(&v, &a, size),
                }
            }

            let keys = v.as_ptr();
            let order = ByteOrder::Native;
            // SAFETY: as above.
            let argsorts: [&dyn Fn(&mut [isize]) -> Result<(), NoMemory>; 4] = unsafe {
                [
                    &|p| {
                        let p = p.as_mut_ptr();
                        strings::argsort(keys, p, N, size, Chars::Bytes, kind, false)
                    },
                    &|p| {
                        let p = p.as_mut_ptr();
                        generic::argsort(keys, p, N, size, kind, cmp).map_err(no_memory)
                    },
                    &|p| {
                        let p = p.as_mut_ptr();
                        generic::argmergesort(keys, p, N, size, cmp).map_err(no_memory)
                    },
                    &|p| lexsort::by_string(keys, size as isize, size, false, order, p),
                ]
            };
            for argsort in argsorts {
                let mut expected = vec![0; N];
                lexsort::start(&mut expected);
                let mut perm = expected.clone();
                argsort(&mut expected).unwrap();
                match outcomes.run(limit, || argsort(&mut perm)) {
                    Some(()) => assert_eq!(perm, expected, "{size} {limit} {kind:?}"),
                    None => assert_indices(&perm),
                }
            }
        }
    }
    assert!(
        outcomes.fell_back > 100 && outcomes.gave_up > 100,
        "{outcomes:?}"
    );
}

#[test]
fn lexsort_of_swapped_keys() {
    let mut outcomes = Outcomes::default();
    let v = floats(|x| x.swap_bytes());
    for limit in LIMITS {
        for order in [ByteOrder::Native, ByteOrder::Swapped] {
            let by_key = |perm: &mut [isize]| {
                // SAFETY: there are as many keys as indices.
                unsafe { lexsort::by_strided_key::<f64>(v.as_ptr().cast(), 8, order, perm) }
            };
            let mut expected = vec![0; N];
            lexsort::start(&mut expected);
            let mut perm = expected.clone();
            by_key(&mut expected).unwrap();
            match outcomes.run(limit, || by_key(&mut perm)) {
                Some(()) => assert_eq!(perm, expected, "{limit} {order:?}"),
                None => assert_indices(&perm),
            }
        }
    }
    assert!(
        outcomes.fell_back > 0 && outcomes.gave_up > 0,
        "{outcomes:?}"
    );
}
