//! What happens without memory for the working space.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rustynumpy_math::sorting::*;

use crate::data::{build, bytes_of, typed};
use crate::identity;
use crate::string::{self, Bytes};

thread_local! {
    static EXHAUSTED: Cell<bool> = const { Cell::new(false) };
}

struct Exhaustible;

// SAFETY: the system's allocator, which may fail at any time.
unsafe impl GlobalAlloc for Exhaustible {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if EXHAUSTED.get() { std::ptr::null_mut() } else { unsafe { System.alloc(layout) } }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Exhaustible = Exhaustible;

fn without_memory<R>(f: impl FnOnce() -> R) -> R {
    EXHAUSTED.set(true);
    let result = f();
    EXHAUSTED.set(false);
    result
}

#[test]
fn stable_sorts_report_missing_memory() {
    fn check<T: Copy>(v: &[T], sort: fn(&mut [T]) -> Result<(), OutOfMemory>) {
        let mut a = v.to_vec();
        assert_eq!(without_memory(|| sort(&mut a)), Err(OutOfMemory));
        // Nothing is lost.
        let sorted = |v: &[T]| {
            let mut v: Vec<Vec<u8>> =
                v.iter().map(|x| bytes_of(std::slice::from_ref(x)).to_vec()).collect();
            v.sort();
            v
        };
        assert_eq!(sorted(&a), sorted(v));
    }
    let bytes = build("i8", "random", 500, 1);
    let ints = typed::<i64>(&bytes);
    let small = typed::<i16>(&bytes);
    check(&ints, |v| mergesort(v, false));
    check(&ints, |v| timsort(v, false));
    check(&ints, |v| radixsort(v, false));
    check(&small, |v| radixsort(v, true));
    check(&ints, |v| unsafe { string::mergesort::<Bytes>(v.as_mut_ptr().cast(), 500, 8, false) });
    check(&ints, |v| unsafe { string::timsort::<Bytes>(v.as_mut_ptr().cast(), 500, 8, true) });
    let generic_sorts: [fn(&mut [i64]) -> Result<(), OutOfMemory>; 2] = [
        |v| unsafe {
            let cmp = &mut |a: *const u8, b: *const u8| Ok((*a).cmp(&*b));
            generic::mergesort(v.as_mut_ptr().cast(), 500, 8, cmp)
        },
        |v| unsafe {
            let cmp = &mut |a: *const u8, b: *const u8| Ok((*a).cmp(&*b));
            generic::timsort(v.as_mut_ptr().cast(), 500, 8, cmp)
        },
    ];
    generic_sorts.into_iter().for_each(|sort| check(&ints, sort));

    type ArgSort = fn(&[i64], &mut [i64]) -> Result<(), OutOfMemory>;
    let argsorts: [ArgSort; 5] = [
        |v, idx| amergesort(v, idx, false),
        |v, idx| atimsort(v, idx, true),
        |v, idx| aradixsort(v, idx, false),
        |v, idx| argsort_kernel::<i64>(SortKind::Stable, false)(v, idx),
        |v, idx| unsafe {
            let cmp = &mut |a: *const u8, b: *const u8| Ok((*a).cmp(&*b));
            generic::atimsort(v.as_ptr().cast(), idx.as_mut_ptr(), 500, 8, cmp)
        },
    ];
    for argsort in argsorts {
        let mut idx = identity(500);
        assert_eq!(without_memory(|| argsort(&ints, &mut idx)), Err(OutOfMemory));
        idx.sort();
        assert_eq!(idx, identity(500));
    }
}

/// The default sort works in place, whichever way it takes.
#[test]
fn default_sorts_need_no_memory() {
    fn check<T: SortKey>(dtype: &str) {
        let v = typed::<T>(&build(dtype, "special", 5000, 2));
        let (mut found, mut expected) = (v.clone(), v);
        without_memory(|| {
            sort_kernel::<T>(SortKind::Quick, false)(&mut found).unwrap();
            quicksort(&mut expected, false);
        });
        assert!(found.iter().zip(&expected).all(|(&a, &b)| !T::lt(a, b) && !T::lt(b, a)));
    }
    check::<u8>("u1");
    check::<i16>("i2");
    check::<i32>("i4");
    check::<u64>("u8");
    check::<rustynumpy_math::f16>("f2");
    check::<f32>("f4");
    check::<f64>("f8");
    check::<Datetime>("M8[s]");
}
