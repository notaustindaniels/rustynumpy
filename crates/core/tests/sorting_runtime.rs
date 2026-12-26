//! Sorting and searching objects, with a runtime that orders them as Python does, or that
//! interferes with the array.

#[path = "sorting/replay.rs"]
mod replay;
#[path = "sorting/runtime.rs"]
mod runtime;

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use runtime::{install, integers, python_order, references, to_integers, value, with_hook};
use rustynumpy_core::dtype::Field;
use rustynumpy_core::object::{CmpOp, ObjectRef};
use rustynumpy_core::sorting::{SortKind, SortOpts};
use rustynumpy_core::{DType, NdArray, bail, s};
use rustynumpy_testkit::golden;

const KINDS: [SortKind; 3] = [SortKind::Quicksort, SortKind::Heapsort, SortKind::Stable];

fn by(kind: SortKind) -> SortOpts {
    SortOpts { kind: Some(kind), ..Default::default() }
}

fn sorted(mut v: Vec<i64>) -> Vec<i64> {
    v.sort();
    v
}

/// The order after a comparison that fails is the same as in NumPy, too.
#[test]
#[cfg_attr(miri, ignore)]
fn objects_match_numpy() {
    install();
    golden!("sorting_object").layout().run(replay::answer);
    golden!("sorting_random_objects").layout().run(replay::answer);
}

/// Numbers in some order.
fn shuffled(n: i64) -> impl Iterator<Item = i64> {
    (0..n).map(move |i| i * 7919 % n)
}

/// Every function that sorts or searches, on contiguous and other lanes. The array must hold
/// the same objects as before.
fn exercise(
    n: i64,
    hook: impl Fn(CmpOp, &ObjectRef, &ObjectRef) -> rustynumpy_core::Result<bool> + Copy + 'static,
) {
    let before = references();
    {
        let wide = integers(shuffled(2 * n));
        let lanes = [integers(shuffled(n)), wide.i(s![..;2]).unwrap(), wide.i(s![..;-2]).unwrap()];
        for a in lanes {
            let all = sorted(to_integers(&a));
            with_hook(hook, || {
                for kind in KINDS {
                    let _ = a.sort_with(-1, &by(kind));
                    assert_eq!(sorted(to_integers(&a)), all, "{kind:?}");
                    if let Ok(idx) = a.argsort_with(-1, &by(kind)) {
                        let idx = sorted(idx.to_vec().unwrap());
                        assert!(idx.into_iter().eq(0..n), "{kind:?}");
                    }
                }
                let _ = a.partition(n / 2, -1);
                assert_eq!(sorted(to_integers(&a)), all);
                let _ = a.argpartition([0, n / 2], -1);
                let _ = rustynumpy_core::sorting::lexsort(&[&a, &a], -1);
                if let Ok(places) = a.searchsorted(&a) {
                    assert!(places.to_vec::<i64>().unwrap().iter().all(|i| (0..=n).contains(i)));
                }
            });
        }
    }
    assert_eq!(references(), before);
}

#[test]
fn nonsensical_orders() {
    let n = if cfg!(miri) { 18 } else { 200 };
    exercise(n, |_, _, _| Ok(true));
    exercise(n, |_, _, _| Ok(false));
    exercise(n, |op, _, _| Ok(op == CmpOp::Gt));
    thread_local!(static STATE: Cell<u64> = const { Cell::new(1) });
    exercise(n, |_, _, _| {
        STATE.set(STATE.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
        Ok(STATE.get() >> 63 == 1)
    });
}

#[test]
fn failing_comparisons() {
    thread_local!(static LEFT: Cell<u32> = const { Cell::new(0) });
    let (n, limits) = if cfg!(miri) { (18, &[25][..]) } else { (100, &[0, 1, 7, 30, 150][..]) };
    for &left in limits {
        exercise(n, move |op, a, b| {
            // Each sort begins with no comparisons left, or with what another one has not used.
            let Some(rest) = LEFT.get().checked_sub(1) else {
                LEFT.set(left);
                bail!(Value, "enough");
            };
            LEFT.set(rest);
            python_order(op, a, b)
        });
    }
}

/// Nothing asks for another comparison after an error, and the first error is raised.
#[test]
fn no_comparisons_after_an_error() {
    for kind in KINDS {
        let a = integers(shuffled(50));
        thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });
        CALLS.set(0);
        let hook = |op, a: &ObjectRef, b: &ObjectRef| {
            CALLS.set(CALLS.get() + 1);
            assert!(CALLS.get() <= 20);
            if CALLS.get() == 20 {
                bail!(Value, "number {}", CALLS.get());
            }
            python_order(op, a, b)
        };
        let error = with_hook(hook, || a.sort_with(-1, &by(kind))).unwrap_err();
        assert_eq!(error.message(), "number 20");
    }
}

/// A comparison may replace the objects of the array. NumPy sorts the memory at the same
/// time; here the sorted objects win.
#[test]
fn arrays_that_change_while_they_are_sorted() {
    let n = if cfg!(miri) { 18 } else { 60 };
    for step in [1, 2] {
        for kind in KINDS {
            let before = references();
            {
                let a = integers(shuffled(n)).i(s![..;step]).unwrap();
                let all = sorted(to_integers(&a));
                let victim = a.clone();
                let hook = move |op, a: &ObjectRef, b: &ObjectRef| {
                    for i in 0..victim.size() {
                        // SAFETY: an element of the array.
                        unsafe { ObjectRef::NONE.store(victim.ptr_at(&[i]).unwrap()) };
                    }
                    python_order(op, a, b)
                };
                with_hook(hook, || a.sort_with(-1, &by(kind))).unwrap();
                assert_eq!(to_integers(&a), all);
            }
            assert_eq!(references(), before);
        }
    }
    // The other functions only read, and find `None` after the first comparison.
    let a = integers(shuffled(20));
    let victim = a.clone();
    let hook = move |op, a: &ObjectRef, b: &ObjectRef| {
        for i in 0..victim.size() {
            // SAFETY: an element of the array.
            unsafe { ObjectRef::NONE.store(victim.ptr_at(&[i]).unwrap()) };
        }
        python_order(op, a, b)
    };
    let error = with_hook(hook, || a.argsort(-1)).unwrap_err();
    assert!(error.message().ends_with("'NoneType' and 'NoneType'"), "{error}");
}

/// Objects survive a comparison that unwinds.
#[test]
fn panics_in_comparisons() {
    for kind in KINDS {
        for calls in if cfg!(miri) { &[25][..] } else { &[1, 5, 60] } {
            let calls = *calls;
            let before = references();
            {
                let a = integers(shuffled(40));
                let left = Cell::new(calls);
                let hook = move |op, a: &ObjectRef, b: &ObjectRef| {
                    left.set(left.get() - 1);
                    if left.get() == 0 {
                        // Not `panic!`, which would print a message.
                        std::panic::resume_unwind(Box::new("stop"));
                    }
                    python_order(op, a, b)
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    with_hook(hook, || a.sort_with(-1, &by(kind)))
                }));
                assert!(result.is_err());
                assert_eq!(sorted(to_integers(&a)), Vec::from_iter(0..40));
            }
            assert_eq!(references(), before);
        }
    }
}

/// Objects next to other fields, sorted by any of them.
#[test]
fn objects_in_structures() {
    let field = |name: &str, dtype, offset| Field { name: name.into(), title: None, dtype, offset };
    install();
    let before = references();
    {
        let keys = integers(shuffled(30));
        let dtype = DType::structured(
            vec![field("i", DType::I16, 0), field("o", DType::OBJECT, 2)],
            10,
            1,
            false,
        )
        .unwrap();
        let a = NdArray::zeros(30, dtype).unwrap();
        a.field_view("o").unwrap().assign(&keys).unwrap();
        a.field_view("i").unwrap().assign(&NdArray::from_vec((0..30i16).rev().collect())).unwrap();
        let order = Some(vec!["o".to_owned()]);
        a.sort_with(-1, &SortOpts { order, ..Default::default() }).unwrap();
        assert!(to_integers(&a.field_view("o").unwrap()).into_iter().eq(0..30));
        let idx = a.argsort(-1).unwrap().to_vec::<i64>().unwrap();
        let rows = a.field_view("i").unwrap().to_vec::<i16>().unwrap();
        assert!(idx.iter().map(|&i| rows[i as usize]).eq(0..30));
        a.sort(-1).unwrap();
        assert!(a.field_view("i").unwrap().to_vec::<i16>().unwrap().into_iter().eq(0..30));
        let o = a.field_view("o").unwrap();
        assert_ne!(*value(&unsafe { ObjectRef::load(o.data_ptr()) }), *value(&ObjectRef::NONE));
    }
    assert_eq!(references(), before);
}
