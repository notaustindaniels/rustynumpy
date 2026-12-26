//! Sorting and searching arrays of objects, with a host that counts references.
//!
//! These tests need a process of their own, because a host can only be installed once.

use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::flags::{SearchSide, SortFlags};
use rustynumpy_core::object::{self, Compare, ObjPtr, ObjectVTable};
use rustynumpy_core::select::{
    argmax, argmin, argpartition, argsort, lexsort, partition, searchsorted, sort,
};
use rustynumpy_core::{DType, Error, ErrorKind, RawArray, Result};
use std::cell::{Cell, RefCell};
use std::sync::Once;

/// An object of the host. It stays in memory after the last reference to it is gone, so
/// that tests notice if somebody still uses it.
struct Object {
    references: Cell<usize>,
    /// Comparisons with an object that has none fail.
    value: Option<i32>,
}

impl Object {
    fn leak(value: Option<i32>) -> ObjPtr {
        let object = Box::leak(Box::new(Object {
            references: Cell::new(1),
            value,
        }));
        std::ptr::from_mut(object).cast()
    }

    /// # Safety
    /// The pointer must come from [`Object::leak`].
    unsafe fn get<'a>(object: ObjPtr) -> &'a Object {
        // SAFETY: objects are never freed.
        let object = unsafe { &*object.cast::<Object>() };
        assert_ne!(object.references.get(), 0, "the object is gone");
        object
    }
}

unsafe fn incref(object: ObjPtr) {
    // SAFETY: guaranteed by the caller.
    let references = &unsafe { Object::get(object) }.references;
    references.set(references.get() + 1);
}

unsafe fn decref(object: ObjPtr) {
    // SAFETY: guaranteed by the caller.
    let references = &unsafe { Object::get(object) }.references;
    references.set(references.get() - 1);
}

thread_local! {
    /// Called by every comparison.
    static HOOK: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

unsafe fn compare_bool(op: Compare, a: ObjPtr, b: ObjPtr) -> Result<bool> {
    HOOK.with_borrow_mut(|hook| {
        if let Some(hook) = hook {
            hook();
        }
    });
    // SAFETY: guaranteed by the caller.
    let values = unsafe { (Object::get(a).value, Object::get(b).value) };
    let (Some(a), Some(b)) = values else {
        return Err(Error::type_("these objects have no order"));
    };
    Ok(match op {
        Compare::Lt => a < b,
        Compare::Le => a <= b,
        Compare::Eq => a == b,
        Compare::Ne => a != b,
        Compare::Gt => a > b,
        Compare::Ge => a >= b,
    })
}

fn install_host() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let vtable = ObjectVTable {
            incref,
            decref,
            release: decref,
            none: || unreachable!(),
            getitem: |_, _| unreachable!(),
            scalar: |_, _| unreachable!(),
            setitem: |_, _, _| unreachable!(),
            is_true: |_| unreachable!(),
            unary: |_, _| unreachable!(),
            binary: |_, _, _| unreachable!(),
            compare: |_, _, _| unreachable!(),
            compare_bool,
        };
        // SAFETY: the functions work with the objects of this test.
        assert!(unsafe { object::set_vtable(vtable) });
    });
}

/// The memory of an array of objects. Every second one belongs to no array.
struct Objects(Box<[ObjPtr]>);

impl Objects {
    fn new(values: impl IntoIterator<Item = Option<i32>>) -> Objects {
        install_host();
        let values = values.into_iter();
        Objects(
            values
                .flat_map(|x| [Object::leak(x), Object::leak(Some(-1))])
                .collect(),
        )
    }

    /// The array, with gaps between its elements.
    fn array(&self) -> RawArray {
        let data = self.0.as_ptr().cast_mut().cast();
        let shape = [self.0.len() as isize / 2];
        RawArray::new(data, &shape, &[16], DType::object(), true)
    }

    /// Replaces all elements like an assignment to the array.
    fn replace(array: &RawArray, value: i32) {
        for i in 0..array.shape[0] {
            // SAFETY: the array has as many elements, which hold references.
            unsafe {
                let item = array.data.offset(i * array.strides[0]).cast::<ObjPtr>();
                decref(item.replace(Object::leak(Some(value))));
            }
        }
    }

    /// The elements of the array. Checks that nobody else has references to objects.
    fn values(&self) -> Vec<Option<i32>> {
        let mut values = Vec::new();
        for (i, &object) in self.0.iter().enumerate() {
            // SAFETY: the memory holds references.
            let object = unsafe { Object::get(object) };
            assert_eq!(object.references.get(), 1);
            if i % 2 == 0 {
                values.push(object.value);
            } else {
                assert_eq!(object.value, Some(-1));
            }
        }
        values
    }
}

fn indices(result: Result<Allocated>) -> Vec<isize> {
    let array = result.unwrap();
    // SAFETY: a new array of this type.
    unsafe { std::slice::from_raw_parts(array.data.cast(), array.size()) }.to_vec()
}

fn position(k: &isize) -> RawArray {
    let data = std::ptr::from_ref(k).cast_mut().cast();
    RawArray::scalar(data, DType::intp())
}

fn numbers(n: i32) -> impl Iterator<Item = Option<i32>> {
    (0..n).map(|i| Some(i * 37 % 101 % 40))
}

#[test]
fn objects_are_put_in_order() {
    for n in [2, 10, 100] {
        let mut sorted: Vec<_> = numbers(n).collect();
        sorted.sort();
        let kth = n as isize / 2;
        // SAFETY: valid arrays, in all tests here.
        unsafe {
            for flags in [SortFlags::NONE, SortFlags::HEAP, SortFlags::STABLE] {
                let objects = Objects::new(numbers(n));
                let order = indices(argsort(&objects.array(), Some(0), flags));
                let values = objects.values();
                let by_index: Vec<_> = order.iter().map(|&i| values[i as usize]).collect();
                assert_eq!(by_index, sorted);
                sort(&objects.array(), 0, flags).unwrap();
                assert_eq!(objects.values(), sorted);
            }
            let objects = Objects::new(numbers(n));
            let order = indices(argpartition(&objects.array(), &position(&kth), Some(0)));
            assert_eq!(
                objects.values()[order[kth as usize] as usize],
                sorted[kth as usize]
            );
            partition(&objects.array(), &position(&kth), 0).unwrap();
            assert_eq!(objects.values()[kth as usize], sorted[kth as usize]);
        }
    }
}

#[test]
fn searches_find_objects() {
    let objects = Objects::new([3, 1, 4, 1, 5, 9, 2, 6, 5, 3].map(Some));
    let array = objects.array();
    // SAFETY: as above.
    unsafe {
        let largest = argmax(&array, None, None, false).map(Option::unwrap);
        assert_eq!(indices(largest), [5]);
        let smallest = argmin(&array, Some(0), None, true).map(Option::unwrap);
        assert_eq!(indices(smallest), [1]);
        let order = indices(lexsort(&[&array, &array], 0));
        assert_eq!(order, [1, 3, 6, 0, 9, 2, 4, 8, 7, 5]);
        sort(&array, 0, SortFlags::STABLE).unwrap();
        let keys = Objects::new([5, 0, 10].map(Some));
        for (side, expected) in [
            (SearchSide::Left, [6, 0, 10]),
            (SearchSide::Right, [8, 0, 10]),
        ] {
            let found = searchsorted(&array, &keys.array(), side, None);
            assert_eq!(indices(found), expected);
        }
        keys.values();
    }
    objects.values();
}

#[test]
fn no_object_gets_lost_if_a_comparison_fails() {
    for n in [2, 10, 100] {
        let mut values: Vec<_> = numbers(n).collect();
        values[n as usize / 2] = None;
        let objects = Objects::new(values);
        let array = objects.array();
        let everything = || {
            let mut objects = objects.0.to_vec();
            objects.sort();
            objects
        };
        let before = everything();
        let kth = 1;
        let check = |result: Result<()>| {
            let error = result.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Type);
            assert_eq!(error.message(), "these objects have no order");
            objects.values();
            assert_eq!(everything(), before);
        };
        // SAFETY: as above.
        unsafe {
            for flags in [SortFlags::NONE, SortFlags::HEAP, SortFlags::STABLE] {
                check(argsort(&array, None, flags).map(drop));
                check(sort(&array, 0, flags));
            }
            check(argpartition(&array, &position(&kth), None).map(drop));
            check(partition(&array, &position(&kth), 0));
            check(argmax(&array, None, None, false).map(drop));
            check(argmin(&array, None, None, false).map(drop));
            check(lexsort(&[&array], 0).map(drop));
            check(searchsorted(&array, &array, SearchSide::Left, None).map(drop));
        }
    }
}

#[test]
fn comparisons_may_change_the_array() {
    let n = 40;
    let mut sorted: Vec<_> = numbers(n).collect();
    sorted.sort();
    // Replaces all objects in the array once during the operation.
    let during = |after: usize, operation: &dyn Fn(&RawArray)| {
        let objects = Objects::new(numbers(n));
        let array = objects.array();
        let mut countdown = after;
        let replaced = array.clone();
        HOOK.set(Some(Box::new(move || {
            countdown = countdown.wrapping_sub(1);
            if countdown == 0 {
                Objects::replace(&replaced, 7);
            }
        })));
        operation(&array);
        HOOK.set(None);
        objects.values()
    };
    for after in [1, 2, 30, 100] {
        // SAFETY: as above.
        unsafe {
            for flags in [SortFlags::NONE, SortFlags::HEAP, SortFlags::STABLE] {
                let values = during(after, &|array| sort(array, 0, flags).unwrap());
                assert_eq!(values, sorted, "the sorted objects should overwrite others");
                during(after, &|array| {
                    let order = indices(argsort(array, None, flags));
                    let values: Vec<_> = numbers(n).collect();
                    assert!(order.is_sorted_by_key(|&i| values[i as usize]));
                });
            }
            during(after, &|array| {
                argmax(array, None, None, false).unwrap();
            });
            during(after, &|array| {
                searchsorted(array, array, SearchSide::Right, None).unwrap();
            });
        }
    }
}
