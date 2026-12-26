//! Copies and casts of objects, which must neither lose nor invent references. This test
//! runs in its own process because it brings a host along that counts them.

use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::flags::{Casting, Order};
use rustynumpy_core::object::{ObjPtr, ObjectVTable, set_vtable};
use rustynumpy_core::transfer::{
    assign_array, assign_scalar, assign_zero, cast_element, copy_as_flat, copy_element,
    fill_with_object, to_new,
};
use rustynumpy_core::{DType, RawArray, TypeNum, refs};
use std::cell::Cell;

struct Object {
    refs: Cell<isize>,
    value: i64,
}

thread_local! {
    /// Objects that have not been freed.
    static ALIVE: Cell<isize> = const { Cell::new(0) };
}

/// Converting an object with this value fails.
const POISON: i64 = 13;

/// The value of `None`.
const NONE: i64 = -1;

fn new_object(value: i64) -> ObjPtr {
    ALIVE.set(ALIVE.get() + 1);
    let object = Object {
        refs: Cell::new(1),
        value,
    };
    Box::into_raw(Box::new(object)).cast()
}

unsafe fn incref(object: ObjPtr) {
    // SAFETY: objects are alive while there are references.
    let refs = unsafe { &(*object.cast::<Object>()).refs };
    refs.set(refs.get() + 1);
}

unsafe fn decref(object: ObjPtr) {
    // SAFETY: as above.
    let refs = unsafe { &(*object.cast::<Object>()).refs };
    refs.set(refs.get() - 1);
    if refs.get() == 0 {
        ALIVE.set(ALIVE.get() - 1);
        // SAFETY: this was the last reference to a boxed object.
        drop(unsafe { Box::from_raw(object.cast::<Object>()) });
    }
}

/// Numbers become objects of their value, structs objects of their size.
unsafe fn getitem(dtype: &DType, ptr: *const u8) -> Result<ObjPtr> {
    Ok(new_object(match dtype.num() {
        // SAFETY: the element is an int64.
        TypeNum::INT64 => unsafe { ptr.cast::<i64>().read_unaligned() },
        TypeNum::Void => dtype.itemsize() as i64,
        other => panic!("{other:?}"),
    }))
}

/// Structs get the object in their first field, and blocks in all of their elements.
unsafe fn setitem(dtype: &DType, object: ObjPtr, ptr: *mut u8) -> Result<()> {
    // SAFETY: the object is alive.
    let value = unsafe { (*object.cast::<Object>()).value };
    if value == POISON {
        return Err(Error::value("unlucky"));
    }
    // SAFETY: `ptr` is an element of the dtype, and what is set below are parts of it.
    unsafe {
        if dtype.num() == TypeNum::INT64 {
            ptr.cast::<i64>().write_unaligned(value);
        } else if dtype.num() == TypeNum::Object {
            incref(object);
            let old = ptr.cast::<ObjPtr>().read_unaligned();
            ptr.cast::<ObjPtr>().write_unaligned(object);
            if !old.is_null() {
                decref(old);
            }
        } else if let Some((base, _)) = dtype.subarray_info() {
            for offset in (0..dtype.itemsize()).step_by(base.itemsize()) {
                setitem(base, object, ptr.add(offset))?;
            }
        } else if let Some([first, ..]) = dtype.fields() {
            setitem(&first.dtype, object, ptr.add(first.offset))?;
        } else {
            panic!("{dtype:?}");
        }
    }
    Ok(())
}

/// Runs a test and checks that nothing is left over.
fn without_leaks(test: impl FnOnce()) {
    let vtable = ObjectVTable {
        incref,
        decref,
        release: decref,
        none: || new_object(NONE),
        getitem,
        scalar: |_, _| unreachable!(),
        setitem,
        is_true: |_| unreachable!(),
        unary: |_, _| unreachable!(),
        binary: |_, _, _| unreachable!(),
        compare: |_, _, _| unreachable!(),
        compare_bool: |_, _, _| unreachable!(),
    };
    // SAFETY: the functions work with the objects of this test.
    unsafe { set_vtable(vtable) };
    assert_eq!(ALIVE.get(), 0);
    test();
    assert_eq!(ALIVE.get(), 0);
}

/// An array with new objects. Without enough values the rest are null pointers.
fn objects(shape: &[isize], values: impl IntoIterator<Item = i64>) -> Allocated {
    let array = Allocated::uninit(shape, DType::object(), Order::C).unwrap();
    for (i, value) in values.into_iter().enumerate() {
        assert!(i < array.size());
        // SAFETY: the array is contiguous and has at least `i + 1` elements.
        unsafe { *array.data.cast::<ObjPtr>().add(i) = new_object(value) };
    }
    array
}

/// The values of objects one after the other, with the number of references to each. Null
/// pointers are zeros.
fn read(data: *const u8, stride: isize, n: usize) -> Vec<(i64, isize)> {
    let object = |i| {
        // SAFETY: the tests only pass memory with objects.
        let object = unsafe { data.offset(i * stride).cast::<ObjPtr>().read_unaligned() };
        // SAFETY: the memory has a reference to it.
        unsafe { object.cast::<Object>().as_ref() }.map_or((0, 0), |o| (o.value, o.refs.get()))
    };
    (0..n as isize).map(object).collect()
}

fn contents(array: &RawArray) -> Vec<(i64, isize)> {
    read(array.data, 8, array.size())
}

fn ints(values: &[i64]) -> RawArray {
    let data = values.as_ptr().cast_mut().cast();
    RawArray::contiguous(data, &[values.len() as isize], DType::of::<i64>(), false)
}

/// Every element with the same number of references.
fn all<const N: usize>(values: [i64; N], references: isize) -> Vec<(i64, isize)> {
    values.map(|value| (value, references)).to_vec()
}

fn assign(dst: &RawArray, src: &RawArray) -> Result<()> {
    // SAFETY: the tests keep their arrays alive.
    unsafe { assign_array(dst, src, None, Casting::Unsafe) }
}

#[test]
fn references_are_copied() {
    without_leaks(|| {
        let a = objects(&[2, 3], 1..7);
        let b = objects(&[2, 3], 10..14);
        assign(&b, &a).unwrap();
        assert_eq!(contents(&b), all([1, 2, 3, 4, 5, 6], 2));
        // Copying an array to itself changes nothing.
        assign(&b, &b).unwrap();
        assert_eq!(contents(&b), all([1, 2, 3, 4, 5, 6], 2));

        // One row for both, where the mask allows it.
        let row = RawArray::new(a.data, &[3], &[8], DType::object(), false);
        let mut mask = [true, false, true];
        let mask = RawArray::contiguous(mask.as_mut_ptr().cast(), &[3], DType::boolean(), false);
        // SAFETY: all arrays are alive.
        unsafe { assign_array(&b, &row, Some(&mask), Casting::No).unwrap() };
        let expected = [(1, 3), (2, 2), (3, 3), (1, 3), (5, 2), (3, 3)];
        assert_eq!(contents(&b), expected);

        // SAFETY: as above.
        let copy = unsafe { to_new(&a.reversed(), &DType::object(), Order::C) }.unwrap();
        drop((a, b));
        assert_eq!(contents(&copy), all([1, 4, 2, 5, 3, 6], 1));
    });
}

#[test]
fn overlapping_references() {
    without_leaks(|| {
        // a[1:] = a[:-1]
        let a = objects(&[4], 1..5);
        let part = |start: isize, step: isize, len| {
            let data = a.data.wrapping_offset(8 * start);
            RawArray::new(data, &[len], &[8 * step], DType::object(), true)
        };
        assign(&part(1, 1, 3), &part(0, 1, 3)).unwrap();
        assert_eq!(contents(&a), [(1, 2), (1, 2), (2, 1), (3, 1)]);
        // a[:] = a[::-1]
        assign(&a, &part(3, -1, 4)).unwrap();
        assert_eq!(contents(&a), [(3, 1), (2, 1), (1, 2), (1, 2)]);
        // a[:] = a[2]
        assign(&a, &part(2, 0, 4)).unwrap();
        assert_eq!(contents(&a), all([1, 1, 1, 1], 4));
    });
}

#[test]
fn casts() {
    without_leaks(|| {
        let a = objects(&[3], [5]);
        assign(&a, &ints(&[7, 8, 9])).unwrap();
        assert_eq!(contents(&a), all([7, 8, 9], 1));
        let mut out = [0i64; 3];
        let numbers = RawArray::contiguous(out.as_mut_ptr().cast(), &[3], DType::of::<i64>(), true);
        assign(&numbers, &a).unwrap();
        assert_eq!(out, [7, 8, 9]);

        // The elements before an error are there.
        let unlucky = objects(&[3], [1, POISON, 3]);
        let error = assign(&numbers, &unlucky).unwrap_err();
        assert_eq!(error.message(), "unlucky");
        assert_eq!(out, [1, 8, 9]);

        // One number for all, but every element is an object of its own.
        let value = 4i64.to_ne_bytes();
        let dtype = DType::of::<i64>();
        // SAFETY: the array is alive, and the value is an int64.
        unsafe { assign_scalar(&a, &dtype, value.as_ptr(), None, Casting::Safe).unwrap() };
        assert_eq!(contents(&a), all([4, 4, 4], 1));
    });
}

#[test]
fn filling() {
    without_leaks(|| {
        let a = objects(&[3], 1..3);
        let object = new_object(6);
        // SAFETY: the array and the object are alive.
        unsafe { fill_with_object(&a, object).unwrap() };
        assert_eq!(contents(&a), all([6, 6, 6], 4));
        // SAFETY: the reference is ours.
        unsafe { decref(object) };
        // SAFETY: as above.
        unsafe { assign_zero(&a, None).unwrap() };
        let zeros = contents(&a);
        assert!(zeros.iter().all(|object| object.0 == 0), "{zeros:?}");
        // SAFETY: the array owns its elements.
        unsafe { refs::clear(&a) };
        assert_eq!(contents(&a), all([0, 0, 0], 0));
        // SAFETY: the elements are zeroed.
        unsafe { refs::none_fill(&a).unwrap() };
        assert_eq!(contents(&a), all([NONE, NONE, NONE], 3));
    });
}

#[test]
fn fields_with_references() {
    without_leaks(|| {
        let (object, int) = (DType::object(), DType::of::<i64>());
        let pair = DType::structured([("a", object.clone()), ("b", int.clone())], false).unwrap();
        let swapped =
            DType::structured([("c", int.clone()), ("d", object.clone())], false).unwrap();
        // One object for both fields.
        let a = objects(&[2], [3, 4]);
        let b = Allocated::zeros(&[2], pair.clone(), Order::C).unwrap();
        assign(&b, &a).unwrap();
        assert_eq!(read(b.data, 16, 2), all([3, 4], 2));

        // The first field becomes a number and the second an object.
        let c = Allocated::zeros(&[2], swapped.clone(), Order::C).unwrap();
        // SAFETY: the element has 16 bytes, the last eight of which are an int64.
        unsafe { b.data.add(8).cast::<i64>().write(70) };
        assign(&c, &b).unwrap();
        // SAFETY: each element begins with an int64.
        let first = |i: usize| unsafe { c.data.add(16 * i).cast::<i64>().read() };
        assert_eq!([first(0), first(1)], [3, 4]);
        assert_eq!(read(c.data.wrapping_add(8), 16, 2)[0], (70, 1));

        // Whole structs become objects through the host, and the other way round.
        assign(&a, &c).unwrap();
        assert_eq!(contents(&a), all([16, 16], 1));
        assign(&b, &a).unwrap();
        assert_eq!(read(b.data, 16, 2), all([16, 16], 2));
        // SAFETY: both are single elements of these dtypes.
        unsafe {
            copy_element(&pair, b.data, b.data.add(16));
            cast_element(&pair, b.data, &swapped, c.data).unwrap();
        }
        assert_eq!(read(b.data, 16, 2), all([16, 16], 3));
        assert_eq!(first(0), 16);
    });
}

#[test]
fn blocks_of_references() {
    without_leaks(|| {
        let block = |shape: &[isize]| {
            let dtype = DType::subarray(DType::object(), shape).unwrap();
            DType::structured([("a", dtype)], false).unwrap()
        };
        let one = Allocated::uninit(&[1], block(&[]), Order::C).unwrap();
        // SAFETY: the array has room for one object, and there is none yet.
        unsafe { one.data.cast::<ObjPtr>().write(new_object(5)) };
        let a = Allocated::zeros(&[1], block(&[2]), Order::C).unwrap();
        assign(&a, &one).unwrap();
        assert_eq!(read(a.data, 8, 2), all([5, 5], 3));
        // What there is no value for is released.
        let b = Allocated::zeros(&[1], block(&[4]), Order::C).unwrap();
        assign(&b, &one).unwrap();
        assert_eq!(read(b.data, 8, 4), all([5, 5, 5, 5], 7));
        assign(&b, &a).unwrap();
        assert_eq!(read(b.data, 8, 4), [(5, 5), (5, 5), (0, 0), (0, 0)]);
        // Rows are repeated.
        let c = Allocated::zeros(&[1], block(&[2, 2]), Order::C).unwrap();
        assign(&c, &a).unwrap();
        assert_eq!(read(c.data, 8, 4), all([5, 5, 5, 5], 9));
    });
}

#[test]
fn flat_copies() {
    without_leaks(|| {
        let a = objects(&[2, 3], 1..7);
        let flat = objects(&[6], 0..6);
        // SAFETY: both arrays are alive.
        unsafe { copy_as_flat(&flat, &a, Order::F).unwrap() };
        assert_eq!(contents(&flat), all([1, 4, 2, 5, 3, 6], 2));
        // Numbers and back, through several blocks.
        let many: Vec<i64> = (100..1100).collect();
        let boxed = objects(&[1000], []);
        // SAFETY: as above.
        unsafe { copy_as_flat(&boxed, &ints(&many), Order::C).unwrap() };
        let mut out = vec![0i64; 1000];
        let numbers = RawArray::contiguous(
            out.as_mut_ptr().cast(),
            &[10, 100],
            DType::of::<i64>(),
            true,
        );
        // SAFETY: as above.
        unsafe { copy_as_flat(&numbers, &boxed, Order::C).unwrap() };
        assert_eq!(out, many);
    });
}
