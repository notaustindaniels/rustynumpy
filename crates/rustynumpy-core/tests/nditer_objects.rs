//! Buffers of the iterator hold references while they are in use. This test runs
//! in its own process because it brings a host along that counts them.

use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::flags::{Casting, Order};
use rustynumpy_core::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use rustynumpy_core::object::{ObjPtr, ObjectVTable, set_vtable};
use rustynumpy_core::{DType, RawArray, TypeNum};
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

fn new_object(value: i64) -> ObjPtr {
    ALIVE.set(ALIVE.get() + 1);
    Box::into_raw(Box::new(Object {
        refs: Cell::new(1),
        value,
    }))
    .cast()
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

unsafe fn getitem(dtype: &DType, ptr: *const u8) -> Result<ObjPtr> {
    assert_eq!(dtype.typestr(), "<i8");
    // SAFETY: the element is an int64.
    Ok(new_object(unsafe { ptr.cast::<i64>().read_unaligned() }))
}

unsafe fn setitem(dtype: &DType, object: ObjPtr, ptr: *mut u8) -> Result<()> {
    assert_eq!(dtype.typestr(), "<i8");
    // SAFETY: as above, and the object is alive.
    let value = unsafe { (*object.cast::<Object>()).value };
    if value == POISON {
        return Err(Error::value("unlucky"));
    }
    // SAFETY: as above.
    unsafe { ptr.cast::<i64>().write_unaligned(value) };
    Ok(())
}

fn install() {
    let vtable = ObjectVTable {
        incref,
        decref,
        release: decref,
        none: || new_object(0),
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
}

/// An array with new objects. Without enough values the rest are null pointers.
fn objects(shape: &[isize], values: impl IntoIterator<Item = i64>) -> Allocated {
    let array = Allocated::uninit(shape, DType::object(), Order::C).unwrap();
    for (i, value) in values.into_iter().enumerate() {
        assert!(i < array.size());
        // SAFETY: the array is contiguous and has at least `i + 1` elements.
        unsafe { *array.raw().data.cast::<ObjPtr>().add(i) = new_object(value) };
    }
    array
}

/// The values, and the number of references to the objects.
fn contents(array: &RawArray) -> Vec<(i64, isize)> {
    let object = |i| {
        // SAFETY: the arrays in this test are contiguous.
        let object = unsafe { *array.data.cast::<ObjPtr>().add(i) };
        // SAFETY: the array has a reference to it.
        unsafe { object.cast::<Object>().as_ref() }.map_or((0, 0), |o| (o.value, o.refs.get()))
    };
    (0..array.size()).map(object).collect()
}

fn operand(array: &RawArray, flags: OpFlags, dtype: DType) -> IterOperand {
    IterOperand {
        array: Some(array.clone()),
        flags,
        dtype: Some(dtype),
    }
}

/// A buffered iterator that never has more than four elements in a buffer.
fn iter(ops: &[IterOperand], flags: IterFlags) -> NdIter {
    let flags = flags | IterFlags::BUFFERED | IterFlags::REFS_OK;
    let options = IterOptions {
        buffer_size: 4,
        ..IterOptions::default()
    };
    // SAFETY: the tests keep their arrays alive.
    unsafe { NdIter::new(ops, flags, Order::C, Casting::Unsafe, options).unwrap() }
}

/// Runs a test and checks that nothing is left over.
fn without_leaks(test: impl FnOnce()) {
    install();
    assert_eq!(ALIVE.get(), 0);
    test();
    assert_eq!(ALIVE.get(), 0);
}

/// Replaces the object at `ptr` by a new one.
fn store(ptr: *mut u8, value: i64) {
    // SAFETY: the operands with objects are iterated as such.
    unsafe {
        let old = ptr.cast::<ObjPtr>().replace(new_object(value));
        if !old.is_null() {
            decref(old);
        }
    }
}

#[test]
fn reading_and_writing_buffers() {
    without_leaks(|| {
        let a = objects(&[3, 4], 0..12);
        // Walked in this order, elements must be buffered for a long inner loop.
        let transposed = a.reversed();
        let o = DType::object();
        let mut it = iter(
            &[operand(
                &transposed,
                OpFlags::READWRITE | OpFlags::CONTIG,
                o,
            )],
            IterFlags::NONE,
        );
        assert!(it.needs_host() && it.iteration_needs_api());
        let mut seen = Vec::new();
        loop {
            let ptr = it.data_ptrs()[0];
            // SAFETY: the buffer has a reference.
            let value = unsafe { (*(*ptr.cast::<ObjPtr>()).cast::<Object>()).value };
            seen.push(value);
            store(ptr, value + 100);
            if !it.iternext().unwrap() {
                break;
            }
        }
        it.close().unwrap();
        assert_eq!(seen, [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
        let expected: Vec<(i64, isize)> = (100..112).map(|value| (value, 1)).collect();
        assert_eq!(contents(&a), expected);
    });
}

#[test]
fn casts() {
    without_leaks(|| {
        let a = objects(&[10], 0..10);
        let out = objects(&[10], []);
        let numbers = Allocated::zeros(&[10], DType::of::<i64>(), Order::C).unwrap();
        let (o, i8) = (DType::object(), DType::of::<i64>());
        // From objects to numbers, which become objects again.
        let ops = [
            operand(&a, OpFlags::READONLY, i8.clone()),
            operand(&out, OpFlags::WRITEONLY, i8.clone()),
        ];
        let mut it = iter(&ops, IterFlags::NONE);
        loop {
            let ptrs = it.data_ptrs();
            // SAFETY: both operands are iterated as int64.
            unsafe { *ptrs[1].cast::<i64>() = *ptrs[0].cast::<i64>() + 5 };
            if !it.iternext().unwrap() {
                break;
            }
        }
        it.close().unwrap();
        let expected: Vec<(i64, isize)> = (5..15).map(|value| (value, 1)).collect();
        assert_eq!(contents(&out), expected);
        // From numbers to objects, which become numbers again.
        let mut it = iter(&[operand(&numbers, OpFlags::READWRITE, o)], IterFlags::NONE);
        for i in 0.. {
            store(it.data_ptrs()[0], i);
            if !it.iternext().unwrap() {
                break;
            }
        }
        it.close().unwrap();
        // SAFETY: there are ten elements.
        let numbers = unsafe { std::slice::from_raw_parts(numbers.raw().data.cast::<i64>(), 10) };
        assert_eq!(numbers, (0..10).collect::<Vec<i64>>());
    });
}

#[test]
fn stopping_early() {
    without_leaks(|| {
        let a = objects(&[10], 0..10);
        let numbers = Allocated::zeros(&[10], DType::of::<i64>(), Order::C).unwrap();
        let o = DType::object();
        let ops = [
            operand(&a, OpFlags::READWRITE | OpFlags::CONTIG, o.clone()),
            operand(&numbers, OpFlags::READWRITE, o),
        ];
        let flags = IterFlags::EXTERNAL_LOOP | IterFlags::RANGED;
        let mut it = iter(&ops, flags);
        assert!(it.iternext().unwrap());
        store(it.data_ptrs()[1], 7);
        let copy = it.try_clone().unwrap();
        drop(it);
        copy.close().unwrap();
        let mut it = iter(&ops, flags);
        it.reset_to_iter_index_range(3, 9).unwrap();
        assert!(it.iternext().unwrap());
        it.reset().unwrap();
        store(it.data_ptrs()[1], POISON);
        // Fails to convert the element back into a number.
        assert_eq!(it.iternext().unwrap_err().message(), "unlucky");
        drop(it);
        let mut it = iter(&ops, flags);
        assert!(it.iternext().unwrap());
        store(it.data_ptrs()[1], POISON);
        assert_eq!(it.reset().unwrap_err().message(), "unlucky");
        assert_eq!(it.close().unwrap_err().message(), "unlucky");
        let expected: Vec<(i64, isize)> = (0..10).map(|value| (value, 1)).collect();
        assert_eq!(contents(&a), expected);
    });
}

#[test]
fn failing_reads() {
    without_leaks(|| {
        let a = objects(&[12], 5..17);
        let b = objects(&[12], 0..12);
        let ops = [
            operand(&b, OpFlags::READONLY | OpFlags::CONTIG, DType::object()),
            operand(&a, OpFlags::READONLY, DType::of::<i64>()),
        ];
        let mut it = iter(&ops, IterFlags::EXTERNAL_LOOP);
        assert!(it.iternext().unwrap());
        assert_eq!(it.iternext().unwrap_err().message(), "unlucky");
        drop(it);
        let options = IterOptions::default();
        let flags = IterFlags::BUFFERED | IterFlags::REFS_OK;
        // SAFETY: the arrays are alive.
        let new = unsafe { NdIter::new(&ops, flags, Order::C, Casting::Unsafe, options) };
        assert_eq!(new.map(drop).unwrap_err().message(), "unlucky");
    });
}

#[test]
fn masked_writes() {
    without_leaks(|| {
        let a = objects(&[6], 0..6);
        let mask = Allocated::zeros(&[6], DType::boolean(), Order::C).unwrap();
        for i in [1, 3, 4] {
            // SAFETY: the mask has six elements.
            unsafe { *mask.raw().data.add(i) = 1 };
        }
        // Only the last of the three elements is written.
        let ops = [
            operand(
                &every_second(&mask),
                OpFlags::READONLY | OpFlags::ARRAYMASK,
                DType::boolean(),
            ),
            operand(
                &every_second(&a),
                OpFlags::WRITEONLY | OpFlags::CONTIG | OpFlags::WRITEMASKED,
                DType::object(),
            ),
        ];
        let mut it = iter(&ops, IterFlags::NONE);
        loop {
            store(it.data_ptrs()[1], 50);
            if !it.iternext().unwrap() {
                break;
            }
        }
        it.close().unwrap();
        let expected = [(0, 1), (1, 1), (2, 1), (3, 1), (50, 1), (5, 1)];
        assert_eq!(contents(&a), expected);
    });
}

fn every_second(array: &RawArray) -> RawArray {
    let stride = 2 * array.strides[0];
    RawArray::new(
        array.data,
        &[array.shape[0] / 2],
        &[stride],
        array.dtype.clone(),
        true,
    )
}

/// The dtype for strings of objects depends on their values.
#[test]
fn dtypes_from_objects() {
    without_leaks(|| {
        // One character per digit.
        let discover = |object: ObjPtr, class| {
            assert_eq!(class, TypeNum::String);
            // SAFETY: the array holds a reference.
            let value = unsafe { (*object.cast::<Object>()).value };
            Ok(DType::bytes(value.to_string().len()))
        };
        for (values, expected) in [(&[5, 1234, 12][..], "|S4"), (&[], "|S1")] {
            let a = objects(&[values.len() as isize], values.iter().copied());
            let ops = [operand(&a, OpFlags::READONLY, DType::parse("S").unwrap())];
            let flags = IterFlags::BUFFERED
                | IterFlags::DELAY_BUFALLOC
                | IterFlags::REFS_OK
                | IterFlags::ZEROSIZE_OK;
            let options = IterOptions {
                discover_dtype: Some(&discover),
                ..IterOptions::default()
            };
            // SAFETY: the array is alive.
            let it = unsafe { NdIter::new(&ops, flags, Order::C, Casting::Unsafe, options) };
            assert_eq!(it.unwrap().dtypes()[0].typestr(), expected);
        }
    });
}
