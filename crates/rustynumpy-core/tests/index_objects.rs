//! Indexing arrays that own something: references to host objects, or strings.
//! This test runs in its own process because it brings a host along that counts
//! references and collects warnings.

use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::error::{Error, ErrorKind, Result};
use rustynumpy_core::flags::{Casting, ClipMode, Order};
use rustynumpy_core::index::{
    Argument, FlatIter, FlatSelection, Index, IndexBuilder, IndexItem, Indexed, Selection,
    Subscript, choose, compress, get, place, put, putmask, repeat, set, set_flat, take,
};
use rustynumpy_core::object::{ObjPtr, ObjectVTable, set_vtable};
use rustynumpy_core::warn::{self, WarningKind};
use rustynumpy_core::{DType, Element, RawArray, vstring};
use std::cell::{Cell, RefCell};

struct Object {
    refs: Cell<isize>,
    value: i64,
}

/// Converting an object with this value fails.
const POISON: i64 = 13;

thread_local! {
    /// Number of objects that have not been freed.
    static ALIVE: Cell<isize> = const { Cell::new(0) };
    static WARNINGS: RefCell<Vec<(WarningKind, String)>> = const { RefCell::new(vec![]) };
    /// Whether warnings are errors.
    static STRICT: Cell<bool> = const { Cell::new(false) };
}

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

fn on_warning(kind: WarningKind, message: &str) -> Result<()> {
    if STRICT.get() {
        return Err(Error::runtime(message.to_string()));
    }
    WARNINGS.with_borrow_mut(|warnings| warnings.push((kind, message.into())));
    Ok(())
}

/// Runs a test and checks that it leaves no objects behind.
fn with_host(test: impl FnOnce()) {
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
    warn::set_hook(on_warning);
    assert_eq!(ALIVE.get(), 0);
    test();
    assert_eq!(ALIVE.get(), 0);
}

/// A one-dimensional array of new objects.
fn objects<const N: usize>(values: [i64; N]) -> Allocated {
    let array = Allocated::uninit(&[N as isize], DType::object(), Order::C).unwrap();
    for (i, value) in values.into_iter().enumerate() {
        // SAFETY: the array is contiguous and has room for all of them.
        unsafe { *array.data.cast::<ObjPtr>().add(i) = new_object(value) };
    }
    array
}

/// The values, and the number of references to the objects.
fn contents(array: &RawArray) -> Vec<(i64, isize)> {
    let object = |ptr: *mut u8| {
        // SAFETY: the array has a reference to the object unless it is null.
        unsafe { (*ptr.cast::<ObjPtr>()).cast::<Object>().as_ref() }
            .map_or((0, 0), |object| (object.value, object.refs.get()))
    };
    FlatIter::new(array).unwrap().map(object).collect()
}

/// A one-dimensional array that only makes sense while the values exist.
fn view<T: Element>(values: &[T]) -> RawArray {
    let data = values.as_ptr().cast_mut().cast();
    RawArray::contiguous(data, &[values.len() as isize], DType::of::<T>(), false)
}

/// The elements of a one-dimensional array from the last to the first.
fn reversed(array: &RawArray) -> RawArray {
    let stride = array.strides[0];
    let data = array.data.wrapping_offset((array.shape[0] - 1) * stride);
    RawArray::new(data, &array.shape, &[-stride], array.dtype.clone(), true)
}

fn read<T: Element>(array: &RawArray) -> Vec<T> {
    // SAFETY: tests ask for the right type.
    let read = |item: *mut u8| unsafe { item.cast::<T>().read_unaligned() };
    FlatIter::new(array).unwrap().map(read).collect()
}

fn index(array: &RawArray, entry: &RawArray) -> Index {
    // SAFETY: valid arrays.
    unsafe { Index::new(&array.shape, [IndexItem::Array(entry.clone())]).unwrap() }
}

fn flat_index(iter: &FlatIter, entry: IndexItem) -> Result<Index> {
    let shape = [iter.size()];
    let mut builder = IndexBuilder::with_target(1, Indexed::FlatIter)?;
    // SAFETY: valid arrays.
    unsafe { builder.push(entry, &shape)? };
    builder.finish(&shape)
}

fn new(result: Subscript) -> Allocated {
    match result {
        Subscript::New(array) => array,
        other => panic!("{other:?}"),
    }
}

type Select<T> = fn(&RawArray, &[T]) -> Result<Allocated>;

/// Functions that return `array[indices]`.
const GATHER: [Select<isize>; 4] = [
    |array, indices| {
        // SAFETY: valid arrays.
        unsafe { get(array, index(array, &view(indices))).map(new) }
    },
    |array, indices| {
        let mut iter = FlatIter::new(array)?;
        let index = flat_index(&iter, IndexItem::Array(view(indices)))?;
        // SAFETY: valid arrays.
        unsafe { iter.get(index).map(new) }
    },
    |array, indices| {
        // SAFETY: valid arrays.
        unsafe { take(array, view(indices), None, None, ClipMode::Raise).map(Option::unwrap) }
    },
    |array, indices| {
        // SAFETY: valid arrays.
        unsafe { take(array, view(indices), Some(0), None, ClipMode::Clip).map(Option::unwrap) }
    },
];

/// Functions that return `array[mask]`.
const FILTER: [Select<bool>; 3] = [
    |array, mask| {
        // SAFETY: valid arrays.
        unsafe { get(array, index(array, &view(mask))).map(new) }
    },
    |array, mask| {
        let mut iter = FlatIter::new(array)?;
        let index = flat_index(&iter, IndexItem::Array(view(mask)))?;
        // SAFETY: valid arrays.
        unsafe { iter.get(index).map(new) }
    },
    |array, mask| {
        // SAFETY: valid arrays.
        unsafe { compress(array, view(mask), Some(0), None).map(Option::unwrap) }
    },
];

type Change = fn(&RawArray, &RawArray) -> Result<()>;

/// Functions that set the elements 1, 2 and 1 of an array to those of another, in
/// this order.
const SCATTER: [(&str, Change); 3] = [
    ("set", |array, new| {
        let positions = [1isize, 2, 1];
        // SAFETY: valid arrays.
        unsafe { set(array, index(array, &view(&positions)), new) }
    }),
    ("put", |array, new| {
        let positions = [1isize, 2, 1];
        // SAFETY: valid arrays.
        unsafe { put(array, view(&positions), new, ClipMode::Raise) }
    }),
    ("flat", |array, new| {
        let positions = [1isize, 2, 1];
        let mut iter = FlatIter::new(array)?;
        let index = flat_index(&iter, IndexItem::Array(view(&positions)))?;
        match iter.select(index, false)? {
            // SAFETY: valid arrays.
            FlatSelection::Several(elements) => unsafe { elements.set(new) },
            _ => panic!(),
        }
    }),
];

/// Functions that set the elements 1 and 3 of an array to those of another.
const SCATTER_MASKED: [(&str, Change); 3] = [
    ("set", |array, new| {
        let mask = [false, true, false, true];
        // SAFETY: valid arrays.
        unsafe { set(array, index(array, &view(&mask)), new) }
    }),
    ("place", |array, new| {
        let mask = [false, true, false, true];
        // SAFETY: valid arrays.
        unsafe { place(array, view(&mask), new) }
    }),
    ("flat", |array, new| {
        let mask = [false, true, false, true];
        let mut iter = FlatIter::new(array)?;
        let index = flat_index(&iter, IndexItem::Array(view(&mask)))?;
        match iter.select(index, false)? {
            // SAFETY: valid arrays.
            FlatSelection::Several(elements) => unsafe { elements.set(new) },
            _ => panic!(),
        }
    }),
];

#[test]
fn copies_have_references_of_their_own() {
    with_host(|| {
        let a = objects([1, 2, 3, 4]);
        for select in GATHER {
            let result = select(&a, &[1, 1, 3]).unwrap();
            assert_eq!(contents(&result), [(2, 3), (2, 3), (4, 2)]);
        }
        for select in FILTER {
            let result = select(&a, &[true, false, false, true]).unwrap();
            assert_eq!(contents(&result), [(1, 2), (4, 2)]);
        }
        // SAFETY: valid arrays.
        unsafe {
            let repeated = repeat(&a, view(&[0isize, 2, 0, 1]), None).unwrap();
            assert_eq!(contents(&repeated), [(2, 3), (2, 3), (4, 2)]);
            drop(repeated);
            let choices = [a.clone(), reversed(&a)];
            let (which, dtype) = ([1isize, 0, 0, 1], DType::object());
            let result = choose(&view(&which), &choices, &dtype, None, ClipMode::Raise);
            let result = result.unwrap().unwrap();
            assert_eq!(contents(&result), [(4, 2), (2, 2), (3, 2), (1, 2)]);
        }
        assert_eq!(contents(&a), [(1, 1), (2, 1), (3, 1), (4, 1)]);
    });
}

#[test]
fn replaced_objects_lose_a_reference() {
    with_host(|| {
        for (name, change) in SCATTER {
            let (a, new) = (objects([1, 2, 3, 4]), objects([5, 6, 7]));
            change(&a, &new).unwrap();
            assert_eq!(contents(&a), [(1, 1), (7, 2), (6, 2), (4, 1)], "{name}");
            assert_eq!(contents(&new), [(5, 1), (6, 2), (7, 2)], "{name}");
        }
        for (name, change) in SCATTER_MASKED {
            let (a, new) = (objects([1, 2, 3, 4]), objects([5, 6]));
            change(&a, &new).unwrap();
            assert_eq!(contents(&a), [(1, 1), (5, 2), (3, 1), (6, 2)], "{name}");
        }
        let (a, new) = (objects([1, 2, 3, 4]), objects([5, 6]));
        // SAFETY: valid arrays.
        unsafe {
            putmask(&a, view(&[true, false, true, true]), &*new).unwrap();
            assert_eq!(contents(&a), [(5, 3), (2, 1), (5, 3), (6, 2)]);
            set_flat(&a, &*new).unwrap();
        }
        assert_eq!(contents(&a), [(5, 3), (6, 3), (5, 3), (6, 3)]);
    });
}

/// Flat iterators overwrite values that they still have to use, the others make a
/// copy. No object may be freed too early.
#[test]
fn objects_move_within_an_array() {
    with_host(|| {
        for (name, change) in SCATTER {
            let a = objects([1, 2, 3, 4]);
            let part = RawArray::new(a.data, &[3], &[8], DType::object(), true);
            change(&a, &part).unwrap();
            let expected = match name {
                "flat" => [(1, 3), (1, 3), (1, 3), (4, 1)],
                _ => [(1, 1), (3, 1), (2, 1), (4, 1)],
            };
            assert_eq!(contents(&a), expected, "{name}");
        }
        let a = objects([1, 2, 3, 4]);
        let positions = [3isize, 2, 1, 0];
        // SAFETY: valid arrays.
        unsafe { take(&a, view(&positions), None, Some(&a), ClipMode::Clip).unwrap() };
        assert_eq!(contents(&a), [(4, 1), (3, 1), (2, 1), (1, 1)]);
    });
}

/// Memory that was never filled holds null pointers, which stand for `None`.
#[test]
fn null_pointers_are_copied_as_they_are() {
    with_host(|| {
        let a = Allocated::uninit(&[4], DType::object(), Order::C).unwrap();
        for select in GATHER {
            let result = select(&a, &[1, 1, 3]).unwrap();
            assert_eq!(contents(&result), [(0, 0); 3]);
        }
        let b = objects([1, 2, 3, 4]);
        for (_, change) in SCATTER_MASKED {
            let none = Allocated::uninit(&[2], DType::object(), Order::C).unwrap();
            change(&b, &none).unwrap();
        }
        assert_eq!(contents(&b), [(1, 1), (0, 0), (3, 1), (0, 0)]);
    });
}

#[test]
fn objects_are_converted() {
    with_host(|| {
        for (name, change) in SCATTER {
            let numbers = Allocated::zeros(&[4], DType::of::<i64>(), Order::C).unwrap();
            change(&numbers, &objects([5, 6, 7])).unwrap();
            assert_eq!(read::<i64>(&numbers), [0, 7, 6, 0], "{name}");
            // Everything is converted before anything is written.
            let error = change(&numbers, &objects([8, 9, POISON])).unwrap_err();
            assert_eq!(error.message(), "unlucky");
            assert_eq!(read::<i64>(&numbers), [0, 7, 6, 0], "{name}");
            let a = objects([1, 2, 3, 4]);
            change(&a, &view(&[5i64, 6, 7])).unwrap();
            assert_eq!(contents(&a), [(1, 1), (7, 1), (6, 1), (4, 1)], "{name}");
        }
    });
}

const LONG: &str = "a string that does not fit into an element";

/// A one-dimensional array of strings.
fn strings(texts: &[&str]) -> Allocated {
    let dtype = DType::vstring(Default::default());
    let array = Allocated::uninit(&[texts.len() as isize], dtype, Order::C).unwrap();
    for (i, text) in texts.iter().enumerate() {
        // SAFETY: the array has as many elements.
        unsafe { vstring::set(array.data.add(i * vstring::ITEMSIZE), Some(text)).unwrap() };
    }
    array
}

fn texts(array: &RawArray) -> Vec<String> {
    // SAFETY: the array holds strings.
    let text = |item: *mut u8| unsafe { vstring::get(item) }.unwrap().to_string();
    FlatIter::new(array).unwrap().map(text).collect()
}

/// Strings are owned by their array, so that a copy must outlive the original.
#[test]
fn strings_are_copied() {
    let a = strings(&["", LONG, "short", LONG]);
    let gathered = GATHER.map(|select| select(&a, &[1, 1, 2]).unwrap());
    let filtered = FILTER.map(|select| select(&a, &[true, false, false, true]).unwrap());
    // SAFETY: valid arrays.
    let repeated = unsafe { repeat(&a, view(&[0isize, 2, 1, 0]), None).unwrap() };
    drop(a);
    for result in gathered.into_iter().chain([repeated]) {
        assert_eq!(texts(&result), [LONG, LONG, "short"]);
    }
    for result in filtered {
        assert_eq!(texts(&result), ["", LONG]);
    }
    for (name, change) in SCATTER {
        let array = strings(&[LONG, LONG, "x", "y"]);
        change(&array, &strings(&["lost", LONG, "short"])).unwrap();
        assert_eq!(texts(&array), [LONG, "short", LONG, "y"], "{name}");
    }
    for (name, change) in SCATTER_MASKED {
        let array = strings(&["x", LONG, "y", "z"]);
        change(&array, &strings(&["short", LONG])).unwrap();
        assert_eq!(texts(&array), ["x", "short", "y", LONG], "{name}");
    }
}

/// Runs something that warns once, and then again with warnings being errors.
fn warns<T>(kind: WarningKind, message: &str, mut f: impl FnMut() -> Result<T>) {
    WARNINGS.take();
    assert!(f().is_ok());
    assert_eq!(WARNINGS.take(), [(kind, message.to_string())]);
    STRICT.set(true);
    let error = f().err().expect("a warning that is an error");
    STRICT.set(false);
    assert_eq!(error.message(), message);
}

#[test]
fn deprecated_uses_give_warnings() {
    with_host(|| {
        let a = view(&[1.5, 2.5, 3.5]);
        let out = Allocated::zeros(&[2], DType::of::<i64>(), Order::C).unwrap();
        warns(
            WarningKind::Deprecation,
            "Implicit casting of output to a different kind is deprecated. In a future version, this will \
             result in an error. (Deprecated NumPy 2.5)",
            // SAFETY: valid arrays.
            || unsafe { take(&a, view(&[2isize, 0]), None, Some(&out), ClipMode::Raise) },
        );
        assert_eq!(read::<i64>(&out), [3, 1]);
        let mut iter = FlatIter::new(&a).unwrap();
        warns(
            WarningKind::Deprecation,
            "Invalid non-array indices for iterator objects are deprecated and will be removed in a future \
             version. (Deprecated NumPy 2.4)",
            || flat_index(&iter, IndexItem::Converted(view(&[1.5]))),
        );
        warns(
            WarningKind::Deprecation,
            "Indexing flat iterators with a 0-dimensional boolean index is deprecated and may be removed in \
             a future version. (Deprecated NumPy 2.4)",
            // SAFETY: valid arrays.
            || unsafe { iter.get(flat_index(&iter, IndexItem::Bool(true))?) },
        );
    });
}

/// An argument that turns itself into an array and notes when it does.
struct Lazy<'a> {
    name: &'static str,
    result: Result<Allocated>,
    log: &'a RefCell<Vec<String>>,
}

impl Argument for Lazy<'_> {
    type Array = Allocated;

    fn into_array(self, dtype: &DType, casting: Casting) -> Result<Allocated> {
        let entry = format!("{}: {dtype} {casting}", self.name);
        self.log.borrow_mut().push(entry);
        self.result
    }
}

#[test]
fn arguments_are_converted_when_their_turn_comes() {
    let log = RefCell::new(vec![]);
    let lazy = |name, len| Lazy {
        name,
        result: Allocated::zeros(&[len], DType::intp(), Order::C),
        log: &log,
    };
    let bad = |name| Lazy {
        name,
        result: Err(Error::new(ErrorKind::Key, "bad")),
        log: &log,
    };
    let numbers = |len| Allocated::zeros(&[len], DType::of::<f32>(), Order::C).unwrap();
    // SAFETY: valid arrays.
    unsafe {
        put(&numbers(1), lazy("ind", 1), lazy("v", 1), ClipMode::Raise).unwrap();
        assert_eq!(log.take(), ["ind: int64 safe", "v: float32 unsafe"]);
        let error = put(&numbers(0), lazy("ind", 1), bad("v"), ClipMode::Raise);
        let message = "cannot replace elements of an empty array";
        assert_eq!(error.unwrap_err().message(), message);
        assert_eq!(log.take(), ["ind: int64 safe"]);
        let error = putmask(&numbers(1), lazy("mask", 2), bad("values"));
        let message = "putmask: mask and data must be the same size";
        assert_eq!(error.unwrap_err().message(), message);
        assert_eq!(log.take(), ["mask: bool unsafe"]);
        let error = place(&numbers(1), lazy("mask", 1), bad("vals")).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Key);
        assert_eq!(log.take(), ["mask: bool unsafe", "vals: float32 safe"]);
        let error = take(&numbers(1), bad("indices"), Some(1), None, ClipMode::Raise);
        assert_eq!(error.unwrap_err().kind(), ErrorKind::Axis);
        assert_eq!(log.take(), [""; 0]);
        let error = repeat(&numbers(2), lazy("repeats", 3), None).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Value);
        assert_eq!(log.take(), ["repeats: int64 safe"]);
        compress(&numbers(1), lazy("condition", 1), None, None).unwrap();
        assert_eq!(log.take(), ["condition: bool safe"]);
        set_flat(&numbers(1), lazy("value", 1)).unwrap();
        assert_eq!(log.take(), ["value: float32 unsafe"]);
    }
}

/// An array of objects takes nested lists apart itself, given a new array of the
/// right shape.
#[test]
fn values_can_be_filled_in_later() {
    with_host(|| {
        let a = objects([1, 2, 3, 4]);
        let index = index(&a, &view(&[3isize, 0]));
        let Selection::Fancy(fancy) = index.select(&a).unwrap() else {
            panic!();
        };
        // SAFETY: valid arrays.
        unsafe {
            fancy
                .set_with(|value| set_flat(value, objects([5, 6])))
                .unwrap();
            // Nothing is left over after an error either.
            let error = fancy.set_with(|value| {
                set_flat(value, objects([7]))?;
                Err(Error::value("unlucky"))
            });
            assert_eq!(error.unwrap_err().message(), "unlucky");
        }
        assert_eq!(contents(&a), [(6, 1), (2, 1), (3, 1), (5, 1)]);
    });
}
