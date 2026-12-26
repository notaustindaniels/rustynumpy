//! What the golden tests cannot see: memory that is shared, released or foreign.

use smallvec::SmallVec;

use super::overlap::{Overlap, Term, disjoint, solve_diophantine, solve_may_share_memory};
use super::stride_tricks::as_strided;
use super::*;
use crate::dtype::Field;
use crate::object::value::Value;

fn object(text: &str) -> ObjectRef {
    ObjectRef::from(Value::Str(text.into()))
}

fn text(o: &ObjectRef) -> String {
    match unsafe { Value::from_ref(o) } {
        Value::Str(s) => s.clone(),
        other => format!("{other:?}"),
    }
}

/// A place for one object in an array of objects.
fn place(a: &NdArray, i: usize) -> *mut u8 {
    a.data_ptr().wrapping_offset(a.strides()[0] * i as isize)
}

fn objects(n: usize) -> NdArray {
    let a = NdArray::zeros(n, DType::OBJECT).unwrap();
    for i in 0..n {
        unsafe { ObjectRef::store(object(&format!("object {i}")), place(&a, i)) };
    }
    a
}

fn texts(a: &NdArray) -> Vec<String> {
    (0..a.shape()[0]).map(|i| text(&unsafe { ObjectRef::load(place(a, i)) })).collect()
}

fn structure(fields: &[(&str, DType, usize)], itemsize: usize) -> DType {
    let field = |(name, dtype, offset): &(&str, DType, usize)| Field {
        name: name.to_string(),
        title: None,
        dtype: dtype.clone(),
        offset: *offset,
    };
    unsafe { DType::struct_unchecked(fields.iter().map(field).collect(), itemsize, 1, false) }
}

#[test]
fn resizing_moves_references() {
    let mut a = objects(5);
    let shared = a.clone();
    let part = a.view_layout(8, Dims::from_slice(&[2]), Strides::from_slice(&[16])).unwrap();
    assert!(a.resize_in_place(3, true).is_err());
    // The others keep the old block with all of its objects.
    a.resize_in_place(3, false).unwrap();
    assert_eq!(texts(&a), ["object 0", "object 1", "object 2"]);
    assert_eq!(texts(&shared), texts(&objects(5)));
    drop(shared);
    assert_eq!(texts(&part), ["object 1", "object 3"]);
    drop(part);
    a.resize_in_place(0, true).unwrap();
    assert_eq!(a.size(), 0);
    a.resize_in_place((), true).unwrap_or_else(|e| assert_eq!(e.kind(), ErrorKind::NotImplemented));
}

#[test]
fn resizing_numbers() {
    let mut a = NdArray::from_vec(vec![1i32, 2, 3, 4]);
    a.resize_in_place([3, 2], true).unwrap();
    assert_eq!(a.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 0, 0]);
    assert!(a.flags().contains(ArrayFlags::OWNDATA));
    a.resize_in_place(1, true).unwrap();
    assert_eq!(a.to_vec::<i32>().unwrap(), [1]);
    a.set_writeable(false).unwrap();
    a.resize_in_place(2, true).unwrap();
    // The new block knows that its owner is read-only.
    assert!(a.view().set_writeable(true).is_err());
}

#[test]
fn fields_of_references() {
    let dtype = structure(
        &[
            ("number", DType::I32, 0),
            ("pair", DType::subarray(DType::OBJECT, &[2]).unwrap(), 4),
            ("flag", DType::U8, 20),
        ],
        24,
    );
    let a = NdArray::zeros(3, &dtype).unwrap();
    let pair = a.field_view("pair").unwrap();
    assert_eq!((pair.shape(), pair.strides()), (&[3, 2][..], &[24isize, 8][..]));
    for i in 0..3isize {
        let at = pair.data_ptr().wrapping_offset(24 * i + 8);
        unsafe { ObjectRef::store(object(&format!("second of {i}")), at) };
    }
    let numbers = a.field_view("number").unwrap();
    numbers.fill(7i32).unwrap();
    a.field_view("flag").unwrap().fill(255u8).unwrap();
    let dims = Dims::from_slice;
    let steps = Strides::from_slice;
    let second = pair.view_layout(8, dims(&[3]), steps(&[24])).unwrap();
    assert_eq!(texts(&second), ["second of 0", "second of 1", "second of 2"]);

    // Views of numbers must not reach the objects, and the other way round.
    assert!(numbers.view_layout(4, dims(&[1]), steps(&[4])).is_err());
    assert!(numbers.view_layout(0, dims(&[2]), steps(&[4])).is_err());
    assert!(numbers.view_layout(0, dims(&[4]), steps(&[12])).is_err());
    assert!(numbers.view_layout(20, dims(&[2]), steps(&[24])).is_ok());
    assert!(as_strided(&second, [2, 3], &[-8, 24]).is_ok());
    assert!(as_strided(&second, 2, &[8]).is_err());
    assert!(as_strided(&second, 2, &[4]).is_err());
    // All of them, in a different order.
    assert_eq!(as_strided(&numbers, [3, 1], &[24, 5]).unwrap().to_vec::<i32>().unwrap(), [7; 3]);
    let flags = a.field_view("flag").unwrap();
    assert!(flags.view_layout(0, dims(&[4]), steps(&[1])).is_ok());
    assert!(flags.view_layout(0, dims(&[2, 4]), steps(&[24, 1])).is_ok());
    assert!(flags.view_layout(0, dims(&[8]), steps(&[1])).is_ok()); // up to the next pair
    assert!(flags.view_layout(0, dims(&[9]), steps(&[1])).is_err());

    // The whole again, from its parts.
    assert!(a.view_dtype(DType::void(24)).is_err());
    assert!(a.getfield(DType::OBJECT, 4).is_err()); // the field is a pair
    assert!(a.getfield(DType::U8, 20).is_ok());
}

#[test]
fn references_of_others() {
    let owner = objects(4);
    let (data, keep) = (owner.data_ptr(), Box::new(()));
    let dtype = structure(&[("n", DType::I64, 0), ("o", DType::OBJECT, 8)], 16);
    // Reads the first and third object as numbers, which is fine here.
    let storage = unsafe { crate::storage::Storage::foreign(data, 32, true, keep) };
    let storage = storage.with_references(&dtype);
    let a = unsafe {
        let (shape, strides) = (Dims::from_slice(&[2]), Strides::from_slice(&[16]));
        NdArray::from_raw_parts(storage, data, dtype, shape, strides, true)
    };
    let n = a.field_view("n").unwrap();
    assert!(as_strided(&n, 2, &[16]).is_ok());
    assert!(as_strided(&n, 2, &[8]).is_err());
    assert_eq!(texts(&a.field_view("o").unwrap()), ["object 1", "object 3"]);
    drop((a, n));
    assert_eq!(texts(&owner), texts(&objects(4)));
}

#[test]
fn swapping_every_number() {
    let dtypes = [
        DType::BOOL,
        DType::I8,
        DType::I16,
        DType::U32,
        DType::I64,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::LONGDOUBLE,
        DType::C64,
        DType::C128,
        DType::CLONGDOUBLE,
        DType::DATETIME,
        DType::str_(3),
        DType::bytes(3),
        DType::void(5),
    ];
    for dtype in dtypes {
        let size = 6 * dtype.itemsize();
        let bytes = NdArray::from_vec((0..size as u8).collect::<Vec<_>>());
        let a = bytes.view_dtype(dtype.clone()).unwrap();
        a.byteswap(true).unwrap();
        let once = bytes.to_vec::<u8>().unwrap();
        assert_eq!(a.byteswap(false).unwrap().view_dtype(DType::U8).unwrap().size(), size);
        assert_eq!(bytes.to_vec::<u8>().unwrap(), once);
        a.byteswap(true).unwrap();
        assert_eq!(bytes.to_vec::<u8>().unwrap(), (0..size as u8).collect::<Vec<_>>());
    }
}

#[test]
fn warnings_come_once_per_handle() {
    let a = NdArray::from_vec(vec![1i64, 2]);
    let b = NdArray::zeros([3, 1], DType::I8).unwrap();
    let r = broadcast_arrays(&[&a, &b]).unwrap().remove(0);
    let later = r.view();
    assert!(r.flags().contains(ArrayFlags::WARN_ON_WRITE));
    r.require_writeable("it").unwrap();
    assert!(!r.flags().contains(ArrayFlags::WARN_ON_WRITE));
    assert!(later.flags().contains(ArrayFlags::WARN_ON_WRITE));
    assert!(!a.flags().contains(ArrayFlags::WARN_ON_WRITE));
}

#[test]
fn disjoint_runs() {
    let x = [0u8; 64];
    let p = |i: usize| x.as_ptr().wrapping_add(i);
    assert!(disjoint(p(0), 8, p(32), 8, 4, 8));
    assert!(!disjoint(p(0), 8, p(31), 8, 4, 8));
    assert!(disjoint(p(56), -8, p(0), 8, 4, 8));
    assert!(!disjoint(p(56), -8, p(0), 8, 5, 8));
    assert!(disjoint(p(8), 8, p(8), 8, 5, 8), "the same items");
    assert!(!disjoint(p(8), 8, p(8), 16, 3, 8));
    assert!(disjoint(p(0), 8, p(4), 8, 0, 8), "no items");
    // Interleaved, which is not looked at more closely.
    assert!(!disjoint(p(0), 16, p(8), 16, 4, 8));
}

/// All solutions by trial, for small problems.
fn solvable(terms: &[Term], b: i64) -> bool {
    match terms.split_first() {
        None => b == 0,
        Some((t, rest)) => (0..=t.ub).any(|x| solvable(rest, b - t.a * x)),
    }
}

#[test]
fn diophantine_equations_by_trial() {
    let mut state = 1u64;
    let mut next = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % n) as i64
    };
    let rounds = if cfg!(miri) { 60 } else { 5000 };
    for _ in 0..rounds {
        let terms: SmallVec<[Term; 4]> =
            (0..next(5)).map(|_| Term { a: 1 + next(12), ub: next(5) }).collect();
        let b = next(60);
        let mut x = vec![0; terms.len()];
        let found = solve_diophantine(&terms, b, -1, false, &mut x);
        assert_eq!(found == Overlap::Yes, solvable(&terms, b), "{b}");
        if found == Overlap::Yes {
            assert_eq!(terms.iter().zip(&x).map(|(t, x)| t.a * x).sum::<i64>(), b);
            assert!(terms.iter().zip(&x).all(|(t, &x)| (0..=t.ub).contains(&x)));
        }
    }
}

#[test]
fn separate_blocks_never_overlap() {
    let (a, b) = (NdArray::from_vec(vec![1u8, 2]), NdArray::from_vec(vec![1u8, 2]));
    assert_eq!(solve_may_share_memory(&a, &b, -1), Overlap::No);
    assert_eq!(solve_may_share_memory(&a, &a.view(), 0), Overlap::TooHard, "bounds only");
    assert_eq!(solve_may_share_memory(&a, &a.view(), -1), Overlap::Yes);
}

/// For the elements at each of `starts`, which byte of a reference lies at each byte of
/// the memory.
fn reference_bytes(dtype: &DType, starts: &[isize], len: usize) -> Vec<Vec<Option<u8>>> {
    let mut references = References::new();
    push_references(dtype, 0, &mut references);
    let element = |start: isize| {
        let mut bytes = vec![None; len];
        for r in &references {
            for k in 0..r.size {
                bytes[start as usize + r.at + k] = Some(k as u8);
            }
        }
        bytes
    };
    starts.iter().map(|&s| element(s)).collect()
}

/// The bytes of an element that belong to a field, or to an item without fields.
fn used_bytes(dtype: &DType) -> Vec<bool> {
    let mut used = vec![dtype.fields().is_none(); dtype.itemsize()];
    if let Some((base, _)) = dtype.subarray_parts() {
        return used_bytes(base).into_iter().cycle().take(dtype.itemsize()).collect();
    }
    for f in dtype.fields().unwrap_or(&[]) {
        for (at, field) in used_bytes(&f.dtype).into_iter().enumerate() {
            used[f.offset + at] |= field;
        }
    }
    used
}

#[test]
fn views_of_references_by_trial() {
    let pair = |base: DType, n| DType::subarray(base, &[n]).unwrap();
    let inner = structure(&[("o", DType::OBJECT, 0), ("n", DType::I16, 8)], 10);
    let items = [
        DType::OBJECT,
        structure(&[("a", DType::U8, 0), ("o", DType::OBJECT, 1)], 9),
        structure(&[("o", pair(DType::OBJECT, 2), 4), ("a", DType::I32, 0)], 20),
        structure(&[("x", pair(inner.clone(), 2), 0), ("o", DType::OBJECT, 24)], 32),
    ];
    let views = [
        DType::U8,
        DType::I16,
        DType::OBJECT,
        inner,
        structure(&[("n", DType::I32, 0), ("o", DType::OBJECT, 4)], 12),
        structure(&[("o", DType::OBJECT, 0), ("p", DType::OBJECT, 8)], 16),
        items[1].clone(),
        items[2].clone(),
        structure(&[("a", DType::U8, 0)], 9),
        structure(&[("a", DType::I32, 0), ("b", DType::U8, 19)], 20),
        structure(&[("x", pair(structure(&[("n", DType::I16, 8)], 10), 2), 0)], 32),
        structure(&[("o", DType::OBJECT, 0)], 16),
    ];
    let mut state = 7u64;
    let mut next = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    let (mut good, mut bad) = (0, 0);
    for _ in 0..if cfg!(miri) { 200 } else { 60_000 } {
        let item = &items[next(items.len())];
        let count = 1 + next(6);
        let a = NdArray::zeros(count, item).unwrap();
        let dtype = &views[next(views.len())];
        let (size, len) = (dtype.itemsize() as isize, count * item.itemsize());
        let shape: Dims = (0..next(3)).map(|_| 1 + next(4)).collect();
        let unit = [1, 2, 4, 8, item.itemsize() as isize][next(5)];
        let strides: Strides = shape.iter().map(|_| (next(9) as isize - 3) * unit).collect();
        let start = next(len) as isize;
        let mut starts = vec![start];
        for (&n, &s) in shape.iter().zip(&strides) {
            starts = starts.iter().flat_map(|&o| (0..n as isize).map(move |i| o + i * s)).collect();
        }
        if starts.iter().any(|&s| s < 0 || (s + size) as usize > len) {
            continue;
        }
        let every: Vec<isize> = (0..count).map(|i| (i * item.itemsize()) as isize).collect();
        let have = reference_bytes(item, &every, len);
        let have = |at: usize| have.iter().find_map(|bytes| bytes[at]);
        let want = reference_bytes(dtype, &starts, len);
        let used = used_bytes(dtype);
        let sound = starts.iter().zip(&want).all(|(&s, want)| {
            (0..size as usize).all(|k| !used[k] || have(s as usize + k) == want[s as usize + k])
        });
        let data = a.data_ptr().wrapping_offset(start);
        assert_eq!(references_fit(&a, data, dtype, &shape, &strides), sound, "{item:?} {dtype:?}");
        if sound { good += 1 } else { bad += 1 }
    }
    assert!(good > 1 && bad > 1, "{good} {bad}");
}
