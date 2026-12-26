//! Assignments between views of the same memory, compared with assigning a copy. Runs
//! under Miri.

use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::create::{self, CopytoOpts, copyto_with};
use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::Value;
use rustynumpy_core::{Casting, DType, NdArray, Order, Scalar};

/// Every view of `memory` with these elements, up to four of them.
fn views(memory: &NdArray, dtype: &DType) -> Vec<NdArray> {
    let (bytes, size) = (memory.size() as isize, dtype.itemsize() as isize);
    let mut out = Vec::new();
    for start in [0, 1, 4, 7, 12] {
        for step in [size, -size, 2 * size, -2 * size, size + 1] {
            let first = if step < 0 { start - 3 * step } else { start };
            let last = first + 3 * step;
            if first.max(last) + size > bytes {
                continue;
            }
            // SAFETY: just checked that the elements are inside of the memory, and
            // numbers accept all bytes.
            out.push(unsafe {
                let (storage, data) = (memory.storage().clone(), memory.data_ptr().offset(first));
                let (shape, strides) = (Dims::from_slice(&[4]), Strides::from_slice(&[step]));
                NdArray::from_raw_parts(storage, data, dtype.clone(), shape, strides, true)
            });
        }
    }
    out
}

#[test]
fn overlapping_views() {
    let fresh = || NdArray::from_vec((1..=40u8).collect::<Vec<_>>());
    let types = [DType::I16, DType::I32, DType::U8];
    let opts = CopytoOpts { casting: Casting::Unsafe, ..Default::default() };
    for (to, from) in types.iter().flat_map(|a| types.iter().map(move |b| (a, b))) {
        let count = views(&fresh(), to).len() * views(&fresh(), from).len();
        for i in 0..count {
            if cfg!(miri) && i % 83 != 0 {
                continue;
            }
            let run = |detach: bool| {
                let memory = fresh();
                let (dst, src) = (views(&memory, to), views(&memory, from));
                let (dst, src) = (&dst[i / src.len()], &src[i % src.len()]);
                let src = if detach { src.copy().unwrap() } else { src.clone() };
                // With two strides in the same direction, NumPy gives other results.
                let (a, b) = (dst.strides()[0], src.strides()[0]);
                let promised = a == b || a.signum() != b.signum();
                copyto_with(dst, &src, &opts).unwrap();
                (promised, memory.to_vec::<u8>().unwrap())
            };
            let ((promised, direct), (_, copied)) = (run(false), run(true));
            if promised {
                assert_eq!(direct, copied, "case {i} from {from:?} to {to:?}");
            }
        }
    }
}

/// Which of the values remains if elements of the target share memory: that of the last element in
/// the order of the target's axes. The numbers are those of NumPy.
#[test]
fn targets_that_overlap_themselves() {
    #[rustfmt::skip]
    let cases: [(&[usize], &[isize], &[isize], usize, &[i64]); 3] = [
        (&[3, 3], &[-2, -2], &[0, 1], 4, &[8, -1, 5, -1, 2, -1, 1, -1, 0]),
        (&[2, 3, 4], &[2, -2, -1], &[2, 0, 1], 5, &[20, 14, 23, 17, 22, 16, 21, 15, 9, 3]),
        (&[1, 2, 3, 2], &[1, 2, 1, -4], &[3, 1, 0, 2], 8, &[6, 7, 9, 10, 0, 1, 3, 4, 5]),
    ];
    for (shape, strides, order, first, expected) in cases {
        let own: Vec<_> = order.iter().map(|&i| shape[i as usize] as isize).collect();
        let mut back = vec![0; order.len()];
        order.iter().enumerate().for_each(|(i, &axis)| back[axis as usize] = i as isize);
        let numbers = create::arange(0i64, shape.iter().product::<usize>() as i64, 1).unwrap();
        let values = numbers.reshape(&own[..]).unwrap().transpose(&back[..]).unwrap();
        let memory = create::full(24, -1i64).unwrap().astype(DType::I8).unwrap();
        let target = memory.view_layout(12, shape.into(), strides.into()).unwrap();
        target.assign(&values).unwrap();
        let mut whole = vec![-1; 24];
        whole[first..first + expected.len()].copy_from_slice(expected);
        assert_eq!(memory.astype(DType::I64).unwrap().to_vec::<i64>().unwrap(), whole);
    }
}

#[test]
fn copies_of_all_layouts() {
    let a = NdArray::from_shape_vec([2, 3, 4], (0..24i64).collect()).unwrap();
    let t = a.t();
    for order in [Order::C, Order::F, Order::A, Order::K] {
        let b = t.copy_order(order).unwrap();
        assert_eq!(b.to_vec::<i64>().unwrap(), t.to_vec::<i64>().unwrap());
        assert_eq!(b.tobytes(Order::C).unwrap(), t.tobytes(Order::C).unwrap());
        assert_eq!(b.astype(DType::F32).unwrap().get::<f32>(&[3, 2, 1]).unwrap(), 23.0);
    }
}

/// NumPy stores wrong values here: it takes the subarrays of the result for contiguous.
#[test]
fn subarrays_in_fortran_order() {
    let a = NdArray::from_shape_vec([2, 3], (0..6i32).collect()).unwrap();
    let pairs = DType::subarray(DType::I32, &[2]).unwrap();
    let b = a.astype_with(pairs, &AstypeOpts { order: Order::F, ..Default::default() }).unwrap();
    assert_eq!((b.shape(), b.strides()), (&[2, 3, 2][..], &[4, 8, 24][..]));
    assert_eq!(b.to_vec::<i32>().unwrap(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
}

/// Masks with zeros in runs of all lengths, which are skipped several at a time.
#[test]
fn long_masks() {
    for n in [1, 7, 8, 9, 40] {
        for (gap, start) in [(1, 0), (3, 2), (9, 5), (17, 16), (50, 3)] {
            let chosen = |i: usize| i >= start && (i - start).is_multiple_of(gap);
            // Every byte other than 0 counts as true.
            let bytes =
                NdArray::from_vec((0..n).map(|i| if chosen(i) { 2 } else { 0u8 }).collect());
            let mask = bytes.view_dtype(DType::BOOL).unwrap();
            let target = NdArray::from_vec(vec![-1i32; n]);
            let source = NdArray::from_vec((0..n as i64).collect::<Vec<_>>());
            let opts = CopytoOpts { where_: Some(mask), ..Default::default() };
            copyto_with(&target, &source, &opts).unwrap();
            let expected: Vec<_> = (0..n).map(|i| if chosen(i) { i as i32 } else { -1 }).collect();
            assert_eq!(target.to_vec::<i32>().unwrap(), expected);
        }
    }
}

/// References in elements that are not aligned are neither lost nor freed twice.
#[test]
fn references_in_packed_records() {
    let record = DType::from_list(
        &[FieldSpec::new("a", DType::U8), FieldSpec::new("b", DType::OBJECT).shaped(&[2])],
        false,
    )
    .unwrap();
    assert_eq!(record.itemsize(), 17);
    let a = NdArray::zeros([2, 3], &record).unwrap();
    let list = |i: i64| Scalar::Object(Value::List(vec![Value::Int(i.into())]).into());
    let objects = a.field_view("b").unwrap();
    for i in 0..12 {
        objects.set(&[i / 6, i / 2 % 3, i % 2], NdArray::from_scalar(&list(i as i64))).unwrap();
    }
    let numbers = |a: &NdArray| -> Vec<i64> {
        let b = a.field_view("b").unwrap();
        let number = |i| match b.item_at(&[i as isize]).unwrap() {
            // SAFETY: the default runtime is active.
            Scalar::Object(v) => match unsafe { Value::from_ref(&v) } {
                Value::List(v) => match &v[0] {
                    Value::Int(v) => v.as_i64().unwrap(),
                    other => panic!("{other:?}"),
                },
                Value::None => -1,
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        };
        (0..b.size()).map(number).collect()
    };
    let joined = create::concatenate(&[a.t(), a.t().copy().unwrap()], 1).unwrap();
    assert_eq!(joined.shape(), [3, 4]);
    assert_eq!(numbers(&joined)[..8], [0, 1, 6, 7, 0, 1, 6, 7]);
    let flat = create::concatenate(&[a.clone(), joined], None).unwrap();
    assert_eq!(numbers(&flat)[..12], (0..12).collect::<Vec<_>>());
    let long = create::resize(&a.t(), [7]).unwrap();
    assert_eq!(numbers(&long)[..6], [0, 1, 6, 7, 2, 3]);
    // Shift the elements within the same memory, in both directions.
    let part = |start: isize| {
        let step = flat.strides()[0];
        flat.view_layout(start * step, Dims::from_slice(&[17]), Strides::from_slice(&[step]))
    };
    part(1).unwrap().assign(&part(0).unwrap()).unwrap();
    assert_eq!(numbers(&flat)[..6], [0, 1, 0, 1, 2, 3]);
    part(0).unwrap().assign(&part(1).unwrap()).unwrap();
    assert_eq!(numbers(&flat)[..6], [0, 1, 2, 3, 4, 5]);
    assert_eq!(a.tobytes(Order::K).unwrap().len(), 6 * 17);
    // An error in the middle leaves whole elements behind.
    let target = objects.copy().unwrap();
    let mixed = objects.astype(DType::I64);
    assert!(mixed.is_err());
    let none = Scalar::Object(ObjectRef::NONE);
    target.assign(&NdArray::from_scalar(&none)).unwrap();
    assert!(matches!(target.item_at(&[11]).unwrap(), Scalar::Object(_)));
}

/// The same for strings, short and long ones.
#[test]
fn strings_of_any_length() {
    let text = |i: usize| "x".repeat(20 * i);
    let a = NdArray::zeros(5, DType::vstring(Default::default())).unwrap();
    for i in 0..5 {
        a.set(&[i], NdArray::from_scalar(&Scalar::VString(Some(text(i))))).unwrap();
    }
    let lengths = |a: &NdArray| -> Vec<usize> {
        let length = |i| match a.item_at(&[i]).unwrap() {
            Scalar::VString(Some(v)) => v.len() / 20,
            other => panic!("{other:?}"),
        };
        (0..a.size() as isize).map(length).collect()
    };
    let part = |start: isize| {
        let step = a.strides()[0];
        a.view_layout(start * step, Dims::from_slice(&[4]), Strides::from_slice(&[step])).unwrap()
    };
    part(1).assign(&part(0)).unwrap();
    assert_eq!(lengths(&a), [0, 0, 1, 2, 3]);
    let long = create::resize(&a, 12).unwrap();
    assert_eq!(lengths(&long), [0, 0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 0]);
    let joined = create::concatenate(&[long, a.clone()], None).unwrap();
    let third = 3 * a.strides()[0];
    a.assign(&a.view_layout(third, Dims::new(), Strides::new()).unwrap()).unwrap();
    assert_eq!(lengths(&a), [2; 5]);
    assert_eq!(lengths(&joined)[12..], [0, 0, 1, 2, 3]);
}

/// Lists of blocks and single lists that do not have the same depth.
#[test]
fn lists_of_different_depth() {
    use rustynumpy_core::create::{ArrayOpts, IntoArray, Nested, array_with};
    let deep = || [[1i64, 2], [3, 4]].into_nested();
    let cases = [
        vec![deep(), [1i64, 2].into_nested()],
        vec![[1i64, 2].into_nested(), deep()],
        vec![deep(), 1i64.into_nested()],
        vec![Nested::Tuple(vec![deep()]), deep(), Nested::List(vec![])],
    ];
    let types = [DType::OBJECT, DType::I32, DType::bytes(3), DType::void(2)];
    for (items, ndmax) in cases.iter().flat_map(|c| (0..4).map(move |n| (c, n))) {
        for dtype in &types {
            let opts = ArrayOpts { dtype: Some(dtype.clone()), ndmax, ..Default::default() };
            assert!(array_with(Nested::List(items.clone()), &opts).is_err());
        }
        assert!(create::array(Nested::List(items.clone())).is_err());
    }
}
