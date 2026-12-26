//! What Rust types become as arrays. Runs under Miri.

use rustynumpy_core::create::*;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::Value;
use rustynumpy_core::{DType, ErrorKind, NdArray, Order, Scalar, c64, c128, f16, s};

fn message<T>(result: rustynumpy_core::Result<T>) -> String {
    result.err().expect("an error").message().into_owned()
}

fn text_of(a: &NdArray, i: isize) -> String {
    match a.item_at(&[i]).unwrap() {
        Scalar::Str(v) => v.into_iter().map(|c| char::from_u32(c).unwrap()).collect(),
        other => panic!("{other:?} is not a string"),
    }
}

#[test]
fn dtypes_of_rust_values() {
    let check = |a: rustynumpy_core::Result<NdArray>, dtype: DType, shape: &[usize]| {
        let a = a.unwrap();
        assert_eq!((a.dtype(), a.shape()), (&dtype, shape));
    };
    check(array(1), DType::I32, &[]);
    check(array([1i64, 2]), DType::I64, &[2]);
    check(array(vec![1usize, 2]), DType::I64, &[2]);
    check(array([usize::MAX]), DType::U64, &[1]);
    check(array(&[1u8, 2, 3][..]), DType::U8, &[3]);
    check(array([[f16::from_f32(1.5)]; 2]), DType::F16, &[2, 1]);
    check(array([true]), DType::BOOL, &[1]);
    check(array([c64::new(1.0, 2.0)]), DType::C64, &[1]);
    check(array(vec![vec![1.0; 3]; 2]), DType::F64, &[2, 3]);
    check(array([[[1i8; 4]; 3]; 2]), DType::I8, &[2, 3, 4]);
    check(array(["a", "\u{4e2d}bc"]), DType::str_(3), &[2]);
    check(array(vec!["ab".to_owned()]), DType::str_(2), &[1]);
    check(array([['a', 'b']]), DType::str_(1), &[1, 2]);
    check(array([c"a", c"abcd"]), DType::bytes(4), &[2]);
    check(array(NdArray::from_vec(vec![1u16])), DType::U16, &[1]);
    check(array(Vec::<i16>::new()), DType::I16, &[0]);
    check(array([[0f32; 0]; 2]), DType::F32, &[2, 0]);
    check(array(Vec::<Vec<i32>>::new()), DType::F64, &[0]);
    check(array((1, 2.5)), DType::F64, &[2]);
    check(array([Scalar::I8(1), Scalar::U8(2)]), DType::I16, &[2]);
    let mixed = Nested::List(vec![1i64.into_nested(), 2.5.into_nested()]);
    check(array(mixed), DType::F64, &[2]);
}

#[test]
fn values_arrive_in_order() {
    let a = array([[1, 2, 3], [4, 5, 6]]).unwrap();
    assert_eq!(a.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 5, 6]);
    let opts = ArrayOpts { order: Order::F, dtype: Some(DType::U8), ..Default::default() };
    let f = array_with([[1, 2, 3], [4, 5, 6]], &opts).unwrap();
    assert_eq!(f.strides(), [1, 2]);
    assert_eq!(f.to_vec::<u8>().unwrap(), [1, 2, 3, 4, 5, 6]);
    let again = array(f.tolist().unwrap()).unwrap();
    assert_eq!(again.to_vec::<u8>().unwrap(), [1, 2, 3, 4, 5, 6]);
    let rows = array([f.i(1).unwrap(), f.i(0).unwrap()]).unwrap();
    assert_eq!(rows.to_vec::<u8>().unwrap(), [4, 5, 6, 1, 2, 3]);
    let text = array(["b", "", "abc"]).unwrap();
    assert_eq!(text_of(&text, 2), "abc");
    let c: Vec<c128> = array([c64::new(1.0, 2.0)]).unwrap().to_vec().unwrap();
    assert_eq!(c, [c128::new(1.0, 2.0)]);
}

#[test]
fn errors() {
    let ragged = message(array(vec![vec![1], vec![1, 2]]));
    assert!(ragged.ends_with("The detected shape was (2,) + inhomogeneous part."), "{ragged}");
    let u8s = ArrayOpts { dtype: Some(DType::U8), ..Default::default() };
    assert_eq!(array_with([1, -1], &u8s).unwrap_err().kind(), ErrorKind::Overflow);
    assert_eq!(message(array_with(f64::NAN, &u8s)), "cannot convert float NaN to integer");
    let words = fromiter(["a", "bcd"], DType::str_(3), -1).unwrap();
    assert_eq!(text_of(&words, 1), "bcd");
    assert_eq!(
        message(fromiter([1, 2], DType::I32, 3)),
        "iterator too short: Expected 3 but iterator had only 2 items."
    );
}

#[test]
fn values_can_be_assigned() {
    let a = zeros([2, 3], DType::I16).unwrap();
    a.set_i(0, [1, 2, 3]).unwrap();
    a.set_i(s![.., 1], 7).unwrap();
    a.set(&[1, 2], 9u8).unwrap();
    assert_eq!(a.to_vec::<i16>().unwrap(), [1, 7, 3, 0, 7, 9]);
    a.set_i(.., [[5], [6]]).unwrap();
    assert_eq!(a.to_vec::<i16>().unwrap(), [5, 5, 5, 6, 6, 6]);
    a.fill(-1).unwrap();
    assert_eq!(a.to_vec::<i16>().unwrap(), [-1; 6]);

    assert_eq!(message(a.set(&[0, 0], 1 << 20)), "Python integer 1048576 out of bounds for int16");
    assert_eq!(message(a.fill(70000u32)), "Python integer 70000 out of bounds for int16");
    let e = "int() argument must be a string, a bytes-like object or a real number, not 'list'";
    assert_eq!(message(a.set(&[0, 0], [1])), e);
    assert_eq!(
        message(a.set_i(0, [1, 2])),
        "could not broadcast input array from shape (2,) into shape (3,)"
    );
    // Nothing was written.
    assert_eq!(a.to_vec::<i16>().unwrap(), [-1; 6]);
}

#[test]
fn lists_as_objects() {
    let none = || ObjectRef::NONE.into_nested();
    let list = |v| Nested::List(v);
    let objects = ArrayOpts { dtype: Some(DType::OBJECT), ..Default::default() };
    let make = |v, ndmax| array_with(v, &ArrayOpts { ndmax, ..objects.clone() });
    let value = |a: &NdArray, i: isize| match a.item_at(&[i]).unwrap() {
        // SAFETY: the default runtime is active.
        Scalar::Object(v) => unsafe { Value::from_ref(&v) }.clone(),
        other => panic!("{other:?} is no object"),
    };
    // Lists that are not equally long are elements.
    let a = make(list(vec![list(vec![none()]), list(vec![none(), none()])]), 64).unwrap();
    assert_eq!(a.shape(), [2]);
    assert_eq!(value(&a, 1), Value::List(vec![Value::None, Value::None]));
    // So are those deeper than allowed.
    let pair = Nested::Tuple(vec![none(), list(vec![])]);
    let a = make(list(vec![pair.clone(), pair]), 1).unwrap();
    assert_eq!(value(&a, 0), Value::Tuple(vec![Value::None, Value::List(vec![])]));
    // An array next to lists that are less deep.
    let deep = NdArray::zeros([2, 3], DType::OBJECT).unwrap().into_nested();
    let flat = list(vec![list(vec![none()]), list(vec![none()])]);
    assert_eq!(
        message(make(list(vec![deep, flat]), 64)),
        "could not broadcast input array from shape (2,3) into shape (2,)"
    );
}

#[test]
fn text_and_bool_are_no_raw_bytes() {
    let bytes = ArrayOpts { dtype: Some(DType::void(4)), ..Default::default() };
    let error = "a bytes-like object is required, not";
    assert_eq!(message(array_with(true, &bytes)), format!("{error} 'bool'"));
    assert_eq!(message(array_with(["ab"], &bytes)), format!("{error} 'str'"));
    let a = array_with([c"ab", c"cd"], &bytes).unwrap();
    assert_eq!(a.tobytes(Order::C).unwrap(), b"ab\0\0cd\0\0");
    assert_eq!(message(a.set(&[0], "xy")), format!("{error} 'str'"));
    assert_eq!(a.tobytes(Order::C).unwrap(), b"ab\0\0cd\0\0");
}

#[test]
fn null_characters_at_the_end() {
    let to = |dtype| ArrayOpts { dtype: Some(dtype), ..Default::default() };
    let bools = array_with(["\0", ""], &to(DType::BOOL)).unwrap();
    assert_eq!(bools.to_vec::<bool>().unwrap(), [true, false]);
    assert_eq!(
        message(array_with(["1\0"], &to(DType::I32))),
        r"invalid literal for int() with base 10: '1\x00'"
    );
    let text = array_with(["a\0", "\0"], &to(DType::vstring(Default::default()))).unwrap();
    let Scalar::VString(Some(first)) = text.item_at(&[0]).unwrap() else { panic!("no text") };
    assert_eq!(first, "a\0");
}

/// 1 + 2^-11 + 2^-40 is just above the middle of two numbers, which rounding to `f32` in
/// between does not see.
#[test]
fn half_precision_is_rounded_once() {
    let v = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
    let a = zeros(1, DType::F16).unwrap();
    a.fill(v).unwrap();
    assert_eq!(a.get::<f16>(&[0]).unwrap().to_bits(), 0x3c01);
}

#[test]
fn new_arrays_are_filled_completely() {
    let to = |dtype| ArangeOpts { dtype: Some(dtype), ..Default::default() };
    let types = [
        DType::I8,
        DType::U32,
        DType::I64,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::C64,
        DType::C128,
        DType::I32.newbyteorder("S").unwrap(),
    ];
    for dtype in types {
        for n in 0..5 {
            let a = arange_with(3, 3 + 2 * n, 2, &to(dtype.clone())).unwrap();
            let expected: Vec<_> = (0..n).map(|i| c128::new((3 + 2 * i) as f64, 0.0)).collect();
            assert_eq!(a.to_vec::<c128>().unwrap(), expected, "{dtype:?}");
        }
    }
    assert!(arange_with(0, 3, 1, &to(DType::BOOL)).is_err());
    let ones = ones_order([2, 3], DType::bytes(2), Order::F).unwrap();
    assert_eq!(ones.tobytes(Order::A).unwrap(), b"1\x001\x001\x001\x001\x001\0");
    let like = full_like(&zeros([2, 3, 2], DType::U8).unwrap().t(), 7).unwrap();
    assert_eq!(like.to_vec::<u8>().unwrap(), [7; 12]);
    assert_eq!(like.strides(), [1, 2, 6]);
    let pairs = DType::subarray(DType::I16, &[2]).unwrap();
    let opts = FullOpts { dtype: Some(pairs), ..Default::default() };
    let a = full_with(2, array([1, 2]).unwrap(), &opts).unwrap();
    assert_eq!(a.to_vec::<i16>().unwrap(), [1, 2, 1, 2]);
}

#[test]
fn iterators_longer_than_a_chunk() {
    let n = if cfg!(miri) { 4097 } else { 20_000 };
    let a = fromiter(0..n, DType::F32, -1).unwrap();
    assert_eq!(a.shape(), [n as usize]);
    assert!(a.iter::<f32>().unwrap().eq((0..n).map(|v| v as f32)));
}

/// `np.arange` of fractions stores the first two numbers: here 1/2 and 2, and 7 and 5.
#[test]
fn continued_ranges() {
    let begin = |a: NdArray, first: f64, second: f64| {
        a.view_layout(0, [1usize][..].into(), [0isize][..].into()).unwrap().fill(first).unwrap();
        let itemsize = a.itemsize() as isize;
        let next = a.view_layout(itemsize, [1usize][..].into(), [0isize][..].into()).unwrap();
        next.fill(second).unwrap();
        continue_arange(&a).map(|()| a)
    };
    let a = begin(zeros(3, DType::F32).unwrap(), 0.5, 2.0).unwrap();
    assert_eq!(a.to_vec::<f32>().unwrap(), [0.5, 2.0, 3.5]);
    let a = begin(zeros(4, DType::U8).unwrap(), 7.0, 5.0).unwrap();
    assert_eq!(a.to_vec::<u8>().unwrap(), [7, 5, 3, 1]);
    let a = begin(zeros(2, DType::BOOL).unwrap(), 0.0, 1.0).unwrap();
    assert_eq!(a.to_vec::<bool>().unwrap(), [false, true]);
    assert_eq!(
        message(begin(zeros(3, DType::BOOL).unwrap(), 0.0, 1.0)),
        "arange() is only supported for booleans when the result has at most length 2."
    );
    assert!(continue_arange(&zeros([2, 2], DType::F64).unwrap()).is_err());
    assert!(continue_arange(&zeros(3, DType::I32.newbyteorder("S").unwrap()).unwrap()).is_err());
    assert!(continue_arange(&zeros(3, DType::bytes(2)).unwrap()).is_err());
}
