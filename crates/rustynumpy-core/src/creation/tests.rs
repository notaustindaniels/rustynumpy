//! The expected values are those of NumPy.

use super::*;
use crate::dtype::{ByteOrderChange, TypeNum};
use crate::element::Element;
use crate::format::parse::numpyos::ReadStream;
use crate::math::{Complex, c64, c128, f16};
use crate::object::{ObjPtr, testing};

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => "no error".into(),
        Err(err) => format!("{:?}: {}", err.kind(), err.message()),
    }
}

/// The elements of a new array, whose byte order does not matter.
fn values<T: Element + Copy>(array: &Allocated) -> Vec<T> {
    assert_eq!(array.dtype.num(), DType::of::<T>().num());
    assert!(array.is_c_contiguous());
    // SAFETY: a contiguous array of this type.
    unsafe { std::slice::from_raw_parts(array.data.cast::<T>(), array.size()).to_vec() }
}

#[test]
fn lengths_of_ranges() {
    let length = |quotient| range_length(quotient, false);
    assert_eq!(length(10.0 / 3.0).unwrap(), 4);
    assert_eq!(length(3.0).unwrap(), 3);
    assert_eq!(length(-3.0).unwrap(), 0);
    assert_eq!(length(9223372036854774784.0).unwrap(), 9223372036854774784);
    assert_eq!(length(-9223372036854775808.0).unwrap(), 0);
    for quotient in [9223372036854775808.0, f64::INFINITY, -1e300] {
        assert_eq!(
            message(length(quotient)),
            "Overflow: arange: overflow while computing length"
        );
    }
    assert_eq!(
        message(length(f64::NAN)),
        "Value: arange: cannot compute length"
    );
    // `(1e-323 - 0) / 1e300`
    assert_eq!(range_length(0.0, true).unwrap(), 1);
    assert_eq!(range_length(-0.0, true).unwrap(), 0);

    let length = |re, im| complex_range_length(Complex::new(re, im));
    assert_eq!(length(3.5, 1.5).unwrap(), 2);
    assert_eq!(length(3.5, -1.5).unwrap(), 0);
    assert!(length(f64::NAN, f64::INFINITY).unwrap_err().kind() == crate::ErrorKind::Value);
}

#[test]
fn ranges_of_floats() {
    let range = |dtype: DType| arange(0.0, 1.0, 0.1, &dtype).unwrap();
    assert_eq!(
        values::<f64>(&range(DType::of::<f64>())),
        [
            0.0,
            0.1,
            0.2,
            0.30000000000000004,
            0.4,
            0.5,
            0.6000000000000001,
            0.7000000000000001,
            0.8,
            0.9
        ]
    );
    let singles = [
        0.0, 0.1, 0.2, 0.30000001, 0.4, 0.5, 0.6, 0.7, 0.8, 0.90000004,
    ];
    assert_eq!(values::<f32>(&range(DType::of::<f32>())), singles);
    assert_eq!(
        values::<c64>(&range(DType::of::<c64>())),
        singles.map(|x| c64::new(x, 0.0))
    );
    assert_eq!(
        values::<f16>(&range(DType::of::<f16>())),
        [
            0.0,
            0.0999755859375,
            0.199951171875,
            0.2998046875,
            0.39990234375,
            0.5,
            0.599609375,
            0.69970703125,
            0.7998046875,
            0.89990234375
        ]
        .map(f16::from_f64)
    );
    assert_eq!(
        arange(0.0, -1.0, 0.1, &DType::of::<f64>()).unwrap().size(),
        0
    );
    assert_eq!(
        arange(1e-323, 0.0, -1e300, &DType::of::<f64>())
            .unwrap()
            .size(),
        1
    );
}

#[test]
fn ranges_of_integers() {
    let range = |start, stop, step, dtype: DType| arange(start, stop, step, &dtype).unwrap();
    assert_eq!(
        values::<i32>(&range(1.0, 8.0, 1.5, DType::of::<i32>())),
        [1, 2, 3, 4, 5]
    );
    assert_eq!(
        values::<u8>(&range(5.0, 0.0, -1.0, DType::of::<u8>())),
        [5, 4, 3, 2, 1]
    );
    // Integers wrap around.
    let array = Allocated::uninit(&[5], DType::of::<i8>(), Order::C).unwrap();
    // SAFETY: a new array of five bytes, two of which are initialised.
    unsafe {
        array.data.cast::<i8>().copy_from([100, -96].as_ptr(), 2);
        fill_range(&array).unwrap();
    }
    assert_eq!(values::<i8>(&array), [100, -96, -36, 24, 84]);

    let swapped = |dtype: DType| dtype.new_byteorder(ByteOrderChange::Swap);
    let array = range(0.0, 6.0, 2.0, swapped(DType::of::<i16>()));
    assert_eq!(values::<i16>(&array), [0, 2, 4].map(i16::swap_bytes));
    let array = range(0.0, 6.0, 1.5, swapped(DType::of::<f32>()));
    let expected = [0.0f32, 1.5, 3.0, 4.5].map(|x| x.to_bits().swap_bytes());
    let found = values::<f32>(&array);
    assert!(found.iter().map(|x| x.to_bits()).eq(expected));
}

#[test]
fn types_without_ranges() {
    let bools = |stop| arange(0.0, stop, 1.0, &DType::boolean());
    assert_eq!(values::<bool>(&bools(2.0).unwrap()), [false, true]);
    assert_eq!(
        message(bools(3.0)),
        "Type: arange() is only supported for booleans when the result has at most length 2."
    );
    assert_eq!(
        message(arange(0.0, 3.0, 1.0, &DType::bytes(3))),
        "Value: no fill-function for data-type."
    );
    assert!(has_range(TypeNum::Bool) && has_range(TypeNum::Object));
    assert!(has_range(TypeNum::Timedelta) && !has_range(TypeNum::Unicode));
    assert!(!has_range(TypeNum::Void) && !has_range(TypeNum::VString));
}

#[test]
fn ranges_of_objects() {
    use testing::Value::{Float, Int};
    let _host = testing::install();
    let array = Allocated::zeros(&[10], DType::builtin(TypeNum::Object), Order::C).unwrap();
    // SAFETY: the elements of a new array, which are valid references.
    let objects = unsafe {
        let data = array.data.cast::<ObjPtr>();
        testing::release(data.add(1).replace(testing::new(Float(0.1))));
        fill_range(&array).unwrap();
        std::slice::from_raw_parts(data, 10)
    };
    let sums = [
        0.1,
        0.2,
        0.30000000000000004,
        0.4,
        0.5,
        0.6,
        0.7,
        0.7999999999999999,
        0.8999999999999999,
    ];
    // SAFETY: as above.
    let found: Vec<_> = objects
        .iter()
        .map(|&object| unsafe { testing::value(object) })
        .collect();
    assert_eq!(found[0], Int(0));
    assert_eq!(found[1..], sums.map(Float));
}

#[test]
fn buffer_shape_is_checked_before_multiplying_dimensions() {
    let rank = crate::MAXDIMS;
    let count = |n, axes| buffer_count_with_axes(16, 8, n, 0, axes);
    assert_eq!(count(2, rank - 1).unwrap(), 2);
    assert_eq!(
        message(count(3, rank)),
        "Value: buffer is smaller than requested size"
    );
    for n in [-1, 0, 1 << 61] {
        assert_eq!(
            message(count(n, rank)),
            "Value: number of dimensions must be within [0, 64]"
        );
    }
    assert!(count(1 << 61, rank - 1).is_err());
}

#[test]
fn parts_of_buffers() {
    let count = |itemsize, count, offset| buffer_count(16, itemsize, count, offset);
    assert_eq!(count(8, -1, 0).unwrap(), 2);
    assert_eq!(count(3, 5, 0).unwrap(), 5);
    assert_eq!(count(8, -1, 16).unwrap(), 0);
    assert_eq!(count(0, 1 << 62, 0).unwrap(), 1 << 62);
    for offset in [-1, 17] {
        assert_eq!(
            message(count(8, -1, offset)),
            "Value: offset must be non-negative and no greater than buffer length (16)"
        );
    }
    assert_eq!(
        message(count(0, -1, 0)),
        "Value: cannot determine count if itemsize is 0"
    );
    assert_eq!(
        message(count(8, -1, 1)),
        "Value: buffer size must be a multiple of element size"
    );
    for (itemsize, n, offset) in [(3, 6, 0), (8, 1, 16), (16, (1 << 60) + 2, 0)] {
        assert_eq!(
            message(count(itemsize, n, offset)),
            "Value: buffer is smaller than requested size"
        );
    }
    for (itemsize, n) in [(8, 1 << 62), (16, (1 << 60) + 1)] {
        assert_eq!(
            message(count(itemsize, n, 0)),
            "Value: array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
             possible size."
        );
    }

    assert!(check_buffer_dtype(&DType::bytes(1)).is_ok());
    assert_eq!(
        message(check_buffer_dtype(&DType::object())),
        "Value: cannot create an OBJECT array from memory buffer"
    );
    assert_eq!(
        message(check_buffer_dtype(&DType::bytes(0))),
        "Value: itemsize cannot be zero in type"
    );
}

#[test]
fn growing_arrays() {
    let mut array = Growing::new(&DType::of::<i32>(), 0).unwrap();
    let mut rooms = vec![];
    for i in 0..60 {
        // SAFETY: room for an integer.
        unsafe { array.next_item().unwrap().cast::<i32>().write(i) };
        if rooms.last() != Some(&array.shape[0]) {
            rooms.push(array.shape[0]);
        }
    }
    assert_eq!(rooms, [4, 8, 14, 23, 36, 56, 86]);
    assert_eq!((array.len(), array.is_empty()), (60, false));
    let array = array.finish(None).unwrap();
    assert_eq!(values::<i32>(&array), (0..60).collect::<Vec<_>>());

    let pairs = DType::subarray(DType::of::<i16>(), &[2]).unwrap();
    let mut array = Growing::new(&pairs, 1).unwrap();
    for i in 0..3 {
        // SAFETY: room for two integers.
        unsafe { array.next_item().unwrap().cast::<[i16; 2]>().write([i, -i]) };
    }
    assert_eq!(array.dtype(), &DType::of::<i16>());
    let array = array.finish(Some(3)).unwrap();
    assert_eq!(array.shape[..], [3, 2]);
    assert_eq!(values::<i16>(&array), [0, 0, 1, -1, 2, -2]);

    let mut array = Growing::new(&DType::of::<i32>(), 12).unwrap();
    array.next_item().unwrap();
    assert_eq!(
        message(array.finish(Some(12))),
        "Value: iterator too short: Expected 12 but iterator had only 1 items."
    );
    assert_eq!(
        message(Growing::new(&DType::bytes(0), 1)),
        "Value: Must specify length when using variable-size data-type."
    );
    assert!(Growing::new(&DType::of::<i32>(), usize::MAX).is_err());
}

#[test]
fn numbers_in_text() {
    let read = |text: &str, dtype: DType, count, separator: &str| {
        from_text(text.as_bytes(), &dtype, count, separator.as_bytes())
    };
    let (array, found) = read("1, 2 ,3", DType::of::<i32>(), None, ",").unwrap();
    assert_eq!((values::<i32>(&array), found), (vec![1, 2, 3], 3));
    let (array, _) = read("", DType::of::<i32>(), None, ",").unwrap();
    assert_eq!((&array.shape[..], &array.strides[..]), (&[0][..], &[4][..]));
    let (array, found) = read("1.5 2", DType::of::<f64>(), Some(4), " ").unwrap();
    assert_eq!(
        (values::<f64>(&array), found),
        (vec![1.5, 2.0, 0.0, 0.0], 2)
    );
    let (array, _) = read("1+2j 3", DType::of::<c128>(), None, " ").unwrap();
    assert_eq!(
        values::<c128>(&array),
        [c128::new(1.0, 2.0), c128::new(3.0, 0.0)]
    );
    for (text, dtype, count, expected) in [
        (
            "1 x",
            DType::of::<i32>(),
            None,
            "string or file could not be read to its end due to unmatched data",
        ),
        (
            "x",
            DType::of::<i32>(),
            Some(1 << 62),
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
             possible size.",
        ),
        (
            "1",
            DType::object(),
            None,
            "Cannot create an object array from a string",
        ),
        ("1", DType::bytes(0), None, "zero-valued itemsize"),
        (
            "1",
            DType::bytes(3),
            None,
            "don't know how to read character strings with that array type",
        ),
    ] {
        assert_eq!(
            message(read(text, dtype, count, " ")),
            format!("Value: {expected}")
        );
    }

    let read = |text: &str, dtype: DType, count| {
        from_text_stream(&mut ReadStream::new(text.as_bytes()), &dtype, count, b" ")
    };
    let array = read("1 2 3", DType::of::<i64>(), Some(2)).unwrap();
    assert_eq!(values::<i64>(&array), [1, 2]);
    let array = read("1 2 3", DType::of::<i64>(), Some(5)).unwrap();
    assert_eq!(values::<i64>(&array), [1, 2, 3]);
    assert_eq!(
        message(read("1", DType::builtin(TypeNum::Timedelta), None)),
        "Value: Unable to read character files of that array type"
    );
    assert_eq!(
        message(read("1", DType::object(), None)),
        "Value: Cannot read into object array"
    );
    assert_eq!(read("1", DType::bytes(0), Some(3)).unwrap().shape[..], [3]);
}
