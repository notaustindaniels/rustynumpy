//! Port of `numpy/_core/tests/test_arrayprint.py`.
//!
//! Tests of features that only exist in Python are left out.  The ones that print many
//! combinations of dtypes and options are covered by the data files in `reference`.

use rnp_format::arrayprint::*;
use rnp_format::scalar::LegacyMode;
use rnp_math::{Complex, f16};

fn default() -> PrintOptions {
    PrintOptions::default()
}

fn array<'a, T: PrintableElement>(elements: &'a [T], shape: &[usize]) -> SliceArray<'a, T> {
    SliceArray::new(elements, shape).expect("matching shape")
}

fn repr<T: PrintableElement>(elements: &[T], options: &PrintOptions) -> String {
    array_repr(&SliceArray::from(elements), options).unwrap()
}

fn str<T: PrintableElement>(elements: &[T], options: &PrintOptions) -> String {
    array_str(&SliceArray::from(elements), options).unwrap()
}

/// `np.array2string` with the default arguments.
fn to_string(array: &impl PrintableArray, options: &PrintOptions) -> String {
    array2string(array, " ", "", "", options).unwrap()
}

fn half(numbers: &[f64]) -> Vec<f16> {
    numbers.iter().map(|&x| f16::from_f64(x)).collect()
}

/// A Python object with the given `repr`.
struct Object(&'static str);

impl PrintableElement for Object {
    fn dtype(_: &[Object]) -> DType {
        DType::Object
    }

    fn to_element(&self) -> Element<'_> {
        Element::Object {
            repr: self.0.into(),
            str: self.0.into(),
            is_list: self.0.starts_with('['),
        }
    }
}

const NAT: i64 = i64::MIN;

/// A datetime with the resolution of a second, given with its text.
struct Datetime(i64, &'static str);

impl PrintableElement for Datetime {
    fn dtype(_: &[Datetime]) -> DType {
        DType::Datetime {
            unit: TimeUnit::Second,
            count: 1,
            swapped: false,
        }
    }

    fn to_element(&self) -> Element<'_> {
        Element::Datetime {
            value: self.0,
            iso: self.1.into(),
        }
    }
}

struct Timedelta(i64);

impl PrintableElement for Timedelta {
    fn dtype(_: &[Timedelta]) -> DType {
        DType::Timedelta {
            unit: TimeUnit::Second,
            count: 1,
            swapped: false,
        }
    }

    fn to_element(&self) -> Element<'_> {
        Element::Timedelta(self.0)
    }
}

/// A structured array whose elements are produced by a function of the index and the
/// field number.
struct Records<F> {
    shape: Vec<usize>,
    dtype: DType,
    element: F,
}

impl<F: Fn(&[usize], usize) -> Element<'static>> Records<F> {
    fn new<const N: usize>(shape: &[usize], fields: [(&str, DType); N], element: F) -> Self {
        let dtype = DType::Struct(StructType::packed(fields));
        Records {
            shape: shape.to_vec(),
            dtype,
            element,
        }
    }
}

impl<F: Fn(&[usize], usize) -> Element<'static>> PrintableArray for Records<F> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn element(&self, index: &[usize], fields: &[usize]) -> Element<'_> {
        (self.element)(index, fields[0])
    }
}

fn subarray(base: Number, shape: &[usize]) -> DType {
    DType::Subarray {
        base: Box::new(base.into()),
        shape: shape.to_vec(),
    }
}

#[test]
fn nan_inf() {
    assert_eq!(
        repr(&[f64::NAN, f64::INFINITY], &default()),
        "array([nan, inf])"
    );
}

#[test]
fn subclass() {
    let repr = |array: &dyn PrintableArray| array_repr_as(array, "sub", &default()).unwrap();
    assert_eq!(repr(&array(&[1i64, 2], &[2])), "sub([1, 2])");
    assert_eq!(
        repr(&array(&[1i64, 2, 3, 4], &[2, 2])),
        "sub([[1, 2],\n     [3, 4]])"
    );
    let records = Records::new(&[2, 2], [("a", Number::Int32.into())], |_, _| {
        Element::Int(1)
    });
    assert_eq!(
        repr(&records),
        "sub([[(1,), (1,)],\n     [(1,), (1,)]], dtype=[('a', '<i4')])"
    );
}

#[test]
fn containing_list() {
    // Printing square brackets directly would be ambiguous.
    assert_eq!(
        repr(&[Object("[1, 2]"), Object("[3]")], &default()),
        "array([list([1, 2]), list([3])], dtype=object)"
    );
}

#[test]
fn fieldless_structured() {
    let records = Records::new(&[4], [], |_, _| unreachable!());
    assert_eq!(
        array_repr(&records, &default()).unwrap(),
        "array([(), (), (), ()], dtype=[])"
    );
}

#[test]
fn complex_str() {
    let values = [
        (0.0, "0.", "+0."),
        (1.0, "1.", "+1."),
        (-1.0, "-1.", "-1."),
        (f64::INFINITY, "inf", "+inf"),
        (f64::NEG_INFINITY, "-inf", "-inf"),
        (f64::NAN, "nan", "+nan"),
    ];
    for (re, real, _) in values {
        for (im, _, imaginary) in values {
            let wanted = format!("[{real}{imaginary}j]");
            assert_eq!(str(&[Complex::new(re, im)], &default()), wanted);
            assert_eq!(
                str(&[Complex::new(re as f32, im as f32)], &default()),
                wanted
            );
        }
    }
}

#[test]
fn basic() {
    let a = [0i64, 1, 2];
    assert_eq!(str(&a, &default()), "[0 1 2]");
    let narrow = PrintOptions {
        linewidth: 4,
        ..default()
    };
    assert_eq!(str(&a, &narrow), "[0\n 1\n 2]");
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..narrow
    };
    assert_eq!(str(&a, &legacy), "[0 1\n 2]");
}

#[test]
fn format_function() {
    let formatter = |f: fn(&Element<'_>) -> Option<String>| PrintOptions {
        formatter: Some(Formatter::new(f)),
        ..default()
    };
    let circles = formatter(|x| match x {
        Element::Int(0) => Some(".".to_owned()),
        Element::Int(1) => Some("o".to_owned()),
        _ => Some("O".to_owned()),
    });
    assert_eq!(str(&[0i64, 1, 2], &circles), "[. o O]");
    let hex = formatter(|x| match x {
        Element::Int(x) => Some(format!("{x:#x}")),
        _ => None,
    });
    assert_eq!(str(&[0i64, 1, 2], &hex), "[0x0 0x1 0x2]");
    assert_eq!(str(&[0.0, 1.0, 2.0], &hex), "[0. 1. 2.]");
    let fixed = formatter(|x| match x {
        Element::Float64(x) => Some(format!("{x:.2}")),
        _ => None,
    });
    assert_eq!(str(&[0.0, 1.0, 2.0], &fixed), "[0.00 1.00 2.00]");
    // The repr of arrays without dimensions uses the function, but not the str.
    let test = formatter(|_| Some("test".to_owned()));
    assert_eq!(
        array_repr(&array(&[1i64], &[]), &test).unwrap(),
        "array(test)"
    );
    assert_eq!(array_str(&array(&[1i64], &[]), &test).unwrap(), "1");
    // An empty text has no lines to align.
    let error = array_str(&array(&[1i64], &[1]), &formatter(|_| Some(String::new())));
    assert_eq!(
        error.unwrap_err().to_string(),
        "max() iterable argument is empty"
    );
}

#[test]
fn structure_format_mixed() {
    let fields = [
        (
            "name",
            DType::Str {
                len: 16,
                swapped: false,
            },
        ),
        ("grades", subarray(Number::Float64, &[2])),
    ];
    let x = Records::new(&[2], fields, |index, field| match field {
        0 => Element::Str(["Sarah", "John"][index[0]].chars().map(u32::from).collect()),
        _ => Element::Float64([[8.0, 7.0], [6.0, 7.0]][index[0]][index[1]]),
    });
    assert_eq!(
        to_string(&x, &default()),
        "[('Sarah', [8., 7.]) ('John', [6., 7.])]"
    );

    // gh-5692
    let datetime = DType::Datetime {
        unit: TimeUnit::Second,
        count: 1,
        swapped: false,
    };
    let x = Records::new(&[10], [("A", datetime)], |index, _| {
        let value = if index[0] < 5 { 0 } else { NAT };
        Element::Datetime {
            value,
            iso: "1970-01-01T00:00:00".into(),
        }
    });
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..default()
    };
    assert_eq!(
        to_string(&x, &legacy),
        "[('1970-01-01T00:00:00',) ('1970-01-01T00:00:00',) ('1970-01-01T00:00:00',)\n \
          ('1970-01-01T00:00:00',) ('1970-01-01T00:00:00',) ('NaT',) ('NaT',)\n \
          ('NaT',) ('NaT',) ('NaT',)]"
    );
    assert_eq!(
        to_string(&x, &default()),
        "[('1970-01-01T00:00:00',) ('1970-01-01T00:00:00',)\n \
          ('1970-01-01T00:00:00',) ('1970-01-01T00:00:00',)\n \
          ('1970-01-01T00:00:00',) (                'NaT',)\n \
          (                'NaT',) (                'NaT',)\n \
          (                'NaT',) (                'NaT',)]"
    );

    let timedelta = DType::Timedelta {
        unit: TimeUnit::Second,
        count: 1,
        swapped: false,
    };
    let x = Records::new(&[10], [("A", timedelta)], |index, _| {
        Element::Timedelta(if index[0] < 5 { 123456 } else { NAT })
    });
    assert_eq!(
        to_string(&x, &default()),
        "[(123456,) (123456,) (123456,) (123456,) (123456,) ( 'NaT',) ( 'NaT',)\n \
          ( 'NaT',) ( 'NaT',) ( 'NaT',)]"
    );
}

#[test]
fn structure_format_int() {
    // gh-8160
    let x = Records::new(&[2], [("B", subarray(Number::Int32, &[2]))], |index, _| {
        Element::Int([[1, -1], [123, 1]][index[0]][index[1]])
    });
    assert_eq!(to_string(&x, &default()), "[([  1,  -1],) ([123,   1],)]");
    let x = Records::new(
        &[2],
        [("B", subarray(Number::Int32, &[2, 2]))],
        |index, _| {
            Element::Int([[[0, 1], [2, 3]], [[12, 0], [0, 0]]][index[0]][index[1]][index[2]])
        },
    );
    assert_eq!(
        to_string(&x, &default()),
        "[([[ 0,  1], [ 2,  3]],) ([[12,  0], [ 0,  0]],)]"
    );
}

#[test]
fn structure_format_float() {
    // gh-8172
    let fields = ["f0", "f1", "f2"].map(|name| (name, Number::Float64.into()));
    let x = Records::new(&[], fields, |_, field| {
        Element::Float64([1.0, 2.1234567890123456789, 3.0][field])
    });
    assert_eq!(to_string(&x, &default()), "(1., 2.12345679, 3.)");
    // Structured scalars print floats like floating point scalars.
    assert_eq!(
        array_str(&x, &default()).unwrap(),
        "(1.0, 2.1234567890123457, 3.0)"
    );
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_25,
        ..default()
    };
    assert_eq!(array_str(&x, &legacy).unwrap(), "(1., 2.12345679, 3.)");
}

#[test]
fn summarize_1d() {
    let a: Vec<i64> = (0..1001).collect();
    assert_eq!(str(&a, &default()), "[   0    1    2 ...  998  999 1000]");
    let legacy = PrintOptions {
        legacy: LegacyMode::V2_1,
        ..default()
    };
    assert_eq!(
        repr(&a, &legacy),
        "array([   0,    1,    2, ...,  998,  999, 1000])"
    );
    assert_eq!(
        repr(&a, &default()),
        "array([   0,    1,    2, ...,  998,  999, 1000], shape=(1001,))"
    );
    let edge = PrintOptions {
        edgeitems: 1,
        threshold: 0,
        ..default()
    };
    assert_eq!(str(&[0i64; 3], &edge), "[0 ... 0]");
}

#[test]
fn summarize_2d() {
    let a: Vec<i16> = (0..1002).collect();
    let a = array(&a, &[2, 501]);
    assert_eq!(
        a.to_string(),
        "[[   0    1    2 ...  498  499  500]\n [ 501  502  503 ...  999 1000 1001]]"
    );
    assert_eq!(
        format!("{a:?}"),
        "array([[   0,    1,    2, ...,  498,  499,  500],\n       \
                [ 501,  502,  503, ...,  999, 1000, 1001]],\n      \
               shape=(2, 501), dtype=int16)"
    );
}

#[test]
fn summarize_structure() {
    let int64 = |swapped| DType::Number {
        number: Number::Int64,
        swapped,
    };
    let field = DType::Subarray {
        base: Box::new(int64(false)),
        shape: vec![1001],
    };
    let x = Records::new(&[2, 1], [("i", field)], |index, _| {
        Element::Int((index[0] * 1001 + index[2]) as i64)
    });
    assert_eq!(
        array_str(&x, &default()).unwrap(),
        "[[([   0,    1,    2, ...,  998,  999, 1000],)]\n \
          [([1001, 1002, 1003, ..., 1999, 2000, 2001],)]]"
    );
    let field = DType::Subarray {
        base: Box::new(int64(true)),
        shape: vec![2, 1001],
    };
    let x = Records::new(&[1], [("i", field)], |_, _| Element::Int(1));
    assert_eq!(
        array_repr(&x, &default()).unwrap(),
        "array([([[1, 1, 1, ..., 1, 1, 1], [1, 1, 1, ..., 1, 1, 1]],)],\n      \
               dtype=[('i', '>i8', (2, 1001))])"
    );
    let fields = [
        ("i1", int64(false)),
        ("i10", subarray(Number::Int64, &[10])),
    ];
    let x = Records::new(&[2, 1], fields, |index, field| {
        Element::Int((index[0] * 11 + if field == 0 { 0 } else { 1 + index[2] }) as i64)
    });
    let edge = PrintOptions {
        threshold: 1,
        edgeitems: 1,
        ..default()
    };
    assert_eq!(
        to_string(&x, &edge),
        "[[( 0, [ 1, ..., 10])]\n [(11, [12, ..., 21])]]"
    );
}

#[test]
fn linewidth() {
    let a = [1i64; 6];
    let make_str = |shape: &[usize], linewidth, legacy| {
        let options = PrintOptions {
            linewidth,
            legacy,
            ..default()
        };
        array2string(&array(&a, shape), "", "", "", &options).unwrap()
    };
    let (v1_13, off) = (LegacyMode::V1_13, LegacyMode::Off);
    assert_eq!(make_str(&[6], 8, v1_13), "[111111]");
    assert_eq!(make_str(&[6], 7, v1_13), "[111111]");
    assert_eq!(make_str(&[6], 5, v1_13), "[1111\n 11]");
    assert_eq!(make_str(&[6], 8, off), "[111111]");
    assert_eq!(make_str(&[6], 7, off), "[11111\n 1]");
    assert_eq!(make_str(&[6], 5, off), "[111\n 111]");
    let shape = [1, 1, 6];
    assert_eq!(make_str(&shape, 12, v1_13), "[[[111111]]]");
    assert_eq!(make_str(&shape, 9, v1_13), "[[[111111]]]");
    assert_eq!(make_str(&shape, 8, v1_13), "[[[11111\n   1]]]");
    assert_eq!(make_str(&shape, 12, off), "[[[111111]]]");
    assert_eq!(make_str(&shape, 9, off), "[[[111\n   111]]]");
    assert_eq!(make_str(&shape, 8, off), "[[[11\n   11\n   11]]]");
}

#[test]
fn wide_element() {
    let options = PrintOptions {
        linewidth: 5,
        ..default()
    };
    assert_eq!(str(&["xxxxx"], &options), "['xxxxx']");
    let options = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..options
    };
    assert_eq!(str(&["xxxxx"], &options), "[ 'xxxxx']");
}

#[test]
fn multiline_repr() {
    let none = || Object("None");
    let multi = || Object("Line 1\nLine 2");
    let a = [none(), multi(), multi(), none()];
    let a = array(&a, &[2, 2]);
    assert_eq!(
        a.to_string(),
        "[[None Line 1\n       Line 2]\n [Line 1\n  Line 2 None]]"
    );
    assert_eq!(
        to_string(
            &a,
            &PrintOptions {
                linewidth: 5,
                ..default()
            }
        ),
        "[[None\n  Line 1\n  Line 2]\n [Line 1\n  Line 2\n  None]]"
    );
    assert_eq!(
        format!("{a:?}"),
        "array([[None, Line 1\n              Line 2],\n       \
                [Line 1\n        Line 2, None]], dtype=object)"
    );

    let long = || Object("Line 1\nLooooooooooongestLine2\nLongerLine 3");
    let a = [none(), long(), long(), none()];
    let a = array(&a, &[2, 2]);
    assert_eq!(
        format!("{a:?}"),
        "array([[None, Line 1\n              LooooooooooongestLine2\n              \
         LongerLine 3          ],\n       \
         [Line 1\n        LooooooooooongestLine2\n        \
         LongerLine 3          , None]], dtype=object)"
    );
    assert_eq!(
        array_repr(
            &a,
            &PrintOptions {
                linewidth: 20,
                ..default()
            }
        )
        .unwrap(),
        "array([[None,\n        Line 1\n        LooooooooooongestLine2\n        \
         LongerLine 3          ],\n       \
         [Line 1\n        LooooooooooongestLine2\n        LongerLine 3          ,\n        \
         None]],\n      dtype=object)"
    );
}

#[test]
fn any_text() {
    for (text, repr) in [
        ("x", "'x'"),
        ("it's", "\"it's\""),
        ("\n", r"'\n'"),
        ("日本", "'日本'"),
    ] {
        // The newline is where it is expected.
        let options = PrintOptions {
            linewidth: 2 * repr.chars().count() + 3,
            ..default()
        };
        assert_eq!(
            str(&[text; 3], &options),
            format!("[{repr} {repr}\n {repr}]")
        );
    }
}

#[test]
fn with_sign() {
    let check = |a: &[i64], shape: &[usize], wanted: [&str; 3]| {
        for (sign, wanted) in ["+", "-", " "].into_iter().zip(wanted) {
            let options = PrintOptions {
                sign: sign.parse().unwrap(),
                ..default()
            };
            assert_eq!(array_str(&array(a, shape), &options).unwrap(), wanted);
        }
    };
    check(
        &[-2, 0, 3],
        &[3],
        ["[-2 +0 +3]", "[-2  0  3]", "[-2  0  3]"],
    );
    check(&[2, 0, 3], &[3], ["[+2 +0 +3]", "[2 0 3]", "[ 2  0  3]"]);
    check(&[-2, -1, -3], &[3], ["[-2 -1 -3]"; 3]);
    check(
        &[10, -1, 1, 1, 10, 10, 10, 10],
        &[2, 4],
        [
            "[[+10  -1  +1  +1]\n [+10 +10 +10 +10]]",
            "[[10 -1  1  1]\n [10 10 10 10]]",
            "[[10 -1  1  1]\n [10 10 10 10]]",
        ],
    );
    check(
        &[10, 0, 1, 1, 10, 10, 10, 10],
        &[2, 4],
        [
            "[[+10  +0  +1  +1]\n [+10 +10 +10 +10]]",
            "[[10  0  1  1]\n [10 10 10 10]]",
            "[[ 10   0   1   1]\n [ 10  10  10  10]]",
        ],
    );
    check(
        &[-10, -1, -1, -1, -10, -10, -10, -10],
        &[2, 4],
        ["[[-10  -1  -1  -1]\n [-10 -10 -10 -10]]"; 3],
    );
}

#[test]
fn precision() {
    let x = [1.5, 0.0, 1.234567890];
    assert_eq!(
        repr(&x, &default()),
        "array([1.5       , 0.        , 1.23456789])"
    );
    let options = PrintOptions {
        precision: 4,
        ..default()
    };
    assert_eq!(repr(&x, &options), "array([1.5   , 0.    , 1.2346])");
    let options = PrintOptions {
        precision: 0,
        ..default()
    };
    for (x, wanted) in [
        (&[0.0][..], "0."),
        (&[0.3], "0."),
        (&[-0.3], "-0."),
        (&[0.7], "1."),
        (&[1.5], "2."),
        (&[-1.5], "-2."),
        (&[-15.34], "-15."),
        (&[100.0], "100."),
        (&[0.2, -1.0, 122.51], "  0.,  -1., 123."),
    ] {
        assert_eq!(repr(x, &options), format!("array([{wanted}])"));
    }
    assert_eq!(
        repr(&[Complex::new(0.3, -0.7)], &options),
        "array([0.-1.j])"
    );
}

#[test]
fn zero_dimensional_arrays() {
    fn zero_d<T: PrintableElement>(element: &T) -> SliceArray<'_, T> {
        array(std::slice::from_ref(element), &[])
    }
    assert_eq!(zero_d(&"café").to_string(), "café");
    assert_eq!(
        format!("{:?}", zero_d(&"café")),
        "array('café', dtype='<U4')"
    );
    assert_eq!(format!("{:?}", zero_d(&1.0)), "array(1.)");
    assert_eq!(format!("{:?}", zero_d(&-10.0)), "array(-10.)");
    assert_eq!(format!("{:?}", zero_d(&true)), "array(True)");
    assert_eq!(format!("{:?}", zero_d(&false)), "array(False)");
    let time = Datetime(0, "1970-01-01T00:00:00");
    assert_eq!(zero_d(&time).to_string(), "1970-01-01T00:00:00");
    assert_eq!(
        format!("{:?}", zero_d(&time)),
        "array('1970-01-01T00:00:00', dtype='datetime64[s]')"
    );
    assert_eq!(zero_d(&Timedelta(10)).to_string(), "10 seconds");
    assert_eq!(
        format!("{:?}", zero_d(&Timedelta(10))),
        "array(10, dtype='timedelta64[s]')"
    );
    assert_eq!(zero_d(&Timedelta(NAT)).to_string(), "NaT");
    assert_eq!(
        format!("{:?}", zero_d(&Timedelta(NAT))),
        "array('NaT', dtype='timedelta64[s]')"
    );

    // NumPy 1.13 printed the corresponding Python object.
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..default()
    };
    assert_eq!(array_repr(&zero_d(&1.0), &legacy).unwrap(), "array(1.0)");
    assert_eq!(
        array_str(&zero_d(&1.123456789123456789), &legacy).unwrap(),
        "1.1234567891234568"
    );
    assert_eq!(
        array_repr(&zero_d(&time), &legacy).unwrap(),
        "array(datetime.datetime(1970, 1, 1, 0, 0), dtype='datetime64[s]')"
    );
    assert_eq!(
        array_repr(&zero_d(&Timedelta(-5)), &legacy).unwrap(),
        "array(datetime.timedelta(days=-1, seconds=86395), dtype='timedelta64[s]')"
    );
}

#[test]
fn float_spacing() {
    let check = |x: &[f64], wanted: &str| assert_eq!(repr(x, &default()), wanted);
    check(&[1.0, 2.0, 3.0], "array([1., 2., 3.])");
    check(&[1.0, 2.0, -10.0], "array([  1.,   2., -10.])");
    check(&[100.0, 2.0, -1.0], "array([100.,   2.,  -1.])");
    check(&[-100.0, 2.0, 1.0], "array([-100.,    2.,    1.])");
    check(&[f64::NAN, f64::INFINITY], "array([nan, inf])");
    check(&[f64::NAN, f64::NEG_INFINITY], "array([ nan, -inf])");
    let options = PrintOptions {
        precision: 2,
        ..default()
    };
    let check = |x: &[f64], wanted: &str| assert_eq!(repr(x, &options), wanted);
    check(
        &[f64::INFINITY, 100000.0, 1.1234],
        "array([     inf, 1.00e+05, 1.12e+00])",
    );
    check(
        &[f64::INFINITY, 100000.0, -1.1234],
        "array([      inf,  1.00e+05, -1.12e+00])",
    );
    check(
        &[f64::INFINITY, 1.1234, -1e120],
        "array([       inf,  1.12e+000, -1.00e+120])",
    );
}

#[test]
fn bool_spacing() {
    assert_eq!(repr(&[true, true], &default()), "array([ True,  True])");
    assert_eq!(repr(&[true, false], &default()), "array([ True, False])");
    assert_eq!(repr(&[true], &default()), "array([ True])");
}

#[test]
fn sign_spacing() {
    let a = [0.0, 1.0, 2.0, 3.0];
    let b = [1.234e9];
    let c = [
        Complex::new(1.0, 1.0),
        Complex::new(1.123456789, 1.123456789),
    ];
    let zero_d = |options| array_repr(&array(&[1.0], &[]), options).unwrap();

    let options = default();
    assert_eq!(repr(&a, &options), "array([0., 1., 2., 3.])");
    assert_eq!(repr(&b, &options), "array([1.234e+09])");
    assert_eq!(repr(&[0.0], &options), "array([0.])");
    assert_eq!(
        repr(&c, &options),
        "array([1.        +1.j        , 1.12345679+1.12345679j])"
    );
    assert_eq!(repr(&[0.0, -0.0], &options), "array([ 0., -0.])");

    let options = PrintOptions {
        sign: Sign::Space,
        ..default()
    };
    assert_eq!(repr(&a, &options), "array([ 0.,  1.,  2.,  3.])");
    assert_eq!(zero_d(&options), "array( 1.)");
    assert_eq!(repr(&b, &options), "array([ 1.234e+09])");
    assert_eq!(
        repr(&c, &options),
        "array([ 1.        +1.j        ,  1.12345679+1.12345679j])"
    );
    assert_eq!(repr(&[0.0, -0.0], &options), "array([ 0., -0.])");

    let options = PrintOptions {
        sign: Sign::Plus,
        ..default()
    };
    assert_eq!(repr(&a, &options), "array([+0., +1., +2., +3.])");
    assert_eq!(zero_d(&options), "array(+1.)");
    assert_eq!(repr(&b, &options), "array([+1.234e+09])");
    assert_eq!(
        repr(&c, &options),
        "array([+1.        +1.j        , +1.12345679+1.12345679j])"
    );

    let options = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..default()
    };
    assert_eq!(repr(&a, &options), "array([ 0.,  1.,  2.,  3.])");
    assert_eq!(repr(&b, &options), "array([  1.23400000e+09])");
    assert_eq!(repr(&[-1.234e9], &options), "array([ -1.23400000e+09])");
    assert_eq!(zero_d(&options), "array(1.0)");
    assert_eq!(repr(&[0.0], &options), "array([ 0.])");
    assert_eq!(
        repr(&c, &options),
        "array([ 1.00000000+1.j        ,  1.12345679+1.12345679j])"
    );
    // gh-10383
    assert_eq!(str(&[-1.0, 10.0], &options), "[ -1.  10.]");
}

#[test]
fn sign_spacing_structured() {
    let fields = ["f0", "f1"].map(|name| (name, Number::Float32.into()));
    let a = Records::new(&[2], fields.clone(), |_, _| Element::Float32(1.0));
    assert_eq!(
        array_repr(&a, &default()).unwrap(),
        "array([(1., 1.), (1., 1.)], dtype=[('f0', '<f4'), ('f1', '<f4')])"
    );
    let a = Records::new(&[], fields, |_, _| Element::Float32(1.0));
    assert_eq!(
        struct_scalar_repr(&a, &default()).unwrap(),
        "np.void((1.0, 1.0), dtype=[('f0', '<f4'), ('f1', '<f4')])"
    );
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_25,
        ..default()
    };
    assert_eq!(struct_scalar_repr(&a, &legacy).unwrap(), "(1., 1.)");
}

#[test]
fn floatmode() {
    let x = half(&[
        0.6104, 0.922, 0.457, 0.0906, 0.3733, 0.007244, 0.5933, 0.947, 0.2383, 0.4226,
    ]);
    let y = [
        0.2918820979355541,
        0.5064172631089138,
        0.2848750619642916,
        0.4342965294660567,
        0.7326538397312751,
        0.3459503329096204,
        0.0862072768214508,
        0.39112753029631175,
    ];
    let z: Vec<f16> = (0..6).map(|x| f16::from_f32(x as f32 / 10.0)).collect();
    let c = [
        Complex::new(1.0, 1.0),
        Complex::new(1.123456789, 1.123456789),
    ];
    // 1e23 is between two numbers.
    let w: Vec<f64> = (0..25).map(|i| format!("1e{i}").parse().unwrap()).collect();
    let w5: Vec<f64> = w.iter().copied().step_by(5).collect();
    let wp = [1.234e1, 1e2, 1e123];

    let options = PrintOptions {
        floatmode: "unique".parse().unwrap(),
        ..default()
    };
    assert_eq!(
        repr(&x, &options),
        "array([0.6104  , 0.922   , 0.457   , 0.0906  , 0.3733  , 0.007244,\n       \
                0.5933  , 0.947   , 0.2383  , 0.4226  ], dtype=float16)"
    );
    assert_eq!(
        repr(&y, &options),
        "array([0.2918820979355541 , 0.5064172631089138 , 0.2848750619642916 ,\n       \
                0.4342965294660567 , 0.7326538397312751 , 0.3459503329096204 ,\n       \
                0.0862072768214508 , 0.39112753029631175])"
    );
    assert_eq!(
        repr(&z, &options),
        "array([0. , 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float16)"
    );
    assert_eq!(
        repr(&w, &options),
        "array([1.e+00, 1.e+01, 1.e+02, 1.e+03, 1.e+04, 1.e+05, 1.e+06, 1.e+07,\n       \
                1.e+08, 1.e+09, 1.e+10, 1.e+11, 1.e+12, 1.e+13, 1.e+14, 1.e+15,\n       \
                1.e+16, 1.e+17, 1.e+18, 1.e+19, 1.e+20, 1.e+21, 1.e+22, 1.e+23,\n       \
                1.e+24])"
    );
    assert_eq!(
        repr(&wp, &options),
        "array([1.234e+001, 1.000e+002, 1.000e+123])"
    );
    assert_eq!(
        repr(&c, &options),
        "array([1.         +1.j         , 1.123456789+1.123456789j])"
    );

    let options = PrintOptions {
        floatmode: "maxprec".parse().unwrap(),
        ..default()
    };
    assert_eq!(
        repr(&y, &options),
        "array([0.2918821 , 0.50641726, 0.28487506, 0.43429653, 0.73265384,\n       \
                0.34595033, 0.08620728, 0.39112753])"
    );
    assert_eq!(
        repr(&z, &options),
        "array([0. , 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float16)"
    );
    assert_eq!(
        repr(&w5, &options),
        "array([1.e+00, 1.e+05, 1.e+10, 1.e+15, 1.e+20])"
    );
    assert_eq!(
        repr(&wp, &options),
        "array([1.234e+001, 1.000e+002, 1.000e+123])"
    );
    assert_eq!(
        repr(&c, &options),
        "array([1.        +1.j        , 1.12345679+1.12345679j])"
    );

    let fixed = PrintOptions {
        floatmode: "fixed".parse().unwrap(),
        ..default()
    };
    let options = PrintOptions {
        precision: 4,
        ..fixed.clone()
    };
    assert_eq!(
        repr(&x, &options),
        "array([0.6104, 0.9219, 0.4570, 0.0906, 0.3733, 0.0072, 0.5933, 0.9468,\n       \
                0.2383, 0.4226], dtype=float16)"
    );
    assert_eq!(
        repr(&y, &options),
        "array([0.2919, 0.5064, 0.2849, 0.4343, 0.7327, 0.3460, 0.0862, 0.3911])"
    );
    assert_eq!(
        repr(&z, &options),
        "array([0.0000, 0.1000, 0.2000, 0.3000, 0.3999, 0.5000], dtype=float16)"
    );
    assert_eq!(
        repr(&w5, &options),
        "array([1.0000e+00, 1.0000e+05, 1.0000e+10, 1.0000e+15, 1.0000e+20])"
    );
    assert_eq!(
        repr(&wp, &options),
        "array([1.2340e+001, 1.0000e+002, 1.0000e+123])"
    );
    assert_eq!(repr(&[0.0; 3], &options), "array([0.0000, 0.0000, 0.0000])");
    assert_eq!(
        repr(&c, &options),
        "array([1.0000+1.0000j, 1.1235+1.1235j])"
    );
    // For larger precision, representation error becomes more apparent.
    assert_eq!(
        repr(&z, &fixed),
        "array([0.00000000, 0.09997559, 0.19995117, 0.30004883, 0.39990234,\n       \
                0.50000000], dtype=float16)"
    );

    let options = PrintOptions {
        floatmode: "maxprec_equal".parse().unwrap(),
        ..default()
    };
    assert_eq!(
        repr(&x, &options),
        "array([0.610352, 0.921875, 0.457031, 0.090576, 0.373291, 0.007244,\n       \
                0.593262, 0.946777, 0.238281, 0.422607], dtype=float16)"
    );
    assert_eq!(
        repr(&y, &options),
        "array([0.29188210, 0.50641726, 0.28487506, 0.43429653, 0.73265384,\n       \
                0.34595033, 0.08620728, 0.39112753])"
    );
    assert_eq!(
        repr(&z, &options),
        "array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float16)"
    );
    assert_eq!(
        repr(&w5, &options),
        "array([1.e+00, 1.e+05, 1.e+10, 1.e+15, 1.e+20])"
    );
    assert_eq!(
        repr(&c, &options),
        "array([1.00000000+1.00000000j, 1.12345679+1.12345679j])"
    );
}

#[test]
fn gh_28679() {
    // The cutoff to exponent notation for half, single, and complex64.
    assert_eq!(str(&half(&[999.0, 999.0]), &default()), "[999. 999.]");
    assert_eq!(
        str(&half(&[999.0, 1000.0]), &default()),
        "[9.99e+02 1.00e+03]"
    );
    assert_eq!(str(&[999999f32, 999999.0], &default()), "[999999. 999999.]");
    assert_eq!(
        str(&[999999f32, -1000000.0], &default()),
        "[ 9.99999e+05 -1.00000e+06]"
    );
    let z = |im| {
        [
            Complex::new(999999f32, 999999.0),
            Complex::new(999999.0, im),
        ]
    };
    assert_eq!(
        str(&z(999999.0), &default()),
        "[999999.+999999.j 999999.+999999.j]"
    );
    assert_eq!(
        str(&z(-1000000.0), &default()),
        "[999999.+9.99999e+05j 999999.-1.00000e+06j]"
    );
}

#[test]
fn legacy_2_2_mode() {
    let options = PrintOptions {
        legacy: LegacyMode::V2_2,
        ..default()
    };
    assert_eq!(
        str(&half(&[1e3, 1e4, 65504.0]), &options),
        "[ 1000. 10000. 65504.]"
    );
    assert_eq!(str(&[1e6f32, 1e7], &options), "[ 1000000. 10000000.]");
    assert_eq!(str(&[1e7f32, 1e8], &options), "[1.e+07 1.e+08]");
}

#[test]
fn legacy_stray_comma() {
    let a: Vec<i64> = (0..10000).collect();
    let legacy = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..default()
    };
    assert_eq!(str(&a, &legacy), "[   0    1    2 ..., 9997 9998 9999]");
    assert_eq!(str(&a, &default()), "[   0    1    2 ... 9997 9998 9999]");
}

#[test]
fn dtype_linewidth_wrapping() {
    let range = |end: u8| (10..end).map(f32::from).collect::<Vec<_>>();
    assert_eq!(
        repr(&range(20), &default()),
        "array([10., 11., 12., 13., 14., 15., 16., 17., 18., 19.], dtype=float32)"
    );
    assert_eq!(
        repr(&range(23), &default()),
        "array([10., 11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21., 22.],\n      \
               dtype=float32)"
    );
    assert_eq!(
        repr(&["1"; 3], &default()),
        "array(['1', '1', '1'], dtype='<U1')"
    );
    assert_eq!(
        repr(&["1"; 12], &default()),
        "array(['1', '1', '1', '1', '1', '1', '1', '1', '1', '1', '1', '1'],\n      dtype='<U1')"
    );
}

#[test]
fn linewidth_repr() {
    let options = |linewidth, legacy| PrintOptions {
        linewidth,
        legacy,
        ..default()
    };
    let (v1_13, off) = (LegacyMode::V1_13, LegacyMode::Off);
    let a = [2i64; 8];
    let check = |len: usize, options, wanted| assert_eq!(repr(&a[..len], &options), wanted);
    check(
        7,
        options(17, off),
        "array([2, 2, 2,\n       2, 2, 2,\n       2])",
    );
    check(
        7,
        options(17, v1_13),
        "array([2, 2, 2,\n       2, 2, 2, 2])",
    );
    check(
        8,
        options(18, off),
        "array([2, 2, 2,\n       2, 2, 2,\n       2, 2])",
    );
    check(
        8,
        options(18, v1_13),
        "array([2, 2, 2, 2,\n       2, 2, 2, 2])",
    );
    let a = [2i64; 18];
    assert_eq!(
        str(&a, &options(18, off)),
        "[2 2 2 2 2 2 2 2\n 2 2 2 2 2 2 2 2\n 2 2]"
    );
    assert_eq!(
        str(&a, &options(18, v1_13)),
        "[2 2 2 2 2 2 2 2 2\n 2 2 2 2 2 2 2 2 2]"
    );
}

#[test]
fn edgeitems() {
    let options = PrintOptions {
        edgeitems: 1,
        threshold: 1,
        ..default()
    };
    let a: Vec<i64> = (0..27).collect();
    let a = array(&a, &[3, 3, 3]);
    assert_eq!(
        array_repr(&a, &options).unwrap(),
        "\
array([[[ 0, ...,  2],
        ...,
        [ 6, ...,  8]],

       ...,

       [[18, ..., 20],
        ...,
        [24, ..., 26]]], shape=(3, 3, 3))"
    );
    let b = array(&[0.0; 9], &[3, 3, 1, 1]);
    assert_eq!(
        array_repr(&b, &options).unwrap(),
        "\
array([[[[0.]],

        ...,

        [[0.]]],


       ...,


       [[[0.]],

        ...,

        [[0.]]]], shape=(3, 3, 1, 1))"
    );
    // 1.13 had extra trailing spaces, and was missing newlines.
    let options = PrintOptions {
        legacy: LegacyMode::V1_13,
        ..options
    };
    assert_eq!(
        array_repr(&a, &options).unwrap(),
        "array([[[ 0, ...,  2],\n        ..., \n        [ 6, ...,  8]],\n\n       ..., \n       \
         [[18, ..., 20],\n        ..., \n        [24, ..., 26]]])"
    );
    assert_eq!(
        array_repr(&b, &options).unwrap(),
        "array([[[[ 0.]],\n\n        ..., \n        [[ 0.]]],\n\n\n       ..., \n       \
         [[[ 0.]],\n\n        ..., \n        [[ 0.]]]])"
    );
}

#[test]
fn empty_arrays() {
    let repr = |shape: &[usize]| array_repr(&array::<f32>(&[], shape), &default()).unwrap();
    assert_eq!(repr(&[0]), "array([], dtype=float32)");
    assert_eq!(
        repr(&[2, 0, 3]),
        "array([], shape=(2, 0, 3), dtype=float32)"
    );
    let options = default();
    assert_eq!(
        array_repr(&array::<f64>(&[], &[0]), &options).unwrap(),
        "array([], dtype=float64)"
    );
    assert_eq!(array::<f64>(&[], &[0, 1]).to_string(), "[]");
    // The dimensions do not have to fit into memory.
    assert_eq!(
        array::<f64>(&[], &[usize::MAX, 0, usize::MAX]).to_string(),
        "[]"
    );
}

#[test]
fn slice_array_checks_the_shape() {
    assert!(SliceArray::new(&[1, 2, 3], &[2, 2]).is_none());
    assert!(SliceArray::new(&[1, 2, 3], &[]).is_none());
    assert!(SliceArray::<i32>::new(&[], &[usize::MAX, 2]).is_none());
    assert!(SliceArray::new(&[1], &[]).is_some());
}

#[test]
fn context_manager() {
    let a = SliceArray::from(&[2.0 / 3.0]);
    let before = print_options();
    let options = PrintOptions {
        precision: 2,
        ..(*before).clone()
    };
    assert_eq!(with_print_options(options, || a.to_string()), "[0.67]");
    assert_eq!(a.to_string(), "[0.66666667]");
    // The options are restored even if there is a panic.
    let result = std::panic::catch_unwind(|| {
        let options = PrintOptions {
            precision: 2,
            ..default()
        };
        with_print_options(options, || std::panic::resume_unwind(Box::new(())));
    });
    assert!(result.is_err());
    assert_eq!(print_options().precision, before.precision);
    // Changes inside of the function do not last either.
    with_print_options(default(), || {
        set_print_options(PrintOptions {
            precision: 3,
            ..default()
        });
        assert_eq!(a.to_string(), "[0.667]");
    });
    assert_eq!(a.to_string(), "[0.66666667]");
}

#[test]
fn format_strings() {
    let a = SliceArray::from(&[2.0 / 3.0, 1.0]);
    assert_eq!(format!("{a:.3}"), "[0.667 1.   ]");
    assert_eq!(format!("{a:+.1?}"), "array([+0.7, +1. ])");
    assert_eq!(print_options().precision, 8);
}

#[test]
fn bad_names() {
    assert_eq!(
        "x".parse::<FloatMode>().unwrap_err().to_string(),
        "floatmode option must be one of \"fixed\", \"unique\", \"maxprec\", \"maxprec_equal\""
    );
    assert_eq!(
        "x".parse::<Sign>().unwrap_err().to_string(),
        "sign option must be one of ' ', '+', or '-'"
    );
}
