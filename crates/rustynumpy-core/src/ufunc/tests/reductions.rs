//! `ufunc.reduce`

use super::*;
use crate::ufunc::reduce::{Initial, ReduceArgs, prepare_reduce};

fn reduce(name: &str, args: ReduceArgs<'_>) -> Result<Option<Allocated>> {
    // SAFETY: the tests keep their arrays alive.
    unsafe { prepare_reduce(find(name), &args)?.run() }
}

/// Reduces all elements to one.
fn total(name: &str, array: &RawArray) -> String {
    let args = ReduceArgs {
        axes: ReduceAxes::All,
        ..ReduceArgs::new(array)
    };
    show(reduce(name, args))
}

/// Every rounding error of a sum depends on the order of the additions. These sums
/// are only right if they were split up like NumPy's (pairwise, in blocks of 128,
/// and again for each buffer).
#[test]
fn rounding_errors_are_the_same() {
    let reciprocals = |n: usize, dtype: &str| {
        let values: Vec<f64> = (1..=n).map(|i| 1.0 / i as f64).collect();
        array(dtype, &[n as isize], &values)
    };
    let sum32 = |array: &RawArray, axes: ReduceAxes<'_>, dtype: Option<TypeNum>| -> Vec<u32> {
        let args = ReduceArgs {
            axes,
            dtype: dtype.map(DTypeClass::Num),
            ..ReduceArgs::new(array)
        };
        let sum = reduce("add", args).unwrap().unwrap();
        // SAFETY: results are contiguous.
        unsafe { std::slice::from_raw_parts(sum.data.cast(), sum.size()) }.to_vec()
    };
    let expected = [
        (7, 1076228448, 1076228447),
        (8, 1076752736, 1076752736),
        (9, 1077218770, 1077218769),
        (127, 1085119577, 1085119576),
        (128, 1085135960, 1085135960),
        (129, 1085152218, 1085152216),
        (130, 1085168350, 1085168348),
        (1000, 1089439996, 1089439995),
        (8192, 1092184380, 1092184380),
        (8193, 1092184508, 1092184506),
        (20000, 1093120272, 1093120272),
    ];
    for (n, bits, reversed_bits) in expected {
        let x = reciprocals(n, "f4");
        assert_eq!(sum32(&x, ReduceAxes::First, None), [bits], "{n}");
        let back = view(&x, n as isize - 1, &[n as isize], &[-1]);
        assert_eq!(
            sum32(&back, ReduceAxes::First, None),
            [reversed_bits],
            "{n} reversed"
        );
    }

    // Swapped bytes or another dtype go through buffers.
    let swapped = reciprocals(20_000, ">f4");
    assert_eq!(sum32(&swapped, ReduceAxes::First, None), [1093120275]);
    let wide = reciprocals(20_000, "f8");
    let single = Some(TypeNum::Float);
    assert_eq!(sum32(&wide, ReduceAxes::First, single), [1093120275]);
    // An unaligned array.
    let memory = reciprocals(20_001, "f4");
    let mut shifted = view(&memory, 0, &[20_000], &[1]);
    let bytes = memory.nbytes() - 4;
    // SAFETY: the memory has room for an item more.
    unsafe { std::ptr::copy(memory.data, memory.data.add(1), bytes) };
    shifted.data = shifted.data.wrapping_add(1);
    shifted.update_flags();
    assert!(!shifted.is_aligned());
    assert_eq!(sum32(&shifted, ReduceAxes::First, None), [1093120275]);

    // The order of the axes matters as well.
    let x = reciprocals(9000, "f4");
    let table = view(&x, 0, &[3, 3000], &[3000, 1]);
    assert_eq!(
        sum32(&table, ReduceAxes::One(1), None),
        [1091131147, 1060203682, 1053791612]
    );
    assert_eq!(sum32(&table, ReduceAxes::All, None), [1092283009]);
    let turned = table.reversed();
    assert_eq!(
        sum32(&turned, ReduceAxes::One(0), None),
        [1091131147, 1060203682, 1053791612]
    );
    assert_eq!(sum32(&turned, ReduceAxes::All, None), [1092283009]);
    let strided = view(&x, 0, &[2, 1000], &[2000, 2]);
    assert_eq!(sum32(&strided, ReduceAxes::All, None), [1083770837]);
}

#[test]
fn axes_and_shapes() {
    let a = arange("i4", &[2, 3, 4]);
    let sum = |axes: ReduceAxes<'_>, keepdims: bool| {
        let args = ReduceArgs {
            axes,
            keepdims,
            ..ReduceArgs::new(&a)
        };
        show(reduce("add", args))
    };
    assert_eq!(
        sum(ReduceAxes::First, false),
        "<i8[3,4] 12 14 16 18 20 22 24 26 28 30 32 34"
    );
    assert_eq!(sum(ReduceAxes::One(-1), false), "<i8[2,3] 6 22 38 54 70 86");
    assert_eq!(
        sum(ReduceAxes::One(1), true),
        "<i8[2,1,4] 12 15 18 21 48 51 54 57"
    );
    assert_eq!(sum(ReduceAxes::Several(&[0, 2]), false), "<i8[3] 60 92 124");
    assert_eq!(
        sum(ReduceAxes::Several(&[-1, 0]), true),
        "<i8[1,3,1] 60 92 124"
    );
    assert_eq!(sum(ReduceAxes::All, false), "<i8[] 276");
    assert_eq!(
        sum(ReduceAxes::Several(&[]), false),
        "<i8[2,3,4] 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23"
    );
    assert_eq!(
        sum(ReduceAxes::One(3), false),
        "AxisError: axis 3 is out of bounds for array of dimension 3"
    );
    assert_eq!(
        sum(ReduceAxes::Several(&[0, 0]), false),
        "ValueError: duplicate value in 'axis'"
    );
    assert_eq!(
        sum(ReduceAxes::Several(&[0, 5]), false),
        "AxisError: axis 5 is out of bounds for array of dimension 3"
    );

    // The result has the memory layout of the input.
    let turned = a.reversed();
    let args = ReduceArgs {
        axes: ReduceAxes::One(1),
        ..ReduceArgs::new(&turned)
    };
    let result = reduce("add", args).unwrap().unwrap();
    assert_eq!(
        (&result.shape[..], &result.strides[..]),
        (&[4, 2][..], &[8, 32][..])
    );

    let number = array("f8", &[], &[2.5]);
    assert_eq!(show(reduce("add", ReduceArgs::new(&number))), "<f8[] 2.5");
    let args = ReduceArgs {
        axes: ReduceAxes::One(-1),
        ..ReduceArgs::new(&number)
    };
    assert_eq!(show(reduce("add", args)), "<f8[] 2.5");
    let args = ReduceArgs {
        axes: ReduceAxes::One(1),
        ..args
    };
    assert_eq!(
        show(reduce("add", args)),
        "AxisError: axis 1 is out of bounds for array of dimension 0"
    );
}

#[test]
fn small_integers_are_summed_as_large_ones() {
    let numbers = |dtype: &str| array(dtype, &[3], &[200.0, 100.0, 3.0]);
    let of = |name: &str, dtype: &str| show(reduce(name, ReduceArgs::new(&numbers(dtype))));
    assert_eq!(of("add", "u1"), "<u8[] 303");
    assert_eq!(of("multiply", "i2"), "<i8[] 60000");
    assert_eq!(of("add", "?"), "<i8[] 3");
    assert_eq!(of("maximum", "u1"), "|u1[] 200");
    assert_eq!(of("bitwise_and", "u1"), "|u1[] 0");
    assert_eq!(of("logical_and", "f4"), "|b1[] true");
    assert_eq!(of("add", "f2"), "<f2[] 303.0");
    // The dtype of the output takes precedence.
    let (small, out) = (numbers("u1"), array("u1", &[], &[0.0]));
    let args = ReduceArgs {
        out: Some(&out),
        ..ReduceArgs::new(&small)
    };
    assert!(reduce("add", args).unwrap().is_none());
    assert_eq!(show(out), "|u1[] 47");
    let short = numbers("i2");
    let args = ReduceArgs {
        dtype: Some(DTypeClass::Num(TypeNum::Byte)),
        ..ReduceArgs::new(&short)
    };
    assert_eq!(show(reduce("add", args)), "|i1[] 47");
}

#[test]
fn identities_and_empty_arrays() {
    let empty =
        |shape: &[isize], dtype: &str| Allocated::zeros(shape, dt(dtype), Order::C).unwrap();
    assert_eq!(total("add", &empty(&[0], "f8")), "<f8[] 0.0");
    assert_eq!(total("multiply", &empty(&[0, 3], "i2")), "<i8[] 1");
    assert_eq!(total("logical_or", &empty(&[0], "f8")), "|b1[] false");
    assert_eq!(total("bitwise_and", &empty(&[0], "i4")), "<i4[] -1");
    assert_eq!(total("logaddexp", &empty(&[0], "f4")), "<f4[] -inf");
    assert_eq!(
        total("maximum", &empty(&[0], "f8")),
        "ValueError: zero-size array to reduction operation maximum which has no \
         identity"
    );
    let first =
        |name: &str, shape: &[isize]| show(reduce(name, ReduceArgs::new(&empty(shape, "f8"))));
    assert_eq!(
        first("maximum", &[0, 3]),
        "ValueError: zero-size array to reduction operation maximum which has no \
         identity"
    );
    assert_eq!(first("maximum", &[3, 0]), "<f8[0]");
    assert_eq!(
        first("subtract", &[0]),
        "ValueError: zero-size array to reduction operation subtract which has no \
         identity"
    );
    // A sum of negative zeros is one.
    let negative = array("f8", &[2], &[-0.0, -0.0]);
    assert_eq!(total("add", &negative), "<f8[] 0.0");
}

#[test]
fn initial_values_and_masks() {
    let a = arange("i8", &[2, 3]);
    let mask = array("?", &[2, 3], &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let (two, large) = (Literal::int(2), Literal::float(1e300));
    let with = |name: &str, initial: Initial<'_>, where_: Option<&RawArray>| {
        let args = ReduceArgs {
            axes: ReduceAxes::One(1),
            initial,
            where_,
            ..ReduceArgs::new(&a)
        };
        show(reduce(name, args))
    };
    assert_eq!(with("add", Initial::Literal(&two), None), "<i8[2] 5 14");
    assert_eq!(with("maximum", Initial::Literal(&two), None), "<i8[2] 2 5");
    assert_eq!(with("add", Initial::Default, Some(&mask)), "<i8[2] 2 0");
    assert_eq!(
        with("maximum", Initial::Literal(&two), Some(&mask)),
        "<i8[2] 2 2"
    );
    assert_eq!(
        with("maximum", Initial::Default, Some(&mask)),
        "ValueError: reduction operation 'maximum' does not have an identity, so to \
         use a where mask one has to specify 'initial'"
    );
    assert_eq!(
        with("add", Initial::FirstElement, Some(&mask)),
        "ValueError: reduction operation 'add' does not have an identity, so to use a \
         where mask one has to specify 'initial'"
    );
    assert_eq!(with("add", Initial::FirstElement, None), "<i8[2] 3 12");
    assert_eq!(
        with("subtract", Initial::Literal(&two), None),
        "<i8[2] -1 -10"
    );
    assert_eq!(
        with("add", Initial::Literal(&large), None),
        if LONG_IS_64 {
            "OverflowError: Python int too large to convert to C long"
        } else {
            "OverflowError: int too big to convert"
        }
    );
    // The mask is broadcast.
    let row = array("?", &[3], &[0.0, 1.0, 1.0]);
    assert_eq!(with("add", Initial::Default, Some(&row)), "<i8[2] 3 9");
}

#[test]
fn unsuitable_ufuncs() {
    let a = arange("f8", &[2, 3]);
    let of = |name: &str| show(reduce(name, ReduceArgs::new(&a)));
    assert_eq!(
        of("negative"),
        "ValueError: reduce only supported for binary functions"
    );
    assert_eq!(
        of("divmod"),
        "ValueError: reduce only supported for functions returning a single value"
    );
    assert_eq!(
        of("matmul"),
        "RuntimeError: Reduction not defined on ufunc with signature"
    );
    assert!(says_no_loop("less", &of("less")));
    assert_eq!(
        of("ldexp"),
        "TypeError: ufunc 'ldexp' not supported for the input types, and the inputs \
         could not be safely coerced to any supported types according to the casting \
         rule ''safe''"
    );
    assert_eq!(
        total("subtract", &a),
        "ValueError: reduction operation 'subtract' is not reorderable, so at most one \
         axis may be specified"
    );
    assert_eq!(
        total("divide", &a),
        "ValueError: reduction operation 'divide' is not reorderable, so at most one \
         axis may be specified"
    );
    let date = array("M8[s]", &[2], &[1.0, 2.0]);
    assert_eq!(
        show(reduce("subtract", ReduceArgs::new(&date))),
        "TypeError: the resolved dtypes are not compatible with subtract.reduce. \
         Resolved (dtype('<M8[s]'), dtype('<M8[s]'), dtype('<m8[s]'))"
    );
    assert_eq!(
        show(reduce("add", ReduceArgs::new(&date))),
        "UFuncTypeError: ufunc 'add' cannot use operands with types dtype('<M8[s]') \
         and dtype('<M8[s]')"
    );
    assert_eq!(
        show(reduce("maximum", ReduceArgs::new(&date))),
        "<M8[s][] 2"
    );
}

#[test]
fn outputs() {
    let a = arange("f8", &[2, 3]);
    let sum_into = |dtype: &str, shape: &[isize], keepdims: bool| {
        let out = array(dtype, shape, &vec![9.0; product(shape) as usize]);
        let args = ReduceArgs {
            out: Some(&out),
            keepdims,
            ..ReduceArgs::new(&a)
        };
        match reduce("add", args) {
            Ok(result) => {
                assert!(result.is_none());
                show(out)
            }
            error => show(error),
        }
    };
    assert_eq!(sum_into("f4", &[3], false), "<f4[3] 3.0 5.0 7.0");
    assert_eq!(sum_into(">f8", &[3], false), ">f8[3] 3.0 5.0 7.0");
    assert_eq!(sum_into("f8", &[1, 3], true), "<f8[1,3] 3.0 5.0 7.0");
    assert_eq!(
        sum_into("f8", &[2, 3], false),
        "ValueError: output parameter for reduction operation add has the wrong number \
         of dimensions: Found 2 but expected 1"
    );
    assert_eq!(
        sum_into("f8", &[2], false),
        "ValueError: operands could not be broadcast together with remapped shapes \
         [original->remapped]: (2,)->(2) (2,3) "
    );
    assert_eq!(
        sum_into("f8", &[3], true),
        "ValueError: output parameter for reduction operation add has the wrong number \
         of dimensions: Found 1 but expected 2 (must match the operand's when \
         keepdims=True)"
    );
    assert_eq!(sum_into("i4", &[3], false), "<i4[3] 3 5 7");
    // The output may be part of the input.
    let row = view(&a, 3, &[3], &[1]);
    let args = ReduceArgs {
        out: Some(&row),
        ..ReduceArgs::new(&a)
    };
    reduce("add", args).unwrap();
    assert_eq!(show(a.raw().clone()), "<f8[2,3] 0.0 1.0 2.0 3.0 5.0 7.0");
}

#[test]
fn floating_point_errors_name_the_method() {
    let a = array("f8", &[3], &[1e308, 1e308, 1.0]);
    assert_eq!(
        warnings(|| reduce("add", ReduceArgs::new(&a))),
        ["Runtime: overflow encountered in reduce"]
    );
    // The cast sets a flag that is still there after the reduction.
    let args = ReduceArgs {
        dtype: Some(DTypeClass::Num(TypeNum::Float)),
        ..ReduceArgs::new(&a)
    };
    assert_eq!(
        warnings(|| reduce("add", args)),
        ["Runtime: overflow encountered in reduce"]
    );
}

#[test]
fn other_rows_are_reduced_after_errors() {
    let times = integers("m8[s]", &[2, 3], &[i64::MAX, 1, 2, 3, 4, 5]);
    let out = integers("m8[s]", &[2], &[0; 2]);
    let args = ReduceArgs {
        axes: ReduceAxes::One(1),
        out: Some(&out),
        ..ReduceArgs::new(&times)
    };
    assert_eq!(show(reduce("add", args)), OVERFLOW);
    assert_eq!(show(out), "<m8[s][2] 9223372036854775807 12");
}
