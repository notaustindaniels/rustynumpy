//! `ufunc.accumulate` and `ufunc.reduceat`

use super::*;
use crate::ufunc::accumulate::{AccumulateArgs, prepare_accumulate, prepare_reduceat};

fn accumulate(name: &str, args: AccumulateArgs<'_>) -> Result<Option<Allocated>> {
    // SAFETY: the tests keep their arrays alive.
    unsafe { prepare_accumulate(find(name), &args)?.run() }
}

fn reduceat(name: &str, args: AccumulateArgs<'_>, indices: &[isize]) -> Result<Option<Allocated>> {
    // SAFETY: as above.
    unsafe { prepare_reduceat(find(name), &args, indices)?.run() }
}

#[test]
fn running_totals() {
    let a = arange("i2", &[2, 3]);
    let along = |name: &str, axis: isize| {
        let args = AccumulateArgs {
            axes: ReduceAxes::One(axis),
            ..AccumulateArgs::new(&a)
        };
        show(accumulate(name, args))
    };
    assert_eq!(along("add", 0), "<i8[2,3] 0 1 2 3 5 7");
    assert_eq!(along("add", -1), "<i8[2,3] 0 1 3 3 7 12");
    assert_eq!(along("subtract", 1), "<i2[2,3] 0 -1 -3 3 -1 -6");
    assert_eq!(along("maximum", 1), "<i2[2,3] 0 1 2 3 4 5");
    assert_eq!(along("divide", 1), "<f8[2,3] 0.0 0.0 0.0 3.0 0.75 0.15");
    assert_eq!(
        along("add", 2),
        "AxisError: axis 2 is out of bounds for array of dimension 2"
    );
    assert_eq!(
        along("less", 1),
        "TypeError: No loop matching the specified signature and casting was found for \
         ufunc less"
    );
    let args = AccumulateArgs {
        axes: ReduceAxes::All,
        ..AccumulateArgs::new(&a)
    };
    assert_eq!(
        show(accumulate("add", args)),
        "ValueError: accumulate does not allow multiple axes"
    );
    let args = AccumulateArgs {
        axes: ReduceAxes::Several(&[0, 1]),
        ..args
    };
    assert_eq!(
        show(accumulate("add", args)),
        "ValueError: accumulate does not allow multiple axes"
    );
    let args = AccumulateArgs {
        dtype: Some(DTypeClass::Num(TypeNum::Float)),
        ..AccumulateArgs::new(&a)
    };
    assert_eq!(
        show(accumulate("add", args)),
        "<f4[2,3] 0.0 1.0 2.0 3.0 5.0 7.0"
    );
    let number = array("f8", &[], &[1.0]);
    assert_eq!(
        show(accumulate("add", AccumulateArgs::new(&number))),
        "TypeError: cannot accumulate on a scalar"
    );
    assert_eq!(
        show(accumulate("negative", AccumulateArgs::new(&a))),
        "ValueError: accumulate only supported for binary functions"
    );
    let empty = view(&a, 0, &[2, 0], &[3, 1]);
    assert_eq!(
        show(accumulate("add", AccumulateArgs::new(&empty))),
        "<i8[2,0]"
    );
}

#[test]
fn running_totals_into_arrays() {
    let into = |input: &[f64], out: &[f64], dtype: &str| {
        let input = array("f8", &[input.len() as isize], input);
        let out = array(dtype, &[out.len() as isize], out);
        let args = AccumulateArgs {
            out: Some(&out),
            ..AccumulateArgs::new(&input)
        };
        match accumulate("add", args) {
            Ok(result) => {
                assert!(result.is_none());
                show(out)
            }
            error => show(error),
        }
    };
    assert_eq!(
        into(&[1.0, 2.0, 3.0], &[0.0; 3], "f8"),
        "<f8[3] 1.0 3.0 6.0"
    );
    assert_eq!(
        into(&[1.0, 2.0, 3.0], &[0.0; 3], ">f4"),
        ">f4[3] 1.0 3.0 6.0"
    );
    assert_eq!(
        into(&[1.0, 2.0, 3.0], &[0.0; 4], "f8"),
        "ValueError: provided out is the wrong size for the accumulation."
    );
    assert_eq!(
        into(&[1.0, 2.0, 3.0], &[0.0; 4], "f4"),
        "ValueError: operands could not be broadcast together with remapped shapes \
         [original->remapped]: (4,)->(4,) (3,)->(3,) "
    );
    assert_eq!(into(&[], &[7.0; 3], "f8"), "<f8[3] 7.0 7.0 7.0");
    assert_eq!(into(&[1.0], &[], "f8"), "<f8[0]");

    // Outputs with another number of dimensions. NumPy crashes if they have none.
    let a = arange("f8", &[3]);
    for shape in [&[][..], &[1, 3], &[2, 2]] {
        let out = array("f8", shape, &vec![7.0; product(shape) as usize]);
        let into = |len: isize| {
            let input = view(&a, 0, &[len], &[1]);
            let args = AccumulateArgs {
                out: Some(&out),
                ..AccumulateArgs::new(&input)
            };
            accumulate("add", args).map(|_| ())
        };
        assert_eq!(
            show(into(3)),
            "ValueError: provided out is the wrong size for the accumulation.",
            "{shape:?}"
        );
        // Nothing to do.
        into(0).unwrap();
        assert_eq!(elements(&out), vec!["7.0"; out.size()]);
    }

    // In place, and into the rows of the input in reverse.
    let a = arange("f8", &[2, 3]);
    let args = AccumulateArgs {
        out: Some(&a),
        ..AccumulateArgs::new(&a)
    };
    accumulate("add", args).unwrap();
    let back = view(&a, 3, &[2, 3], &[-3, 1]);
    let args = AccumulateArgs {
        out: Some(&back),
        ..AccumulateArgs::new(&a)
    };
    accumulate("add", args).unwrap();
    assert_eq!(show(a.raw().clone()), "<f8[2,3] 3.0 6.0 9.0 0.0 1.0 2.0");
}

#[test]
fn slices() {
    let a = arange("i2", &[2, 5]);
    let at = |name: &str, indices: &[isize]| {
        let args = AccumulateArgs {
            axes: ReduceAxes::One(1),
            ..AccumulateArgs::new(&a)
        };
        show(reduceat(name, args, indices))
    };
    assert_eq!(at("add", &[0, 3]), "<i8[2,2] 3 7 18 17");
    // Slices that do not go forward are single elements.
    assert_eq!(at("add", &[3, 0, 0, 4]), "<i8[2,4] 3 0 6 4 8 5 26 9");
    assert_eq!(at("subtract", &[1, 2]), "<i2[2,2] 1 -5 6 -10");
    assert_eq!(at("add", &[]), "<i8[2,0]");
    assert_eq!(
        at("add", &[0, 5]),
        "IndexError: index 5 out-of-bounds in add.reduceat [0, 5)"
    );
    assert_eq!(
        at("add", &[-1]),
        "IndexError: index -1 out-of-bounds in add.reduceat [0, 5)"
    );
    assert_eq!(
        at("sqrt", &[0]),
        "ValueError: reduceat only supported for binary functions"
    );

    let numbers = arange("f8", &[3]);
    let out = array("f4", &[2], &[0.0; 2]);
    let args = AccumulateArgs {
        out: Some(&out),
        ..AccumulateArgs::new(&numbers)
    };
    reduceat("add", args, &[0, 1]).unwrap();
    assert_eq!(show(out), "<f4[2] 0.0 3.0");
    let out = array("f8", &[3], &[0.0; 3]);
    let args = AccumulateArgs {
        out: Some(&out),
        ..AccumulateArgs::new(&numbers)
    };
    assert_eq!(
        show(reduceat("add", args, &[0, 1])),
        "ValueError: operands could not be broadcast together with remapped shapes \
         [original->remapped]: (3,)->(3,) (3,)->() (2,)->(2,) "
    );
    let empty = view(&numbers, 0, &[0], &[1]);
    assert_eq!(
        show(reduceat("add", AccumulateArgs::new(&empty), &[0])),
        "IndexError: index 0 out-of-bounds in add.reduceat [0, 0)"
    );
}

#[test]
fn floating_point_errors_name_the_method() {
    let a = array("f8", &[3], &[1e308, 1e308, 1.0]);
    assert_eq!(
        warnings(|| accumulate("add", AccumulateArgs::new(&a))),
        ["Runtime: overflow encountered in accumulate"]
    );
    assert_eq!(
        warnings(|| reduceat("add", AccumulateArgs::new(&a), &[0])),
        ["Runtime: overflow encountered in reduceat"]
    );
    // The cast of the result clears the flags of the loop.
    let out = array("f4", &[3], &[0.0; 3]);
    let ones = array("f8", &[3], &[1.0, 0.0, 1.0]);
    let args = AccumulateArgs {
        out: Some(&out),
        ..AccumulateArgs::new(&ones)
    };
    assert_eq!(warnings(|| accumulate("divide", args)), [""; 0]);
    let args = AccumulateArgs { out: None, ..args };
    assert_eq!(
        warnings(|| accumulate("divide", args)),
        ["Runtime: divide by zero encountered in accumulate"]
    );
}

#[test]
fn other_rows_are_computed_after_errors() {
    let times = integers("m8[s]", &[2, 3], &[i64::MAX, 1, 2, 3, 4, 5]);
    for (dtype, expected) in [
        ("m8[s]", "<m8[s][2,3] 9223372036854775807 0 0 3 7 12"),
        // This is a copy, which is not written back.
        (">m8[s]", ">m8[s][2,3] 0 0 0 0 0 0"),
    ] {
        let out = integers(dtype, &[2, 3], &[0; 6]);
        let args = AccumulateArgs {
            axes: ReduceAxes::One(1),
            out: Some(&out),
            ..AccumulateArgs::new(&times)
        };
        assert_eq!(show(accumulate("add", args)), OVERFLOW);
        assert_eq!(show(out), expected);
    }
    let times = integers("m8[s]", &[4], &[i64::MAX, 1, 2, 3]);
    let out = integers("m8[s]", &[2], &[0; 2]);
    let args = AccumulateArgs {
        out: Some(&out),
        ..AccumulateArgs::new(&times)
    };
    assert_eq!(show(reduceat("add", args, &[0, 2])), OVERFLOW);
    assert_eq!(show(out), "<m8[s][2] 9223372036854775807 5");
}
