//! Tests of the golden harness: everything NumPy encodes is decoded exactly, and every
//! kind of difference is noticed.

use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{
    ArrayFlags, Axis, Casting, DType, Index, NdArray, Operand, Order, Result, bail, c128,
    dtype::ByteOrder, err,
};
use rustynumpy_testkit::elements::{Elements, close};
use rustynumpy_testkit::raw::{Ulp, Value as Json, records};
use rustynumpy_testkit::{
    Arg, Case, Outcome, Replay, Report, Tol, Value, golden, run_golden, unknown,
};

/// Records of the self-test whose op `keep` accepts.
fn recorded(keep: impl Fn(&str) -> bool) -> Vec<Json> {
    let all = records(env!("CARGO_MANIFEST_DIR"), "selftest");
    all.into_iter().filter(|r| keep(r["op"].as_str().unwrap())).collect()
}

/// Replay the cases of one op with an implementation that may be wrong.
fn replay<'a>(op: &str) -> Replay<'a> {
    Replay::from_records("selftest", recorded(|o| o == op))
}

/// What the harness complains about, for an op with one case.
fn complaint(op: &str, f: impl Fn(&Case) -> Result<Outcome>) -> String {
    complaint_of(replay(op), f)
}
fn complaint_of(r: Replay, f: impl Fn(&Case) -> Result<Outcome>) -> String {
    let report = r.report(f);
    assert!(!report.is_ok(), "the harness did not notice:\n{report}");
    assert_eq!(report.failures.len(), 1, "{report}");
    assert!(report.to_string().contains("1 of "));
    report.failures[0].problems.join(" | ")
}

fn describe(a: &NdArray) -> Outcome {
    Value::from(vec![
        Value::from(a.dtype()),
        a.shape().into(),
        a.strides().into(),
        a.is_c_contiguous().into(),
        a.is_f_contiguous().into(),
        a.is_aligned().into(),
        a.is_writeable().into(),
        a.flags().contains(ArrayFlags::OWNDATA).into(),
    ])
}

fn view(a: &NdArray, offset: isize, shape: &[usize], strides: &[isize]) -> NdArray {
    assert!(offset >= 0);
    let p = a.data_ptr().wrapping_offset(offset);
    // SAFETY: the tests only ask for elements of `a`.
    unsafe { a.view_raw(p, a.dtype().clone(), shape.into(), strides.into()) }
}

fn double_into(a: &NdArray, out: &NdArray) -> Result<Outcome> {
    let doubled: Vec<f64> = a.iter::<f64>()?.map(|x| x * 2.0).collect();
    out.assign(&NdArray::from_shape_vec(a.shape(), doubled)?)?;
    Ok(Value::None)
}

fn category(name: &str) -> Category {
    match name {
        "ComplexWarning" => Category::Complex,
        "DeprecationWarning" => Category::Deprecation,
        "RuntimeWarning" => Category::Runtime,
        other => panic!("unexpected category {other}"),
    }
}

/// Right answers for all ops but those that need object or string elements.
fn answer(case: &Case) -> Result<Outcome> {
    let array = |i| case.arg(i).array();
    Ok(match case.op() {
        "identity" => case.arg(0).value(),
        "tuple" => (case.arg(0).value(), 1).into(),
        "describe" => describe(&array(0)),
        "item01" => view(&array(0), 8, &[], &[]).into(),
        "sequences" => {
            let eye = NdArray::from_shape_vec([2, 2], vec![1.0, 0.0, 0.0, 1.0])?;
            let list = vec![Value::from(1.5f32), Value::dict([("k", eye)])];
            (NdArray::from_vec(vec![0i64, 1, 2]), list, ()).into()
        }
        "slogdet" => {
            array(0);
            Value::named("SlogdetResult", [("sign", 1.0), ("logabsdet", 0.0)])
        }
        "shape" => array(0).shape().into(),
        "scalars" => (true, 3, 0.5, true, 3, 0.5).into(),
        "padded" | "copy" => array(0).copy()?.into(),
        "reshape" => {
            let (a, shape) = (array(0), case.arg(1).shape());
            bail!(
                Value,
                "cannot reshape array of size {} into shape ({},{})",
                a.size(),
                shape[0],
                shape[1]
            )
        }
        "axis" => {
            let a = array(0);
            case.kwarg_or("axis", Axis::None, Arg::axis).resolve(a.ndim())?;
            Value::None
        }
        "memory" => NdArray::zeros(case.arg(0).shape(), DType::F64)?.into(),
        "log" => {
            array(0);
            warn(Category::Runtime, "divide by zero encountered in log")?;
            warn(Category::Runtime, "invalid value encountered in log")?;
            NdArray::from_vec(vec![f64::NAN, f64::NEG_INFINITY, 0.0]).into()
        }
        "warn" => {
            for arg in case.args() {
                let [category_name, text] = &arg.items()[..] else { panic!("not a pair") };
                warn(category(&category_name.clone().str()), &text.clone().str())?;
            }
            case.num_args().into()
        }
        "double_into" => {
            let out = case.opt_kwarg("out").unwrap_or_else(|| case.arg(1)).array();
            double_into(&array(0), &out)?
        }
        "overlap" => {
            array(1).fill(7i64)?;
            array(0).copy()?.into()
        }
        "transpose" => array(0).t().into(),
        "tail" => view(&array(0), 8 + 72, &[2, 2], &[8, -48]).into(),
        "fortran" => array(0).copy_order(Order::F)?.into(),
        "broadcast_to" => array(0).broadcast_to(case.arg(1).shape())?.into(),
        "empty" => NdArray::zeros([2, 0, 3], DType::F64)?.into(),
        "getters" => {
            case.args().into_iter().for_each(|arg| drop(arg.value()));
            case.kwarg_names().iter().for_each(|name| drop(case.kwarg(name).value()));
            Value::None
        }
        "empty_view" => view(&array(0), 8, &[3, 0], &[32, 8]).into(),
        other => return unknown(other),
    })
}

#[test]
fn right_answers_pass() {
    run_golden!("selftest", answer);
}

#[test]
fn right_answers_pass_including_layouts() {
    let report = golden!("selftest").layout().report(answer);
    assert!(report.is_ok(), "{report}");
    assert_eq!(report.count(), recorded(|_| true).len());
    assert!(report.count() > 2000);
}

#[test]
fn values_have_the_right_types() {
    // The round trip alone would not notice a decoder that mixes up types consistently.
    let mut seen = std::collections::BTreeSet::new();
    let report = golden!("selftest").filter("identity").report(|case| {
        let v = case.arg(0).value();
        seen.insert(v.type_name());
        Ok(v)
    });
    assert!(report.is_ok());
    let expected = "Ellipsis None NumPy scalar array bool bytes complex date datetime dict dtype \
                    float int list namedtuple np._NoValue slice str timedelta tuple type ufunc";
    assert_eq!(seen.into_iter().collect::<Vec<_>>().join(" "), expected);
}

// --- the comparator has to fail -----------------------------------------------

/// `[0.1, -0.0, nan, 1.0]` and a wrong copy of it.
fn floats() -> Vec<Json> {
    let line = r#"{"op":"f","args":[],"ok":{"a":{"d":"d","sh":[4],"x":"mpmZmZmZuT8AAAAAAAAAgAAAAAAAAPh/AAAAAAAA8D8="}}}"#;
    vec![serde_json_from(line)]
}
fn serde_json_from(line: &str) -> Json {
    line.parse().unwrap()
}
const FLOATS: [f64; 4] = [0.1, -0.0, f64::NAN, 1.0];

fn check_floats(tol: Tol, v: [f64; 4]) -> Report {
    let v = NdArray::from_slice(&v);
    Replay::from_records("floats", floats()).tolerance(move |_| tol).report(|_| Ok((&v).into()))
}

#[test]
fn exact_comparison() {
    let [a, b, _, d] = FLOATS;
    assert!(check_floats(Tol::Exact, FLOATS).is_ok());
    assert!(check_floats(Tol::Exact, [a, b, -f64::from_bits(0x7ff0_0000_0000_0001), d]).is_ok());

    let next = f64::from_bits(a.to_bits() + 1);
    let r = check_floats(Tol::Exact, [next, b, f64::NAN, d]);
    let text = r.to_string();
    assert!(text.contains("1 of 4 elements differ, first at [0] expected 0.1, got"), "{text}");
    assert!(text.contains("largest distance 1 ulp"), "{text}");
    let r = check_floats(Tol::Exact, [a, 0.0, f64::NAN, d]).to_string();
    assert!(r.contains("at [1] expected -0.0, got 0.0"), "{r}");
    let r = check_floats(Tol::Exact, [a, b, 0.0, d]).to_string();
    assert!(r.contains("at [2] expected NaN, got 0.0"), "{r}");
    assert!(!check_floats(Tol::Exact, [a, b, f64::NAN, f64::NAN]).is_ok());
}

#[test]
fn tolerances() {
    let [a, b, c, d] = FLOATS;
    let off = |n: u64| [f64::from_bits(a.to_bits() + n), b, c, d];
    assert!(check_floats(Tol::Ulp(2), off(2)).is_ok());
    assert!(!check_floats(Tol::Ulp(2), off(3)).is_ok());
    // Zeros keep their sign, and only NaN is NaN.
    assert!(!check_floats(Tol::Ulp(100), [a, 0.0, c, d]).is_ok());
    assert!(!check_floats(Tol::Ulp(u64::MAX), [a, b, 1.0, d]).is_ok());
    assert!(!check_floats(Tol::Norm(1e300), [a, b, 1.0, d]).is_ok());

    let close_to = Tol::Close { rtol: 1e-3, atol: 0.0 };
    assert!(check_floats(close_to, [0.10005, 0.0, c, 1.0005]).is_ok());
    assert!(!check_floats(close_to, [0.1002, 0.0, c, d]).is_ok());
    assert!(!check_floats(close_to, [a, 1e-9, c, d]).is_ok());
    assert!(check_floats(Tol::Close { rtol: 0.0, atol: 1e-9 }, [a, 1e-9, c, d]).is_ok());

    // Relative to the largest element, which is 1.
    assert!(check_floats(Tol::Norm(1e-3), [0.1009, 0.0009, c, d]).is_ok());
    assert!(!check_floats(Tol::Norm(1e-3), [0.1011, b, c, d]).is_ok());

    let (inf, max) = (f64::INFINITY, f64::MAX);
    assert_eq!(inf.ulps(max), 1);
    assert!(!close(Tol::Ulp(1), inf, max, 1, 1.0));
    assert!(!close(Tol::Close { rtol: 1.0, atol: inf }, inf, max, 1, 1.0));

    // The tolerance does not apply to integers.
    let r = replay("shape").ulp(5).report(|case| {
        case.arg(0).array();
        Ok((2, 4).into())
    });
    assert!(!r.is_ok());
}

#[test]
fn complex_parts_are_compared_separately() {
    let line = r#"{"op":"c","args":[],"ok":{"o":{"c":["3ff0000000000000","8000000000000000"]},"r":"(1-0j)"}}"#;
    let run = |v: c128| {
        Replay::from_records("c", vec![serde_json_from(line)]).ulp(1).report(|_| Ok(v.into()))
    };
    assert!(run(c128::new(1.0 + f64::EPSILON, -0.0)).is_ok());
    assert!(!run(c128::new(1.0, 0.0)).is_ok());
    assert!(!run(c128::new(1.0 + 2.0 * f64::EPSILON, -0.0)).is_ok());
    // Relative to the larger part, whether it is a number or an array.
    let line = r#"{"op":"c","args":[],"ok":{"o":{"c":["3ff0000000000000","0000000000000000"]},"r":"(1+0j)"}}"#;
    let run = |v: c128| {
        let r = Replay::from_records("c", vec![serde_json_from(line)]);
        r.tolerance(|_| Tol::Norm(1e-10)).report(|_| Ok(v.into())).is_ok()
    };
    assert!(run(c128::new(1.0, 1e-11)) && !run(c128::new(1.0, 1e-9)));
    // The same for arrays.
    let line =
        r#"{"op":"c","args":[],"ok":{"a":{"d":"D","sh":[1],"x":"AAAAAAAA8D8AAAAAAADwPw=="}}}"#;
    let run = |v: c128| {
        Replay::from_records("c", vec![serde_json_from(line)])
            .ulp(1)
            .report(|_| Ok(NdArray::from_vec(vec![v]).into()))
            .is_ok()
    };
    assert!(run(c128::new(1.0 + f64::EPSILON, 1.0)));
    assert!(!run(c128::new(1.0, 1.0 + 2.0 * f64::EPSILON)));
}

#[test]
fn differing_dtypes_and_shapes_fail() {
    let transposed = |f: fn(NdArray) -> NdArray| {
        complaint("transpose", move |case| Ok(f(case.arg(0).array().t()).into()))
    };
    let m = transposed(|a| a.astype(DType::F32).unwrap());
    assert!(m.contains("expected dtype float64, got float32"), "{m}");
    // Equal for `==`, but not the same type.
    let m = transposed(|a| a.astype(DType::LONGDOUBLE).unwrap());
    assert!(m.contains("expected dtype float64, got longdouble"), "{m}");
    let m = transposed(|a| {
        let swapped = DType::F64.with_byteorder(ByteOrder::Swapped);
        // SAFETY: same size, and every bit pattern is a number.
        unsafe { a.view_raw(a.data_ptr(), swapped, a.shape().into(), a.strides().into()) }
    });
    assert!(m.contains("got >float64"), "{m}");
    let m = transposed(|a| a.t());
    assert!(m.contains("expected shape [4, 3], got [3, 4]"), "{m}");
    let m = transposed(|a| a.copy_order(Order::F).unwrap().broadcast_to([1, 4, 3]).unwrap());
    assert!(m.contains("expected shape [4, 3], got [1, 4, 3]"), "{m}");
}

#[test]
fn nested_dtype_differences_fail() {
    let descr = |align: u64, aligned: bool, title: &str, offset: u64| {
        let text = format!(
            r#"{{"op":"d","args":[],"ok":{{"dtype":{{"fields":[["a",{title},"b",{offset}]],"size":8,"align":{align},"aligned":{aligned}}}}}}}"#
        );
        serde_json_from(&text)
    };
    let expected = descr(1, false, "null", 0);
    for (wrong, ok) in [
        (descr(1, false, "null", 0), true),
        (descr(2, false, "null", 0), false),
        (descr(1, true, "null", 0), false),
        (descr(1, false, "\"t\"", 0), false),
        (descr(1, false, "null", 4), false),
    ] {
        let actual = rustynumpy_testkit::adapt::decode_dtype(&wrong["ok"]["dtype"]).unwrap();
        let r = Replay::from_records("d", vec![expected.clone()]).report(|_| Ok((&actual).into()));
        assert_eq!(r.is_ok(), ok, "{r}");
    }
}

#[test]
fn layout_differences_fail_only_when_asked() {
    let copied = |case: &Case| Ok(case.arg(0).array().t().copy()?.into());
    assert!(replay("transpose").report(copied).is_ok());
    let m = complaint_of(replay("transpose").layout(), copied);
    assert!(m.contains("expected a view at byte 0 of argument memory 0, got an array with"), "{m}");

    let c_order = |case: &Case| Ok(case.arg(0).array().copy_order(Order::C)?.into());
    assert!(replay("fortran").report(c_order).is_ok());
    let m = complaint_of(replay("fortran").layout(), c_order);
    assert!(m.contains("layout: expected strides [8, 24], got [32, 8]"), "{m}");
    assert!(replay("fortran").layout_if(|case| case.op() != "fortran").report(c_order).is_ok());

    let writeable = |case: &Case| {
        let mut a = case.arg(0).array().broadcast_to(case.arg(1).shape())?;
        a.set_writeable(true)?;
        Ok(a.into())
    };
    assert!(replay("broadcast_to").report(writeable).is_ok());
    let m = complaint_of(replay("broadcast_to").layout(), writeable);
    assert!(m.contains("expected writeable=false, got true"), "{m}");

    // A view where NumPy copies, and a view of the wrong place.
    let m = complaint_of(replay("fortran").layout(), |case| Ok(case.arg(0).array().into()));
    assert!(m.contains("expected an array with memory of its own, got a view at byte 0"), "{m}");
}

#[test]
fn padding_is_not_compared() {
    let touched = |offset: usize| {
        replay("padded").report(move |case| {
            let a = case.arg(0).array().copy()?;
            // SAFETY: the first element has 16 bytes.
            unsafe { *a.data_ptr().add(offset) ^= 1 };
            Ok(a.into())
        })
    };
    assert!(touched(3).is_ok());
    let r = touched(0);
    assert!(r.failures[0].problems[0].contains("first at [0].a expected -14, got -13"), "{r}");
    assert!(touched(8).failures[0].problems[0].contains("[0].b"));
}

#[test]
fn error_differences_fail() {
    let raise = |e: fn() -> rustynumpy_core::Error| {
        move |case: &Case| {
            case.arg(0).array();
            case.arg(1).shape();
            Err::<Outcome, _>(e())
        }
    };
    let wrong_kind = || err!(Type, "cannot reshape array of size 6 into shape (4,2)");
    let wrong_text = || err!(Value, "cannot reshape array of size 6 into shape (4, 2)");
    let m = complaint("reshape", raise(wrong_kind));
    assert!(
        m.contains("expected ValueError: cannot reshape") && m.contains("got TypeError"),
        "{m}"
    );
    let m = complaint("reshape", raise(wrong_text));
    assert!(m.contains("got ValueError: cannot reshape array of size 6 into shape (4, 2)"), "{m}");

    let lenient = || replay("reshape").ignore_message("reshape", "shapes print differently");
    let r = lenient().report(raise(wrong_text));
    assert!(r.is_ok() && r.to_string().contains("shapes print differently"), "{r}");
    assert!(!lenient().report(raise(wrong_kind)).is_ok());

    // Success instead of an error, and the other way round.
    let m = complaint("reshape", |case| {
        case.arg(1).shape();
        Ok(case.arg(0).array().into())
    });
    assert!(m.contains("expected ValueError") && m.contains("got int64[6][0, 1, 2,"), "{m}");
    let m = complaint("shape", |case| {
        case.arg(0).array();
        bail!(Runtime, "oops")
    });
    assert!(m.contains("expected (2, 3)") && m.contains("got RuntimeError: oops"), "{m}");
}

#[test]
#[should_panic(expected = "needs a reason")]
fn ignoring_messages_needs_a_reason() {
    let _ = replay("reshape").ignore_message("reshape", " ");
}

#[test]
fn warning_differences_fail() {
    let log = |warnings: &'static [(Category, &'static str)]| {
        move |case: &Case| {
            case.arg(0).array();
            for (category, text) in warnings {
                warn(*category, text)?;
            }
            Ok(NdArray::from_vec(vec![f64::NAN, f64::NEG_INFINITY, 0.0]).into())
        }
    };
    const DIVIDE: (Category, &str) = (Category::Runtime, "divide by zero encountered in log");
    const INVALID: (Category, &str) = (Category::Runtime, "invalid value encountered in log");
    assert!(replay("log").report(log(&[DIVIDE, INVALID])).is_ok());
    for wrong in [
        &[DIVIDE][..],
        &[],
        &[INVALID, DIVIDE],
        &[DIVIDE, INVALID, INVALID],
        &[DIVIDE, (Category::User, INVALID.1)],
        &[DIVIDE, (Category::Runtime, "invalid value encountered in log2")],
    ] {
        let m = complaint("log", log(wrong));
        assert!(m.starts_with("expected warnings [RuntimeWarning: divide by zero"), "{m}");
    }
    let m = complaint("shape", |case| {
        warn(Category::Future, "surprise")?;
        Ok(case.arg(0).array().shape().into())
    });
    assert!(m.contains("expected no warnings\n     got warnings [FutureWarning: surprise]"), "{m}");
}

#[test]
fn modified_arguments_are_checked() {
    // Two cases: views of one array, and every second element of another one.
    let op = "double_into";
    let out = |case: &Case| case.opt_kwarg("out").unwrap_or_else(|| case.arg(1)).array();
    assert!(replay(op).report(answer).is_ok());

    let r = replay(op).report(|case| {
        case.arg(0).array();
        out(case);
        Ok(Value::None)
    });
    assert_eq!(r.failures.len(), 2);
    assert!(r.to_string().contains("argument 1 after the call: 6 of 6 elements differ"), "{r}");
    assert!(r.to_string().contains("argument out after the call: 4 of 4 elements"), "{r}");

    // Right values, but the gap between them is touched as well.
    let r = replay(op).report(|case| {
        let result = answer(case)?;
        if case.has_kwarg("out") {
            view(&out(case), 8, &[], &[]).fill(1.0)?;
        }
        Ok(result)
    });
    assert_eq!(r.failures.len(), 1);
    assert!(r.to_string().contains("changed at byte 14, outside of the elements"), "{r}");

    // An input is modified that NumPy leaves alone.
    let r = replay(op).report(|case| {
        let result = answer(case)?;
        if case.has_kwarg("out") {
            case.arg(0).array().set(&[2], -1.0)?;
        }
        Ok(result)
    });
    assert!(r.to_string().contains("modified argument 0 after the call: 1 of 4 elements"), "{r}");
    let m = complaint("transpose", |case| {
        let a = case.arg(0).array();
        let result = a.t().copy()?;
        a.set(&[0, 0], 0.0)?;
        Ok(result.into())
    });
    assert!(m.contains("modified argument 0 after the call"), "{m}");

    // A tolerance applies to written arguments, but not to others.
    let nudge = |case: &Case, i: usize| {
        let result = answer(case)?;
        let a = if i == 0 { case.arg(0).array() } else { out(case) };
        let index = vec![1; a.ndim()];
        a.set(&index, f64::from_bits(a.get::<f64>(&index)?.to_bits() + 1))?;
        Ok(result)
    };
    assert!(replay(op).ulp(1).report(|case| nudge(case, 1)).is_ok());
    assert!(!replay(op).report(|case| nudge(case, 1)).is_ok());
    let r = replay(op).ulp(1).report(|case| nudge(case, 0));
    assert!(r.failures.iter().any(|f| f.problems[0].contains("modified argument 0")), "{r}");
}

#[test]
fn structure_of_results_is_checked() {
    let m = complaint("shape", |case| {
        case.arg(0).array();
        Ok((2, 3, 4).into())
    });
    assert!(m.contains("expected a sequence of 2, got one of 3"), "{m}");
    let m = complaint("shape", |case| {
        case.arg(0).array();
        Ok((2, 3.0).into())
    });
    assert!(m.contains("result 1: expected 3, got 3.0"), "{m}");
    let slogdet = |name: &'static str, field: &'static str| {
        complaint("slogdet", move |case| {
            case.arg(0).array();
            Ok(Value::named(name, [("sign", 1.0), (field, 0.0)]))
        })
    };
    assert!(slogdet("SlogdetResult", "logdet").contains("expected names"));
    assert!(slogdet("Result", "logabsdet").contains("expected names"));
    // A plain tuple will do for a namedtuple.
    let tuple = |case: &Case| {
        case.arg(0).array();
        Ok((1.0, 0.0).into())
    };
    assert!(replay("slogdet").report(tuple).is_ok());

    let scalars = |v: Value| replay("scalars").report(move |_| Ok(v.clone())).is_ok();
    assert!(scalars((true, 3, 0.5, true, 3, 0.5).into()));
    let zero_d = |v: f64| NdArray::from_elem(v);
    assert!(scalars((true, NdArray::from_elem(3i64), zero_d(0.5), true, 3, zero_d(0.5)).into()));
    assert!(!scalars((true, 3, 0.5, true, 3u64, 0.5).into()));
    assert!(!scalars((true, 3, 0.5f32, true, 3, 0.5).into()));
    assert!(!scalars((true, 3, 0.5, 1, 3, 0.5).into()));
    assert!(!scalars((true, 3, 0.5, true, 3, 3).into()));
    assert!(!scalars((true, 3, 0.5, true, 3, ()).into()));
    // An array of one element is not a scalar.
    let one = NdArray::from_vec(vec![3i64]);
    assert!(!scalars((true, one, 0.5, true, 3, 0.5).into()));

    let dict = |v: Value| {
        let line = r#"{"op":"m","args":[],"ok":{"m":[["a",1],["b",null]]}}"#;
        Replay::from_records("m", vec![serde_json_from(line)]).report(move |_| Ok(v.clone()))
    };
    let int = |v: i32| Value::from(v);
    assert!(dict(Value::dict([("b", Value::None), ("a", int(1))])).is_ok());
    assert!(!dict(Value::dict([("a", int(1))])).is_ok());
    assert!(!dict(Value::dict([("a", int(2)), ("b", Value::None)])).is_ok());
    assert!(!dict(Value::dict([("a", int(1)), ("b", int(1)), ("c", int(1))])).is_ok());
    assert!(!dict(Value::None).is_ok());
}

#[test]
fn string_scalars_ignore_padding() {
    let line = r#"{"op":"s","args":[],"ok":{"a":{"d":"S2","sh":[],"scalar":true,"x":"YWI="}}}"#;
    let run = |v: Value| {
        Replay::from_records("s", vec![serde_json_from(line)])
            .report(move |_| Ok(v.clone()))
            .is_ok()
    };
    let padded = |text: &[u8]| {
        let a = NdArray::zeros((), DType::bytes(5)).unwrap();
        // SAFETY: the element has five bytes.
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), a.data_ptr(), text.len()) };
        a
    };
    assert!(run(padded(b"ab").into()));
    assert!(run(Value::bytes(*b"ab")));
    assert!(!run(padded(b"abc").into()));
    assert!(!run("ab".into()));
}

#[test]
fn numpy_scalars_have_no_byte_order() {
    let line = r#"{"op":"s","args":[],"ok":{"a":{"d":"h","sh":[],"scalar":true,"x":"AQI="}}}"#;
    let swapped = |v: i16| {
        let a = NdArray::from_elem(v.swap_bytes());
        let dtype = DType::I16.with_byteorder(ByteOrder::Swapped);
        // SAFETY: same size, and every bit pattern is a number.
        unsafe { a.view_raw(a.data_ptr(), dtype, a.shape().into(), a.strides().into()) }
    };
    let run = |a: NdArray| {
        Replay::from_records("s", vec![serde_json_from(line)]).report(move |_| Ok((&a).into()))
    };
    assert!(run(swapped(0x201)).is_ok());
    assert!(!run(swapped(0x102)).is_ok());
}

#[test]
fn arguments_must_be_used() {
    let m = complaint("axis", |case| {
        let a = case.arg(0).array();
        Err(rustynumpy_core::Error::axis(2, a.ndim(), None))
    });
    assert!(m.contains("never read argument axis"), "{m}");
    // Asking whether it is there is not enough, nor is getting it without its value.
    let m = complaint("axis", |case| {
        assert!(case.has_kwarg("axis") && !case.kwarg("axis").is_array());
        Err(rustynumpy_core::Error::axis(2, case.arg(0).array().ndim(), None))
    });
    assert!(m.contains("never read argument axis"), "{m}");
    let m = complaint("reshape", |case| {
        assert_eq!(case.args().len(), 2);
        case.arg(0).array();
        bail!(Value, "cannot reshape array of size 6 into shape (4,2)")
    });
    assert!(m.contains("never read argument 1"), "{m}");
    let r = replay("axis").report(|case| {
        case.ignore_arg("axis", "it is always 2");
        let a = case.arg(0).array();
        Err(rustynumpy_core::Error::axis(2, a.ndim(), None))
    });
    assert!(r.is_ok());
}

#[test]
fn errors_are_told_apart() {
    let replayed = |name: &str, e: fn() -> rustynumpy_core::Error| {
        let line = format!(r#"{{"op":"x","args":[],"err":["{name}","text"]}}"#);
        Replay::from_records("x", vec![serde_json_from(&line)])
            .report(|_| Err::<Value, _>(e()))
            .is_ok()
    };
    assert!(replayed("FileNotFoundError", || err!(FileNotFound, "text")));
    assert!(!replayed("OSError", || err!(FileNotFound, "text")));
    assert!(replayed("_UFuncNoLoopError", || err!(UFuncNoLoop, "text")));
    assert!(!replayed("TypeError", || err!(UFuncNoLoop, "text")));
    assert!(replayed("MemoryError", || err!(Memory, "text")));
    assert!(!replayed("_ArrayMemoryError", || err!(Memory, "text")));
}

#[test]
fn unknown_ops_empty_runs_and_panics_fail() {
    let r = replay("shape").report(|case| unknown(case.op()));
    assert!(!r.is_ok() && r.failures.is_empty());
    assert!(r.to_string().contains("does not handle op \"shape\" (1 cases)"), "{r}");

    let r = golden!("selftest").filter("no such op").report(answer);
    assert!(!r.is_ok());
    assert!(r.to_string().contains("no case ran"), "{r}");

    let m = complaint("shape", |case| {
        let a = case.arg(0).array();
        Ok(a.shape()[7].into())
    });
    assert!(m.contains("panicked: index out of bounds") && m.contains("selftest.rs:"), "{m}");
    let m = complaint("shape", |case| Ok(case.arg(0).isize().into()));
    assert!(
        m.contains("argument 0: expected an int that fits in isize, found float64[2, 3]"),
        "{m}"
    );
    let m = complaint("shape", |case| Ok(case.arg(4).value()));
    assert!(m.contains("the test asks for argument 4, but only 1 were recorded"), "{m}");
}

#[test]
#[should_panic(expected = "1 of 1 cases failed (shape 1/1)")]
fn run_panics_with_the_report() {
    replay("shape").run(|_| Ok(Value::None));
}

#[test]
#[should_panic(expected = "no case ran")]
fn run_panics_if_nothing_ran() {
    golden!("selftest").filter("no such op").run(answer);
}

#[test]
fn single_cases_can_be_selected() {
    let all = recorded(|_| true);
    let index = all.iter().position(|r| r["op"] == "transpose").unwrap();
    let r = golden!("selftest").only(index).report(answer);
    assert!(r.is_ok());
    assert_eq!(r.count(), 1);
    // Details show all elements, more than the six of the short form.
    let r = golden!("selftest").only(index).report(|case| {
        let a = case.arg(0).array().t().copy()?;
        a.set(&[3, 2], 0.0)?;
        Ok(a.into())
    });
    assert_eq!(r.failures[0].index, index);
    assert!(r.failures[0].call.contains("... 12 elements"), "{r}");
    let details = &r.failures[0].problems[1];
    assert!(details.contains("call:") && details.contains("expected:"), "{details}");
    assert!(!details.contains("... 12 elements"), "{details}");
}

// --- typed access to arguments ------------------------------------------------

#[test]
fn getters_convert_arguments() {
    let index = recorded(|_| true).iter().position(|r| r["op"] == "getters").unwrap();
    golden!("selftest").only(index).run(|case| {
        assert_eq!((case.op(), case.index(), case.num_args()), ("getters", index, 9));
        let row = case.arg(0).array();
        assert_eq!(row.shape(), [4]);
        let parts = case.arg(1).items();
        let whole = parts[0].clone().array();
        // Both arrays are the same memory.
        assert_eq!(whole.data_ptr(), row.data_ptr());
        let list = parts[1].clone().array_like();
        assert_eq!((list.dtype(), list.to_vec::<f64>()?), (&DType::F64, vec![1.0, 2.5]));
        assert!(matches!(case.arg(0).operand(), Operand::Array(_)));
        let scalar = case.arg(2);
        assert!(scalar.is_numpy_scalar() && !scalar.is_array() && case.arg(0).is_array());
        assert_eq!(scalar.clone().f64(), 2.5);
        assert!(matches!(scalar.operand(), Operand::Array(a) if a.dtype() == &DType::F32));
        let int = case.arg(3);
        assert_eq!((int.clone().isize(), int.clone().i64(), int.clone().i32()), (-7, -7, -7));
        assert_eq!((int.clone().f64(), int.clone().opt_isize()), (-7.0, Some(-7)));
        assert!(
            matches!(int.clone().operand(), Operand::Weak(WeakScalar::Int(v)) if v == (-7).into())
        );
        assert_eq!(int.array_like().get::<i64>(&[])?, -7);
        assert_eq!((case.arg(4).f64(), case.arg(4).opt_f64()), (2.5, Some(2.5)));
        assert!(matches!(case.arg(4).operand(), Operand::Weak(WeakScalar::Float(2.5))));
        assert_eq!(case.arg(4).c128(), c128::new(2.5, 0.0));
        assert_eq!(case.arg(5).c128(), c128::new(1.0, -1.0));
        assert_eq!(case.arg(6).str(), "text");
        assert_eq!(case.arg(6).code_points().len(), 4);
        assert_eq!(case.arg(7).bytes(), b"bytes");
        assert_eq!(case.arg(8).isizes(), [2, -1]);
        assert_eq!(case.arg_or(20, 5, Arg::isize), 5);
        assert_eq!(case.args().len(), 9);

        assert_eq!(case.kwarg("shape").shape(), [2, 3]);
        assert_eq!(case.kwarg("n").shape(), [4]);
        assert_eq!((case.kwarg("n").usize(), case.kwarg("n").u64()), (4, 4));
        let none = case.kwarg("none");
        assert!(none.is_none() && none.clone().opt_array().is_none());
        assert_eq!(none.clone().opt_dtype(), None);
        assert_eq!((none.clone().opt_str(), none.clone().opt_order()), (None, None));
        assert_eq!(none.clone().opt_usize(), None);
        assert_eq!(none.axis(), Axis::None);
        assert_eq!(case.kwarg("axis").axis(), Axis::from([0, -1]));
        assert_eq!(case.kwarg("n").axis(), Axis::One(4));
        assert_eq!(case.kwarg("dtype").dtype(), DType::F32);
        let swapped = DType::I16.with_byteorder(ByteOrder::Swapped);
        assert_eq!(case.kwarg("typestr").dtype(), swapped);
        assert_eq!(case.kwarg("casting").casting(), Casting::SameKind);
        assert_eq!(case.kwarg("order").order(), Order::F);
        assert!(case.kwarg("flag").bool());
        assert!(case.kwarg("novalue").is_no_value());
        assert_eq!(case.kwarg_or("missing", 3, Arg::isize), 3);
        assert_eq!(case.kwarg_or("n", 3, Arg::isize), 4);
        assert!(!case.has_kwarg("missing"));

        let mapping = case.kwarg("mapping").entries();
        assert_eq!((mapping[0].0.as_str(), mapping[0].1.clone().isize()), ("a", 1));
        assert_eq!(mapping[1].1.clone().shape(), [2, 3]);

        let index = case.kwarg("index").index();
        let slice = rustynumpy_core::Slice { start: Some(1), stop: None, step: Some(-1) };
        use Index::*;
        assert!(matches!(index[0], Slice(s) if s == slice));
        assert!(matches!((&index[1], &index[2], &index[3]), (NewAxis, Ellipsis, Int(3))));
        assert!(matches!(&index[4], Array(a) if a.to_vec::<i64>().unwrap() == [1, 2]));
        assert!(matches!(&index[5], Array(a) if a.dtype() == &DType::BOOL));
        assert!(matches!(&index[6], Field(name) if name == "f"));
        assert!(matches!(&index[7], Fields(names) if names == &["a", "b"]));
        assert!(matches!(&index[8], Array(a) if a.ndim() == 0 && a.dtype() == &DType::BOOL));
        assert_eq!(case.kwarg("index").items()[0].clone().slice(), slice);
        Ok(Value::None)
    });
}

#[test]
fn getters_say_what_they_found() {
    let message = |arg: &str, get: fn(Arg)| {
        let record = format!(r#"{{"op":"x","args":[{arg}],"ok":null}}"#);
        let r = Replay::from_records("x", vec![serde_json_from(&record)]).report(|case| {
            get(case.arg(0));
            Ok(Value::None)
        });
        let text = r.failures[0].problems[0].clone();
        let text = text.strip_prefix("panicked: argument 0: ").unwrap();
        text[..text.rfind(" (").unwrap()].to_owned()
    };
    macro_rules! says {
        ($arg:literal, $get:ident, $text:literal) => {
            let get: fn(Arg) = |a| {
                a.$get();
            };
            assert_eq!(message($arg, get), $text);
        };
    }
    says!("-7", usize, "expected a non-negative int, found -7");
    says!("-7", shape, "expected a non-negative int, found -7");
    says!("300", str, "expected a string of valid Unicode, found 300");
    says!("\"x\"", casting, "expected a casting rule, found \"x\"");
    says!("\"x\"", order, "expected a memory order, found \"x\"");
    says!("\"f3\"", dtype, "expected a dtype (pass np.dtype(...) in the generator), found \"f3\"");
    says!("true", array, "expected an array, found True");
    says!("null", operand, "expected an array or a number, found None");
    says!("1", bool, "expected a bool, found 1");
    says!("1", items, "expected a tuple or a list, found 1");
    says!("1", entries, "expected a dict, found 1");
    says!("1", slice, "expected a slice, found 1");
    says!("null", f64, "expected a real number, found None");
    says!("1", bytes, "expected bytes, found 1");
    says!(
        "{\"i\":\"99999999999999999999\"}",
        i64,
        "expected an int that fits in i64, found 99999999999999999999"
    );
    says!(
        "[[1,2],[3]]",
        array_like,
        "expected nested lists of numbers of equal length, found [[1, 2], [3]]"
    );
}

#[test]
fn dtypes_given_as_text() {
    let dtype = |text: &str| {
        let record = format!(r#"{{"op":"x","args":["{text}"],"ok":null}}"#);
        let mut out = None;
        Replay::from_records("x", vec![serde_json_from(&record)]).report(|case| {
            out = Some(case.arg(0).dtype());
            Ok(Value::None)
        });
        out.unwrap()
    };
    let swapped = |d: DType| d.with_byteorder(ByteOrder::Swapped);
    for (text, expected) in [
        ("f8", DType::F64),
        ("<i4", DType::I32),
        (">c8", swapped(DType::C64)),
        ("?", DType::BOOL),
        ("bool", DType::BOOL),
        ("int", DType::I64),
        ("uint16", DType::U16),
        ("e", DType::F16),
        ("S7", DType::bytes(7)),
        ("U3", DType::str_(3)),
        ("|V2", DType::void(2)),
        ("O", DType::OBJECT),
        ("M8", DType::DATETIME),
    ] {
        assert_eq!(dtype(text), expected, "{text}");
        assert_eq!(dtype(text).num(), expected.num());
    }
    assert_eq!(dtype("q").num(), DType::LONGLONG.num());
    assert_eq!(rustynumpy_testkit::adapt::dtype_text(&dtype(">m8[25s]")), ">timedelta64[25s]");
}

#[test]
fn string_arrays_are_compared_by_element() {
    let make = |items: &[Option<&str>]| {
        let mut e = Elements::empty(&DType::VSTRING, &[items.len()]);
        let points = |s: &&str| s.chars().map(|c| c as u32).collect();
        e.strings = items.iter().map(|s| s.as_ref().map(points)).collect();
        e
    };
    let expected = make(&[Some("a"), None, Some("")]);
    assert_eq!(expected.compare(&expected, Tol::Exact), Ok(()));
    let m = expected.compare(&make(&[Some("a"), Some(""), Some("")]), Tol::Ulp(9)).unwrap_err();
    assert_eq!(m, "1 of 3 elements differ, first at [1] expected <NA>, got \"\"");
    let m = expected.compare(&make(&[Some("b"), None, None]), Tol::Exact).unwrap_err();
    assert_eq!(m, "2 of 3 elements differ, first at [0] expected \"a\", got \"b\"");
}
