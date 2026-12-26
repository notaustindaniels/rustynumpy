//! Ownership of the elements, for Miri: no golden files, few elements.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::{
    ArrayOpts, CopytoOpts, IntoArray, array_with, concatenate, copyto_with, resize, zeros,
};
use rustynumpy_core::errstate::{self, ErrState};
use rustynumpy_core::ufunc::{AccumulateOpts, UFuncOpts, table};
use rustynumpy_core::{DType, Operand, Scalar};

use crate::ufunc;

const LONG: &str = "a text that does not fit into the element itself";

fn texts(values: &[&str]) -> NdArray {
    let opts = ArrayOpts { dtype: Some(DType::VSTRING), ..Default::default() };
    array_with(values, &opts).unwrap()
}

fn strings(a: &NdArray) -> Vec<String> {
    let text = |i| match a.item_at(&[i as isize]).unwrap() {
        Scalar::VString(Some(v)) => v,
        other => panic!("{other:?} is no text"),
    };
    (0..a.size()).map(text).collect()
}

fn into(name: &str, inputs: &[&NdArray], out: &NdArray) -> rustynumpy_core::Result<()> {
    let inputs: Vec<Operand> = inputs.iter().map(|&a| a.into()).collect();
    let opts = UFuncOpts { out: vec![Some(out.clone())].into(), ..Default::default() };
    ufunc(name).call_with(&inputs, &opts).map(drop)
}

#[test]
fn outputs_replace_old_texts() {
    let a = texts(&["b", LONG, ""]);
    into("add", &[&a, &a], &a).unwrap();
    assert_eq!(strings(&a), ["bb", &LONG.repeat(2), ""]);
    // The last input is an output, too.
    into("maximum", &[&a, &texts(&["c", "b", "a"])], &a).unwrap();
    assert_eq!(strings(&a), ["c", "b", "a"]);
    let reversed = a.view_layout(32, a.shape().into(), [-16][..].into()).unwrap();
    into("add", &[&a, &reversed], &a).unwrap();
    assert_eq!(strings(&a), ["ca", "bb", "ac"]);
    into("_strip_whitespace", &[&texts(&[" x ", LONG, "\t"])], &a).unwrap();
    assert_eq!(strings(&a), ["x", LONG, ""]);
}

#[test]
fn errors_keep_the_elements_valid() {
    let a = texts(&[LONG, "b", "c"]);
    let sep = texts(&["text", "", "x"]);
    let inputs = [(&a).into(), (&sep).into()];
    let e = ufunc("_partition").call_with(&inputs, &UFuncOpts::default()).unwrap_err();
    assert_eq!(e.message(), "empty separator");
    let steps = NdArray::from_vec(vec![1i64, 0, 1]);
    let one = NdArray::from_elem(1i64);
    let inputs = [&a, &one, &one, &steps].map(Operand::from);
    let e = ufunc("_slice").call_with(&inputs, &UFuncOpts::default()).unwrap_err();
    assert_eq!(e.message(), "slice step cannot be zero");
    let counts = NdArray::from_vec(vec![2i64, i64::MAX / 2, 1]);
    assert!(into("multiply", &[&texts(&["ab", LONG, "x"]), &counts], &a).is_err());
    // The results before the error stay.
    assert_eq!(strings(&a), ["abab", "b", "c"]);
    assert!(a.astype(DType::I8).is_err());
    assert!(texts(&["1", "x"]).astype(">i4").is_err());
}

#[test]
fn conversions_with_buffers() {
    // The loop works on parts of three elements.
    let state = ErrState { bufsize: 16, ..errstate::current().unwrap() };
    errstate::with(state, || {
        let numbers = NdArray::from_vec((0..40i32).collect::<Vec<_>>());
        let a = numbers.astype(DType::VSTRING).unwrap();
        let fixed = a.astype(">U4").unwrap();
        let sum = table::ADD.call([(&a).into(), (&fixed).into()]).unwrap();
        assert_eq!(strings(&sum)[39], "3939");
        let long = texts(&[LONG]);
        let sum = table::ADD.call([(&fixed).into(), (&long).into()]).unwrap();
        assert_eq!(strings(&sum)[7], format!("7{LONG}"));
        into("add", &[&fixed, &a], &fixed).unwrap();
        assert_eq!(strings(&fixed.astype(DType::VSTRING).unwrap())[12], "1212");
        let e = into("add", &[&long, &fixed], &fixed);
        assert!(e.is_ok());
    });
    let back = texts(&["1.5", " 2 ", "-3e1"]).astype(DType::F64).unwrap();
    assert_eq!(back.to_vec::<f64>().unwrap(), [1.5, 2.0, -30.0]);
}

#[test]
fn fields() {
    let dtype = DType::from_text("i1,T,i2", false);
    let a = zeros(3, dtype.unwrap()).unwrap();
    let t = a.getfield(DType::VSTRING, 1).unwrap();
    t.set_i(.., texts(&["x", LONG, "z"])).unwrap();
    assert_eq!(strings(&t), ["x", LONG, "z"]);
    let copy = a.copy().unwrap();
    into("add", &[&t, &t], &t).unwrap();
    t.set(&[2], 1.5).unwrap();
    assert_eq!(strings(&t), ["xx", &LONG.repeat(2), "1.5"]);
    assert_eq!(strings(&copy.getfield(DType::VSTRING, 1).unwrap()), ["x", LONG, "z"]);
    copy.assign(&a).unwrap();
    assert_eq!(strings(&copy.getfield(DType::VSTRING, 1).unwrap())[1], LONG.repeat(2));
    a.set(&[0], (1i8, LONG, 2i16)).unwrap();
    a.set(&[1], (1i8, vec![1.into_nested(), "a".into_nested()], 2i16)).unwrap();
    assert_eq!(strings(&t), [LONG, "[1, 'a']", "1.5"]);
}

#[test]
fn reductions() {
    let a = texts(&["b", LONG, "c", ""]);
    let one = |a: NdArray| strings(&a).remove(0);
    assert_eq!(one(table::ADD.reduce(&a, 0).unwrap()), format!("b{LONG}c"));
    assert_eq!(one(table::MAXIMUM.reduce(&a, 0).unwrap()), "c");
    let sums = table::ADD.accumulate(&a, 0).unwrap();
    assert_eq!(strings(&sums)[3], format!("b{LONG}c"));
    // NumPy loses the first element here.
    let opts = AccumulateOpts { out: Some(a.clone()), ..Default::default() };
    table::ADD.accumulate_with(&a, &opts).unwrap();
    assert_eq!(strings(&a), strings(&sums));
}

/// Every loop, with short and long texts, and with outputs that hold texts already.
#[test]
fn every_loop() {
    let int = |v: i64| NdArray::from_elem(v);
    let (a, b) = (texts(&["x", LONG, " a\u{e9}\t"]), texts(&["y", "text", LONG]));
    let (one, end, fill, new) = (int(1), int(i64::MAX), texts(&["\u{4e2d}"; 3]), texts(&[LONG; 3]));
    let same = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"];
    let calls: [(&[&str], Vec<&NdArray>); 9] = [
        (&["add", "maximum", "minimum"], vec![&a, &b]),
        (&same, vec![&a, &b]),
        (&["str_len", "isnan", "isalnum", "isspace", "istitle", "_lstrip_whitespace"], vec![&a]),
        (&["find", "rfind", "count", "startswith", "endswith"], vec![&a, &b, &one, &end]),
        (&["_strip_chars", "_lstrip_chars", "_rstrip_chars"], vec![&a, &b]),
        (&["_center", "_ljust", "_rjust"], vec![&a, &end, &fill]),
        (&["_partition", "_rpartition"], vec![&a, &b]),
        (&["_replace"], vec![&a, &b, &new, &end]),
        (&["_zfill", "_expandtabs", "multiply"], vec![&a, &one]),
    ];
    let width = int(60);
    for (names, args) in &calls {
        for name in *names {
            let mut args = args.clone();
            if name.ends_with("just") || *name == "_center" {
                args[1] = &width;
            }
            let args: Vec<Operand> = args.into_iter().map(Operand::from).collect();
            let out = ufunc(name).call_with(&args, &UFuncOpts::default()).unwrap();
            let is_text = *out[0].dtype() == DType::VSTRING;
            if out.len() == 1 && is_text {
                let old = texts(&["old", LONG, ""]);
                let opts = UFuncOpts { out: vec![Some(old.clone())].into(), ..Default::default() };
                ufunc(name).call_with(&args, &opts).unwrap();
                assert_eq!(strings(&old), strings(&out[0]), "{name}");
                // In place.
                let first = a.copy().unwrap();
                let args: Vec<Operand> =
                    [Operand::from(&first)].into_iter().chain(args.into_iter().skip(1)).collect();
                let opts =
                    UFuncOpts { out: vec![Some(first.clone())].into(), ..Default::default() };
                ufunc(name).call_with(&args, &opts).unwrap();
                assert_eq!(strings(&first), strings(&old), "{name}");
            }
        }
    }
    let steps = [int(-1), int(-60), int(-2)];
    let args = [Operand::from(&a), (&steps[0]).into(), (&steps[1]).into(), (&steps[2]).into()];
    let slices = ufunc("_slice").call_with(&args, &UFuncOpts::default()).unwrap().remove(0);
    assert_eq!(strings(&slices)[2], "\ta");
}

#[test]
fn failed_creation_and_masks() {
    let opts = ArrayOpts { dtype: Some(DType::VSTRING), ..Default::default() };
    let mixed = vec![LONG.into_nested(), 1.5.into_nested(), true.into_nested()];
    let a = array_with(mixed, &opts).unwrap();
    assert_eq!(strings(&a), [LONG, "1.5", "True"]);
    let mask = NdArray::from_vec(vec![true, false, true]);
    let opts = CopytoOpts { where_: Some(mask), ..Default::default() };
    copyto_with(&a, texts(&[LONG, LONG, "z"]), &opts).unwrap();
    assert_eq!(strings(&a), [LONG, "1.5", "z"]);
    a.i(1..).unwrap().assign(&a.i(..2).unwrap()).unwrap();
    assert_eq!(strings(&a), [LONG, LONG, "1.5"]);
    a.fill(LONG).unwrap();
    // Invalid UTF-8 after valid texts.
    let bytes = NdArray::from_vec(vec![b'a', b'b', 0xff]).view_dtype("S1").unwrap();
    assert!(bytes.astype(DType::VSTRING).is_err());
    let both = concatenate(&[&a, &texts(&["", LONG])], 0).unwrap();
    assert_eq!(both.size(), 5);
    let bigger = resize(&both, 12).unwrap();
    assert_eq!(strings(&bigger)[9], LONG);
    let mut sorted = texts(&["b", LONG, "a", ""]);
    sorted.sort(0).unwrap();
    assert_eq!(strings(&sorted), ["", "a", LONG, "b"]);
    sorted.resize_in_place(1, false).unwrap();
    sorted.resize_in_place(3, false).unwrap();
    assert_eq!(strings(&sorted), ["", "", ""]);
}
