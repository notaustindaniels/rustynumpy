//! `ufunc.at`

use super::*;
use crate::index::{Index, IndexItem};
use crate::ufunc::at::prepare_at;

fn at(name: &str, array: &RawArray, index: Vec<IndexItem>, other: Option<&RawArray>) -> Result<()> {
    let prepared = prepare_at(find(name), array, other)?;
    // SAFETY: the tests keep their arrays alive.
    unsafe { prepared.run(Index::new(&array.shape, index)?) }
}

/// An array of indices, which is never freed.
fn positions(values: &[isize]) -> IndexItem {
    let values: &'static [isize] = values.to_vec().leak();
    IndexItem::Array(borrow(&[values.len() as isize], values))
}

#[test]
fn repeated_indices_accumulate() {
    let ones =
        |dtype: &str, shape: &[isize]| array(dtype, shape, &vec![1.0; product(shape) as usize]);
    // The first two take the fast path, for which nothing has to be cast.
    for dtype in ["f8", "i4", ">f8", "i1"] {
        let a = ones(dtype, &[4]);
        let b = array(
            if dtype == "i1" { "i2" } else { dtype },
            &[5],
            &[1.0, 2.0, 3.0, 4.0, 5.0],
        );
        at("add", &a, vec![positions(&[0, 1, 1, -1, 0])], Some(&b)).unwrap();
        assert_eq!(
            elements(&a).join(" ").replace(".0", ""),
            "7 6 1 5",
            "{dtype}"
        );
    }
    let a = ones("f8", &[4]);
    at("negative", &a, vec![positions(&[0, 1, 1])], None).unwrap();
    assert_eq!(show(a), "<f8[4] -1.0 1.0 1.0 1.0");
    // The other operand is broadcast.
    let a = ones("i8", &[4]);
    at(
        "multiply",
        &a,
        vec![positions(&[2, 2, 3])],
        Some(&array("i8", &[], &[3.0])),
    )
    .unwrap();
    assert_eq!(show(a), "<i8[4] 1 1 9 3");
}

#[test]
fn any_index_works() {
    let a = arange("i8", &[3, 4]);
    let row = arange("i8", &[4]);
    at("add", &a, vec![positions(&[0, 2, 0])], Some(&row)).unwrap();
    assert_eq!(show(a.raw().clone()), "<i8[3,4] 0 3 6 9 4 5 6 7 8 10 12 14");
    let all = IndexItem::Slice {
        start: None,
        stop: None,
        step: None,
    };
    let index = vec![all, positions(&[1, 1])];
    at(
        "subtract",
        &a,
        index,
        Some(&array("i8", &[3, 1], &[1.0, 2.0, 3.0])),
    )
    .unwrap();
    assert_eq!(show(a.raw().clone()), "<i8[3,4] 0 1 6 9 4 1 6 7 8 4 12 14");
    // Indices around a slice put their dimension first.
    let index = vec![positions(&[0, 0]), IndexItem::NewAxis, positions(&[2, 3])];
    at("add", &a, index, Some(&array("i8", &[2, 1], &[10.0, 20.0]))).unwrap();
    assert_eq!(
        show(a.raw().clone()),
        "<i8[3,4] 0 1 16 29 4 1 6 7 8 4 12 14"
    );
    let mask = array(
        "?",
        &[3, 4],
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    );
    at(
        "negative",
        &a,
        vec![IndexItem::Array(mask.raw().clone())],
        None,
    )
    .unwrap();
    assert_eq!(
        show(a.raw().clone()),
        "<i8[3,4] 0 1 16 29 4 1 6 -7 8 4 12 14"
    );
    at(
        "square",
        &a,
        vec![IndexItem::Integer(1), IndexItem::Ellipsis],
        None,
    )
    .unwrap();
    assert_eq!(show(a), "<i8[3,4] 0 1 16 29 16 1 36 49 8 4 12 14");
}

/// A generic unit asks to keep the dtype of an array, here even if its bytes are swapped.
#[test]
fn swapped_times_with_generic_units() {
    let times = integers("m8", &[3], &[5, 6, 7]);
    for (dtype, expected) in [
        (">m8", "864691128455135233 2 432345564227567619"),
        (">m8[s]", "13 2 9"),
    ] {
        let a = integers(dtype, &[3], &[1, 2, 3]);
        at("add", &a, vec![positions(&[0, 2, 0])], Some(&times)).unwrap();
        assert_eq!(elements(&a).join(" "), expected, "{dtype}");
    }
}

#[test]
fn other_elements_are_computed_after_errors() {
    let run = |name: &str, dtype: &str, values: [i64; 3], others: &RawArray| {
        let a = integers(dtype, &[3], &values);
        let index = vec![positions(&[0, 1, 1])];
        (
            show(at(name, &a, index, Some(others))),
            elements(&a)[1..].join(" "),
        )
    };
    let times = integers("m8[s]", &[3], &[1, 5, 6]);
    for dtype in ["m8[s]", ">m8[s]"] {
        let result = run("add", dtype, [i64::MAX, 1, 2], &times);
        assert_eq!(result, (OVERFLOW.to_string(), "12 2".to_string()));
    }
    let (error, values) = run("power", "i8", [2, 3, 4], &integers("i8", &[3], &[-1, 2, 2]));
    assert_eq!(
        error,
        "ValueError: Integers to negative integer powers are not allowed."
    );
    assert_eq!(values, "81 4");
}

#[test]
fn elements_see_earlier_changes() {
    // The other operand is the array itself.
    let a = arange("i8", &[4]);
    let index = || vec![positions(&[1, 2, 3])];
    let front = view(&a, 0, &[3], &[1]);
    at("add", &a, index(), Some(&front)).unwrap();
    assert_eq!(show(a.raw().clone()), "<i8[4] 0 1 3 5");
    // An integer array that indexes itself.
    let a = array("p", &[3], &[1.0, 0.0, 1.0]);
    let itself = vec![IndexItem::Array(a.raw().clone())];
    at("add", &a, itself, Some(&array("p", &[], &[1.0]))).unwrap();
    assert_eq!(show(a.raw().clone()), "<i8[3] 2 2 1");
}

#[test]
fn errors() {
    let a = arange("f8", &[3]);
    let one = array("f8", &[], &[1.0]);
    let first = || vec![positions(&[0])];
    assert_eq!(
        show(at("add", &a, first(), None)),
        "ValueError: second operand needed for ufunc"
    );
    assert_eq!(
        show(at("negative", &a, first(), Some(&one))),
        "ValueError: second operand provided when ufunc is unary"
    );
    assert_eq!(
        show(at("modf", &a, first(), None)),
        "ValueError: Only single output ufuncs supported at this time"
    );
    assert_eq!(
        show(at("matmul", &a, first(), Some(&one))),
        "TypeError: matmul.at does not support ufunc with non-trivial signature: \
         matmul has signature (n?,k),(k,m?)->(n?,m?)."
    );
    assert_eq!(
        show(at("clip", &a, first(), Some(&one))),
        "ValueError: Only unary and binary ufuncs supported at this time"
    );
    assert_eq!(
        show(at("add", &a, vec![positions(&[3])], Some(&one))),
        "IndexError: index 3 is out of bounds for axis 0 with size 3"
    );
    assert_eq!(
        show(at("bitwise_and", &a, first(), Some(&one))),
        "TypeError: ufunc 'bitwise_and' not supported for the input types, and the \
         inputs could not be safely coerced to any supported types according to the \
         casting rule ''safe''"
    );
    let three = arange("f8", &[3]);
    assert_eq!(
        show(at("add", &a, vec![positions(&[0, 1])], Some(&three))),
        "ValueError: array is not broadcastable to correct shape"
    );
    // The dtype can be anything, as nothing checks the cast back.
    let numbers = arange("i8", &[3]);
    at("add", &numbers, first(), Some(&array("f8", &[], &[1.75]))).unwrap();
    assert_eq!(show(numbers), "<i8[3] 1 1 2");
}

#[test]
fn floating_point_errors_name_the_method_or_the_ufunc() {
    let a = array("f8", &[2], &[1.0, 1e300]);
    let zero = array("f8", &[], &[0.0]);
    let divide = || at("divide", &a, vec![positions(&[0])], Some(&zero));
    assert_eq!(
        warnings(divide),
        ["Runtime: divide by zero encountered in divide"]
    );
    let rows = view(&a, 0, &[1, 2], &[2, 1]);
    let divide = || at("divide", &rows, vec![positions(&[0])], Some(&zero));
    assert_eq!(
        warnings(divide),
        ["Runtime: divide by zero encountered in at"]
    );
    // An index that selects a single element counts as an array of indices.
    let nan = array("f8", &[], &[f64::NAN]);
    let maximum = || at("maximum", &a, vec![IndexItem::Integer(1)], Some(&nan));
    assert_eq!(
        warnings(maximum),
        ["Runtime: invalid value encountered in maximum"]
    );
    // A loop for maxima clears the flag that the cast before it has set.
    let half = array("f2", &[3], &[0.0; 3]);
    let large = array("i4", &[3], &[6.0, 1e6, 2.0]);
    let maximum = |index: &[isize]| at("maximum", &half, vec![positions(index)], Some(&large));
    assert_eq!(warnings(|| maximum(&[0, 1, 2])), [""; 0]);
    let single = view(&large, 1, &[1], &[1]);
    let maximum = || at("maximum", &half, vec![positions(&[0])], Some(&single));
    assert_eq!(warnings(maximum), ["Runtime: overflow encountered in at"]);
}
