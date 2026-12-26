//! What only Rust has: panics at the line of the caller, conversions to [`Item`], causes.

use std::collections::BTreeMap;
use std::error::Error as _;
use std::sync::Mutex;

use rustynumpy_core::{DType, ErrorKind, NdArray, Scalar, bail, c128};
use rustynumpy_lib::testing::*;

/// Line and text of the panic of `f`.
fn panic_of(f: impl FnOnce()) -> (u32, String) {
    static HOOK: Mutex<()> = Mutex::new(());
    static PANIC: Mutex<Option<(std::thread::ThreadId, u32)>> = Mutex::new(None);
    let _guard = HOOK.lock().unwrap();
    let previous = std::sync::Arc::new(std::panic::take_hook());
    let hook = previous.clone();
    let this = std::thread::current().id();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().id() == this {
            *PANIC.lock().unwrap() = info.location().map(|at| (this, at.line()));
        } else {
            hook(info);
        }
    }));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(Box::new(move |info| previous(info)));
    let Err(text) = result else { return (0, "no panic".to_owned()) };
    let text = text.downcast::<String>().unwrap();
    (PANIC.lock().unwrap().take().map_or(0, |at| at.1), *text)
}

#[test]
#[rustfmt::skip]
fn panics() {
    let here = line!();
    let checks: Vec<(Box<dyn FnOnce()>, &str)> = vec![
        (Box::new(|| assert_(false, "text")), "text"),
        (Box::new(|| assert_equal(1, 2)), "\nItems are not equal:\n ACTUAL: 1\n DESIRED: 2"),
        (Box::new(|| assert_equal_with(1, 2, &EqualOpts { verbose: false, ..Default::default() })), "\nItems are not equal:"),
        (Box::new(|| assert_almost_equal("a", 2)), "TypeError: unsupported operand type(s) for -: 'int' and 'str'"),
        (Box::new(|| assert_almost_equal_with(1, 3, &AlmostEqualOpts { decimal: 0, err_msg: "x".into(), verbose: false, ..Default::default() })), "\nArrays are not almost equal to 0 decimals x"),
        (Box::new(|| assert_approx_equal("a", 2)), "ValueError: could not convert string to float: 'a'"),
        (Box::new(|| assert_approx_equal_with(1, 2, &ApproxEqualOpts { verbose: false, ..Default::default() })), "\nItems are not equal to 7 significant digits:"),
        (Box::new(|| assert_array_equal([1, 2], [1])), "\nArrays are not equal\n\n(shapes (2,), (1,) mismatch)\n ACTUAL: array([1, 2], dtype=int32)\n DESIRED: array([1], dtype=int32)"),
        (Box::new(|| assert_array_equal_with([1], [2], &EqualOpts { verbose: false, ..Default::default() })), "\nArrays are not equal\n\nMismatched elements: 1 / 1 (100%)\nMismatch at index:\n [0]: 1 (ACTUAL), 2 (DESIRED)\nMax absolute difference among violations: 1\nMax relative difference among violations: 0.5"),
        (Box::new(|| assert_array_less(1.0, [1.0])), "\nArrays are not strictly ordered `x < y`\n\nMismatched elements: 1 / 1 (100%)\nMismatch at index:\n [0]: 1.0 (x), 1.0 (y)\nMax absolute difference among violations: 0.\nMax relative difference among violations: 0.\n x: array(1.)\n y: array([1.])"),
        (Box::new(|| assert_array_less_with(2.0, [f64::NAN], &<_>::default())), "\nArrays are not strictly ordered `x < y`\n\nnan location mismatch:\n x: array(2.)\n y: array([nan])"),
        (Box::new(|| assert_array_almost_equal([1.0], [2.0, 3.0])), "\nArrays are not almost equal to 6 decimals\n\n(shapes (1,), (2,) mismatch)\n ACTUAL: array([1.])\n DESIRED: array([2., 3.])"),
        (Box::new(|| assert_array_almost_equal_with([1.0], [2.0, 3.0], &ArrayAlmostEqualOpts { decimal: 2, verbose: false, ..Default::default() })), "\nArrays are not almost equal to 2 decimals\n\n(shapes (1,), (2,) mismatch)"),
        (Box::new(|| assert_allclose([1.0], [2.0, 3.0])), "\nNot equal to tolerance rtol=1e-07, atol=0\n\n(shapes (1,), (2,) mismatch)\n ACTUAL: array([1.])\n DESIRED: array([2., 3.])"),
        (Box::new(|| assert_allclose_with([1.0], [1.0f32], &AllcloseOpts { verbose: false, strict: true, ..Default::default() })), "\nNot equal to tolerance rtol=1e-07, atol=0\n\n(dtypes float64, float32 mismatch)"),
        (Box::new(|| assert_array_compare(|x, _| x.all(None), [0], [1])), "\n\n\nMismatched elements: 1 / 1 (100%)\nMax absolute difference among violations: 1\nMax relative difference among violations: 1.\n ACTUAL: array([0], dtype=int32)\n DESIRED: array([1], dtype=int32)"),
        (Box::new(|| assert_array_compare_with(|_, _| bail!(Value, "no"), [0], [1], &ArrayCompareOpts { verbose: false, ..Default::default() })), "ValueError: \nerror during assertion:\n\nTraceback (most recent call last):\nValueError: no\n\n\n"),
        (Box::new(|| assert_array_almost_equal_nulp([1.0], [2.0], 1)), "Arrays are not equal to 1 ULP (max is 4.5036e+15)"),
        (Box::new(|| drop(assert_array_max_ulp([1.0], [2.0]))), "Arrays are not almost equal up to 1 ULP (max difference is 4.5036e+15 ULP)"),
        (Box::new(|| drop(assert_array_max_ulp_with([1.0], [2.0], &ArrayMaxUlpOpts { dtype: Some(DType::F32), ..Default::default() }))), "Arrays are not almost equal up to 1 ULP (max difference is 8.38861e+06 ULP)"),
        (Box::new(|| assert_string_equal("a", "b")), "Differences in strings:\n- a+ b"),
        (Box::new(|| print_assert_equal("Test", 1, 2)), "Test failed\nACTUAL: \n1\nDESIRED: \n2\n"),
        (Box::new(|| drop(assert_raises(ErrorKind::Value, || Ok(1)))), "ValueError not raised by <lambda>"),
        (Box::new(|| drop(assert_raises_regex(ErrorKind::Value, "a", || -> rustynumpy_core::Result<()> { bail!(Type, "b") }))), "TypeError: b"),
        (Box::new(|| assert_warns(rustynumpy_core::warnings::Category::User, || Ok(()))), "No warning raised when calling <lambda>"),
        (Box::new(|| assert_no_warnings(|| rustynumpy_core::warnings::warn(rustynumpy_core::warnings::Category::User, "w"))), "Got warnings when calling <lambda>: [UserWarning('w')]"),
    ];
    for (i, (check, expected)) in checks.into_iter().enumerate() {
        assert_eq!(panic_of(check), (here + 2 + i as u32, expected.to_owned()));
    }
}

#[test]
fn items() {
    let array = NdArray::from_vec(vec![1, 2]);
    let dict = BTreeMap::from([("b", 1), ("a", 2)]);
    let items: Vec<Item> = vec![
        ().into(),
        None::<i32>.into(),
        Some(1u8).into(),
        true.into(),
        (1i64, 2isize, 3usize).into(),
        (1.5f32, 1.5, c128::new(0.0, 1.0), 'a', String::from("b")).into(),
        (&array,).into(),
        dict.into(),
        DType::F32.into(),
        Scalar::Bytes(b"x".to_vec()).into(),
        Item::Bytes(b"x".to_vec()),
        vec![[1, 2], [3, 4]].into(),
        (&[1, 2][..]).into(),
    ];
    let expected = "\nItems are not equal:
 0: None
 1: None
 2: np.uint8(1)
 3: True
 4: (1, 2, 3)
 5: (np.float32(1.5), 1.5, 1j, 'a', 'b')
 6: (array([1, 2], dtype=int32),)
 7: {'a': 2, 'b': 1}
 8: dtype('float32')
 9: np.bytes_(b'x')
 10: b'x'
 11: [[1, 2], [3, 4]]
 12: [1, 2]";
    let names = (0..items.len()).map(|i| i.to_string()).collect();
    let opts = BuildErrMsgOpts { names, ..Default::default() };
    assert_eq!(build_err_msg_with(&items, "", &opts).unwrap(), expected);
}

/// The error of a comparison is the cause of the one that shows the arrays.
#[test]
fn causes() {
    let error = check_array_compare(|_, _| bail!(LinAlg, "singular"), [1.0], [2.0]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Value);
    let cause = error.source().unwrap().downcast_ref::<rustynumpy_core::Error>().unwrap();
    assert_eq!(cause.kind(), ErrorKind::LinAlg);
}
