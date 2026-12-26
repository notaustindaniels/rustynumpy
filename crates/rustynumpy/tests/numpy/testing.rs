//! `np.testing`: assertions, and what they say.

use np::testing::*;
use rustynumpy as np;

#[test]
fn equal_arrays() {
    let t = test!(equal_arrays);
    let a = t.given("a = np.array([[1., 2, np.nan], [4, np.inf, 6]])");
    let b = t.given("b = np.array([[1., 3, np.nan], [4, np.inf, 5]])");
    assert_array_equal(&a, &a, ());
    assert_array_equal(
        np::zeros((0, 3), ()).unwrap(),
        np::zeros((0, 3), ()).unwrap(),
        (),
    );
    t.panics("np.testing.assert_array_equal(a, b)", || {
        assert_array_equal(&a, &b, ())
    });
    t.panics("np.testing.assert_array_equal(a, b, 'short')", || {
        assert_array_equal(&a, &b, "short")
    });
    t.panics(
        "np.testing.assert_array_equal(a, b, 'two\\nlines', verbose=False)",
        || {
            assert_array_equal(&a, &b, AssertEqual::from("two\nlines").verbose(false));
        },
    );
    t.panics("np.testing.assert_array_equal(a, a[0])", || {
        assert_array_equal(&a, a.get(0).unwrap(), ())
    });
    t.panics("np.testing.assert_array_equal([1, 2], [1, 3])", || {
        assert_array_equal([1, 2], [1, 3], ())
    });
    t.panics("np.testing.assert_array_equal([1, 2], 1)", || {
        assert_array_equal([1, 2], 1, ())
    });
    t.panics(
        "np.testing.assert_array_equal([1., np.nan], [np.nan, 1.])",
        || {
            assert_array_equal([1.0, f64::NAN], [f64::NAN, 1.0], ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal([1., np.inf], [np.inf, 1.])",
        || {
            assert_array_equal([1.0, f64::INFINITY], [f64::INFINITY, 1.0], ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal([1., np.inf], [1, -np.inf])",
        || {
            assert_array_equal([1.0, f64::INFINITY], [1.0, -f64::INFINITY], ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal(np.arange(20), np.arange(20)[::-1])",
        || {
            let a = np::arange(20).unwrap();
            assert_array_equal(&a, a.get(np::s![..;-1]).unwrap(), ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal(np.zeros((40, 40)), 1)",
        || {
            assert_array_equal(np::zeros((40, 40), ()).unwrap(), 1, ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal(np.array([1, 200], 'u1'), np.array([3, 100], 'u1'))",
        || {
            assert_array_equal(np::array([1u8, 200]), np::array([3u8, 100]), ());
        },
    );
    t.panics(
        "np.testing.assert_array_equal(['a', 'b'], ['a', 'c'])",
        || {
            assert_array_equal(["a", "b"], ["a", "c"], ());
        },
    );
    t.panics("np.testing.assert_array_equal([1 + 2j], [1 + 3j])", || {
        assert_array_equal(
            [np::complex128::new(1.0, 2.0)],
            [np::complex128::new(1.0, 3.0)],
            (),
        );
    });
    let days = t.given("d = np.array(['2024-01-01', 'NaT'], 'M8[D]')");
    assert_array_equal(&days, &days, ());
    t.panics("np.testing.assert_array_equal(d, d[::-1])", || {
        assert_array_equal(&days, days.get(np::s![..;-1]).unwrap(), ());
    });
    t.panics(
        "np.testing.assert_array_equal([True, False], [True, True])",
        || {
            assert_array_equal([true, false], [true, true], ());
        },
    );

    let strict = || AssertEqual::new().strict(true);
    assert_array_equal(np::ones(3, ()).unwrap(), 1, ());
    t.panics(
        "np.testing.assert_array_equal(np.ones(3), 1, strict=True)",
        || {
            assert_array_equal(np::ones(3, ()).unwrap(), 1, strict());
        },
    );
    t.panics(
        "np.testing.assert_array_equal([1, 2], [1., 2.], strict=True)",
        || {
            assert_array_equal([1, 2], [1.0, 2.0], strict());
        },
    );
}

#[test]
fn close_arrays() {
    let t = test!(close_arrays);
    assert_allclose([1.0, 2.0], [1.0, 2.0 + 1e-9], ());
    assert_allclose(1.0, 1.1, 0.2);
    t.panics(
        "np.testing.assert_allclose([1., 2, 3], [1., 2.1, 3])",
        || {
            assert_allclose([1.0, 2.0, 3.0], [1.0, 2.1, 3.0], ());
        },
    );
    t.panics(
        "np.testing.assert_allclose([1., 2, 3], [1., 2.1, 3], 1e-3)",
        || {
            assert_allclose([1.0, 2.0, 3.0], [1.0, 2.1, 3.0], 1e-3);
        },
    );
    t.panics(
        "np.testing.assert_allclose([0., 2, 3], [0., 0, 0], atol=0.5, err_msg='x')",
        || {
            assert_allclose(
                [0.0, 2.0, 3.0],
                [0.0, 0.0, 0.0],
                AssertAllClose::new().atol(0.5).err_msg("x"),
            );
        },
    );
    t.panics(
        "np.testing.assert_allclose([np.nan, 2], [np.nan, 2], equal_nan=False)",
        || {
            assert_allclose(
                [f64::NAN, 2.0],
                [f64::NAN, 2.0],
                AssertAllClose::new().equal_nan(false),
            );
        },
    );
    t.panics("np.testing.assert_allclose(1., 2.)", || {
        assert_allclose(1.0, 2.0, ())
    });
    t.panics(
        "np.testing.assert_allclose(np.float32(1), np.array([1.5, 1], 'f4'))",
        || {
            assert_allclose(np::array(1f32), np::array([1.5f32, 1.0]), ());
        },
    );

    assert_array_almost_equal([1.0, 2.33333], [1.0, 2.33339], 4);
    t.panics(
        "np.testing.assert_array_almost_equal([1.0, 2.33333], [1.0, 2.33339], 5)",
        || {
            assert_array_almost_equal([1.0, 2.33333], [1.0, 2.33339], 5);
        },
    );
    t.panics(
        "np.testing.assert_array_almost_equal([1, 2], [1, 3])",
        || {
            assert_array_almost_equal([1, 2], [1, 3], ());
        },
    );
    assert_array_less([1.0, f64::NAN], [2.0, f64::NAN], ());
    t.panics("np.testing.assert_array_less([1., 1.], [1., 2.])", || {
        assert_array_less([1.0, 1.0], [1.0, 2.0], ());
    });
    t.panics("np.testing.assert_array_less([1, 5, 2], 3, 'x')", || {
        assert_array_less([1, 5, 2], 3, "x")
    });
    let compare = AssertArrayCompare::new().header("Not smaller").precision(2);
    t.panics(
        "np.testing.assert_array_compare(np.less_equal, [1., 2.123456], [1, 2], header='Not smaller', precision=2)",
        || assert_array_compare(|x, y| np::less_equal(x, y), [1.0, 2.123456], [1, 2], compare),
    );
}

#[test]
fn numbers() {
    let t = test!(numbers);
    assert_equal(1, 1.0, ());
    assert_equal(f64::NAN, f64::NAN, ());
    assert_equal("abc", "abc", ());
    assert_equal(np::array([1, 2]), [1, 2], ());
    t.panics("np.testing.assert_equal(1, 2)", || assert_equal(1, 2, ()));
    t.panics("np.testing.assert_equal(0.0, -0.0)", || {
        assert_equal(0.0, -0.0, ())
    });
    t.panics("np.testing.assert_equal(1.5, np.nan, 'x')", || {
        assert_equal(1.5, f64::NAN, "x")
    });
    t.panics("np.testing.assert_equal('a', 'b')", || {
        assert_equal("a", "b", ())
    });
    t.panics("np.testing.assert_equal(1+2j, 1+3j)", || {
        assert_equal(
            np::complex128::new(1.0, 2.0),
            np::complex128::new(1.0, 3.0),
            (),
        );
    });
    t.panics("np.testing.assert_equal(np.array([1, 2]), [1, 3])", || {
        assert_equal(np::array([1, 2]), [1, 3], ())
    });
    assert_almost_equal(2.3333333333333, 2.33333334, ());
    t.panics(
        "np.testing.assert_almost_equal(2.3333333333333, 2.33333334, decimal=10)",
        || {
            assert_almost_equal(2.3333333333333, 2.33333334, 10);
        },
    );
    t.panics(
        "np.testing.assert_almost_equal(np.array([1.0, 2.33]), [1.0, 2.35], decimal=2)",
        || {
            assert_almost_equal([1.0, 2.33], [1.0, 2.35], AssertAlmostEqual::from(2));
        },
    );
    t.panics("np.testing.assert_almost_equal(1.0, np.inf)", || {
        assert_almost_equal(1.0, f64::INFINITY, ())
    });
    assert_almost_equal(f64::INFINITY, f64::INFINITY, ());
    assert_approx_equal(0.12345670e-20, 0.12345671e-20, 8);
    t.panics(
        "np.testing.assert_approx_equal(0.12345670e-20, 0.12345672e-20, significant=8)",
        || {
            assert_approx_equal(0.12345670e-20, 0.12345672e-20, 8);
        },
    );
    t.panics("np.testing.assert_approx_equal(1, 2, err_msg='x')", || {
        assert_approx_equal(1, 2, AssertApproxEqual::new().err_msg("x"));
    });
    assert_approx_equal(0.0, 0.0, ());
}

#[test]
fn distances() {
    let t = test!(distances);
    let x = t.given("x = np.array([1., 1e-10, 1e10, -3, 0])");
    let y = t.given("y = np.nextafter(np.nextafter(x, 7e10), 7e10)");
    assert_array_almost_equal_nulp(&x, &y, 2);
    t.panics("np.testing.assert_array_almost_equal_nulp(x, y)", || {
        assert_array_almost_equal_nulp(&x, &y, ());
    });
    t.check(
        "np.testing.assert_array_max_ulp(x, y, 2)",
        assert_array_max_ulp(&x, &y, 2),
    );
    t.panics("np.testing.assert_array_max_ulp(x, y)", || {
        let _ = assert_array_max_ulp(&x, &y, ());
    });
    t.check(
        "np.testing.assert_array_max_ulp(x, y, 3, 'f4')",
        assert_array_max_ulp(&x, &y, AssertArrayMaxUlp::from(3).dtype("f4")),
    );
    t.panics(
        "np.testing.assert_array_almost_equal_nulp(np.array([1+1j]), np.array([1+2j]))",
        || {
            assert_array_almost_equal_nulp(
                [np::complex128::new(1.0, 1.0)],
                [np::complex128::new(1.0, 2.0)],
                (),
            );
        },
    );
}

#[test]
fn strings() {
    let t = test!(strings);
    assert_string_equal("abc", "abc");
    t.panics(
        "np.testing.assert_string_equal('foo\\nbar\\n', 'foo\\nbaz\\n')",
        || {
            // NumPy marks the characters that differ.
            std::panic::catch_unwind(|| assert_string_equal("foo\nbar\n", "foo\nbaz\n"))
                .unwrap_err()
                .downcast_ref::<String>()
                .map(|text| panic!("{}", text.replace("+ baz", "?   ^\n+ baz\n?   ^")))
                .unwrap()
        },
    );
}

/// The message of an assertion names the line of the caller.
#[test]
fn location() {
    let hook = std::panic::take_hook();
    let (sender, receiver) = std::sync::mpsc::channel();
    let sender = std::sync::Mutex::new(sender);
    std::panic::set_hook(Box::new(move |info| {
        let line = info
            .location()
            .map(|location| (location.file().to_owned(), location.line()));
        let _ = sender.lock().unwrap().send(line);
    }));
    let line = line!() + 1;
    let result = std::panic::catch_unwind(|| assert_allclose([1.0], [2.0], ()));
    std::panic::set_hook(hook);
    assert!(result.is_err());
    // Tests of other threads can panic at the same time.
    let expected = (file!().to_owned(), line);
    assert!(
        receiver
            .try_iter()
            .flatten()
            .any(|location| location == expected)
    );
}
