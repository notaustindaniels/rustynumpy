//! Comparing whole arrays.

use np::{ArrayEqual, IsClose};
use rustynumpy as np;

#[test]
fn almost_equal() {
    let t = test!(almost_equal);
    let a = t.given("a = np.array([1.0, 1e-9, np.nan, np.inf, -np.inf, 1e10])");
    let b = t.given("b = np.array([1.00001, 0.0, np.nan, np.inf, np.inf, 1.00001e10])");
    t.check("np.isclose(a, b)", np::isclose(&a, &b, ()));
    t.check(
        "np.isclose(a, b, equal_nan=True)",
        np::isclose(&a, &b, IsClose::new().equal_nan(true)),
    );
    t.check(
        "np.isclose(a, b, 1e-6, 0)",
        np::isclose(&a, &b, IsClose::new().rtol(1e-6).atol(0)),
    );
    t.check("np.isclose(3, [3, 4])", np::isclose(3, [3, 4], ()));
    t.check(
        "np.isclose(np.array([-128], 'i1'), np.array([-128], 'i1'))",
        np::isclose(np::array(vec![-128i8]), np::array(vec![-128i8]), ()),
    );
    t.check("np.allclose(a, b)", np::allclose(&a, &b, ()));
    t.check(
        "np.allclose([1, 2], [1, 2 + 1e-9])",
        np::allclose([1, 2], [1.0, 2.0 + 1e-9], ()),
    );
    t.check("np.allclose(1j, [1j, 1e-12 + 1j])", {
        let i = np::complex128::new(0.0, 1.0);
        np::allclose(i, [i, np::complex128::new(1e-12, 1.0)], ())
    });
    t.fails(
        "np.isclose([1, 2], [1, 2, 3])",
        np::isclose([1, 2], [1, 2, 3], ()),
    );
    t.fails("np.isclose('a', 1)", np::isclose("a", 1, ()));
}

#[test]
fn equal() {
    let t = test!(equal);
    let gaps = t.given("gaps = np.array([1, np.nan])");
    t.check(
        "np.array_equal([1, 2], [1, 2])",
        np::array_equal([1, 2], [1, 2], ()),
    );
    t.check(
        "np.array_equal([1, 2], [[1, 2]])",
        np::array_equal([1, 2], [[1, 2]], ()),
    );
    t.check(
        "np.array_equal(gaps, gaps)",
        np::array_equal(&gaps, &gaps, ()),
    );
    t.check(
        "np.array_equal(gaps, gaps, equal_nan=True)",
        np::array_equal(&gaps, &gaps, ArrayEqual::new().equal_nan(true)),
    );
    t.check(
        "np.array_equal(['a'], [1])",
        np::array_equal(["a"], [1], ()),
    );
    t.check(
        "np.array_equiv([1, 2], [[1, 2], [1, 2]])",
        np::array_equiv([1, 2], [[1, 2], [1, 2]]),
    );
    t.check(
        "np.array_equiv([1, 2], [1, 2, 3])",
        np::array_equiv([1, 2], [1, 2, 3]),
    );
    t.check("np.array_equiv(1, 1)", np::array_equiv(1, 1));
}
