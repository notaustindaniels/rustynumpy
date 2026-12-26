//! Functions with complex results where there are no real ones.

use np::emath;
use rustynumpy as np;

#[test]
fn roots_and_logarithms() {
    let t = test!(roots_and_logarithms);
    let negative = t.given("negative = np.array([-4.0, 0, 2.5])");
    let positive = t.given("positive = np.array([1, 4, 10], dtype='i2')");
    let small = t.given("small = np.array([-1, 5], dtype='i2')");
    let single = t.given("single = np.array([-1, 5], dtype='f4')");
    let swapped = t.given("swapped = np.array([-1, 5], dtype='>f4')");
    let complex = t.given("complex = np.array([-1, 5j, 1 + 1j, np.nan], dtype='F')");
    let whole = t.given("whole = np.arange(-3, 3)");
    t.check("np.emath.sqrt(negative)", emath::sqrt(&negative));
    t.check("np.emath.sqrt(positive)", emath::sqrt(&positive));
    t.check("np.emath.sqrt(small)", emath::sqrt(&small));
    t.check("np.emath.sqrt(single)", emath::sqrt(&single));
    t.check("np.emath.sqrt(swapped)", emath::sqrt(&swapped));
    t.check("np.emath.sqrt(complex)", emath::sqrt(&complex));
    t.check("np.emath.sqrt(whole)", emath::sqrt(&whole));
    t.check("np.emath.sqrt(-1)", emath::sqrt(-1));
    t.check("np.emath.sqrt(4.0)", emath::sqrt(4.0));
    t.check("np.emath.sqrt([True, False])", emath::sqrt([true, false]));
    t.check("np.emath.sqrt([])", emath::sqrt([0.0; 0]));
    t.check(
        "np.emath.sqrt(np.array([-1.0], dtype='g')).astype('D')",
        emath::sqrt(np::array([-1.0]).astype("g").unwrap())
            .unwrap()
            .astype("D"),
    );
    t.check("np.emath.log(negative)", emath::log(&negative));
    t.check("np.emath.log(positive)", emath::log(&positive));
    t.check("np.emath.log(small)", emath::log(&small));
    t.check("np.emath.log2(negative)", emath::log2(&negative));
    t.check("np.emath.log2(positive)", emath::log2(&positive));
    t.check("np.emath.log10(negative)", emath::log10(&negative));
    t.check("np.emath.log10(single)", emath::log10(&single));
    t.check("np.emath.logn(2, [4, 8])", emath::logn(2, [4, 8]));
    t.check("np.emath.logn(2, [-4, -8, 8])", emath::logn(2, [-4, -8, 8]));
    t.check("np.emath.logn(-3, [4.0, 8])", emath::logn(-3, [4.0, 8.0]));
    let text = t.given("text = np.array(['a'])");
    t.fails("np.emath.sqrt(text)", emath::sqrt(&text));
}

#[test]
fn powers() {
    let t = test!(powers);
    let single = t.given("single = np.array([1, 5], dtype='f4')");
    t.check("np.emath.power([2, 4], 2)", emath::power([2, 4], 2));
    t.check("np.emath.power([2, 4], -2)", emath::power([2, 4], -2));
    t.check("np.emath.power([-2, 4], 2)", emath::power([-2, 4], 2));
    t.check("np.emath.power(-8, 1 / 3)", emath::power(-8, 1.0 / 3.0));
    t.check("np.emath.power(single, 2.0)", emath::power(&single, 2.0));
    t.check("np.emath.power(single, -1)", emath::power(&single, -1));
    t.check(
        "np.emath.power([2, 4], [[2, 4], [-1, 0]])",
        emath::power([2, 4], [[2, 4], [-1, 0]]),
    );
    t.fails(
        "np.emath.power([1, 2], [1, 2, 3])",
        emath::power([1, 2], [1, 2, 3]),
    );
}

#[test]
fn angles() {
    let t = test!(angles);
    let inside = t.given("inside = np.array([-1.0, -0.5, 0, 0.3, 1])");
    let outside = t.given("outside = np.array([-2.0, 0.5, 3], dtype='f4')");
    t.check("np.emath.arccos(inside)", emath::arccos(&inside));
    t.check("np.emath.arccos(outside)", emath::arccos(&outside));
    t.check("np.emath.arccos(2)", emath::arccos(2));
    t.check("np.emath.arcsin(inside)", emath::arcsin(&inside));
    t.check("np.emath.arcsin(outside)", emath::arcsin(&outside));
    t.check("np.emath.arctanh(inside)", emath::arctanh(&inside));
    t.check("np.emath.arctanh(outside)", emath::arctanh(&outside));
    t.check("np.emath.arctanh([1, 0])", emath::arctanh([1, 0]));
    t.check("np.emath.arctanh(np.nan)", emath::arctanh(np::nan));
}
