//! Mathematical functions that are no ufuncs.

use np::{Accumulate, Diff, axis};
use rustynumpy as np;

#[test]
fn limits() {
    let t = test!(limits);
    let a = t.given("a = np.array([-100, -1, 0, 1, 100], 'i1')");
    t.check("np.clip(a, -1, 1)", np::clip(&a, -1, 1));
    t.check("np.clip(a, None, 1)", np::clip(&a, None, 1));
    t.check("a.clip(0, None)", a.clip(0, None));
    t.check("np.clip(a, None, None)", np::clip(&a, None, None));
    t.check("np.clip(a, -1000, 1000)", np::clip(&a, -1000, 1000));
    t.fails("np.clip(a, 1000, None)", np::clip(&a, 1000, None));
    t.check("np.clip(a, 0.5, 2)", np::clip(&a, 0.5, 2));
    t.check("np.clip(a, [-5] * 5, a + 1)", np::clip(&a, [-5; 5], &a + 1));
    t.check(
        "np.clip([1.5, np.nan], 0, 1)",
        np::clip([1.5, f64::NAN], 0, 1),
    );
    t.fails("np.clip(a, [1, 2], 3)", np::clip(&a, [1, 2], 3));
}

#[test]
fn rounding() {
    let t = test!(rounding);
    let a = t.given("a = rng.normal(size=(3, 4)) * 1000");
    t.check("np.round(a)", np::round(&a, ()));
    t.check("a.round(2)", a.round(2));
    t.check("np.around(a, -2)", np::around(&a, -2));
    t.check(
        "np.round(a.astype('f4'), 1)",
        np::round(a.astype("f4").unwrap(), 1),
    );
    t.check(
        "np.round(a.astype('f2'), 1)",
        np::round(a.astype("f2").unwrap(), 1),
    );
    t.check("np.round([15, 25, 149], -1)", np::round([15, 25, 149], -1));
    t.check("np.round([15, 25, 149], 3)", np::round([15, 25, 149], 3));
    t.check("np.round([15, 250], -12)", np::round([15, 250], -12));
    t.check(
        "np.round(56294995342131.5, 3)",
        np::round(56294995342131.5, 3),
    );
    t.check(
        "np.round([0.5, 1.5, -2.5])",
        np::round([0.5, 1.5, -2.5], ()),
    );
    t.check("np.round([True])", np::round([true], ()));
    let z = t.given("z = np.array([1.256 - 2.345j, np.inf + 0.5j])");
    t.check("np.round(z, 2)", np::round(&z, 2));
    t.fails("np.round(np.array(['a']))", np::round(["a"], ()));
}

#[test]
fn accumulating() {
    let t = test!(accumulating);
    let a = t.given("a = rng.integers(-50, 50, size=(3, 4), dtype='i1')");
    t.check("np.cumsum(a)", np::cumsum(&a, ()));
    t.check("a.cumsum(1)", a.cumsum(1));
    t.check(
        "np.cumsum(a, 0, dtype='f4')",
        np::cumsum(&a, Accumulate::new().axis(0).dtype("f4")),
    );
    t.check("np.cumprod(a, -1)", np::cumprod(&a, -1));
    t.check("np.cumsum(5)", np::cumsum(5, ()));
    t.fails("np.cumsum(a, 2)", np::cumsum(&a, 2));
    t.check("np.ptp(a, 0)", np::ptp(&a, 0));
    t.check("np.ptp(a)", np::ptp(&a, ()));
    t.check(
        "np.count_nonzero(a > 0)",
        np::count_nonzero(a.greater(0), ()),
    );
    t.check(
        "np.count_nonzero(a, axis=1, keepdims=True)",
        np::count_nonzero(&a, axis(1).keepdims(true)),
    );
    t.check(
        "np.count_nonzero(np.array(['', 'a']), axis=0)",
        np::count_nonzero(["", "a"], 0),
    );
}

#[test]
fn differences() {
    let t = test!(differences);
    let a = t.given("a = rng.integers(0, 100, size=(3, 5))");
    t.check("np.diff(a)", np::diff(&a, ()));
    t.check("np.diff(a, 2)", np::diff(&a, 2));
    t.check("np.diff(a, axis=0)", np::diff(&a, Diff::new().axis(0)));
    t.check("np.diff(a, 0)", np::diff(&a, 0));
    t.check("np.diff(a, 9)", np::diff(&a, 9));
    t.check(
        "np.diff(a, prepend=0, append=[[1.5]] * 3)",
        np::diff(&a, Diff::new().prepend(0).append([[1.5]; 3])),
    );
    t.check("np.diff(a > 50)", np::diff(a.greater(50), ()));
    t.fails("np.diff(a, -1)", np::diff(&a, -1));
    t.fails("np.diff(5)", np::diff(5, ()));
    let days = t.given("days = np.array(['2024-02-28', '2024-03-01'], 'M8[D]')");
    t.check("np.diff(days)", np::diff(&days, ()));
}
