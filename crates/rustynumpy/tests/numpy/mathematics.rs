//! Mathematical functions that are no ufuncs.

use np::{Accumulate, Cumulative, Diff, Ediff1d, Gradient, Interp, Trapezoid, Unwrap, axis};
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

#[test]
fn gradients_along_one_axis() {
    let t = test!(gradients_along_one_axis);
    let f = t.given("f = rng.normal(size=8)");
    let x = t.given("x = np.cumsum(rng.uniform(0.5, 2, size=8))");
    let table = t.given("table = rng.normal(size=(4, 8, 3))");
    let second_order = |options: Gradient| options.edge_order(2);
    t.check("np.gradient(f)", np::gradient(&f, ()));
    t.check("np.gradient(f, 2)", np::gradient(&f, 2));
    t.check("np.gradient(f, x)", np::gradient(&f, &x));
    t.check(
        "np.gradient(f, edge_order=2)",
        np::gradient(&f, second_order(Gradient::new())),
    );
    t.check(
        "np.gradient(f, 0.5, edge_order=2)",
        np::gradient(&f, second_order(Gradient::new().spacing(0.5))),
    );
    t.check(
        "np.gradient(f, x, edge_order=2)",
        np::gradient(&f, second_order(Gradient::new().spacing(&x))),
    );
    t.check(
        "np.gradient(f, np.arange(8) * 3)",
        np::gradient(&f, np::arange(8).unwrap() * 3),
    );
    t.check(
        "np.gradient(table, x, axis=1)",
        np::gradient(&table, Gradient::new().spacing(&x).axis(1)),
    );
    t.check(
        "np.gradient(table, x, axis=1, edge_order=2)",
        np::gradient(&table, second_order(Gradient::new().spacing(&x).axis(1))),
    );
    t.check(
        "np.gradient(table, axis=-1)",
        np::gradient(&table, Gradient::new().axis(-1)),
    );
    let single = f.astype("f4").unwrap();
    t.check("np.gradient(f.astype('f4'))", np::gradient(&single, ()));
    t.check("np.gradient(f.astype('f4'), 2)", np::gradient(&single, 2));
    t.check(
        "np.gradient(f.astype('f4'), 0.1, edge_order=2)",
        np::gradient(&single, second_order(Gradient::new().spacing(0.1))),
    );
    t.check("np.gradient(f.astype('f4'), x)", np::gradient(&single, &x));
    t.check(
        "np.gradient(f * 1j)",
        np::gradient(t.given("z = f * 1j"), ()),
    );
    t.check(
        "np.gradient([1, 4, 9, 16])",
        np::gradient([1, 4, 9, 16], ()),
    );
    t.check(
        "np.gradient(np.array([0, 200, 50], 'u1'))",
        np::gradient([0u8, 200, 50], ()),
    );
    t.check("np.gradient([1, 4])", np::gradient([1, 4], ()));
    let days = t.given("days = np.array(['2024-01-01', '2024-01-05', '2024-02-01'], 'M8[D]')");
    t.check("np.gradient(days)", np::gradient(&days, ()));
    let steps = t.given("steps = np.array([1, 5, 30, 32], 'm8[s]')");
    t.check("np.gradient(steps)", np::gradient(&steps, ()));

    t.fails(
        "np.gradient(f[:3], days)",
        np::gradient(f.get(..3).unwrap(), &days),
    );
    t.fails("np.gradient([1])", np::gradient([1], ()));
    t.fails(
        "np.gradient([1, 2], edge_order=2)",
        np::gradient([1, 2], second_order(Gradient::new())),
    );
    t.fails(
        "np.gradient(f, edge_order=3)",
        np::gradient(&f, Gradient::new().edge_order(3)),
    );
    t.fails("np.gradient(f, [1, 2])", np::gradient(&f, [1, 2]));
    t.fails("np.gradient(f, [[1, 2]])", np::gradient(&f, [[1, 2]]));
    t.fails("np.gradient(f, 1, 2)", np::gradient(&f, (1, 2)));
    t.fails(
        "np.gradient(f, axis=1)",
        np::gradient(&f, Gradient::new().axis(1)),
    );
    let error = np::gradient(&table, ()).unwrap_err();
    assert_eq!(error.kind(), np::ErrorKind::Type);
    assert!(error.message().contains("np::gradients"));
}

#[test]
fn gradients_along_several_axes() {
    let t = test!(gradients_along_several_axes);
    let f = t.given("f = rng.normal(size=(4, 5, 3))");
    let x = t.given("x = np.array([0, 1, 1.5, 4, 5])");
    t.check("np.gradient(f)", np::gradients(&f, ()));
    t.check("np.gradient(f, 2)", np::gradients(&f, 2));
    t.check("np.gradient(f, 2, x, 0.5)", np::gradients(&f, (2, &x, 0.5)));
    t.check(
        "np.gradient(f, 2, x, axis=(2, 1), edge_order=2)",
        np::gradients(
            &f,
            Gradient::new().spacing((2, &x)).axis((2, 1)).edge_order(2),
        ),
    );
    t.fails("np.gradient(f, 1, 2)", np::gradients(&f, (1, 2)));
    t.fails("np.gradient(f, x)", np::gradients(&f, &x));
    t.fails(
        "np.gradient(f, axis=(0, 0))",
        np::gradients(&f, Gradient::new().axis((0, 0))),
    );
}

#[test]
fn integrals() {
    let t = test!(integrals);
    let y = t.given("y = rng.normal(size=(4, 5))");
    let x = t.given("x = np.cumsum(rng.uniform(size=5))");
    t.check("np.trapezoid(y)", np::trapezoid(&y, ()));
    t.check("np.trapezoid(y, x)", np::trapezoid(&y, &x));
    t.check(
        "np.trapezoid(y, dx=0.5, axis=0)",
        np::trapezoid(&y, Trapezoid::new().dx(0.5).axis(0)),
    );
    t.check(
        "np.trapezoid(y, [0, 1, 5, 6], axis=0)",
        np::trapezoid(&y, Trapezoid::new().x([0, 1, 5, 6]).axis(0)),
    );
    t.check(
        "np.trapezoid(y, y * 2, axis=0)",
        np::trapezoid(&y, Trapezoid::new().x(&y * 2).axis(0)),
    );
    t.check(
        "np.trapezoid(y.astype('f4'), dx=0.1)",
        np::trapezoid(y.astype("f4").unwrap(), Trapezoid::new().dx(0.1)),
    );
    t.check("np.trapezoid([1, 2, 3])", np::trapezoid([1, 2, 3], ()));
    t.check("np.trapezoid([5])", np::trapezoid([5], ()));
    t.check(
        "np.trapezoid([1, 2, 3], [1j, 2, 3])",
        np::trapezoid([1, 2, 3], t.given("c = np.array([1j, 2, 3])")),
    );
    t.fails_with(
        "np.trapezoid(y, axis=2)",
        np::trapezoid(&y, Trapezoid::new().axis(2)),
        "AxisError: axis 2 is out of bounds for array of dimension 2",
    );
    t.check("np.trapezoid(y, [1, 4])", np::trapezoid(&y, [1, 4]));
    t.fails("np.trapezoid(y, [1, 2, 3])", np::trapezoid(&y, [1, 2, 3]));
    t.fails_with(
        "np.trapezoid(3)",
        np::trapezoid(3, ()),
        "AxisError: axis -1 is out of bounds for array of dimension 0",
    );
}

#[test]
fn interpolation() {
    let t = test!(interpolation);
    let x = t.given("x = rng.uniform(-1, 6, size=(3, 4))");
    let xp = t.given("xp = np.array([0, 1, 2.5, 5])");
    let fp = t.given("fp = rng.normal(size=4)");
    let z = t.given("z = fp + 1j * fp[::-1]");
    t.check("np.interp(x, xp, fp)", np::interp(&x, &xp, &fp, ()));
    t.check("np.interp(x, xp, fp, 7)", np::interp(&x, &xp, &fp, 7));
    t.check(
        "np.interp(x, xp, fp, left=-9, right=9.5)",
        np::interp(&x, &xp, &fp, Interp::new().left(-9).right(9.5)),
    );
    t.check(
        "np.interp(x, xp, fp, period=4)",
        np::interp(&x, &xp, &fp, Interp::new().period(4)),
    );
    t.check(
        "np.interp(x, xp, fp, period=-4, left=3)",
        np::interp(&x, &xp, &fp, Interp::new().period(-4).left(3)),
    );
    t.check("np.interp(2, xp, fp)", np::interp(2, &xp, &fp, ()));
    t.check("np.interp(x, xp, z)", np::interp(&x, &xp, &z, ()));
    t.check(
        "np.interp(x, xp, z, left=2, right=1j)",
        np::interp(
            &x,
            &xp,
            &z,
            Interp::new().left(2).right(np::complex128::new(0.0, 1.0)),
        ),
    );
    t.check(
        "np.interp(x, xp, z, period=4)",
        np::interp(&x, &xp, &z, Interp::new().period(4)),
    );
    t.check(
        "np.interp([1, 2, np.nan], [0, 4], [1, 9])",
        np::interp([1.0, 2.0, np::nan], [0, 4], [1, 9], ()),
    );
    t.check(
        "np.interp(np.float32(1.5), xp, fp.astype('f4'))",
        np::interp(1.5f32, &xp, fp.astype("f4").unwrap(), ()),
    );
    let none = np::zeros(0, ()).unwrap();
    t.check("np.interp([], xp, fp)", np::interp(&none, &xp, &fp, ()));
    t.fails("np.interp(x, [], [])", np::interp(&x, &none, &none, ()));
    t.fails("np.interp(x, xp, [1, 2])", np::interp(&x, &xp, [1, 2], ()));
    t.fails(
        "np.interp(x, xp, fp, period=0)",
        np::interp(&x, &xp, &fp, Interp::new().period(0)),
    );
    t.fails(
        "np.interp(x, xp, [1, 2], period=2)",
        np::interp(&x, &xp, [1, 2], Interp::new().period(2)),
    );
    t.fails(
        "np.interp(x, [xp], fp, period=2)",
        np::interp(
            &x,
            xp.get((np::newaxis,)).unwrap(),
            &fp,
            Interp::new().period(2),
        ),
    );
}

#[test]
fn angles() {
    let t = test!(angles);
    let phases = t.given("phases = rng.uniform(-3, 20, size=(3, 6))");
    t.check("np.unwrap(phases)", np::unwrap(&phases, ()));
    t.check("np.unwrap(phases, 5)", np::unwrap(&phases, 5));
    t.check("np.unwrap(phases, 1)", np::unwrap(&phases, 1));
    t.check(
        "np.unwrap(phases, axis=0)",
        np::unwrap(&phases, Unwrap::new().axis(0)),
    );
    t.check(
        "np.unwrap(phases, period=5)",
        np::unwrap(&phases, Unwrap::new().period(5)),
    );
    t.check(
        "np.unwrap(phases.astype('f4'))",
        np::unwrap(phases.astype("f4").unwrap(), ()),
    );
    let i = t.given("i = rng.integers(0, 40, size=20)");
    t.check(
        "np.unwrap(i, period=7)",
        np::unwrap(&i, Unwrap::new().period(7)),
    );
    t.check(
        "np.unwrap(i, period=8)",
        np::unwrap(&i, Unwrap::new().period(8)),
    );
    t.check(
        "np.unwrap(i.astype('i2'), period=8)",
        np::unwrap(i.astype("i2").unwrap(), Unwrap::new().period(8)),
    );
    t.check(
        "np.unwrap(i, period=8, discont=6)",
        np::unwrap(&i, Unwrap::new().period(8).discont(6)),
    );
    t.check("np.unwrap(i)", np::unwrap(&i, ()));
    t.check("np.unwrap([])", np::unwrap(np::zeros(0, ()).unwrap(), ()));
    t.fails("np.unwrap(3)", np::unwrap(3, ()));
    t.fails(
        "np.unwrap(i, axis=1)",
        np::unwrap(&i, Unwrap::new().axis(1)),
    );

    let z = t.given("z = rng.normal(size=5) + 1j * rng.normal(size=5)");
    t.check("np.angle(z)", np::angle(&z, ()));
    t.check("np.angle(z, True)", np::angle(&z, true));
    t.check(
        "np.angle(z.astype('c8'), True)",
        np::angle(z.astype("c8").unwrap(), true),
    );
    t.check("np.angle([1, -1, 0])", np::angle([1, -1, 0], ()));
    t.check("np.angle(-2.0, deg=True)", np::angle(-2.0, true));
}

#[test]
fn special_functions() {
    let t = test!(special_functions);
    let x = t.given("x = np.concatenate([rng.normal(size=20) * 12, [0, 8, -8]])");
    t.check("np.sinc(x)", np::sinc(&x));
    t.check("np.sinc(x.astype('f4'))", np::sinc(x.astype("f4").unwrap()));
    t.check("np.sinc(x.astype('f2'))", np::sinc(x.astype("f2").unwrap()));
    t.check("np.sinc([0, 1, 2])", np::sinc([0, 1, 2]));
    t.check("np.sinc(0)", np::sinc(0));
    t.check("np.sinc(x * 0.1j)", np::sinc(t.given("z = x * 0.1j")));
    t.check("np.i0(x)", np::i0(&x));
    t.check("np.i0(x.astype('f4'))", np::i0(x.astype("f4").unwrap()));
    t.check("np.i0([0, 1, 20])", np::i0([0, 1, 20]));
    t.check("np.i0(9.5)", np::i0(9.5));
    t.check("np.i0([np.nan, np.inf])", np::i0([np::nan, np::inf]));
    t.check(
        "np.i0(np.zeros((0, 2)))",
        np::i0(np::zeros((0, 2), ()).unwrap()),
    );
    t.fails("np.i0(x * 0.1j)", np::i0(t.given("z = x * 0.1j")));
}

#[test]
fn differences_of_flat_arrays() {
    let t = test!(differences_of_flat_arrays);
    let a = t.given("a = rng.integers(0, 50, size=(3, 4))");
    t.check("np.ediff1d(a)", np::ediff1d(&a, ()));
    t.check("np.ediff1d(a, 5)", np::ediff1d(&a, 5));
    t.check(
        "np.ediff1d(a, to_begin=[[1, 2]], to_end=[3])",
        np::ediff1d(&a, Ediff1d::new().to_begin([[1, 2]]).to_end([3])),
    );
    t.check(
        "np.ediff1d(a.astype('i2'), 5, -1)",
        np::ediff1d(
            a.astype("i2").unwrap(),
            Ediff1d::new().to_end(5).to_begin(-1),
        ),
    );
    t.check("np.ediff1d(3)", np::ediff1d(3, ()));
    t.check("np.ediff1d([])", np::ediff1d(np::zeros(0, ()).unwrap(), ()));
    t.check("np.ediff1d([], 1, 2)", {
        np::ediff1d(
            np::zeros(0, ()).unwrap(),
            Ediff1d::new().to_end(1).to_begin(2),
        )
    });
    let days = t.given("days = np.array(['2024-01-01', '2024-01-05'], 'M8[D]')");
    t.check("np.ediff1d(days)", np::ediff1d(&days, ()));
    t.fails("np.ediff1d(a, 1.5)", np::ediff1d(&a, 1.5));
    t.fails(
        "np.ediff1d(a, to_begin=np.nan)",
        np::ediff1d(&a, Ediff1d::new().to_begin(np::nan)),
    );
    t.fails("np.ediff1d([True, False])", np::ediff1d([true, false], ()));
}

#[test]
fn cumulative_sums_and_products() {
    let t = test!(cumulative_sums_and_products);
    let a = t.given("a = rng.integers(-5, 5, size=(3, 4), dtype='i1')");
    let with_initial = Cumulative::new().include_initial(true);
    t.check("np.cumulative_sum(a, axis=1)", np::cumulative_sum(&a, 1));
    t.check(
        "np.cumulative_sum(a, axis=0, include_initial=True)",
        np::cumulative_sum(&a, with_initial.clone().axis(0)),
    );
    t.check(
        "np.cumulative_prod(a, axis=-1, dtype='f4', include_initial=True)",
        np::cumulative_prod(&a, with_initial.clone().axis(-1).dtype("f4")),
    );
    t.check("np.cumulative_prod(a[0])", {
        np::cumulative_prod(a.get(0).unwrap(), ())
    });
    t.check(
        "np.cumulative_sum(3, include_initial=True)",
        np::cumulative_sum(3, with_initial),
    );
    t.check(
        "np.cumulative_sum([])",
        np::cumulative_sum(np::zeros(0, ()).unwrap(), ()),
    );
    t.fails("np.cumulative_sum(a)", np::cumulative_sum(&a, ()));
    t.fails("np.cumulative_prod(a, axis=2)", np::cumulative_prod(&a, 2));
}

#[test]
fn numbers_without_an_array() {
    let t = test!(numbers_without_an_array);
    t.check("np.add(1, 2)", np::add(1, 2));
    t.check("np.divide(1, 2)", np::divide(1, 2));
    t.check("np.less(1, 2)", np::less(1, 2));
    t.check("np.equal(3, 3)", np::equal(3, 3));
    t.check("np.greater(1, 0.5)", np::greater(1, 0.5));
}

#[test]
fn unusual_dtypes() {
    let t = test!(unusual_dtypes);
    let none = np::zeros(0, ()).unwrap();
    let steps = t.given("steps = np.array([1, 2], 'm8[s]')");
    let with_initial = Cumulative::new().include_initial(true);
    t.check("np.angle([True])", np::angle([true], ()));
    t.check("np.angle(np.array([-1], 'f4'))", np::angle([-1.0f32], ()));
    t.fails("np.angle(['a'])", np::angle(["a"], ()));
    t.check_close("np.sinc([True])", np::sinc([true]));
    t.fails("np.sinc(['a'])", np::sinc(["a"]));
    t.check("np.unwrap([True, False])", np::unwrap([true, false], ()));
    t.check(
        "np.unwrap([True, False], period=2)",
        np::unwrap([true, false], Unwrap::new().period(2)),
    );
    t.check(
        "np.trapezoid([True, True])",
        np::trapezoid([true, true], ()),
    );
    t.check("np.trapezoid([])", np::trapezoid(&none, ()));
    t.check("np.gradient(3)", np::gradients(3, ()));
    t.check(
        "np.gradient([1, 2, 4], edge_order=0)",
        np::gradient([1, 2, 4], Gradient::new().edge_order(0)),
    );
    t.check(
        "np.gradient(np.array([1, 2, 4], 'f4'), np.array(2))",
        np::gradient([1.0f32, 2.0, 4.0], np::array(2)),
    );
    t.check(
        "np.gradient([1, 2, 4], [1, 1, 1])",
        np::gradient([1, 2, 4], [1, 1, 1]),
    );
    t.fails("np.gradient([True, False, True])", {
        np::gradient([true, false, true], ())
    });
    t.fails("np.gradient(['a', 'b'])", np::gradient(["a", "b"], ()));
    t.check(
        "np.cumulative_sum([True, True], include_initial=True)",
        np::cumulative_sum([true, true], with_initial.clone()),
    );
    t.check(
        "np.cumulative_sum(steps, include_initial=True)",
        np::cumulative_sum(&steps, with_initial.clone()),
    );
    t.check(
        "np.cumulative_prod(np.zeros((0, 2)), axis=0, include_initial=True)",
        np::cumulative_prod(np::zeros((0, 2), ()).unwrap(), with_initial.axis(0)),
    );
    t.check("np.ediff1d([1, 2], np.array([5]))", {
        np::ediff1d([1, 2], np::array([5]))
    });
    t.fails("np.ediff1d(np.array([1, 2], 'u1'), 300)", {
        np::ediff1d([1u8, 2], 300)
    });
    t.fails("np.ediff1d(['a', 'b'])", np::ediff1d(["a", "b"], ()));
}
