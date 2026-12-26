//! Averages, percentiles, covariances.

use np::{Array, Average, Cov, Quantile, Var, axis};
use rustynumpy as np;

#[test]
fn averages() {
    let t = test!(averages);
    let a = t.given("a = rng.normal(size=(3, 4, 2))");
    let i = t.given("i = rng.integers(-9, 9, size=(3, 4))");
    let w = t.given("w = rng.uniform(size=(3, 4, 2))");
    t.check("np.average(a)", np::average(&a, ()));
    t.check("np.average(i)", np::average(&i, ()));
    t.check("np.average(a, 1)", np::average(&a, 1));
    t.check(
        "np.average(a, (0, -1), keepdims=True)",
        np::average(&a, axis((0, -1)).keepdims(true)),
    );
    t.check(
        "np.average(a, weights=w)",
        np::average(&a, Average::new().weights(&w)),
    );
    t.check(
        "np.average(a, 1, weights=w)",
        np::average(&a, Average::new().axis(1).weights(&w)),
    );
    t.check(
        "np.average(a, 1, weights=[1, 2, 3, 4])",
        np::average(&a, Average::new().axis(1).weights([1, 2, 3, 4])),
    );
    t.check(
        "np.average(a, (2, 0), weights=[[1, 2, 3], [4, 5, 6]], keepdims=True)",
        np::average(
            &a,
            Average::new()
                .axis((2, 0))
                .weights([[1, 2, 3], [4, 5, 6]])
                .keepdims(true),
        ),
    );
    t.check(
        "np.average(i, 0, weights=[1, 0, 1])",
        np::average(&i, Average::new().axis(0).weights([1, 0, 1])),
    );
    t.check(
        "np.average(i.astype('f4'), 0, weights=np.array([1, 0, 1], 'f4'))",
        np::average(
            i.astype("f4").unwrap(),
            Average::new().axis(0).weights([1.0f32, 0.0, 1.0]),
        ),
    );
    t.check(
        "np.average(a.astype('c8'), 1, weights=w)",
        np::average(a.astype("c8").unwrap(), Average::new().axis(1).weights(&w)),
    );
    t.check("np.average([True, False])", np::average([true, false], ()));
    t.check("np.average(3)", np::average(3, ()));
    t.fails(
        "np.average(a, weights=[1, 2])",
        np::average(&a, Average::new().weights([1, 2])),
    );
    t.fails(
        "np.average(a, 1, weights=[1, 2])",
        np::average(&a, Average::new().axis(1).weights([1, 2])),
    );
    t.fails(
        "np.average([1, 2], weights=[1, -1])",
        np::average([1, 2], Average::new().weights([1, -1])),
    );
    t.fails("np.average(a, 3)", np::average(&a, 3));
}

#[test]
fn averages_with_weights() {
    let t = test!(averages_with_weights);
    let a = t.given("a = rng.normal(size=(3, 4))");
    t.check(
        "np.average(a, returned=True)",
        np::average_with_weights(&a, ()),
    );
    t.check(
        "np.average(a, 0, returned=True)",
        np::average_with_weights(&a, 0),
    );
    t.check(
        "np.average(a, 0, [1, 2, 3], returned=True)",
        np::average_with_weights(&a, Average::new().axis(0).weights([1, 2, 3])),
    );
    t.check(
        "np.average(a.astype('f4'), 0, returned=True)",
        np::average_with_weights(a.astype("f4").unwrap(), 0),
    );
    t.fails(
        "np.average([], weights=[], returned=True)",
        np::average_with_weights(
            np::zeros(0, ()).unwrap(),
            Average::new().weights(np::zeros(0, ()).unwrap()),
        ),
    );
}

#[test]
fn medians() {
    let t = test!(medians);
    let a = t.given("a = rng.normal(size=(3, 4, 5))");
    t.check("np.median(a)", np::median(&a, ()));
    t.check("np.median(a, 1)", np::median(&a, 1));
    t.check("np.median(a, (0, 2))", np::median(&a, (0, 2)));
    t.check(
        "np.median(a, (0, 2), keepdims=True)",
        np::median(&a, axis((0, 2)).keepdims(true)),
    );
    t.check(
        "np.median(a, keepdims=True)",
        np::median(&a, Quantile::new().keepdims(true)),
    );
    let i = t.given("i = rng.integers(0, 100, size=(4, 5), dtype='i2')");
    t.check("np.median(i)", np::median(&i, ()));
    t.check("np.median(i, 1)", np::median(&i, 1));
    t.check(
        "[np.median(a.astype(dtype), 0) for dtype in ['f4', 'f2', 'c8']]",
        ["f4", "f2", "c8"].map(|dtype| np::median(a.astype(dtype)?, 0)),
    );
    t.check(
        "np.median([True, False, True])",
        np::median([true, false, true], ()),
    );
    let gaps = t.given("gaps = np.array([[1, np.nan, 3], [4, 5, 9.0]])");
    t.check("np.median(gaps, 1)", np::median(&gaps, 1));
    t.check("np.median(gaps)", np::median(&gaps, ()));
    t.check("np.median(7)", np::median(7, ()));
    let empty = t.given("empty = np.zeros((0, 3))");
    t.check("np.median(empty)", np::median(&empty, ()));
    t.check("np.median(empty, 0)", np::median(&empty, 0));
    t.check("np.median(empty, 1)", np::median(&empty, 1));
    let steps = t.given("steps = np.array([1, 5, 30], 'm8[s]')");
    t.check("np.median(steps)", np::median(&steps, ()));
    t.fails("np.median(a, 3)", np::median(&a, 3));
    t.fails("np.median(a, (1, 1))", np::median(&a, (1, 1)));
    t.fails(
        "np.median(a, method='lower')",
        np::median(&a, Quantile::new().method("lower")),
    );
    t.warns("np.median(np.zeros((3, 0)), 1)", || {
        np::median(np::zeros((3, 0), ())?, 1)
    });
}

#[test]
fn percentiles() {
    let t = test!(percentiles);
    let a = t.given("a = rng.normal(size=(3, 4, 5))");
    t.check("np.percentile(a, 30)", np::percentile(&a, 30, ()));
    t.check("np.percentile(a, 0)", np::percentile(&a, 0, ()));
    t.check("np.percentile(a, 100)", np::percentile(&a, 100, ()));
    t.check("np.percentile(a, 30.5, 1)", np::percentile(&a, 30.5, 1));
    t.check(
        "np.percentile(a, [10, 90], (0, 2))",
        np::percentile(&a, [10, 90], (0, 2)),
    );
    t.check(
        "np.percentile(a, [[10, 90]], -1, keepdims=True)",
        np::percentile(&a, [[10, 90]], axis(-1).keepdims(true)),
    );
    let single = a.astype("f4").unwrap();
    t.check(
        "np.percentile(a.astype('f4'), 30, 0)",
        np::percentile(&single, 30, 0),
    );
    t.check(
        "np.percentile(a.astype('f4'), [30], 0)",
        np::percentile(&single, [30], 0),
    );
    t.check(
        "np.percentile(a.astype('f4'), np.array(30, 'f4'), 0)",
        np::percentile(&single, np::array(30.0f32), 0),
    );
    t.check(
        "np.percentile(a.astype('f2'), 30, 0)",
        np::percentile(a.astype("f2").unwrap(), 30, 0),
    );
    let i = t.given("i = rng.integers(0, 100, size=(4, 5), dtype='i2')");
    t.check("np.percentile(i, 50)", np::percentile(&i, 50, ()));
    t.check(
        "np.percentile(i, [25, 60], 1)",
        np::percentile(&i, [25, 60], 1),
    );
    t.check("np.percentile(5, 50)", np::percentile(5, 50, ()));
    t.fails("np.percentile(a, 101)", np::percentile(&a, 101, ()));
    t.fails("np.percentile(a, [-1, 5])", np::percentile(&a, [-1, 5], ()));
    t.fails("np.percentile(a, np.nan)", np::percentile(&a, np::nan, ()));
    t.fails("np.percentile(a, 5, 3)", np::percentile(&a, 5, 3));
    t.fails(
        "np.percentile(a.astype('c8'), 5)",
        np::percentile(a.astype("c8").unwrap(), 5, ()),
    );
    t.fails("np.percentile(a, [[[5]]])", np::percentile(&a, [[[5]]], ()));
    let days = t.given("days = np.array(['2024-01-01', '2024-01-05', '2024-02-01'], 'M8[D]')");
    t.check(
        "np.percentile(days, 50, method='lower')",
        np::percentile(&days, 50, "lower"),
    );
    t.check("np.percentile(days, 30)", np::percentile(&days, 30, ()));
    let steps = t.given("steps = np.array([1, 5, 30, 'NaT'], 'm8[s]')");
    t.check(
        "np.percentile(steps[:3], 40)",
        np::percentile(steps.get(..3).unwrap(), 40, ()),
    );
    t.check("np.percentile(steps, 40)", np::percentile(&steps, 40, ()));
}

#[test]
fn quantiles_with_all_methods() {
    let t = test!(quantiles_with_all_methods);
    let a = t.given("a = rng.normal(size=(5, 6))");
    let i = t.given("i = rng.integers(0, 50, size=(5, 6))");
    let gaps = t.given("gaps = np.where(a > 1.2, np.nan, a)");
    let methods = t.given(
        "methods = np.array(['linear', 'lower', 'higher', 'midpoint', 'nearest', 'inverted_cdf', \
         'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', \
         'weibull', 'median_unbiased', 'normal_unbiased'])",
    );
    let methods = methods.to_vec::<String>().unwrap();
    let each = |function: &dyn Fn(Quantile) -> np::Result<Array>| -> Vec<np::Result<Array>> {
        let options = methods.iter().map(|m| Quantile::new().method(m.as_str()));
        options.map(function).collect()
    };
    t.check(
        "[np.quantile(a, [0, 0.13, 0.5, 0.5001, 0.8, 1], 0, method=m) for m in methods]",
        each(&|method| np::quantile(&a, [0.0, 0.13, 0.5, 0.5001, 0.8, 1.0], method.axis(0))),
    );
    t.check(
        "[np.quantile(i, 0.35, 1, method=m) for m in methods]",
        each(&|method| np::quantile(&i, 0.35, method.axis(1))),
    );
    t.check(
        "[np.quantile(a.astype('f4'), 0.35, method=m) for m in methods]",
        each(&|method| np::quantile(a.astype("f4")?, 0.35, method)),
    );
    t.check(
        "[np.quantile(gaps, [0.1, 0.9], 0, method=m) for m in methods]",
        each(&|method| np::quantile(&gaps, [0.1, 0.9], method.axis(0))),
    );
    t.check(
        "[np.quantile(a[:2, 0], np.array([0.25, 0.5], 'f4'), method=m) for m in methods]",
        each(&|method| np::quantile(a.get((..2, 0))?, [0.25f32, 0.5], method)),
    );
    t.fails(
        "np.quantile(a, 0.5, method='median')",
        np::quantile(&a, 0.5, "median"),
    );
    t.fails("np.quantile(a, 1.5)", np::quantile(&a, 1.5, ()));
}

#[test]
fn quantiles_with_weights() {
    let t = test!(quantiles_with_weights);
    let a = t.given("a = rng.normal(size=(4, 6))");
    let w = t.given("w = rng.integers(0, 4, size=(4, 6))");
    let weighted = |weights: &Array| Quantile::new().method("inverted_cdf").weights(weights);
    t.check(
        "np.quantile(a, 0.4, weights=w, method='inverted_cdf')",
        np::quantile(&a, 0.4, weighted(&w)),
    );
    t.check(
        "np.quantile(a, [0, 0.4, 1], 1, weights=w, method='inverted_cdf')",
        np::quantile(&a, [0.0, 0.4, 1.0], weighted(&w).axis(1)),
    );
    t.check(
        "np.quantile(a, [0.2, 0.4], (1, 0), weights=w.T, method='inverted_cdf', keepdims=True)",
        np::quantile(
            &a,
            [0.2, 0.4],
            weighted(&w.t().to_owned()).axis((1, 0)).keepdims(true),
        ),
    );
    t.check(
        "np.percentile(a, 40, 0, weights=[1, 0, 2, 1.5], method='inverted_cdf')",
        np::percentile(
            &a,
            40,
            Quantile::new()
                .axis(0)
                .method("inverted_cdf")
                .weights([1.0, 0.0, 2.0, 1.5]),
        ),
    );
    let gaps = t.given("gaps = np.where(a > 0.8, np.nan, a)");
    t.check(
        "np.quantile(gaps, 0.4, 0, weights=w, method='inverted_cdf')",
        np::quantile(&gaps, 0.4, weighted(&w).axis(0)),
    );
    t.fails(
        "np.quantile(a, 0.4, weights=w)",
        np::quantile(&a, 0.4, Quantile::new().weights(&w)),
    );
    t.fails(
        "np.quantile(a, 0.4, weights=-w, method='inverted_cdf')",
        np::quantile(&a, 0.4, weighted(&-&w)),
    );
    t.fails(
        "np.quantile(a, 0.4, 0, weights=[1, 2], method='inverted_cdf')",
        np::quantile(
            &a,
            0.4,
            Quantile::new()
                .axis(0)
                .method("inverted_cdf")
                .weights([1, 2]),
        ),
    );
    t.fails(
        "np.quantile(a, 0.4, weights=w * 0, method='inverted_cdf')",
        np::quantile(&a, 0.4, weighted(&(&w * 0))),
    );
}

#[test]
fn covariances() {
    let t = test!(covariances);
    let x = t.given("x = rng.normal(size=(3, 7))");
    let y = t.given("y = rng.normal(size=(2, 7))");
    t.check("np.cov(x)", np::cov(&x, ()));
    t.check("np.cov(x, y)", np::cov(&x, &y));
    t.check("np.cov(x[0])", np::cov(x.get(0).unwrap(), ()));
    t.check(
        "np.cov(x[0], y[0], bias=True)",
        np::cov(
            x.get(0).unwrap(),
            Cov::new().y(y.get(0).unwrap()).bias(true),
        ),
    );
    t.check(
        "np.cov(x, rowvar=False)",
        np::cov(&x, Cov::new().rowvar(false)),
    );
    t.check("np.cov(x, ddof=2)", np::cov(&x, Cov::new().ddof(2)));
    t.check("np.cov(x, ddof=0)", np::cov(&x, Cov::new().ddof(0)));
    let f = [1, 2, 0, 1, 3, 1, 1];
    let a = [0.5, 1.0, 0.25, 1.0, 1.0, 2.0, 0.0];
    t.check(
        "np.cov(x, fweights=[1, 2, 0, 1, 3, 1, 1])",
        np::cov(&x, Cov::new().fweights(f)),
    );
    t.check(
        "np.cov(x, aweights=[0.5, 1, 0.25, 1, 1, 2, 0])",
        np::cov(&x, Cov::new().aweights(a)),
    );
    t.check(
        "np.cov(x, ddof=0, fweights=[1, 2, 0, 1, 3, 1, 1], aweights=[0.5, 1, 0.25, 1, 1, 2, 0])",
        np::cov(&x, Cov::new().ddof(0).fweights(f).aweights(a)),
    );
    let single = x.astype("f4").unwrap();
    t.check("np.cov(x.astype('f4'))", np::cov(&single, ()));
    t.check(
        "np.cov(x.astype('f4'), dtype='f4')",
        np::cov(&single, Cov::new().dtype("f4")),
    );
    let z = t.given("z = x + 1j * x[::-1]");
    t.check("np.cov(z)", np::cov(&z, ()));
    t.check("np.cov(x, z)", np::cov(&x, &z));
    t.check("np.cov([[1, 2], [3, 5]])", np::cov([[1, 2], [3, 5]], ()));
    t.check(
        "np.cov(np.zeros((0, 3)))",
        np::cov(np::zeros((0, 3), ()).unwrap(), ()),
    );
    t.warns("np.cov([[1], [2]])", || np::cov([[1], [2]], ()));
    t.warns("np.cov(np.zeros((2, 0)))", || {
        np::cov(np::zeros((2, 0), ())?, ())
    });
    t.fails("np.cov(np.zeros((1, 2, 3)))", {
        np::cov(np::zeros((1, 2, 3), ()).unwrap(), ())
    });
    t.fails("np.cov(x, np.zeros((1, 2, 3)))", {
        np::cov(&x, np::zeros((1, 2, 3), ()).unwrap())
    });
    t.fails(
        "np.cov(x, fweights=[1.5] * 7)",
        np::cov(&x, Cov::new().fweights([1.5; 7])),
    );
    t.fails(
        "np.cov(x, fweights=[-1] * 7)",
        np::cov(&x, Cov::new().fweights([-1; 7])),
    );
    t.fails(
        "np.cov(x, fweights=[1, 2])",
        np::cov(&x, Cov::new().fweights([1, 2])),
    );
    t.fails(
        "np.cov(x, fweights=[[1, 2]])",
        np::cov(&x, Cov::new().fweights([[1, 2]])),
    );
    t.fails(
        "np.cov(x, aweights=[1, 2])",
        np::cov(&x, Cov::new().aweights([1, 2])),
    );
    t.fails(
        "np.cov(x, aweights=[[1, 2]])",
        np::cov(&x, Cov::new().aweights([[1, 2]])),
    );
    t.fails(
        "np.cov(x, aweights=[-1] * 7)",
        np::cov(&x, Cov::new().aweights([-1; 7])),
    );
}

#[test]
fn correlations() {
    let t = test!(correlations);
    let x = t.given("x = rng.normal(size=(3, 7))");
    t.check("np.corrcoef(x)", np::corrcoef(&x, ()));
    t.check(
        "np.corrcoef(x[0], x[1])",
        np::corrcoef(x.get(0).unwrap(), x.get(1).unwrap()),
    );
    t.check(
        "np.corrcoef(x, rowvar=False)",
        np::corrcoef(&x, Cov::new().rowvar(false)),
    );
    t.check(
        "np.corrcoef(x.astype('f4'), dtype='f4')",
        np::corrcoef(x.astype("f4").unwrap(), Cov::new().dtype("f4")),
    );
    t.check("np.corrcoef(x[0])", np::corrcoef(x.get(0).unwrap(), ()));
    t.check(
        "np.corrcoef(x + 1j * x[::-1])",
        np::corrcoef(t.given("z = x + 1j * x[::-1]"), ()),
    );
    t.warns("np.corrcoef([[1, 1], [2, 3]])", || {
        np::corrcoef([[1, 1], [2, 3]], ())
    });
    t.fails_with(
        "np.corrcoef(x, foo=1)",
        np::corrcoef(&x, Cov::new().ddof(1)),
        "TypeError: corrcoef() got an unexpected keyword argument 'ddof'",
    );
}

/// The options of other functions are refused.
#[test]
fn options_that_do_not_exist() {
    let t = test!(options_that_do_not_exist);
    t.fails(
        "np.quantile([1], 0.5, initial=1)",
        np::quantile([1], 0.5, axis(0).initial(1)),
    );
    t.fails(
        "np.average([1], dtype='f4')",
        np::average([1], axis(0).dtype("f4")),
    );
    t.check(
        "np.var([1, 2], ddof=1)",
        np::var([1, 2], Var::new().ddof(1)),
    );
}

/// Arrays without elements, other dtypes, and `q` that is an integer.
#[test]
fn unusual_quantiles() {
    let t = test!(unusual_quantiles);
    let empty = t.given("empty = np.zeros((0, 3))");
    t.fails("np.percentile(empty, 50)", np::percentile(&empty, 50, ()));
    t.fails("np.percentile(empty, 50, 0)", {
        np::percentile(&empty, 50, 0)
    });
    t.check("np.percentile(empty, 50, 1)", {
        np::percentile(&empty, 50, 1)
    });
    t.check("np.percentile(empty, [5, 50], 1)", {
        np::percentile(&empty, [5, 50], 1)
    });
    t.fails("np.percentile(empty, 50, method='lower')", {
        np::percentile(&empty, 50, "lower")
    });
    t.check("np.quantile([1, 2, 3], 1)", np::quantile([1, 2, 3], 1, ()));
    t.check("np.quantile([1, 2, 3], [0, 1])", {
        np::quantile([1, 2, 3], [0, 1], ())
    });
    t.check("np.quantile([1, 2, 3], np.array(0.5))", {
        np::quantile([1, 2, 3], np::array(0.5), ())
    });
    t.check("np.quantile([1, 2], [])", {
        np::quantile([1, 2], np::zeros(0, ()).unwrap(), ())
    });
    t.check("np.quantile([True, False, True], 0.7, method='nearest')", {
        np::quantile([true, false, true], 0.7, "nearest")
    });
    t.check("np.percentile(['a', 'b'], 50, method='lower')", {
        np::percentile(["a", "b"], 50, "lower")
    });
    t.fails(
        "np.quantile([1, 2], 0.5, weights=[1, np.nan], method='inverted_cdf')",
        np::quantile(
            [1, 2],
            0.5,
            Quantile::new()
                .method("inverted_cdf")
                .weights([1.0, np::nan]),
        ),
    );
    t.fails("np.median(['a', 'b'])", np::median(["a", "b"], ()));
    t.check("np.median(np.array([1, 2, 'NaT'], 'm8[s]'))", {
        np::median(t.given("steps = np.array([1, 2, 'NaT'], 'm8[s]')"), ())
    });
}

#[test]
fn unusual_averages() {
    let t = test!(unusual_averages);
    let empty = t.given("empty = np.zeros((0, 3))");
    t.check("np.average(empty, 0)", np::average(&empty, 0));
    t.check(
        "np.average(empty, 0, returned=True)",
        np::average_with_weights(&empty, 0),
    );
    t.warns("np.average(empty, axis=0)", || np::average(&empty, 0));
    t.fails("np.average(empty, 1)", np::average(&empty, 1));
    t.fails("np.average(['a'])", np::average(["a"], ()));
    t.check("np.cov(3)", np::cov(3, ()));
    t.check("np.cov([])", np::cov(np::zeros(0, ()).unwrap(), ()));
    t.check("np.corrcoef(3)", np::corrcoef(3, ()));
}
