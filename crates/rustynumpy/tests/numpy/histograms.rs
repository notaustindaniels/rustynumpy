//! Histograms.

use np::{Array, Bincount, Histogram};
use rustynumpy as np;

#[test]
fn histograms() {
    let t = test!(histograms);
    let a = t.given("a = rng.normal(size=(20, 30))");
    let w = t.given("w = rng.uniform(size=(20, 30))");
    let i = t.given("i = rng.integers(-20, 20, size=200)");
    t.check("np.histogram(a)", np::histogram(&a, ()));
    t.check("np.histogram(a, 7)", np::histogram(&a, 7));
    t.check(
        "np.histogram(a, [-1, 0, 0.5, 4])",
        np::histogram(&a, [-1.0, 0.0, 0.5, 4.0]),
    );
    t.check(
        "np.histogram(a, 5, (-1, 1))",
        np::histogram(&a, Histogram::new().bins(5).range((-1, 1))),
    );
    t.check(
        "np.histogram(a, range=[0, 0.5], density=True)",
        np::histogram(&a, Histogram::new().range([0.0, 0.5]).density(true)),
    );
    t.check(
        "np.histogram(a, 6, weights=w)",
        np::histogram(&a, Histogram::new().bins(6).weights(&w)),
    );
    t.check(
        "np.histogram(a, [-3, 0, 1], weights=w, density=True)",
        np::histogram(
            &a,
            Histogram::new().bins([-3, 0, 1]).weights(&w).density(true),
        ),
    );
    t.check(
        "np.histogram(a, 6, weights=w * 1j)",
        np::histogram(&a, Histogram::new().bins(6).weights(t.given("z = w * 1j"))),
    );
    t.check(
        "np.histogram(a, [-3, 0, 1], weights=(w * 9).astype('i2'))",
        np::histogram(
            &a,
            Histogram::new()
                .bins([-3, 0, 1])
                .weights((&w * 9).astype("i2").unwrap()),
        ),
    );
    t.check(
        "np.histogram(a, 3, weights=(w * 9).astype('i2'))",
        np::histogram(
            &a,
            Histogram::new()
                .bins(3)
                .weights((&w * 9).astype("i2").unwrap()),
        ),
    );
    t.check("np.histogram(i)", np::histogram(&i, ()));
    t.check("np.histogram(i, 4)", np::histogram(&i, 4));
    t.check(
        "np.histogram(i.astype('i1') * 6, 4)",
        np::histogram(i.astype("i1").unwrap() * 6, 4),
    );
    t.check(
        "np.histogram(a.astype('f4'), 9)",
        np::histogram(a.astype("f4").unwrap(), 9),
    );
    t.check(
        "np.histogram(a.astype('f4'), 9, (0, 1))",
        np::histogram(
            a.astype("f4").unwrap(),
            Histogram::new().bins(9).range((0, 1)),
        ),
    );
    t.check(
        "np.histogram(a.astype('f2'), 9)",
        np::histogram(a.astype("f2").unwrap(), 9),
    );
    t.check(
        "np.histogram([])",
        np::histogram(np::zeros(0, ()).unwrap(), ()),
    );
    t.check("np.histogram(4, 3)", np::histogram(4, 3));
    t.check(
        "np.histogram([True, False, True], 2)",
        np::histogram([true, false, true], 2),
    );
    t.warns("np.histogram([True, False], 3)", || {
        np::histogram([true, false], 3)
    });
    let gaps = t.given("gaps = np.array([1, np.nan, 3])");
    t.check(
        "np.histogram(gaps, 3, (0, 4))",
        np::histogram(&gaps, Histogram::new().bins(3).range((0, 4))),
    );
    t.check(
        "np.histogram(gaps, [0, 1, 3])",
        np::histogram(&gaps, [0, 1, 3]),
    );
    let days = t.given("days = np.array(['2024-01-01', '2024-01-05', '2024-02-01'], 'M8[D]')");
    let months = t.given("months = np.array(['2024-01', '2024-02', '2024-03'], 'M8[M]')");
    t.check("np.histogram(days, months)", np::histogram(&days, &months));
    t.check(
        "np.histogram(days, months, density=True)",
        np::histogram(&days, Histogram::new().bins(&months).density(true)),
    );
    // More elements than are counted at a time.
    let long = t.given("long = (np.arange(200_000) * 7919 % 100_003) / 7");
    t.check("np.histogram(long, 6)", np::histogram(&long, 6));
}

#[test]
fn histograms_that_fail() {
    let t = test!(histograms_that_fail);
    let a = t.given("a = np.array([1.0, 2.0, 5.0])");
    let gaps = t.given("gaps = np.array([1, np.nan, 3])");
    t.fails("np.histogram(a, 0)", np::histogram(&a, 0));
    t.fails("np.histogram(a, -2)", np::histogram(&a, -2));
    t.fails("np.histogram(a, 2.5)", np::histogram(&a, 2.5));
    t.fails("np.histogram(a, [3, 1])", np::histogram(&a, [3, 1]));
    t.fails("np.histogram(a, [[3, 1]])", np::histogram(&a, [[3, 1]]));
    t.fails(
        "np.histogram(a, 'automatic')",
        np::histogram(&a, "automatic"),
    );
    t.fails(
        "np.histogram(a, 'auto', weights=a)",
        np::histogram(&a, Histogram::new().bins("auto").weights(&a)),
    );
    t.fails(
        "np.histogram(a, weights=[1, 2])",
        np::histogram(&a, Histogram::new().weights([1, 2])),
    );
    t.fails(
        "np.histogram(a, range=(3, 1))",
        np::histogram(&a, Histogram::new().range((3, 1))),
    );
    t.fails(
        "np.histogram(a, range=(0, np.inf))",
        np::histogram(&a, Histogram::new().range((0, np::inf))),
    );
    t.fails_with(
        "np.histogram(a, range=(0, 1, 2))",
        np::histogram(&a, Histogram::new().range((0, 1, 2))),
        "ValueError: too many values to unpack (expected 2, got 3)",
    );
    t.fails("np.histogram(gaps)", np::histogram(&gaps, ()));
    t.fails(
        "np.histogram([1, 1 + 1e-16 + 2.3e-16], 100)",
        np::histogram([1.0, 1.0 + 1e-16 + 2.3e-16], 100),
    );
}

#[test]
fn estimated_bins() {
    let t = test!(estimated_bins);
    let a = t.given("a = rng.normal(size=500)");
    let i = t.given("i = rng.integers(0, 30, size=500)");
    let same = t.given("same = np.ones(20)");
    let names = t.given(
        "names = np.array(['auto', 'doane', 'fd', 'rice', 'scott', 'sqrt', 'stone', 'sturges'])",
    );
    let names = names.to_vec::<String>().unwrap();
    let each = |a: &Array| -> Vec<np::Result<(Array, Array)>> {
        let names = names.iter().map(String::as_str);
        names.map(|name| np::histogram(a, name)).collect()
    };
    t.check("[np.histogram(a, name) for name in names]", each(&a));
    t.check("[np.histogram(i, name) for name in names]", each(&i));
    t.check("[np.histogram(same, name) for name in names]", each(&same));
    t.check(
        "[np.histogram(a.astype('f4'), name) for name in names]",
        each(&a.astype("f4").unwrap()),
    );
    t.check(
        "[np.histogram([], name) for name in names]",
        each(&np::zeros(0, ()).unwrap()),
    );
    t.check(
        "[np.histogram([1, 2, 7], name) for name in names]",
        each(&np::array([1, 2, 7])),
    );
    let within = |name: &String| {
        np::histogram_bin_edges(&a, Histogram::new().bins(name.as_str()).range((-1, 2)))
    };
    t.check(
        "[np.histogram_bin_edges(a, name, (-1, 2)) for name in names]",
        names.iter().map(within).collect::<Vec<_>>(),
    );
    t.warns("np.histogram([0, 1, 2, 3, 1000.5], 'stone')", || {
        np::histogram([0.0, 1.0, 2.0, 3.0, 1000.5], "stone")
    });
}

#[test]
fn edges_of_bins() {
    let t = test!(edges_of_bins);
    let a = t.given("a = rng.normal(size=50)");
    t.check("np.histogram_bin_edges(a)", np::histogram_bin_edges(&a, ()));
    t.check(
        "np.histogram_bin_edges(a, 4)",
        np::histogram_bin_edges(&a, 4),
    );
    t.check(
        "np.histogram_bin_edges(a, [1, 2])",
        np::histogram_bin_edges(&a, [1, 2]),
    );
    t.check(
        "np.histogram_bin_edges([5, 5], 2)",
        np::histogram_bin_edges([5, 5], 2),
    );
    t.check(
        "np.histogram_bin_edges(np.array([0, 100], 'u1'), 3)",
        np::histogram_bin_edges(np::array([0u8, 100]), 3),
    );
}

#[test]
fn histograms_in_two_dimensions() {
    let t = test!(histograms_in_two_dimensions);
    let x = t.given("x = rng.normal(size=100)");
    let y = t.given("y = rng.normal(size=100) * 5");
    let w = t.given("w = rng.uniform(size=100)");
    let parts = |h: np::Result<np::Histogram2dResult>| h.map(|h| (h.h, h.xedges, h.yedges));
    let edges = np::array([-2, 0, 1, 2]);
    t.check("np.histogram2d(x, y)", parts(np::histogram2d(&x, &y, ())));
    t.check("np.histogram2d(x, y, 4)", parts(np::histogram2d(&x, &y, 4)));
    t.check(
        "np.histogram2d(x, y, [3, 5])",
        parts(np::histogram2d(&x, &y, [3, 5])),
    );
    t.check(
        "np.histogram2d(x, y, (3, [-2, 0, 1, 2]))",
        parts(np::histogram2d(&x, &y, (3, &edges))),
    );
    t.check(
        "np.histogram2d(x, y, [-2, 0, 1, 2])",
        parts(np::histogram2d(&x, &y, &edges)),
    );
    t.check(
        "np.histogram2d(x, y, 3, [[-1, 1], [-2, 2.5]])",
        parts(np::histogram2d(
            &x,
            &y,
            Histogram::new().bins(3).range([[-1.0, 1.0], [-2.0, 2.5]]),
        )),
    );
    t.check(
        "np.histogram2d(x, y, 3, weights=w)",
        parts(np::histogram2d(
            &x,
            &y,
            Histogram::new().bins(3).weights(&w),
        )),
    );
    t.check(
        "np.histogram2d(x, y, 3, density=True)",
        parts(np::histogram2d(
            &x,
            &y,
            Histogram::new().bins(3).density(true),
        )),
    );
    t.check(
        "np.histogram2d(x.astype('f4'), y.astype('f4'), 3)",
        parts(np::histogram2d(
            x.astype("f4").unwrap(),
            y.astype("f4").unwrap(),
            3,
        )),
    );
    t.check(
        "np.histogram2d([1, 2, 3], [4, 4, 4], 2)",
        parts(np::histogram2d([1, 2, 3], [4, 4, 4], 2)),
    );
    t.fails("np.histogram2d(x, [1, 2])", np::histogram2d(&x, [1, 2], ()));
    t.fails("np.histogram2d(x, y, 0)", np::histogram2d(&x, &y, 0));
    t.fails("np.histogram2d(x, y, 2.5)", np::histogram2d(&x, &y, 2.5));
    t.fails_with(
        "np.histogram2d(x, y, 'auto')",
        np::histogram2d(&x, &y, "auto"),
        "TypeError: `bins[0]` must be an integer, when a scalar",
    );
    t.fails(
        "np.histogram2d(x, y, [2, [3, 1]])",
        np::histogram2d(&x, &y, (2, [3, 1])),
    );
    t.fails(
        "np.histogram2d(x, y, 2, [[0, 1]])",
        np::histogram2d(&x, &y, Histogram::new().bins(2).range([[0, 1]])),
    );
}

#[test]
fn histograms_with_more_dimensions() {
    let t = test!(histograms_with_more_dimensions);
    let points = t.given("points = rng.normal(size=(200, 3))");
    let w = t.given("w = rng.uniform(size=200)");
    t.check("np.histogramdd(points, 3)", np::histogramdd(&points, 3));
    t.check(
        "np.histogramdd(points, (2, 3, 4))",
        np::histogramdd(&points, (2, 3, 4)),
    );
    t.check(
        "np.histogramdd(points, [[0, 1, 2], [0, 1, 3], [-1, 1, 2]])",
        np::histogramdd(&points, [[0, 1, 2], [0, 1, 3], [-1, 1, 2]]),
    );
    t.check(
        "np.histogramdd(points, 2, density=True, weights=w)",
        np::histogramdd(&points, Histogram::new().bins(2).density(true).weights(&w)),
    );
    t.check(
        "np.histogramdd(points, 2, [(0, 1), (0, 2), (0, 3)])",
        np::histogramdd(
            &points,
            Histogram::new().bins(2).range([[0, 1], [0, 2], [0, 3]]),
        ),
    );
    t.check(
        "np.histogramdd([points[:, 0], points[:, 1]], 2)",
        np::histogramdd(
            np::stack(
                [points.get((.., 0)).unwrap(), points.get((.., 1)).unwrap()],
                1,
            )
            .unwrap(),
            2,
        ),
    );
    t.check(
        "np.histogramdd(np.arange(5.0), 2)",
        np::histogramdd(np::arange(5.0).unwrap(), 2),
    );
    t.fails(
        "np.histogramdd(points, (2, 3))",
        np::histogramdd(&points, (2, 3)),
    );
    t.fails(
        "np.histogramdd(points, ([1, 0], 2, 2))",
        np::histogramdd(&points, ([1, 0], 2, 2)),
    );
    t.fails(
        "np.histogramdd(points, ([[1, 0]], 2, 2))",
        np::histogramdd(&points, ([[1, 0]], 2, 2)),
    );
}

#[test]
fn counts_of_integers() {
    let t = test!(counts_of_integers);
    let i = t.given("i = rng.integers(0, 9, size=40)");
    let w = t.given("w = rng.uniform(size=40)");
    t.check("np.bincount(i)", np::bincount(&i, ()));
    t.check(
        "np.bincount(i.astype('u1'))",
        np::bincount(i.astype("u1").unwrap(), ()),
    );
    t.check("np.bincount(i, w)", np::bincount(&i, &w));
    t.check(
        "np.bincount(i, w.astype('f4'), 12)",
        np::bincount(
            &i,
            Bincount::new()
                .weights(w.astype("f4").unwrap())
                .minlength(12),
        ),
    );
    t.check(
        "np.bincount(i, minlength=3)",
        np::bincount(&i, Bincount::new().minlength(3)),
    );
    let none = np::zeros(0, np::int64).unwrap();
    t.check("np.bincount(np.zeros(0, int))", np::bincount(&none, ()));
    t.check(
        "np.bincount(np.zeros(0, int), minlength=2)",
        np::bincount(&none, Bincount::new().minlength(2)),
    );
    t.check(
        "np.bincount([True, False])",
        np::bincount([true, false], ()),
    );
    t.fails("np.bincount([1.5])", np::bincount([1.5], ()));
    t.fails("np.bincount([-1])", np::bincount([-1], ()));
    t.fails("np.bincount(np.array([[1]]))", np::bincount([[1]], ()));
    t.fails("np.bincount(1)", np::bincount(1, ()));
    t.fails("np.bincount([1, 2], [1])", np::bincount([1, 2], [1]));
    t.fails(
        "np.bincount([1, 2], minlength=-1)",
        np::bincount([1, 2], Bincount::new().minlength(-1)),
    );
}

#[test]
fn bins_of_elements() {
    let t = test!(bins_of_elements);
    let x = t.given("x = rng.integers(-2, 8, size=(3, 5)) / 2");
    let bins = t.given("bins = np.array([0, 1, 1.5, 3])");
    t.check("np.digitize(x, bins)", np::digitize(&x, &bins, ()));
    t.check("np.digitize(x, bins, True)", np::digitize(&x, &bins, true));
    t.check(
        "np.digitize(x, bins[::-1])",
        np::digitize(&x, np::flip(&bins, ()).unwrap(), ()),
    );
    t.check(
        "np.digitize(x, bins[::-1], right=True)",
        np::digitize(&x, np::flip(&bins, ()).unwrap(), true),
    );
    t.check("np.digitize(2, [1, 2, 3])", np::digitize(2, [1, 2, 3], ()));
    t.check(
        "np.digitize([1, np.nan], [0, 1, 2])",
        np::digitize([1.0, np::nan], [0, 1, 2], ()),
    );
    t.check(
        "np.digitize([1], [])",
        np::digitize([1], np::zeros(0, ()).unwrap(), ()),
    );
    t.fails("np.digitize(x, [1, 3, 2])", np::digitize(&x, [1, 3, 2], ()));
    t.fails("np.digitize(x, [[1, 3]])", np::digitize(&x, [[1, 3]], ()));
    t.fails(
        "np.digitize(x * 1j, bins)",
        np::digitize(t.given("z = x * 1j"), &bins, ()),
    );
}

#[test]
fn unusual_histograms() {
    let t = test!(unusual_histograms);
    let large = t.given("large = np.array([2**63, 2**64 - 1], 'u8')");
    let wide = t.given("wide = np.array([-2**63, 2**63 - 1])");
    let z = t.given("z = np.array([1j, 2])");
    let empty = t.given("empty = np.zeros((0, 2))");
    t.check("np.histogram(large, 3)", np::histogram(&large, 3));
    t.check("np.histogram(wide, 3)", np::histogram(&wide, 3));
    t.check("np.histogram(z)", np::histogram(&z, ()));
    t.check("np.histogram([1, 2], [1])", np::histogram([1, 2], [1]));
    t.check("np.histogram([1, 2], empty[:, 0])", {
        np::histogram([1, 2], empty.get((.., 0)).unwrap())
    });
    t.fails("np.histogram(['a'])", np::histogram(["a"], ()));
    t.check("np.histogramdd(empty, 2)", np::histogramdd(&empty, 2));
    let gaps = t.given("gaps = np.array([[1, 2], [np.nan, 3]])");
    t.check(
        "np.histogramdd(gaps, [[0, 1, 2], [2, 3]])",
        np::histogramdd(&gaps, ([0, 1, 2], [2, 3])),
    );
    t.fails("np.histogramdd(gaps, 2)", np::histogramdd(&gaps, 2));
    t.fails_with(
        "np.histogramdd(np.zeros((2, 2, 2)), 2)",
        np::histogramdd(np::zeros((2, 2, 2), ()).unwrap(), 2),
        "ValueError: too many values to unpack (expected 2, got 3)",
    );
    t.fails("np.bincount(np.array([]))", {
        np::bincount(np::zeros(0, ()).unwrap(), ())
    });
    t.check("np.bincount(np.array([1], 'u8'))", np::bincount([1u64], ()));
    t.fails("np.digitize(1, 1)", np::digitize(1, 1, ()));
    t.check("np.digitize([True], [0, 1])", {
        np::digitize([true], [0, 1], ())
    });
    t.fails("np.digitize(['a'], ['a', 'b'])", {
        np::digitize(["a"], ["a", "b"], ())
    });
}
