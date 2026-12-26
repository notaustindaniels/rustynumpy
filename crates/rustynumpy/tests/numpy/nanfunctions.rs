//! Reductions that ignore NaN.

use np::{Array, Quantile, Reduce, Var, axis};
use rustynumpy as np;

#[test]
fn sums_and_products() {
    let t = test!(sums_and_products);
    let a = t.given("a = np.where((x := rng.normal(size=(3, 4))) > 0.5, np.nan, x)");
    t.check("np.nansum(a)", np::nansum(&a, ()));
    t.check("np.nansum(a, 1)", np::nansum(&a, 1));
    t.check(
        "np.nansum(a, 0, keepdims=True, initial=3)",
        np::nansum(&a, axis(0).keepdims(true).initial(3)),
    );
    t.check(
        "np.nansum(a.astype('f4'), 0, dtype='f8')",
        np::nansum(a.astype("f4").unwrap(), axis(0).dtype("f8")),
    );
    t.check(
        "np.nansum(a, 1, where=[True, False, True, True])",
        np::nansum(&a, axis(1).where_([true, false, true, true])),
    );
    t.check("np.nansum(a * 1j, 1)", np::nansum(t.given("z = a * 1j"), 1));
    t.check("np.nansum([1, 2])", np::nansum([1, 2], ()));
    t.check("np.nansum(np.nan)", np::nansum(np::nan, ()));
    t.check("np.nanprod(a)", np::nanprod(&a, ()));
    t.check("np.nanprod(a, (0, 1))", np::nanprod(&a, (0, 1)));
    t.check("np.nanprod([])", np::nanprod(np::zeros(0, ()).unwrap(), ()));
    t.check("np.nancumsum(a)", np::nancumsum(&a, ()));
    t.check("np.nancumsum(a, 0)", np::nancumsum(&a, 0));
    t.check(
        "np.nancumprod(a, 1, 'f4')",
        np::nancumprod(&a, np::Accumulate::new().axis(1).dtype("f4")),
    );
    t.fails("np.nansum(a, 2)", np::nansum(&a, 2));
}

#[test]
fn largest_and_smallest() {
    let t = test!(largest_and_smallest);
    let a = t.given("a = np.where((x := rng.normal(size=(3, 4))) > 0.5, np.nan, x)");
    t.check("np.nanmax(a)", np::nanmax(&a, ()));
    t.check("np.nanmin(a, 0)", np::nanmin(&a, 0));
    t.check(
        "np.nanmin(a, 1, initial=-2, keepdims=True)",
        np::nanmin(&a, axis(1).initial(-2).keepdims(true)),
    );
    t.check(
        "np.nanmax(a, 1, initial=-5, where=[True, False, True, True])",
        np::nanmax(&a, axis(1).initial(-5).where_([true, false, true, true])),
    );
    t.check("np.nanargmax(a)", np::nanargmax(&a, ()));
    t.check("np.nanargmin(a, 0)", np::nanargmin(&a, 0));
    t.check(
        "np.nanargmin(a, 1, keepdims=True)",
        np::nanargmin(&a, axis(1).keepdims(true)),
    );
    t.check("np.nanmax([3, 1])", np::nanmax([3, 1], ()));
    t.check("np.nanargmax([3, 1])", np::nanargmax([3, 1], ()));
    let lost = t.given("lost = np.array([[np.nan, np.nan], [1, np.nan]])");
    t.check("np.nanmax(lost, 1)", np::nanmax(&lost, 1));
    t.warns("np.nanmin(lost, 1)", || np::nanmin(&lost, 1));
    t.fails("np.nanargmax(lost, 1)", np::nanargmax(&lost, 1));
    t.fails("np.nanargmin(np.nan)", np::nanargmin(np::nan, ()));
    t.fails(
        "np.nanmax(np.array([]))",
        np::nanmax(np::zeros(0, ()).unwrap(), ()),
    );
    t.fails(
        "np.nanargmax(np.array([]))",
        np::nanargmax(np::zeros(0, ()).unwrap(), ()),
    );
    let z = t.given("z = np.array([1 + 2j, np.nan, 3 - 1j])");
    t.check("np.nanmax(z)", np::nanmax(&z, ()));
    let days = t.given("days = np.array(['2024-02-28', 'NaT', '2024-03-01'], 'M8[D]')");
    t.check("np.nanmax(days)", np::nanmax(&days, ()));
    t.check("np.nanmin(days)", np::nanmin(&days, ()));
    t.fails(
        "np.nanmax(a, dtype='f4')",
        np::nanmax(&a, Reduce::new().dtype("f4")),
    );
}

#[test]
fn means_and_variances() {
    let t = test!(means_and_variances);
    let a = t.given("a = np.where((x := rng.normal(size=(4, 5))) > 0.5, np.nan, x)");
    let mask = t.given("mask = rng.random((4, 5)) > 0.4");
    t.check("np.nanmean(a)", np::nanmean(&a, ()));
    t.check("np.nanmean(a, 1)", np::nanmean(&a, 1));
    t.check(
        "np.nanmean(a, 0, where=mask, keepdims=True)",
        np::nanmean(&a, axis(0).where_(&mask).keepdims(true)),
    );
    t.check("np.nanmean([1, 2])", np::nanmean([1, 2], ()));
    t.check(
        "[np.nanmean(a.astype(dtype), 1) for dtype in ['f4', 'f2', 'c8']]",
        ["f4", "f2", "c8"].map(|dtype| np::nanmean(a.astype(dtype)?, 1)),
    );
    t.check(
        "np.nanmean(a.astype('f4'), 1, 'f8')",
        np::nanmean(a.astype("f4").unwrap(), axis(1).dtype("f8")),
    );
    t.check("np.nanvar(a)", np::nanvar(&a, ()));
    t.check("np.nanvar(a, 0)", np::nanvar(&a, 0));
    t.check("np.nanvar(a, (0, 1))", np::nanvar(&a, (0, 1)));
    t.check(
        "np.nanvar(a, 1, ddof=1, keepdims=True)",
        np::nanvar(&a, Var::new().axis(1).ddof(1).keepdims(true)),
    );
    t.check(
        "np.nanvar(a, 1, where=mask)",
        np::nanvar(&a, Var::new().axis(1).where_(&mask)),
    );
    t.check(
        "np.nanvar(a, 1, mean=np.nanmean(a, 1, keepdims=True))",
        np::nanvar(
            &a,
            Var::new()
                .axis(1)
                .mean(np::nanmean(&a, axis(1).keepdims(true)).unwrap()),
        ),
    );
    t.check(
        "np.nanvar(a.astype('f4'), 0, 'f8')",
        np::nanvar(a.astype("f4").unwrap(), Var::new().axis(0).dtype("f8")),
    );
    t.check("np.nanstd(a, 1)", np::nanstd(&a, 1));
    t.check(
        "np.nanstd(a.astype('f4'), 0)",
        np::nanstd(a.astype("f4").unwrap(), 0),
    );
    t.check(
        "np.nanstd(a.astype('f2'), 0)",
        np::nanstd(a.astype("f2").unwrap(), 0),
    );
    let z = t.given("z = a + 2j * a[::-1]");
    t.check("np.nanstd(z, 0)", np::nanstd(&z, 0));
    t.check("np.nanvar(z)", np::nanvar(&z, ()));
    t.check("np.nanstd([1, 2, 6])", np::nanstd([1, 2, 6], ()));

    let lost = t.given("lost = np.array([[np.nan, np.nan], [1, np.nan]])");
    t.check("np.nanmean(lost, 1)", np::nanmean(&lost, 1));
    t.check("np.nanvar(lost, 1)", np::nanvar(&lost, 1));
    t.check("np.nanvar(lost, 1, ddof=1)", {
        np::nanvar(&lost, Var::new().axis(1).ddof(1))
    });
    t.warns("np.nanmean(lost, axis=1)", || np::nanmean(&lost, 1));
    t.warns("np.nanvar(lost, axis=1)", || np::nanvar(&lost, 1));
    t.warns("np.nanstd(lost, 1)", || np::nanstd(&lost, 1));
    t.warns("np.nanmean(np.zeros((0, 2)), 0)", || {
        np::nanmean(np::zeros((0, 2), ())?, 0)
    });
    t.fails(
        "np.nanmean(a, dtype='i8')",
        np::nanmean(&a, Reduce::new().dtype("i8")),
    );
    t.fails(
        "np.nanvar(a, dtype='i8')",
        np::nanvar(&a, Var::new().dtype("i8")),
    );
    t.fails("np.nanmean(a, 2)", np::nanmean(&a, 2));
}

#[test]
fn medians() {
    let t = test!(medians);
    let a = t.given("a = np.where((x := rng.normal(size=(3, 4, 5))) > 0.7, np.nan, x)");
    t.check("np.nanmedian(a)", np::nanmedian(&a, ()));
    t.check("np.nanmedian(a, 1)", np::nanmedian(&a, 1));
    t.check("np.nanmedian(a, (2, 0))", np::nanmedian(&a, (2, 0)));
    t.check(
        "np.nanmedian(a, (2, 0), keepdims=True)",
        np::nanmedian(&a, axis((2, 0)).keepdims(true)),
    );
    t.check(
        "np.nanmedian(a.astype('f4'), 2)",
        np::nanmedian(a.astype("f4").unwrap(), 2),
    );
    t.check(
        "np.nanmedian([[1, 5], [2, 3]], 0)",
        np::nanmedian([[1, 5], [2, 3]], 0),
    );
    t.check("np.nanmedian(3)", np::nanmedian(3, ()));
    let long = t.given("long = np.where((x := rng.normal(size=(2, 700))) > 1, np.nan, x)");
    t.check("np.nanmedian(long, 1)", np::nanmedian(&long, 1));
    let lost = t.given("lost = np.array([[np.nan, np.nan], [1, np.nan]])");
    t.check("np.nanmedian(lost, 1)", np::nanmedian(&lost, 1));
    t.warns("np.nanmedian(lost, axis=1)", || np::nanmedian(&lost, 1));
    let empty = np::zeros((0, 3), ()).unwrap();
    t.check("np.nanmedian(np.zeros((0, 3)))", np::nanmedian(&empty, ()));
    t.check(
        "np.nanmedian(np.zeros((0, 3)), 0)",
        np::nanmedian(&empty, 0),
    );
    t.check(
        "np.nanmedian(np.zeros((0, 3)), 1)",
        np::nanmedian(&empty, 1),
    );
    t.fails("np.nanmedian(a, 3)", np::nanmedian(&a, 3));
}

#[test]
fn percentiles() {
    let t = test!(percentiles);
    let a = t.given("a = np.where((x := rng.normal(size=(3, 4, 5))) > 0.7, np.nan, x)");
    t.check("np.nanpercentile(a, 40)", np::nanpercentile(&a, 40, ()));
    t.check(
        "np.nanpercentile(a, [40, 80], 1)",
        np::nanpercentile(&a, [40, 80], 1),
    );
    t.check(
        "np.nanpercentile(a, [[40, 80]], 1, keepdims=True)",
        np::nanpercentile(&a, [[40, 80]], axis(1).keepdims(true)),
    );
    t.check(
        "np.nanpercentile(a, [40, 80], (0, 1), keepdims=True)",
        np::nanpercentile(&a, [40, 80], axis((0, 1)).keepdims(true)),
    );
    t.check(
        "np.nanquantile(a, 0.3, 0, method='hazen')",
        np::nanquantile(&a, 0.3, Quantile::new().axis(0).method("hazen")),
    );
    t.check(
        "np.nanquantile(a, [0.3], method='lower')",
        np::nanquantile(&a, [0.3], "lower"),
    );
    t.check(
        "np.nanquantile(a.astype('f4'), 0.3, 2)",
        np::nanquantile(a.astype("f4").unwrap(), 0.3, 2),
    );
    t.check(
        "np.nanquantile([[1, 5], [2, 3]], 0.3, 0)",
        np::nanquantile([[1, 5], [2, 3]], 0.3, 0),
    );
    let w = t.given("w = rng.integers(1, 5, size=(3, 4, 5))");
    let weighted = |w: &Array| Quantile::new().method("inverted_cdf").weights(w);
    t.check(
        "np.nanquantile(a, 0.3, 1, weights=w, method='inverted_cdf')",
        np::nanquantile(&a, 0.3, weighted(&w).axis(1)),
    );
    t.check(
        "np.nanquantile(a, [0.3, 0.6], (0, 2), weights=w, method='inverted_cdf')",
        np::nanquantile(&a, [0.3, 0.6], weighted(&w).axis((0, 2))),
    );
    // NumPy fails with weights for a single axis.
    t.check(
        "np.nanpercentile(a, 60, 1, weights=np.broadcast_to([[1], [2], [3], [4]], a.shape), \
         method='inverted_cdf')",
        np::nanpercentile(&a, 60, weighted(&np::array([1, 2, 3, 4])).axis(1)),
    );
    let lost = t.given("lost = np.array([[np.nan, np.nan], [1, np.nan]])");
    t.check(
        "np.nanpercentile(lost, [40, 50], 1)",
        np::nanpercentile(&lost, [40, 50], 1),
    );
    t.warns("np.nanpercentile(lost, 40, 1)", || {
        np::nanpercentile(&lost, 40, 1)
    });
    let empty = np::zeros((0, 3), ()).unwrap();
    t.check(
        "np.nanpercentile(np.zeros((0, 3)), 40, 0)",
        np::nanpercentile(&empty, 40, 0),
    );
    t.fails("np.nanpercentile(a, 140)", np::nanpercentile(&a, 140, ()));
    t.fails("np.nanquantile(a, -1)", np::nanquantile(&a, -1, ()));
    t.fails(
        "np.nanquantile(a, 0.5, method='x')",
        np::nanquantile(&a, 0.5, "x"),
    );
    t.fails(
        "np.nanquantile(a * 1j, 0.5)",
        np::nanquantile(t.given("z = a * 1j"), 0.5, ()),
    );
}

#[test]
fn unusual_dtypes() {
    let t = test!(unusual_dtypes);
    let steps = t.given("steps = np.array([1, 2, 'NaT'], 'm8[s]')");
    let lost = t.given("lost = np.array(['NaT'], 'm8[s]')");
    t.check("np.nanmedian(steps)", np::nanmedian(&steps, ()));
    t.check(
        "np.nanpercentile(steps, 30)",
        np::nanpercentile(&steps, 30, ()),
    );
    t.check(
        "np.nanpercentile(lost, 30)",
        np::nanpercentile(&lost, 30, ()),
    );
    t.check("np.nansum(steps)", np::nansum(&steps, ()));
    t.check("np.nanmean(steps)", np::nanmean(&steps, ()));
    t.check("np.nanmean([True, False])", np::nanmean([true, false], ()));
    t.check("np.nanvar(3)", np::nanvar(3, ()));
    t.check("np.nanstd([])", np::nanstd(np::zeros(0, ()).unwrap(), ()));
    t.check("np.nanargmax(['a', 'b'])", np::nanargmax(["a", "b"], ()));
    t.check(
        "np.nanmin(np.array([], 'i8'), initial=3)",
        np::nanmin(np::zeros(0, np::int64).unwrap(), Reduce::new().initial(3)),
    );
    t.fails("np.nansum(['a'])", np::nansum(["a"], ()));
    t.fails_with(
        "np.nanmedian(['a'])",
        np::nanmedian(["a"], ()),
        "TypeError: the resolved dtypes are not compatible with add.reduce. Resolved \
         (dtype('<U1'), dtype('<U1'), dtype('<U2'))",
    );
}
