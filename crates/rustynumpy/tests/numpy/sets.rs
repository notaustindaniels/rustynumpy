//! Unique elements, and sets.

use np::{Array, IsIn, SetOperation, Unique};
use rustynumpy as np;

/// In the order of NumPy.
fn all(result: np::Result<np::UniqueAllResult>) -> np::Result<[Array; 4]> {
    result.map(|x| [x.values, x.indices, x.inverse_indices, x.counts])
}

fn common(result: np::Result<np::Intersect1dIndices>) -> np::Result<[Array; 3]> {
    result.map(|x| [x.intersect1d, x.comm1, x.comm2])
}

#[test]
fn unique() {
    let t = test!(unique);
    let a = t.given("a = rng.integers(0, 9, size=(4, 5))");
    t.check("np.unique(a)", np::unique(&a, ()));
    t.check(
        "np.unique(a.astype('u1'))",
        np::unique(a.astype("u1").unwrap(), ()),
    );
    t.check(
        "np.unique(a.astype('f4') / 2)",
        np::unique(a.astype("f4").unwrap() / 2, ()),
    );
    t.check("np.unique(a > 3)", np::unique(a.greater(3), ()));
    t.check(
        "np.sort(np.unique_values(a))",
        np::sort(np::unique_values(&a, ()).unwrap(), ()),
    );
    t.check("np.unique([])", np::unique([0.0; 0], ()));
    t.check("np.unique(5)", np::unique(5, ()));
    let names = t.given("names = np.array(['b', 'a', 'cc', 'a', ''])");
    t.check("np.unique(names)", np::unique(&names, ()));
    t.check(
        "np.unique(names.astype('S'))",
        np::unique(names.astype("S").unwrap(), ()),
    );
    t.check(
        "np.unique(names.astype('T'))",
        np::unique(names.astype("T").unwrap(), ()),
    );
    let gaps = t.given("gaps = np.array([np.nan, 1.0, np.nan, -np.inf, 1.0])");
    t.check("np.unique(gaps)", np::unique(&gaps, ()));
    t.check(
        "np.unique(gaps, equal_nan=False)",
        np::unique(&gaps, Unique::new().equal_nan(false)),
    );
    t.check(
        "np.sort(np.unique_values(gaps))",
        np::sort(np::unique_values(&gaps, ()).unwrap(), ()),
    );
    let complex = t.given("complex = np.array([1j, np.nan, 1.0, complex(0, np.nan), 1j])");
    t.check(
        "np.unique(complex)[:2]",
        np::unique(&complex, ()).unwrap().get(..2),
    );
    t.check(
        "np.unique(complex).size",
        np::unique(&complex, ()).unwrap().size(),
    );
    let days = t.given("days = np.array(['2024-02-01', 'NaT', '2023-01-01', 'NaT'], 'M8[D]')");
    t.check("np.unique(days)", np::unique(&days, ()));
    t.check(
        "np.unique(days, equal_nan=False)",
        np::unique(&days, Unique::new().equal_nan(false)),
    );
    let records =
        t.given("records = np.array([(2, 'x'), (1, 'y'), (2, 'x')], [('n', 'i4'), ('s', 'U1')])");
    t.check("np.unique(records)", np::unique(&records, ()));
}

#[test]
fn unique_with_indices() {
    let t = test!(unique_with_indices);
    let a = t.given("a = rng.integers(0, 9, size=(4, 5))");
    t.check("np.unique_all(a)", all(np::unique_all(&a, ())));
    t.check("np.unique_counts(a)", np::unique_counts(&a, ()));
    t.check("np.unique_inverse(a)", np::unique_inverse(&a, ()));
    t.check("np.unique_all(5)", all(np::unique_all(5, ())));
    t.check("np.unique_all([])", all(np::unique_all([0.0; 0], ())));
    let gaps = t.given("gaps = np.array([[np.nan, 1.0, np.nan], [-np.inf, 1.0, 0.0]])");
    t.check("np.unique_all(gaps)", all(np::unique_all(&gaps, ())));
    t.check(
        "np.unique(gaps, True, True, True)",
        all(np::unique_all(&gaps, Unique::new().equal_nan(true))),
    );
    let nans = t.given("nans = np.array([np.nan, np.nan])");
    t.check(
        "np.unique(nans, return_counts=True)",
        np::unique_counts(&nans, Unique::new().equal_nan(true)),
    );
    let names = t.given("names = np.array(['b', 'a', 'cc', 'a', ''])");
    t.check("np.unique_all(names)", all(np::unique_all(&names, ())));
    t.check(
        "np.unique_counts(names.astype('T'))",
        np::unique_counts(names.astype("T").unwrap(), ()),
    );
}

#[test]
fn unique_rows() {
    let t = test!(unique_rows);
    let a = t.given("a = rng.integers(0, 2, size=(6, 2, 3))");
    t.check("np.unique(a, axis=0)", np::unique(&a, 0));
    t.check("np.unique(a, axis=-1)", np::unique(&a, -1));
    t.check(
        "np.unique(a, axis=1)",
        np::unique(&a, Unique::new().axis(1)),
    );
    t.check(
        "np.unique(a[:, 0], True, True, True, axis=0)",
        all(np::unique_all(a.get((.., 0)).unwrap(), 0)),
    );
    t.check(
        "np.unique(a, return_counts=True, axis=2)",
        np::unique_counts(&a, 2),
    );
    t.check(
        "np.unique(a[0, 0], axis=0)",
        np::unique(a.get((0, 0)).unwrap(), 0),
    );
    t.check(
        "np.unique(a[:0], axis=0)",
        np::unique(a.get(..0).unwrap(), 0),
    );
    t.check(
        "np.unique(a[:, :0], axis=0)",
        np::unique(a.get((.., ..0)).unwrap(), 0),
    );
    t.check(
        "np.unique(a.astype('f4'), axis=0)",
        np::unique(a.astype("f4").unwrap(), 0),
    );
    let names = t.given("names = np.array([['b', 'a'], ['a', 'b'], ['b', 'a']])");
    t.check("np.unique(names, axis=0)", np::unique(&names, 0));
    t.fails("np.unique(a, axis=3)", np::unique(&a, 3));
    let text = t.given("text = np.array([['a', 'b']], 'T')");
    t.fails("np.unique(text, axis=0)", np::unique(&text, 0));
    t.fails("np.unique([1, 2], axis=1)", np::unique([1, 2], 1));
}

#[test]
fn two_sets() {
    let t = test!(two_sets);
    let a = t.given("a = rng.integers(0, 20, size=(3, 4))");
    let b = t.given("b = rng.integers(0, 20, size=15)");
    t.check("np.intersect1d(a, b)", np::intersect1d(&a, &b, ()));
    t.check("np.setdiff1d(a, b)", np::setdiff1d(&a, &b, ()));
    t.check("np.setxor1d(a, b)", np::setxor1d(&a, &b, ()));
    t.check("np.union1d(a, b)", np::union1d(&a, &b));
    t.check(
        "np.intersect1d(a, b, return_indices=True)",
        common(np::intersect1d_indices(&a, &b, ())),
    );
    t.check("np.intersect1d(a, b / 2)", np::intersect1d(&a, &b / 2, ()));
    t.check("np.union1d(a, [0.5])", np::union1d(&a, [0.5]));
    let c = t.given("c = np.array([5, 1, 9, 3])");
    t.check(
        "np.intersect1d(c, [9, 5, 2], True)",
        np::intersect1d(&c, [9, 5, 2], true),
    );
    t.check(
        "np.intersect1d(c, [9, 5, 2], True, True)",
        common(np::intersect1d_indices(&c, [9, 5, 2], true)),
    );
    t.check(
        "np.setdiff1d(c, [9, 2], assume_unique=True)",
        np::setdiff1d(&c, [9, 2], SetOperation::new().assume_unique(true)),
    );
    t.check(
        "np.setxor1d(c, [9, 2], True)",
        np::setxor1d(&c, [9, 2], true),
    );
    t.check(
        "np.intersect1d(c, c[:0])",
        np::intersect1d(&c, c.get(..0).unwrap(), ()),
    );
    t.check(
        "np.setdiff1d(c, c[:0])",
        np::setdiff1d(&c, c.get(..0).unwrap(), ()),
    );
    t.check(
        "np.setxor1d(c[:0], c[:0])",
        np::setxor1d(c.get(..0).unwrap(), c.get(..0).unwrap(), ()),
    );
    t.check(
        "np.union1d(['b', 'a'], ['ccc'])",
        np::union1d(["b", "a"], ["ccc"]),
    );
    t.check(
        "np.setdiff1d(['b', 'a'], ['a'])",
        np::setdiff1d(["b", "a"], ["a"], ()),
    );
    let gaps = t.given("gaps = np.array([np.nan, 1.0, np.nan])");
    t.check(
        "np.intersect1d(gaps, gaps)",
        np::intersect1d(&gaps, &gaps, ()),
    );
    t.check("np.setxor1d(gaps, [1.0])", np::setxor1d(&gaps, [1.0], ()));
    t.check("np.setdiff1d(gaps, gaps)", np::setdiff1d(&gaps, &gaps, ()));
}

#[test]
fn isin() {
    let t = test!(isin);
    let invert = IsIn::new().invert(true);
    let a = t.given("a = rng.integers(-5, 20, size=(3, 4))");
    let b = t.given("b = rng.integers(-5, 20, size=15)");
    t.check("np.isin(a, b)", np::isin(&a, &b, ()));
    t.check(
        "np.isin(a, b, invert=True)",
        np::isin(&a, &b, invert.clone()),
    );
    t.check("np.isin(a, 3)", np::isin(&a, 3, ()));
    t.check("np.isin(3, a)", np::isin(3, &a, ()));
    t.check("np.isin(a, [])", np::isin(&a, [0.0; 0], ()));
    t.check(
        "np.isin(a, a[:0], invert=True)",
        np::isin(&a, a.get(..0).unwrap(), invert.clone()),
    );
    t.check("np.isin(a[:0], a)", np::isin(a.get(..0).unwrap(), &a, ()));
    // Numbers that are far apart are not looked up in a table.
    let far = t.given("far = b * 10**15");
    t.check("np.isin(a, far)", np::isin(&a, &far, ()));
    t.check(
        "np.isin(a, far[:2])",
        np::isin(&a, far.get(..2).unwrap(), ()),
    );
    t.check(
        "np.isin(a, far, invert=True)",
        np::isin(&a, &far, invert.clone()),
    );
    let large = t.given("large = np.array([2**64 - 1, 2**63, 2**63 + 5, 0], 'u8')");
    t.check(
        "np.isin(large, large[:3])",
        np::isin(&large, large.get(..3).unwrap(), ()),
    );
    t.check(
        "np.isin(large, large[1:3])",
        np::isin(&large, large.get(1..3).unwrap(), ()),
    );
    t.check("np.isin(a, large)", np::isin(&a, &large, ()));
    let small = t.given("small = np.array([-128, 127, 0, 5], 'i1')");
    t.check(
        "np.isin(small, small[:2])",
        np::isin(&small, small.get(..2).unwrap(), ()),
    );
    t.check("np.isin(small, large)", np::isin(&small, &large, ()));
    t.check(
        "np.isin([True, False], [1, 2])",
        np::isin([true, false], [1, 2], ()),
    );
    let x = t.given("x = np.concatenate((rng.normal(size=30).round(1), [np.nan]))");
    let y = t.given("y = np.concatenate((rng.normal(size=30).round(1), [np.nan]))");
    t.check("np.isin(x, y)", np::isin(&x, &y, ()));
    t.check("np.isin(x, y, invert=True)", np::isin(&x, &y, invert));
    t.check(
        "np.isin(np.unique(x), np.unique(y), assume_unique=True)",
        np::isin(
            np::unique(&x, ()).unwrap(),
            np::unique(&y, ()).unwrap(),
            IsIn::new().assume_unique(true),
        ),
    );
    t.check(
        "np.isin(['a', 'b'], ['b', 'cc'])",
        np::isin(["a", "b"], ["b", "cc"], ()),
    );
    t.check(
        "np.isin(['a', '1'], [1, 2])",
        np::isin(["a", "1"], [1, 2], ()),
    );
}
