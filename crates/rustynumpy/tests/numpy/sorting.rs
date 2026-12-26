//! Sorting and searching.

use np::{SearchSorted, Side, Sort};
use rustynumpy as np;

#[test]
fn sorted() {
    let t = test!(sorted);
    let a = t.given("a = rng.integers(0, 20, size=(4, 5))");
    t.check("np.sort(a)", np::sort(&a, ()));
    t.check("np.sort(a, 0)", np::sort(&a, 0));
    t.check("np.sort(a, None)", np::sort(&a, None));
    t.check(
        "np.argsort(a, 1, stable=True)",
        np::argsort(&a, Sort::new().axis(1).stable(true)),
    );
    t.fails("np.sort(a, 2)", np::sort(&a, 2));
    let names = t.given("names = np.array(['pear', 'fig', 'apple'])");
    t.check("np.sort(names)", np::sort(&names, ()));
    t.check("np.argsort(names)", np::argsort(&names, ()));
    let gaps = t.given("gaps = np.array([2.0, np.nan, -1.0, np.inf, np.nan])");
    t.check("np.sort(gaps)", np::sort(&gaps, ()));
    t.check(
        "np.lexsort((a[0], a[1]))",
        np::lexsort((a.get(0).unwrap(), a.get(1).unwrap()), ()),
    );
    t.check("np.lexsort(a)", np::lexsort(&a, ()));
    t.check("np.lexsort(a, axis=0)", np::lexsort(&a, 0));
}

#[test]
fn partitions() {
    let t = test!(partitions);
    let a = t.given("a = rng.integers(0, 1000, size=(3, 9))");
    t.check("np.sort(np.partition(a, 3)[:, :3])", {
        let parts = np::partition(&a, 3, ()).unwrap();
        np::sort(parts.get((.., ..3)).unwrap(), ())
    });
    t.check(
        "np.partition(a, 3)[:, 3]",
        np::partition(&a, 3, ()).unwrap().get((.., 3)),
    );
    t.check(
        "np.partition(a, [2, -1], axis=None)[[2, -1]]",
        np::partition(&a, [2, -1], None).unwrap().get([2, -1]),
    );
    t.check(
        "np.argpartition(a[0], 4)[4]",
        np::argpartition(a.get(0).unwrap(), 4, ()).unwrap().get(4),
    );
    t.fails("np.partition(a, 9)", np::partition(&a, 9, ()));
    t.fails("np.partition(a, 0.5)", np::partition(&a, 0.5, ()));
}

#[test]
fn searching() {
    let t = test!(searching);
    let a = t.given("a = np.array([1, 3, 3, 8], 'i1')");
    t.check("np.searchsorted(a, 3)", np::searchsorted(&a, 3, ()));
    t.check(
        "np.searchsorted(a, 3, side='right')",
        np::searchsorted(&a, 3, Side::Right),
    );
    t.check(
        "a.searchsorted([[0, 2.5], [8, 9]])",
        a.searchsorted(np::array([[0.0, 2.5], [8.0, 9.0]]), ()),
    );
    let mixed = t.given("mixed = np.array([30, 10, 20])");
    t.check(
        "np.searchsorted(mixed, [5, 15, 35], sorter=np.argsort(mixed))",
        np::searchsorted(
            &mixed,
            [5, 15, 35],
            SearchSorted::new().sorter(mixed.argsort(()).unwrap()),
        ),
    );
    t.fails(
        "np.searchsorted(mixed, 5, sorter=[0, 1])",
        np::searchsorted(&mixed, 5, SearchSorted::new().sorter([0, 1])),
    );
}

#[test]
fn complex_numbers() {
    let t = test!(complex_numbers);
    let a = t.given("a = rng.integers(0, 9, size=(2, 5))");
    t.check("np.sort_complex(a)", np::sort_complex(&a));
    t.check(
        "np.sort_complex(a.astype('i2'))",
        np::sort_complex(a.astype("i2").unwrap()),
    );
    t.check(
        "np.sort_complex(a.astype('i4'))",
        np::sort_complex(a.astype("i4").unwrap()),
    );
    t.check(
        "np.sort_complex(a.astype('f4'))",
        np::sort_complex(a.astype("f4").unwrap()),
    );
    let z = t.given("z = np.array([1 + 2j, 1 - 1j, 0.5, np.nan, 3j], 'c8')");
    t.check("np.sort_complex(z)", np::sort_complex(&z));
    t.fails("np.sort_complex(5)", np::sort_complex(5));
}
