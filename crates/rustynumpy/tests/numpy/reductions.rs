//! `sum`, `mean` and similar functions.

use np::axis;
use rustynumpy as np;

#[test]
fn sums() {
    let t = test!(sums);
    let a = t.given("a = rng.normal(size=(3, 4, 5))");
    t.check("np.sum(a)", np::sum(&a, ()));
    t.check("a.sum(1)", a.sum(1));
    t.check(
        "a.sum((0, -1), keepdims=True)",
        a.sum(axis((0, -1)).keepdims(true)),
    );
    t.check("np.prod(a, 2)", np::prod(&a, 2));
    t.fails("a.sum(3)", a.sum(3));
    t.fails("a.sum((0, 0))", a.sum((0, 0)));
    let small = t.given("small = np.array([[100, 100], [27, 100]], 'i1')");
    t.check("small.sum()", small.sum(()));
    t.check("small.sum(0, dtype='i1')", small.sum(axis(0).dtype("i1")));
    t.check("small.prod(1, initial=2)", small.prod(axis(1).initial(2)));
    let mask = t.given("mask = np.array([[True, False], [False, False]])");
    t.check("small.sum(1, where=mask)", small.sum(axis(1).where_(&mask)));
    t.fails("small.max(1, where=mask)", small.max(axis(1).where_(&mask)));
    t.check(
        "small.max(1, where=mask, initial=-5)",
        small.max(axis(1).where_(&mask).initial(-5)),
    );
    let complex = t.given("z = np.array([1 + 2j, 3 - 4j], 'c8')");
    t.check("z.sum()", complex.sum(()));
    t.check("z.prod()", complex.prod(()));
}

#[test]
fn largest_and_smallest() {
    let t = test!(largest_and_smallest);
    let a = t.given("a = rng.integers(-50, 50, size=(4, 6))");
    t.check("a.max()", a.max(()));
    t.check("a.min(-1)", a.min(-1));
    t.check("np.amax(a, 1)", np::amax(&a, 1));
    t.check("np.amin(a)", np::amin(&a, ()));
    t.check("a.argmax(0)", a.argmax(0));
    t.check(
        "a.argmin(1, keepdims=True)",
        a.argmin(axis(1).keepdims(true)),
    );
    let gaps = t.given("gaps = np.array([1.5, np.nan, -np.inf])");
    t.check("gaps.max()", gaps.max(()));
    t.check("gaps.argmin()", gaps.argmin(()));
    let empty = t.given("empty = np.zeros((0, 3))");
    t.fails("empty.max()", empty.max(()));
    t.check("empty.max(1)", empty.max(1));
    t.fails("empty.argmax(0)", empty.argmax(0));
    let days = t.given("days = np.array(['2024-02-28', 'NaT', '2024-03-01'], 'M8[D]')");
    t.check("days.max()", days.max(()));
}

#[test]
fn means() {
    let t = test!(means);
    let a = t.given("a = rng.normal(size=(5, 7))");
    t.check("a.mean(0)", a.mean(0));
    t.check("a.var(1)", a.var(1));
    t.check("a.std(ddof=1)", a.std(np::Var::new().ddof(1)));
    t.check(
        "a.var(0, keepdims=True, ddof=0.5)",
        a.var(axis(0).keepdims(true).ddof(0.5)),
    );
    let mask = t.given("mask = rng.random((5, 7)) > 0.4");
    t.check("a.mean(1, where=mask)", a.mean(axis(1).where_(&mask)));
    t.check("a.std(1, where=mask)", a.std(axis(1).where_(&mask)));
    let halves = t.given("halves = np.linspace(0, 1000, 77, dtype='f2').reshape(7, 11)");
    t.check("halves.mean()", halves.mean(()));
    t.check("halves.std(0)", halves.std(0));
    t.check(
        "halves.mean(1, dtype='f8')",
        halves.mean(axis(1).dtype("f8")),
    );
    let integers = t.given("integers = np.arange(12, dtype='u1').reshape(3, 4)");
    t.check("integers.mean(0)", integers.mean(0));
    t.check("integers.var()", integers.var(()));
    let complex = t.given("z = rng.normal(size=6) + 1j * rng.normal(size=6)");
    t.check("z.mean()", complex.mean(()));
    t.check("z.std()", complex.std(()));
    let empty = t.given("empty = np.zeros((0, 3))");
    t.check("empty.mean(0)", empty.mean(0));
    t.check("empty.var(1)", empty.var(1));
    t.fails("np.array(['a']).mean()", np::array(["a"]).mean(()));
}

#[test]
fn truth() {
    let t = test!(truth);
    let a = t.given("a = np.array([[0, 1, 0], [2, 3, 4]])");
    t.check("a.any(0)", a.any(0));
    t.check("a.all()", a.all(()));
    t.check("a.all(1, keepdims=True)", a.all(axis(1).keepdims(true)));
    t.check("np.any(a > 5)", np::any(a.greater(5), ()));
    t.check("np.all([])", np::all(np::zeros(0, ()).unwrap(), ()));
    let texts = t.given("texts = np.array(['', 'a'])");
    t.check("texts.any()", texts.any(()));
    t.check("texts.all()", texts.all(()));
}
