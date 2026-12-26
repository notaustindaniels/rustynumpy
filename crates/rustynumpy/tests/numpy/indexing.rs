//! Selecting elements by their indices, and finding indices.

use np::{ClipMode, Diagonal, Order, RavelMultiIndex, Take, axis};
use rustynumpy as np;

#[test]
fn taking() {
    let t = test!(taking);
    let a = t.given("a = rng.integers(0, 100, size=(3, 4))");
    t.check("np.take(a, [0, -1, 5])", np::take(&a, [0, -1, 5], ()));
    t.check("a.take([[0, 1], [2, 0]], 1)", a.take([[0, 1], [2, 0]], 1));
    t.check("np.take(a, 2, axis=0)", np::take(&a, 2, 0));
    t.fails("np.take(a, 12)", np::take(&a, 12, ()));
    t.fails("np.take(a, 3, axis=0)", np::take(&a, 3, 0));
    t.check(
        "np.take(a, [13, -14], mode='wrap')",
        np::take(&a, [13, -14], Take::new().mode(ClipMode::Wrap)),
    );
    t.check(
        "np.take(a, [7, -7], axis=1, mode='clip')",
        np::take(&a, [7, -7], Take::new().axis(1).mode(ClipMode::Clip)),
    );
    let order = t.given("order = np.argsort(a, 1)");
    t.check(
        "np.take_along_axis(a, order, 1)",
        np::take_along_axis(&a, &order, 1),
    );
    t.check(
        "np.take_along_axis(a, order)",
        np::take_along_axis(&a, &order, ()),
    );
    t.check(
        "np.take_along_axis(a, np.array([3, 1]), None)",
        np::take_along_axis(&a, [3, 1], None),
    );
    let smallest = a.argmin(axis(0).keepdims(true)).unwrap();
    t.check(
        "np.take_along_axis(a, np.argmin(a, 0, keepdims=True), 0)",
        np::take_along_axis(&a, smallest, 0),
    );
    t.fails(
        "np.take_along_axis(a, np.array([0, 1]), 1)",
        np::take_along_axis(&a, [0, 1], 1),
    );
    t.fails(
        "np.take_along_axis(a, np.zeros((3, 4)), 1)",
        np::take_along_axis(&a, np::zeros((3, 4), ()).unwrap(), 1),
    );
    t.check(
        "np.compress([True, False, True], a, 0)",
        np::compress([true, false, true], &a, 0),
    );
    t.check("a.compress([0, 1, 1])", a.compress([0, 1, 1], ()));
    t.fails(
        "np.compress([False] * 4 + [True], a, 1)",
        np::compress([false, false, false, false, true], &a, 1),
    );
}

#[test]
fn finding() {
    let t = test!(finding);
    let a = t.given("a = np.array([[0, 3, 0], [4, 0, 5]])");
    let [rows, columns] = np::nonzero(&a).unwrap().unpack().unwrap();
    t.check("np.nonzero(a)[0]", rows);
    t.check("np.nonzero(a)[1]", columns);
    t.fails("np.nonzero(5)", np::nonzero(5));
    t.check("np.argwhere(a)", np::argwhere(&a));
    t.check("np.argwhere(a > 9)", np::argwhere(a.greater(9)));
    t.check("np.argwhere(5)", np::argwhere(5));
    t.check("np.flatnonzero(a)", np::flatnonzero(&a));
    t.check("np.flatnonzero(5)", np::flatnonzero(5));
    let index = np::unravel_index([1, 5], (2, 3), ()).unwrap();
    t.check("np.unravel_index([1, 5], (2, 3))[0]", &index[0]);
    t.check("np.unravel_index([1, 5], (2, 3))[1]", &index[1]);
    t.check(
        "np.unravel_index(4, (2, 3), 'F')[1]",
        &np::unravel_index(4, (2, 3), Order::F).unwrap()[1],
    );
    t.fails(
        "np.unravel_index(6, (2, 3))",
        np::unravel_index(6, (2, 3), ()),
    );
    t.check(
        "np.ravel_multi_index(([1, 0], [2, 1]), (2, 3))",
        np::ravel_multi_index(([1, 0], [2, 1]), (2, 3), ()),
    );
    t.check(
        "np.ravel_multi_index(([1, 5], [4, 1]), (2, 3), mode=('clip', 'wrap'), order='F')",
        np::ravel_multi_index(
            ([1, 5], [4, 1]),
            (2, 3),
            RavelMultiIndex::new()
                .mode([ClipMode::Clip, ClipMode::Wrap])
                .order(Order::F),
        ),
    );
    t.fails(
        "np.ravel_multi_index(([2], [0]), (2, 3))",
        np::ravel_multi_index(([2], [0]), (2, 3), ()),
    );
}

#[test]
fn choosing() {
    let t = test!(choosing);
    let a = t.given("a = np.array([-2, 5, -3], 'i2')");
    t.check("np.where(a < 0, 0, a)", np::where_(a.less(0), 0, &a));
    t.check("np.where(a < 0, 0.5, a)", np::where_(a.less(0), 0.5, &a));
    t.check("np.where(a, [[1], [2]], 7)", np::where_(&a, [[1], [2]], 7));
    t.check(
        "np.where([True, False], True, False)",
        np::where_([true, false], true, false),
    );
    t.fails("np.where(a, a, [1, 2])", np::where_(&a, &a, [1, 2]));
}

#[test]
fn diagonals() {
    let t = test!(diagonals);
    let a = t.given("a = np.arange(24).reshape(2, 3, 4)");
    t.check("np.diagonal(a)", np::diagonal(&a, ()));
    t.check(
        "np.diagonal(a, 1, 1, 2)",
        np::diagonal(&a, Diagonal::new().offset(1).axis1(1).axis2(2)),
    );
    t.check("a[0].diagonal(-1)", a.get(0).unwrap().diagonal(-1));
    t.fails("np.diagonal([1, 2])", np::diagonal([1, 2], ()));
    t.fails(
        "np.diagonal(a, 0, 1, 1)",
        np::diagonal(&a, Diagonal::new().axis1(1)),
    );
    t.check("np.trace(a)", np::trace(&a, ()));
    t.check(
        "np.trace(a, 1, -2, -1)",
        np::trace(&a, np::Trace::new().offset(1).axis1(-2).axis2(-1)),
    );
    t.check("np.trace(a, 1)", np::trace(&a, 1));
    t.check("a.trace(dtype='f4')", {
        a.trace(np::Trace::new().dtype(np::float32))
    });
}
