//! Selecting elements by their indices, and finding indices.

use np::prelude::*;
use np::{Casting, ClipMode, CopyTo, Diagonal, Order, RavelMultiIndex, Select, Take, axis};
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

/// The array after a function changed it.
fn changed(array: &Array, change: impl FnOnce(&mut Array) -> np::Result<()>) -> np::Result<Array> {
    let mut copy = array.clone();
    change(&mut copy)?;
    Ok(copy)
}

#[test]
fn writing() {
    let t = test!(writing);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let small = t.given("small = np.array([1, 2, 3], 'i1')");
    t.check(
        "(c := a.copy(), np.put(c, [0, -1, 2], [7, 8]))[0]",
        changed(&a, |a| np::put(a, [0, -1, 2], [7, 8], ())),
    );
    t.check(
        "(c := a.copy(), c.put([[0, 9], [-9, 1]], -1.5, mode='wrap'))[0]",
        changed(&a, |a| a.put([[0, 9], [-9, 1]], -1.5, ClipMode::Wrap)),
    );
    t.check(
        "(c := a.copy(), np.put(c, [9, -9], [7, 8], 'clip'))[0]",
        changed(&a, |a| np::put(a, [9, -9], [7, 8], ClipMode::Clip)),
    );
    t.check(
        "(c := a.copy(), np.put(c, [1, 2], []))[0]",
        changed(&a, |a| np::put(a, [1, 2], Vec::<f64>::new(), ())),
    );
    t.fails(
        "np.put(a.copy(), 6, 0)",
        changed(&a, |a| np::put(a, 6, 0, ())),
    );
    t.fails(
        "np.put(small.copy(), 0, 300)",
        changed(&small, |a| np::put(a, 0, 300, ())),
    );
    t.check(
        "(c := a.copy(), np.putmask(c, a > 1, [10, 20, 30, 40]))[0]",
        changed(&a, |c| np::putmask(c, a.greater(1), [10, 20, 30, 40])),
    );
    t.fails(
        "np.putmask(small.copy(), [True, False, True], np.array([300, 1]))",
        changed(&small, |c| {
            np::putmask(c, [true, false, true], np::array([300, 1]))
        }),
    );
    // Unlike arrays, lists of numbers have no dtype in Python.
    t.check(
        "(c := small.copy(), np.putmask(c, [True, False, True], [7, 8.9]))[0]",
        changed(&small, |c| np::putmask(c, [true, false, true], [7.0, 8.9])),
    );
    t.fails(
        "np.putmask(small.copy(), [True, False, True], [1, 300])",
        changed(&small, |c| np::putmask(c, [true, false, true], [1, 300])),
    );
    t.check(
        "(c := small.copy(), np.place(c, [True, False, True], [7, 8]))[0]",
        changed(&small, |c| np::place(c, [true, false, true], [7, 8])),
    );
    t.fails(
        "np.put(small.copy(), [0, 1], [-7, -300])",
        changed(&small, |c| np::put(c, [0, 1], [-7, -300], ())),
    );
    t.check(
        "(c := small.copy(), np.put(c, [0, 1], np.array([-7, -300])))[0]",
        changed(&small, |c| np::put(c, [0, 1], np::array([-7, -300]), ())),
    );
    t.fails(
        "np.putmask(a.copy(), [True, False], 1)",
        changed(&a, |c| np::putmask(c, [true, false], 1)),
    );
    t.check(
        "(c := a.copy(), np.place(c, a > 1, [10, 20]))[0]",
        changed(&a, |c| np::place(c, a.greater(1), [10, 20])),
    );
    t.check(
        "(c := a.copy(), np.place(c, a > 9, []))[0]",
        changed(&a, |c| np::place(c, a.greater(9), Vec::<i64>::new())),
    );
    t.fails(
        "np.place(a.copy(), a > 1, [])",
        changed(&a, |c| np::place(c, a.greater(1), Vec::<i64>::new())),
    );
    t.fails(
        "np.place(a.copy(), [True], 1)",
        changed(&a, |c| np::place(c, [true], 1)),
    );
}

#[test]
fn put_along_axis() {
    let t = test!(put_along_axis);
    let a = t.given("a = rng.integers(0, 100, size=(3, 4))");
    t.check(
        "(c := a.copy(), np.put_along_axis(c, np.argmax(c, 1, keepdims=True), -1, 1))[0]",
        changed(&a, |c| {
            let largest = c.argmax(axis(1).keepdims(true))?;
            np::put_along_axis(c, largest, -1, 1)
        }),
    );
    t.check(
        "(c := a.copy(), np.put_along_axis(c, np.argsort(a), a, -1))[0]",
        changed(&a, |c| np::put_along_axis(c, np::argsort(&a, ())?, &a, ())),
    );
    t.check(
        "(c := a.copy(), np.put_along_axis(c, np.array([[0, 1, -1, 2]]), [[5, 6, 7, 8]], 0))[0]",
        changed(&a, |c| {
            np::put_along_axis(c, [[0, 1, -1, 2]], [[5, 6, 7, 8]], 0)
        }),
    );
    t.check(
        "(c := a.copy(), np.put_along_axis(c, np.array([0, 5, -1]), [7, 8, 9], None))[0]",
        changed(&a, |c| np::put_along_axis(c, [0, 5, -1], [7, 8, 9], None)),
    );
    t.check(
        "(c := a.copy(), np.put_along_axis(c, np.array([0, 5, -1]), 7, None))[0]",
        changed(&a, |c| np::put_along_axis(c, [0, 5, -1], 7, None)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([[0, 1]]), 7, None)",
        changed(&a, |c| np::put_along_axis(c, [[0, 1]], 7, None)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([0, 5, 1]), [7, 8], None)",
        changed(&a, |c| np::put_along_axis(c, [0, 5, 1], [7, 8], None)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([0, 12]), 7, None)",
        changed(&a, |c| np::put_along_axis(c, [0, 12], 7, None)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([0, 1]), 7, 0)",
        changed(&a, |c| np::put_along_axis(c, [0, 1], 7, 0)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([[4]]), 7, 1)",
        changed(&a, |c| np::put_along_axis(c, [[4]], 7, 1)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([[0.0]]), 7, 1)",
        changed(&a, |c| np::put_along_axis(c, [[0.0]], 7, 1)),
    );
    t.fails(
        "np.put_along_axis(a.copy(), np.array([[0]]), 7, 2)",
        changed(&a, |c| np::put_along_axis(c, [[0]], 7, 2)),
    );
}

#[test]
fn copyto() {
    let t = test!(copyto);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let small = t.given("small = np.array([1, 2, 3], 'f4')");
    let unsafely = || CopyTo::new().casting(Casting::Unsafe);
    t.check(
        "(c := a.copy(), np.copyto(c, [7, 8, 9]))[0]",
        changed(&a, |c| np::copyto(c, [7, 8, 9], ())),
    );
    t.check(
        "(c := a.copy(), np.copyto(c, 0, where=a % 2 == 1))[0]",
        changed(&a, |c| {
            np::copyto(c, 0, CopyTo::new().where_((&a % 2).equal(1)))
        }),
    );
    t.check(
        "(c := a.copy(), np.copyto(c, [[7], [8]], where=[True, False, True]))[0]",
        changed(&a, |c| {
            np::copyto(c, [[7], [8]], CopyTo::new().where_([true, false, true]))
        }),
    );
    t.check(
        "(c := a.copy(), np.copyto(c, 2.7, 'unsafe'))[0]",
        changed(&a, |c| np::copyto(c, 2.7, Casting::Unsafe)),
    );
    t.check(
        "(c := small.copy(), np.copyto(c, np.array([0.1, 0.2, 0.3])))[0]",
        changed(&small, |c| np::copyto(c, [0.1, 0.2, 0.3], ())),
    );
    t.check(
        "(c := small.copy(), np.copyto(c, True))[0]",
        changed(&small, |c| np::copyto(c, true, ())),
    );
    t.fails(
        "np.copyto(small.copy(), np.array([0.1, 0.2, 0.3]), 'safe')",
        changed(&small, |c| np::copyto(c, [0.1, 0.2, 0.3], Casting::Safe)),
    );
    t.fails(
        "np.copyto(a.copy(), 2.5)",
        changed(&a, |c| np::copyto(c, 2.5, ())),
    );
    t.fails(
        "np.copyto(a.copy(), [1.5, 2.5, 3.5])",
        changed(&a, |c| np::copyto(c, [1.5, 2.5, 3.5], ())),
    );
    t.fails(
        "np.copyto(a.copy(), [1, 2])",
        changed(&a, |c| np::copyto(c, [1, 2], ())),
    );
    t.fails(
        "np.copyto(a.copy(), 1, 'unsafe', where=[True, False])",
        changed(&a, |c| np::copyto(c, 1, unsafely().where_([true, false]))),
    );
    // What is refused leaves the array as it was, and other owners never see a change.
    let mut b = a.clone();
    np::copyto(&mut b, "x", ()).unwrap_err();
    assert_eq!(a, b);
    np::copyto(&mut b.slice_mut(0).unwrap(), a.get(1).unwrap(), ()).unwrap();
    assert_eq!(b, [[3, 4, 5], [3, 4, 5]]);
    np::copyto(b.slice_mut(0).unwrap(), 0, ()).unwrap();
    assert_eq!(b, [[0, 0, 0], [3, 4, 5]]);
    assert_eq!(a, [[0, 1, 2], [3, 4, 5]]);
    let mut part = b.view_mut().unwrap();
    part.put(0, 9, ()).unwrap();
    np::put(&mut part, 1, 8, ()).unwrap();
    assert_eq!(b, [[9, 8, 0], [3, 4, 5]]);
}

#[test]
fn choose() {
    let t = test!(choose);
    let small = t.given("small = np.array([1, 2, 3], 'i1')");
    t.check(
        "np.choose([2, 0, 1], [[1, 2, 3], [10, 20, 30], [100, 200, 300]])",
        np::choose([2, 0, 1], [[1, 2, 3], [10, 20, 30], [100, 200, 300]], ()),
    );
    t.check(
        "np.choose([0, 1, 0], (small, 5))",
        np::choose([0, 1, 0], (&small, 5), ()),
    );
    t.check(
        "np.choose([0, 1, 0], (small, 300))",
        np::choose([0, 1, 0], (&small, 300), ()),
    );
    t.check(
        "np.choose([0, 1, 0], (small, 0.5))",
        np::choose([0, 1, 0], (&small, 0.5), ()),
    );
    t.check(
        "np.array([[0], [1]]).choose([small, [4.5, 5.5, 6.5]])",
        np::array([[0], [1]]).choose((&small, [4.5, 5.5, 6.5]), ()),
    );
    t.check(
        "np.choose([-1, 5, 1], [10, 20, 30], mode='wrap')",
        np::choose([-1, 5, 1], [10, 20, 30], ClipMode::Wrap),
    );
    t.check(
        "np.choose([-1, 5, 1], [10, 20, 30], mode='clip')",
        np::choose([-1, 5, 1], [10, 20, 30], ClipMode::Clip),
    );
    t.check(
        "np.choose([True, False], ['a', 'bcd'])",
        np::choose([true, false], ["a", "bcd"], ()),
    );
    t.fails("np.choose([-1], [1, 2])", np::choose([-1], [1, 2], ()));
    t.fails(
        "np.choose([0, 1], [])",
        np::choose([0, 1], Vec::<i64>::new(), ()),
    );
    t.fails("np.choose([1.5], [1, 2])", np::choose([1.5], [1, 2], ()));
    t.fails(
        "np.choose([0, 1, 0], [[1, 2], [3, 4]])",
        np::choose([0, 1, 0], [[1, 2], [3, 4]], ()),
    );
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    t.check(
        "np.extract(a % 2 == 1, a)",
        np::extract((&a % 2).equal(1), &a),
    );
    t.check("np.extract([1, 0, 1], a)", np::extract([1, 0, 1], &a));
    t.check("np.extract(True, 5)", np::extract(np::array(true), 5));
    t.fails(
        "np.extract([1, 0, 1], [1, 2])",
        np::extract([1, 0, 1], [1, 2]),
    );
}

#[test]
fn select() {
    let t = test!(select);
    let x = t.given("x = np.arange(6)");
    let small = t.given("small = np.array([1, 2], 'u1')");
    let (low, high) = (x.less(3), x.greater(1));
    t.check(
        "np.select([x < 3, x > 1], [x, x**2])",
        np::select([&low, &high], [&x, &x.pow(2)], ()),
    );
    t.check(
        "np.select([x < 3, x > 4], [x, 2.5], 42)",
        np::select([&low, &x.greater(4)], (&x, 2.5), 42),
    );
    t.check(
        "np.select([x < 3], [x], default=x[::-1])",
        np::select(
            [&low],
            [&x],
            Select::new().default(np::flip(&x, ()).unwrap()),
        ),
    );
    t.check(
        "np.select([[[True], [False]]], [[1, 2, 3]], -1)",
        np::select([[[true], [false]]], [[1, 2, 3]], -1),
    );
    t.check(
        "np.select([np.array(True)], [[1, 2]])",
        np::select([np::array(true)], [[1, 2]], ()),
    );
    t.check(
        "np.select([[True, False]], [small], 5)",
        np::select([[true, false]], [&small], 5),
    );
    t.check(
        "np.select([[True, False]], [small], 300)",
        np::select([[true, false]], [&small], 300),
    );
    t.check(
        "np.select([[True, False]], [small], 2.5)",
        np::select([[true, false]], [&small], 2.5),
    );
    t.check(
        "np.select([[True, False]], ['a'], np.array('bcd'))",
        np::select([[true, false]], ["a"], np::array("bcd")),
    );
    t.fails(
        "np.select([[True, False]], [5], small)",
        np::select([[true, false]], [5], &small),
    );
    t.fails(
        "np.select([x < 3], [x, x])",
        np::select([&low], [&x, &x], ()),
    );
    t.fails(
        "np.select([], [])",
        np::select(Vec::<Array>::new(), Vec::<Array>::new(), ()),
    );
    t.fails("np.select([x], [x])", np::select([&x], [&x], ()));
    t.fails(
        "np.select([x < 3], [[1, 2]])",
        np::select([&low], [[1, 2]], ()),
    );
    t.fails(
        "np.select([x < 3], [np.array(['a'])], np.array('2020', 'M8[Y]'))",
        np::select([&low], [["a"]], np::array("2020").astype("M8[Y]").unwrap()),
    );
}

#[test]
fn piecewise() {
    let t = test!(piecewise);
    let x = t.given("x = np.array([-4.0, -1.0, 0.0, 9.0])");
    let whole = t.given("whole = np.array([1, 2], 'u1')");
    let (low, high) = (x.less(0), x.greater(0));
    t.check(
        "np.piecewise(x, [x < 0, x >= 0], [-1, 1])",
        np::piecewise(&x, [&low, &!&low], [-1, 1]),
    );
    t.check(
        "np.piecewise(x, [x < 0, x > 0], [lambda x: -x, np.sqrt, 100])",
        np::piecewise(&x, [&low, &high], (|x: Array| -x, np::sqrt, 100)),
    );
    t.check(
        "np.piecewise(x, [x < 0, x > 0], [lambda x: -x, lambda x: x * 2])",
        np::piecewise(&x, [&low, &high], (|x: Array| Ok(-x), |x: Array| x * 2)),
    );
    t.check("np.piecewise(x, x < 0, [7])", np::piecewise(&x, &low, [7]));
    t.check(
        "np.piecewise(x, x < 0, [lambda x: x.sum(), 8])",
        np::piecewise(&x, &low, (|x: Array| x.sum(()), 8)),
    );
    t.check(
        "np.piecewise(x, [x > 50], [lambda x: 1 / 0, 8])",
        np::piecewise(
            &x,
            [x.greater(50)],
            (|_: Array| -> Array { panic!("not needed") }, 8),
        ),
    );
    t.check(
        "np.piecewise(x, [x < 0], [[5, 6], 1])",
        np::piecewise(&x, [&low], ([5, 6], 1)),
    );
    t.check(
        "np.piecewise(np.array(-5.0), [False], [7, lambda x: -x])",
        np::piecewise(np::array(-5.0), np::array([false]), (7, |x: Array| -x)),
    );
    t.check(
        "np.piecewise(whole, [[True, False]], [2.7, 1])",
        np::piecewise(&whole, [[true, false]], (2.7, 1)),
    );
    t.fails(
        "np.piecewise(whole, [[True, False]], [300, 1])",
        np::piecewise(&whole, [[true, false]], (300, 1)),
    );
    t.fails(
        "np.piecewise(x, [x < 0], [1, 2, 3])",
        np::piecewise(&x, [&low], (1, 2, 3)),
    );
    t.fails(
        "np.piecewise(x, [x < 0, x > 0], [1])",
        np::piecewise(&x, [&low, &high], vec![1]),
    );
    t.fails(
        "np.piecewise(x, [], [1])",
        np::piecewise(&x, Vec::<Array>::new(), [1]),
    );
    t.fails(
        "np.piecewise(x, [[True, False]], [1])",
        np::piecewise(&x, [[true, false]], [1]),
    );
    let error = np::piecewise(
        &x,
        [&low],
        (|_: Array| Err::<Array, _>(np::Error::new(np::ErrorKind::Value, "no")),),
    );
    assert_eq!(error.unwrap_err().message(), "no");
}

#[test]
fn applying() {
    let t = test!(applying);
    let a = t.given("a = rng.integers(0, 100, size=(2, 3, 4))");
    t.check(
        "np.apply_along_axis(np.sum, 1, a)",
        np::apply_along_axis(|x| x.sum(()), 1, &a),
    );
    t.check(
        "np.apply_along_axis(np.sort, 0, a)",
        np::apply_along_axis(|x| np::sort(x, ()), 0, &a),
    );
    t.check(
        "np.apply_along_axis(np.diff, -1, a)",
        np::apply_along_axis(|x| np::diff(x, ()), -1, &a),
    );
    t.check(
        "np.apply_along_axis(np.diag, 1, a)",
        np::apply_along_axis(|x| np::diag(x, ()).map(|x| x.to_owned()), 1, &a),
    );
    t.check(
        "np.apply_along_axis(lambda x: 2.5, 1, a)",
        np::apply_along_axis(|_| 2.5, 1, &a),
    );
    t.check(
        "np.apply_along_axis(lambda x: x[0] > 50, 1, a)",
        np::apply_along_axis(|x| Ok(x.at::<i64>(0)? > 50), 1, &a),
    );
    t.check(
        "np.apply_along_axis(np.cumsum, 0, a[0, 0])",
        np::apply_along_axis(|x| np::cumsum(x, ()), 0, a.get((0, 0)).unwrap()),
    );
    t.check(
        "np.apply_along_axis(np.sum, 1, np.zeros((2, 0)))",
        np::apply_along_axis(|x| x.sum(()), 1, np::zeros((2, 0), ()).unwrap()),
    );
    t.fails(
        "np.apply_along_axis(np.sum, 0, np.zeros((2, 0)))",
        np::apply_along_axis(|x| x.sum(()), 0, np::zeros((2, 0), ()).unwrap()),
    );
    t.fails(
        "np.apply_along_axis(np.sum, 3, a)",
        np::apply_along_axis(|x| x.sum(()), 3, &a),
    );
    t.check(
        "np.apply_over_axes(np.sum, a, (0, -1))",
        np::apply_over_axes(np::sum, &a, (0, -1)),
    );
    t.check(
        "np.apply_over_axes(np.sum, a, 1)",
        np::apply_over_axes(np::sum, &a, 1),
    );
    t.check(
        "np.apply_over_axes(np.cumsum, a, [0, 2])",
        np::apply_over_axes(np::cumsum, &a, [0, 2]),
    );
    t.fails(
        "np.apply_over_axes(lambda x, axis: x.sum(), a, 0)",
        np::apply_over_axes(|x, _| x.sum(()), &a, 0),
    );
    t.fails(
        "np.apply_over_axes(np.sum, a, 3)",
        np::apply_over_axes(np::sum, &a, 3),
    );
}

#[test]
fn going_over_indices() {
    let t = test!(going_over_indices);
    let a = t.given("a = np.arange(6).reshape(2, 3)[:, ::-1]");
    let indices = np::ndindex((2, 3)).unwrap().map(|(i, j)| [i, j]);
    t.check(
        "np.array(list(np.ndindex(2, 3)))",
        np::array(indices.collect::<Vec<_>>()),
    );
    let (places, values): (Vec<_>, Vec<i64>) = np::ndenumerate::<i64, _>(&a)
        .unwrap()
        .map(|((i, j), x)| ([i, j], x))
        .unzip();
    t.check(
        "np.array([i for i, x in np.ndenumerate(a)])",
        np::array(places),
    );
    t.check(
        "np.array([x for i, x in np.ndenumerate(a)])",
        np::array(values),
    );
    assert_eq!(np::ndindex::<()>(()).unwrap().count(), 1);
    assert_eq!(np::ndindex::<(usize, usize)>((3, 0)).unwrap().count(), 0);
    let mut indices = np::ndindex::<(usize, usize, usize)>((4, 5, 6)).unwrap();
    indices.next();
    assert_eq!(indices.len(), 119);
    t.fails("np.ndindex(2, -1)", np::ndindex::<(usize, usize)>((2, -1)));
    let error = np::ndindex::<(usize, usize)>(3).unwrap_err();
    assert_eq!(
        error.message(),
        "not enough values to unpack (expected 2, got 1)"
    );
    np::ndenumerate::<i64, (usize,)>(&a).unwrap_err();
}
