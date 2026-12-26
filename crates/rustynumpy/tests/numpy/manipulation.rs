//! Joining arrays, and other shapes of them.

use np::{BitOrder, Join, Order, PackBits, Rot90, Trim, TrimZeros, UnpackBits};
use rustynumpy as np;

#[test]
fn joining() {
    let t = test!(joining);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let b = t.given("b = np.arange(3.0)");
    t.check("np.hstack((a, a))", np::hstack((&a, &a)));
    t.check("np.hstack((b, [7]))", np::hstack((&b, [7])));
    t.check("np.hstack((1, 2.5))", np::hstack((1, 2.5)));
    t.fails("np.hstack((a, b))", np::hstack((&a, &b)));
    t.check("np.vstack((a, b))", np::vstack((&a, &b)));
    t.check("np.vstack((1, 2))", np::vstack((1, 2)));
    t.fails("np.vstack((a, [1, 2]))", np::vstack((&a, [1, 2])));
    t.check("np.append(a, b)", np::append(&a, &b, ()));
    t.check(
        "np.append(a, [[9, 9, 9]], axis=0)",
        np::append(&a, [[9, 9, 9]], 0),
    );
    t.check("np.append(b, 5)", np::append(&b, 5, ()));
    t.fails("np.append(a, b, axis=0)", np::append(&a, &b, 0));
    t.check(
        "np.concat((a, a), 1, dtype='f4')",
        np::concat((&a, &a), Join::new().axis(1).dtype("f4")),
    );
    t.check("np.stack((b, b, b), -1)", np::stack((&b, &b, &b), -1));
    t.check("np.vstack(a)", np::vstack(&a));
}

#[test]
fn axes() {
    let t = test!(axes);
    let a = t.given("a = np.arange(24).reshape(2, 3, 4)");
    t.check("np.transpose(a)", np::transpose(&a, ()));
    t.check(
        "np.permute_dims(a, (1, -1, 0))",
        np::permute_dims(&a, (1, -1, 0)),
    );
    t.fails("np.transpose(a, (1, 1, 0))", np::transpose(&a, (1, 1, 0)));
    t.check("np.matrix_transpose(a)", np::matrix_transpose(&a));
    t.fails("np.matrix_transpose([1, 2])", np::matrix_transpose([1, 2]));
    t.check("np.swapaxes(a, 0, -1)", np::swapaxes(&a, 0, -1));
    t.fails("np.swapaxes(a, 0, 3)", np::swapaxes(&a, 0, 3));
    t.check("np.moveaxis(a, 0, -1)", np::moveaxis(&a, 0, -1));
    t.check(
        "np.moveaxis(a, (0, 1), (-1, 0))",
        np::moveaxis(&a, (0, 1), (-1, 0)),
    );
    t.check("np.moveaxis(a, (), ())", np::moveaxis(&a, (), ()));
    t.fails("np.moveaxis(a, 5, 0)", np::moveaxis(&a, 5, 0));
    t.fails("np.moveaxis(a, 0, -4)", np::moveaxis(&a, 0, -4));
    t.fails(
        "np.moveaxis(a, (0, 0), (1, 2))",
        np::moveaxis(&a, (0, 0), (1, 2)),
    );
    t.fails("np.moveaxis(a, (0, 1), 2)", np::moveaxis(&a, (0, 1), 2));
    t.check("np.expand_dims(a, 1)", np::expand_dims(&a, 1));
    t.check("np.expand_dims(a, (-1, 0))", np::expand_dims(&a, (-1, 0)));
    t.fails("np.expand_dims(a, 4)", np::expand_dims(&a, 4));
    t.fails("np.expand_dims(a, (0, -5))", np::expand_dims(&a, (0, -5)));
    let thin = t.given("thin = np.arange(3).reshape(1, 3, 1)");
    t.check("np.squeeze(thin)", np::squeeze(&thin, ()));
    t.check("np.squeeze(thin, 0)", np::squeeze(&thin, 0));
    t.fails("np.squeeze(thin, 1)", np::squeeze(&thin, 1));
    t.check("np.ravel(a, 'F')", np::ravel(&a, Order::F));
    t.check("np.ravel(a.T, 'K')", np::ravel(a.t(), Order::K));
    t.check("np.atleast_1d(3)", np::atleast_1d(3));
    t.check("np.atleast_2d([1, 2])", np::atleast_2d([1, 2]));
    t.check("np.atleast_2d(2.5)", np::atleast_2d(2.5));
    t.check("np.atleast_3d([1, 2])", np::atleast_3d([1, 2]));
    t.check("np.atleast_3d([[1, 2]])", np::atleast_3d([[1, 2]]));
    t.check("np.atleast_3d(a)", np::atleast_3d(&a));
}

#[test]
fn repeating() {
    let t = test!(repeating);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    t.check("np.repeat(a, 2)", np::repeat(&a, 2, ()));
    t.check(
        "np.repeat(a, [1, 0, 2], axis=1)",
        np::repeat(&a, [1, 0, 2], 1),
    );
    t.check("a.repeat(3, 0)", a.repeat(3, 0));
    t.fails("np.repeat(a, [1, 2], axis=1)", np::repeat(&a, [1, 2], 1));
    t.fails("np.repeat(a, -1)", np::repeat(&a, -1, ()));
    t.check("np.tile(a, 2)", np::tile(&a, 2));
    t.check("np.tile(a, (2, 1, 2))", np::tile(&a, (2, 1, 2)));
    t.check("np.tile(a, (0, 2))", np::tile(&a, (0, 2)));
    t.check("np.tile(5, 3)", np::tile(5, 3));
    t.check("np.tile(a, ())", np::tile(&a, ()));
    t.fails("np.tile(a, -1)", np::tile(&a, -1));
    let empty = t.given("empty = np.zeros((0, 2), 'i2')");
    t.check("np.tile(empty, (2, 2))", np::tile(&empty, (2, 2)));
    t.check("np.repeat(empty, 2, 1)", np::repeat(&empty, 2, 1));
    let [x, y] = np::broadcast_arrays(([1, 2], [[3], [4]]))
        .unwrap()
        .unpack()
        .unwrap();
    t.check("np.broadcast_arrays([1, 2], [[3], [4]])[0]", x);
    t.check("np.broadcast_arrays([1, 2], [[3], [4]])[1]", y);
    t.fails("np.broadcast_to(a, 4)", np::broadcast_to(&a, 4));
    t.fails("np.broadcast_to(a, ())", np::broadcast_to(&a, ()));
    t.fails(
        "np.broadcast_to(a, (2, 3, 5))",
        np::broadcast_to(&a, (2, 3, 5)),
    );
    t.fails(
        "np.broadcast_arrays([1, 2], [1, 2, 3])",
        np::broadcast_arrays(([1, 2], [1, 2, 3])),
    );
}

#[test]
fn moving() {
    let t = test!(moving);
    let a = t.given("a = np.arange(24).reshape(2, 3, 4)");
    t.check("np.flip(a)", np::flip(&a, ()));
    t.check("np.flip(a, (0, -1))", np::flip(&a, (0, -1)));
    t.fails("np.flip(a, 3)", np::flip(&a, 3));
    t.fails("np.flip(a, (1, 1))", np::flip(&a, (1, 1)));
    t.check("np.roll(a, 5)", np::roll(&a, 5, ()));
    t.check("np.roll(a, -1, 2)", np::roll(&a, -1, 2));
    t.check("np.roll(a, (1, 2), (0, 1))", np::roll(&a, (1, 2), (0, 1)));
    t.check("np.roll(a, 1, (1, 2))", np::roll(&a, 1, (1, 2)));
    t.check("np.roll(a, (1, 2), 1)", np::roll(&a, (1, 2), 1));
    t.check(
        "np.roll(a, (1, -6, 7), (0, 1, 2))",
        np::roll(&a, (1, -6, 7), (0, 1, 2)),
    );
    t.fails(
        "np.roll(a, (1, 2, 3), (0, 1))",
        np::roll(&a, (1, 2, 3), (0, 1)),
    );
    t.fails("np.roll(a, 1, 3)", np::roll(&a, 1, 3));
    t.check("np.roll([], 3)", np::roll(np::zeros(0, ()).unwrap(), 3, ()));
}

#[test]
fn joining_other_shapes() {
    let t = test!(joining_other_shapes);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let b = t.given("b = np.arange(3.0)");
    t.check("np.dstack((a, a))", np::dstack((&a, &a)));
    t.check("np.dstack((b, [1, 2, 3]))", np::dstack((&b, [1, 2, 3])));
    t.check("np.dstack((1, 2.5))", np::dstack((1, 2.5)));
    t.check("np.dstack([a])", np::dstack([&a]));
    t.fails("np.dstack((a, b))", np::dstack((&a, &b)));
    t.fails("np.dstack([])", np::dstack(Vec::<i64>::new()));
    t.check("np.column_stack((b, b))", np::column_stack((&b, &b)));
    t.check("np.column_stack((a.T, b))", np::column_stack((a.t(), &b)));
    t.check("np.column_stack((1, 2))", np::column_stack((1, 2)));
    t.check("np.column_stack(a)", np::column_stack(&a));
    t.check(
        "np.column_stack(['ab', 'c'])",
        np::column_stack(["ab", "c"]),
    );
    t.fails("np.column_stack((a, b))", np::column_stack((&a, &b)));
}

#[test]
fn block() {
    let t = test!(block);
    let a = t.given("a = np.arange(4).reshape(2, 2)");
    let row = t.given("row = np.array([[7.5, 8.5]])");
    let column = t.given("column = np.array([[1], [2]], 'i2')");
    t.check("np.block(a)", np::block(&a));
    t.check("np.block(3)", np::block(3));
    t.check("np.block([a, a])", np::block([&a, &a]));
    t.check("np.block([1, 2, 3])", np::block([1, 2, 3]));
    t.check("np.block([[1, 2], [3, 4]])", np::block([[1, 2], [3, 4]]));
    t.check(
        "np.block([[a, column], [row, 9]])",
        np::block(((&a, &column), (&row, 9))),
    );
    t.check("np.block([[row], [a]])", np::block([[&row], [&a]]));
    t.check(
        "np.block([[a, a.T], [a, a]])",
        np::block([vec![a.view(), a.t()], vec![a.view(), a.view()]]),
    );
    t.check(
        "np.block([a[0], a[1]])",
        np::block([a.get(0).unwrap(), a.get(1).unwrap()]),
    );
    t.check(
        "np.block([[a[0], 5], [row[0], 1j]])",
        np::block((
            (a.get(0).unwrap(), 5),
            (row.get(0).unwrap(), np::complex128::new(0.0, 1.0)),
        )),
    );
    t.check(
        "np.block([[[a, a]], [[a, a]]])",
        np::block([[[&a, &a]], [[&a, &a]]]),
    );
    t.check(
        "np.block([[np.ones((1, 2, 2)), np.zeros((1, 2, 2))]])",
        np::block([[np::ones((1, 2, 2), ()), np::zeros((1, 2, 2), ())].map(Result::unwrap)]),
    );
    t.check("np.block(['ab', 'c'])", np::block(["ab", "c"]));
    t.fails(
        "np.block([[a, a], [a]])",
        np::block([vec![&a, &a], vec![&a]]),
    );
    t.fails("np.block([[a, row]])", np::block([[&a, &row]]));
    t.fails("np.block([[a, a], a])", np::block(([&a, &a], &a)));
    t.fails(
        "np.block([[1, 2], [[3, 4]]])",
        np::block(([1, 2], [[3, 4]])),
    );
    let nothing: [&np::Array; 0] = [];
    t.fails("np.block([])", np::block(nothing));
    t.fails("np.block([[]])", np::block([nothing]));
    t.fails("np.block([[1], []])", np::block([vec![1], vec![]]));
    t.fails("np.block([a, []])", np::block((&a, nothing)));
}

#[test]
fn splitting() {
    let t = test!(splitting);
    let a = t.given("a = np.arange(24).reshape(4, 6)");
    let cube = t.given("cube = np.arange(24).reshape(2, 3, 4)");
    t.check("np.split(a, 2)", np::split(&a, 2, ()));
    t.check("np.split(a, 3, axis=1)", np::split(&a, 3, 1));
    t.check("np.split(a, 3, axis=-1)", np::split(&a, 3, -1));
    t.check("np.split(a, [1, 3])", np::split(&a, [1, 3], ()));
    t.check("np.split(a, (1, 3), 1)", np::split(&a, (1, 3), 1));
    t.check(
        "np.split(a, [3, 1, 9, -1])",
        np::split(&a, [3, 1, 9, -1], 0),
    );
    t.check(
        "np.split(a, np.array([2]), 1)",
        np::split(&a, vec![2usize], 1),
    );
    t.fails("np.split(a, 3)", np::split(&a, 3, ()));
    t.fails("np.split(a, 0)", np::split(&a, 0, ()));
    t.fails("np.split(a, -2)", np::split(&a, -2, ()));
    let error = "AxisError: axis 2 is out of bounds for array of dimension 2";
    t.fails_with("np.split(a, 2, 2)", np::split(&a, 2, 2), error);
    t.fails_with(
        "np.split(a, [1.5])",
        np::split(&a, [1.5], ()),
        "TypeError: slice indices must be integers or None or have an __index__ method",
    );
    t.check("np.array_split(a, 3)", np::array_split(&a, 3, ()));
    t.check("np.array_split(a, 4, axis=1)", np::array_split(&a, 4, 1));
    t.check("np.array_split(a, 6)", np::array_split(&a, 6, ()));
    t.check(
        "np.array_split([], 2)",
        np::array_split(np::zeros(0, ()).unwrap(), 2, ()),
    );
    t.check("np.array_split(a, [2])", np::array_split(&a, [2], ()));
    t.fails("np.array_split(a, 0)", np::array_split(&a, 0, ()));
    t.fails_with(
        "np.array_split(5, 1)",
        np::array_split(5, 1, ()),
        "AxisError: axis 0 is out of bounds for array of dimension 0",
    );
    t.check("np.hsplit(a, 2)", np::hsplit(&a, 2));
    t.check("np.hsplit(a[0], [1])", np::hsplit(a.get(0).unwrap(), [1]));
    t.fails("np.hsplit(5, 1)", np::hsplit(5, 1));
    t.fails("np.hsplit(a, 4)", np::hsplit(&a, 4));
    t.check("np.vsplit(a, 2)", np::vsplit(&a, 2));
    t.fails("np.vsplit(a[0], 1)", np::vsplit(a.get(0).unwrap(), 1));
    t.check("np.dsplit(cube, [1, 3])", np::dsplit(&cube, [1, 3]));
    t.fails("np.dsplit(a, 2)", np::dsplit(&a, 2));
    t.check("np.unstack(cube)", np::unstack(&cube, ()));
    t.check("np.unstack(cube, axis=-1)", np::unstack(&cube, -1));
    t.fails("np.unstack(np.array(5))", np::unstack(5, ()));
    t.fails("np.unstack(a, axis=2)", np::unstack(&a, 2));
}

#[test]
fn inserting() {
    let t = test!(inserting);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    let b = t.given("b = np.array([1.5, 2.5, 3.5], 'f4')");
    let cube = t.given("cube = np.arange(24).reshape(2, 3, 4)");
    t.check("np.insert(a, 1, 9)", np::insert(&a, 1, 9, ()));
    t.check("np.insert(a, 1, 9, axis=1)", np::insert(&a, 1, 9, 1));
    t.check("np.insert(a, -1, 9, axis=1)", np::insert(&a, -1, 9, 1));
    t.check(
        "np.insert(a, 2, [7, 8, 9], 0)",
        np::insert(&a, 2, [7, 8, 9], 0),
    );
    t.check("np.insert(a, 1, [7, 8], 1)", np::insert(&a, 1, [7, 8], 1));
    t.check(
        "np.insert(a, [1], [[7], [8]], 1)",
        np::insert(&a, [1], [[7], [8]], 1),
    );
    t.check(
        "np.insert(a, [1], [7, 8], 1)",
        np::insert(&a, [1], [7, 8], 1),
    );
    t.check(
        "np.insert(a, 1, [[7, 8]], 1)",
        np::insert(&a, 1, [[7, 8]], 1),
    );
    t.check(
        "np.insert(a, 1, [[1, 2], [3, 4], [5, 6]], 1)",
        np::insert(&a, 1, [[1, 2], [3, 4], [5, 6]], 1),
    );
    t.check("np.insert(cube, 1, a, 2)", np::insert(&cube, 1, &a, 2));
    t.check(
        "np.insert(cube, [0, 2], [[[5], [6]]], 1)",
        np::insert(&cube, [0, 2], [[[5], [6]]], 1),
    );
    t.check(
        "np.insert(b, [0, 3, 0], [7, 8, 9])",
        np::insert(&b, [0, 3, 0], [7, 8, 9], ()),
    );
    t.check("np.insert(b, [2, -2], 0)", np::insert(&b, [2, -2], 0, ()));
    t.check(
        "np.insert(b, (0, 1), 1e300)",
        np::insert(&b, (0, 1), 1e300, ()),
    );
    t.check(
        "np.insert(b, slice(None, 2), [7, 8])",
        np::insert(&b, ..2, [7, 8], ()),
    );
    t.check(
        "np.insert(b, slice(1, 2), [7, 8])",
        np::insert(&b, 1..2, [7, 8], ()),
    );
    t.check(
        "np.insert(b, np.array([True, False, True]), 0)",
        np::insert(&b, [true, false, true], 0, ()),
    );
    t.check(
        "np.insert(b, np.array([], int), 0)",
        np::insert(&b, Vec::<i64>::new(), 0, ()),
    );
    t.check("np.insert([1, 2], 1, 2.7)", np::insert([1, 2], 1, 2.7, ()));
    t.check(
        "np.insert([1, 2], 1, True)",
        np::insert([1, 2], 1, true, ()),
    );
    t.check(
        "np.insert(['ab', 'c'], 1, 'xyz')",
        np::insert(["ab", "c"], 1, "xyz", ()),
    );
    t.check("np.insert(5, 0, 4)", np::insert(5, 0, 4, ()));
    t.check(
        "np.insert(np.array(['2020-01-01'], 'M8[D]'), 1, np.datetime64('2021-05'))",
        np::insert(
            np::array(["2020-01-01"]).astype("M8[D]").unwrap(),
            1,
            np::array("2021-05").astype("M8[M]").unwrap(),
            (),
        ),
    );
    t.fails("np.insert(b, 4, 0)", np::insert(&b, 4, 0, ()));
    t.fails("np.insert(b, -4, 0)", np::insert(&b, -4, 0, ()));
    t.fails("np.insert(b, [7], 0)", np::insert(&b, [7], 0, ()));
    t.fails("np.insert(b, [7, 8], 0)", np::insert(&b, [7, 8], 0, ()));
    let small = t.given("small = np.array([1, 2], 'i1')");
    t.fails(
        "np.insert(small, [0, 1], [5, 300])",
        np::insert(&small, [0, 1], [5, 300], ()),
    );
    t.check(
        "np.insert(small, [0, 1], np.array([5, 300]))",
        np::insert(&small, [0, 1], np::array([5, 300]), ()),
    );
    t.fails("np.insert(a, 0, 0, axis=2)", np::insert(&a, 0, 0, 2));
    t.fails(
        "np.insert(a, 0, [1, 2], axis=0)",
        np::insert(&a, 0, [1, 2], 0),
    );
    t.fails("np.insert(b, [[0, 1]], 0)", np::insert(&b, [[0, 1]], 0, ()));
    t.fails(
        "np.insert(b, np.array([[True, False, True]]), 0)",
        np::insert(&b, [[true, false, true]], 0, ()),
    );
    t.fails(
        "np.insert(b, [0, 1], [1, 2, 3])",
        np::insert(&b, [0, 1], [1, 2, 3], ()),
    );
    t.fails(
        "np.insert(np.array([1, 2], 'u1'), 0, 300)",
        np::insert(np::array([1u8, 2]).astype("u1").unwrap(), 0, 300, ()),
    );
}

#[test]
fn deleting() {
    let t = test!(deleting);
    let a = t.given("a = np.arange(12).reshape(3, 4)");
    t.check("np.delete(a, 5)", np::delete(&a, 5, ()));
    t.check("np.delete(a, 1, 0)", np::delete(&a, 1, 0));
    t.check("np.delete(a, -1, axis=1)", np::delete(&a, -1, 1));
    t.check("np.delete(a, [0, 2, 2], 1)", np::delete(&a, [0, 2, 2], 1));
    t.check("np.delete(a, (0, -1), 1)", np::delete(&a, (0, -1), 1));
    t.check(
        "np.delete(a, [[0, 1], [2, 0]], 1)",
        np::delete(&a, [[0, 1], [2, 0]], 1),
    );
    t.check("np.delete(a, slice(1, 9), 1)", np::delete(&a, 1..9, 1));
    t.check(
        "np.delete(a, slice(None, None, -2), 1)",
        np::delete(&a, np::s![..;-2], 1),
    );
    t.check("np.delete(a, slice(2, 1), 1)", np::delete(&a, 2..1, 1));
    t.check(
        "np.delete(a, [True, False, True], 0)",
        np::delete(&a, [true, false, true], 0),
    );
    t.check(
        "np.delete(a, np.array([], int), 0)",
        np::delete(&a, Vec::<i64>::new(), 0),
    );
    t.check("np.delete(['ab', 'c'], 0)", np::delete(["ab", "c"], 0, ()));
    t.check("np.delete([1], [True])", np::delete([1], [true], ()));
    t.fails("np.delete(a, 12)", np::delete(&a, 12, ()));
    t.fails("np.delete(a, -4, 0)", np::delete(&a, -4, 0));
    t.fails("np.delete(a, [3], 0)", np::delete(&a, [3], 0));
    t.fails("np.delete(a, [0, 3], 0)", np::delete(&a, [0, 3], 0));
    t.fails("np.delete(a, 0, 2)", np::delete(&a, 0, 2));
    t.fails(
        "np.delete(a, [True, False], 0)",
        np::delete(&a, [true, false], 0),
    );
    let mask = np::array([[true, false, true]]);
    t.fails(
        "np.delete(a, np.array([[True, False, True]]), 0)",
        np::delete(&a, &mask, 0),
    );
    t.fails(
        "np.delete(a, [0.0, 1.0], 0)",
        np::delete(&a, np::array([0.0, 1.0]), 0),
    );
}

#[test]
fn trimming() {
    let t = test!(trimming);
    let a = t.given("a = np.array([0, 0, 1, 2, 0, 3, 0])");
    let b = t.given("b = np.pad([[1, 0, 2], [0, 0, 0], [0, 3, 0]], ((1, 2), (0, 1)))");
    t.check("np.trim_zeros(a)", np::trim_zeros(&a, ()));
    t.check("np.trim_zeros(a, 'f')", np::trim_zeros(&a, Trim::Front));
    t.check("np.trim_zeros(a, 'b')", np::trim_zeros(&a, Trim::Back));
    t.check("np.trim_zeros(b)", np::trim_zeros(&b, ()));
    let options = || TrimZeros::new().trim(Trim::Front);
    t.check(
        "np.trim_zeros(b, 'f', axis=0)",
        np::trim_zeros(&b, options().axis(0)),
    );
    t.check(
        "np.trim_zeros(b, axis=(1,))",
        np::trim_zeros(&b, TrimZeros::new().axis((1,))),
    );
    t.check(
        "np.trim_zeros(b, axis=())",
        np::trim_zeros(&b, TrimZeros::new().axis([0; 0])),
    );
    t.check(
        "np.trim_zeros(np.zeros(3))",
        np::trim_zeros(np::zeros(3, ()).unwrap(), ()),
    );
    t.check(
        "np.trim_zeros(np.zeros((2, 0)))",
        np::trim_zeros(np::zeros((2, 0), ()).unwrap(), ()),
    );
    t.check(
        "np.trim_zeros(np.array([0.0, np.nan, -0.0]))",
        np::trim_zeros([0.0, f64::NAN, -0.0], ()),
    );
    t.check(
        "np.trim_zeros(np.array(['', 'a', '']))",
        np::trim_zeros(["", "a", ""], ()),
    );
    t.fails(
        "np.trim_zeros(b, axis=2)",
        np::trim_zeros(&b, TrimZeros::new().axis(2)),
    );
    t.fails(
        "np.trim_zeros(b, axis=(1, -1))",
        np::trim_zeros(&b, TrimZeros::new().axis((1, -1))),
    );
}

#[test]
fn resizing() {
    let t = test!(resizing);
    let a = t.given("a = np.arange(6).reshape(2, 3)");
    t.check("np.resize(a, (2, 7))", np::resize(&a, (2, 7)));
    t.check("np.resize(a, 4)", np::resize(&a, 4));
    t.check("np.resize(a, (3, 0))", np::resize(&a, (3, 0)));
    t.check("np.resize(a, ())", np::resize(&a, ()));
    t.check(
        "np.resize([], (2, 2))",
        np::resize(np::zeros(0, ()).unwrap(), (2, 2)),
    );
    t.check("np.resize(a.T, (2, 4))", np::resize(a.t(), (2, 4)));
    t.check("np.resize(5, 3)", np::resize(5, 3));
    t.fails("np.resize(a, (-1, 2))", np::resize(&a, (-1, 2)));
    let resized = |shape: &[isize]| {
        let mut array = a.clone();
        array.resize(shape).map(|()| array)
    };
    t.check(
        "(c := a.copy(), c.resize((2, 4), refcheck=False))[0]",
        resized(&[2, 4]),
    );
    t.check(
        "(c := a.copy(), c.resize(4, refcheck=False))[0]",
        resized(&[4]),
    );
    t.check(
        "(c := a.copy(), c.resize((0, 4), refcheck=False))[0]",
        resized(&[0, 4]),
    );
    t.check(
        "(c := a.copy(), c.resize((3, 2), refcheck=False))[0]",
        resized(&[3, 2]),
    );
    t.fails("a.copy().resize((2, -1))", resized(&[2, -1]));
    assert_eq!(a, [[0, 1, 2], [3, 4, 5]]);
}

#[test]
fn rotating() {
    let t = test!(rotating);
    let a = t.given("a = np.arange(24).reshape(2, 3, 4)");
    t.check("np.rot90(a)", np::rot90(&a, ()));
    t.check("np.rot90(a, 2)", np::rot90(&a, 2));
    t.check("np.rot90(a, 3)", np::rot90(&a, 3));
    t.check("np.rot90(a, -5)", np::rot90(&a, -5));
    t.check("np.rot90(a, 4)", np::rot90(&a, 4));
    t.check(
        "np.rot90(a, axes=(1, 2))",
        np::rot90(&a, Rot90::new().axes((1, 2))),
    );
    t.check(
        "np.rot90(a, 3, (-1, 0))",
        np::rot90(&a, Rot90::new().k(3).axes((-1, 0))),
    );
    t.fails(
        "np.rot90(a, axes=(0, -3))",
        np::rot90(&a, Rot90::new().axes((0, -3))),
    );
    t.fails(
        "np.rot90(a, axes=(0, 3))",
        np::rot90(&a, Rot90::new().axes((0, 3))),
    );
    t.fails(
        "np.rot90(a, axes=(0, 1, 2))",
        np::rot90(&a, Rot90::new().axes((0, 1, 2))),
    );
    t.fails("np.rot90([1, 2])", np::rot90([1, 2], ()));
    t.check("np.fliplr(a)", np::fliplr(&a));
    t.fails("np.fliplr([1, 2])", np::fliplr([1, 2]));
    t.check("np.flipud(a)", np::flipud(&a));
    t.fails("np.flipud(1)", np::flipud(1));
    t.check("np.rollaxis(a, 2)", np::rollaxis(&a, 2, ()));
    t.check("np.rollaxis(a, 0, 3)", np::rollaxis(&a, 0, 3));
    t.check("np.rollaxis(a, 1, 1)", np::rollaxis(&a, 1, 1));
    t.check("np.rollaxis(a, -1, -2)", np::rollaxis(&a, -1, -2));
    t.fails("np.rollaxis(a, 3)", np::rollaxis(&a, 3, ()));
    t.fails("np.rollaxis(a, 0, 5)", np::rollaxis(&a, 0, 5));
    t.fails("np.rollaxis(a, 0, -4)", np::rollaxis(&a, 0, -4));
}

#[test]
fn broadcast_shapes() {
    let t = test!(broadcast_shapes);
    t.check(
        "np.broadcast_shapes((6, 7), (5, 6, 1), (7,), (5, 1, 7))",
        np::broadcast_shapes(((6, 7), (5, 6, 1), 7, (5, 1, 7))),
    );
    t.check(
        "np.broadcast_shapes((1, 0), (3, 1))",
        np::broadcast_shapes([(1, 0), (3, 1)]),
    );
    t.check("np.broadcast_shapes(3)", np::broadcast_shapes([3]));
    t.check("np.broadcast_shapes()", np::broadcast_shapes([(); 0]));
    t.check(
        "np.broadcast_shapes((2**40, 1), (1, 2**20))",
        np::broadcast_shapes(vec![vec![1usize << 40, 1], vec![1, 1 << 20]]),
    );
    t.fails(
        "np.broadcast_shapes((2, 3), (4,))",
        np::broadcast_shapes(((2, 3), 4)),
    );
    t.fails(
        "np.broadcast_shapes((-1, 3))",
        np::broadcast_shapes([(-1, 3)]),
    );
}

#[test]
fn bits() {
    let t = test!(bits);
    let a = t.given("a = rng.integers(0, 3, size=(3, 11))");
    let bytes = t.given("bytes = rng.integers(0, 256, size=(2, 3), dtype='u1')");
    t.check("np.packbits(a)", np::packbits(&a, ()));
    t.check("np.packbits(a, 0)", np::packbits(&a, 0));
    t.check(
        "np.packbits(a > 0, axis=-1)",
        np::packbits(a.greater(0), -1),
    );
    t.check(
        "np.packbits(a, 1, 'little')",
        np::packbits(&a, PackBits::new().axis(1).bitorder(BitOrder::Little)),
    );
    t.fails("np.packbits([1.5])", np::packbits([1.5], ()));
    t.fails("np.packbits(a, 2)", np::packbits(&a, 2));
    t.check("np.unpackbits(bytes)", np::unpackbits(&bytes, ()));
    t.check("np.unpackbits(bytes, 1)", np::unpackbits(&bytes, 1));
    t.check(
        "np.unpackbits(bytes, 0, count=11, bitorder='little')",
        np::unpackbits(
            &bytes,
            UnpackBits::new()
                .axis(0)
                .count(11)
                .bitorder(BitOrder::Little),
        ),
    );
    t.check(
        "np.unpackbits(bytes, axis=1, count=-5)",
        np::unpackbits(&bytes, UnpackBits::new().axis(1).count(-5)),
    );
    t.check(
        "np.unpackbits(bytes, count=60)",
        np::unpackbits(&bytes, UnpackBits::new().count(60)),
    );
    t.fails(
        "np.unpackbits(bytes, count=-60)",
        np::unpackbits(&bytes, UnpackBits::new().count(-60)),
    );
    t.fails("np.unpackbits(a)", np::unpackbits(&a, ()));
}
