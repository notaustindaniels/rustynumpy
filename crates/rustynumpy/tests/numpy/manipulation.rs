//! Joining arrays, and other shapes of them.

use np::{Join, Order};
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
