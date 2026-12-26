//! Matrices with a pattern.

use np::Tri;
use rustynumpy as np;

#[test]
fn diagonals() {
    let t = test!(diagonals);
    let a = t.given("a = np.arange(12.0).reshape(3, 4)");
    t.check("np.diag([1, 2, 3])", np::diag([1, 2, 3], ()));
    t.check("np.diag([1, 2], 1)", np::diag([1, 2], 1));
    t.check("np.diag([1, 2], -2)", np::diag([1, 2], -2));
    t.check("np.diag([], 2)", np::diag(np::zeros(0, ()).unwrap(), 2));
    t.check("np.diag(a)", np::diag(&a, ()));
    t.check("np.diag(a, -1)", np::diag(&a, -1));
    t.fails("np.diag(5)", np::diag(5, ()));
}

#[test]
fn triangles() {
    let t = test!(triangles);
    let a = t.given("a = np.arange(1, 25).reshape(2, 3, 4)");
    t.check("np.tri(3)", np::tri(3, ()));
    t.check(
        "np.tri(3, 5, 2, dtype=int)",
        np::tri(3, Tri::new().columns(5).k(2).dtype("i8")),
    );
    t.check("np.tri(3, 5, -1)", np::tri(3, Tri::new().columns(5).k(-1)));
    t.check("np.tril(a)", np::tril(&a, ()));
    t.check("np.tril(a, 1)", np::tril(&a, 1));
    t.check("np.triu(a)", np::triu(&a, ()));
    t.check("np.triu(a, -1)", np::triu(&a, -1));
    t.check("np.triu([1, 2, 3])", np::triu([1, 2, 3], ()));
    t.check("np.tril([True, True])", np::tril([true, true], ()));
}
