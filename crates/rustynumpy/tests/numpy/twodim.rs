//! Matrices with a pattern.

use np::{Tri, TriIndices, Vander};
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

#[test]
fn diagflat() {
    let t = test!(diagflat);
    t.check(
        "np.diagflat([[1, 2], [3, 4]])",
        np::diagflat([[1, 2], [3, 4]], ()),
    );
    t.check("np.diagflat([1, 2], 1)", np::diagflat([1, 2], 1));
    t.check("np.diagflat([1.5, 2], -1)", np::diagflat([1.5, 2.0], -1));
    t.check("np.diagflat(3)", np::diagflat(3, ()));
    t.check("np.diagflat(['a', 'bc'])", np::diagflat(["a", "bc"], ()));
}

#[test]
fn vander() {
    let t = test!(vander);
    let options = Vander::new;
    t.check("np.vander([1, 2, 3, 5])", np::vander([1, 2, 3, 5], ()));
    t.check("np.vander([1, 2, 3, 5], 3)", np::vander([1, 2, 3, 5], 3));
    t.check(
        "np.vander([1, 2, 3], increasing=True)",
        np::vander([1, 2, 3], options().increasing(true)),
    );
    t.check(
        "np.vander([1.5, 2], N=4, increasing=True)",
        np::vander([1.5, 2.0], options().columns(4).increasing(true)),
    );
    t.check("np.vander([1, 2], N=0)", np::vander([1, 2], 0));
    t.check("np.vander([1, 2], N=1)", np::vander([1, 2], 1));
    t.check("np.vander([])", np::vander([0.0; 0], ()));
    t.check(
        "np.vander(np.array([1, 2], 'u8'))",
        np::vander([1u64, 2], ()),
    );
    t.check(
        "np.vander(np.array([1, 2], 'f4'))",
        np::vander([1f32, 2.0], ()),
    );
    t.check("np.vander([1j, 2])", {
        np::vander([np::complex128::new(0.0, 1.0), 2.0.into()], ())
    });
    t.check("np.vander([True, False])", np::vander([true, false], ()));
    t.fails("np.vander([[1, 2]])", np::vander([[1, 2]], ()));
    t.fails("np.vander(3)", np::vander(3, ()));
    t.fails("np.vander([1, 2], -1)", np::vander([1, 2], -1));
}

#[test]
fn index_triangles() {
    let t = test!(index_triangles);
    let options = TriIndices::new;
    let a = t.given("a = np.arange(12).reshape(3, 4)");
    t.check("np.tril_indices(3)", np::tril_indices(3, ()));
    t.check("np.tril_indices(3, 1)", np::tril_indices(3, 1));
    t.check(
        "np.tril_indices(3, -1, 5)",
        np::tril_indices(3, options().k(-1).columns(5)),
    );
    t.check("np.triu_indices(3)", np::triu_indices(3, ()));
    t.check("np.triu_indices(3, -1)", np::triu_indices(3, -1));
    t.check(
        "np.triu_indices(3, 1, 5)",
        np::triu_indices(3, options().k(1).columns(5)),
    );
    t.check("np.triu_indices(0)", np::triu_indices(0, ()));
    t.check("np.tril_indices_from(a)", np::tril_indices_from(&a, ()));
    t.check(
        "np.tril_indices_from(a, k=-1)",
        np::tril_indices_from(&a, -1),
    );
    t.check("np.triu_indices_from(a)", np::triu_indices_from(&a, ()));
    t.check("np.triu_indices_from(a, k=2)", np::triu_indices_from(&a, 2));
    t.fails(
        "np.triu_indices_from(np.array([1, 2]))",
        np::triu_indices_from([1, 2], ()),
    );
    t.fails(
        "np.tril_indices_from(np.array(1))",
        np::tril_indices_from(1, ()),
    );
    t.check(
        "np.mask_indices(3, np.triu)",
        np::mask_indices(3, np::triu, ()),
    );
    t.check(
        "np.mask_indices(4, np.tril, -2)",
        np::mask_indices(4, np::tril, -2),
    );
    t.check(
        "np.mask_indices(3, lambda m, k: m * [0, k, 0], 2)",
        np::mask_indices(3, |m, k| m * np::array([0, k as i64, 0]), 2),
    );
}
