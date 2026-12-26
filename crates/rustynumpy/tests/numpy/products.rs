//! Products and convolutions.

use np::{ConvolveMode, Cross};
use rustynumpy as np;

#[test]
fn products() {
    let t = test!(products);
    let a = t.given("a = rng.normal(size=(3, 4))");
    let b = t.given("b = rng.normal(size=(2, 4, 5))");
    let v = t.given("v = rng.integers(-5, 5, size=4)");
    let z = t.given("z = np.array([1 + 2j, 3j])");
    t.check("np.dot(a, b)", np::dot(&a, &b));
    t.check("np.dot(a, v)", np::dot(&a, &v));
    t.check("v.dot(v)", v.dot(&v));
    t.check("np.dot(3, a)", np::dot(3, &a));
    t.fails("np.dot(a, a)", np::dot(&a, &a));
    t.check("np.inner(a, a)", np::inner(&a, &a));
    t.fails("np.inner(a, z)", np::inner(&a, &z));
    t.check("np.vdot(z, z)", np::vdot(&z, &z));
    t.check("np.vdot(a, a)", np::vdot(&a, &a));
    t.fails("np.vdot(a, v)", np::vdot(&a, &v));
    t.check("np.outer(a, v)", np::outer(&a, &v));
    t.check("np.outer(z, 2)", np::outer(&z, 2));
    t.check("np.matmul(a, b)", np::matmul(&a, &b));
}

#[test]
fn convolutions() {
    let t = test!(convolutions);
    let a = t.given("a = rng.normal(size=8)");
    let v = t.given("v = np.array([1.0, 0.5, 0.25])");
    let z = t.given("z = np.array([1 + 2j, 3j, 1])");
    t.check("np.convolve(a, v)", np::convolve(&a, &v, ()));
    t.check(
        "np.convolve(v, a, 'same')",
        np::convolve(&v, &a, ConvolveMode::Same),
    );
    t.check(
        "np.convolve(a, v, 'valid')",
        np::convolve(&a, &v, ConvolveMode::Valid),
    );
    t.check("np.convolve(2, [1, 2])", np::convolve(2, [1, 2], ()));
    t.fails(
        "np.convolve([], [1])",
        np::convolve(np::zeros(0, ()).unwrap(), [1], ()),
    );
    t.fails("np.convolve([[1]], [1])", np::convolve([[1]], [1], ()));
    t.check("np.correlate(a, v)", np::correlate(&a, &v, ()));
    t.check(
        "np.correlate(a, z, 'full')",
        np::correlate(&a, &z, ConvolveMode::Full),
    );
    t.check(
        "np.correlate(v, a, 'same')",
        np::correlate(&v, &a, ConvolveMode::Same),
    );
}

#[test]
fn kron() {
    let t = test!(kron);
    let a = t.given("a = rng.integers(-5, 5, size=(2, 3))");
    let b = t.given("b = rng.normal(size=(2, 1, 2))");
    t.check("np.kron(a, b)", np::kron(&a, &b));
    t.check("np.kron(b, a)", np::kron(&b, &a));
    t.check("np.kron(a, [1, 10])", np::kron(&a, [1, 10]));
    t.check("np.kron([1, 10], a)", np::kron([1, 10], &a));
    t.check("np.kron(a, 2.5)", np::kron(&a, 2.5));
    t.check("np.kron(2, a)", np::kron(2, &a));
    t.check("np.kron(2, 3)", np::kron(2, 3));
    t.check("np.kron(a, np.ones((0, 2)))", {
        np::kron(&a, np::ones((0, 2), ()).unwrap())
    });
    t.fails("np.kron(a, ['x'])", np::kron(&a, ["x"]));
}

#[test]
fn cross() {
    let t = test!(cross);
    let a = t.given("a = rng.integers(-5, 5, size=(4, 3))");
    let b = t.given("b = rng.normal(size=(4, 3))");
    t.check("np.cross(a, b)", np::cross(&a, &b, ()));
    t.check("np.cross(a, [1, 2, 3])", np::cross(&a, [1, 2, 3], ()));
    t.check("np.cross([1, 2, 3], b * 1j)", {
        np::cross([1, 2, 3], &b * np::complex128::new(0.0, 1.0), ())
    });
    t.check("np.cross(a.T, b, axisa=0)", {
        np::cross(a.t(), &b, Cross::new().axisa(0))
    });
    t.check("np.cross(a, b.T, axisb=0, axisc=0)", {
        np::cross(&a, b.t(), Cross::new().axisb(0).axisc(0))
    });
    t.check("np.cross(a.T, b.T, axis=0)", {
        np::cross(a.t(), b.t(), Cross::new().axis(0))
    });
    t.check("np.cross(a[:, None], b[None])", {
        np::cross(
            a.get((.., np::NewAxis)).unwrap(),
            b.get(np::NewAxis).unwrap(),
            (),
        )
    });
    t.fails(
        "np.cross([1, 2], [1, 2, 3])",
        np::cross([1, 2], [1, 2, 3], ()),
    );
    t.fails("np.cross(1, [1, 2, 3])", np::cross(1, [1, 2, 3], ()));
    t.fails("np.cross(a, b, axisa=2)", {
        np::cross(&a, &b, Cross::new().axisa(2))
    });
    t.fails("np.cross(a, b, axisb=-3)", {
        np::cross(&a, &b, Cross::new().axisb(-3))
    });
    t.fails("np.cross(a, b, axisc=2)", {
        np::cross(&a, &b, Cross::new().axisc(2))
    });
    t.fails("np.cross(a, b[:3])", np::cross(&a, b.get(..3).unwrap(), ()));
}

#[test]
fn tensordot() {
    let t = test!(tensordot);
    let a = t.given("a = rng.normal(size=(3, 4, 5))");
    let b = t.given("b = rng.normal(size=(4, 3, 2))");
    let c = t.given("c = rng.integers(-5, 5, size=(4, 5, 2))");
    t.check("np.tensordot(a, c)", np::tensordot(&a, &c, ()));
    t.check("np.tensordot(a, b, axes=([1, 0], [0, 1]))", {
        np::tensordot(&a, &b, ([1, 0], [0, 1]))
    });
    t.check(
        "np.tensordot(a, b, axes=(0, 1))",
        np::tensordot(&a, &b, (0, 1)),
    );
    t.check("np.tensordot(a, b, axes=(-2, 0))", {
        np::tensordot(&a, &b, (-2, 0))
    });
    t.check("np.tensordot(a, b[0, 0], axes=0)", {
        np::tensordot(&a, b.get((0, 0)).unwrap(), 0)
    });
    t.check("np.tensordot([1, 2], [3, 4], 1)", {
        np::tensordot([1, 2], [3, 4], 1)
    });
    t.check("np.tensordot(a[:0], b, ([1], [0]))", {
        np::tensordot(a.get(..0).unwrap(), &b, ([1], [0]))
    });
    t.check("np.tensordot(2, 3, 0)", np::tensordot(2, 3, 0));
    t.fails("np.tensordot(a, b)", np::tensordot(&a, &b, ()));
    t.fails("np.tensordot(a, b, ([1, 0], [0]))", {
        np::tensordot(&a, &b, ([1, 0], 0))
    });
    t.fails("np.tensordot(a, a, ([1, 1], [1, 1]))", {
        np::tensordot(&a, &a, ([1, 1], [1, 1]))
    });
    t.fails_with(
        "np.tensordot(a, b, (3, 0))",
        np::tensordot(&a, &b, (3, 0)),
        "AxisError: axis 3 is out of bounds for array of dimension 3",
    );
    t.fails_with(
        "np.tensordot([1], [2], 2)",
        np::tensordot([1], [2], 2),
        "AxisError: axis -2 is out of bounds for array of dimension 1",
    );
}
