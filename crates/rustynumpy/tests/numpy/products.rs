//! Products and convolutions.

use np::ConvolveMode;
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
