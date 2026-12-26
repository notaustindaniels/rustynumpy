//! Window functions.

use rustynumpy as np;

#[test]
fn windows() {
    let t = test!(windows);
    let sizes = [12, 5, 1, 0, -3];
    t.check(
        "[np.bartlett(m) for m in [12, 5, 1, 0, -3]]",
        sizes.map(np::bartlett),
    );
    t.check(
        "[np.blackman(m) for m in [12, 5, 1, 0, -3]]",
        sizes.map(np::blackman),
    );
    t.check(
        "[np.hamming(m) for m in [12, 5, 1, 0, -3]]",
        sizes.map(np::hamming),
    );
    t.check(
        "[np.hanning(m) for m in [12, 5, 1, 0, -3]]",
        sizes.map(np::hanning),
    );
    t.check(
        "[np.kaiser(m, 8.6) for m in [12, 5, 1, 0, -3]]",
        sizes.map(|m| np::kaiser(m, 8.6)),
    );
    t.check("np.kaiser(4, 0)", np::kaiser(4, 0));
}
