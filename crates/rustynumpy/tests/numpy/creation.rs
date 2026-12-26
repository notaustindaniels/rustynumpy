//! New arrays.

use np::{Like, Linspace, Order};
use rustynumpy as np;

#[test]
fn like_others() {
    let t = test!(like_others);
    let a = t.given("a = np.arange(6, dtype='i2').reshape(2, 3)");
    t.check("np.zeros_like(a)", np::zeros_like(&a, ()));
    t.check("np.zeros_like(a, 'f4')", np::zeros_like(&a, "f4"));
    t.check(
        "np.ones_like(a, shape=(2, 1))",
        np::ones_like(&a, Like::new().shape((2, 1))),
    );
    t.check(
        "np.ones_like(a, shape=())",
        np::ones_like(&a, Like::new().shape(())),
    );
    t.check("np.full_like(a, 7.9)", np::full_like(&a, 7.9, ()));
    t.check(
        "np.full_like(a, 7.9, float)",
        np::full_like(&a, 7.9, np::float64),
    );
    t.check(
        "np.full_like(a, [1, 2, 3])",
        np::full_like(&a, [1, 2, 3], ()),
    );
    t.fails("np.full_like(a, [1, 2])", np::full_like(&a, [1, 2], ()));
    t.check(
        "np.full_like([True], False)",
        np::full_like([true], false, ()),
    );
    t.check(
        "np.array(np.zeros_like(a.T).strides)",
        np::array(np::zeros_like(a.t(), ()).unwrap().strides().to_vec()),
    );
    t.check(
        "np.array(np.zeros_like(a, order='F').strides)",
        np::array(
            np::zeros_like(&a, Like::new().order(Order::F))
                .unwrap()
                .strides()
                .to_vec(),
        ),
    );
    t.check("np.identity(3)", np::identity(3, ()));
    t.check("np.identity(2, 'i4')", np::identity(2, "i4"));
}

#[test]
fn linspace() {
    let t = test!(linspace);
    t.check("np.linspace(0, 1)", np::linspace(0, 1, ()));
    t.check("np.linspace(2.5, -1, 7)", np::linspace(2.5, -1, 7));
    t.check("np.linspace(0, 1, 1)", np::linspace(0, 1, 1));
    t.check("np.linspace(0, 1, 0)", np::linspace(0, 1, 0));
    t.check(
        "np.linspace(0, 1, 4, endpoint=False)",
        np::linspace(0, 1, Linspace::new().num(4).endpoint(false)),
    );
    t.check(
        "np.linspace(-3, 3, 5, dtype=int)",
        np::linspace(-3, 3, Linspace::new().num(5).dtype(np::int64)),
    );
    t.check(
        "np.linspace([0, 10], [1, 20], 3)",
        np::linspace([0, 10], [1, 20], 3),
    );
    t.check(
        "np.linspace([0, 10], 1, 3, axis=-1)",
        np::linspace([0, 10], 1, Linspace::new().num(3).axis(-1)),
    );
    t.check(
        "np.linspace(np.float32(0), np.float32(1), 3)",
        np::linspace(np::array(0f32), np::array(1f32), 3),
    );
    t.check("np.linspace(0, 5e-324, 4)", np::linspace(0, 5e-324, 4));
    t.check(
        "np.linspace(1j, 2, 3)",
        np::linspace(np::complex128::new(0.0, 1.0), 2, 3),
    );
    t.check(
        "np.linspace(0, 10, 5, retstep=True)",
        np::linspace_step(0, 10, 5),
    );
    t.check(
        "np.linspace(0, 10, 1, retstep=True)",
        np::linspace_step(0, 10, 1),
    );
    t.fails("np.linspace(0, 1, -1)", np::linspace(0, 1, -1));
}
