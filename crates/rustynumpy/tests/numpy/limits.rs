//! Sizes that are too large for any computer give NumPy's error. Nothing aborts the program.

use np::{Bincount, ErrorKind, Like};
use rustynumpy as np;

const HUGE: i64 = 1_000_000_000_000_000;

#[test]
fn new_arrays() {
    let t = test!(new_arrays);
    let a = t.given("a = np.arange(3)");
    t.fails("np.zeros(10**15)", np::zeros(HUGE, ()));
    t.fails(
        "np.ones((10**8, 10**8), 'i1')",
        np::ones((HUGE / 10_000_000, HUGE / 10_000_000), "i1"),
    );
    t.fails("np.zeros(2**62)", np::zeros(1i64 << 62, ()));
    t.fails("np.full(10**15, 1)", np::full(HUGE, 1, ()));
    t.fails(
        "np.full_like(a, 2, shape=10**15)",
        np::full_like(&a, 2, Like::new().shape(HUGE)),
    );
    t.fails("np.arange(10**15)", np::arange(HUGE));
    t.fails("np.arange(0, 10**16, 10)", np::arange((0, 10 * HUGE, 10)));
    t.fails("np.arange(2**62)", np::arange(1i64 << 62));
    t.fails("np.arange(1e15)", np::arange(1e15));
    t.fails("np.linspace(0, 1, 10**15)", np::linspace(0, 1, HUGE));
    t.fails("np.logspace(0, 1, 10**15)", np::logspace(0, 1, HUGE));
    t.fails("np.geomspace(1, 2, 10**15)", np::geomspace(1, 2, HUGE));
    t.fails("np.eye(10**8)", np::eye(100_000_000, ()));
    t.fails("np.identity(10**8)", np::identity(100_000_000, ()));
    t.fails("np.tri(10**8)", np::tri(100_000_000, ()));
    t.fails("np.tril_indices(10**8)", np::tril_indices(100_000_000, ()));
    t.fails("np.vander(a, 10**15)", np::vander(&a, HUGE));
    t.fails("np.diag(a, 10**8)", np::diag(&a, 100_000_000));
    t.fails("np.diagflat(a, 10**8)", np::diagflat(&a, 100_000_000));
    t.fails(
        "np.indices((10**8, 10**7))",
        np::indices((100_000_000, 10_000_000), ()),
    );
    t.fails(
        "np.indices((10**15, 1), sparse=True)",
        np::indices_sparse((HUGE, 1), ()),
    );
    t.fails("np.diag_indices(10**15)", np::diag_indices(HUGE, ()));
    t.fails("np.hanning(10**15)", np::hanning(HUGE));
    t.fails("np.kaiser(10**15, 1)", np::kaiser(HUGE, 1));
}

#[test]
fn larger_ones() {
    let t = test!(larger_ones);
    let a = t.given("a = np.arange(3)");
    t.fails("np.repeat(a, 10**15)", np::repeat(&a, HUGE, ()));
    t.fails("np.tile(a, 10**15)", np::tile(&a, HUGE));
    t.fails("np.bincount([10**15])", np::bincount([HUGE], ()));
    t.fails(
        "np.bincount(a, minlength=10**15)",
        np::bincount(&a, Bincount::new().minlength(HUGE)),
    );
    t.fails("np.histogram(a, 10**15)", np::histogram(&a, HUGE));
    t.fails(
        "np.histogram_bin_edges(a, 10**15)",
        np::histogram_bin_edges(&a, HUGE),
    );
}

/// `broadcast_to` returns arrays of any size, since their elements are at the same place.
#[test]
fn repeated_elements() {
    let t = test!(repeated_elements);
    let a = np::broadcast_to(1.5, HUGE).unwrap();
    t.fails("np.broadcast_to(1.5, 10**15) + 1", np::add(&a, 1));
    t.fails("np.broadcast_to(1.5, 10**15) > 1", np::greater(&a, 1));
    t.fails("np.broadcast_to(1.5, 10**15).copy()", a.copy());
    t.fails("np.broadcast_to(1.5, 10**15).astype('i4')", a.astype("i4"));
    t.fails("np.sort(np.broadcast_to(1.5, 10**15))", np::sort(&a, ()));
    t.fails(
        "np.argsort(np.broadcast_to(1.5, 10**15))",
        np::argsort(&a, ()),
    );
    t.fails(
        "np.cumsum(np.broadcast_to(1.5, 10**15))",
        np::cumsum(&a, ()),
    );
    t.fails(
        "np.concatenate([np.broadcast_to(1.5, 10**15)] * 2)",
        np::concatenate([&a, &a], ()),
    );

    let is_memory = |error: np::Error| error.is(ErrorKind::Memory);
    assert!(a.to_vec::<f64>().is_err_and(is_memory));
    assert!(a.to_vec::<String>().is_err_and(is_memory));
    assert!(a.astype(np::bool_).is_err_and(is_memory));
    assert!(a.map(|x: f64| x + 1.0).is_err_and(is_memory));
    assert!(
        np::broadcast_to(1, HUGE)
            .unwrap()
            .iter::<f64>()
            .is_err_and(is_memory)
    );
    assert!(
        np::broadcast_to("a", HUGE)
            .unwrap()
            .to_vec::<String>()
            .is_err_and(is_memory)
    );
}
