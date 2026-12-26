//! `np.ma`: shapes, sorting, products, sets, statistics, and runs of masked elements.

use np::ma::{self, AllClose, Convolve, Cov, Sort, masked};
use np::{Average, ConvolveMode, Diff, Ediff1d, IsIn, Join, Order, axis};
use rustynumpy as np;

#[test]
fn shapes() {
    let t = test!(shapes);
    let m = t.given_masked(
        "m = np.ma.array(np.arange(6).reshape(2, 3), mask=[[0, 1, 0], [0, 0, 1]], fill_value=7)",
    );
    let v = t.given_masked("v = np.ma.array([1.5, 2], mask=[0, 1])");
    t.check("m.reshape(3, 2)", m.reshape((3, 2)));
    t.check("m.reshape(-1)", m.reshape(-1));
    t.check(
        "np.ma.reshape(m, (3, 2), order='F')",
        ma::reshape(&m, (3, 2), Order::F),
    );
    t.fails("m.reshape(4)", m.reshape(4));
    t.check("m.ravel()", m.ravel());
    t.check("np.ma.ravel(m, 'F')", ma::ravel(&m, Order::F));
    t.check("m.T.ravel('K')", ma::ravel(m.t(), Order::K));
    t.check("m.T.ravel('A')", ma::ravel(m.t(), Order::A));
    t.check("m.T", m.t());
    t.check("m.mT", m.mt());
    t.check("m.transpose(1, 0)", m.transpose((1, 0)));
    t.check("m.swapaxes(0, 1)", m.swapaxes(0, 1));
    t.check("m[:1].squeeze()", m.get(..1).and_then(|m| m.squeeze(())));
    t.check(
        "np.ma.squeeze(m[:1], axis=0)",
        ma::squeeze(m.get(..1).unwrap(), 0),
    );
    t.fails("m.squeeze(0)", m.squeeze(0));
    t.check("np.ma.expand_dims(m, 1)", ma::expand_dims(&m, 1));
    t.check("m.repeat(2, axis=0)", m.repeat(2, 0));
    t.check("m.repeat([1, 0, 2], axis=1)", m.repeat([1, 0, 2], 1));
    t.check("m.repeat(2)", m.repeat(2, ()));
    t.check("m.clip(1, 3)", m.clip(1, 3));
    t.check("np.ma.clip(m, None, 2.5)", ma::clip(&m, None, 2.5));
    t.check("m.copy()", m.copy());
    t.check("m.astype(complex).real", m.astype("c16").unwrap().real());
    t.check("m.astype(complex).imag", m.astype("c16").unwrap().imag());
    t.check(
        "(m * 1j).conj()",
        (&m * np::complex128::new(0.0, 1.0)).conj(),
    );
    t.check("np.ma.atleast_1d(np.ma.array(3))", ma::atleast_1d(3));
    t.check("np.ma.atleast_2d(v)", ma::atleast_2d(&v));
    t.check("np.ma.atleast_3d(v)", ma::atleast_3d(&v));
    t.check("np.ma.diag(m)", ma::diag(&m, ()));
    t.check("np.ma.diag(v, 1)", ma::diag(&v, 1));
    t.check("np.ma.diagflat(v)", ma::diagflat(&v, ()));
    t.check("np.ma.concatenate((v, v))", ma::concatenate((&v, &v), ()));
    t.check(
        "np.ma.concatenate((v, [3, 4]))",
        ma::concatenate((&v, [3, 4]), ()),
    );
    t.check(
        "np.ma.concatenate(([1, 2], [3, 4]))",
        ma::concatenate([[1, 2], [3, 4]], ()),
    );
    t.check(
        "np.ma.concatenate((m, m), axis=1)",
        ma::concatenate([&m, &m], 1),
    );
    t.check(
        "np.ma.concatenate((m, v), axis=None)",
        ma::concatenate([&m, &v], None),
    );
    t.check(
        "np.ma.concatenate((m, m), axis=0).astype('f4')",
        ma::concatenate([&m, &m], Join::new().dtype("f4")),
    );
    t.fails("np.ma.concatenate((m, v))", ma::concatenate([&m, &v], ()));
    t.check("np.ma.append(m, v)", ma::append(&m, &v, ()));
    t.check(
        "np.ma.append(m, [[7, 8, 9]], axis=0)",
        ma::append(&m, [[7, 8, 9]], 0),
    );
    t.check("np.ma.stack((v, v))", ma::stack([&v, &v], ()));
    t.check(
        "np.ma.stack((v, [1, 2]), axis=1)",
        ma::stack((&v, [1, 2]), 1),
    );
    t.check("np.ma.hstack((v, v))", ma::hstack([&v, &v]));
    t.check("np.ma.hstack((m, m))", ma::hstack([&m, &m]));
    t.check("np.ma.vstack((v, [1, 2]))", ma::vstack((&v, [1, 2])));
    t.check("np.ma.row_stack((m, m))", ma::row_stack([&m, &m]));
    t.check("np.ma.dstack((m, m))", ma::dstack([&m, &m]));
    t.check(
        "np.ma.column_stack((v, m.T[:2]))",
        ma::column_stack((&v, m.t().get(..2).unwrap())),
    );
    t.check(
        "[np.ma.array(m.data[:, i], mask=m.mask[:, i]) for i in (slice(1), slice(1, 3))]",
        ma::hsplit(&m, [1]),
    );
    t.check(
        "[np.ma.array(m.data[0, i:i + 1], mask=m.mask[0, i:i + 1]) for i in range(3)]",
        ma::hsplit(m.get(0).unwrap(), 3),
    );
    t.check(
        "[np.ma.array(m.data[:, i:i + 1]) for i in range(3)]",
        ma::hsplit(m.data(), 3),
    );
    t.fails("np.ma.hsplit(m, 2)", ma::hsplit(&m, 2));
    t.check("np.ma.resize(m, (4, 2))", ma::resize(&m, (4, 2)));
    t.check("np.ma.resize(v, 1)", ma::resize(&v, 1));
}

#[test]
fn sorting() {
    let t = test!(sorting);
    let m = t.given_masked("m = np.ma.array([[3, 1, 2], [1, 5, 4]], mask=[[0, 1, 0], [0, 0, 1]])");
    let x =
        t.given_masked("x = np.ma.array([1, np.nan, np.inf, -np.inf, 2], mask=[0, 0, 0, 0, 1])");
    let s = t.given_masked(
        "s = np.ma.array(['2020-01-01', '2021-01-01', '2019-05-05'], 'M8[D]', mask=[0, 1, 0])",
    );
    t.check("np.ma.sort(m)", ma::sort(&m, ()));
    t.check("np.ma.sort(m, axis=0)", ma::sort(&m, 0));
    t.check("np.ma.sort(m, axis=None)", ma::sort(&m, None));
    t.check(
        "np.ma.sort(m, endwith=False)",
        ma::sort(&m, Sort::new().endwith(false)),
    );
    t.check(
        "np.ma.sort(m, fill_value=3)",
        ma::sort(&m, Sort::new().fill_value(3)),
    );
    t.check("np.ma.sort([3, 1, 2])", ma::sort([3, 1, 2], ()));
    t.check("np.ma.sort(x)", ma::sort(&x, ()));
    t.check(
        "np.ma.sort(x, endwith=False)",
        ma::sort(&x, Sort::new().endwith(false)),
    );
    t.check("np.ma.sort(s)", ma::sort(&s, ()));
    t.check("np.ma.argsort(m, axis=-1)", ma::argsort(&m, ()));
    t.check("np.ma.argsort(m, axis=0)", ma::argsort(&m, 0));
    t.check("np.ma.argsort(m, axis=None)", ma::argsort(&m, None));
    t.check(
        "x.argsort(kind='stable', endwith=False)",
        x.argsort(Sort::new().stable(true).endwith(false)),
    );
    let mut sorted = m.clone();
    sorted.sort(0).unwrap();
    t.check("(lambda n: (n.sort(0), n)[1])(m.copy())", sorted);
    t.fails("np.ma.sort(m, axis=2)", ma::sort(&m, 2));
    let r = t.given_masked(
        "r = np.ma.array([(1, 2), (0, 3), (0, 1)], dtype='i4,i4', mask=[(0, 1), (0, 0), (0, 0)])",
    );
    t.check("np.ma.sort(r)", ma::sort(&r, ()));
}

#[test]
fn products() {
    let t = test!(products);
    let a = t.given_masked("a = np.ma.array([[1, 2, 3], [4, 5, 6]], mask=[[1, 0, 0], [1, 0, 0]])");
    let b =
        t.given_masked("b = np.ma.array([[1, 2], [3, 4], [5, 6]], mask=[[1, 0], [0, 0], [0, 0]])");
    let v = t.given_masked("v = np.ma.array([1.5, 2, 3], mask=[0, 1, 0])");
    t.check("np.ma.dot(a, b)", ma::dot(&a, &b));
    t.check("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.check("a.dot(v)", a.dot(&v));
    t.check("np.ma.dot(a, v, strict=True)", ma::dot_strict(&a, &v));
    t.check("np.ma.dot(v, v)", ma::dot(&v, &v));
    t.check("np.ma.dot(v, 2)", ma::dot(&v, 2));
    t.check("np.ma.dot([1, 2], [3, 4])", ma::dot([1, 2], [3, 4]));
    t.fails("np.ma.dot(a, a)", ma::dot(&a, &a));
    t.check("np.ma.inner(v, [1, 2, 3])", ma::inner(&v, [1, 2, 3]));
    t.check("np.ma.innerproduct(a, a)", ma::innerproduct(&a, &a));
    t.check("np.ma.inner(2, 3)", ma::inner(2, 3));
    t.check("np.ma.outer(v, [1, 2])", ma::outer(&v, [1, 2]));
    t.check(
        "np.ma.outerproduct([1, 2], [3])",
        ma::outerproduct([1, 2], [3]),
    );
    t.check("np.ma.outer(a, v)", ma::outer(&a, &v));
    t.check("np.ma.convolve(v, [1, 2])", ma::convolve(&v, [1, 2], ()));
    t.check(
        "np.ma.convolve(v, [1, 2], mode='same')",
        ma::convolve(&v, [1, 2], ConvolveMode::Same),
    );
    t.check(
        "np.ma.convolve(v, [1, 2], propagate_mask=False)",
        ma::convolve(&v, [1, 2], Convolve::new().propagate_mask(false)),
    );
    t.check("np.ma.correlate(v, [1, 2])", ma::correlate(&v, [1, 2], ()));
    t.check(
        "np.ma.correlate(v, v, mode='full', propagate_mask=False)",
        ma::correlate(
            &v,
            &v,
            Convolve::new()
                .mode(ConvolveMode::Full)
                .propagate_mask(false),
        ),
    );
    t.check("int(np.ma.trace(a))", ma::trace(&a, ()));
    t.check("int(a.trace(1))", a.trace(1));
}

#[test]
fn comparisons() {
    let t = test!(comparisons);
    let a = t.given_masked("a = np.ma.array([1.0, 2, np.inf, 4], mask=[0, 1, 0, 0])");
    t.check(
        "np.ma.allequal(a, [1, 9, np.inf, 4])",
        ma::allequal(&a, [1.0, 9.0, np::inf, 4.0], ()),
    );
    t.check(
        "np.ma.allequal(a, [1, 9, np.inf, 4], fill_value=False)",
        ma::allequal(&a, [1.0, 9.0, np::inf, 4.0], false),
    );
    t.check("np.ma.allequal(a, 1)", ma::allequal(&a, 1, ()));
    t.check(
        "np.ma.allequal([1, 2], [1, 2], fill_value=False)",
        ma::allequal([1, 2], [1, 2], false),
    );
    t.check(
        "np.ma.allclose(a, [1, 9, np.inf, 4.00001])",
        ma::allclose(&a, [1.0, 9.0, np::inf, 4.00001], ()),
    );
    t.check(
        "np.ma.allclose(a, [1, 9, np.inf, 4.00001], masked_equal=False)",
        ma::allclose(&a, [1.0, 9.0, np::inf, 4.00001], false),
    );
    t.check(
        "np.ma.allclose(a, [1, 9, -np.inf, 4])",
        ma::allclose(&a, [1.0, 9.0, -np::inf, 4.0], ()),
    );
    t.check(
        "np.ma.allclose(a, [1, np.inf, np.inf, 4])",
        ma::allclose(&a, [1.0, np::inf, np::inf, 4.0], ()),
    );
    t.check(
        "np.ma.allclose([1.0, 2], [1.1, 2.1])",
        ma::allclose([1.0, 2.0], [1.1, 2.1], ()),
    );
    t.check(
        "np.ma.allclose([1.0, 2], [1.1, 2.1], atol=0.2)",
        ma::allclose([1.0, 2.0], [1.1, 2.1], AllClose::new().atol(0.2)),
    );
    t.check(
        "np.ma.allclose([1.0, 2], [1.1, 2.1], rtol=0.06)",
        ma::allclose([1.0, 2.0], [1.1, 2.1], AllClose::new().rtol(0.06)),
    );
    t.check(
        "np.ma.allclose([np.nan], [np.nan])",
        ma::allclose([np::nan], [np::nan], ()),
    );
    t.check(
        "np.ma.allclose([], [])",
        ma::allclose([0.0; 0], [0.0; 0], ()),
    );
}

#[test]
fn runs() {
    let t = test!(runs);
    let m = t.given_masked("m = np.ma.array(np.arange(8), mask=[0, 0, 1, 1, 0, 1, 0, 0])");
    let n = t.given_masked("n = np.ma.array(np.arange(3), mask=[1, 0, 1])");
    let all = t.given_masked("all = np.ma.masked_all(3)");
    let x = t.given_masked("x = np.ma.array(np.arange(12).reshape(3, 4), mask=[[0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0]])");
    t.check(
        "[np.ma.clump_masked(a) for a in (m, n, all, np.arange(3))]",
        [
            ma::clump_masked(&m),
            ma::clump_masked(&n),
            ma::clump_masked(&all),
            ma::clump_masked([0, 1, 2]),
        ],
    );
    t.check(
        "[np.ma.clump_unmasked(a) for a in (m, n, all, np.arange(3))]",
        [
            ma::clump_unmasked(&m),
            ma::clump_unmasked(&n),
            ma::clump_unmasked(&all),
            ma::clump_unmasked([0, 1, 2]),
        ],
    );
    t.check(
        "np.ma.flatnotmasked_contiguous(x)",
        ma::flatnotmasked_contiguous(&x),
    );
    t.check(
        "np.ma.notmasked_contiguous(x, axis=0)",
        ma::notmasked_contiguous(&x, 0),
    );
    t.check(
        "np.ma.notmasked_contiguous(x, axis=1)",
        ma::notmasked_contiguous(&x, -1),
    );
    t.check(
        "[np.ma.notmasked_contiguous(m)]",
        ma::notmasked_contiguous(&m, 0),
    );
    t.check(
        "[np.ma.flatnotmasked_edges(a) for a in (m, n, all, x, np.arange(3))]",
        [&m, &n, &all, &x, &np::arange(3).unwrap().into()].map(ma::flatnotmasked_edges),
    );
    t.check(
        "np.ma.notmasked_edges(x, axis=0)",
        ma::notmasked_edges(&x, 0),
    );
    t.check(
        "np.ma.notmasked_edges(x, axis=1)",
        ma::notmasked_edges(&x, 1),
    );
    t.fails(
        "np.ma.notmasked_contiguous(np.ma.zeros((1, 1, 1)), axis=0)",
        ma::notmasked_contiguous(np::zeros((1, 1, 1), ()).unwrap(), 0),
    );
}

#[test]
fn rows_and_columns() {
    let t = test!(rows_and_columns);
    let x = t.given_masked("x = np.ma.array(np.arange(12).reshape(3, 4), mask=[[0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]])");
    let c = t.given_masked(
        "c = np.ma.array(np.arange(12).reshape(3, 2, 2), mask=np.arange(12).reshape(3, 2, 2) == 5)",
    );
    t.check("np.ma.compress_rows(x)", ma::compress_rows(&x));
    t.check("np.ma.compress_cols(x)", ma::compress_cols(&x));
    t.check("np.ma.compress_rowcols(x)", ma::compress_rowcols(&x, ()));
    t.check(
        "np.ma.compress_rowcols(x, -1)",
        ma::compress_rowcols(&x, -1),
    );
    t.check("np.ma.compress_nd(c)", ma::compress_nd(&c, ()));
    t.check("np.ma.compress_nd(c, 1)", ma::compress_nd(&c, 1));
    t.check("np.ma.compress_nd(c, (0, 2))", ma::compress_nd(&c, (0, 2)));
    t.check(
        "np.ma.compress_nd(np.ma.masked_all((2, 2)))",
        ma::compress_nd(ma::masked_all((2, 2), ()).unwrap(), ()),
    );
    t.check("np.ma.compress_nd([1, 2])", ma::compress_nd([1, 2], ()));
    t.check("np.ma.mask_rows(x)", ma::mask_rows(&x));
    t.check("np.ma.mask_cols(x)", ma::mask_cols(&x));
    t.check("np.ma.mask_rowcols(x)", ma::mask_rowcols(&x, ()));
    t.fails("np.ma.compress_rows([1, 2])", ma::compress_rows([1, 2]));
    t.fails("np.ma.compress_cols([1, 2])", ma::compress_cols([1, 2]));
    t.fails(
        "np.ma.compress_rowcols([1, 2])",
        ma::compress_rowcols([1, 2], ()),
    );
    t.fails("np.ma.mask_rowcols([1, 2])", ma::mask_rowcols([1, 2], ()));
}

#[test]
fn sets() {
    let t = test!(sets);
    let m = t.given_masked("m = np.ma.array([3, 1, 2, 1, 5], mask=[0, 0, 0, 1, 1])");
    let n = t.given_masked("n = np.ma.array([2, 5, 7, 7], mask=[0, 0, 1, 0])");
    t.check("np.ma.unique(m)", ma::unique(&m));
    t.check(
        "np.ma.unique(m, return_index=True, return_inverse=True)",
        ma::unique_all(&m),
    );
    t.check(
        "np.ma.unique([1.0, np.nan, np.nan])",
        ma::unique([1.0, np::nan, np::nan]),
    );
    t.check(
        "np.ma.unique(m.reshape(5, 1))",
        ma::unique(m.reshape((5, 1)).unwrap()),
    );
    t.check("np.ma.intersect1d(m, n)", ma::intersect1d(&m, &n, ()));
    t.check(
        "np.ma.intersect1d(m, [1, 9])",
        ma::intersect1d(&m, [1, 9], ()),
    );
    t.check(
        "np.ma.intersect1d([1, 2], [2, 3], assume_unique=True)",
        ma::intersect1d([1, 2], [2, 3], true),
    );
    t.check("np.ma.setxor1d(m, n)", ma::setxor1d(&m, &n, ()));
    t.check("np.ma.setxor1d(m, [1, 9])", ma::setxor1d(&m, [1, 9], ()));
    t.check("np.ma.union1d(m, n)", ma::union1d(&m, &n));
    t.check(
        "np.ma.union1d([1, 2], [2, 3.5])",
        ma::union1d([1, 2], [2.0, 3.5]),
    );
    t.check("np.ma.setdiff1d(m, n)", ma::setdiff1d(&m, &n, ()));
    t.check("np.ma.setdiff1d(m, [1, 9])", ma::setdiff1d(&m, [1, 9], ()));
    t.check(
        "np.ma.setdiff1d(m, n, assume_unique=True)",
        ma::setdiff1d(&m, &n, true),
    );
    t.check("np.ma.isin(m, n)", ma::isin(&m, &n, ()));
    t.check("np.ma.isin(m, [1, 9])", ma::isin(&m, [1, 9], ()));
    t.check(
        "np.ma.isin(m, [1, 9], invert=True)",
        ma::isin(&m, [1, 9], IsIn::new().invert(true)),
    );
    t.check(
        "np.ma.isin(m, n, invert=True)",
        ma::isin(&m, &n, IsIn::new().invert(true)),
    );
    t.check(
        "np.ma.isin([[1, 2], [3, 4]], [2, 4])",
        ma::isin([[1, 2], [3, 4]], [2, 4], ()),
    );
}

#[test]
fn averages() {
    let t = test!(averages);
    let m = t.given_masked("m = np.ma.array([[3, 1, 2], [1, 5, 4]], mask=[[0, 1, 0], [0, 1, 1]])");
    let f = t.given_masked(
        "f = np.ma.array(rng.normal(size=(3, 4)).astype('f4'), mask=rng.random((3, 4)) < 0.4)",
    );
    let all = t.given_masked("all = np.ma.masked_all((2, 3))");
    t.check("np.ma.average(m)", ma::average(&m, ()));
    t.check("np.ma.average(m, axis=0)", ma::average(&m, 0));
    t.check(
        "np.ma.average(m, axis=1, keepdims=True)",
        ma::average(&m, axis(1).keepdims(true)),
    );
    t.check(
        "np.ma.average(m, returned=True)",
        ma::average_with_weights(&m, ()),
    );
    t.check(
        "np.ma.average(m, axis=0, returned=True)",
        ma::average_with_weights(&m, 0),
    );
    let rows = || Average::new().axis(0).weights([1, 3]);
    t.check(
        "np.ma.average(m, axis=0, weights=[1, 3], returned=True)",
        ma::average_with_weights(&m, rows()),
    );
    t.check(
        "np.ma.average(f, axis=1, weights=[1, 2, 3, 4])",
        ma::average(&f, Average::new().axis(1).weights([1, 2, 3, 4])),
    );
    t.check(
        "np.ma.average(f, weights=np.abs(f.data))",
        ma::average(&f, Average::new().weights(np::abs(f.data()).unwrap())),
    );
    t.check("np.ma.average(all)", ma::average(&all, ()));
    t.check(
        "np.ma.average(m, axis=0, weights=[0, 0])",
        ma::average(&m, Average::new().axis(0).weights([0, 0])),
    );
    t.fails(
        "np.ma.average(m, weights=[1, 2])",
        ma::average(&m, Average::new().weights([1, 2])),
    );
    t.fails(
        "np.ma.average(m, axis=1, weights=[1, 2])",
        ma::average(&m, Average::new().axis(1).weights([1, 2])),
    );
}

#[test]
fn medians() {
    let t = test!(medians);
    let m = t
        .given_masked("m = np.ma.array(rng.integers(0, 9, (4, 5)), mask=rng.random((4, 5)) < 0.4)");
    let x = t.given_masked(
        "x = np.ma.array(rng.normal(size=(3, 4, 5)), mask=rng.random((3, 4, 5)) < 0.4)",
    );
    let f = t.given_masked(
        "f = np.ma.array(rng.normal(size=9).astype('f2'), mask=[0, 0, 0, 1, 1, 0, 0, 0, 0])",
    );
    let n = t.given_masked(
        "n = np.ma.array([[1, np.nan, 3], [np.nan, 2, np.inf]], mask=[[0, 0, 0], [1, 0, 0]])",
    );
    let all = t.given_masked("all = np.ma.masked_all((2, 3))");
    let part = t.given_masked("part = np.ma.array([[1, 2], [3, 4]], mask=[[1, 1], [0, 1]])");
    t.check("np.ma.median(m)", ma::median(&m, ()));
    t.check("np.ma.median(m, axis=0)", ma::median(&m, 0));
    t.check(
        "np.ma.median(m, axis=1, keepdims=True)",
        ma::median(&m, axis(1).keepdims(true)),
    );
    t.check("np.ma.median(x)", ma::median(&x, ()));
    t.check("np.ma.median(x, axis=(0, 2))", ma::median(&x, (0, 2)));
    t.check("np.ma.median(x, axis=-1)", ma::median(&x, -1));
    t.check("np.ma.median(f)", ma::median(&f, ()));
    t.check("np.ma.median(n)", ma::median(&n, ()));
    t.check("np.ma.median(n, axis=1)", ma::median(&n, 1));
    t.check("np.ma.median(n, axis=0)", ma::median(&n, 0));
    t.check("np.ma.median(all)", ma::median(&all, ()));
    t.check("np.ma.median(all, axis=0)", ma::median(&all, 0));
    t.check("np.ma.median(part, axis=1)", ma::median(&part, 1));
    t.check(
        "np.ma.median([[1, 2], [3, 9]], axis=0)",
        ma::median([[1, 2], [3, 9]], 0),
    );
    t.fails("np.ma.median(m, axis=2)", ma::median(&m, 2));
}

#[test]
fn covariances() {
    let t = test!(covariances);
    let x =
        t.given_masked("x = np.ma.array(rng.normal(size=(3, 6)), mask=rng.random((3, 6)) < 0.3)");
    let y =
        t.given_masked("y = np.ma.array(rng.normal(size=(3, 6)), mask=rng.random((3, 6)) < 0.3)");
    let v = t.given_masked("v = np.ma.array([1.0, 2, 4, 3], mask=[0, 0, 0, 1])");
    t.check("np.ma.cov(x)", ma::cov(&x, ()));
    t.check("np.ma.cov(x, y)", ma::cov(&x, &y));
    t.check("np.ma.cov(x, y[:1])", ma::cov(&x, y.get(..1).unwrap()));
    t.check(
        "np.ma.cov(x, rowvar=False)",
        ma::cov(&x, Cov::new().rowvar(false)),
    );
    t.check(
        "np.ma.cov(x, y, rowvar=False, bias=True)",
        ma::cov(&x, Cov::new().y(&y).rowvar(false).bias(true)),
    );
    t.check("np.ma.cov(x, ddof=2)", ma::cov(&x, Cov::new().ddof(2)));
    t.check("np.ma.cov(v)", ma::cov(&v, ()));
    t.check("np.ma.cov(v, [1, 2, 3, 4])", ma::cov(&v, [1, 2, 3, 4]));
    t.check("np.ma.corrcoef(x)", ma::corrcoef(&x, ()));
    t.check("np.ma.corrcoef(x, y)", ma::corrcoef(&x, &y));
    t.check("np.ma.corrcoef(v)", ma::corrcoef(&v, ()));
    t.check(
        "np.ma.corrcoef(x.T, rowvar=False)",
        ma::corrcoef(x.t(), Cov::new().rowvar(false)),
    );
    t.fails(
        "np.ma.cov(x, allow_masked=False)",
        ma::cov(&x, Cov::new().allow_masked(false)),
    );
}

#[test]
fn differences() {
    let t = test!(differences);
    let m = t.given_masked(
        "m = np.ma.array([[1, 5, 2, 8], [0, 3, 3, 1]], mask=[[0, 0, 1, 0], [0, 0, 0, 0]])",
    );
    t.check("np.ma.diff(m)", ma::diff(&m, ()));
    t.check("np.ma.diff(m, 2)", ma::diff(&m, 2));
    t.check("np.ma.diff(m, 0)", ma::diff(&m, 0));
    t.check("np.ma.diff(m, axis=0)", ma::diff(&m, Diff::new().axis(0)));
    t.check(
        "np.ma.diff(m, prepend=0, append=[[1], [2]])",
        ma::diff(&m, Diff::new().prepend(0).append([[1], [2]])),
    );
    t.check(
        "np.ma.diff(np.ma.array([True, False, False], mask=[0, 0, 1]))",
        ma::diff([Some(true), Some(false), None], ()),
    );
    t.fails("np.ma.diff(m, -1)", ma::diff(&m, -1));
    t.fails("np.ma.diff(np.ma.array(1))", ma::diff(1, ()));
    t.check("np.ma.ediff1d(m)", ma::ediff1d(&m, ()));
    t.check(
        "np.ma.ediff1d(m, to_begin=1.5, to_end=[1, 2])",
        ma::ediff1d(&m, Ediff1d::new().to_begin(1.5).to_end([1, 2])),
    );
    t.check("np.ma.ediff1d([3])", ma::ediff1d([3], ()));
    t.check("np.ma.vander(m[0])", ma::vander(m.get(0).unwrap(), ()));
    t.check("np.ma.vander(m[0], 2)", ma::vander(m.get(0).unwrap(), 2));
    t.check("np.ma.vander([2, 3], 3)", ma::vander([2, 3], 3));
}

#[test]
fn special_dtypes() {
    let t = test!(special_dtypes);
    let mut r = t.given_masked("r = np.ma.array([(1, 2.5), (3, 4)], dtype=[('x', int), ('y', float)], mask=[(0, 1), (0, 0)])");
    t.check("r['x']", r.field("x"));
    t.check("r['y']", r.field("y"));
    t.check("r.filled()", r.filled(()));
    t.check("r.recordmask", r.recordmask());
    t.check("r[1]", r.get(1));
    t.check("r.reshape(2, 1)", r.reshape((2, 1)));
    t.check("np.ma.concatenate((r, r))", ma::concatenate([&r, &r], ()));
    t.check("r == r", r.equal(&r));
    t.check(
        "np.ma.flatten_structured_array(r)",
        ma::flatten_structured_array(&r),
    );
    t.check(
        "np.ma.flatten_structured_array(np.zeros((2, 2), 'i4,(2,2)i2')).shape",
        ma::flatten_structured_array(np::zeros((2, 2), "i4,(2,2)i2").unwrap())
            .map(|m| m.shape().to_vec()),
    );
    r.set_field("x", [Some(7), None]).unwrap();
    t.check(
        "(lambda r: (r.__setitem__('x', np.ma.array([7, 0], mask=[0, 1])), r)[1])(r.copy())",
        &r,
    );
    r.set(0, masked).unwrap();
    t.check(
        "(lambda r: (r.__setitem__('x', np.ma.array([7, 0], mask=[0, 1])), r.__setitem__(0, np.ma.masked), r)[2])(r.copy())",
        &r,
    );
}

#[test]
fn iteration() {
    let t = test!(iteration);
    let m = t.given_masked("m = np.ma.array(np.arange(24).reshape(2, 3, 4), mask=np.arange(24).reshape(2, 3, 4) % 5 == 1)");
    t.check(
        "np.ma.apply_along_axis(np.ma.sum, 1, m)",
        ma::apply_along_axis(|v| v.sum(()), 1, &m),
    );
    t.check(
        "np.ma.apply_along_axis(lambda v: v[:2], 0, m)",
        ma::apply_along_axis(|v| v.get(..2), 0, &m),
    );
    t.check(
        "np.ma.apply_along_axis(lambda v: np.ma.array([[v.max(), 1.5]]), 2, m)",
        ma::apply_along_axis(
            |v| -> np::Result<_> {
                let max = v.max(())?;
                ma::reshape(ma::hstack((max, 1.5))?, (1, 2), ())
            },
            2,
            &m,
        ),
    );
    t.check(
        "np.ma.apply_over_axes(np.ma.sum, m, [0, 2])",
        ma::apply_over_axes(ma::sum, &m, [0, 2]),
    );
    t.check(
        "[(i, int(x)) for i, x in np.ma.ndenumerate(m[0, :, :2])]",
        ma::ndenumerate::<i64, (usize, usize)>(m.get((0, .., ..2)).unwrap())
            .map(|elements| elements.collect::<Vec<_>>()),
    );
}
