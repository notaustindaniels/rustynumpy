//! `np.linalg`: linear algebra.

use np::linalg::{
    self, MatrixRank, Norm, Pinv, QrMode, Svd, SvdResult,
    Triangle::{Lower, Upper},
};
use np::{Array, axis};
use rustynumpy as np;

/// The columns of a matrix, each multiplied with a number.
fn scaled(vectors: &Array, numbers: &Array) -> np::Result<Array> {
    np::multiply(vectors, numbers.get((np::Ellipsis, np::NewAxis, ..))?)
}

#[test]
fn equations() {
    let t = test!(equations);
    let a = t.given("a = rng.normal(size=(2, 4, 4))");
    let b = t.given("b = rng.normal(size=(2, 4, 3))");
    let v = t.given("v = rng.normal(size=4)");
    let z = t.given("z = a[0] + 1j * a[1]");
    let f = t.given("f = a.astype('f4')");
    let i = t.given("i = rng.integers(-9, 9, size=(3, 3))");
    let empty = t.given("empty = np.ones((2, 0, 0), 'f4')");
    t.check_close("np.linalg.solve(a, b)", linalg::solve(&a, &b));
    t.check_close("np.linalg.solve(a, v)", linalg::solve(&a, &v));
    t.check_close(
        "np.linalg.solve(a[0], b)",
        linalg::solve(a.get(0).unwrap(), &b),
    );
    t.check_close("np.linalg.solve(z, v)", linalg::solve(&z, &v));
    t.check_close("np.linalg.solve(f, v.astype('f4'))", {
        linalg::solve(&f, v.astype(np::float32).unwrap())
    });
    t.check_close("np.linalg.solve(f, v)", linalg::solve(&f, &v));
    t.check_close(
        "np.linalg.solve(i, [1, 2, 3])",
        linalg::solve(&i, [1, 2, 3]),
    );
    t.check("np.linalg.solve(empty, np.ones((0, 2), 'f4'))", {
        linalg::solve(&empty, np::ones((0, 2), np::float32).unwrap())
    });
    t.fails("np.linalg.solve(np.ones((2, 2)), [1, 2])", {
        linalg::solve(np::ones((2, 2), ()).unwrap(), [1, 2])
    });
    t.fails("np.linalg.solve(b, b)", linalg::solve(&b, &b));
    t.fails("np.linalg.solve(v, b)", linalg::solve(&v, &b));
    t.fails("np.linalg.solve(a, 1)", linalg::solve(&a, 1));
    t.fails("np.linalg.solve(a, np.ones(3))", {
        linalg::solve(&a, np::ones(3, ()).unwrap())
    });
    t.fails("np.linalg.solve(a.astype('f2'), v)", {
        linalg::solve(a.astype(np::float16).unwrap(), &v)
    });

    t.check_close("np.linalg.inv(a)", linalg::inv(&a));
    t.check_close("np.linalg.inv(z)", linalg::inv(&z));
    t.check_close("np.linalg.inv(f)", linalg::inv(&f));
    t.check_close("np.linalg.inv(i)", linalg::inv(&i));
    t.check("np.linalg.inv(empty)", linalg::inv(&empty));
    t.check("np.linalg.inv([[True]])", linalg::inv([[true]]));
    t.fails(
        "np.linalg.inv([[1, 2], [2, 4]])",
        linalg::inv([[1, 2], [2, 4]]),
    );
    t.fails("np.linalg.inv(v)", linalg::inv(&v));
    t.fails("np.linalg.inv(b)", linalg::inv(&b));
    t.fails("np.linalg.inv(2)", linalg::inv(2));

    let c = t.given("c = np.eye(24).reshape(6, 4, 2, 3, 4) + a[0, 0, 0]");
    let d = t.given("d = rng.normal(size=(6, 4))");
    t.check_close(
        "np.linalg.tensorsolve(c, d)",
        linalg::tensorsolve(&c, &d, ()),
    );
    let moved = t.given("moved = np.moveaxis(c, 0, 2)");
    t.check_close("np.linalg.tensorsolve(moved, d.T, axes=(1, 3))", {
        linalg::tensorsolve(&moved, d.t(), (1, 3))
    });
    t.check_close(
        "np.linalg.tensorsolve(np.moveaxis(c, 2, 0), d, axes=(0,))",
        { linalg::tensorsolve(np::moveaxis(&c, 2, 0).unwrap(), &d, 0) },
    );
    let e = t.given("e = np.eye(24).reshape(4, 6, 8, 3) * 2");
    t.fails_with(
        "np.linalg.tensorsolve(e, d[0])",
        linalg::tensorsolve(&e, d.get(0).unwrap(), ()),
        "LinAlgError: Input arrays must satisfy the requirement \
         prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])",
    );
    t.check_close("np.linalg.tensorinv(e)", linalg::tensorinv(&e, ()));
    t.check_close("np.linalg.tensorinv(e.reshape(24, 8, 3), ind=1)", {
        linalg::tensorinv(e.reshape((24, 8, 3)).unwrap(), 1)
    });
    t.fails("np.linalg.tensorinv(e, ind=0)", linalg::tensorinv(&e, 0));
    t.fails("np.linalg.tensorinv(e, ind=-1)", linalg::tensorinv(&e, -1));
    t.fails("np.linalg.tensorinv(e, ind=1)", linalg::tensorinv(&e, 1));

    t.check("np.linalg.matrix_power(i, 5)", linalg::matrix_power(&i, 5));
    t.check("np.linalg.matrix_power(i, 1)", linalg::matrix_power(&i, 1));
    t.check("np.linalg.matrix_power(i, 2)", linalg::matrix_power(&i, 2));
    t.check("np.linalg.matrix_power(i, 3)", linalg::matrix_power(&i, 3));
    t.check("np.linalg.matrix_power(i, 8)", linalg::matrix_power(&i, 8));
    t.check("np.linalg.matrix_power(i, 0)", linalg::matrix_power(&i, 0));
    t.check("np.linalg.matrix_power(f, 0)", linalg::matrix_power(&f, 0));
    t.check_close(
        "np.linalg.matrix_power(a, -3)",
        linalg::matrix_power(&a, -3),
    );
    t.check_close(
        "np.linalg.matrix_power(z, -1)",
        linalg::matrix_power(&z, -1),
    );
    t.fails("np.linalg.matrix_power(b, 2)", linalg::matrix_power(&b, 2));
}

#[test]
fn least_squares() {
    let t = test!(least_squares);
    let a = t.given("a = rng.normal(size=(6, 3))");
    let b = t.given("b = rng.normal(size=(6, 2))");
    let v = t.given("v = rng.normal(size=6)");
    let z = t.given("z = a[:3] + 1j * a[3:]");
    let singular = t.given("singular = np.array([[1, 2], [2, 4], [3, 6]])");
    let parts = |a: &Array, b: &Array, rcond: f64| {
        let r = linalg::lstsq(a, b, rcond)?;
        Ok::<_, np::Error>((r.x, r.residuals, r.rank, r.s))
    };
    let defaults = |a: &Array, b: &Array| {
        let r = linalg::lstsq(a, b, ())?;
        Ok::<_, np::Error>((r.x, r.residuals, r.rank, r.s))
    };
    t.check_close("np.linalg.lstsq(a, b)", defaults(&a, &b));
    t.check_close("np.linalg.lstsq(a, v)", defaults(&a, &v));
    t.check_close("np.linalg.lstsq(a.T, b[:3])", {
        defaults(&a.t().into_owned(), &b.get(..3).unwrap().into_owned())
    });
    t.check_close("np.linalg.lstsq(a.astype('f4'), v)", {
        defaults(&a.astype(np::float32).unwrap(), &v)
    });
    t.check_close("np.linalg.lstsq(a.astype('f4'), v.astype('f4'))", {
        defaults(
            &a.astype(np::float32).unwrap(),
            &v.astype(np::float32).unwrap(),
        )
    });
    t.check_close("np.linalg.lstsq(z, v[:3])", {
        defaults(&z, &v.get(..3).unwrap().into_owned())
    });
    t.check_close("np.linalg.lstsq(singular, v[:3])", {
        defaults(&singular, &v.get(..3).unwrap().into_owned())
    });
    t.check_close("np.linalg.lstsq(a, b, rcond=0.9)", parts(&a, &b, 0.9));
    t.check_close("np.linalg.lstsq(a, b, rcond=-1)", parts(&a, &b, -1.0));
    t.check("np.linalg.lstsq(np.ones((0, 2)), np.ones((0, 3)))", {
        defaults(
            &np::ones((0, 2), ()).unwrap(),
            &np::ones((0, 3), ()).unwrap(),
        )
    });
    t.check("np.linalg.lstsq(np.ones((3, 0)), v[:3])", {
        defaults(
            &np::ones((3, 0), ()).unwrap(),
            &v.get(..3).unwrap().into_owned(),
        )
    });
    t.check("np.linalg.lstsq(np.ones((3, 2)), np.ones((3, 0)))", {
        defaults(
            &np::ones((3, 2), ()).unwrap(),
            &np::ones((3, 0), ()).unwrap(),
        )
    });
    t.fails("np.linalg.lstsq(a, b[1:])", {
        linalg::lstsq(&a, b.get(1..).unwrap(), ())
    });
    t.fails("np.linalg.lstsq(v, v)", linalg::lstsq(&v, &v, ()));
    t.fails("np.linalg.lstsq(a, np.ones((6, 2, 2)))", {
        linalg::lstsq(&a, np::ones((6, 2, 2), ()).unwrap(), ())
    });

    t.check_close("np.linalg.pinv(a)", linalg::pinv(&a, ()));
    t.check_close("np.linalg.pinv(z)", linalg::pinv(&z, ()));
    t.check_close("np.linalg.pinv(singular)", linalg::pinv(&singular, ()));
    t.check_close("np.linalg.pinv(a, 0.9)", linalg::pinv(&a, 0.9));
    t.check_close("np.linalg.pinv(a, rtol=0.9)", {
        linalg::pinv(&a, Pinv::new().rtol(0.9))
    });
    t.check_close("np.linalg.pinv(np.stack([a, a]), [0.9, 0])", {
        linalg::pinv(np::stack([&a, &a], 0).unwrap(), [0.9, 0.0])
    });
    let s = t.given("s = z @ z.conj().T");
    t.check_close("np.linalg.pinv(s, hermitian=True)", {
        linalg::pinv(&s, Pinv::new().hermitian(true))
    });
    t.check("np.linalg.pinv(np.ones((2, 0, 3)))", {
        linalg::pinv(np::ones((2, 0, 3), ()).unwrap(), ())
    });
    t.fails("np.linalg.pinv(a, 0.1, rtol=0.1)", {
        linalg::pinv(&a, Pinv::new().rcond(0.1).rtol(0.1))
    });
    t.fails("np.linalg.pinv(v)", linalg::pinv(&v, ()));
}

#[test]
fn eigenvalues() {
    let t = test!(eigenvalues);
    let a = t.given("a = rng.normal(size=(2, 4, 4))");
    let z = t.given("z = a[0] + 1j * a[1]");
    let s = t.given("s = a + a.swapaxes(1, 2)");
    let c = t.given("c = z + z.conj().T");
    let f = t.given("f = a.astype('f4')");
    // The order of the eigenvalues is not defined, and neither is the scale of the vectors.
    let sorted = |a: &Array| np::sort(linalg::eigvals(a)?, ());
    t.check_close("np.sort(np.linalg.eigvals(z))", sorted(&z));
    t.check_close("np.sort(np.linalg.eigvals(a))", sorted(&a));
    t.check_close("np.sort(np.linalg.eigvals(f))", sorted(&f));
    t.check_close("np.sort(np.linalg.eigvals([[2, 1], [0, 3]]))", {
        sorted(&np::array([[2, 1], [0, 3]]))
    });
    let rebuilt = |a: &Array| {
        let (w, v) = linalg::eig(a)?;
        let is_one = np::isclose(linalg::norm(&v, axis(-2))?, 1, ())?;
        assert!(is_one.all(())?.truth()?);
        np::matmul(scaled(&v, &w)?, linalg::inv(&v)?)
    };
    t.check_close("a + 0j", rebuilt(&a));
    t.check_close("z", rebuilt(&z));
    t.check_close("f + 0j", rebuilt(&f));
    t.check("np.linalg.eig(np.ones((0, 0)))", {
        linalg::eig(np::ones((0, 0), ()).unwrap())
    });
    t.fails("np.linalg.eig([[1, np.inf], [1, 1]])", {
        linalg::eig([[1.0, np::inf], [1.0, 1.0]])
    });
    t.fails("np.linalg.eigvals([[1, np.nan], [1, 1]])", {
        linalg::eigvals([[1.0, np::nan], [1.0, 1.0]])
    });
    t.fails("np.linalg.eig([1, 2])", linalg::eig([1, 2]));
    t.fails("np.linalg.eigvals([[1, 2]])", linalg::eigvals([[1, 2]]));

    t.check_close("np.linalg.eigvalsh(s)", linalg::eigvalsh(&s, ()));
    t.check_close("np.linalg.eigvalsh(c)", linalg::eigvalsh(&c, ()));
    t.check_close("np.linalg.eigvalsh(a, 'L')", linalg::eigvalsh(&a, Lower));
    t.check_close("np.linalg.eigvalsh(a, 'U')", linalg::eigvalsh(&a, Upper));
    t.check_close("np.linalg.eigvalsh(f)", linalg::eigvalsh(&f, ()));
    t.check_close("np.linalg.eigvalsh([[1, 2], [2, 1]])", {
        linalg::eigvalsh([[1, 2], [2, 1]], ())
    });
    t.check_close("np.linalg.eigh(a, 'U').eigenvalues", {
        linalg::eigh(&a, Upper).map(|(w, _)| w)
    });
    let rebuilt = |a: &Array| {
        let (w, v) = linalg::eigh(a, ())?;
        np::matmul(scaled(&v, &w)?, np::conjugate(v.mt()?)?)
    };
    t.check_close("s", rebuilt(&s));
    t.check_close("c", rebuilt(&c));
    t.check("np.linalg.eigh([[2.0, 0.0], [0.0, 3.0]])", {
        linalg::eigh([[2.0, 0.0], [0.0, 3.0]], ())
    });
    t.fails("np.linalg.eigh([[1, 2]])", linalg::eigh([[1, 2]], ()));
    t.fails("np.linalg.eigvalsh(2)", linalg::eigvalsh(2, ()));
}

#[test]
fn decompositions() {
    let t = test!(decompositions);
    let _a = t.given("a = rng.normal(size=(2, 3, 3))");
    let _z = t.given("z = a[0] + 1j * a[1]");
    let p = t.given("p = a @ a.swapaxes(1, 2)");
    let q = t.given("q = z @ z.conj().T");
    t.check_close("np.linalg.cholesky(p)", linalg::cholesky(&p, ()));
    t.check_close("np.linalg.cholesky(p, upper=True)", {
        linalg::cholesky(&p, Upper)
    });
    t.check_close("np.linalg.cholesky(q)", linalg::cholesky(&q, ()));
    t.check_close("np.linalg.cholesky(q, upper=True)", {
        linalg::cholesky(&q, Upper)
    });
    t.check("np.linalg.cholesky([[4, 2], [2, 10]])", {
        linalg::cholesky([[4, 2], [2, 10]], ())
    });
    t.check("np.linalg.cholesky(np.array([[4]], 'f4'))", {
        linalg::cholesky([[4.0f32]], ())
    });
    t.fails("np.linalg.cholesky([[1, 2], [2, 1]])", {
        linalg::cholesky([[1, 2], [2, 1]], ())
    });
    t.fails(
        "np.linalg.cholesky([[1, 2]])",
        linalg::cholesky([[1, 2]], ()),
    );

    let tall = t.given("tall = rng.normal(size=(2, 5, 3))");
    let wide = t.given("wide = rng.normal(size=(3, 5)) * (1 + 2j)");
    t.check_close("tuple(np.linalg.qr(tall))", linalg::qr(&tall, ()));
    t.check_close("tuple(np.linalg.qr(tall, 'complete'))", {
        linalg::qr(&tall, QrMode::Complete)
    });
    t.check_close("tuple(np.linalg.qr(tall, 'raw'))", {
        linalg::qr(&tall, QrMode::Raw)
    });
    t.check_close("np.linalg.qr(tall, 'r')", linalg::qr_r(&tall));
    t.check_close("tuple(np.linalg.qr(wide))", linalg::qr(&wide, ()));
    t.check_close("tuple(np.linalg.qr(wide, 'complete'))", {
        linalg::qr(&wide, QrMode::Complete)
    });
    t.check_close("np.linalg.qr(wide, 'r')", linalg::qr_r(&wide));
    t.check_close("tuple(np.linalg.qr([[1, 2], [3, 4]]))", {
        linalg::qr([[1, 2], [3, 4]], ())
    });
    t.check_close("tuple(np.linalg.qr(tall.astype('f4'), 'raw'))", {
        linalg::qr(tall.astype(np::float32).unwrap(), QrMode::Raw)
    });
    t.check("tuple(np.linalg.qr(np.ones((3, 0)), 'complete'))", {
        linalg::qr(np::ones((3, 0), ()).unwrap(), QrMode::Complete)
    });
    t.check("tuple(np.linalg.qr(np.ones((0, 3))))", {
        linalg::qr(np::ones((0, 3), ()).unwrap(), ())
    });
    t.fails("np.linalg.qr([1, 2])", linalg::qr([1, 2], ()));
    t.fails("np.linalg.qr([1, 2], 'r')", linalg::qr_r([1, 2]));
}

#[test]
fn singular_values() {
    let t = test!(singular_values);
    let a = t.given("a = rng.normal(size=(2, 3, 5))");
    let z = t.given("z = a[0] + 1j * a[1]");
    let s = t.given("s = z @ z.conj().T - 5 * np.eye(3)");
    t.check_close("np.linalg.svdvals(a)", linalg::svdvals(&a));
    t.check_close("np.linalg.svdvals(z)", linalg::svdvals(&z));
    t.check_close("np.linalg.svdvals(a.astype('f4'))", {
        linalg::svdvals(a.astype(np::float32).unwrap())
    });
    t.check_close("np.linalg.svdvals([[1, 2], [3, 4]])", {
        linalg::svdvals([[1, 2], [3, 4]])
    });
    t.fails("np.linalg.svdvals([1, 2])", linalg::svdvals([1, 2]));
    // The signs of the vectors are not defined.
    let product = |r: SvdResult| np::matmul(scaled(&r.u, &r.s)?, r.vh);
    t.check_close("a", linalg::svd(&a, false).and_then(product));
    t.check_close("z", linalg::svd(&z, false).and_then(product));
    let hermitian = Svd::new().hermitian(true);
    t.check_close("s", linalg::svd(&s, hermitian.clone()).and_then(product));
    t.check_close("np.linalg.svd(s, hermitian=True).S", {
        linalg::svd(&s, hermitian).map(|r| r.s)
    });
    let full = linalg::svd(&a, ()).unwrap();
    t.check_close("np.linalg.svdvals(a)", &full.s);
    assert_eq!(full.u.shape(), [2, 3, 3]);
    assert_eq!(full.vh.shape(), [2, 5, 5]);
    let unit = np::matmul(&full.vh, full.vh.mt().unwrap());
    t.check_close("np.stack([np.eye(5)] * 2)", unit);
    let first = full.vh.get((np::Ellipsis, ..3, ..)).unwrap();
    t.check_close("a", np::matmul(scaled(&full.u, &full.s).unwrap(), first));
    t.check("tuple(np.linalg.svd(np.ones((0, 2))))", {
        linalg::svd(np::ones((0, 2), ()).unwrap(), ()).map(|r| (r.u, r.s, r.vh))
    });
    t.fails("np.linalg.svd([1, 2])", linalg::svd([1, 2], ()));
    t.fails("np.linalg.svd([[np.nan]])", linalg::svd([[np::nan]], ()));
}

#[test]
fn norms() {
    let t = test!(norms);
    let v = t.given("v = rng.normal(size=5)");
    let a = t.given("a = rng.normal(size=(3, 4))");
    let b = t.given("b = rng.normal(size=(2, 3, 4))");
    let z = t.given("z = a[:, :3] * (1 - 2j)");
    let f = t.given("f = a.astype('f4')");
    let i = t.given("i = rng.integers(-9, 9, size=(3, 3))");
    t.check("np.linalg.norm(v)", linalg::norm(&v, ()));
    t.check("np.linalg.norm(a)", linalg::norm(&a, ()));
    t.check("np.linalg.norm(b)", linalg::norm(&b, ()));
    t.check("np.linalg.norm(z)", linalg::norm(&z, ()));
    t.check("np.linalg.norm(f)", linalg::norm(&f, ()));
    t.check("np.linalg.norm(i)", linalg::norm(&i, ()));
    t.check("np.linalg.norm(-3)", linalg::norm(-3, ()));
    t.check("np.linalg.norm([])", linalg::norm([0.0; 0], ()));
    t.check("np.linalg.norm(b, keepdims=True)", {
        linalg::norm(&b, Norm::new().keepdims(true))
    });
    t.check("np.linalg.norm(v, 0)", linalg::norm(&v, 0));
    t.check("np.linalg.norm(v, 1)", linalg::norm(&v, 1));
    t.check("np.linalg.norm(v, -1)", linalg::norm(&v, -1));
    t.check("np.linalg.norm(v, 2)", linalg::norm(&v, 2));
    t.check("np.linalg.norm(v, 3)", linalg::norm(&v, 3));
    t.check("np.linalg.norm(v, 0.5)", linalg::norm(&v, 0.5));
    t.check("np.linalg.norm(v, np.inf)", linalg::norm(&v, np::inf));
    t.check("np.linalg.norm(v, -np.inf)", linalg::norm(&v, -np::inf));
    t.check("np.linalg.norm(v, 1, keepdims=True)", {
        linalg::norm(&v, Norm::new().ord(1).keepdims(true))
    });
    t.fails("np.linalg.norm(v, 'fro')", linalg::norm(&v, "fro"));
    t.fails("np.linalg.norm(v, 'nuc')", linalg::norm(&v, "nuc"));
    t.check("np.linalg.norm(a, 1)", linalg::norm(&a, 1));
    t.check("np.linalg.norm(a, -1)", linalg::norm(&a, -1));
    t.check_close("np.linalg.norm(a, 2)", linalg::norm(&a, 2));
    t.check_close("np.linalg.norm(a, -2)", linalg::norm(&a, -2));
    t.check("np.linalg.norm(a, np.inf)", linalg::norm(&a, np::inf));
    t.check("np.linalg.norm(a, -np.inf)", linalg::norm(&a, -np::inf));
    t.check("np.linalg.norm(a, 'fro')", linalg::norm(&a, "fro"));
    t.check_close("np.linalg.norm(a, 'nuc')", linalg::norm(&a, "nuc"));
    t.check("np.linalg.norm(z, 1)", linalg::norm(&z, 1));
    t.check("np.linalg.norm(f, 1)", linalg::norm(&f, 1));
    t.fails("np.linalg.norm(a, 3)", linalg::norm(&a, 3));
    t.fails("np.linalg.norm(a, 0)", linalg::norm(&a, 0));
    t.fails("np.linalg.norm(a, 'max')", linalg::norm(&a, "max"));
    t.fails("np.linalg.norm(b, 1)", linalg::norm(&b, 1));
    t.fails("np.linalg.norm(3, 1)", linalg::norm(3, 1));

    t.check("np.linalg.norm(a, axis=0)", linalg::norm(&a, axis(0)));
    t.check("np.linalg.norm(z, axis=-1)", linalg::norm(&z, axis(-1)));
    t.check("np.linalg.norm(f, axis=1)", linalg::norm(&f, axis(1)));
    t.check("np.linalg.norm(i, axis=(1,))", linalg::norm(&i, axis([1])));
    t.check("np.linalg.norm(b, axis=1, keepdims=True)", {
        linalg::norm(&b, axis(1).keepdims(true))
    });
    t.check("np.linalg.norm(b, 3, axis=1, keepdims=True)", {
        linalg::norm(&b, axis(1).keepdims(true).ord(3))
    });
    t.check(
        "np.linalg.norm(f, 3, axis=1)",
        linalg::norm(&f, axis(1).ord(3)),
    );
    t.check(
        "np.linalg.norm(z, 0, axis=1)",
        linalg::norm(&z, axis(1).ord(0)),
    );
    t.check("np.linalg.norm(z, 1.5, axis=1)", {
        linalg::norm(&z, axis(1).ord(1.5))
    });
    t.check(
        "np.linalg.norm(b, axis=(0, 2))",
        linalg::norm(&b, axis((0, 2))),
    );
    t.check("np.linalg.norm(b, 1, axis=(2, 0))", {
        linalg::norm(&b, axis((2, 0)).ord(1))
    });
    t.check("np.linalg.norm(b, np.inf, axis=(0, 2), keepdims=True)", {
        linalg::norm(&b, axis((0, 2)).ord(np::inf).keepdims(true))
    });
    t.check("np.linalg.norm(b, -np.inf, axis=(0, 2))", {
        linalg::norm(&b, axis((0, 2)).ord(-np::inf))
    });
    t.check("np.linalg.norm(b, -1, axis=(0, 2))", {
        linalg::norm(&b, axis((0, 2)).ord(-1))
    });
    t.check_close("np.linalg.norm(b, 2, axis=(0, 2), keepdims=True)", {
        linalg::norm(&b, axis((0, 2)).ord(2).keepdims(true))
    });
    t.check_close("np.linalg.norm(b, 'nuc', axis=(2, 1))", {
        linalg::norm(&b, axis((2, 1)).ord("nuc"))
    });
    t.fails(
        "np.linalg.norm(b, axis=(0, 0))",
        linalg::norm(&b, axis((0, 0))),
    );
    t.fails(
        "np.linalg.norm(b, axis=(0, -3))",
        linalg::norm(&b, axis((0, -3))),
    );
    t.fails("np.linalg.norm(b, axis=3)", linalg::norm(&b, axis(3)));
    t.fails(
        "np.linalg.norm(b, axis=(0, 3))",
        linalg::norm(&b, axis((0, 3))),
    );
    t.fails("np.linalg.norm(b, axis=(0, 1, 2))", {
        linalg::norm(&b, axis((0, 1, 2)))
    });
    t.fails("np.linalg.norm(a, dtype='f4')", {
        linalg::norm(&a, np::Reduce::new().dtype(np::float32))
    });
    t.check("np.linalg.norm(np.ones((0, 3)), 1)", {
        linalg::norm(np::ones((0, 3), ()).unwrap(), 1)
    });
    t.check("np.linalg.norm(np.ones((0, 3)), 2)", {
        linalg::norm(np::ones((0, 3), ()).unwrap(), 2)
    });
    t.fails("np.linalg.norm(np.ones((0, 3)), -np.inf)", {
        linalg::norm(np::ones((0, 3), ()).unwrap(), -np::inf)
    });
    t.check("np.linalg.norm([1, np.nan], np.inf)", {
        linalg::norm([1.0, np::nan], np::inf)
    });

    t.check("np.linalg.matrix_norm(b)", linalg::matrix_norm(&b, ()));
    t.check(
        "np.linalg.matrix_norm(b, ord=1)",
        linalg::matrix_norm(&b, 1),
    );
    t.check("np.linalg.matrix_norm(b, keepdims=True)", {
        linalg::matrix_norm(&b, Norm::new().keepdims(true))
    });
    t.fails("np.linalg.matrix_norm(v)", linalg::matrix_norm(&v, ()));
    t.fails("np.linalg.matrix_norm(a, axis=1)", {
        linalg::matrix_norm(&a, axis(1))
    });
    t.check("np.linalg.vector_norm(b)", linalg::vector_norm(&b, ()));
    t.check(
        "np.linalg.vector_norm(b, axis=1)",
        linalg::vector_norm(&b, axis(1)),
    );
    t.check(
        "np.linalg.vector_norm(b, ord=1)",
        linalg::vector_norm(&b, 1),
    );
    t.check("np.linalg.vector_norm(b, axis=(2, 0), ord=3)", {
        linalg::vector_norm(&b, axis((2, 0)).ord(3))
    });
    t.check("np.linalg.vector_norm(b, axis=(2, 0), keepdims=True)", {
        linalg::vector_norm(&b, axis((2, 0)).keepdims(true))
    });
    t.check("np.linalg.vector_norm(b, keepdims=True)", {
        linalg::vector_norm(&b, Norm::new().keepdims(true))
    });
    t.check(
        "np.linalg.vector_norm(i, axis=0, keepdims=True, ord=np.inf)",
        { linalg::vector_norm(&i, axis(0).keepdims(true).ord(np::inf)) },
    );
    t.fails("np.linalg.vector_norm(b, axis=3)", {
        linalg::vector_norm(&b, axis(3))
    });
}

#[test]
fn numbers() {
    let t = test!(numbers);
    let a = t.given("a = rng.normal(size=(2, 3, 3))");
    let z = t.given("z = a[0] + 1j * a[1]");
    let f = t.given("f = a.astype('f4')");
    let wide = t.given("wide = rng.normal(size=(3, 5))");
    let singular = t.given("singular = np.array([[1, 2], [2, 4]])");
    t.check_close("np.linalg.cond(a)", linalg::cond(&a, ()));
    t.check_close("np.linalg.cond(wide)", linalg::cond(&wide, ()));
    t.check_close("np.linalg.cond(z, 2)", linalg::cond(&z, 2));
    t.check_close("np.linalg.cond(z, -2)", linalg::cond(&z, -2));
    t.check_close("np.linalg.cond(a, 1)", linalg::cond(&a, 1));
    t.check_close("np.linalg.cond(z, 'fro')", linalg::cond(&z, "fro"));
    t.check_close("np.linalg.cond(f, 'nuc')", linalg::cond(&f, "nuc"));
    t.check_close("np.linalg.cond(f, np.inf)", linalg::cond(&f, np::inf));
    t.check("np.linalg.cond(singular, 1)", linalg::cond(&singular, 1));
    t.check("np.linalg.cond([[0, 0], [0, 0]])", {
        linalg::cond([[0, 0], [0, 0]], ())
    });
    t.check("np.linalg.cond([[np.nan, 0], [0, 1]], 1)", {
        linalg::cond([[np::nan, 0.0], [0.0, 1.0]], 1)
    });
    t.fails("np.linalg.cond(np.ones((0, 0)))", {
        linalg::cond(np::ones((0, 0), ()).unwrap(), ())
    });
    t.fails("np.linalg.cond(wide, 1)", linalg::cond(&wide, 1));
    t.fails("np.linalg.cond(a, 5)", linalg::cond(&a, 5));

    t.check_close("np.linalg.det(a)", linalg::det(&a));
    t.check_close("np.linalg.det(z)", linalg::det(&z));
    t.check_close("np.linalg.det(f)", linalg::det(&f));
    t.check("np.linalg.det([[1, 2], [2, 4]])", linalg::det(&singular));
    t.check("np.linalg.det(np.ones((0, 0)))", {
        linalg::det(np::ones((0, 0), ()).unwrap())
    });
    t.fails("np.linalg.det(wide)", linalg::det(&wide));
    t.fails("np.linalg.det(1)", linalg::det(1));
    t.check_close("tuple(np.linalg.slogdet(a))", linalg::slogdet(&a));
    t.check_close("tuple(np.linalg.slogdet(z))", linalg::slogdet(&z));
    t.check_close("tuple(np.linalg.slogdet(f))", linalg::slogdet(&f));
    t.check(
        "tuple(np.linalg.slogdet(singular))",
        linalg::slogdet(&singular),
    );
    t.fails("np.linalg.slogdet(wide)", linalg::slogdet(&wide));

    let ranks = t.given("ranks = np.stack([a[0], np.ones((3, 3)), np.zeros((3, 3))])");
    t.check(
        "np.linalg.matrix_rank(ranks)",
        linalg::matrix_rank(&ranks, ()),
    );
    t.check(
        "np.linalg.matrix_rank(wide)",
        linalg::matrix_rank(&wide, ()),
    );
    t.check("np.linalg.matrix_rank(ranks, 3.1)", {
        linalg::matrix_rank(&ranks, 3.1)
    });
    t.check("np.linalg.matrix_rank(ranks, [0.1, 3.1, 0.1])", {
        linalg::matrix_rank(&ranks, [0.1, 3.1, 0.1])
    });
    t.check("np.linalg.matrix_rank(ranks, rtol=0.9)", {
        linalg::matrix_rank(&ranks, MatrixRank::new().rtol(0.9))
    });
    t.check("np.linalg.matrix_rank(singular, hermitian=True)", {
        linalg::matrix_rank(&singular, MatrixRank::new().hermitian(true))
    });
    t.check(
        "np.linalg.matrix_rank([0, 1])",
        linalg::matrix_rank([0, 1], ()),
    );
    t.check(
        "np.linalg.matrix_rank([0, 0])",
        linalg::matrix_rank([0, 0], ()),
    );
    t.check("np.linalg.matrix_rank(0)", linalg::matrix_rank(0, ()));
    t.check("np.linalg.matrix_rank(np.ones((0, 2)))", {
        linalg::matrix_rank(np::ones((0, 2), ()).unwrap(), ())
    });
    t.fails("np.linalg.matrix_rank(a, tol=1, rtol=1)", {
        linalg::matrix_rank(&a, MatrixRank::new().tol(1).rtol(1))
    });
}

#[test]
fn matrix_products() {
    let t = test!(matrix_products);
    let a = t.given("a = rng.normal(size=(4, 5))");
    let b = t.given("b = rng.normal(size=(5, 2))");
    let c = t.given("c = rng.normal(size=(2, 7))");
    let d = t.given("d = rng.normal(size=(7, 3)) * 1j");
    let v = t.given("v = rng.integers(-5, 5, size=5)");
    let w = t.given("w = rng.integers(-5, 5, size=3)");
    t.check("np.linalg.multi_dot([a, b])", linalg::multi_dot([&a, &b]));
    t.check("np.linalg.multi_dot([a, b, c])", {
        linalg::multi_dot([&a, &b, &c])
    });
    t.check("np.linalg.multi_dot([a, b, c, d])", {
        linalg::multi_dot([&a, &b, &c, &d])
    });
    t.check("np.linalg.multi_dot([v, b, c, d])", {
        linalg::multi_dot([&v, &b, &c, &d])
    });
    t.check("np.linalg.multi_dot([v, b, c, d, w])", {
        linalg::multi_dot([&v, &b, &c, &d, &w])
    });
    t.check("np.linalg.multi_dot([b, c, d, w])", {
        linalg::multi_dot([&b, &c, &d, &w])
    });
    t.fails("np.linalg.multi_dot([a])", linalg::multi_dot([&a]));
    t.fails("np.linalg.multi_dot([a, c])", linalg::multi_dot([&a, &c]));
    t.fails(
        "np.linalg.multi_dot([a, v, a])",
        linalg::multi_dot([&a, &v, &a]),
    );
    t.fails(
        "np.linalg.multi_dot([a, a, a])",
        linalg::multi_dot([&a, &a, &a]),
    );

    t.check("np.linalg.outer(v, w)", linalg::outer(&v, &w));
    t.fails("np.linalg.outer(a, w)", linalg::outer(&a, &w));
    t.check("np.linalg.vecdot(a, v)", linalg::vecdot(&a, &v, ()));
    t.check("np.linalg.vecdot(b * 1j, v[:, None] * 1j, axis=0)", {
        let i = np::complex128::new(0.0, 1.0);
        linalg::vecdot(&b * i, v.get((.., np::NewAxis)).unwrap() * i, 0)
    });
    t.check("np.linalg.cross([v[:3]] * 2, w)", {
        linalg::cross(np::tile(v.get(..3).unwrap(), (2, 1)).unwrap(), &w, ())
    });
    t.check("np.linalg.cross(d[:3], w[:, None], axis=0)", {
        linalg::cross(d.get(..3).unwrap(), w.get((.., np::NewAxis)).unwrap(), 0)
    });
    t.fails(
        "np.linalg.cross([1, 2], [3, 4])",
        linalg::cross([1, 2], [3, 4], ()),
    );

    let s = t.given("s = np.arange(24).reshape(2, 3, 4)");
    t.check("np.linalg.diagonal(s)", linalg::diagonal(&s, ()));
    t.check("np.linalg.diagonal(s, offset=-1)", linalg::diagonal(&s, -1));
    t.fails("np.linalg.diagonal(v)", linalg::diagonal(&v, ()));
    t.check("np.linalg.trace(s)", linalg::trace(&s, ()));
    t.check("np.linalg.trace(s, offset=1)", linalg::trace(&s, 1));
    t.check("np.linalg.trace(s, dtype='f4')", {
        linalg::trace(&s, np::Trace::new().dtype(np::float32))
    });
    t.fails("np.linalg.trace(s, axis1=1)", {
        linalg::trace(&s, np::Trace::new().axis1(1))
    });
    t.check("np.linalg.matmul(a, b)", linalg::matmul(&a, &b));
    t.check(
        "np.linalg.matrix_transpose(s)",
        linalg::matrix_transpose(&s),
    );
    t.check(
        "np.linalg.tensordot(a, b, axes=1)",
        linalg::tensordot(&a, &b, 1),
    );
}
