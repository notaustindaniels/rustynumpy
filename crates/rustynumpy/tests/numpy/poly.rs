//! The old functions for polynomials: `np.poly1d` and others.

use np::polynomial::FitStatus;
use np::{Polyfit, Polyint};
use rustynumpy as np;

#[test]
fn arithmetic() {
    let t = test!(arithmetic);
    let a = t.given("a = rng.normal(size=6)");
    let b = t.given("b = np.array([0, 3, 1, 2], 'i2')");
    t.check("np.polyadd(a, b)", np::polyadd(&a, &b));
    t.check("np.polyadd(b, b)", np::polyadd(&b, &b));
    t.check("np.polyadd(b, 1)", np::polyadd(&b, 1));
    t.check("np.polysub(b, a)", np::polysub(&b, &a));
    t.check("np.polysub(b, [2])", np::polysub(&b, [2]));
    t.check("np.polymul(a, b)", np::polymul(&a, &b));
    t.check("np.polymul([0, 0], b)", np::polymul([0, 0], &b));
    t.fails("np.polymul([[1, 2]], b)", np::polymul([[1, 2]], &b));
    t.check("np.polydiv(a, b[1:])", np::polydiv(&a, b.get(1..).unwrap()));
    t.check("np.polydiv(b, a)", np::polydiv(&b, &a));
    t.check(
        "np.polydiv([1, 4, 3], [1, 1])",
        np::polydiv([1, 4, 3], [1, 1]),
    );
    t.check("np.polydiv([1, 4, 3], 2)", np::polydiv([1, 4, 3], 2));
    let complex = t.given("complex = np.array([1 + 2j, 3, 4j], 'c8')");
    t.check("np.polydiv(complex, [2, 1])", np::polydiv(&complex, [2, 1]));
    t.check(
        "np.polymul(complex, complex)",
        np::polymul(&complex, &complex),
    );
}

#[test]
fn values() {
    let t = test!(values);
    let p = t.given("p = rng.normal(size=5)");
    let x = t.given("x = rng.normal(size=(2, 3))");
    t.check("np.polyval(p, x)", np::polyval(&p, &x));
    t.check("np.polyval(p, 2)", np::polyval(&p, 2));
    t.check(
        "np.polyval([1, 2, 3], [4, 5])",
        np::polyval([1, 2, 3], [4, 5]),
    );
    t.check("np.polyval([1, 2, 3], 4)", np::polyval([1, 2, 3], 4));
    t.check("np.polyval([], [4, 5])", np::polyval([0.0; 0], [4, 5]));
    t.check(
        "np.polyval(np.array([1, 2], 'f4'), np.array([1, 2], 'i1'))",
        np::polyval([1f32, 2.0], [1i8, 2]),
    );
}

#[test]
fn derivatives_and_integrals() {
    let t = test!(derivatives_and_integrals);
    let p = t.given("p = rng.normal(size=5)");
    t.check("np.polyder(p)", np::polyder(&p, ()));
    t.check("np.polyder(p, 0)", np::polyder(&p, 0));
    t.check("np.polyder(p, 3)", np::polyder(&p, 3));
    t.check("np.polyder(p, 7)", np::polyder(&p, 7));
    t.check("np.polyder([1, 2, 3])", np::polyder([1, 2, 3], ()));
    t.fails("np.polyder(p, -1)", np::polyder(&p, -1));
    t.check("np.polyint(p)", np::polyint(&p, ()));
    t.check("np.polyint(p, 0)", np::polyint(&p, 0));
    t.check("np.polyint(p, 3)", np::polyint(&p, 3));
    t.check(
        "np.polyint([1, 2, 3], k=4)",
        np::polyint([1, 2, 3], Polyint::new().k(4)),
    );
    t.check(
        "np.polyint(p, 3, k=2)",
        np::polyint(&p, Polyint::new().m(3).k(2)),
    );
    t.check(
        "np.polyint(p, 2, k=[1, 2, 3])",
        np::polyint(&p, Polyint::new().m(2).k([1, 2, 3])),
    );
    t.fails(
        "np.polyint(p, 3, k=[1, 2])",
        np::polyint(&p, Polyint::new().m(3).k([1, 2])),
    );
    t.fails("np.polyint(p, -1)", np::polyint(&p, -1));
}

#[test]
fn polynomials() -> np::Result<()> {
    let t = test!(polynomials);
    let c = t.given("c = rng.normal(size=4)");
    let p = np::poly1d(&c)?;
    let q = np::poly1d([0, 0, 2, 0, 3])?;
    t.check("np.poly1d([0, 0, 2, 0, 3]).coeffs", q.coeffs());
    t.check("np.poly1d([0, 0]).coeffs", np::poly1d([0, 0])?.coeffs());
    t.check("np.poly1d(5).order", np::poly1d(5)?.order());
    t.fails("np.poly1d([[1, 2]])", np::poly1d([[1, 2]]));
    t.check(
        "(np.poly1d(c) + np.poly1d([0, 0, 2, 0, 3])).c",
        (&p + &q).coeffs(),
    );
    t.check("(np.poly1d(c) - [1, 2]).c", (&p - [1, 2]).coeffs());
    t.check("(1 - np.poly1d([0, 0, 2, 0, 3])).c", (1 - &q).coeffs());
    t.check(
        "(np.poly1d(c) * np.poly1d([0, 0, 2, 0, 3])).c",
        (&p * &q).coeffs(),
    );
    t.check("(2.5 * np.poly1d(c)).c", (2.5 * &p).coeffs());
    let small = np::poly1d([1i8, 2])?;
    t.check(
        "(np.poly1d(np.array([1, 2], 'i1')) * 3).c",
        (small * 3).coeffs(),
    );
    t.check("(np.poly1d([0, 0, 2, 0, 3]) / 2).c", (&q / 2).coeffs());
    let (quotient, rest) = &p / &q;
    t.check(
        "[p.c for p in np.poly1d(c) / np.poly1d([2, 0, 3])]",
        [quotient.coeffs(), rest.coeffs()],
    );
    t.check("(np.poly1d([2, 0, 3]) ** 3).c", q.pow(3).coeffs());
    t.check("(np.poly1d([2, 0, 3]) ** 0).c", q.pow(0).coeffs());
    t.check("(-np.poly1d(c)).c", (-&p).coeffs());
    t.check("np.poly1d(c)([1, 2])", p.eval([1, 2]));
    t.check("np.poly1d(c)(np.poly1d([2, 0, 3])).c", p.eval(&q)?.coeffs());
    t.check_close("np.poly1d(c).roots", p.roots());
    t.check("np.poly1d(c).deriv().c", p.deriv(())?.coeffs());
    let integral = p.integ(Polyint::new().m(2).k([3, 4]))?;
    t.check("np.poly1d(c).integ(2, k=[3, 4]).c", integral.coeffs());
    t.check(
        "[np.poly1d([2, 0, 3])[i] for i in [-1, 0, 2, 5]]",
        [q.get(-1), q.get(0), q.get(2), q.get(5)],
    );
    let mut r = q.clone();
    r.set(0, 7)?;
    r.set(4, 1)?;
    assert_eq!(r.coeffs(), [1, 0, 2, 0, 7]);
    assert_eq!(q.coeffs(), [2, 0, 3]);
    assert!(r.set(-1, 1).is_err());
    r += 1;
    r -= &q;
    r *= 2;
    r /= 2;
    assert_eq!(r, np::poly1d([1, 0, 0, 0, 5])?);
    Ok(())
}

#[test]
fn texts() -> np::Result<()> {
    let t = test!(texts);
    let text = |p: np::Result<np::Poly1d>| p.map(|p| p.to_string());
    t.check("str(np.poly1d([1, 2, 3]))", text(np::poly1d([1, 2, 3])));
    t.check(
        "str(np.poly1d([-1, 0, -2.5, 0]))",
        text(np::poly1d([-1.0, 0.0, -2.5, 0.0])),
    );
    t.check("str(np.poly1d([0]))", text(np::poly1d([0])));
    t.check("str(np.poly1d([5]))", text(np::poly1d([5])));
    t.check(
        "str(np.poly1d([1e-7, 12345678]))",
        text(np::poly1d([1e-7, 12345678.0])),
    );
    t.check(
        "str(np.poly1d(np.arange(1, 31) / 7))",
        text(np::poly1d(np::arange((1, 31))? / 7)),
    );
    let complex = t.given("complex = np.array([1 + 2j, 3, -4j, 1 - 1j])");
    t.check("str(np.poly1d(complex))", text(np::poly1d(&complex)));
    let named = np::poly1d([1, 2, 3])?.with_variable("lambda");
    t.check(
        "str(np.poly1d([1, 2, 3], variable='lambda'))",
        named.to_string(),
    );
    t.check(
        "repr(np.poly1d([1, 2.5]))",
        format!("{:?}", np::poly1d([1.0, 2.5])?),
    );
    Ok(())
}

#[test]
fn from_roots() {
    let t = test!(from_roots);
    let zeros = t.given("zeros = rng.normal(size=6)");
    let matrix = t.given("matrix = rng.normal(size=(4, 4))");
    t.check("np.poly(zeros)", np::poly(&zeros));
    t.check("np.poly([1, 2, 3])", np::poly([1, 2, 3]));
    t.check("np.poly([])", np::poly([0.0; 0]));
    t.check(
        "np.poly(zeros.astype('f4'))",
        np::poly(zeros.astype("f4").unwrap()),
    );
    t.check(
        "np.poly(zeros.astype('f2'))",
        np::poly(zeros.astype("f2").unwrap()),
    );
    let complex = t.given("complex = np.array([1j, -1j, 2])");
    t.check("np.poly(complex)", np::poly(&complex));
    t.check("np.poly(complex[1:])", np::poly(complex.get(1..).unwrap()));
    t.check(
        "np.poly(complex.astype('c8'))",
        np::poly(complex.astype("c8").unwrap()),
    );
    t.check_close("np.poly(matrix)", np::poly(&matrix));
    t.fails("np.poly(matrix[:2])", np::poly(matrix.get(..2).unwrap()));
    t.fails(
        "np.poly(np.zeros((0, 0)))",
        np::poly(np::zeros((0, 0), ()).unwrap()),
    );
}

#[test]
fn roots() {
    let t = test!(roots);
    let p = t.given("p = rng.normal(size=6)");
    t.check_close("np.roots(p)", np::roots(&p));
    t.check_close("np.roots([1, -3, 2])", np::roots([1, -3, 2]));
    t.check_close(
        "np.roots([0, 0, 2, 3, 4, 0, 0])",
        np::roots([0, 0, 2, 3, 4, 0, 0]),
    );
    t.check("np.roots([0, 0])", np::roots([0, 0]));
    t.check("np.roots([])", np::roots([0.0; 0]));
    t.check("np.roots([3, 0])", np::roots([3, 0]));
    t.check_close(
        "np.roots(p.astype('f4'))",
        np::roots(p.astype("f4").unwrap()),
    );
    let complex = t.given("complex = np.array([1 + 2j, 3, 4j])");
    t.check_close("np.roots(complex)", np::roots(&complex));
    t.fails("np.roots([[1, 2]])", np::roots([[1, 2]]));
}

#[test]
fn fits() {
    let t = test!(fits);
    let x = t.given("x = np.linspace(-1, 2, 12)");
    let y = t.given("y = np.exp(x)");
    let columns = t.given("columns = rng.normal(size=(12, 3))");
    let w = t.given("w = rng.uniform(1, 2, size=12)");
    let weighted = || Polyfit::new().w(&w);
    t.check_close("np.polyfit(x, y, 3)", np::polyfit(&x, &y, 3, ()));
    t.check_close(
        "np.polyfit(x, columns, 2)",
        np::polyfit(&x, &columns, 2, ()),
    );
    t.check_close(
        "np.polyfit(x, y, 3, w=w)",
        np::polyfit(&x, &y, 3, weighted()),
    );
    t.check_close(
        "np.polyfit(x, columns, 2, w=w)",
        np::polyfit(&x, &columns, 2, weighted()),
    );
    t.check_close("np.polyfit(x, y, 3, 0.2)", np::polyfit(&x, &y, 3, 0.2));
    t.check_close(
        "np.polyfit(x.astype('f4'), y, 2)",
        np::polyfit(x.astype("f4").unwrap(), &y, 2, ()),
    );
    t.check_close(
        "np.polyfit(x, y * 1j, 2)",
        np::polyfit(&x, &y * np::complex128::new(0.0, 1.0), 2, ()),
    );
    t.check_close(
        "np.polyfit([1, 2, 3], [True, False, True], 1)",
        np::polyfit([1, 2, 3], [true, false, true], 1, ()),
    );
    let full = np::polyfit_full(&x, &y, 3, ()).map(|(coef, status)| {
        let FitStatus {
            residuals,
            rank,
            singular_values,
            rcond,
            ..
        } = status;
        (coef, (residuals, rank), (singular_values, rcond))
    });
    t.check_close(
        "[(c, (r, n), (s, rcond)) for c, r, n, s, rcond in [np.polyfit(x, y, 3, full=True)]][0]",
        full,
    );
    t.check_close(
        "np.polyfit(x, y, 2, cov=True)",
        np::polyfit_cov(&x, &y, 2, ()),
    );
    t.check_close(
        "np.polyfit(x, columns, 2, w=w, cov=True)",
        np::polyfit_cov(&x, &columns, 2, weighted()),
    );
    t.check_close(
        "np.polyfit(x, y, 2, cov='unscaled')",
        np::polyfit_cov_unscaled(&x, &y, 2, ()),
    );
    t.check_close(
        "np.polyfit(x, columns, 2, cov='unscaled')",
        np::polyfit_cov_unscaled(&x, &columns, 2, ()),
    );
    t.fails(
        "np.polyfit([1, 2], [1, 2], 1, cov=True)",
        np::polyfit_cov([1, 2], [1, 2], 1, ()),
    );
    t.fails("np.polyfit(x, y, -1)", np::polyfit(&x, &y, -1, ()));
    t.fails(
        "np.polyfit([[1, 2]], y, 1)",
        np::polyfit([[1, 2]], &y, 1, ()),
    );
    t.fails("np.polyfit([], y, 1)", np::polyfit([0.0; 0], &y, 1, ()));
    t.fails("np.polyfit(x, 1, 1)", np::polyfit(&x, 1, 1, ()));
    t.fails("np.polyfit(x, [1, 2], 1)", np::polyfit(&x, [1, 2], 1, ()));
    t.fails(
        "np.polyfit(x, y, 1, w=1)",
        np::polyfit(&x, &y, 1, Polyfit::new().w(1)),
    );
    t.fails(
        "np.polyfit(x, y, 1, w=[1])",
        np::polyfit(&x, &y, 1, Polyfit::new().w([1])),
    );
}
