//! The old functions for polynomials: `np.poly1d` and others.

use np::Polyint;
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
