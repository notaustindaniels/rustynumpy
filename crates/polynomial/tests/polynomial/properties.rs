//! What golden files cannot say: Rust's operators, independence of results, and the parts of
//! `generic` that NumPy keeps private.

use rustynumpy_core::create::array;
use rustynumpy_core::{Error, ErrorKind, NdArray, Operand, Result, c128};
use rustynumpy_polynomial::generic::{self, VanderFn};
use rustynumpy_polynomial::ops::BinaryOp;
use rustynumpy_polynomial::polynomial::{
    POLYDOMAIN, POLYONE, POLYX, POLYZERO, Polynomial, polyadd, polyfit, polymul, polyval,
    polyvander, polyvander2d,
};
use rustynumpy_polynomial::series::{IntegOpts, Series, SeriesOpts};

use crate::other_basis::OtherBasis;

fn poly(coef: &[f64]) -> Polynomial {
    Polynomial::new(coef.to_vec()).unwrap()
}

fn coef(p: &Polynomial) -> Vec<f64> {
    p.coef.to_vec().unwrap()
}

fn assert_error(e: &Error, kind: ErrorKind, message: &str) {
    assert_eq!((e.kind(), &*e.message()), (kind, message));
}

#[test]
fn constants() {
    assert_eq!(array(POLYDOMAIN).unwrap().to_vec::<f64>().unwrap(), [-1.0, 1.0]);
    assert_eq!(POLYZERO, [0]);
    assert_eq!(POLYONE, [1]);
    assert_eq!(POLYX, [0, 1]);
}

#[test]
fn operators_like_methods() {
    let (p, q) = (poly(&[1.0, 2.0]), poly(&[0.0, 1.0, 3.0]));
    assert_eq!(&p + &q, p.add(&q).unwrap());
    assert_eq!(&p - &q, p.sub(&q).unwrap());
    assert_eq!(&p * &q, p.mul(&q).unwrap());
    assert_eq!(&q % &p, q.mod_(&p).unwrap());
    assert_eq!(-&p, p.negative().unwrap());
    assert_eq!(coef(&(&p / 2)), [0.5, 1.0]);
    assert_eq!(coef(&(1 + &p)), [2.0, 2.0]);
    assert_eq!(coef(&(1.0 - &p)), [0.0, -2.0]);
    assert_eq!(coef(&([1, 1] * &p)), [1.0, 3.0, 2.0]);
    assert_eq!(coef(&(vec![1.0] - p.clone())), [0.0, -2.0]);
    assert_eq!(coef(&(&p + array([1, 1]).unwrap())), [2.0, 3.0]);
    assert_eq!(coef(&(&array([1, 1]).unwrap() * &p)), [1.0, 3.0, 2.0]);
    assert_eq!(coef(&(p.clone() + p.clone() - &p)), [1.0, 2.0]);
    assert_eq!(coef(&(p.clone() * 2 % q.clone())), [2.0, 4.0]);
    assert_eq!(coef(&([4.0, 0.0, 1.0] % &p)), [4.25]);
    let i = &p * c128::new(0.0, 1.0);
    assert_eq!(i.coef.to_vec::<c128>().unwrap()[1], c128::new(0.0, 2.0));
}

#[test]
#[should_panic(expected = "Domains differ")]
fn operators_panic() {
    let opts = SeriesOpts { domain: Some([0, 1].into()), ..Default::default() };
    let _ = poly(&[1.0]) + Polynomial::new_with([1], &opts).unwrap();
}

/// `None` where Python's operators return `NotImplemented`, and errors where they raise.
#[test]
fn declining_operators() {
    let p = poly(&[1.0, 2.0]);
    assert!(p.try_binary(BinaryOp::Add, [[1, 2]], false).unwrap().is_none());
    assert!(p.try_binary(BinaryOp::Mul, Vec::<f64>::new(), true).unwrap().is_none());
    assert!(p.try_binary(BinaryOp::Sub, 1, true).unwrap().is_some());
    assert!(p.try_divmod([[1, 2]], false).unwrap().is_none());
    assert_eq!(p.try_divmod(0, false).unwrap_err().kind(), ErrorKind::ZeroDivision);
    let other = Series::<OtherBasis>::new([1]).unwrap();
    let e = p.try_binary(BinaryOp::Add, &other, false).unwrap_err();
    assert_error(&e, ErrorKind::Type, "Polynomial types differ");
}

#[test]
fn copies_are_independent() -> Result<()> {
    let p = poly(&[1.0, 2.0]);
    let (shared, copy, sum) = (p.clone(), p.copy()?, p.add(0)?);
    assert_eq!(shared, p);
    p.coef.set_i(0, 9)?;
    p.domain.set_i(0, -5)?;
    assert_eq!(coef(&shared)[0], 9.0);
    for q in [&copy, &sum] {
        assert_eq!(coef(q), [1.0, 2.0]);
        assert_eq!(q.domain.to_vec::<f64>()?, [-1.0, 1.0]);
    }
    // The array that made a series is not part of it.
    let c = array([1.0, 2.0])?;
    let q = Polynomial::new(&c)?;
    c.set_i(1, 7)?;
    assert_eq!(coef(&q), [1.0, 2.0]);
    Ok(())
}

/// `TestInit::test_set_symbol` and `test_symbol.py`
#[test]
fn symbols() -> Result<()> {
    let with = |symbol: &str| SeriesOpts { symbol: symbol.to_owned(), ..Default::default() };
    let p = Polynomial::new_with([1, 2, 3], &with("z"))?;
    assert_eq!(p.symbol(), "z");
    let same = [
        p.copy()?,
        -&p,
        p.pow(3)?,
        p.deriv()?,
        p.integ_with(&IntegOpts { m: 2.into(), ..Default::default() })?,
        p.trim()?,
        p.truncate(2)?,
        p.cutdeg(1)?,
        &p + 1,
        2 * &p,
        p.divmod(&p)?.0,
        p.convert()?,
    ];
    assert!(same.iter().all(|q| q.symbol() == "z"));
    assert_eq!(p.compose(&Polynomial::new_with([0, 1], &with("y"))?)?.symbol(), "y");
    let e = p.add(poly(&[1.0])).unwrap_err();
    assert_error(&e, ErrorKind::Value, "Polynomial symbols differ");
    let e = Polynomial::new_with([1], &with("1x")).unwrap_err();
    assert_error(&e, ErrorKind::Value, "Symbol string must be a valid Python identifier");
    Ok(())
}

#[test]
fn iteration_and_debug_text() -> Result<()> {
    let p = poly(&[1.0, 2.0]);
    let items = p.iter().map(|c| c?.item::<f64>()).collect::<Result<Vec<_>>>()?;
    assert_eq!(items, [1.0, 2.0]);
    assert_eq!((p.len(), p.degree(), p.iter().len()), (2, 1, 2));
    assert!(format!("{p:?}").starts_with("Polynomial { coef: array([1., 2.])"));
    Ok(())
}

/// `test_vander_nd_exception`, `test_div_zerodiv`, `test_pow_too_large` of `test_polyutils.py`
#[test]
fn errors_of_the_generic_functions() {
    let kind = |r: Result<NdArray>| r.unwrap_err().kind();
    let points: [Operand; 3] = [1.into(), 2.into(), 3.into()];
    let none: [VanderFn<'_>; 0] = [];
    assert_eq!(kind(generic::vander_nd(&none, &points, [90])), ErrorKind::Value);
    assert_eq!(kind(generic::vander_nd(&none, &[], [90.65])), ErrorKind::Value);
    assert_eq!(kind(generic::vander_nd(&none, &[], Vec::<f64>::new())), ErrorKind::Value);
    let vander = |x: &NdArray, deg: &Operand| polyvander(x, deg.clone());
    let both: [VanderFn<'_>; 2] = [&vander, &vander];
    let e = generic::vander_nd(&both, &points[..1], [1, 2]).unwrap_err();
    assert_eq!(e.message(), "Expected 2 dimensions of sample points, got 1");
    let e = generic::vander_nd(&both, &points[..2], [1]).unwrap_err();
    assert_eq!(e.message(), "Expected 2 dimensions of degrees, got 1");
    let v = generic::vander_nd(&both, &points[..2], [1, 2]).unwrap();
    assert_eq!(v.shape(), [1, 2, 3]);
    assert_eq!(
        v.reshape([-1]).unwrap().to_vec::<f64>().unwrap(),
        polyvander2d(1, 2, [1, 2]).unwrap().to_vec::<f64>().unwrap()
    );
    let mul = |a: &NdArray, b: &NdArray| polymul(a, b);
    let e = generic::div(mul, [1, 2, 3], [0]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ZeroDivision);
    let e = generic::pow(mul, [1, 2, 3], 5, Some(4)).unwrap_err();
    assert_error(&e, ErrorKind::Value, "Power is too large");
}

/// Vectors and matrices of coefficients, as in `test_polyval` and `test_polyfit`.
#[test]
fn everyday_use() -> Result<()> {
    let c = polyadd([1, 2], [1.0, 0.0, 1.0])?;
    assert_eq!(polyval(array([0.0, 1.0])?, &c)?.to_vec::<f64>()?, [2.0, 5.0]);
    let x = [0.0, 1.0, 2.0, 3.0];
    let fitted = polyfit(x, [1.0, 3.0, 5.0, 7.0], 1)?.to_vec::<f64>()?;
    assert!((fitted[0] - 1.0).abs() < 1e-14 && (fitted[1] - 2.0).abs() < 1e-14);
    Ok(())
}
