//! Chebyshev series, against `tools/golden/gen_chebyshev.py`.

use rustynumpy_core::create::{asarray, ones};
use rustynumpy_core::{DType, ErrorKind, NdArray, Operand, Result, bail, c128, s, umath};
use rustynumpy_polynomial::chebyshev::{
    CHEBDOMAIN, CHEBONE, CHEBX, CHEBZERO, Chebyshev, ChebyshevBasis, InterpolateOpts, cheb2poly,
    chebgauss, chebinterpolate, chebpts1, chebpts2, chebval, chebvander, chebweight,
    cseries_to_zseries, poly2cheb, zseries_der, zseries_div, zseries_int, zseries_mul,
    zseries_to_cseries,
};
use rustynumpy_polynomial::polynomial::PolynomialBasis;
use rustynumpy_testkit::{Arg, Case, Outcome, Tol, Value, golden, run_golden, unknown};

use crate::common::{self, interval, number, plain, rounding, series, series_fits};
use crate::without_fma;

common::replay_functions! {
    functions in rustynumpy_polynomial::chebyshev;
    arithmetic: chebline, chebfromroots, chebadd, chebsub, chebmulx, chebmul, chebdiv, chebpow,
        chebpow_with, chebtrim, chebtrim_with;
    values: chebval, chebval_with, chebval2d, chebval3d, chebvalnd, chebgrid2d, chebgrid3d;
    calculus: chebder, chebder_with, chebint, chebint_with;
    fits: chebvander, chebvander2d, chebvander3d, chebfit, chebfit_with, chebcompanion, chebroots;
}

/// All types, options, special values, shapes and errors.
#[test]
fn chebyshev_series() {
    without_fma("chebyshev::chebyshev_series", || {
        golden!("chebyshev_functions").tolerance(rounding::<ChebyshevBasis>).run(functions);
    });
}

#[test]
fn random_chebyshev_series() {
    without_fma("chebyshev::random_chebyshev_series", || {
        golden!("chebyshev_random").tolerance(rounding::<ChebyshevBasis>).run(functions);
    });
}

/// Least squares and eigenvalues, within the bounds that `polynomial_cases.py` derives.
#[test]
fn fits_and_roots() {
    run_golden!("chebyshev_fits", functions);
}

/// The class: constructors, methods, operators, composition and conversion.
#[test]
fn series_class() {
    without_fma("chebyshev::series_class", || {
        golden!("chebyshev_series")
            .tolerance(rounding::<ChebyshevBasis>)
            .run(series::<ChebyshevBasis, PolynomialBasis>);
    });
}

#[test]
fn series_fits_and_roots() {
    run_golden!("chebyshev_series_fits", series_fits::<ChebyshevBasis>);
}

/// Coefficients and points that are Python objects.
#[test]
fn objects() {
    golden!("chebyshev_objects").run(|case| match case.op() {
        "divmod" | "convert" => series::<ChebyshevBasis, PolynomialBasis>(case),
        op if op.starts_with("p.") || !op.starts_with(char::is_alphabetic) => {
            series::<ChebyshevBasis, PolynomialBasis>(case)
        }
        _ => functions(case),
    });
}

/// The functions that `gen_chebyshev.py` interpolates.
fn function(name: &str, x: &NdArray) -> Result<NdArray> {
    let minus = |n: i32| umath::subtract(x, n);
    let square = || umath::multiply(x, x);
    match name {
        "cubic" => umath::multiply(umath::multiply(x, minus(1)?)?, minus(2)?),
        "abs" => umath::absolute(x),
        "rational" => {
            let steep = umath::multiply(umath::multiply(25, x)?, x)?;
            umath::true_divide(1, umath::add(1, steep)?)
        }
        "single" => umath::absolute(x)?.astype(DType::F32),
        "complex" => umath::multiply(umath::add(x, c128::new(0.0, 1.0))?, x),
        "integers" => umath::multiply(4, x)?.astype(DType::I64),
        "truth" => x.gt(0),
        "columns" => {
            let columns = [x.clone(), square()?, umath::subtract(1, x)?];
            rustynumpy_core::manip::stack(&columns, 1)
        }
        "constant" => Ok(NdArray::from_elem(2.5)),
        "one" => ones(1, DType::F64),
        "short" => x.i(1..),
        "infinite" => umath::true_divide(1, umath::multiply(x, 0)?),
        "failing" => bail!(Value, "no value"),
        other => panic!("unknown function {other}"),
    }
}

/// `x ** p` by repeated multiplication
fn power(x: &NdArray, p: i64) -> Result<NdArray> {
    let first = rustynumpy_core::create::ones_like(x)?;
    (0..p).try_fold(first, |product, _| umath::multiply(product, x))
}

fn extras(case: &Case) -> Result<Outcome> {
    let array = |i: usize| case.arg(i).array_like();
    let number = |i: usize| number(case.arg(i));
    Ok(match case.op() {
        "cheb2poly" => cheb2poly(array(0))?.into(),
        "poly2cheb" => poly2cheb(array(0))?.into(),
        "cseries_to_zseries" => cseries_to_zseries(&array(0))?.into(),
        "zseries_to_cseries" => zseries_to_cseries(&array(0))?.into(),
        "zseries_mul" => zseries_mul(&array(0), &array(1))?.into(),
        "zseries_div" => zseries_div(&array(0), &array(1))?.into(),
        "zseries_der" => zseries_der(&array(0))?.into(),
        "zseries_int" => zseries_int(&array(0))?.into(),
        "chebgauss" => chebgauss(number(0))?.into(),
        "chebpts1" => chebpts1(number(0))?.into(),
        "chebpts2" => chebpts2(number(0))?.into(),
        "chebweight" => chebweight(number(0))?.into(),
        "interpolate" => {
            let name = case.arg(0).str();
            chebinterpolate(|x| function(&name, x), degree(case.arg(1)))?.into()
        }
        "interpolate_power" => {
            let p = case.arg(1).i64();
            chebinterpolate(|x| power(x, p), number(0))?.into()
        }
        "cls.interpolate" => {
            let name = case.arg(0).str();
            let (func, deg) = (|x: &NdArray| function(&name, x), degree(case.arg(1)));
            let domain = case.opt_arg(2).or_else(|| case.opt_kwarg("domain"));
            plain(&match domain {
                None => Chebyshev::interpolate(func, deg)?,
                Some(_) => {
                    let opts = InterpolateOpts { domain: interval(domain), ..Default::default() };
                    Chebyshev::interpolate_with(func, deg, &opts)?
                }
            })
        }
        other => return unknown(other),
    })
}

/// The degree of an interpolation, where a `bool` is no integer.
fn degree(arg: Arg) -> Operand {
    match arg.value() {
        Value::Bool(v) => NdArray::from_elem(v).into(),
        _ => number(arg),
    }
}

/// Conversion, quadrature, interpolation and z-series.
///
/// Interpolation and products of z-series are sums of products from BLAS, which rounds in an order
/// that depends on the CPU: the error is at most the precision times the number of terms, times
/// the sum of all magnitudes. The values of the interpolated functions are at most 24.
#[test]
fn conversion_interpolation_quadrature() {
    without_fma("chebyshev::conversion_interpolation_quadrature", || {
        golden!("chebyshev_extras")
            .tolerance(|case| match case.op() {
                "zseries_mul" | "interpolate" | "interpolate_power" | "cls.interpolate" => {
                    let expected = case.expected_arrays();
                    let single = expected
                        .first()
                        .is_some_and(|a| *a.dtype() == DType::F32 || *a.dtype() == DType::C64);
                    let eps = if single { f64::from(f32::EPSILON) } else { f64::EPSILON };
                    Tol::Close { rtol: 0.0, atol: 64.0 * eps }
                }
                _ => Tol::Exact,
            })
            .run(extras);
    });
}

fn values(a: &NdArray) -> Vec<f64> {
    a.to_vec().unwrap()
}

/// `TestConstants`, `TestPrivate`, `TestGauss` and `test_weight` of `test_chebyshev.py`, which
/// compare functions with each other.
#[test]
fn definitions() -> Result<()> {
    assert_eq!((CHEBDOMAIN, CHEBZERO, CHEBONE, CHEBX), ([-1.0, 1.0], [0], [1], [0, 1]));
    assert_eq!(values(&cseries_to_zseries(&asarray([2.0, 1.0, 1.0])?)?), [0.5, 0.5, 2.0, 0.5, 0.5]);
    assert_eq!(values(&zseries_to_cseries(&asarray([0.5, 0.5, 2.0, 0.5, 0.5])?)?), [2.0, 1.0, 1.0]);

    // The polynomials are orthogonal under the weights of the quadrature.
    let (x, w) = chebgauss(40)?;
    let v = chebvander(&x, 39)?;
    let products = rustynumpy_core::linear::products::dot(umath::multiply(v.t(), &w)?, &v)?;
    for ((i, j), p) in (0..40).flat_map(|i| (0..40).map(move |j| (i, j))).zip(values(&products)) {
        let norm = if i == 0 { 1.0 } else { 0.5 };
        let expected = if i == j { norm * std::f64::consts::PI } else { 0.0 };
        assert!((p - expected).abs() < 1e-13, "{i} {j} {p}");
    }

    // Points of the first kind are roots of T₅, those of the second kind extrema of T₄.
    let at = |points: NdArray, n: usize| chebval(points, [vec![0; n], vec![1]].concat());
    assert!(values(&at(chebpts1(5)?, 5)?).iter().all(|v| v.abs() < 1e-14));
    assert!(values(&at(chebpts2(5)?, 4)?).iter().all(|v| (v.abs() - 1.0).abs() < 1e-14));

    let e = chebinterpolate(|x| Ok(x.clone()), 10.0).unwrap_err();
    assert_eq!((e.kind(), &*e.message()), (ErrorKind::Type, "deg must be an int"));
    Ok(())
}

/// Functions that build on `z`-series do not change their arguments.
#[test]
fn arguments_stay_the_same() -> Result<()> {
    let zs = asarray([1.0, 2.0, 3.0, 2.0, 1.0])?;
    zseries_der(&zs)?;
    zseries_int(&zs)?;
    zseries_div(&zs, &zs.i(s![..; -1])?.copy()?)?;
    zseries_to_cseries(&zs)?;
    assert_eq!(values(&zs), [1.0, 2.0, 3.0, 2.0, 1.0]);
    Ok(())
}
