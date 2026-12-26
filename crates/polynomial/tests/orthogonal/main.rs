//! Legendre, Hermite, HermiteE and Laguerre series against
//! `tools/golden/gen_polynomial_orthogonal.py`.

#[path = "../polynomial/common.rs"]
mod common;
mod properties;

use common::{number, series, series_fits, without_fma};
use rustynumpy_core::Result;
use rustynumpy_core::create::array;
use rustynumpy_polynomial::basis::Basis;
use rustynumpy_polynomial::hermite::HermiteBasis;
use rustynumpy_polynomial::hermite_e::HermiteEBasis;
use rustynumpy_polynomial::laguerre::LaguerreBasis;
use rustynumpy_polynomial::legendre::LegendreBasis;
use rustynumpy_polynomial::polynomial::PolynomialBasis;
use rustynumpy_testkit::{Case, Outcome, Tol, Value, golden, run_golden, unknown};

/// Conversions to power series multiply with BLAS, which rounds in an order that depends on the
/// CPU. All other results are exact.
fn rounding<B: Basis>(case: &Case) -> Tol {
    match case.opt_kwarg("kind") {
        Some(kind) if kind.clone().str() == "Polynomial" => common::rounding::<B>(case),
        _ => Tol::Exact,
    }
}

/// The tests that all four modules have.
macro_rules! tests {
    (
        $module:ident, $basis:ident;
        own: $to_poly:ident, $from_poly:ident, $gauss:ident, $weight:ident => $to_value:expr;
        constants: $domain:ident, $zero:ident, $one:ident, $x:ident;
        $($names:tt)*
    ) => {
        mod $module {
            use rustynumpy_polynomial::$module as m;

            use super::*;

            common::replay_functions! {
                functions in rustynumpy_polynomial::$module;
                $($names)*
            }

            /// Conversions from and to power series, weight functions and constants.
            fn own(case: &Case) -> Result<Outcome> {
                Ok(match case.op() {
                    "2poly" => m::$to_poly(case.arg(0).array_like())?.into(),
                    "poly2" => m::$from_poly(case.arg(0).array_like())?.into(),
                    "weight" => $to_value(m::$weight(number(case.arg(0)))?).into(),
                    "gauss" => {
                        let (x, w) = m::$gauss(number(case.arg(0)))?;
                        Value::Tuple(vec![x.into(), w.into()]).into()
                    }
                    "constants" => Value::Tuple(vec![
                        array(m::$domain)?.into(),
                        array(m::$zero)?.into(),
                        array(m::$one)?.into(),
                        array(m::$x)?.into(),
                    ])
                    .into(),
                    other => return unknown(other),
                })
            }

            /// All types, options, special values, shapes and errors.
            #[test]
            fn all_functions() {
                without_fma(concat!(stringify!($module), "::all_functions"), || {
                    run_golden!(concat!(stringify!($module), "_functions"), functions);
                });
            }

            #[test]
            fn random_arguments() {
                without_fma(concat!(stringify!($module), "::random_arguments"), || {
                    run_golden!(concat!(stringify!($module), "_random"), functions);
                });
            }

            /// Least squares and eigenvalues, within the bounds that `polynomial_cases.py` derives.
            #[test]
            fn fits_and_roots() {
                run_golden!(concat!(stringify!($module), "_fits"), functions);
            }

            #[test]
            fn own_functions() {
                without_fma(concat!(stringify!($module), "::own_functions"), || {
                    run_golden!(concat!(stringify!($module), "_own"), own);
                });
            }

            /// The eigenvalues are equal to those of LAPACK without fused operations.
            #[test]
            fn gauss_quadrature() {
                without_fma(concat!(stringify!($module), "::gauss_quadrature"), || {
                    run_golden!(concat!(stringify!($module), "_gauss"), own);
                });
            }

            /// The class: constructors, methods, operators, composition and conversion.
            #[test]
            fn series_class() {
                without_fma(concat!(stringify!($module), "::series_class"), || {
                    golden!(concat!(stringify!($module), "_series"))
                        .tolerance(rounding::<$basis>)
                        .run(series::<$basis, PolynomialBasis>);
                });
            }

            #[test]
            fn series_fits_and_roots() {
                run_golden!(concat!(stringify!($module), "_series_fits"), series_fits::<$basis>);
            }

            #[test]
            fn zz() {
                without_fma(concat!(stringify!($module), "::zz"), || {
                    let run = |case: &Case| match case.op() {
                        "2poly" | "poly2" | "weight" | "gauss" => own(case),
                        _ => functions(case),
                    };
                    let g = golden!(concat!("zz_", stringify!($module)));
                    if std::env::var_os("ZZ_LAYOUT").is_some() { g.layout().run(run) } else { g.run(run) }
                });
            }

            /// Coefficients and points that are Python objects.
            #[test]
            fn objects() {
                golden!(concat!(stringify!($module), "_objects")).run(|case| match case.op() {
                    op if op.starts_with("p.") || !op.starts_with(char::is_alphabetic) => {
                        series::<$basis, PolynomialBasis>(case)
                    }
                    "divmod" | "convert" => series::<$basis, PolynomialBasis>(case),
                    _ => functions(case),
                });
                run_golden!(concat!(stringify!($module), "_own_objects"), own);
            }
        }
    };
}

tests! {
    legendre, LegendreBasis;
    own: leg2poly, poly2leg, leggauss, legweight => common::value;
    constants: LEGDOMAIN, LEGZERO, LEGONE, LEGX;
    arithmetic: legline, legfromroots, legadd, legsub, legmulx, legmul, legdiv, legpow,
        legpow_with, legtrim, legtrim_with;
    values: legval, legval_with, legval2d, legval3d, legvalnd, leggrid2d, leggrid3d;
    calculus: legder, legder_with, legint, legint_with;
    fits: legvander, legvander2d, legvander3d, legfit, legfit_with, legcompanion, legroots;
}

tests! {
    hermite, HermiteBasis;
    own: herm2poly, poly2herm, hermgauss, hermweight => Value::from;
    constants: HERMDOMAIN, HERMZERO, HERMONE, HERMX;
    arithmetic: hermline, hermfromroots, hermadd, hermsub, hermmulx, hermmul, hermdiv, hermpow,
        hermpow_with, hermtrim, hermtrim_with;
    values: hermval, hermval_with, hermval2d, hermval3d, hermvalnd, hermgrid2d, hermgrid3d;
    calculus: hermder, hermder_with, hermint, hermint_with;
    fits: hermvander, hermvander2d, hermvander3d, hermfit, hermfit_with, hermcompanion, hermroots;
}

tests! {
    hermite_e, HermiteEBasis;
    own: herme2poly, poly2herme, hermegauss, hermeweight => Value::from;
    constants: HERMEDOMAIN, HERMEZERO, HERMEONE, HERMEX;
    arithmetic: hermeline, hermefromroots, hermeadd, hermesub, hermemulx, hermemul, hermediv,
        hermepow, hermepow_with, hermetrim, hermetrim_with;
    values: hermeval, hermeval_with, hermeval2d, hermeval3d, hermevalnd, hermegrid2d, hermegrid3d;
    calculus: hermeder, hermeder_with, hermeint, hermeint_with;
    fits: hermevander, hermevander2d, hermevander3d, hermefit, hermefit_with, hermecompanion,
        hermeroots;
}

tests! {
    laguerre, LaguerreBasis;
    own: lag2poly, poly2lag, laggauss, lagweight => Value::from;
    constants: LAGDOMAIN, LAGZERO, LAGONE, LAGX;
    arithmetic: lagline, lagfromroots, lagadd, lagsub, lagmulx, lagmul, lagdiv, lagpow,
        lagpow_with, lagtrim, lagtrim_with;
    values: lagval, lagval_with, lagval2d, lagval3d, lagvalnd, laggrid2d, laggrid3d;
    calculus: lagder, lagder_with, lagint, lagint_with;
    fits: lagvander, lagvander2d, lagvander3d, lagfit, lagfit_with, lagcompanion, lagroots;
}

#[test]
fn zz_conv() {
    conversions_of("zz_conv", "zz_conv");
}

/// Every class converted to every other.
#[test]
fn conversions() {
    conversions_of("conversions", "orthogonal_conversions");
}

fn conversions_of(test: &str, topic: &str) {
    /// `$run::<B, K>(case)` for the classes with the names `one` and `two`.
    macro_rules! dispatch {
        ($run:ident, $case:expr, $one:expr, $two:expr; $($basis:ident)*) => {
            dispatch!(@one $run, $case, $one, $two; [$($basis)*] $($basis)*)
        };
        (@one $run:ident, $case:expr, $one:expr, $two:expr; $all:tt $($basis:ident)*) => {
            match $one {
                $(name if name == $basis::CLASS_NAME => {
                    dispatch!(@two $run, $case, $two; $basis $all)
                })*
                other => unknown(other),
            }
        };
        (@two $run:ident, $case:expr, $two:expr; $one:ident [$($basis:ident)*]) => {
            match $two {
                $(name if name == $basis::CLASS_NAME => $run::<$one, $basis>($case),)*
                other => unknown(other),
            }
        };
    }
    without_fma(test, || {
        golden!(topic).tolerance(rounding::<LegendreBasis>).run(|case| {
            let (one, two) = (case.arg(0).items()[0].clone().str(), case.kwarg("kind").str());
            dispatch!(series, case, &one[..], &two[..];
                PolynomialBasis LegendreBasis HermiteBasis HermiteEBasis LaguerreBasis)
        });
    });
}
