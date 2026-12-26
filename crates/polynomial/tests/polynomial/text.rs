//! Series as text, against `tools/golden/gen_polynomial_text.py`.

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::printing::{PrintOpts, printoptions};
use rustynumpy_core::{NdArray, Operand, Result, bail};
use rustynumpy_polynomial::chebyshev::ChebyshevBasis;
use rustynumpy_polynomial::generic::RootsPlan;
use rustynumpy_polynomial::num::Num;
use rustynumpy_polynomial::polynomial::PolynomialBasis;
use rustynumpy_polynomial::series::{Basis, PrintStyle, Series, set_default_printstyle};
use rustynumpy_polynomial::text::default_printstyle;
use rustynumpy_testkit::{Case, Outcome, Value, golden, run_golden, unknown};

use crate::common::{class_name, series_of};

/// A basis that has a name and a domain, which is all that texts need, but no arithmetic.
macro_rules! names_only {
    ($($name:ident: $class:literal, $module:literal, $letter:literal, $domain:expr;)*) => {$(
        #[derive(Clone, Copy, Debug)]
        enum $name {}

        impl Basis for $name {
            const CLASS_NAME: &'static str = $class;
            const MODULE: &'static str = $module;
            const BASIS_NAME: Option<&'static str> = Some($letter);
            const DOMAIN: [f64; 2] = $domain;
            const ROOTS: RootsPlan = RootsPlan { reversed: true, real: true };

            fn line(_: &Operand, _: &Operand) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
            fn mul(_: impl IntoArray, _: impl IntoArray) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
            fn eval<K: Basis>(_: &Num<K>, _: &[Num<K>]) -> Result<Num<K>> {
                bail!(NotImplemented, "no text")
            }
            fn mulx_series(_: &NdArray) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
            fn der_step(_: &NdArray) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
            fn int_step(_: &NdArray) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
            fn vander_fill(_: &NdArray, _: &NdArray, _: usize) -> Result<()> {
                bail!(NotImplemented, "no text")
            }
            fn companion_matrix(_: &NdArray, _: usize) -> Result<NdArray> {
                bail!(NotImplemented, "no text")
            }
        }
    )*};
}
names_only! {
    LegendreNames: "Legendre", "legendre", "P", [-1.0, 1.0];
    LaguerreNames: "Laguerre", "laguerre", "L", [0.0, 1.0];
    HermiteNames: "Hermite", "hermite", "H", [-1.0, 1.0];
    HermiteENames: "HermiteE", "hermite_e", "He", [-1.0, 1.0];
}

fn print_options(case: &Case) -> Result<PrintOpts> {
    let mut opts = PrintOpts::default();
    for name in case.kwarg_names() {
        let arg = case.kwarg(name);
        match name {
            "precision" => opts.precision = Some(arg.isize()),
            "linewidth" => opts.linewidth = Some(arg.isize()),
            "threshold" => opts.threshold = Some(arg.isize() as f64),
            "edgeitems" => opts.edgeitems = Some(arg.isize()),
            "suppress" => opts.suppress = Some(arg.bool()),
            "floatmode" => opts.floatmode = Some(arg.str().parse()?),
            "sign" => opts.sign = Some(arg.str().parse()?),
            "legacy" => opts.legacy = Some(arg.str().parse()?),
            "nanstr" => opts.nanstr = Some(arg.str()),
            "infstr" => opts.infstr = Some(arg.str()),
            other => panic!("unknown option {other}"),
        }
    }
    Ok(opts)
}

fn text_of<B: Basis>(case: &Case) -> Result<Outcome> {
    if case.op() == "default" {
        let p: Series<B> = series_of(case.arg(1));
        set_default_printstyle(case.arg(0).str().parse()?);
        return Ok(Value::Tuple(vec![
            p.str()?.into(),
            p.format("")?.into(),
            format!("{p}").into(),
        ])
        .into());
    }
    let p: Series<B> = series_of(case.arg(0));
    let text = printoptions(&print_options(case)?, |_| match case.op() {
        "format" => {
            let spec = case.arg(1).str();
            match spec.parse::<PrintStyle>() {
                Ok(style) if !case.kwarg_names().is_empty() => p.to_text(style).map(Some),
                _ => p.format(&spec).map(Some),
            }
        }
        "repr" => p.repr().map(Some),
        "latex" => p.repr_latex().map(Some),
        _ => Ok(None),
    })??;
    text.map_or_else(|| unknown(case.op()), |text| Ok(text.into()))
}

fn text(case: &Case) -> Result<Outcome> {
    let p = case.arg(if case.op() == "default" { 1 } else { 0 });
    match &*class_name(&p).expect("a series") {
        "Polynomial" => text_of::<PolynomialBasis>(case),
        "Chebyshev" => text_of::<ChebyshevBasis>(case),
        "Legendre" => text_of::<LegendreNames>(case),
        "Laguerre" => text_of::<LaguerreNames>(case),
        "Hermite" => text_of::<HermiteNames>(case),
        "HermiteE" => text_of::<HermiteENames>(case),
        other => panic!("unknown class {other}"),
    }
}

/// `str` in both styles, `repr` and LaTeX, under many print options. This is the only test that
/// may depend on the default style, which it changes.
#[test]
fn texts() {
    assert_eq!(default_printstyle(), PrintStyle::Unicode);
    run_golden!("polynomial_text", text);
    set_default_printstyle(PrintStyle::Unicode);
}

/// Coefficients that are Python objects, with or without a sign.
#[test]
fn texts_of_objects() {
    golden!("polynomial_text_objects").run(text);
}
