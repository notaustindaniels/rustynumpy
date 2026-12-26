//! Golden cases as calls of the port.

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::{Axis, NdArray, Operand, Result};
use rustynumpy_linalg::gufuncs;
use rustynumpy_linalg::norms::*;
use rustynumpy_linalg::spectral::*;
use rustynumpy_math::fpe::FpFlags;
use rustynumpy_testkit::{Arg, Case, Value, unknown};

use crate::check::{self, Dense, Sensitivity};

fn ord(arg: Arg) -> NormOrd {
    match arg.value() {
        Value::None => NormOrd::None,
        Value::Str(_) => arg.str()[..].into(),
        _ => arg.operand().into(),
    }
}

/// The matrices of an argument that is a stack of them.
fn input(a: &NdArray) -> Vec<Dense> {
    if a.ndim() < 2 { Vec::new() } else { check::matrices(a) }
}

fn is_real(a: &NdArray) -> bool {
    a.dtype().kind() != 'c'
}

fn sensitivity(case: &Case) -> Option<Sensitivity> {
    let condition = case.opt_kwarg("cond").map(|x| Sensitivity::Condition(x.f64()));
    condition.or_else(|| case.opt_kwarg("spread").map(|x| Sensitivity::Spread(x.f64())))
}

fn triangle(uplo: Arg) -> Result<EighOpts> {
    Ok(EighOpts { uplo: uplo.str().parse()?, ..Default::default() })
}

pub fn call(case: &Case) -> Result<Value> {
    let a = || case.arg(0).array();
    let axis = || case.opt_arg(2).or_else(|| case.opt_kwarg("axis")).map_or(Axis::None, Arg::axis);
    let keepdims = || case.kwarg_or("keepdims", false, Arg::bool);
    let flag = |name, default| case.kwarg_or(name, default, Arg::bool);
    let given_ord = || case.opt_arg(1).or_else(|| case.opt_kwarg("ord"));
    let plain = case.num_args() == 1 && case.kwarg_names().iter().all(|name| name.ends_with('_'));
    let atol = || case.kwarg_or("atol_", 0.0, Arg::f64);
    let expected = case.expected_arrays();
    let sensitivity = sensitivity(case);
    Ok(match case.op() {
        "eig" => {
            let a = a();
            let EigResult { eigenvalues: w, eigenvectors: v } = eig(&a)?;
            check::general(&input(&a), is_real(&a), &[&w, &v], &expected, sensitivity, false);
            Value::named("EigResult", [("eigenvalues", w), ("eigenvectors", v)])
        }
        "eigvals" => {
            let a = a();
            let w = eigvals(&a)?;
            check::general(&input(&a), is_real(&a), &[&w], &expected, sensitivity, false);
            w.into()
        }
        name @ ("eigh" | "eigvalsh") => {
            let a = a();
            let opts = case.opt_kwarg("UPLO").map(triangle).transpose()?;
            let upper = opts.as_ref().is_some_and(|opts| opts.uplo == Triangle::Upper);
            let hermitian =
                |a: &NdArray| -> Vec<_> { input(a).iter().map(|a| a.hermitian(upper)).collect() };
            if name == "eigh" {
                let r = opts.map_or_else(|| eigh(&a), |opts| eigh_with(&a, &opts))?;
                let EighResult { eigenvalues: w, eigenvectors: v } = r;
                check::hermitian(&hermitian(&a), &[&w, &v], &expected, false);
                Value::named("EighResult", [("eigenvalues", w), ("eigenvectors", v)])
            } else {
                let w = opts.map_or_else(|| eigvalsh(&a), |opts| eigvalsh_with(&a, &opts))?;
                check::hermitian(&hermitian(&a), &[&w], &expected, false);
                w.into()
            }
        }
        "svd" => {
            let a = a();
            let opts = SvdOpts {
                full_matrices: flag("full_matrices", true),
                compute_uv: flag("compute_uv", true),
                hermitian: flag("hermitian", false),
                ..Default::default()
            };
            let r = if plain { SvdOutput::Svd(svd(&a)?) } else { svd_with(&a, &opts)? };
            let mut matrices = input(&a);
            if opts.hermitian {
                matrices = matrices.iter().map(|a| a.hermitian(false)).collect();
            }
            match r {
                SvdOutput::Svd(SVDResult { u, s, vh }) => {
                    check::singular(&matrices, &[&u, &s, &vh], &expected, false);
                    Value::named("SVDResult", [("U", u), ("S", s), ("Vh", vh)])
                }
                SvdOutput::Values(s) => {
                    check::singular(&matrices, &[&s], &expected, false);
                    s.into()
                }
            }
        }
        "svdvals" => {
            let a = a();
            let s = svdvals(&a)?;
            check::singular(&input(&a), &[&s], &expected, false);
            s.into()
        }
        "lstsq" => {
            let (a, b) = (a(), case.arg(1).array());
            let (x, residuals, rank, s) = match case.opt_kwarg("rcond") {
                None => lstsq(&a, &b)?,
                Some(rcond) => {
                    let opts = LstsqOpts { rcond: rcond.opt(Arg::operand), ..Default::default() };
                    lstsq_with(&a, &b, &opts)?
                }
            };
            if let [wanted_x, wanted_residuals, _, wanted_s] = &expected[..] {
                check::close("solution", &x, wanted_x, atol(), 0.0);
                // The residuals do not depend on the condition of the matrix.
                let size = check::norm_of(&b);
                let eps = check::precision(&residuals);
                let bound = (100.0 * a.size() as f64 * f64::EPSILON + eps) * size * size;
                check::close("residuals", &residuals, wanted_residuals, bound, 0.0);
                check::singular(&input(&a), &[&s], std::slice::from_ref(wanted_s), false);
            }
            (x, residuals, rank, s).into()
        }
        "pinv" => {
            let a = a();
            let opts = PinvOpts {
                rcond: case.opt_kwarg("rcond").and_then(|x| x.opt(Arg::operand)),
                hermitian: flag("hermitian", false),
                rtol: case.opt_kwarg("rtol").map(|x| match x.opt(Arg::operand) {
                    None => PinvRtol::Default,
                    Some(value) => PinvRtol::Value(value),
                }),
                ..Default::default()
            };
            if plain { pinv(&a)? } else { pinv_with(&a, &opts)? }.into()
        }
        "norm" => {
            if plain {
                return Ok(norm(&a())?.into());
            }
            let ord = given_ord().map_or(NormOrd::None, ord);
            let opts = NormOpts { ord, axis: axis(), keepdims: keepdims(), ..Default::default() };
            norm_with(&a(), &opts)?.into()
        }
        "matrix_norm" => {
            let mut opts = MatrixNormOpts { keepdims: keepdims(), ..Default::default() };
            if let Some(given) = given_ord() {
                opts.ord = ord(given);
            }
            if plain { matrix_norm(&a())? } else { matrix_norm_with(&a(), &opts)? }.into()
        }
        "vector_norm" => {
            let mut opts =
                VectorNormOpts { axis: axis(), keepdims: keepdims(), ..Default::default() };
            if let Some(given) = given_ord() {
                opts.ord = ord(given);
            }
            if plain { vector_norm(&a())? } else { vector_norm_with(&a(), &opts)? }.into()
        }
        "cond" => {
            let r = match case.opt_arg(1).or_else(|| case.opt_kwarg("p")) {
                None => cond(&a())?,
                Some(p) => cond_with(&a(), &CondOpts { p: ord(p), ..Default::default() })?,
            };
            if let [expected] = &expected[..] {
                check::huge(&r, expected);
            }
            r.into()
        }
        "matrix_rank" => {
            let opts = MatrixRankOpts {
                tol: case.opt_kwarg("tol").map(Arg::operand),
                hermitian: flag("hermitian", false),
                rtol: case.opt_kwarg("rtol").map(Arg::operand),
                ..Default::default()
            };
            if plain { matrix_rank(&a())? } else { matrix_rank_with(&a(), &opts)? }.into()
        }
        other => return unknown(other),
    })
}

/// Calls of the gufuncs. The first argument is the name.
pub fn gufunc(case: &Case) -> Result<Value> {
    let name = case.arg(0).str();
    let ufunc: &UFunc = gufuncs::all().find(|f| f.name() == name).expect("a ufunc of this name");
    if case.op() == "describe" {
        return Ok(Value::Tuple(vec![
            ufunc.name().into(),
            (ufunc.nin() as i64).into(),
            (ufunc.nout() as i64).into(),
            ufunc.signature().unwrap().to_string().into(),
            Value::from(ufunc.types()),
            format!("{ufunc:?}").into(),
            Value::None,
        ]));
    }
    let inputs: Vec<Operand> = case.args().into_iter().skip(1).map(Arg::operand).collect();
    let outs = |out: Arg| match out.value() {
        Value::Tuple(_) => out.items().into_iter().map(Arg::opt_array).collect(),
        _ => [Some(out.array())].into_iter().collect(),
    };
    let mut opts = UFuncOpts {
        out: case.opt_kwarg("out").map(outs).unwrap_or_default(),
        casting: case.kwarg_or("casting", UFuncOpts::default().casting, Arg::casting),
        order: case.kwarg_or("order", UFuncOpts::default().order, Arg::order),
        axes: case.opt_kwarg("axes").map(|axes| axes.items().into_iter().map(Arg::axis).collect()),
        keepdims: case.opt_kwarg("keepdims").map(Arg::bool),
        ..Default::default()
    };
    if let Some(signature) = case.opt_kwarg("signature") {
        opts.signature = ufunc.signature_from_str(&signature.str())?;
    }
    // Before the call, which may overwrite it.
    let given = case.arg(1).array().copy().unwrap();
    let b = case.opt_arg(2).map(|b| b.array().copy().unwrap());
    let call = || ufunc.call_with(&inputs, &opts);
    let mut outputs = match case.op() {
        "raising" => {
            let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Ignore);
            errstate::with(state.with_mode(FpFlags::INVALID, ErrMode::Raise), call)?
        }
        "without_noise" => errstate::ignoring(errstate::ALL.difference(FpFlags::INVALID), call)?,
        "gufunc" => call()?,
        other => return unknown(other),
    };
    let expected = case.expected_arrays();
    let a = if given.ndim() < 2 || case.has_kwarg("axes") {
        Vec::new()
    } else {
        check::matrices(&given)
    };
    if case.has_kwarg("axes") {
        // Only values are recorded with `axes`, which the matrices determine well.
        for (r, e) in outputs.iter().zip(&expected) {
            if name == "eigvals" {
                let axis = match opts.axes.as_ref().and_then(|axes| axes.get(1)) {
                    Some(Axis::One(axis)) => *axis,
                    _ => -1,
                };
                check::eigenvalues(r, e, axis, 1e-13);
            } else {
                check::close("values", r, e, 1e-13, 1e-14);
            }
        }
    } else {
        let results: Vec<&NdArray> = outputs.iter().collect();
        // The inputs choose the loop, unless there is a signature. An output with double
        // precision does not make it more exact.
        let part = given.dtype().itemsize() / if given.dtype().kind() == 'c' { 2 } else { 1 };
        let single = outputs.iter().any(|r| check::precision(r) > 1e-10)
            || part <= 2
            || match case.opt_kwarg("signature") {
                Some(signature) => signature.str().contains(['f', 'F']),
                None => part == 4 && matches!(given.dtype().kind(), 'f' | 'c'),
            };
        match &name[..] {
            "eigh_lo" | "eigvalsh_lo" | "eigh_up" | "eigvalsh_up" => {
                let a: Vec<_> = a.iter().map(|a| a.hermitian(name.ends_with("up"))).collect();
                check::hermitian(&a, &results, &expected, single);
            }
            "eig" | "eigvals" => {
                // All of these matrices are symmetric or have separate eigenvalues.
                let sensitivity = Some(Sensitivity::Condition(10.0));
                check::general(&a, is_real(&given), &results, &expected, sensitivity, single);
            }
            "lstsq" => {
                if let ([x, residuals, _, s], [wanted_x, wanted_residuals, _, wanted_s]) =
                    (&results[..], &expected[..])
                {
                    let eps = if single { 1e-5 } else { 1e-13 };
                    check::close("solution", x, wanted_x, eps, eps);
                    let size = check::norm_of(&b.unwrap());
                    let bound = eps * size * size;
                    check::close("residuals", residuals, wanted_residuals, bound, 0.0);
                    check::singular(&a, &[s], std::slice::from_ref(wanted_s), single);
                }
            }
            _ => check::singular(&a, &results, &expected, single),
        }
    }
    Ok(match outputs.len() {
        1 => outputs.remove(0).into(),
        _ => Value::Tuple(outputs.into_iter().map(Value::from).collect()),
    })
}
