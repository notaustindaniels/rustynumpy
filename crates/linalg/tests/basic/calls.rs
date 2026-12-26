//! Golden cases as calls of the port.

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::{DType, NdArray, Operand, Result, c128};
use rustynumpy_linalg::basic::*;
use rustynumpy_linalg::gufuncs;
use rustynumpy_testkit::{Arg, Case, Value, unknown};

/// Elements of all matrices of a stack for which `select(row, column)` holds, converted to `c128`.
fn elements(a: &NdArray, select: impl Fn(usize, usize) -> bool) -> Vec<c128> {
    let columns = a.shape()[a.ndim() - 1];
    let rows = a.shape()[a.ndim() - 2];
    let all = a.astype(DType::C128).unwrap().to_vec::<c128>().unwrap();
    let chosen = all.into_iter().enumerate().filter(|(i, _)| {
        let i = i % (rows * columns);
        select(i / columns, i % columns)
    });
    chosen.map(|(_, x)| x).collect()
}

/// The tolerance would accept small numbers where a triangular matrix has to have zeros.
fn assert_zero(a: &NdArray, select: impl Fn(usize, usize) -> bool) {
    let zero = |x: &c128| x.re.to_bits() == 0 && x.im.to_bits() == 0;
    assert!(elements(a, select).iter().all(zero), "not triangular");
}

fn tensordot_axes(axes: Arg) -> TensordotAxes {
    match axes.value() {
        Value::Int(_) => axes.isize().into(),
        _ => {
            let mut pair = axes.items().into_iter().map(Arg::axis);
            (pair.next().unwrap(), pair.next().unwrap()).into()
        }
    }
}

pub fn call(case: &Case) -> Result<Value> {
    let a = || case.arg(0).array();
    let b = || case.arg(1).array();
    let offset = || case.kwarg_or("offset", 0, Arg::isize);
    let axis = || case.kwarg_or("axis", -1, Arg::isize);
    let arrays = || case.arg(0).items().into_iter().map(Arg::array).collect::<Vec<_>>();
    if let Some(tol) = case.opt_kwarg("tol") {
        assert!(tol.f64() < 0.1, "such a comparison is worthless");
    }
    Ok(match case.op() {
        "solve" => solve(&a(), &b())?.into(),
        "inv" => inv(&a())?.into(),
        "det" => det(&a())?.into(),
        "slogdet" => {
            let SlogdetResult { sign, logabsdet } = slogdet(&a())?;
            Value::named("SlogdetResult", [("sign", sign), ("logabsdet", logabsdet)])
        }
        "cholesky" => {
            let upper = case.kwarg_or("upper", false, Arg::bool);
            let c = if case.has_kwarg("upper") {
                cholesky_with(&a(), &CholeskyOpts { upper, ..Default::default() })?
            } else {
                cholesky(&a())?
            };
            assert_zero(&c, |i, j| if upper { i > j } else { i < j });
            assert!(elements(&c, |i, j| i == j).iter().all(|x| x.im == 0.0));
            c.into()
        }
        "qr" => {
            let output = match case.opt_kwarg("mode") {
                None => QrOutput::Qr(qr(&a())?),
                Some(mode) => {
                    let (a, mode) = (a(), mode.str().parse()?);
                    qr_with(&a, &QrOpts { mode, ..Default::default() })?
                }
            };
            match output {
                QrOutput::Qr(QRResult { q, r }) => {
                    assert_zero(&r, |i, j| i > j);
                    Value::named("QRResult", [("Q", q), ("R", r)])
                }
                QrOutput::R(r) => {
                    assert_zero(&r, |i, j| i > j);
                    r.into()
                }
                QrOutput::Raw { h, tau } => (h, tau).into(),
                QrOutput::Economic(h) => h.into(),
                other => panic!("{other:?}"),
            }
        }
        "matrix_power" => matrix_power(&a(), case.arg(1).bigint())?.into(),
        "tensorsolve" => match case.opt_kwarg("axes") {
            None => tensorsolve(&a(), &b())?.into(),
            Some(axes) => {
                let opts = TensorsolveOpts { axes: Some(axes.isizes()), ..Default::default() };
                tensorsolve_with(&a(), &b(), &opts)?.into()
            }
        },
        "tensorinv" => match case.opt_kwarg("ind") {
            None => tensorinv(&a())?.into(),
            Some(ind) => {
                let opts = TensorinvOpts { ind: ind.isize(), ..Default::default() };
                tensorinv_with(&a(), &opts)?.into()
            }
        },
        "multi_dot" => match case.opt_kwarg("out") {
            None => multi_dot(&arrays())?.into(),
            Some(out) => {
                let opts = MultiDotOpts { out: Some(out.array()), ..Default::default() };
                multi_dot_with(&arrays(), &opts)?.into()
            }
        },
        "chain_order" => {
            let order = matrix_chain_order(&arrays());
            let n = order.len;
            let splits = order.splits.iter().map(|s| *s as i64).collect();
            (
                NdArray::from_shape_vec([n, n], splits)?,
                NdArray::from_shape_vec([n, n], order.costs)?,
            )
                .into()
        }
        "outer" => outer(&a(), &b())?.into(),
        "cross" => match case.has_kwarg("axis") {
            false => cross(a(), b())?.into(),
            true => cross_with(a(), b(), &CrossOpts { axis: axis(), ..Default::default() })?.into(),
        },
        "vecdot" => match case.has_kwarg("axis") {
            false => vecdot(a(), b())?.into(),
            true => {
                vecdot_with(a(), b(), &VecdotOpts { axis: axis(), ..Default::default() })?.into()
            }
        },
        "matmul" => matmul(a(), b())?.into(),
        "tensordot" => {
            let axes = case.kwarg_or("axes", TensordotAxes::Count(2), tensordot_axes);
            tensordot(a(), b(), axes)?.into()
        }
        "matrix_transpose" => matrix_transpose(&a())?.into(),
        "diagonal" => {
            diagonal_with(&a(), &DiagonalOpts { offset: offset(), ..Default::default() })?.into()
        }
        "trace" => {
            let dtype = case.opt_kwarg("dtype").map(|dtype| dtype.dtype().into());
            trace_with(&a(), &TraceOpts { offset: offset(), dtype, ..Default::default() })?.into()
        }
        other => return unknown(other),
    })
}

fn find(name: &str) -> &'static UFunc {
    gufuncs::all().find(|f| f.name() == name).expect("a ufunc of this name")
}

/// Calls of the gufuncs. The first argument is the name.
pub fn gufunc(case: &Case) -> Result<Value> {
    let ufunc = find(&case.arg(0).str());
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
    let inputs: Vec<Operand> = case.args().into_iter().skip(1).map(|a| a.array().into()).collect();
    let mut opts = UFuncOpts {
        out: case.opt_kwarg("out").into_iter().map(|out| Some(out.array())).collect(),
        casting: case.kwarg_or("casting", UFuncOpts::default().casting, Arg::casting),
        order: case.kwarg_or("order", UFuncOpts::default().order, Arg::order),
        axes: case.opt_kwarg("axes").map(|axes| axes.items().into_iter().map(Arg::axis).collect()),
        keepdims: case.opt_kwarg("keepdims").map(Arg::bool),
        ..Default::default()
    };
    if let Some(signature) = case.opt_kwarg("signature") {
        opts.signature = ufunc.signature_from_str(&signature.str())?;
    }
    let call = || ufunc.call_with(&inputs, &opts);
    let mut outputs = match case.op() {
        "raising" => {
            let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Raise);
            errstate::with(state, call)?
        }
        "gufunc" => call()?,
        other => return unknown(other),
    };
    Ok(match outputs.len() {
        1 => outputs.remove(0).into(),
        _ => Value::Tuple(outputs.into_iter().map(Value::from).collect()),
    })
}
