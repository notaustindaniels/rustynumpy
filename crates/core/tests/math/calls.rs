//! Calls with special values, layouts, other dtypes, `out=`, `where=`, and errors.

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::ufunc::{DTypeSignature, UFunc, UFuncOpts};
use rustynumpy_testkit::{Arg, Case, Tol, Value, golden};

use super::{same_libc, ufunc, uses_libc};

fn signature(ufunc: &UFunc, case: &Case) -> Result<DTypeSignature> {
    if let Some(dtype) = case.opt_kwarg("dtype") {
        return ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()));
    }
    match case.opt_kwarg("signature") {
        Some(text) => ufunc.signature_from_str(&text.str()),
        None => Ok(DTypeSignature::new()),
    }
}

fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    // All arguments have to be read, even if the signature turns out to be wrong.
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        mask: case.opt_kwarg("where").map(Arg::array),
        ..Default::default()
    };
    if let Some(out) = case.opt_kwarg("out") {
        opts.out = match out.is_array() {
            true => [Some(out.array())].into_iter().collect(),
            false => out.items().into_iter().map(Arg::opt_array).collect(),
        };
    }
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    opts.signature = signature(ufunc, case)?;
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

/// Calls with one treatment of all floating point errors, underflow included.
fn with_mode(mode: ErrMode, f: impl FnOnce() -> Result<Value>) -> Result<Value> {
    let current = errstate::current()?;
    errstate::with(ErrState { divide: mode, over: mode, under: mode, invalid: mode, ..current }, f)
}

fn name(op: &str) -> &str {
    op.rsplit(' ').next().unwrap()
}

#[test]
fn calls() {
    let same_libc = same_libc();
    let tolerance = |case: &Case| match uses_libc(name(case.op())) && !same_libc {
        // A sum of functions of both parts can be close to zero.
        true => Tol::Close { rtol: 1e-6, atol: 1e-6 },
        false => Tol::Exact,
    };
    golden!("math_calls").layout().tolerance(tolerance).run(|case| {
        let f = ufunc(name(case.op()));
        match case.op().split_once(' ') {
            Some(("strict", _)) => with_mode(ErrMode::Warn, || call(f, case)),
            Some(_) => with_mode(ErrMode::Raise, || call(f, case)),
            None => call(f, case),
        }
    });
}

/// `real` and `imag` read the attributes of objects.
#[test]
#[ignore = "late: needs F-object"]
fn parts_of_objects() {
    golden!("math_objects").layout().run(|case| call(ufunc(case.op()), case));
}
