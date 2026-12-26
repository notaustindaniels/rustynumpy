//! Calls of the functions by their names.

use rustynumpy_core::args::{Axis, Casting, Order};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{Identity, UFunc, UFuncOpts};
use rustynumpy_core::{NdArray, s, umath};
use rustynumpy_fft::*;
use rustynumpy_testkit::{Arg, Case, Value, unknown};

type OneAxis = fn(&NdArray, &FftOpts) -> Result<NdArray>;
type ManyAxes = fn(&NdArray, &FftnOpts) -> Result<NdArray>;
type TwoAxes = fn(&NdArray, &Fft2Opts) -> Result<NdArray>;

fn one_axis(name: &str) -> Option<OneAxis> {
    Some(match name {
        "fft" => fft_with,
        "ifft" => ifft_with,
        "rfft" => rfft_with,
        "irfft" => irfft_with,
        "hfft" => hfft_with,
        "ihfft" => ihfft_with,
        _ => return None,
    })
}

fn many_axes(name: &str) -> Option<ManyAxes> {
    Some(match name {
        "fftn" => fftn_with,
        "ifftn" => ifftn_with,
        "rfftn" => rfftn_with,
        "irfftn" => irfftn_with,
        _ => return None,
    })
}

fn two_axes(name: &str) -> Option<TwoAxes> {
    Some(match name {
        "fft2" => fft2_with,
        "ifft2" => ifft2_with,
        "rfft2" => rfft2_with,
        "irfft2" => irfft2_with,
        _ => return None,
    })
}

fn ufunc(name: &str) -> &'static UFunc {
    match name {
        "fft" => &gufuncs::FFT,
        "ifft" => &gufuncs::IFFT,
        "rfft_n_even" => &gufuncs::RFFT_N_EVEN,
        "rfft_n_odd" => &gufuncs::RFFT_N_ODD,
        "irfft" => &gufuncs::IRFFT,
        _ => panic!("no ufunc {name}"),
    }
}

/// `norm=`, where `None` is the default.
fn norm(arg: Arg) -> Result<Norm> {
    arg.opt_str().map_or(Ok(Norm::Backward), |s| s.parse())
}

fn norm_of(case: &Case) -> Result<Norm> {
    case.opt_kwarg("norm").map_or(Ok(Norm::Backward), norm)
}

/// Run a case.
pub fn call(case: &Case) -> Result<Value> {
    let name = case.op();
    if let Some(name) = name.strip_prefix("ufunc ") {
        return ufunc_call(ufunc(name), case);
    }
    if let Some(name) = name.strip_prefix("describe ") {
        return Ok(describe(ufunc(name)));
    }
    if let Some(name) = name.strip_prefix("in place ") {
        let a = case.arg(0).array().copy_order(Order::K)?;
        let opts = UFuncOpts {
            axes: Some(case.kwarg("axes").items().into_iter().map(Arg::axis).collect()),
            out: [Some(a.clone())].into_iter().collect(),
            ..Default::default()
        };
        return Ok(ufunc(name).call_with(&[a.into(), 1.into()], &opts)?.remove(0).into());
    }
    if let Some(name) = name.strip_suffix(" sizes") {
        let a = case.arg(0).array();
        let n = Some(case.arg(1).isize());
        let opts = FftOpts { n, norm: norm(case.arg(2))?, ..Default::default() };
        return Ok(one_axis(name).unwrap()(&a, &opts)?.i(..3)?.copy()?.into());
    }
    if let Some(f) = one_axis(name) {
        let a = case.arg(0).array();
        let default = FftOpts::default();
        let opts = FftOpts {
            n: case.opt_arg(1).or(case.opt_kwarg("n")).and_then(Arg::opt_isize),
            axis: case.kwarg_or("axis", default.axis.clone(), Arg::axis),
            norm: norm_of(case)?,
            out: case.opt_kwarg("out").and_then(Arg::opt_array),
            ..default
        };
        return f(&a, &opts).map(Value::from);
    }
    let first = case.arg(0);
    if matches!(name, "fftfreq" | "rfftfreq") {
        let f = if name == "fftfreq" { fftfreq } else { rfftfreq };
        return f(first.operand(), case.arg_or(1, 1.0.into(), Arg::operand)).map(Value::from);
    }
    let a = first.array();
    let sizes = case.opt_kwarg("s").and_then(|s| s.opt(Arg::items));
    let sizes = sizes.map(|s| s.into_iter().map(Arg::opt_isize).collect());
    let out = case.opt_kwarg("out").and_then(Arg::opt_array);
    if let Some(f) = many_axes(name) {
        let axes = case.kwarg_or("axes", Axis::None, Arg::axis);
        let opts = FftnOpts { s: sizes, axes, norm: norm_of(case)?, out, ..Default::default() };
        return f(&a, &opts).map(Value::from);
    }
    if let Some(f) = two_axes(name) {
        let default = Fft2Opts::default();
        let axes = case.kwarg_or("axes", default.axes.clone(), Arg::axis);
        let opts = Fft2Opts { s: sizes, axes, norm: norm_of(case)?, out, ..default };
        return f(&a, &opts).map(Value::from);
    }
    let axes = || case.kwarg_or("axes", Axis::None, Arg::axis);
    match name {
        "fftshift" => fftshift(&a, axes()).map(Value::from),
        "ifftshift" => ifftshift(&a, axes()).map(Value::from),
        other => unknown(other),
    }
}

/// Every `step`-th result of a transform of `points` numbers that are made from a few.
pub fn seeded(name: &str, case: &Case) -> Result<Value> {
    let seed = case.arg(0).array();
    let points = case.arg(1).isize();
    let factors: Vec<i64> = (0..points as i64).map(|i| i % 101).collect();
    let factors = NdArray::from_vec(factors).astype(seed.dtype())?;
    let a = umath::multiply(rustynumpy_core::create::resize(&seed, points)?, factors)?;
    let opts =
        FftOpts { n: Some(case.arg(2).isize()), norm: norm(case.arg(4))?, ..Default::default() };
    let result = one_axis(name).expect("a transform")(&a, &opts)?;
    Ok(result.i(s![..;case.arg(3).isize()])?.into())
}

fn describe(f: &UFunc) -> Value {
    assert_eq!(f.identity(), Identity::None);
    let types: Vec<Value> = f.types().into_iter().map(|t| Value::str(&t)).collect();
    let signature = f.signature().expect("a generalized ufunc").to_string();
    Value::from((
        Value::from(f.nin() as i64),
        Value::from(f.nout() as i64),
        Value::str(&signature),
        Value::from(types),
        Value::from(()),
    ))
}

fn ufunc_call(f: &UFunc, case: &Case) -> Result<Value> {
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        axis: case.opt_kwarg("axis").map(Arg::isize),
        axes: case.opt_kwarg("axes").map(|axes| axes.items().into_iter().map(Arg::axis).collect()),
        keepdims: case.opt_kwarg("keepdims").map(Arg::bool),
        ..Default::default()
    };
    if let Some(out) = case.opt_kwarg("out").and_then(Arg::opt_array) {
        opts.out = [Some(out)].into_iter().collect();
    }
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = f.signature_from_dtype(dtype.dtype())?;
    }
    Ok(f.call_with(&inputs, &opts)?.remove(0).into())
}
