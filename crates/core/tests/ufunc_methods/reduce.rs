//! `reduce`, `accumulate`, `reduceat` and `outer`, against `tools/golden/gen_ufunc_reduce.py`.

use rustynumpy_core::NdArray;
use rustynumpy_core::args::{Axis, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrState};
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFunc, UFuncOpts};
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::kernels::{real, ufunc};

fn initial(case: &Case) -> Initial {
    let Some(arg) = case.opt_kwarg("initial") else { return Initial::Default };
    match arg.value() {
        Value::None => Initial::None,
        Value::Str(_) => arg.array_like().into(),
        _ => arg.operand().into(),
    }
}

/// Call a method of a ufunc with the arguments of the case.
pub fn method(ufunc: &UFunc, method: &str, case: &Case) -> Result<NdArray> {
    let axis = case.kwarg_or("axis", Axis::One(0), Arg::axis);
    let dtype = case.opt_kwarg("dtype").map(|d| TypeArg::Instance(d.dtype()));
    let out = case.opt_kwarg("out").map(Arg::array);
    let where_ = case.opt_kwarg("where").map(Arg::array);
    let accumulate = AccumulateOpts {
        axis: axis.clone(),
        dtype: dtype.clone(),
        out: out.clone(),
        ..Default::default()
    };
    match method {
        "reduce" => {
            let opts = ReduceOpts {
                axis,
                dtype,
                out,
                where_,
                keepdims: case.kwarg_or("keepdims", false, Arg::bool),
                initial: initial(case),
                ..Default::default()
            };
            ufunc.reduce_with(&case.arg(0).array(), &opts)
        }
        "accumulate" => ufunc.accumulate_with(&case.arg(0).array(), &accumulate),
        "reduceat" => ufunc.reduceat_with(&case.arg(0).array(), &case.arg(1).array(), &accumulate),
        "outer" => {
            let mut opts = UFuncOpts {
                out: out.into_iter().map(Some).collect(),
                mask: where_,
                order: case.kwarg_or("order", Order::K, Arg::order),
                ..Default::default()
            };
            let (a, b) = (case.arg(0).operand(), case.arg(1).operand());
            if let Some(dtype) = dtype {
                opts.signature = ufunc.signature_from_dtype(dtype)?;
            }
            Ok(ufunc.outer_with(a, b, &opts)?.swap_remove(0))
        }
        other => panic!("no method {other}"),
    }
}

#[test]
fn methods() {
    golden!("ufunc_reduce").layout().run(|case| {
        let mut state = errstate::current()?;
        if case.op().ends_with(" small buffer") {
            state.bufsize = 16;
        }
        let name = case.op().trim_end_matches(" small buffer");
        let (name, method) = name.split_once('.').expect("ufunc.method");
        errstate::with(state, || self::method(ufunc(name), method, case)).map(Value::from)
    });
}

/// Odd layouts and buffers of many sizes, against `tools/golden/gen_ufunc_layouts.py`.
#[test]
fn layouts() {
    golden!("ufunc_layouts").layout().run(|case| {
        let (name, bufsize) = case.op().split_once(' ').expect("ufunc.method bufsize");
        let (name, method) = name.split_once('.').expect("ufunc.method");
        let state = ErrState { bufsize: bufsize.parse().unwrap(), ..errstate::current()? };
        errstate::with(state, || self::method(ufunc(name), method, case)).map(Value::from)
    });
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("ufunc_reduce_times").layout().run(|case| {
        let (name, method) = case.op().split_once('.').expect("ufunc.method");
        self::method(real(name), method, case).map(Value::from)
    });
}

/// Numbers of all sizes, which the generator computes as well.
fn numbers(n: usize) -> NdArray {
    let number = |i: i64| {
        let k = i * 7919 % 10007;
        (k - 5000) as f64 / (1.0 + (k % 97 * (k % 13)) as f64)
    };
    (0..n as i64).map(number).collect::<Vec<f64>>().into()
}

/// `a[::step, ...]`
fn every(a: &NdArray, steps: &[isize]) -> Result<NdArray> {
    let axes = || a.shape().iter().zip(a.strides()).zip(steps);
    let first = |((&n, &stride), &step): ((&usize, &isize), &isize)| match step < 0 && n > 0 {
        true => stride * (n as isize - 1),
        false => 0,
    };
    let offset = axes().map(first).sum();
    let shape = axes().map(|((n, _), step)| n.div_ceil(step.unsigned_abs())).collect();
    let strides = axes().map(|((_, stride), step)| stride * step).collect();
    a.view_layout(offset, shape, strides)
}

/// Sums of many elements with buffers of several sizes.
#[test]
fn large_arrays() {
    golden!("ufunc_reduce_large").run(|case| {
        let method = case.arg(0).str();
        let (dtype, shape) = (case.arg(1).dtype(), case.arg(2).shape());
        let order = match case.arg(3).str().as_str() {
            "F" => Order::F,
            _ => Order::C,
        };
        let steps = case.arg(4).isizes();
        let axis = case.arg(5).axis();
        let options = case.arg(6).items();
        let loop_dtype = options[0].clone().opt_dtype().map(TypeArg::Instance);
        let full: Vec<usize> =
            shape.iter().zip(&steps).map(|(n, s)| n * s.unsigned_abs()).collect();
        let a = numbers(full.iter().product()).astype(&dtype)?;
        let a = a.reshape_order(&full[..], order)?;
        let a = every(&a, &steps)?;
        let (method, bufsize) = method.split_once(' ').unwrap_or((&method, "8192"));
        let state = ErrState { bufsize: bufsize.parse().unwrap(), ..errstate::current()? };
        let accumulate =
            AccumulateOpts { axis: axis.clone(), dtype: loop_dtype.clone(), ..Default::default() };
        let add = ufunc("add");
        let result = errstate::with(state, || match method {
            "reduce" => {
                let initial = options[1].clone().opt_f64().map_or(Initial::Default, Initial::from);
                let opts = ReduceOpts { axis, dtype: loop_dtype, initial, ..Default::default() };
                add.reduce_with(&a, &opts)
            }
            "accumulate" => add.accumulate_with(&a, &accumulate),
            "reduceat" => {
                let Axis::One(axis) = accumulate.axis else { panic!("one axis") };
                let n = a.shape()[axis as usize] as i64;
                let starts: Vec<i64> = (0..n).step_by(100).collect();
                add.reduceat_with(&a, &starts.into(), &accumulate)
            }
            other => panic!("no method {other}"),
        })?;
        let mut result = result;
        if method == "accumulate" {
            let mut steps = vec![1; result.ndim()];
            *steps.last_mut().unwrap() = 97;
            result = every(&result, &steps)?;
        }
        if case.op() == "last" {
            let size = result.size() as isize;
            result = every(&result.ravel()?, &[size / 40])?;
        }
        Ok(result.into())
    });
}
