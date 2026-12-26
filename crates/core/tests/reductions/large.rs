//! Arrays that are too large for a golden file: `tools/golden/gen_reductions_random.py`
//! computes the same elements.

use rustynumpy_core::NdArray;
use rustynumpy_core::args::Order;
use rustynumpy_core::error::Result;
use rustynumpy_core::index::{Index, Slice};
use rustynumpy_core::reductions as np;
use rustynumpy_testkit::golden;

/// Numbers of all sizes.
pub fn numbers(n: usize) -> NdArray {
    let number = |i: i64| {
        let k = i * 7919 % 10007;
        (k - 5000) as f64 / (1.0 + (k % 97 * (k % 13)) as f64)
    };
    (0..n as i64).map(number).collect::<Vec<f64>>().into()
}

fn every(a: &NdArray, steps: &[isize]) -> Result<NdArray> {
    let slice = |step: &isize| Index::from(Slice { step: Some(*step), ..Slice::default() });
    a.i(steps.iter().map(slice).collect::<Vec<_>>())
}

#[test]
fn many_elements() {
    golden!("reductions_large").run(|case| {
        let (name, dtype, shape) = (case.arg(0).str(), case.arg(1).dtype(), case.arg(2).shape());
        let order = if case.arg(3).str() == "F" { Order::F } else { Order::C };
        let (steps, axis) = (case.arg(4).isizes(), case.arg(5).axis());
        let full: Vec<usize> =
            shape.iter().zip(&steps).map(|(n, step)| n * step.unsigned_abs()).collect();
        let a = numbers(full.iter().product()).astype(&dtype)?;
        let a = every(&a.reshape_order(&full[..], order)?, &steps)?;
        let result = match name.as_str() {
            "sum" => np::sum(&a, axis)?,
            "prod" => np::prod(&a, axis)?,
            "max" => np::max(&a, axis)?,
            "min" => np::min(&a, axis)?,
            "any" => np::any(&a, axis)?,
            "all" => np::all(&a, axis)?,
            "ptp" => np::ptp(&a, axis)?,
            "mean" => np::mean(&a, axis)?,
            "var" => np::var(&a, axis)?,
            "std" => np::std(&a, axis)?,
            "argmax" => np::argmax(&a, axis)?,
            "argmin" => np::argmin(&a, axis)?,
            "cumsum" => np::cumsum(&a, axis)?,
            "cumprod" => np::cumprod(&a, axis)?,
            other => panic!("no function {other}"),
        };
        if !name.starts_with("cum") {
            return Ok(result.into());
        }
        let step = (result.size() / 40).max(1) as isize;
        Ok(every(&result.ravel()?, &[step])?.into())
    });
}
