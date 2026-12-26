//! The loops as `reduce` calls them, without its driver.

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate;
use rustynumpy_core::ufunc::{DTypeArg, ResolveOpts, UFunc};
use rustynumpy_testkit::{Case, Value, golden, unknown};

use super::loops::{concatenated, view};
use super::ufunc;

/// `ufunc.reduce(x)` of a vector
pub fn reduce(ufunc: &UFunc, x: &NdArray) -> Result<NdArray> {
    let types = [DTypeArg::Missing, DTypeArg::Dtype(x.dtype().clone()), DTypeArg::Missing];
    let opts = ResolveOpts { casting: Casting::Unsafe, reduction: true, ..Default::default() };
    let mut found = ufunc.resolve_loop(&types, &opts)?;
    found.get_strided_loop(ufunc, None)?;
    // A copy would be contiguous.
    let same = found.dtypes()[1] == *x.dtype();
    let x = if same { x.clone() } else { x.astype(&found.dtypes()[1])? };
    let result = NdArray::zeros((), found.dtypes()[2].clone())?;
    let skip = match ufunc.name() {
        "logical_and" | "logical_or" | "logical_xor" => {
            let start = NdArray::from_elem(ufunc.name() == "logical_and");
            result.assign(&start.astype(result.dtype())?)?;
            0
        }
        _ => {
            result.assign(&x.view_layout(0, Default::default(), Default::default())?)?;
            1
        }
    };
    let (n, step) = (x.size() - skip, x.strides()[0]);
    if n > 0 {
        let acc = result.data_ptr();
        // SAFETY: the loop reads elements `skip..` of `x` and updates `result`.
        errstate::checked(ufunc.name(), || unsafe {
            let args = [acc, x.data_ptr().offset(skip as isize * step), acc];
            found.call(&args, &[n], &[0, step, 0])
        })?;
    }
    Ok(result)
}

/// `ufunc.accumulate(x)` of a vector that is not empty, for ufuncs that return its dtype
pub fn accumulate(ufunc: &UFunc, x: &NdArray) -> Result<NdArray> {
    let types = [x.dtype(), x.dtype(), x.dtype()].map(|d| DTypeArg::Dtype(d.clone()));
    let mut found = ufunc.resolve_loop(&types, &ResolveOpts::default())?;
    found.get_strided_loop(ufunc, None)?;
    let result = NdArray::zeros(x.size(), x.dtype().clone())?;
    let first = |a: &NdArray| a.view_layout(0, Default::default(), Default::default());
    first(&result)?.assign(&first(x)?)?;
    let (out, size, step) = (result.data_ptr(), x.itemsize() as isize, x.strides()[0]);
    if x.size() > 1 {
        // SAFETY: the loop reads the elements of `x` from the second one on, and writes those of
        // `result` after it has read the ones before them.
        errstate::checked(ufunc.name(), || unsafe {
            let args = [out, x.data_ptr().offset(step), out.offset(size)];
            found.call(&args, &[x.size() - 1], &[size, step, size])
        })?;
    }
    Ok(result)
}

const STEPS: [(bool, isize); 5] = [(false, 1), (true, 1), (false, 2), (true, -1), (true, -3)];

fn replay(case: &Case) -> Result<Value> {
    let (part, name) = case.op().split_once(' ').unwrap_or_default();
    let x = case.arg(0).array();
    match (part, ufunc(name)) {
        ("one", Some(ufunc)) => Ok(reduce(ufunc, &x)?.into()),
        ("all", Some(ufunc)) => {
            let mut results = Vec::new();
            for n in 1..=x.size() {
                for (other, step) in STEPS {
                    // The generator's starts are 0, 1 and -1.
                    let start = match (other, step) {
                        (true, 1) => 1,
                        (true, _) => x.size() - 1,
                        _ => 0,
                    };
                    if let Some(part) = view(&x, start, step, n) {
                        results.push(reduce(ufunc, &part)?);
                    }
                }
            }
            Ok(concatenated(&results))
        }
        _ => unknown(case.op()),
    }
}

#[test]
fn reductions() {
    golden!("compare_reductions").run(replay);
}
