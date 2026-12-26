//! `numpy._core._struct_ufunc_tests` (`_struct_ufunc_tests.c`): a ufunc with a loop for a
//! structured dtype.

use crate::prelude::*;
use crate::ufunc;
use rustynumpy_core::ufunc::{LoopFn, Ufunc};
use std::sync::Arc;

pub fn struct_ufunc_tests(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._core._struct_ufunc_tests"))?;
    functions!(&m => { "register_fail" => register_fail })?;
    let ufunc = Ufunc::new("add_triplet", 2, 1).or_raise()?;
    register(&ufunc)?;
    m.setattr("add_triplet", ufunc::new(py, Arc::new(ufunc))?)?;
    Ok(m)
}

/// Adds the loop for `[("f0", "u8"), ("f1", "u8"), ("f2", "u8")]`.
fn register(ufunc: &Ufunc) -> PyResult<()> {
    let fields = ["f0", "f1", "f2"].map(|name| (name, DType::builtin(TypeNum::UINT64)));
    let triplet = DType::structured(fields, false).or_raise()?;
    let dtypes = [triplet.clone(), triplet.clone(), triplet];
    let func = LoopFn::Kernel(add_triplets);
    // SAFETY: the loop reads and writes the three fields of these dtypes.
    unsafe { ufunc.add_structured_loop(&dtypes, func, None).or_raise() }
}

/// `register_fail()`: adds the same loop to a ufunc twice.
fn register_fail<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._struct_ufunc_tests.register_fail"))?;
    let ufunc = Ufunc::new("add_triplet", 2, 1).or_raise()?;
    register(&ufunc)?;
    register(&ufunc)?;
    Ok(py.None().into_bound(py))
}

/// Adds the three numbers of every element.
unsafe fn add_triplets(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let mut operands = [args[0], args[1], args[2]];
    for _ in 0..dims[0] {
        let [a, b, out] = operands.map(|operand| operand.cast::<u64>());
        for i in 0..3 {
            // SAFETY: called with this many aligned elements, which have three numbers.
            unsafe {
                let sum = a.add(i).read().wrapping_add(b.add(i).read());
                out.add(i).write(sum);
            }
        }
        for (operand, step) in operands.iter_mut().zip(steps) {
            *operand = operand.wrapping_offset(*step);
        }
    }
}
