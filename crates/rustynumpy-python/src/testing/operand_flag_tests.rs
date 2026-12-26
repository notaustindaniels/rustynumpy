//! `numpy._core._operand_flag_tests` (`_operand_flag_tests.c`): a ufunc without outputs
//! that changes its first input.

use crate::prelude::*;
use crate::ufunc;
use rustynumpy_core::nditer::{IterFlags, OpFlags};
use rustynumpy_core::ufunc::{LoopFn, Ufunc};
use smallvec::smallvec;
use std::sync::Arc;

pub fn operand_flag_tests(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._core._operand_flag_tests"))?;
    let mut inplace_add = Ufunc::new("inplace_add", 2, 0).or_raise()?;
    inplace_add.op_flags = smallvec![OpFlags::READWRITE, OpFlags::NONE];
    // The first operand may have fewer elements than the second.
    inplace_add.iter_flags = IterFlags::REDUCE_OK;
    // SAFETY: the loop is for `isize`.
    unsafe { inplace_add.add_loop(&[TypeNum::INTP; 2], LoopFn::Kernel(add_in_place), None) };
    let doc = Some("inplace_add_docstring");
    m.setattr(
        "inplace_add",
        ufunc::with_doc(py, Arc::new(inplace_add), doc)?,
    )?;
    Ok(m)
}

/// `a += b`
unsafe fn add_in_place(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (mut a, mut b) = (args[0], args[1]);
    for _ in 0..dims[0] {
        // SAFETY: called with this many integers in both operands, of which the first
        // one is writable.
        unsafe {
            let sum = a.cast::<isize>().read();
            let sum = sum.wrapping_add(b.cast::<isize>().read());
            a.cast::<isize>().write(sum);
        }
        a = a.wrapping_offset(steps[0]);
        b = b.wrapping_offset(steps[1]);
    }
}
