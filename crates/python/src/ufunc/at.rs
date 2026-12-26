//! `ufunc.at` (`ufunc_at` in `_core/src/umath/ufunc_object.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Result;
use rustynumpy_core::index::Indices;
use rustynumpy_core::ufunc::{DTypeArg, ResolveOpts, UFunc};
use smallvec::SmallVec;

use super::{OrRaiseFor, overrides, this};
use crate::runtime::args::{optional, required};
use crate::runtime::{Args, Object};
use crate::{array, coerce, index, parse_tuple};

/// `ufunc.at(a, indices, b=None, /)`
pub(super) fn at<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let core = this(slf).core();
    if let Some(signature) = core.signature() {
        let name = core.name();
        return Err(PyTypeError::new_err(format!(
            "{name}.at does not support ufunc with non-trivial signature: {name} has signature \
             {signature}."
        )));
    }
    if core.nin() > 2 {
        return Err(PyValueError::new_err("Only unary and binary ufuncs supported at this time"));
    }
    if core.nout() != 1 {
        return Err(PyValueError::new_err("Only single output ufuncs supported at this time"));
    }
    parse_tuple!(args, c"OO|O:at", a: required(), indices: required(), b: optional());
    if core.nin() == 2 && b.is_none() {
        return Err(PyValueError::new_err("second operand needed for ufunc"));
    }
    if core.nin() == 1 && b.is_some() {
        return Err(PyValueError::new_err("second operand provided when ufunc is unary"));
    }
    let taken_over = overrides::check(&overrides::Call {
        ufunc: slf,
        method: "at",
        inputs: args.cast::<PyTuple>()?.as_slice(),
        out: None,
        mask: None,
        args: Args::positional_only(py, &[]),
        names: &[],
    })?;
    if let Some(result) = taken_over {
        return Ok(result);
    }

    if !array::is_array(&a) {
        return Err(PyTypeError::new_err("first operand must be array"));
    }
    let b = b.map(|b| coerce::to_array(&b, None)).transpose()?;
    // Only now, because the conversion can run code that changes the array.
    let target = array::this(&a).handle();
    let mut parts = Indices::new();
    if let Err(error) = index::parse(&target, &indices, &mut parts) {
        // NumPy looks for a loop first.
        find_loop(core, &target, b.as_ref()).or_raise_for(slf)?;
        return Err(error);
    }
    core.at_with(&target, &parts, b.as_ref()).or_raise_for(slf)?;
    Ok(py.None().into_bound(py))
}

/// Is there a loop for the operands?
fn find_loop(core: &UFunc, a: &NdArray, b: Option<&NdArray>) -> Result<()> {
    let own = || DTypeArg::Dtype(a.dtype().clone());
    let second = b.map(|b| DTypeArg::Dtype(b.dtype().clone()));
    let dtypes: SmallVec<[DTypeArg; 3]> =
        [Some(own()), second, Some(own())].into_iter().flatten().collect();
    let opts = ResolveOpts { casting: Casting::Unsafe, ..Default::default() };
    core.resolve_loop(&dtypes, &opts).map(drop)
}
