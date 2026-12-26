//! `np.frompyfunc` (`umathmodule.c`): ufuncs that call a Python function for every
//! element.

use crate::prelude::*;
use crate::support::convert::parsed_int;
use crate::support::foreign;
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::object::{HostObject, ObjPtr};
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopFn, TypeResolver, Ufunc};
use std::ffi::c_int;
use std::sync::Arc;

/// The function behind a ufunc, as the data of its loop.
struct Callable(Py<PyAny>);

/// `np.frompyfunc(func, /, nin, nout, *, identity)`
pub fn frompyfunc<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (function, nin, nout, identity) = args.parse_c_with(
        "frompyfunc",
        ["", "nin", "nout"],
        ["$identity"],
        |[function, nin, nout], [identity]| {
            let function = function?;
            Ok((function, parsed_int(nin?)?, parsed_int(nout?)?, identity))
        },
    )?;
    if !function.is_callable() {
        return Err(PyTypeError::new_err("function must be callable"));
    }
    let (Ok(nin), Ok(nout)) = (usize::try_from(nin), usize::try_from(nout)) else {
        return Err(PyValueError::new_err(
            "the number of inputs and outputs cannot be negative",
        ));
    };
    let name = function
        .getattr(intern!(py, "__name__"))
        .and_then(|name| name.extract::<String>());
    let name = name.unwrap_or_else(|_| "?".to_owned());
    let mut ufunc = Ufunc::new(format!("{name} (vectorized)"), nin, nout).or_raise()?;
    ufunc.resolver = TypeResolver::Object;
    ufunc.identity = match identity {
        None => Identity::None,
        Some(identity) if identity.is_none() => Identity::ReorderableNone,
        // SAFETY: a new reference that is handed over.
        Some(identity) => {
            Identity::Object(unsafe { HostObject::from_owned(identity.clone().into_ptr().cast()) })
        }
    };
    let data = Arc::new(Callable(function.clone().unbind()));
    let types: SmallVec<[TypeNum; 8]> = SmallVec::from_elem(TypeNum::Object, nin + nout);
    // SAFETY: the loop is for objects, and takes the function from the data.
    unsafe { ufunc.add_loop(&types, LoopFn::Strided(call_each), Some(data)) };
    let doc = "dynamic ufunc based on a python function";
    super::with_doc(py, Arc::new(ufunc), Some(doc)).map(Bound::into_any)
}

/// Whether a ufunc was made by [`frompyfunc`].
pub fn is_from_pyfunc(ufunc: &Ufunc) -> bool {
    ufunc.resolver == TypeResolver::Object
}

/// Shows the garbage collector the objects that a ufunc owns.
///
/// # Safety
/// Only for `tp_traverse` of a ufunc that nothing else refers to.
pub unsafe fn traverse(ufunc: &Ufunc, visit: ffi::visitproc, arg: *mut std::ffi::c_void) -> c_int {
    if !is_from_pyfunc(ufunc) {
        return 0;
    }
    let function = ufunc
        .methods()
        .filter_map(|method| method.data.as_ref()?.downcast_ref::<Callable>())
        .map(|function| function.0.as_ptr());
    let identity = match &ufunc.identity {
        Identity::Object(identity) => Some(identity.as_ptr().cast()),
        _ => None,
    };
    for object in function.chain(identity) {
        // SAFETY: a live object.
        let result = unsafe { visit(object, arg) };
        if result != 0 {
            return result;
        }
    }
    0
}

/// The inner loop (`PyUFunc_On_Om`).
unsafe fn call_each(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> rustynumpy_core::Result<()> {
    let function = ctx
        .data
        .and_then(|data| data.downcast_ref::<Callable>())
        .expect("the loop has a function");
    let (nin, nout) = (ctx.method.nin, ctx.method.nout);
    // SAFETY: loops of objects run with the interpreter lock.
    let py = unsafe { Python::assume_attached() };
    let function = function.0.bind(py);
    let slot = |operand: usize, i: isize| {
        args[operand]
            .wrapping_offset(i * steps[operand])
            .cast::<ObjPtr>()
    };
    for i in 0..dims[0] {
        // SAFETY: the operands hold objects, where null stands for `None`.
        unsafe {
            let inputs = (0..nin).map(|operand| {
                let object = slot(operand, i).read();
                Bound::from_borrowed_ptr_or_opt(py, object.cast())
                    .unwrap_or_else(|| py.None().into_bound(py))
            });
            let run = || {
                function.call1(PyTuple::new(
                    py,
                    inputs.collect::<SmallVec<[Obj<'_>; 4]>>(),
                )?)
            };
            let result = run().map_err(foreign)?;
            let store = |output: usize, value: Obj<'_>| {
                let old = slot(nin + output, i).replace(value.into_ptr().cast());
                ffi::Py_XDECREF(old.cast());
            };
            if nout == 1 {
                store(0, result);
                continue;
            }
            match result.cast::<PyTuple>() {
                Ok(values) if values.len() == nout => {
                    for (output, value) in values.iter().enumerate() {
                        store(output, value);
                    }
                }
                _ if nout == 0 && result.is_none() => {}
                // NumPy silently stops here.
                _ => return Ok(()),
            }
        }
    }
    Ok(())
}
