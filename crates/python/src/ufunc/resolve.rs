//! `ufunc.resolve_dtypes` and the private interface to single loops (`py_resolve_dtypes_generic`,
//! `py_get_strided_loop` in `_core/src/umath/ufunc_object.c`).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::ufunc::{DTypeArg, ResolveOpts, ResolvedLoop, UFunc};
use smallvec::SmallVec;

use super::{OrRaiseFor, signature, this};
use crate::coerce::converters;
use crate::runtime::args::{any, boolean};
use crate::runtime::call::panic_error;
use crate::runtime::{Args, Object, OrRaise};
use crate::{dtype, parse_args};

/// What the arguments of the two methods lead to.
fn resolve<'a, 'py>(slf: &'a Object<'py>, args: Args<'_, 'py>) -> PyResult<ResolvedLoop<'a>> {
    parse_args!(args, "resolve_dtypes",
        dtypes: "" => any,
        types: "$signature" ? any,
        casting: "$casting" => converters::casting; Casting::SameKind,
        reduction: "$reduction" => boolean; false,
    );
    let core = this(slf).core();
    if reduction && (core.nin(), core.nout()) != (2, 1) {
        return Err(PyValueError::new_err("ufunc is not compatible with reduction operations."));
    }
    let (signature, no_loop) = signature::fixed(slf, core, None, types)?;
    let given = operands(slf, dtypes, reduction)?;
    if let Some(no_loop) = no_loop {
        if reduction && no_loop.names_result() {
            return Err(PyValueError::new_err(
                "Reduction signature must end with None, instead pass the first DType in the \
                 signature.",
            ));
        }
        let class = |arg: &DTypeArg| match arg {
            DTypeArg::Dtype(dtype) => Some(dtype.class()),
            DTypeArg::Number(class) => Some(*class),
            DTypeArg::Missing => None,
        };
        return Err(no_loop.error(slf, given[..core.nin()].iter().map(class))?);
    }
    let opts = ResolveOpts { signature, casting, reduction };
    core.resolve_loop(&given, &opts).or_raise_for(slf)
}

/// The entries of `dtypes`.
fn operands(
    slf: &Object<'_>,
    dtypes: &Object<'_>,
    reduction: bool,
) -> PyResult<SmallVec<[DTypeArg; 4]>> {
    let core = this(slf).core();
    let dtypes = match dtypes.cast_exact::<PyTuple>() {
        Ok(tuple) if tuple.len() == core.nargs() => tuple,
        _ => {
            return Err(PyTypeError::new_err(
                "resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.",
            ));
        }
    };
    let py = slf.py();
    let convert = |(i, item): (usize, &Object<'_>)| {
        if let Some(dtype) = dtype::of(item) {
            Ok(DTypeArg::Dtype(dtype.clone()))
        } else if item.is(py.get_type::<PyInt>()) {
            Ok(DTypeArg::Number(DTypeClass::PyInt))
        } else if item.is(py.get_type::<PyFloat>()) {
            Ok(DTypeArg::Number(DTypeClass::PyFloat))
        } else if item.is(py.get_type::<PyComplex>()) {
            Ok(DTypeArg::Number(DTypeClass::PyComplex))
        } else if !item.is_none() {
            Err(PyTypeError::new_err(
                "Provided dtype must be a valid NumPy dtype, int, float, complex, or None.",
            ))
        } else if i < core.nin() && !(reduction && i == 0) {
            Err(PyTypeError::new_err(
                "All input dtypes must be provided (except the first one in reductions)",
            ))
        } else {
            Ok(DTypeArg::Missing)
        }
    };
    dtypes.as_slice().iter().enumerate().map(convert).collect()
}

fn dtype_objects<'py>(
    py: Python<'py>,
    resolved: &ResolvedLoop<'_>,
) -> PyResult<Bound<'py, PyTuple>> {
    let objects = resolved.dtypes().iter().map(|d| dtype::object(py, d));
    PyTuple::new(py, objects.collect::<PyResult<Vec<_>>>()?)
}

/// `ufunc.resolve_dtypes(dtypes, *, signature=None, casting=None, reduction=False)`
pub(super) fn resolve_dtypes<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let resolved = resolve(slf, args)?;
    Ok(dtype_objects(slf.py(), &resolved)?.into_any())
}

// ---------------------------------------------------------------------------------------------
// access to the loops

type StridedLoop = unsafe extern "C" fn(
    context: *mut Context,
    data: *const *mut c_char,
    dimensions: *const isize,
    strides: *const isize,
    auxdata: *mut c_void,
) -> c_int;

/// `PyArrayMethod_Context`
#[repr(C)]
struct Context {
    caller: *mut ffi::PyObject,
    /// Not to be looked at by users: here it leads back to the whole.
    method: *mut CallInfo,
    descriptors: *const *mut ffi::PyObject,
    reserved: *mut c_void,
    flags: u64,
    parameters: *mut c_void,
}

/// `ufunc_call_info`: what the capsule points to. The documentation of NumPy describes the fields up
/// to `context`.
#[repr(C)]
struct CallInfo {
    /// Null until `_get_strided_loop` was called.
    strided_loop: Option<StridedLoop>,
    context: *mut Context,
    auxdata: *mut c_void,
    requires_pyapi: bool,
    no_floatingpoint_errors: bool,
    full_context: Context,
    // From here on only for this file.
    /// Refers to the ufunc inside of `ufunc`.
    resolved: ResolvedLoop<'static>,
    /// The sizes of the arrays that the loop receives.
    dimensions: usize,
    strides: usize,
    descriptors: Vec<Py<PyAny>>,
    ufunc: Py<PyAny>,
}

const CAPSULE: &CStr = c"numpy_1.24_ufunc_call_info";

/// The numbers of dimensions and strides of the loops of a ufunc.
fn sizes(core: &UFunc) -> (usize, usize) {
    core.signature().map_or((1, core.nargs()), |signature| {
        let axes: usize = signature.operands.iter().map(Vec::len).sum();
        (1 + signature.dims.len(), core.nargs() + axes)
    })
}

/// The loop that users call.
///
/// # Safety
/// `context` must be that of a capsule that is alive, and the other pointers must be as the loop
/// needs them.
unsafe extern "C" fn run(
    context: *mut Context,
    data: *const *mut c_char,
    dimensions: *const isize,
    strides: *const isize,
    _auxdata: *mut c_void,
) -> c_int {
    // SAFETY: up to the caller.
    let done = catch_unwind(AssertUnwindSafe(|| unsafe {
        let info = &*(*context).method;
        let data = std::slice::from_raw_parts(data.cast::<*mut u8>(), info.descriptors.len());
        let dimensions = std::slice::from_raw_parts(dimensions.cast::<usize>(), info.dimensions);
        let strides = std::slice::from_raw_parts(strides, info.strides);
        info.resolved.call(data, dimensions, strides).or_raise()
    }));
    // The caller may have released the interpreter.
    let error = match done {
        Ok(Ok(())) => return 0,
        Ok(Err(error)) => error,
        Err(payload) => panic_error(&*payload),
    };
    Python::attach(|py| error.restore(py));
    -1
}

/// # Safety
/// To be called by Python for a capsule made below.
unsafe extern "C" fn free(capsule: *mut ffi::PyObject) {
    unsafe {
        crate::runtime::call::ffi_call_unraisable(|_| {
            let info = ffi::PyCapsule_GetPointer(capsule, CAPSULE.as_ptr()) as *mut CallInfo;
            drop(Box::from_raw(info));
            Ok(())
        });
    }
}

/// `ufunc._resolve_dtypes_and_context(...)`: the dtypes, and a capsule for `_get_strided_loop`.
pub(super) fn resolve_dtypes_and_context<'py>(
    slf: &Object<'py>,
    args: Args<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let resolved = resolve(slf, args)?;
    let dtypes = dtype_objects(py, &resolved)?;
    // SAFETY: the loop refers to the ufunc, which is static or belongs to the object that is kept
    // together with it. It does not move, and `free` drops the loop first.
    let resolved = unsafe { std::mem::transmute::<ResolvedLoop<'_>, ResolvedLoop<'_>>(resolved) };
    let (dimensions, strides) = sizes(this(slf).core());
    let info = Box::into_raw(Box::new(CallInfo {
        strided_loop: None,
        context: ptr::null_mut(),
        auxdata: ptr::null_mut(),
        requires_pyapi: false,
        no_floatingpoint_errors: false,
        full_context: Context {
            caller: slf.as_ptr(),
            method: ptr::null_mut(),
            descriptors: ptr::null(),
            reserved: ptr::null_mut(),
            flags: 0,
            parameters: ptr::null_mut(),
        },
        resolved,
        dimensions,
        strides,
        descriptors: dtypes.iter().map(Bound::unbind).collect(),
        ufunc: slf.clone().unbind(),
    }));
    // SAFETY: a new object that nobody else knows yet. `Py` is a plain pointer.
    let capsule = unsafe {
        (*info).context = &raw mut (*info).full_context;
        (*info).full_context.method = info;
        (*info).full_context.descriptors = (*info).descriptors.as_ptr().cast();
        let capsule = ffi::PyCapsule_New(info.cast(), CAPSULE.as_ptr(), Some(free));
        if capsule.is_null() {
            drop(Box::from_raw(info));
        }
        Bound::from_owned_ptr_or_err(py, capsule)?
    };
    Ok((dtypes, capsule).into_pyobject(py)?.into_any())
}

/// `ufunc._get_strided_loop(call_info, /, *, fixed_strides=None)`: fill in the function.
pub(super) fn get_strided_loop<'py>(
    slf: &Object<'py>,
    args: Args<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_args!(args, "_get_strided_loop", capsule: "" => any, strides: "$fixed_strides" ? any);
    // SAFETY: the name says that this is a capsule from above, or the same thing from NumPy, which
    // cannot be loaded into one process with this library. Nothing else refers to its contents.
    let info = unsafe {
        let info = ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE.as_ptr()) as *mut CallInfo;
        if info.is_null() {
            return Err(PyErr::fetch(py));
        }
        &mut *info
    };
    if info.strided_loop.is_some() {
        return Err(PyTypeError::new_err("ufunc call_info has already been filled/used!"));
    }
    if !info.ufunc.is(slf) {
        return Err(PyTypeError::new_err("calling get_strided_loop with incompatible context"));
    }
    let core = this(slf).core();
    let strides = match strides.filter(|s| !s.is_none()) {
        None => None,
        Some(strides) => {
            let tuple = strides.cast_exact::<PyTuple>().ok().filter(|t| t.len() == core.nargs());
            let Some(tuple) = tuple else {
                return Err(PyTypeError::new_err(
                    "_get_strided_loop(): fixed_strides must be a tuple or None",
                ));
            };
            let stride = |item: Object<'_>| match item.cast_exact::<PyInt>() {
                Ok(int) => int.extract::<isize>().map(Some).map_err(|error| {
                    match error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) {
                        true => pyo3::exceptions::PyOverflowError::new_err(
                            "Python int too large to convert to C ssize_t",
                        ),
                        false => error,
                    }
                }),
                Err(_) if item.is_none() => Ok(None),
                Err(_) => Err(PyTypeError::new_err(
                    "_get_strided_loop(): fixed_strides tuple must contain Python ints or None",
                )),
            };
            Some(tuple.iter().map(stride).collect::<PyResult<SmallVec<[_; 4]>>>()?)
        }
    };
    info.resolved.get_strided_loop(core, strides.as_deref()).or_raise_for(slf)?;
    info.requires_pyapi = info.resolved.requires_pyapi();
    info.no_floatingpoint_errors = info.resolved.no_floatingpoint_errors();
    info.strided_loop = Some(run);
    Ok(py.None().into_bound(py))
}
