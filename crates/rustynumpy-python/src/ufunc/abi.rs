//! The public PyUFuncObject layout in numpy/ufuncobject.h.
//!
//! Each C pointer into Rust-owned memory refers to a buffer allocated once
//! when building the object. Neither dispatch nor GC moves these buffers.

use super::{PyUfunc, UfuncMethods, identity_object};
use crate::prelude::*;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::ufunc::{Identity, LoopFlags, LoopRequest, Ufunc};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::Arc;

pub type GenericFunction =
    unsafe extern "C" fn(*mut *mut u8, *const isize, *const isize, *mut c_void);

type TypeResolver = unsafe extern "C" fn(
    *mut UfuncObject,
    c_int,
    *const *mut ffi::PyObject,
    *mut ffi::PyObject,
    *mut *mut ffi::PyObject,
) -> c_int;

#[repr(C)]
pub struct UfuncObject {
    ob_base: ffi::PyObject,
    pub nin: c_int,
    pub nout: c_int,
    pub nargs: c_int,
    pub identity: c_int,
    pub functions: *mut GenericFunction,
    pub data: *mut *mut c_void,
    pub ntypes: c_int,
    flags: c_int,
    pub name: *const c_char,
    pub types: *const c_char,
    pub doc: *const c_char,
    // PyUFuncObject.ptr owns the function's auxiliary allocation.
    pub(super) storage: *mut Storage,
    pub obj: *mut ffi::PyObject,
    userloops: *mut ffi::PyObject,
    core_enabled: c_int,
    core_num_dim_ix: c_int,
    core_num_dims: *mut c_int,
    core_dim_ixs: *mut c_int,
    core_offsets: *mut c_int,
    core_signature: *mut c_char,
    pub type_resolver: Option<TypeResolver>,
    pub dict: *mut ffi::PyObject,
    pub vectorcall: Option<ffi::vectorcallfunc>,
    reserved3: *mut c_void,
    pub op_flags: *mut u32,
    pub iter_flags: u32,
    core_dim_sizes: *mut isize,
    core_dim_flags: *mut u32,
    pub identity_value: *mut ffi::PyObject,
    dispatch_cache: *mut c_void,
    loops: *mut ffi::PyObject,
    pub process_core_dims: Option<unsafe extern "C" fn(*mut UfuncObject, *mut isize) -> c_int>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<UfuncObject>() == 240);
    assert!(std::mem::offset_of!(UfuncObject, vectorcall) == 160);
};

struct Context {
    ufunc: Arc<Ufunc>,
    dtypes: Vec<DType>,
    classes: Vec<DTypeClass>,
}

pub(super) struct Storage {
    pub ufunc: Arc<Ufunc>,
    method_handles: RefCell<HashMap<usize, Py<PyAny>>>,
    name: CString,
    doc: Option<CString>,
    signature: Option<CString>,
    types: Vec<c_char>,
    contexts: Vec<Context>,
    functions: Vec<GenericFunction>,
    data: Vec<*mut c_void>,
    op_flags: Vec<u32>,
    counts: Vec<c_int>,
    indices: Vec<c_int>,
    offsets: Vec<c_int>,
    sizes: Vec<isize>,
    flags: Vec<u32>,
    identity: Option<Py<PyAny>>,
}

/// Registered methods have stable addresses and live as long as the ufunc.
/// Only the thread holding the interpreter lock accesses these handles.
pub(super) fn method_handle(
    caller: &Bound<'_, PyUfunc>,
    method: &rustynumpy_core::ufunc::ArrayMethod,
) -> PyResult<Py<PyAny>> {
    let py = caller.py();
    // SAFETY: caller owns its storage and holds it throughout this call.
    let store = unsafe { &*(*caller.as_ptr().cast::<UfuncObject>()).storage };
    let key = std::ptr::from_ref(method).addr();
    if let Some(handle) = store.method_handles.borrow().get(&key) {
        return Ok(handle.clone_ref(py));
    }
    // Creating a Python object may run other Python code. No map borrow
    // may be outstanding then. A nested call may have filled the entry.
    let handle = crate::capi::method_object(py, method)?;
    let mut handles = store.method_handles.borrow_mut();
    Ok(handles.entry(key).or_insert(handle).clone_ref(py))
}

fn ctext(text: &str) -> CString {
    CString::new(text.split('\0').next().unwrap_or_default()).expect("no embedded NUL")
}

impl UfuncObject {
    /// The allocator has zeroed all the optional pointers.
    pub(super) fn init(
        &mut self,
        py: Python<'_>,
        ufunc: Arc<Ufunc>,
        doc: Option<&str>,
    ) -> PyResult<()> {
        let mut aux = Box::new(Storage {
            name: ctext(&ufunc.name),
            method_handles: RefCell::new(HashMap::new()),
            doc: doc.map(ctext),
            signature: ufunc.signature.as_ref().map(|s| ctext(&s.text)),
            types: ufunc
                .types
                .iter()
                .flatten()
                .map(|n| n.number() as c_char)
                .collect(),
            contexts: ufunc
                .types
                .iter()
                .map(|sig| Context {
                    ufunc: ufunc.clone(),
                    dtypes: sig.iter().copied().map(DType::builtin).collect(),
                    classes: sig.iter().copied().map(DTypeClass::Num).collect(),
                })
                .collect(),
            functions: vec![inner_loop; ufunc.types.len()],
            data: Vec::new(),
            op_flags: vec![0; ufunc.nargs()],
            counts: Vec::new(),
            indices: Vec::new(),
            offsets: Vec::new(),
            sizes: Vec::new(),
            flags: Vec::new(),
            identity: None,
            ufunc: ufunc.clone(),
        });
        self.nin = ufunc.nin as c_int;
        self.nout = ufunc.nout as c_int;
        self.nargs = ufunc.nargs() as c_int;
        self.identity = match &ufunc.identity {
            Identity::None => -1,
            Identity::ReorderableNone => -2,
            Identity::Object(value) => {
                self.identity_value = value.as_ptr().cast();
                -3
            }
            value => {
                let object = identity_object(py, value)?;
                self.identity_value = object.as_ptr();
                aux.identity = Some(object.unbind());
                -3
            }
        };
        self.ntypes = ufunc.types.len() as c_int;
        self.flags = ufunc.flags.contains(LoopFlags::NO_FP_ERRORS).into();
        self.name = aux.name.as_ptr();
        self.doc = aux.doc.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if self.ntypes != 0 {
            aux.data = aux
                .contexts
                .iter_mut()
                .map(|c| std::ptr::from_mut(c).cast())
                .collect();
            self.functions = aux.functions.as_mut_ptr();
            self.data = aux.data.as_mut_ptr();
            self.types = aux.types.as_ptr();
        }
        for (target, f) in aux.op_flags.iter_mut().zip(&ufunc.op_flags) {
            *target = f.0;
        }
        self.op_flags = aux.op_flags.as_mut_ptr();
        self.iter_flags = ufunc.iter_flags.0;
        self.type_resolver = if ufunc.resolver == rustynumpy_core::ufunc::TypeResolver::Default {
            Some(resolve::<true>)
        } else {
            Some(resolve::<false>)
        };
        if let Some(sig) = &ufunc.signature {
            self.core_enabled = 1;
            self.core_num_dim_ix = sig.dims.len() as c_int;
            for op in &sig.operands {
                aux.offsets.push(aux.indices.len() as c_int);
                aux.counts.push(op.len() as c_int);
                aux.indices.extend(op.iter().map(|&i| i as c_int));
            }
            for dim in &sig.dims {
                aux.sizes.push(dim.fixed.unwrap_or(-1));
                aux.flags
                    .push((2 * u32::from(dim.fixed.is_none())) | (4 * u32::from(dim.optional)));
            }
            self.core_num_dims = aux.counts.as_mut_ptr();
            self.core_offsets = aux.offsets.as_mut_ptr();
            self.core_dim_ixs = aux.indices.as_mut_ptr();
            self.core_dim_sizes = aux.sizes.as_mut_ptr();
            self.core_dim_flags = aux.flags.as_mut_ptr();
            self.core_signature = aux
                .signature
                .as_ref()
                .expect("signature")
                .as_ptr()
                .cast_mut();
        }
        self.storage = Box::into_raw(aux);
        Ok(())
    }
}

/// Expose the same kernels to extensions that directly use functions[i] and data[i].
unsafe extern "C" fn inner_loop(
    args: *mut *mut u8,
    dims: *const isize,
    steps: *const isize,
    data: *mut c_void,
) {
    // SAFETY: the caller selected this function and data at the same index,
    // and supplies the contiguous operand/dimension tables of a legacy loop.
    let context = unsafe { &*data.cast::<Context>() };
    let f = &context.ufunc;
    let (nd, ns) = f.signature.as_ref().map_or((0, 0), |s| {
        (
            s.dims.len(),
            s.operands.iter().map(|op| op.len()).sum::<usize>(),
        )
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let method = f
            .method_for(&context.classes)
            .ok_or_else(|| Error::value("missing ufunc loop"))?;
        // Always bind the original kernel. An extension may call this
        // function from inside its PyUFunc_ReplaceLoopBySignature callback.
        let request = LoopRequest {
            dtypes: &context.dtypes,
            aligned: true,
            steps: &vec![None; f.nargs()],
        };
        let bound = (method.bind)(method, &request)?;
        // SAFETY: the arrays are valid for the selected signature.
        unsafe {
            bound.call(
                method,
                &context.dtypes,
                std::slice::from_raw_parts(args, f.nargs()),
                std::slice::from_raw_parts(dims, 1 + nd),
                std::slice::from_raw_parts(steps, f.nargs() + ns),
            )
        }
    }));
    match result {
        Ok(Ok(())) => (),
        Ok(Err(err)) => Python::attach(|py| crate::support::to_pyerr(err).restore(py)),
        Err(_) => Python::attach(|py| {
            pyo3::exceptions::PyRuntimeError::new_err("ufunc kernel panicked").restore(py)
        }),
    }
}

/// Resolve a legacy loop directly. A call through ufunc->type_resolver does
/// not run the newer ArrayMethod promotion and dispatch machinery. Slot 39
/// always runs the default linear search, even for e.g. np.add.
pub(crate) unsafe extern "C" fn resolve<const DEFAULT: bool>(
    obj: *mut UfuncObject,
    casting: c_int,
    operands: *const *mut ffi::PyObject,
    signature: *mut ffi::PyObject,
    output: *mut *mut ffi::PyObject,
) -> c_int {
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use rustynumpy_core::ufunc::{TypeResolver, dispatch::OperandType, resolvers};

    crate::capi::boundary(-1, |py| {
        let slf = crate::capi::object(py, obj.cast())?.cast_into::<PyUfunc>()?;
        let f = slf.ufunc();
        if operands.is_null() || output.is_null() {
            return Err(PyValueError::new_err("missing type resolution arguments"));
        }
        // SAFETY: the caller supplies nargs operand and output slots. The
        // array references stay alive even if signature processing calls Python.
        let operands = unsafe { std::slice::from_raw_parts(operands, f.nargs()) };
        let arrays = operands
            .iter()
            .map(|&ptr| {
                crate::capi::optional(py, ptr)
                    .map(|a| a.cast_into::<PyArray>())
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut given = Vec::with_capacity(f.nargs());
        for (i, arg) in arrays.iter().enumerate() {
            if i < f.nin && arg.is_none() && !(i == 0 && f.nin == 2) {
                return Err(PyTypeError::new_err("missing input array"));
            }
            given.push(arg.as_ref().map(|a| {
                let mut operand = OperandType::new(a.dtype());
                // NPY_ARRAY_WAS_PYTHON_* in arrayobject.h.
                operand.class = match (a.flags().0 >> 28) & 7 {
                    4 => DTypeClass::PyInt,
                    2 => DTypeClass::PyFloat,
                    1 => DTypeClass::PyComplex,
                    _ => operand.class,
                };
                operand
            }));
        }
        let fixed = if let Some(signature) = crate::capi::optional(py, signature) {
            let tuple = signature.cast_exact::<PyTuple>()?;
            if tuple.len() != f.nargs() {
                return Err(PyValueError::new_err("invalid type tuple length"));
            }
            let mut types = Vec::with_capacity(f.nargs());
            for item in tuple.iter() {
                types.push(if item.is_none() {
                    None
                } else {
                    Some(item.cast::<PyDescr>()?.dtype().num())
                });
            }
            Some(types)
        } else {
            None
        };
        let resolver = if DEFAULT {
            TypeResolver::Default
        } else {
            f.resolver
        };
        let result = resolvers::resolve_with(
            f,
            resolver,
            crate::capi::casting(casting)?,
            &given,
            fixed.as_deref(),
        )
        .or_raise_for(&slf)?;
        for (i, dt) in result.iter().enumerate() {
            // SAFETY: one owned reference for each output slot.
            unsafe {
                output.add(i).write(PyDescr::from_dtype(py, dt).into_ptr());
            }
        }
        Ok(0)
    })
}
