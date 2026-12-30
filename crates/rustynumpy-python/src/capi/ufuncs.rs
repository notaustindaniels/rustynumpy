//! Creating ufuncs from legacy extension loops (ufunc_object.c).

use super::*;
use crate::ufunc::UfuncMethods;
use crate::ufunc::abi::{GenericFunction, UfuncObject};
use rustynumpy_core::math::fpstatus::{self, FpFlags};
use rustynumpy_core::object::HostObject;
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopData, LoopFn, Ufunc};
use std::sync::Arc;

pub(super) fn install(u: &mut [Ptr]) {
    slots!(u, 1 => from_func, 2 => register_type,
        27 => clear_fp, 28 => get_fp, 30 => replace_loop, 31 => with_signature, 39 => ufunc::abi::resolve::<true>,
        40 => validate, 41 => register_descr, 42 => with_identity, 46 => give_fp);
}

struct ForeignLoop {
    function: GenericFunction,
    data: Ptr,
}

// SAFETY: a registered NumPy loop and its data live as long as the
// registering extension and follow the thread-safety rules of the C API.
// Only the foreign function interprets its opaque pointer.
unsafe impl Send for ForeignLoop {}
unsafe impl Sync for ForeignLoop {}

unsafe fn run(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> rustynumpy_core::Result<()> {
    let info = ctx
        .data
        .and_then(|d| d.downcast_ref::<ForeignLoop>())
        .expect("foreign loop");
    // C loops may advance pointers in the args vector themselves.
    let mut pointers = SmallVec::<[*mut u8; 8]>::from_slice(args);
    // SAFETY: the engine resolved the registered signature and has
    // buffered any necessary casts. Generalized loops also receive the
    // core dimension sizes and strides after the outer dimension.
    unsafe {
        (info.function)(
            pointers.as_mut_ptr(),
            dims.as_ptr(),
            steps.as_ptr(),
            info.data,
        );
        if ffi::PyGILState_Check() != 0 && !ffi::PyErr_Occurred().is_null() {
            return Err(crate::support::foreign(PyErr::fetch(
                Python::assume_attached(),
            )));
        }
    }
    Ok(())
}

fn info(function: GenericFunction, data: Ptr) -> Option<LoopData> {
    Some(Arc::new(ForeignLoop { function, data }))
}

fn create(
    py: Python<'_>,
    funcs: *mut GenericFunction,
    data: *mut Ptr,
    types: *const c_char,
    ntypes: c_int,
    nin: c_int,
    nout: c_int,
    identity: c_int,
    name: *const c_char,
    doc: *const c_char,
    signature: *const c_char,
    identity_value: Object,
) -> PyResult<Object> {
    if nin < 0 || nout < 0 || ntypes < 0 || (ntypes != 0 && (types.is_null() || funcs.is_null())) {
        return Err(PyValueError::new_err("invalid ufunc arguments"));
    }
    let name = if name.is_null() {
        "?".to_string()
    } else {
        text(name)?
    };
    let mut f = Ufunc::new(name, nin as usize, nout as usize).or_raise()?;
    if !signature.is_null() {
        f = f.with_signature(&text(signature)?).or_raise()?;
    }
    f.identity = match identity {
        0 => Identity::Zero,
        1 => Identity::One,
        2 => Identity::MinusOne,
        -1 => Identity::None,
        -2 => Identity::ReorderableNone,
        -3 => {
            let value = object(py, identity_value)?;
            // SAFETY: hand the new reference to the ufunc.
            Identity::Object(unsafe { HostObject::from_owned(value.into_ptr().cast()) })
        }
        _ => return Err(PyValueError::new_err("Invalid identity flag")),
    };
    for i in 0..ntypes as usize {
        // SAFETY: one function and one nargs-wide signature per loop.
        // Type numbers are bytes regardless of whether C char is signed.
        let row = unsafe { slice(types.cast::<u8>().add(i * f.nargs()), f.nargs()) };
        let nums = row
            .iter()
            .map(|&code| num(i32::from(code)))
            .collect::<PyResult<Vec<_>>>()?;
        let function = unsafe { *funcs.add(i) };
        let data = if data.is_null() {
            null_mut()
        } else {
            unsafe { *data.add(i) }
        };
        // SAFETY: caller guarantees the loop implements the advertised signature.
        unsafe {
            f.add_loop(&nums, LoopFn::Strided(run), info(function, data));
        }
    }
    let doc = (!doc.is_null()).then(|| text(doc)).transpose()?;
    let obj = ufunc::with_doc(py, Arc::new(f), doc.as_deref())?;
    // SAFETY: NumPy exposes the original extension's function and data
    // pointers. The extension is responsible for their lifetime.
    unsafe {
        let ptr = obj.as_ptr().cast::<UfuncObject>();
        (*ptr).functions = funcs;
        (*ptr).data = data;
        (*ptr).types = types;
        (*ptr).identity = identity;
        if identity != -3 {
            (*ptr).identity_value = null_mut();
        }
    }
    Ok(obj.into_ptr())
}

unsafe extern "C" fn from_func(
    funcs: *mut GenericFunction,
    data: *mut Ptr,
    types: *const c_char,
    ntypes: c_int,
    nin: c_int,
    nout: c_int,
    identity: c_int,
    name: *const c_char,
    doc: *const c_char,
    _unused: c_int,
) -> Object {
    boundary(null_mut(), |py| {
        create(
            py,
            funcs,
            data,
            types,
            ntypes,
            nin,
            nout,
            identity,
            name,
            doc,
            std::ptr::null(),
            null_mut(),
        )
    })
}
unsafe extern "C" fn with_signature(
    funcs: *mut GenericFunction,
    data: *mut Ptr,
    types: *const c_char,
    ntypes: c_int,
    nin: c_int,
    nout: c_int,
    identity: c_int,
    name: *const c_char,
    doc: *const c_char,
    _unused: c_int,
    signature: *const c_char,
) -> Object {
    boundary(null_mut(), |py| {
        create(
            py,
            funcs,
            data,
            types,
            ntypes,
            nin,
            nout,
            identity,
            name,
            doc,
            signature,
            null_mut(),
        )
    })
}
unsafe extern "C" fn with_identity(
    funcs: *mut GenericFunction,
    data: *mut Ptr,
    types: *const c_char,
    ntypes: c_int,
    nin: c_int,
    nout: c_int,
    identity: c_int,
    name: *const c_char,
    doc: *const c_char,
    _unused: c_int,
    signature: *const c_char,
    identity_value: Object,
) -> Object {
    boundary(null_mut(), |py| {
        create(
            py,
            funcs,
            data,
            types,
            ntypes,
            nin,
            nout,
            identity,
            name,
            doc,
            signature,
            identity_value,
        )
    })
}
unsafe extern "C" fn register_type(
    obj: Object,
    id: c_int,
    func: GenericFunction,
    types: *const c_int,
    data: Ptr,
) -> c_int {
    boundary(-1, |py| {
        let owner = object(py, obj)?.cast_into::<ufunc::PyUfunc>()?;
        let f = owner.ufunc();
        let main = num(id)?;
        let types = if types.is_null() {
            vec![main; f.nargs()]
        } else {
            unsafe { slice(types, f.nargs()) }
                .iter()
                .copied()
                .map(num)
                .collect::<PyResult<_>>()?
        };
        unsafe {
            f.register_loop(main, &types, LoopFn::Strided(run), info(func, data))
                .or_raise()?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn register_descr(
    obj: Object,
    dtype: Object,
    func: GenericFunction,
    types: *const Object,
    data: Ptr,
) -> c_int {
    boundary(-1, |py| {
        let owner = object(py, obj)?.cast_into::<ufunc::PyUfunc>()?;
        let f = owner.ufunc();
        let types = if types.is_null() {
            vec![descr(py, dtype)?.dtype().clone(); f.nargs()]
        } else {
            unsafe { slice(types, f.nargs()) }
                .iter()
                .map(|&p| Ok(descr(py, p)?.dtype().clone()))
                .collect::<PyResult<_>>()?
        };
        unsafe {
            f.add_structured_loop(&types, LoopFn::Strided(run), info(func, data))
                .or_raise()?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn give_fp(name: *const c_char, flags: c_int) -> c_int {
    boundary(-1, |py| {
        ufunc::extobj::handle_errors(py, &text(name)?, FpFlags(flags as u32))?;
        Ok(0)
    })
}

extern "C" fn clear_fp() {
    fpstatus::clear();
}
extern "C" fn get_fp() -> c_int {
    fpstatus::take().0 as i32
}

unsafe extern "C" fn replace_loop(
    obj: Object,
    function: GenericFunction,
    signature: *const c_int,
    old: *mut GenericFunction,
) -> c_int {
    boundary(-1, |py| {
        let owner = object(py, obj)?.cast_into::<ufunc::PyUfunc>()?;
        let f = owner.ufunc();
        let ptr = obj.cast::<UfuncObject>();
        // SAFETY: the caller supplies nargs type numbers and either a
        // writable output slot or NULL. The ufunc owns its callback table.
        unsafe {
            let sig = slice(signature, f.nargs());
            for i in 0..(*ptr).ntypes as usize {
                let row = slice((*ptr).types.cast::<u8>().add(i * f.nargs()), f.nargs());
                if !row.iter().copied().map(i32::from).eq(sig.iter().copied()) {
                    continue;
                }
                let types = sig.iter().copied().map(num).collect::<PyResult<Vec<_>>>()?;
                let data = if (*ptr).data.is_null() {
                    null_mut()
                } else {
                    *(*ptr).data.add(i)
                };
                if !f.replace_loop_with_data(&types, LoopFn::Strided(run), info(function, data)) {
                    return Ok(-1);
                }
                let prev = (*ptr).functions.add(i).replace(function);
                if !old.is_null() {
                    old.write(prev);
                }
                return Ok(0);
            }
        }
        Ok(-1)
    })
}

unsafe extern "C" fn validate(
    obj: Object,
    rule: c_int,
    operands: *const Object,
    dtypes: *const Object,
) -> c_int {
    use rustynumpy_core::ufunc::{dispatch::OperandType, resolvers::validate_casting};
    boundary(-1, |py| {
        let owner = object(py, obj)?.cast_into::<ufunc::PyUfunc>()?;
        let f = owner.ufunc();
        // SAFETY: both vectors contain nargs entries. Output operands may be NULL.
        let operands = unsafe { slice(operands, f.nargs()) };
        let dtypes = unsafe { slice(dtypes, f.nargs()) }
            .iter()
            .map(|&d| Ok(descr(py, d)?.dtype().clone()))
            .collect::<PyResult<Vec<_>>>()?;
        let actual = operands
            .iter()
            .map(|&a| {
                if a.is_null() {
                    Ok(None)
                } else {
                    Ok(Some(array(py, a)?.dtype().clone()))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inputs = actual[..f.nin]
            .iter()
            .map(|o| o.as_ref().map(OperandType::new).ok_or_else(null_error))
            .collect::<PyResult<Vec<_>>>()?;
        let outputs = actual[f.nin..]
            .iter()
            .map(|o| o.as_ref().map(OperandType::new))
            .collect::<Vec<_>>();
        validate_casting(f, casting(rule)?, &inputs, &outputs, &dtypes).or_raise_for(&owner)?;
        Ok(0)
    })
}
