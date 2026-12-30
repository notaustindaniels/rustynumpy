//! Static Python method definitions. One C callable per intrinsic,
//! shared by all targets. The bound module identifies the register width.

use super::vector::Kind::{self, *};
use super::{Call, Op, targets};
use crate::prelude::*;
use crate::support::slots;
use pyo3::exceptions::PyRuntimeError;

struct Signature {
    name: &'static str,
    op: Op,
    kind: Kind,
    source: Kind,
}

#[inline(never)]
fn invoke<'py>(
    py: Python<'py>,
    module: *mut ffi::PyObject,
    args: &Bound<'py, PyTuple>,
    sig: &Signature,
) -> PyResult<Obj<'py>> {
    let target = targets()
        .iter()
        .find(|t| t.module.get(py).is_some_and(|m| m.as_ptr() == module))
        .ok_or_else(|| PyRuntimeError::new_err("unknown SIMD target"))?;
    Call {
        py,
        target,
        args: args.as_slice(),
        name: sig.name,
        op: sig.op,
        kind: sig.kind,
        source: sig.source,
    }
    .run()
}

pub(super) fn install(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let mut table = Vec::with_capacity(808);

    macro_rules! method {
        ($name:expr, $op:ident, $k:ident, $from:ident) => {
            table.push(ffi::PyMethodDef {
                ml_name: concat!($name, "\0").as_ptr().cast(),
                ml_meth: ffi::PyMethodDefPointer {
                    PyCFunction: slots::trampoline!(
                        binaryfunc,
                        |py,
                         slf: *mut ffi::PyObject,
                         args: *mut ffi::PyObject|
                         -> *mut ffi::PyObject {
                            const SIG: Signature = Signature {
                                name: $name,
                                op: Op::$op,
                                kind: $k,
                                source: $from,
                            };
                            // SAFETY: METH_VARARGS passes a live tuple.
                            let args = unsafe { slots::borrow_as::<PyTuple>(py, &args) };
                            invoke(py, slf, args, &SIG).map(Bound::into_ptr)
                        }
                    ),
                },
                ml_flags: ffi::METH_VARARGS,
                ml_doc: std::ptr::null(),
            });
        };
    }
    macro_rules! group {
        ($k:ident, $s:literal; $($op:ident),+ $(,)?) => {
            $(method!(concat!(stringify!($op), "_", $s), $op, $k, $k);)+
        };
    }
    macro_rules! numeric {
        ($k:ident, $s:literal) => {
            group!($k, $s;
                zero, setall, set, setf, extract0,
                load, loada, loads, loadl, store, storea, stores, storel, storeh,
                combinel, combineh, combine, zip, unzip,
                add, sub, cmpeq, cmpneq, select,
            );
            method!(concat!("load_", $s, "x2"), loadx2, $k, $k);
            method!(concat!("store_", $s, "x2"), storex2, $k, $k);
            method!(concat!("reinterpret_", $s, "_u8"), reinterpret, $k, U8);
            method!(concat!("reinterpret_", $s, "_u16"), reinterpret, $k, U16);
            method!(concat!("reinterpret_", $s, "_u32"), reinterpret, $k, U32);
            method!(concat!("reinterpret_", $s, "_u64"), reinterpret, $k, U64);
            method!(concat!("reinterpret_", $s, "_s8"), reinterpret, $k, S8);
            method!(concat!("reinterpret_", $s, "_s16"), reinterpret, $k, S16);
            method!(concat!("reinterpret_", $s, "_s32"), reinterpret, $k, S32);
            method!(concat!("reinterpret_", $s, "_s64"), reinterpret, $k, S64);
            method!(concat!("reinterpret_", $s, "_f32"), reinterpret, $k, F32);
            method!(concat!("reinterpret_", $s, "_f64"), reinterpret, $k, F64);
        };
    }
    macro_rules! wide {
        ($k:ident, $s:literal, $lut:ident) => {
            group!($k, $s; $lut, permi128,
                load_till, load_tillz, load2_till, load2_tillz,
                loadn, loadn_till, loadn_tillz, loadn2, loadn2_till, loadn2_tillz,
                store_till, store2_till, storen, storen_till, storen2, storen2_till,
            );
        };
    }

    method!("cleanup", cleanup, U8, U8);
    numeric!(U8, "u8");
    numeric!(U16, "u16");
    numeric!(U32, "u32");
    numeric!(U64, "u64");
    numeric!(S8, "s8");
    numeric!(S16, "s16");
    numeric!(S32, "s32");
    numeric!(S64, "s64");
    numeric!(F32, "f32");
    numeric!(F64, "f64");
    wide!(U32, "u32", lut32);
    wide!(S32, "s32", lut32);
    wide!(F32, "f32", lut32);
    wide!(U64, "u64", lut16);
    wide!(S64, "s64", lut16);
    wide!(F64, "f64", lut16);
    group!(U8,"u8"; rev64);
    group!(S8,"s8"; rev64);
    group!(U16,"u16"; rev64);
    group!(S16,"s16"; rev64);
    group!(U32,"u32"; rev64);
    group!(S32,"s32"; rev64);
    group!(F32,"f32"; rev64);

    table.push(ffi::PyMethodDef::zeroed());
    // SAFETY: all names are static. CPython borrows this null-terminated
    // method table for the lifetime of the module's functions.
    let defs = Box::leak(table.into_boxed_slice());
    if unsafe { ffi::PyModule_AddFunctions(module.as_ptr(), defs.as_mut_ptr()) } < 0 {
        return Err(PyErr::fetch(module.py()));
    }
    Ok(())
}
