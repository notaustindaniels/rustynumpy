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
        ($k:ident, $s:literal, $b:ident, $bs:literal) => {
            group!($k, $s;
                zero, setall, set, setf, extract0,
                load, loada, loads, loadl, store, storea, stores, storel, storeh,
                combinel, combineh, combine, zip, unzip,
                add, sub, ifadd, ifsub, min, max, reduce_min, reduce_max,
                cmpeq, cmpneq, cmplt, cmple, cmpgt, cmpge, select,
                and, or, xor, not, any, all,
            );
            method!(concat!("cvt_", $s, "_", $bs), cvt, $k, $b);
            method!(concat!("cvt_", $bs, "_", $s), cvt, $b, $k);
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
    numeric!(U8, "u8", B8, "b8");
    numeric!(U16, "u16", B16, "b16");
    numeric!(U32, "u32", B32, "b32");
    numeric!(U64, "u64", B64, "b64");
    numeric!(S8, "s8", B8, "b8");
    numeric!(S16, "s16", B16, "b16");
    numeric!(S32, "s32", B32, "b32");
    numeric!(S64, "s64", B64, "b64");
    numeric!(F32, "f32", B32, "b32");
    numeric!(F64, "f64", B64, "b64");
    wide!(U32, "u32", lut32);
    wide!(S32, "s32", lut32);
    wide!(F32, "f32", lut32);
    wide!(U64, "u64", lut16);
    wide!(S64, "s64", lut16);
    wide!(F64, "f64", lut16);
    macro_rules! integer {
        ($k:ident, $s:literal; $($more:ident),*) => {
            group!($k, $s; divisor, divc, $($more),*);
        };
    }
    integer!(U8,"u8"; rev64, mul, adds, subs, andc, sumup);
    integer!(S8,"s8"; rev64, mul, adds, subs);
    integer!(U16,"u16"; rev64, mul, adds, subs, sumup, shl, shr, shli, shri);
    integer!(S16,"s16"; rev64, mul, adds, subs, shl, shr, shli, shri);
    integer!(U32,"u32"; rev64, mul, sum, shl, shr, shli, shri);
    integer!(S32,"s32"; rev64, mul, shl, shr, shli, shri);
    integer!(U64,"u64"; sum, shl, shr, shli, shri);
    integer!(S64,"s64"; shl, shr, shli, shri);

    macro_rules! floating {
        ($k:ident, $s:literal) => {
            group!($k, $s;
                mul, div, ifdiv, ifdivz, sum, abs, sqrt, square, recip, rint, ceil, floor, trunc, notnan,
                muladd, mulsub, nmuladd, nmulsub, muladdsub,
                maxp, maxn, minp, minn, reduce_maxp, reduce_maxn, reduce_minp, reduce_minn,
            );
            method!(concat!("round_s32_", $s), round, S32, $k);
        };
    }
    floating!(F32, "f32");
    floating!(F64, "f64");
    group!(F32,"f32"; rev64);
    group!(B8,"b8"; and, or, xor, not, any, all, tobits, andc, orc, xnor);
    group!(B16,"b16"; and, or, xor, not, any, all, tobits);
    group!(B32,"b32"; and, or, xor, not, any, all, tobits);
    group!(B64,"b64"; and, or, xor, not, any, all, tobits);
    method!("pack_b8_b16", pack, B8, B16);
    method!("pack_b8_b32", pack, B8, B32);
    method!("pack_b8_b64", pack, B8, B64);
    method!("expand_u16_u8", expand, U16, U8);
    method!("expand_u32_u16", expand, U32, U16);

    table.push(ffi::PyMethodDef::zeroed());
    // SAFETY: all names are static. CPython borrows this null-terminated
    // method table for the lifetime of the module's functions.
    let defs = Box::leak(table.into_boxed_slice());
    if unsafe { ffi::PyModule_AddFunctions(module.as_ptr(), defs.as_mut_ptr()) } < 0 {
        return Err(PyErr::fetch(module.py()));
    }
    Ok(())
}
