//! The scalar type objects (`scalartypes.c.src`).

use super::*;
use crate::support::leak_table;
use pyo3::sync::PyOnceLock;
use std::ptr::null_mut;

static BOOLS: PyOnceLock<[Py<PyAny>; 2]> = PyOnceLock::new();

/// `np.True_` or `np.False_`, the only two instances of `np.bool`.
pub fn bool_singleton(py: Python<'_>, value: bool) -> Obj<'_> {
    BOOLS.get(py).expect("created at import")[value as usize]
        .bind(py)
        .clone()
}

unsafe fn generic_dealloc(_py: Python<'_>, ptr: *mut ffi::PyObject) {
    // SAFETY: numeric scalars own nothing but their own memory.
    unsafe {
        let free = (*ffi::Py_TYPE(ptr)).tp_free.expect("types have tp_free");
        free(ptr.cast());
    }
}

unsafe fn void_dealloc(py: Python<'_>, ptr: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone; owned data is released once.
    unsafe {
        let void = ptr.cast::<VoidScalarObject>();
        crate::array::buffer::release_info((*void).buffer_info);
        if (*void).flags & ArrayFlags::OWNDATA.0 != 0 && !(*void).obval.is_null() {
            let descr = Borrowed::from_ptr(py, (*void).descr).cast_unchecked::<PyDescr>();
            rustynumpy_core::refs::clear_strided(descr.dtype(), (*void).obval, 0, 1);
            libc::free((*void).obval.cast());
        }
        ffi::Py_XDECREF((*void).descr);
        drop(Pinned::from_ptr(py, (*void).base));
        let free = (*ffi::Py_TYPE(ptr)).tp_free.expect("types have tp_free");
        free(ptr.cast());
    }
}

unsafe fn unicode_dealloc(_py: Python<'_>, ptr: *mut ffi::PyObject) {
    // SAFETY: frees the buffers of the subclass, then lets `str` do the rest.
    unsafe {
        let obj = ptr.cast::<UnicodeScalarObject>();
        ffi::PyMem_Free((*obj).obval.cast());
        ffi::PyMem_Free((*obj).buffer_fmt.cast());
        (ffi::PyUnicode_Type.tp_dealloc.expect("str has tp_dealloc"))(ptr);
    }
}

/// Element sizes in the scalar objects.
fn basicsize(num: TypeNum) -> usize {
    match num {
        TypeNum::Datetime | TypeNum::Timedelta => size_of::<DatetimeScalarObject>(),
        TypeNum::Unicode => size_of::<UnicodeScalarObject>(),
        TypeNum::Void => size_of::<VoidScalarObject>(),
        TypeNum::Object => size_of::<ObjectScalarObject>(),
        // Larger than that of `bytes`, which leaves out the padding.
        TypeNum::String => size_of::<ffi::PyBytesObject>(),
        _ => (size_of::<ffi::PyObject>() + num.itemsize())
            .next_multiple_of(align_of::<ffi::PyObject>()),
    }
}

pub(super) fn init(py: Python<'_>) -> PyResult<()> {
    use ffi::{Py_TPFLAGS_BASETYPE, Py_TPFLAGS_DEFAULT};
    let header = size_of::<ffi::PyObject>();
    // SAFETY: runs once per process; slots match the struct layouts, and every
    // base is ready before the types derived from it.
    unsafe {
        GENERIC.ready(py, qualified!(".generic"), header, |t| {
            t.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
            t.tp_dealloc = Some(slot!(dealloc generic_dealloc));
            t.tp_richcompare = Some(slot!(richcompare PyAny, methods::richcompare));
            t.tp_as_number = leak_table([math::generic_table()]);
            t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                mp_subscript: Some(slot!(subscript PyAny, methods::subscript)),
                ..std::mem::zeroed()
            }]);
            t.tp_as_buffer = leak_table([ffi::PyBufferProcs {
                bf_getbuffer: Some(slot!(getbuffer PyAny, crate::array::buffer::scalar_getbuffer)),
                bf_releasebuffer: None,
            }]);
            t.tp_methods = methods::generic_methods();
            t.tp_getset = methods::generic_getset();
        })?;
        let abstract_types = [
            (&NUMBER, qualified!(".number"), &GENERIC),
            (&INTEGER, qualified!(".integer"), &NUMBER),
            (&SIGNED_INTEGER, qualified!(".signedinteger"), &INTEGER),
            (&UNSIGNED_INTEGER, qualified!(".unsignedinteger"), &INTEGER),
            (&INEXACT, qualified!(".inexact"), &NUMBER),
            (&FLOATING, qualified!(".floating"), &INEXACT),
            (&COMPLEX_FLOATING, qualified!(".complexfloating"), &INEXACT),
            (&FLEXIBLE, qualified!(".flexible"), &GENERIC),
            (&CHARACTER, qualified!(".character"), &FLEXIBLE),
        ];
        for (ty, name, base) in abstract_types {
            ty.ready(py, name, header, |t| {
                t.tp_base = base.as_ptr();
                // `flexible` is the one abstract type that cannot be subclassed.
                t.tp_flags = Py_TPFLAGS_DEFAULT
                    | if std::ptr::eq(ty, &FLEXIBLE) {
                        0
                    } else {
                        Py_TPFLAGS_BASETYPE
                    };
                if std::ptr::eq(ty, &NUMBER) {
                    t.tp_methods = methods::number_methods();
                } else if std::ptr::eq(ty, &INTEGER) {
                    t.tp_methods = methods::integer_methods();
                    t.tp_getset = methods::integer_getset();
                } else if std::ptr::eq(ty, &FLOATING) {
                    t.tp_methods = methods::floating_methods();
                }
            })?;
        }
        for (i, ty) in TYPES.iter().enumerate() {
            let num = TypeNum::ALL[i];
            let name = format!("{}.{}\0", package!(), num.scalar_name());
            let name: &'static str = Box::leak(name.into_boxed_str());
            let base = match num {
                TypeNum::Timedelta => &SIGNED_INTEGER,
                TypeNum::Datetime | TypeNum::Bool | TypeNum::Object => &GENERIC,
                TypeNum::Void => &FLEXIBLE,
                TypeNum::String | TypeNum::Unicode => &CHARACTER,
                _ if num.is_unsigned() => &UNSIGNED_INTEGER,
                _ if num.is_integer() => &SIGNED_INTEGER,
                _ if num.is_float() => &FLOATING,
                _ => &COMPLEX_FLOATING,
            };
            let python_base = match num {
                TypeNum::Double => &raw mut ffi::PyFloat_Type,
                TypeNum::CDouble => &raw mut ffi::PyComplex_Type,
                TypeNum::String => &raw mut ffi::PyBytes_Type,
                TypeNum::Unicode => &raw mut ffi::PyUnicode_Type,
                _ => null_mut(),
            };
            // The Python base comes first for the string types, last for numbers.
            let bases = match (python_base.is_null(), num.is_string()) {
                (true, _) => null_mut(),
                (false, true) => ffi::PyTuple_Pack(2, python_base, base.as_ptr()),
                (false, false) => ffi::PyTuple_Pack(2, base.as_ptr(), python_base),
            };
            ty.ready(py, name.as_ptr().cast(), basicsize(num), |t| {
                t.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
                t.tp_base = if num.is_string() {
                    python_base
                } else {
                    base.as_ptr()
                };
                t.tp_bases = bases;
                t.tp_new = Some(new::slot_for(num));
                t.tp_hash = methods::hash_slot(num);
                t.tp_repr = methods::repr_slot(num);
                t.tp_str = methods::str_slot(num);
                t.tp_richcompare = Some(math::richcompare_for(num));
                if num.is_string() {
                    // Strings behave like those of Python.
                    t.tp_hash = (*python_base).tp_hash;
                    t.tp_richcompare = (*python_base).tp_richcompare;
                }
                t.tp_methods = methods::methods_for(num);
                match num {
                    TypeNum::Void => {
                        t.tp_dealloc = Some(slot!(dealloc void_dealloc));
                        t.tp_getset = methods::void_getset();
                        t.tp_as_mapping = methods::void_mapping();
                        t.tp_as_sequence = methods::void_sequence();
                    }
                    TypeNum::Unicode => t.tp_dealloc = Some(slot!(dealloc unicode_dealloc)),
                    _ => {}
                }
                t.tp_as_number = math::table_for(num);
                if num != TypeNum::String {
                    t.tp_as_buffer = leak_table([ffi::PyBufferProcs {
                        bf_getbuffer: Some(
                            slot!(getbuffer PyAny, crate::array::buffer::scalar_getbuffer),
                        ),
                        bf_releasebuffer: None,
                    }]);
                }
            })?;
        }
        // The two bools are created once, bypassing `np.bool.__new__`.
        BOOLS.get_or_try_init(py, || -> PyResult<_> {
            // _PyArrayScalar_BoolValues is a C array of two objects, not
            // pointers. Keep both permanent references in BOOLS as before.
            let block =
                ffi::PyObject_Malloc(size_of::<[ScalarObject<u8>; 2]>()).cast::<ScalarObject<u8>>();
            if block.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            let make = |value: u8| {
                let ty = builtin_type(TypeNum::Bool).as_ptr();
                let ptr = block.add(value as usize);
                ffi::PyObject_Init(ptr.cast(), ty);
                (*ptr).obval = value;
                Bound::from_owned_ptr(py, ptr.cast()).unbind()
            };
            Ok([make(0), make(1)])
        })?;
    }
    Ok(())
}
