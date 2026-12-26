//! Macros that adapt Rust functions to the C function pointers in type slots,
//! method tables and attribute tables.
//!
//! Every adapter goes through PyO3's trampolines, which catch panics and turn
//! `Err` into a raised exception.

use crate::prelude::Obj;
use pyo3::exceptions::PyAttributeError;
use pyo3::ffi;
use pyo3::prelude::*;

/// Moves a table to the heap for the life of the process. The tables must be
/// writable: `PyType_Ready` fills inherited slots in and `add_docstring` sets
/// the documentation pointers.
pub fn leak_table<T, const N: usize>(items: [T; N]) -> *mut T {
    Box::leak(Box::new(items)).as_mut_ptr()
}

pub fn as_getter(function: ffi::binaryfunc) -> ffi::getter {
    // SAFETY: the types differ only in what the last pointer points to.
    unsafe { std::mem::transmute::<ffi::binaryfunc, ffi::getter>(function) }
}

pub fn as_setter(function: ffi::setattrofunc) -> ffi::setter {
    // SAFETY: the types differ only in what the last pointer points to.
    unsafe { std::mem::transmute::<ffi::setattrofunc, ffi::setter>(function) }
}

pub fn as_vectorcall(function: ffi::PyCFunctionFastWithKeywords) -> ffi::vectorcallfunc {
    // SAFETY: the types differ only in the signedness of the count.
    unsafe {
        std::mem::transmute::<ffi::PyCFunctionFastWithKeywords, ffi::vectorcallfunc>(function)
    }
}

/// Defines an `extern "C"` function of one of PyO3's trampoline kinds. It counts as a running call
/// while it lasts, see [`calls`](super::calls).
macro_rules! trampoline {
    ($kind:ident, |$py:ident $(, $arg:ident: $ty:ty)*| -> $ret:ty $body:block) => {
        $crate::support::slots::uncounted_trampoline!(
            $kind,
            |$py $(, $arg: $ty)*| -> $ret {
                let _call = $crate::support::CALLS.begin();
                $body
            }
        )
    };
}
pub(crate) use trampoline;

/// The same for functions that only call other functions, and never use parts of arrays or dtypes.
macro_rules! uncounted_trampoline {
    ($kind:ident, |$py:ident $(, $arg:ident: $ty:ty)*| -> $ret:ty $body:block) => {{
        unsafe fn inner<'py>(
            $py: pyo3::Python<'py>
            $(, $arg: $ty)*
        ) -> pyo3::PyResult<$ret> {
            $body
        }
        pyo3::impl_::trampoline::get_trampoline_function!($kind, inner)
    }};
}
pub(crate) use uncounted_trampoline;

/// Views a raw object pointer as `&Bound<T>`. Only for the adapters below:
/// CPython passes live objects, and slot functions only see instances of the
/// type they were installed on.
///
/// # Safety
/// `ptr` must be a live object of type `T`.
#[inline(always)]
pub unsafe fn borrow_as<'a, 'py, T>(
    py: Python<'py>,
    ptr: &'a *mut ffi::PyObject,
) -> &'a Bound<'py, T> {
    // SAFETY: guaranteed by the caller.
    unsafe { Bound::ref_from_ptr(py, ptr).cast_unchecked() }
}

/// `fn(&Bound<T>, &Args) -> PyResult<Obj>` as a method definition.
macro_rules! method_def {
    ($ty:ty, $name:literal, $func:path) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunctionFastWithKeywords: $crate::support::slots::trampoline!(
                    fastcall_cfunction_with_keywords,
                    |py,
                     slf: *mut pyo3::ffi::PyObject,
                     args: *const *mut pyo3::ffi::PyObject,
                     nargs: isize,
                     names: *mut pyo3::ffi::PyObject|
                     -> *mut pyo3::ffi::PyObject {
                        let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                        // SAFETY: called with the fastcall convention.
                        let args =
                            unsafe { $crate::support::Args::from_fastcall(py, args, nargs, names) };
                        $func(slf, &args).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_FASTCALL | pyo3::ffi::METH_KEYWORDS,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use method_def;

/// The same for a method without keyword arguments. If there are any, CPython complains. As in
/// NumPy, this is a `METH_VARARGS` function, whose name in the message has a class in front only
/// if the method was looked up in the class.
macro_rules! positional_method_def {
    ($ty:ty, $name:literal, $func:path) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunction: $crate::support::slots::trampoline!(
                    binaryfunc,
                    |py,
                     slf: *mut pyo3::ffi::PyObject,
                     args: *mut pyo3::ffi::PyObject|
                     -> *mut pyo3::ffi::PyObject {
                        let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                        // SAFETY: the arguments are a tuple.
                        let args = unsafe {
                            $crate::support::slots::borrow_as::<pyo3::types::PyTuple>(py, &args)
                        };
                        let args = pyo3::types::PyTupleMethods::as_slice(args);
                        let args = $crate::support::Args::from_slice(py, args);
                        $func(slf, &args).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_VARARGS,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use positional_method_def;

/// `fn(&Bound<T>, &Obj) -> PyResult<Obj>` as the definition of a method with one argument.
macro_rules! one_method_def {
    ($ty:ty, $name:literal, $func:path, $flags:expr) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunction: $crate::support::slots::trampoline!(
                    binaryfunc,
                    |py,
                     slf: *mut pyo3::ffi::PyObject,
                     arg: *mut pyo3::ffi::PyObject|
                     -> *mut pyo3::ffi::PyObject {
                        let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                        let arg =
                            unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &arg) };
                        $func(slf, arg).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_O | $flags,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use one_method_def;

/// `fn(&Bound<T>) -> PyResult<Obj>` as the definition of a method without arguments. If there
/// are any, CPython complains.
macro_rules! noargs_def {
    ($ty:ty, $name:literal, $func:path) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunction: $crate::support::slots::trampoline!(
                    noargs,
                    |py, slf: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
                        let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                        $func(slf).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_NOARGS,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use noargs_def;

/// A `tp_methods` table:
/// `methods!(PyArray { "reshape" => methods::reshape, })`.
/// Every function is `fn(&Bound<T>, &Args) -> PyResult<Bound<PyAny>>`. Those after `positional`
/// have no keyword arguments, those after `one` are called with a single object, and those after
/// `none` without arguments. The ones after `class` receive the type instead of an instance, and
/// a single object.
macro_rules! methods {
    ($ty:ty { $($name:literal => $func:path),* $(,)? }
     $(positional { $($pname:literal => $pfunc:path),* $(,)? })?
     $(one { $($oname:literal => $ofunc:path),* $(,)? })?
     $(none { $($nname:literal => $nfunc:path),* $(,)? })?
     $(class { $($cname:literal => $cfunc:path),* $(,)? })?) => {
        $crate::support::leak_table([
            $($crate::support::slots::method_def!($ty, $name, $func),)*
            $($($crate::support::slots::positional_method_def!($ty, $pname, $pfunc),)*)?
            $($($crate::support::slots::one_method_def!($ty, $oname, $ofunc, 0),)*)?
            $($($crate::support::slots::noargs_def!($ty, $nname, $nfunc),)*)?
            $($($crate::support::slots::one_method_def!(pyo3::types::PyType, $cname, $cfunc, pyo3::ffi::METH_CLASS),)*)?
            pyo3::ffi::PyMethodDef::zeroed(),
        ])
    };
}
pub(crate) use methods;

/// `fn(Python, &Args) -> PyResult<Obj>` as the definition of a module function.
macro_rules! function_def {
    ($name:literal, $func:path) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunctionFastWithKeywords: $crate::support::slots::trampoline!(
                    fastcall_cfunction_with_keywords,
                    |py,
                     _module: *mut pyo3::ffi::PyObject,
                     args: *const *mut pyo3::ffi::PyObject,
                     nargs: isize,
                     names: *mut pyo3::ffi::PyObject|
                     -> *mut pyo3::ffi::PyObject {
                        // SAFETY: called with the fastcall convention.
                        let args =
                            unsafe { $crate::support::Args::from_fastcall(py, args, nargs, names) };
                        $func(py, &args).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_FASTCALL | pyo3::ffi::METH_KEYWORDS,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use function_def;

/// The same for a function without keyword arguments. If there are any, CPython complains.
macro_rules! positional_def {
    ($name:literal, $func:path) => {{
        // PyO3 has nothing for this signature, but it differs only in the missing names.
        unsafe extern "C" fn call(
            module: *mut pyo3::ffi::PyObject,
            args: *mut *mut pyo3::ffi::PyObject,
            nargs: isize,
        ) -> *mut pyo3::ffi::PyObject {
            // SAFETY: called with the fastcall convention, which has null if there are no names.
            unsafe {
                ($crate::support::slots::function_def!($name, $func)
                    .ml_meth
                    .PyCFunctionFastWithKeywords)(
                    module, args, nargs, std::ptr::null_mut()
                )
            }
        }
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunctionFast: call,
            },
            ml_flags: pyo3::ffi::METH_FASTCALL,
            ml_doc: std::ptr::null(),
        }
    }};
}
pub(crate) use positional_def;

/// `fn(&Obj) -> PyResult<Obj>` as the definition of a module function with one argument.
macro_rules! one_def {
    ($name:literal, $func:path) => {
        pyo3::ffi::PyMethodDef {
            ml_name: concat!($name, "\0").as_ptr().cast(),
            ml_meth: pyo3::ffi::PyMethodDefPointer {
                PyCFunction: $crate::support::slots::trampoline!(
                    binaryfunc,
                    |py,
                     _module: *mut pyo3::ffi::PyObject,
                     arg: *mut pyo3::ffi::PyObject|
                     -> *mut pyo3::ffi::PyObject {
                        let arg =
                            unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &arg) };
                        $func(arg).map(pyo3::Bound::into_ptr)
                    }
                ),
            },
            ml_flags: pyo3::ffi::METH_O,
            ml_doc: std::ptr::null(),
        }
    };
}
pub(crate) use one_def;

/// Module functions: `functions!(module { "zeros" => creation::zeros, })`.
/// Every function is `fn(Python, &Args) -> PyResult<Bound<PyAny>>`. Those after `positional`
/// have no keyword arguments, those after `one` are called with a single object, and the ones
/// after `none` with the module.
macro_rules! functions {
    ($module:expr => { $($name:literal => $func:path),* $(,)? }
     $(positional { $($pname:literal => $pfunc:path),* $(,)? })?
     $(one { $($oname:literal => $ofunc:path),* $(,)? })?
     $(none { $($nname:literal => $nfunc:path),* $(,)? })?) => {{
        let module: &pyo3::Bound<'_, pyo3::types::PyModule> = $module;
        let table = $crate::support::leak_table([
            $($crate::support::slots::function_def!($name, $func),)*
            $($($crate::support::slots::positional_def!($pname, $pfunc),)*)?
            $($($crate::support::slots::one_def!($oname, $ofunc),)*)?
            $($($crate::support::slots::noargs_def!(pyo3::types::PyModule, $nname, $nfunc),)*)?
            pyo3::ffi::PyMethodDef::zeroed(),
        ]);
        // SAFETY: the table is null-terminated and lives forever.
        match unsafe { pyo3::ffi::PyModule_AddFunctions(module.as_ptr(), table) } {
            0 => Ok(()),
            _ => Err(pyo3::PyErr::fetch(module.py())),
        }
    }};
}
pub(crate) use functions;

/// A `tp_getset` table. Getters are `fn(&Bound<T>) -> PyResult<Bound<PyAny>>`,
/// setters `fn(&Bound<T>, Option<&Bound<PyAny>>) -> PyResult<()>` where `None`
/// means the attribute is being deleted:
/// `getset!(PyArray { "size" => getset::size, "shape" => getset::shape, set getset::set_shape; })`
macro_rules! getset {
    ($ty:ty { $($name:literal => $get:path $(, set $set:path)?;)* }) => {
        $crate::support::leak_table([
            $($crate::support::slots::getset_def!($ty, $name, $get $(, $set)?),)*
            pyo3::ffi::PyGetSetDef::default(),
        ])
    };
}
pub(crate) use getset;

macro_rules! getset_def {
    ($ty:ty, $name:literal, $get:path $(, $set:path)?) => {
        #[allow(unused_mut, unused_assignments)]
        {
            let mut set: Option<pyo3::ffi::setter> = None;
            $(
                let raw: pyo3::ffi::setattrofunc = $crate::support::slots::trampoline!(
                    setattrofunc,
                    |py, slf: *mut pyo3::ffi::PyObject, value: *mut pyo3::ffi::PyObject,
                     _closure: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
                        let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                        // SAFETY: null means deletion, otherwise a live object.
                        let value = unsafe { pyo3::Borrowed::from_ptr_or_opt(py, value) };
                        $set(slf, value.as_deref()).map(|()| 0)
                    }
                );
                set = Some($crate::support::slots::as_setter(raw));
            )?
            let get: pyo3::ffi::binaryfunc = $crate::support::slots::trampoline!(
                binaryfunc,
                |py, slf: *mut pyo3::ffi::PyObject, _closure: *mut pyo3::ffi::PyObject|
                 -> *mut pyo3::ffi::PyObject {
                    let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                    $get(slf).map(pyo3::Bound::into_ptr)
                }
            );
            pyo3::ffi::PyGetSetDef {
                name: concat!($name, "\0").as_ptr().cast(),
                get: Some($crate::support::slots::as_getter(get)),
                set,
                doc: std::ptr::null(),
                closure: std::ptr::null_mut(),
            }
        }
    };
}
pub(crate) use getset_def;

/// A setter that always refuses. Attributes that are members of C structs in NumPy have it,
/// because Python words the error differently for them.
pub fn readonly<T>(_: &T, _: Option<&Obj<'_>>) -> PyResult<()> {
    Err(PyAttributeError::new_err("readonly attribute"))
}

/// Adapts a Rust function to a type slot. The first word names the signature:
///
/// | word            | Rust function                                           | slots |
/// |-----------------|---------------------------------------------------------|-------|
/// | `unary`         | `fn(&Bound<T>) -> PyResult<Obj>`                         | `nb_negative`, `tp_iter`, `tp_repr`, `tp_str`, … |
/// | `next`          | `fn(&Bound<T>) -> PyResult<Option<Obj>>`                 | `tp_iternext` |
/// | `binary`        | `fn(&Obj, &Obj) -> PyResult<Obj>`                        | `nb_add`, … (either operand may be the instance) |
/// | `ternary`       | `fn(&Obj, &Obj, &Obj) -> PyResult<Obj>`                  | `nb_power` |
/// | `subscript`     | `fn(&Bound<T>, &Obj) -> PyResult<Obj>`                   | `mp_subscript`, `tp_getattro` |
/// | `assign`        | `fn(&Bound<T>, &Obj, Option<&Obj>) -> PyResult<()>`      | `mp_ass_subscript`, `tp_setattro` |
/// | `item`          | `fn(&Bound<T>, isize) -> PyResult<Obj>`                  | `sq_item` |
/// | `assign_item`   | `fn(&Bound<T>, isize, Option<&Obj>) -> PyResult<()>`     | `sq_ass_item` |
/// | `contains`      | `fn(&Bound<T>, &Obj) -> PyResult<bool>`                  | `sq_contains` |
/// | `len`           | `fn(&Bound<T>) -> PyResult<usize>`                       | `mp_length`, `sq_length` |
/// | `truth`         | `fn(&Bound<T>) -> PyResult<bool>`                        | `nb_bool` |
/// | `hash`          | `fn(&Bound<T>) -> PyResult<isize>`                       | `tp_hash` |
/// | `richcompare`   | `fn(&Bound<T>, &Obj, CompareOp) -> PyResult<Obj>`        | `tp_richcompare` |
/// | `new`           | `fn(&Bound<PyType>, &Args) -> PyResult<Obj>`             | `tp_new` |
/// | `init`          | `fn(&Bound<T>, &Args) -> PyResult<()>`                   | `tp_init` |
/// | `call`          | `fn(&Bound<T>, &Args) -> PyResult<Obj>`                  | `tp_call` |
/// | `vectorcall`    | `fn(&Bound<T>, &Args) -> PyResult<Obj>`                  | `vectorcallfunc` |
/// | `getbuffer`     | `unsafe fn(&Bound<T>, *mut Py_buffer, c_int) -> PyResult<()>` | `bf_getbuffer` |
/// | `dealloc`       | `unsafe fn(Python, *mut PyObject)`                       | `tp_dealloc` |
macro_rules! slot {
    (unary $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(unaryfunc, |py, slf: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            $f(slf).map(pyo3::Bound::into_ptr)
        })
    };
    (next $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(iternextfunc, |py, slf: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            Ok($f(slf)?.map_or(std::ptr::null_mut(), pyo3::Bound::into_ptr))
        })
    };
    (binary $f:expr) => {
        $crate::support::slots::trampoline!(binaryfunc, |py, a: *mut pyo3::ffi::PyObject, b: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let a = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &a) };
            let b = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &b) };
            $f(a, b).map(pyo3::Bound::into_ptr)
        })
    };
    (ternary $f:expr) => {
        $crate::support::slots::trampoline!(ternaryfunc, |py, a: *mut pyo3::ffi::PyObject, b: *mut pyo3::ffi::PyObject, c: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let a = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &a) };
            let b = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &b) };
            let c = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &c) };
            $f(a, b, c).map(pyo3::Bound::into_ptr)
        })
    };
    (subscript $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(binaryfunc, |py, slf: *mut pyo3::ffi::PyObject, key: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            let key = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &key) };
            $f(slf, key).map(pyo3::Bound::into_ptr)
        })
    };
    (assign $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(setattrofunc, |py, slf: *mut pyo3::ffi::PyObject, key: *mut pyo3::ffi::PyObject, value: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            let key = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &key) };
            // SAFETY: null means deletion, otherwise a live object.
            let value = unsafe { pyo3::Borrowed::from_ptr_or_opt(py, value) };
            $f(slf, key, value.as_deref()).map(|()| 0)
        })
    };
    (item $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(ssizeargfunc, |py, slf: *mut pyo3::ffi::PyObject, index: isize| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            $f(slf, index).map(pyo3::Bound::into_ptr)
        })
    };
    (assign_item $ty:ty, $f:expr) => {{
        // PyO3 has nothing for this signature, so the index travels as an object.
        unsafe extern "C" fn assign_item(
            slf: *mut pyo3::ffi::PyObject,
            index: isize,
            value: *mut pyo3::ffi::PyObject,
        ) -> std::ffi::c_int {
            fn assign<'py>(
                slf: &pyo3::Bound<'py, $ty>,
                index: &pyo3::Bound<'py, pyo3::PyAny>,
                value: Option<&pyo3::Bound<'py, pyo3::PyAny>>,
            ) -> pyo3::PyResult<()> {
                $f(slf, pyo3::types::PyAnyMethods::extract(index)?, value)
            }
            // SAFETY: called by the interpreter with live objects.
            unsafe {
                let index = pyo3::ffi::PyLong_FromSsize_t(index);
                if index.is_null() {
                    return -1;
                }
                let assign: pyo3::ffi::objobjargproc =
                    $crate::support::slots::slot!(assign $ty, assign);
                let result = assign(slf, index, value);
                pyo3::ffi::Py_DECREF(index);
                result
            }
        }
        assign_item
    }};
    (contains $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(objobjproc, |py, slf: *mut pyo3::ffi::PyObject, value: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            let value = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &value) };
            $f(slf, value).map(std::ffi::c_int::from)
        })
    };
    (len $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(lenfunc, |py, slf: *mut pyo3::ffi::PyObject| -> isize {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            $f(slf).map(|n: usize| n as isize)
        })
    };
    (truth $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(inquiry, |py, slf: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            $f(slf).map(std::ffi::c_int::from)
        })
    };
    (hash $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(hashfunc, |py, slf: *mut pyo3::ffi::PyObject| -> pyo3::ffi::Py_hash_t {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            // -1 is reserved for errors.
            $f(slf).map(|h: isize| if h == -1 { -2 } else { h })
        })
    };
    (richcompare $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(richcmpfunc, |py, slf: *mut pyo3::ffi::PyObject, other: *mut pyo3::ffi::PyObject, op: std::ffi::c_int| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            let other = unsafe { $crate::support::slots::borrow_as::<pyo3::PyAny>(py, &other) };
            let op = pyo3::basic::CompareOp::from_raw(op).expect("valid comparison opcode");
            $f(slf, other, op).map(pyo3::Bound::into_ptr)
        })
    };
    (new $f:expr) => {
        $crate::support::slots::trampoline!(newfunc, |py, cls: *mut pyo3::ffi::PyTypeObject, args: *mut pyo3::ffi::PyObject, kwargs: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let cls = cls.cast::<pyo3::ffi::PyObject>();
            let cls = unsafe { $crate::support::slots::borrow_as::<pyo3::types::PyType>(py, &cls) };
            // SAFETY: `tp_new` receives a tuple and an optional dict.
            let args = unsafe { $crate::support::OwnedArgs::from_ptrs(py, args, kwargs) };
            $f(cls, &args.as_args()).map(pyo3::Bound::into_ptr)
        })
    };
    (init $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(initproc, |py, slf: *mut pyo3::ffi::PyObject, args: *mut pyo3::ffi::PyObject, kwargs: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            // SAFETY: `tp_init` receives a tuple and an optional dict.
            let args = unsafe { $crate::support::OwnedArgs::from_ptrs(py, args, kwargs) };
            $f(slf, &args.as_args()).map(|()| 0)
        })
    };
    (call $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(ternaryfunc, |py, slf: *mut pyo3::ffi::PyObject, args: *mut pyo3::ffi::PyObject, kwargs: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            // SAFETY: `tp_call` receives a tuple and an optional dict.
            let args = unsafe { $crate::support::OwnedArgs::from_ptrs(py, args, kwargs) };
            $f(slf, &args.as_args()).map(pyo3::Bound::into_ptr)
        })
    };
    (vectorcall $ty:ty, $f:expr) => {{
        let raw: pyo3::ffi::PyCFunctionFastWithKeywords = $crate::support::slots::trampoline!(
            fastcall_cfunction_with_keywords,
            |py, slf: *mut pyo3::ffi::PyObject, args: *const *mut pyo3::ffi::PyObject, nargsf: isize, names: *mut pyo3::ffi::PyObject| -> *mut pyo3::ffi::PyObject {
                let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
                // SAFETY: the vectorcall convention is fastcall with a flag bit
                // in the argument count.
                let args = unsafe {
                    let nargs = pyo3::ffi::PyVectorcall_NARGS(nargsf as usize);
                    $crate::support::Args::from_fastcall(py, args, nargs, names)
                };
                $f(slf, &args).map(pyo3::Bound::into_ptr)
            }
        );
        $crate::support::slots::as_vectorcall(raw)
    }};
    (getbuffer $ty:ty, $f:expr) => {
        $crate::support::slots::trampoline!(getbufferproc, |py, slf: *mut pyo3::ffi::PyObject, view: *mut pyo3::ffi::Py_buffer, flags: std::ffi::c_int| -> std::ffi::c_int {
            let slf = unsafe { $crate::support::slots::borrow_as::<$ty>(py, &slf) };
            // SAFETY: the interpreter passes a writable view.
            unsafe { $f(slf, view, flags) }.map(|()| 0)
        })
    };
    (dealloc $f:expr) => {{
        // Items are not hygienic: the name must differ from that of `$f`.
        unsafe extern "C" fn dealloc_slot(slf: *mut pyo3::ffi::PyObject) {
            let run: pyo3::ffi::inquiry = $crate::support::slots::trampoline!(inquiry, |py, slf: *mut pyo3::ffi::PyObject| -> std::ffi::c_int {
                // SAFETY: called once, with the last reference gone.
                unsafe { $f(py, slf) };
                Ok(0)
            });
            // SAFETY: forwards the interpreter's call.
            unsafe { run(slf) };
        }
        dealloc_slot as pyo3::ffi::destructor
    }};
}
pub(crate) use slot;
