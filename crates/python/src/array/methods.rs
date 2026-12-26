//! The methods of `numpy.ndarray` (the table in `_core/src/multiarray/methods.c`) and those that
//! belong to no other subject.

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::array::ArrayFlags;

use super::calculation::forward;
use super::{
    attributes, calculation, convert, may_become_writeable, number, pickle, select, shape, text,
    this, wrap,
};
use crate::parse_tuple;
use crate::runtime::args::optional;
use crate::runtime::{Method, Object, imports};

macro_rules! forwarded {
    ($($name:literal $function:ident;)*) => {
        [$(Method::fastcall_keywords($name, |slf, args| {
            forward(slf, args, &imports::$function)
        })),*]
    };
}

/// Reductions that are written in Python, in `numpy._core._methods`.
pub(super) static FORWARDED: &[Method] = &forwarded! {
    c"all" ALL;
    c"any" ANY;
    c"clip" CLIP;
    c"dump" DUMP;
    c"dumps" DUMPS;
    c"max" AMAX;
    c"mean" MEAN;
    c"min" AMIN;
    c"prod" PROD;
    c"std" STD;
    c"sum" SUM;
    c"var" VAR;
};

pub(super) static METHODS: &[Method] = &[
    // subclasses
    Method::varargs_keywords(c"__array__", convert::array),
    Method::one_arg(c"__array_finalize__", |slf, _| none(slf.py())),
    Method::varargs(c"__array_wrap__", wrap::array_wrap),
    Method::varargs_keywords(c"__array_ufunc__", |_, _, _| {
        Err(PyNotImplementedError::new_err("ndarray.__array_ufunc__ is not ported yet"))
    }),
    Method::varargs_keywords(c"__array_function__", |_, _, _| {
        Err(PyNotImplementedError::new_err("ndarray.__array_function__ is not ported yet"))
    }),
    // the modules `sys`, `copy` and `pickle`
    Method::no_args(c"__sizeof__", convert::size_of)
        .doc(c"__sizeof__($self, /)\n--\n\nSize in memory."),
    Method::varargs(c"__copy__", convert::copy_keeping_order),
    Method::varargs(c"__deepcopy__", pickle::deepcopy),
    Method::varargs(c"__reduce__", pickle::reduce),
    Method::varargs(c"__reduce_ex__", pickle::reduce_ex),
    Method::varargs(c"__setstate__", pickle::setstate),
    // conversions
    Method::varargs(c"__complex__", number::complex)
        .doc(c"__complex__($self, /)\n--\n\ncomplex(self)"),
    Method::varargs(c"__format__", text::format)
        .doc(c"__format__($self, spec, /)\n--\n\nformat(self[, spec])"),
    Method::one_arg(c"__class_getitem__", class_getitem).flags(ffi::METH_CLASS),
    // everybody
    Method::fastcall_keywords(c"argmax", calculation::argmax),
    Method::fastcall_keywords(c"argmin", calculation::argmin),
    Method::fastcall_keywords(c"argpartition", select::argpartition),
    Method::fastcall_keywords(c"argsort", select::argsort),
    Method::fastcall_keywords(c"astype", convert::astype),
    Method::varargs_keywords(c"byteswap", convert::byteswap),
    Method::varargs_keywords(c"choose", select::choose),
    Method::varargs_keywords(c"compress", select::compress),
    Method::varargs(c"conj", calculation::conjugate),
    Method::varargs(c"conjugate", calculation::conjugate),
    Method::fastcall_keywords(c"copy", convert::copy),
    Method::varargs_keywords(c"cumprod", calculation::cumprod),
    Method::varargs_keywords(c"cumsum", calculation::cumsum),
    Method::varargs_keywords(c"diagonal", select::diagonal),
    Method::fastcall_keywords(c"dot", calculation::dot),
    Method::varargs(c"fill", convert::fill),
    Method::fastcall_keywords(c"flatten", shape::flatten),
    Method::varargs_keywords(c"getfield", convert::getfield),
    Method::varargs(c"item", convert::item),
    Method::varargs(c"nonzero", select::nonzero),
    Method::fastcall_keywords(c"partition", select::partition),
    Method::varargs_keywords(c"put", select::put),
    Method::fastcall_keywords(c"ravel", shape::ravel),
    Method::varargs_keywords(c"repeat", select::repeat),
    Method::varargs_keywords(c"reshape", shape::reshape),
    Method::varargs_keywords(c"resize", shape::resize),
    Method::varargs_keywords(c"round", calculation::round),
    Method::fastcall_keywords(c"searchsorted", select::searchsorted),
    Method::varargs_keywords(c"setfield", convert::setfield),
    Method::varargs_keywords(c"setflags", setflags),
    Method::fastcall_keywords(c"sort", select::sort),
    Method::fastcall_keywords(c"squeeze", shape::squeeze),
    Method::varargs(c"swapaxes", shape::swapaxes),
    Method::fastcall_keywords(c"take", select::take),
    Method::varargs_keywords(c"tobytes", convert::tobytes),
    Method::varargs_keywords(c"tofile", convert::tofile),
    Method::varargs(c"tolist", convert::tolist),
    Method::fastcall_keywords(c"trace", calculation::trace),
    Method::varargs(c"transpose", shape::transpose),
    Method::fastcall_keywords(c"view", convert::view),
    // other libraries
    Method::fastcall_keywords(c"__dlpack__", |_, _| {
        Err(PyNotImplementedError::new_err("ndarray.__dlpack__ is not ported yet"))
    }),
    Method::no_args(c"__dlpack_device__", |_| {
        Err(PyNotImplementedError::new_err("ndarray.__dlpack_device__ is not ported yet"))
    }),
    Method::one_arg(c"_set_shape", |slf, value| {
        attributes::set_shape(slf, value)?;
        none(slf.py())
    }),
    Method::varargs_keywords(c"__array_namespace__", attributes::array_namespace),
    Method::varargs_keywords(c"to_device", attributes::to_device),
    Method::one_arg(c"_set_dtype", |slf, value| {
        attributes::set_dtype(slf, value)?;
        none(slf.py())
    }),
];

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// `ndarray[shape, dtype]`
fn class_getitem<'py>(class: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let count = args.cast::<PyTuple>().map_or(1, |args| args.len());
    if !(1..=2).contains(&count) {
        // SAFETY: the method is only called with a class, which has a name.
        let name = unsafe {
            std::ffi::CStr::from_ptr((*class.as_ptr().cast::<ffi::PyTypeObject>()).tp_name)
        };
        return Err(PyTypeError::new_err(format!(
            "Too {} arguments for {}",
            if count > 2 { "many" } else { "few" },
            name.to_string_lossy()
        )));
    }
    // SAFETY: valid objects; the call returns a new reference or an exception.
    unsafe {
        Bound::from_owned_ptr_or_err(
            class.py(),
            ffi::Py_GenericAlias(class.as_ptr(), args.as_ptr()),
        )
    }
}

/// `setflags(write=None, align=None, uic=None)`
fn setflags<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"|OOO:setflags", [c"write", c"align", c"uic"],
        write: optional(), align: optional(), uic: optional());
    let truth = |flag: Option<Object<'py>>| match flag {
        Some(flag) if !flag.is_none() => flag.is_truthy().map(Some),
        _ => Ok(None),
    };
    let array = this(slf);
    let before = array.borrow().flags().contains(ArrayFlags::ALIGNED);
    let restore = || array.update(|a| _ = a.force_aligned(before));

    match truth(align)? {
        None => {}
        Some(aligned) if array.update(|a| a.force_aligned(aligned)) => {}
        Some(_) => {
            return Err(PyValueError::new_err(
                "cannot set aligned flag of mis-aligned array to True",
            ));
        }
    }
    match truth(uic)? {
        None => {}
        Some(true) => {
            restore();
            return Err(PyValueError::new_err("cannot set WRITEBACKIFCOPY flag to True"));
        }
        Some(false) => {
            array.update(|a| a.set_flag(ArrayFlags::WRITEBACKIFCOPY, false));
            array.replace_base(py, None);
        }
    }
    match truth(write)? {
        None => {}
        Some(true) => {
            let flags = array.borrow().flags();
            if !may_become_writeable(array, py) {
                restore();
                return Err(PyValueError::new_err(
                    "cannot set WRITEABLE flag to True of this array",
                ));
            }
            let foreign = array.base(py).is_none() && !flags.contains(ArrayFlags::OWNDATA);
            if foreign && !flags.contains(ArrayFlags::WRITEABLE) {
                return Err(PyValueError::new_err(
                    "Cannot make a non-writeable array writeable for arrays with a base that do \
                     not own their data.",
                ));
            }
            let done = array.update(|a| {
                a.set_flag(ArrayFlags::WARN_ON_WRITE, false);
                a.force_writeable(true)
            });
            if !done {
                restore();
                return Err(PyValueError::new_err(
                    "cannot set WRITEABLE flag to True of this array",
                ));
            }
        }
        Some(false) => array.update(|a| _ = a.force_writeable(false)),
    }
    none(py)
}
