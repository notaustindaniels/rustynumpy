//! What modules and types are made of: functions, methods, properties and slots, as values that can
//! stand in a `static` table.
//!
//! ```ignore
//! static METHODS: &[Method] = &[
//!     Method::fastcall_keywords(c"argmax", argmax).doc(c"..."),
//!     Method::no_args(c"tobytes", tobytes),
//! ];
//! fn argmax<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> { ... }
//! ```
//!
//! The constructors take plain functions (or closures that capture nothing), never pointers. The
//! signature that belongs to each constructor stands in [`super::call`].

use std::ffi::{CStr, c_int, c_void};
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyType;

use super::call::{self, Args, Object};

/// A function or method.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Method(ffi::PyMethodDef);

// SAFETY: the pointers point to constants.
unsafe impl Sync for Method {}

macro_rules! method_constructors {
    ($(
        $(#[$doc:meta])*
        $name:ident($entry:ident as $field:ident, $flags:expr): Fn($($bound:ty),*) -> $ret:ty;
    )*) => {$(
        $(#[$doc])*
        pub const fn $name<F>(name: &'static CStr, function: F) -> Method
        where
            F: for<'a, 'py> Fn($($bound),*) -> PyResult<$ret> + Copy,
        {
            let _ = function;
            Method(ffi::PyMethodDef {
                ml_name: name.as_ptr(),
                ml_meth: ffi::PyMethodDefPointer { $field: call::$entry::<F> },
                ml_flags: $flags,
                ml_doc: ptr::null(),
            })
        }
    )*};
}

impl Method {
    method_constructors! {
        /// `METH_FASTCALL | METH_KEYWORDS`: `fn(self, args)`
        fastcall_keywords(
            fastcall_keywords as PyCFunctionFastWithKeywords,
            ffi::METH_FASTCALL | ffi::METH_KEYWORDS
        ): Fn(&'a Object<'py>, Args<'a, 'py>) -> Object<'py>;
        /// `METH_FASTCALL`: `fn(self, args)` with a slice
        fastcall(fastcall as PyCFunctionFast, ffi::METH_FASTCALL):
            Fn(&'a Object<'py>, &'a [Object<'py>]) -> Object<'py>;
        /// `METH_VARARGS | METH_KEYWORDS`: `fn(self, args, kwargs)`
        varargs_keywords(
            varargs_keywords as PyCFunctionWithKeywords,
            ffi::METH_VARARGS | ffi::METH_KEYWORDS
        ): Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> Object<'py>;
        /// `METH_VARARGS`: `fn(self, args)` with a tuple
        varargs(binary as PyCFunction, ffi::METH_VARARGS):
            Fn(&'a Object<'py>, &'a Object<'py>) -> Object<'py>;
        /// `METH_O`: `fn(self, argument)`
        one_arg(binary as PyCFunction, ffi::METH_O):
            Fn(&'a Object<'py>, &'a Object<'py>) -> Object<'py>;
        /// `METH_NOARGS`: `fn(self)`
        no_args(no_args as PyCFunction, ffi::METH_NOARGS): Fn(&'a Object<'py>) -> Object<'py>;
    }

    /// `METH_FASTCALL | METH_KEYWORDS` for a C function, which can answer frequent calls itself and
    /// leave the others to [`call::fastcall_keywords`].
    ///
    /// # Safety
    /// The function must follow Python's rules for functions of this kind.
    pub const unsafe fn raw_fastcall_keywords(
        name: &'static CStr,
        function: ffi::PyCFunctionFastWithKeywords,
    ) -> Method {
        Method(ffi::PyMethodDef {
            ml_name: name.as_ptr(),
            ml_meth: ffi::PyMethodDefPointer { PyCFunctionFastWithKeywords: function },
            ml_flags: ffi::METH_FASTCALL | ffi::METH_KEYWORDS,
            ml_doc: ptr::null(),
        })
    }

    /// Set the docstring, with NumPy's text signature if it has one.
    pub const fn doc(mut self, doc: &'static CStr) -> Method {
        self.0.ml_doc = doc.as_ptr();
        self
    }
    /// Add flags such as `METH_CLASS`, `METH_STATIC` or `METH_COEXIST`.
    pub const fn flags(mut self, flags: c_int) -> Method {
        self.0.ml_flags |= flags;
        self
    }
    pub const fn name(&self) -> &'static CStr {
        // SAFETY: the constructors take a static string.
        unsafe { CStr::from_ptr(self.0.ml_name) }
    }
    pub fn raw(&self) -> ffi::PyMethodDef {
        self.0
    }
}

/// A getter, perhaps with a setter.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Property(ffi::PyGetSetDef);

// SAFETY: the pointers point to constants.
unsafe impl Sync for Property {}

impl Property {
    /// `__dict__` for a type with [`Payload::DICT`](super::Payload::DICT): attributes work without
    /// it, but `vars` and `copy` need it.
    pub const DICT: Property = Property(ffi::PyGetSetDef {
        name: c"__dict__".as_ptr(),
        get: Some(ffi::PyObject_GenericGetDict),
        set: None,
        doc: ptr::null(),
        closure: ptr::null_mut(),
    });
    /// `fn get(self) -> value`
    pub const fn read_only<G>(name: &'static CStr, get: G) -> Property
    where
        G: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        let _ = get;
        Property(ffi::PyGetSetDef {
            name: name.as_ptr(),
            get: Some(call::get::<G>),
            set: None,
            doc: ptr::null(),
            closure: ptr::null_mut(),
        })
    }
    /// `fn set(self, value or None to delete)`; reading is an `AttributeError`.
    pub const fn write_only<S>(name: &'static CStr, set: S) -> Property
    where
        S: for<'a, 'py> Fn(&'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<()> + Copy,
    {
        let _ = set;
        Property(ffi::PyGetSetDef {
            name: name.as_ptr(),
            get: None,
            set: Some(call::set::<S>),
            doc: ptr::null(),
            closure: ptr::null_mut(),
        })
    }
    /// `fn get(self) -> value`, `fn set(self, value or None to delete)`
    pub const fn new<G, S>(name: &'static CStr, get: G, set: S) -> Property
    where
        G: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
        S: for<'a, 'py> Fn(&'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<()> + Copy,
    {
        let _ = set;
        let mut property = Property::read_only(name, get);
        property.0.set = Some(call::set::<S>);
        property
    }
    pub const fn doc(mut self, doc: &'static CStr) -> Property {
        self.0.doc = doc.as_ptr();
        self
    }
    pub fn raw(&self) -> ffi::PyGetSetDef {
        self.0
    }
}

/// A field of the instance that Python reads directly.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Member(ffi::PyMemberDef);

// SAFETY: the pointers point to constants.
unsafe impl Sync for Member {}

impl Member {
    /// `kind` is a constant like `ffi::Py_T_INT`, `offset` counts from the start of the object.
    ///
    /// # Safety
    /// The instances of the type this belongs to must have an initialised field of that kind there.
    pub const unsafe fn read_only(name: &'static CStr, kind: c_int, offset: usize) -> Member {
        Member(ffi::PyMemberDef {
            name: name.as_ptr(),
            type_code: kind,
            offset: offset as isize,
            flags: ffi::Py_READONLY,
            doc: ptr::null(),
        })
    }
    pub const fn doc(mut self, doc: &'static CStr) -> Member {
        self.0.doc = doc.as_ptr();
        self
    }
    pub fn raw(&self) -> ffi::PyMemberDef {
        self.0
    }
}

/// A slot of a type: see [`slot`].
#[derive(Clone, Copy)]
pub struct Slot {
    pub(super) id: c_int,
    pub(super) function: *mut c_void,
}

// SAFETY: the pointers point to functions.
unsafe impl Sync for Slot {}

impl Slot {
    /// Any slot with a hand-written `extern "C"` function, which must go through
    /// [`call::ffi_call`].
    ///
    /// # Safety
    /// The function must have the signature that belongs to `id`.
    pub const unsafe fn raw(id: c_int, function: *mut c_void) -> Slot {
        Slot { id, function }
    }
}

macro_rules! slots {
    ($($entry:ident: $bound:tt => $($name:ident = $id:ident),*;)*) => {$($(
        slots! { @one $entry $bound $name $id }
    )*)*};
    (@one $entry:ident { $($bound:tt)* } $name:ident $id:ident) => {
        #[doc = concat!(
            "The slot `", stringify!($name), "`; for the signature see [`call::",
            stringify!($entry), "`]."
        )]
        pub const fn $name<F>(function: F) -> Slot
        where
            F: for<'a, 'py> $($bound)* + Copy,
        {
            let _ = function;
            Slot { id: ffi::$id, function: call::$entry::<F> as *mut c_void }
        }
    };
}

/// Constructors for the slots of a type, named like the fields of `PyTypeObject`.
pub mod slot {
    use super::*;

    slots! {
        unary: { Fn(&'a Object<'py>) -> PyResult<Object<'py>> } =>
            nb_negative = Py_nb_negative, nb_positive = Py_nb_positive,
            nb_absolute = Py_nb_absolute, nb_invert = Py_nb_invert, nb_int = Py_nb_int,
            nb_float = Py_nb_float, nb_index = Py_nb_index, tp_repr = Py_tp_repr,
            tp_str = Py_tp_str, tp_iter = Py_tp_iter;
        next: { Fn(&'a Object<'py>) -> PyResult<Option<Object<'py>>> } => tp_iternext = Py_tp_iternext;
        binary: { Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> } =>
            nb_add = Py_nb_add, nb_subtract = Py_nb_subtract, nb_multiply = Py_nb_multiply,
            nb_remainder = Py_nb_remainder, nb_divmod = Py_nb_divmod,
            nb_lshift = Py_nb_lshift, nb_rshift = Py_nb_rshift, nb_and = Py_nb_and,
            nb_xor = Py_nb_xor, nb_or = Py_nb_or, nb_floor_divide = Py_nb_floor_divide,
            nb_true_divide = Py_nb_true_divide, nb_matrix_multiply = Py_nb_matrix_multiply,
            nb_inplace_add = Py_nb_inplace_add, nb_inplace_subtract = Py_nb_inplace_subtract,
            nb_inplace_multiply = Py_nb_inplace_multiply,
            nb_inplace_remainder = Py_nb_inplace_remainder,
            nb_inplace_lshift = Py_nb_inplace_lshift, nb_inplace_rshift = Py_nb_inplace_rshift,
            nb_inplace_and = Py_nb_inplace_and, nb_inplace_xor = Py_nb_inplace_xor,
            nb_inplace_or = Py_nb_inplace_or,
            nb_inplace_floor_divide = Py_nb_inplace_floor_divide,
            nb_inplace_true_divide = Py_nb_inplace_true_divide,
            nb_inplace_matrix_multiply = Py_nb_inplace_matrix_multiply,
            sq_concat = Py_sq_concat, sq_inplace_concat = Py_sq_inplace_concat,
            mp_subscript = Py_mp_subscript, tp_getattro = Py_tp_getattro;
        ternary: { Fn(&'a Object<'py>, &'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> } =>
            nb_power = Py_nb_power, nb_inplace_power = Py_nb_inplace_power;
        truth: { Fn(&'a Object<'py>) -> PyResult<bool> } => nb_bool = Py_nb_bool;
        size: { Fn(&'a Object<'py>) -> PyResult<isize> } =>
            sq_length = Py_sq_length, mp_length = Py_mp_length;
        hash: { Fn(&'a Object<'py>) -> PyResult<isize> } => tp_hash = Py_tp_hash;
        index: { Fn(&'a Object<'py>, isize) -> PyResult<Object<'py>> } =>
            sq_item = Py_sq_item, sq_repeat = Py_sq_repeat,
            sq_inplace_repeat = Py_sq_inplace_repeat;
        assign_index: { Fn(&'a Object<'py>, isize, Option<&'a Object<'py>>) -> PyResult<()> } =>
            sq_ass_item = Py_sq_ass_item;
        contains: { Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<bool> } => sq_contains = Py_sq_contains;
        assign: { Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<()> } =>
            mp_ass_subscript = Py_mp_ass_subscript, tp_setattro = Py_tp_setattro;
        varargs_keywords: { Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<Object<'py>> } =>
            tp_call = Py_tp_call;
        compare: { Fn(&'a Object<'py>, &'a Object<'py>, c_int) -> PyResult<Object<'py>> } =>
            tp_richcompare = Py_tp_richcompare;
        init: { Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<()> } =>
            tp_init = Py_tp_init;
        descr_get: { Fn(&'a Object<'py>, Option<&'a Object<'py>>, Option<&'a Object<'py>>) -> PyResult<Object<'py>> } => tp_descr_get = Py_tp_descr_get;
        new: { Fn(&'a Bound<'py, PyType>, &'a Object<'py>, Option<&'a Object<'py>>) -> PyResult<Object<'py>> } =>
            tp_new = Py_tp_new;
        get_buffer: { Fn(&'a Object<'py>, &'a mut ffi::Py_buffer, c_int) -> PyResult<()> } =>
            bf_getbuffer = Py_bf_getbuffer;
    }

    /// The slot `bf_releasebuffer`.
    pub const fn bf_releasebuffer<F>(function: F) -> Slot
    where
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a mut ffi::Py_buffer) + Copy,
    {
        let _ = function;
        Slot { id: ffi::Py_bf_releasebuffer, function: call::release_buffer::<F> as *mut c_void }
    }
    /// `tp_hash` of a type whose instances cannot be hashed.
    pub const fn tp_hash_not_implemented() -> Slot {
        Slot { id: ffi::Py_tp_hash, function: ffi::PyObject_HashNotImplemented as *mut c_void }
    }
    /// `tp_iter` of an iterator.
    pub const fn tp_iter_self() -> Slot {
        Slot { id: ffi::Py_tp_iter, function: ffi::PyObject_SelfIter as *mut c_void }
    }
}
