//! The boundary between C and Rust: every function that Python calls runs inside [`ffi_call`].
//!
//! The wrapper tells PyO3 that the thread is attached (so that dropping a `Py<T>` releases the
//! reference at once), turns `Err` into a pending Python exception and a panic into a `SystemError`.
//!
//! The functions with a type parameter (`fastcall::<F>`, `binary::<F>`, ...) make an `extern "C"`
//! function out of a plain Rust function. They are used through the constructors of
//! [`super::types`], which take the function itself.

use std::any::Any;
use std::ffi::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use pyo3::exceptions::PySystemError;
use pyo3::ffi;
use pyo3::impl_::trampoline::{MethodDef, objobjproc};
use pyo3::prelude::*;

/// A reference to any Python object: what functions return.
pub type Object<'py> = Bound<'py, PyAny>;

/// Results a C function can return, and how it reports an exception.
pub trait FfiReturn {
    /// Type of the C function's result.
    type Raw;
    /// What the C function returns when an exception is set.
    const ERROR: Self::Raw;
    fn into_raw(self) -> Self::Raw;
}

/// A new reference, or null.
impl<T> FfiReturn for Bound<'_, T> {
    type Raw = *mut ffi::PyObject;
    const ERROR: Self::Raw = ptr::null_mut();
    fn into_raw(self) -> Self::Raw {
        self.into_ptr()
    }
}
/// A new reference, or null.
impl<T> FfiReturn for Py<T> {
    type Raw = *mut ffi::PyObject;
    const ERROR: Self::Raw = ptr::null_mut();
    fn into_raw(self) -> Self::Raw {
        self.into_ptr()
    }
}
/// A new reference or, for `None`, null without an exception: the end of an iterator.
impl<T> FfiReturn for Option<Bound<'_, T>> {
    type Raw = *mut ffi::PyObject;
    const ERROR: Self::Raw = ptr::null_mut();
    fn into_raw(self) -> Self::Raw {
        self.map_or(ptr::null_mut(), Bound::into_ptr)
    }
}
/// `0`, or `-1` for errors.
impl FfiReturn for () {
    type Raw = c_int;
    const ERROR: c_int = -1;
    fn into_raw(self) -> c_int {
        0
    }
}
/// `0` or `1`, or `-1` for errors.
impl FfiReturn for bool {
    type Raw = c_int;
    const ERROR: c_int = -1;
    fn into_raw(self) -> c_int {
        self as c_int
    }
}
/// Lengths and hashes; `-1` for errors.
impl FfiReturn for isize {
    type Raw = isize;
    const ERROR: isize = -1;
    fn into_raw(self) -> isize {
        self
    }
}

/// Run `body` on behalf of C code.
///
/// # Safety
/// The thread must be attached to the interpreter, and no exception may be pending.
#[inline]
pub unsafe fn ffi_call<'py, R: FfiReturn>(body: impl FnOnce(Python<'py>) -> PyResult<R>) -> R::Raw {
    unsafe {
        attached(|py| match catch_unwind(AssertUnwindSafe(|| body(py))) {
            Ok(Ok(value)) => value.into_raw(),
            Ok(Err(error)) => {
                error.restore(py);
                R::ERROR
            }
            Err(payload) => {
                panic_error(&*payload).restore(py);
                R::ERROR
            }
        })
    }
}

/// Like [`ffi_call`] for functions that cannot fail, such as `tp_dealloc`: errors go to
/// `sys.unraisablehook`. An exception that is pending stays as it is.
///
/// # Safety
/// The thread must be attached to the interpreter.
#[inline]
pub unsafe fn ffi_call_unraisable<'py>(body: impl FnOnce(Python<'py>) -> PyResult<()>) {
    unsafe {
        attached(|py| {
            let failed = match catch_unwind(AssertUnwindSafe(|| body(py))) {
                Ok(Ok(())) => return,
                Ok(Err(error)) => error,
                Err(payload) => panic_error(&*payload),
            };
            let pending = ffi::PyErr_GetRaisedException();
            failed.write_unraisable(py, None);
            ffi::PyErr_SetRaisedException(pending);
        })
    }
}

/// The exception a panic becomes.
#[cold]
pub fn panic_error(payload: &(dyn Any + Send)) -> PyErr {
    let message = payload
        .downcast_ref::<&'static str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown reason");
    PySystemError::new_err(format!("rustynumpy internal error: {message}"))
}

struct Pending<F, R> {
    body: Option<F>,
    result: Option<R>,
}

struct Attached<F, R>(std::marker::PhantomData<(F, R)>);

impl<'py, F: FnOnce(Python<'py>) -> R, R> MethodDef<objobjproc::Func> for Attached<F, R> {
    const METH: objobjproc::Func = run_pending::<F, R>;
}

unsafe fn run_pending<'py, F: FnOnce(Python<'py>) -> R, R>(
    _: Python<'_>,
    pending: *mut ffi::PyObject,
    _: *mut ffi::PyObject,
) -> PyResult<c_int> {
    // SAFETY: `attached` passes its own `Pending`, and calls from a thread that is attached.
    unsafe {
        let pending = &mut *(pending as *mut Pending<F, R>);
        if let Some(body) = pending.body.take() {
            pending.result = Some(body(Python::assume_attached()));
        }
    }
    Ok(0)
}

/// Run `body`, which must not panic, with PyO3 knowing that this thread is attached.
///
/// `Python::attach` would do as well, but asks the interpreter for the state of the thread, which
/// takes longer than `np.add` has for everything outside of its loop. PyO3's own functions use the
/// guard that its trampolines create, so this goes through one of them.
#[inline]
unsafe fn attached<'py, R>(body: impl FnOnce(Python<'py>) -> R) -> R {
    fn run<'py, F: FnOnce(Python<'py>) -> R, R>(body: F) -> R {
        let mut pending = Pending { body: Some(body), result: None };
        // SAFETY: `run_pending` receives a pointer to the right type, and only looks at the first
        // argument.
        unsafe {
            objobjproc::<Attached<F, R>>(
                &mut pending as *mut Pending<F, R> as *mut ffi::PyObject,
                ptr::null_mut(),
            );
        }
        match pending.result {
            Some(result) => result,
            None => unreachable!("the body was not run"),
        }
    }
    run(body)
}

/// Borrow an argument that C passed in.
///
/// # Safety
/// `*object` must point to an object that lives for `'a`.
#[inline]
pub unsafe fn borrow<'a, 'py>(_: Python<'py>, object: &'a *mut ffi::PyObject) -> &'a Object<'py> {
    // SAFETY: `Bound` is `repr(transparent)` over a non-null pointer.
    unsafe { &*(object as *const *mut ffi::PyObject as *const Object<'py>) }
}

/// Like [`borrow`]; null becomes `None`.
///
/// # Safety
/// `*object` must be null or point to an object that lives for `'a`.
#[inline]
pub unsafe fn borrow_opt<'a, 'py>(
    py: Python<'py>,
    object: &'a *mut ffi::PyObject,
) -> Option<&'a Object<'py>> {
    if object.is_null() { None } else { Some(unsafe { borrow(py, object) }) }
}

/// The arguments of a fast call: positional ones, then the values of the keywords.
#[derive(Clone, Copy)]
pub struct Args<'a, 'py> {
    py: Python<'py>,
    values: &'a [Object<'py>],
    positional: usize,
    /// Null or a tuple of strings.
    names: *mut ffi::PyObject,
}

impl<'a, 'py> Args<'a, 'py> {
    /// # Safety
    /// The arguments must be those of a vectorcall, alive for `'a`.
    #[inline]
    pub unsafe fn from_raw(
        py: Python<'py>,
        args: *const *mut ffi::PyObject,
        nargsf: usize,
        names: *mut ffi::PyObject,
    ) -> Self {
        unsafe {
            let positional = ffi::PyVectorcall_NARGS(nargsf) as usize;
            let keywords = if names.is_null() { 0 } else { ffi::PyTuple_GET_SIZE(names) as usize };
            let total = positional + keywords;
            // `args` may be null without arguments.
            let values = if total == 0 {
                &[]
            } else {
                // SAFETY: see `borrow`.
                std::slice::from_raw_parts(args as *const Object<'py>, total)
            };
            Args { py, values, positional, names }
        }
    }

    /// Positional arguments only.
    pub fn positional_only(py: Python<'py>, values: &'a [Object<'py>]) -> Self {
        Args { py, values, positional: values.len(), names: ptr::null_mut() }
    }

    /// The keyword arguments alone.
    pub fn keywords_only(&self) -> Self {
        Args { values: self.keyword_values(), positional: 0, ..*self }
    }

    #[inline]
    pub fn py(&self) -> Python<'py> {
        self.py
    }
    /// The positional arguments.
    #[inline]
    pub fn positional(&self) -> &'a [Object<'py>] {
        &self.values[..self.positional]
    }
    /// The values of the keyword arguments.
    #[inline]
    pub fn keyword_values(&self) -> &'a [Object<'py>] {
        &self.values[self.positional..]
    }
    /// The name of keyword argument `i`.
    ///
    /// Python passes a tuple of strings.
    #[inline]
    pub fn keyword_name(&self, i: usize) -> &'a Object<'py> {
        assert!(i < self.values.len() - self.positional);
        // SAFETY: the tuple has as many items as there are keyword arguments and outlives `'a`;
        // see `borrow`.
        unsafe {
            let items = (*(self.names as *mut ffi::PyTupleObject)).ob_item.as_ptr();
            borrow(self.py, &*items.add(i))
        }
    }
    /// Name and value of each keyword argument.
    pub fn keywords(&self) -> impl Iterator<Item = (&'a Object<'py>, &'a Object<'py>)> {
        let this = *self;
        self.keyword_values().iter().enumerate().map(move |(i, v)| (this.keyword_name(i), v))
    }
    /// The arguments as Python passes them.
    #[inline]
    pub fn as_raw(&self) -> (*const *mut ffi::PyObject, usize, *mut ffi::PyObject) {
        (self.values.as_ptr() as *const *mut ffi::PyObject, self.positional, self.names)
    }
}

/// A value of a type without fields, out of nothing: how the functions below get the Rust function
/// whose type they are instantiated with.
#[inline]
pub(crate) fn instance<F: Copy>() -> F {
    const { assert!(size_of::<F>() == 0, "pass a function itself, not a pointer or a closure") }
    // SAFETY: the type has no bytes, and a value of it was passed to the constructor.
    unsafe { std::mem::zeroed() }
}

macro_rules! entry_points {
    ($(
        $(#[$doc:meta])*
        $name:ident: Fn($($bound:ty),*) -> $ret:ty =
            fn($($arg:ident: $raw:ty),*) -> $craw:ty { |$py:ident, $f:ident| $call:expr }
    )*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// To be called by Python only.
        pub unsafe extern "C" fn $name<F>($($arg: $raw),*) -> $craw
        where
            F: for<'a, 'py> Fn($($bound),*) -> PyResult<$ret> + Copy,
        {
            unsafe {
                ffi_call(|$py| {
                    let $f = instance::<F>();
                    $call
                })
            }
        }
    )*};
}

type Raw = *mut ffi::PyObject;

entry_points! {
    /// `METH_FASTCALL | METH_KEYWORDS`
    fastcall_keywords: Fn(&'a Object<'py>, Args<'a, 'py>) -> Object<'py> =
        fn(slf: Raw, args: *const Raw, nargs: isize, names: Raw) -> Raw {
            |py, f| f(borrow(py, &slf), Args::from_raw(py, args, nargs as usize, names))
        }
    /// `METH_FASTCALL`
    fastcall: Fn(&'a Object<'py>, &'a [Object<'py>]) -> Object<'py> =
        fn(slf: Raw, args: *mut Raw, nargs: isize) -> Raw {
            |py, f| f(
                borrow(py, &slf),
                Args::from_raw(py, args, nargs as usize, ptr::null_mut()).positional(),
            )
        }
    /// `METH_VARARGS | METH_KEYWORDS`, `tp_call`
    varargs_keywords: Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> Object<'py> =
        fn(slf: Raw, args: Raw, kwargs: Raw) -> Raw {
            |py, f| f(borrow(py, &slf), borrow(py, &args), borrow_opt(py, &kwargs))
        }
    /// `METH_VARARGS`, `METH_O`, `nb_add` and the like, `sq_concat`, `mp_subscript`, `tp_getattro`
    binary: Fn(&'a Object<'py>, &'a Object<'py>) -> Object<'py> =
        fn(a: Raw, b: Raw) -> Raw { |py, f| f(borrow(py, &a), borrow(py, &b)) }
    /// `METH_NOARGS`; the second argument has no meaning
    no_args: Fn(&'a Object<'py>) -> Object<'py> =
        fn(slf: Raw, _unused: Raw) -> Raw { |py, f| f(borrow(py, &slf)) }
    /// `nb_negative` and the like, `tp_repr`, `tp_str`, `tp_iter`
    unary: Fn(&'a Object<'py>) -> Object<'py> =
        fn(slf: Raw) -> Raw { |py, f| f(borrow(py, &slf)) }
    /// `tp_iternext`
    next: Fn(&'a Object<'py>) -> Option<Object<'py>> =
        fn(slf: Raw) -> Raw { |py, f| f(borrow(py, &slf)) }
    /// `nb_power`, `nb_inplace_power`: base, exponent, modulus or `None`
    ternary: Fn(&'a Object<'py>, &'a Object<'py>, &'a Object<'py>) -> Object<'py> =
        fn(a: Raw, b: Raw, c: Raw) -> Raw {
            |py, f| f(borrow(py, &a), borrow(py, &b), borrow(py, &c))
        }
    /// `tp_descr_get`: descriptor, object or null, type or null
    descr_get: Fn(&'a Object<'py>, Option<&'a Object<'py>>, Option<&'a Object<'py>>) -> Object<'py> =
        fn(a: Raw, b: Raw, c: Raw) -> Raw {
            |py, f| f(borrow(py, &a), borrow_opt(py, &b), borrow_opt(py, &c))
        }
    /// `tp_richcompare`; the operator is one of `ffi::Py_EQ` and so on
    compare: Fn(&'a Object<'py>, &'a Object<'py>, c_int) -> Object<'py> =
        fn(a: Raw, b: Raw, op: c_int) -> Raw { |py, f| f(borrow(py, &a), borrow(py, &b), op) }
    /// `sq_item`, `sq_repeat`
    index: Fn(&'a Object<'py>, isize) -> Object<'py> =
        fn(a: Raw, i: isize) -> Raw { |py, f| f(borrow(py, &a), i) }
    /// `tp_hash`; -1 becomes -2, as it means an error
    hash: Fn(&'a Object<'py>) -> isize = fn(a: Raw) -> isize {
        |py, f| f(borrow(py, &a)).map(|hash| if hash == -1 { -2 } else { hash })
    }
    /// `sq_length`, `mp_length`
    size: Fn(&'a Object<'py>) -> isize = fn(a: Raw) -> isize { |py, f| f(borrow(py, &a)) }
    /// `nb_bool`
    truth: Fn(&'a Object<'py>) -> bool = fn(a: Raw) -> c_int { |py, f| f(borrow(py, &a)) }
    /// `sq_contains`
    contains: Fn(&'a Object<'py>, &'a Object<'py>) -> bool =
        fn(a: Raw, b: Raw) -> c_int { |py, f| f(borrow(py, &a), borrow(py, &b)) }
    /// `mp_ass_subscript`, `tp_setattro`; no value means `del`
    assign: Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> () =
        fn(a: Raw, key: Raw, value: Raw) -> c_int {
            |py, f| f(borrow(py, &a), borrow(py, &key), borrow_opt(py, &value))
        }
    /// `sq_ass_item`; no value means `del`
    assign_index: Fn(&'a Object<'py>, isize, Option<&'a Object<'py>>) -> () =
        fn(a: Raw, i: isize, value: Raw) -> c_int {
            |py, f| f(borrow(py, &a), i, borrow_opt(py, &value))
        }
    /// `tp_init`
    init: Fn(&'a Object<'py>, &'a Object<'py>, Option<&'a Object<'py>>) -> () =
        fn(slf: Raw, args: Raw, kwargs: Raw) -> c_int {
            |py, f| f(borrow(py, &slf), borrow(py, &args), borrow_opt(py, &kwargs))
        }
    /// The function of a getter
    get: Fn(&'a Object<'py>) -> Object<'py> =
        fn(slf: Raw, _closure: *mut c_void) -> Raw { |py, f| f(borrow(py, &slf)) }
    /// The function of a setter; no value means `del`
    set: Fn(&'a Object<'py>, Option<&'a Object<'py>>) -> () =
        fn(slf: Raw, value: Raw, _closure: *mut c_void) -> c_int {
            |py, f| f(borrow(py, &slf), borrow_opt(py, &value))
        }
}

/// `tp_new`: type, arguments, keywords.
///
/// # Safety
/// To be called by Python only.
pub unsafe extern "C" fn new<F>(cls: *mut ffi::PyTypeObject, args: Raw, kwargs: Raw) -> Raw
where
    F: for<'a, 'py> Fn(
            &'a Bound<'py, pyo3::types::PyType>,
            &'a Object<'py>,
            Option<&'a Object<'py>>,
        ) -> PyResult<Object<'py>>
        + Copy,
{
    unsafe {
        ffi_call(|py| {
            let cls =
                &*(&cls as *const *mut ffi::PyTypeObject as *const Bound<'_, pyo3::types::PyType>);
            instance::<F>()(cls, borrow(py, &args), borrow_opt(py, &kwargs))
        })
    }
}

/// `bf_getbuffer`: the function fills the view, which is zeroed before. An error leaves `obj` null,
/// as the protocol demands.
///
/// # Safety
/// To be called by Python only.
pub unsafe extern "C" fn get_buffer<F>(slf: Raw, view: *mut ffi::Py_buffer, flags: c_int) -> c_int
where
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a mut ffi::Py_buffer, c_int) -> PyResult<()> + Copy,
{
    unsafe {
        ffi_call(|py| {
            if view.is_null() {
                return Err(pyo3::exceptions::PyBufferError::new_err("NULL view in getbuffer"));
            }
            ptr::write_bytes(view, 0, 1);
            let result = instance::<F>()(borrow(py, &slf), &mut *view, flags);
            if result.is_err() {
                (*view).obj = ptr::null_mut();
            }
            result
        })
    }
}

/// `bf_releasebuffer`.
///
/// # Safety
/// To be called by Python only.
pub unsafe extern "C" fn release_buffer<F>(slf: Raw, view: *mut ffi::Py_buffer)
where
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a mut ffi::Py_buffer) + Copy,
{
    unsafe {
        ffi_call_unraisable(|py| {
            instance::<F>()(borrow(py, &slf), &mut *view);
            Ok(())
        })
    }
}

/// `vectorcallfunc`, for the `tp_vectorcall` of types and for the vectorcall slot of instances.
///
/// # Safety
/// To be called by Python only.
pub unsafe extern "C" fn vectorcall<F>(slf: Raw, args: *const Raw, nargsf: usize, names: Raw) -> Raw
where
    F: for<'a, 'py> Fn(&'a Object<'py>, Args<'a, 'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe {
        ffi_call(|py| instance::<F>()(borrow(py, &slf), Args::from_raw(py, args, nargsf, names)))
    }
}

/// The function to store in the slot of [`Payload::VECTORCALL`](super::types::Payload::VECTORCALL).
pub const fn vectorcall_of<F>(function: F) -> ffi::vectorcallfunc
where
    F: for<'a, 'py> Fn(&'a Object<'py>, Args<'a, 'py>) -> PyResult<Object<'py>> + Copy,
{
    let _ = function;
    vectorcall::<F>
}
