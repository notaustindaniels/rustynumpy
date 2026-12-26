//! Places where parts of the extension that are written on top of the runtime plug into it.
//!
//! The runtime comes first and knows no dtype objects, scalars or ufuncs. Whoever defines them sets
//! the hook from the function that starts the module: `hooks::DTYPE_OBJECT.set(dtype::object)`.

use std::sync::OnceLock;

use pyo3::prelude::*;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, DTypeClass, Metadata, TypeArg};
use rustynumpy_core::scalar::Scalar;

use super::call::Object;

/// A function that another module provides.
pub struct Hook<F: 'static>(OnceLock<F>);

impl<F: Copy> Hook<F> {
    const fn new() -> Self {
        Hook(OnceLock::new())
    }
    /// Provide the function. Later calls do nothing, so a module can start twice.
    pub fn set(&self, function: F) {
        let _ = self.0.set(function);
    }
    #[inline]
    pub fn get(&self) -> Option<F> {
        self.0.get().copied()
    }
}

/// The `numpy.dtype` for a descriptor.
pub static DTYPE_OBJECT: Hook<for<'py> fn(Python<'py>, &DType) -> PyResult<Object<'py>>> =
    Hook::new();

/// The object NumPy's errors show for an operand type: a dtype or a DType class.
pub static TYPE_ARG_OBJECT: Hook<for<'py> fn(Python<'py>, &TypeArg) -> PyResult<Object<'py>>> =
    Hook::new();

/// The ufunc of that name. Without the hook it is looked up in `numpy._core._multiarray_umath`.
pub static UFUNC_OBJECT: Hook<for<'py> fn(Python<'py>, &str) -> PyResult<Object<'py>>> =
    Hook::new();

/// `arr.item()`, or `arr[()]` for a dtype without natural object, for elements that are not plain
/// numbers: see `ObjectRuntime::load`.
pub static LOAD: Hook<
    for<'py> unsafe fn(Python<'py>, dtype: &DType, src: *const u8) -> PyResult<Object<'py>>,
> = Hook::new();

/// `arr[()] = obj` for elements that are not plain numbers: see `ObjectRuntime::store`.
pub static STORE: Hook<
    for<'py> unsafe fn(object: &Object<'py>, dtype: &DType, dst: *mut u8) -> PyResult<()>,
> = Hook::new();

/// The number of dimensions if the object is an instance of `numpy.ndarray`.
pub static ARRAY_NDIM: Hook<for<'py> fn(&Object<'py>) -> Option<usize>> = Hook::new();

/// A handle to the elements if the object is an instance of `numpy.ndarray`.
pub static ARRAY_HANDLE: Hook<for<'py> fn(&Object<'py>) -> Option<NdArray>> = Hook::new();

/// A new `numpy.ndarray` for a handle.
pub static ARRAY_OBJECT: Hook<for<'py> fn(Python<'py>, NdArray) -> PyResult<Object<'py>>> =
    Hook::new();

/// The dtype of a class that can hold an object (`find_scalar_descr`): see
/// `ObjectRuntime::discover_dtype`. Without the hook only the length of texts is known.
pub static DISCOVER_DTYPE: Hook<for<'py> fn(&Object<'py>, DTypeClass) -> PyResult<DType>> =
    Hook::new();

/// The element of an array without dimensions: a scalar, or the object itself for objects
/// (`PyArray_ToScalar`).
pub static ARRAY_SCALAR: Hook<for<'py> fn(&Object<'py>) -> PyResult<Object<'py>>> = Hook::new();

/// Is the object an instance of `numpy.bool`?
pub static IS_BOOL_SCALAR: Hook<fn(&Object<'_>) -> bool> = Hook::new();

/// The memory handler of an array: a capsule as in `module::functions::current_handler`, or `None`
/// if the array does not own its data or got it without a handler.
pub static ARRAY_HANDLER: Hook<for<'py> fn(&Object<'py>) -> PyResult<Option<Object<'py>>>> =
    Hook::new();

/// The natural object for scalars without a plain Python type: dates, times and `void`.
pub static SCALAR_OBJECT: Hook<for<'py> fn(Python<'py>, &Scalar) -> PyResult<Object<'py>>> =
    Hook::new();

/// Are two attachments of dtypes equal (titles, the missing value of a `StringDType`)?
pub static SAME_METADATA: Hook<fn(Python<'_>, &Metadata, &Metadata) -> bool> = Hook::new();

/// `repr` of an attachment of a dtype: the missing value of a `StringDType`.
pub static METADATA_REPR: Hook<fn(Python<'_>, &Metadata) -> String> = Hook::new();
