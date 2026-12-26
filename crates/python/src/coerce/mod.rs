//! From Python objects to arrays (`_core/src/multiarray/array_coercion.c`, `ctors.c` and others).
//!
//! | function | what it is |
//! |---|---|
//! | [`from_any`] | `np.asanyarray(object, dtype)`: an array object |
//! | [`to_array`] | the same as a handle, for functions that only read |
//! | [`operand`] | an argument of a ufunc: Python numbers keep their weak type |
//! | [`copy_object`] | `dest[...] = object` |
//! | [`store`] | `dest[i] = object` for one element |
//! | [`from_object`] | `np.array` with all of its options |
//! | [`from_any_with`] | `PyArray_FromAny` with its flags, for layouts and casting rules |
//! | [`discover`](discover::discover) | dtype and shape of any object |
//! | [`converters`] | arguments that are not arrays |
//!
//! `np.array(object)` goes in two steps: [`discover`](discover::discover) looks at everything in the
//! object and finds dtype and shape, then `pack` converts the elements. What an object says about its
//! dtype is in `scalar`, and what objects offer themselves as arrays in `array_like`.

mod arange;
pub mod array_converter;
pub mod array_like;
pub mod converters;
pub mod discover;
pub mod dlpack;
mod from_any;
pub mod functions;
pub mod memory;
pub mod pack;
pub mod scalar;
pub mod text;
pub mod text_numbers;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyComplexMethods, PyFloat, PyInt};
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeArg};
use rustynumpy_core::element::c128;
use rustynumpy_core::operand::Operand;

use crate::array;
use crate::dtype;
use crate::runtime::{Object, pyint};

pub use from_any::{
    Conversion, Need, check_from_any, from_any as from_any_with, from_array, from_object,
    from_scalar,
};
pub use functions::{arange, array, copyto, empty, zeros};
pub use pack::copy_object;

/// `npy_no_copy_err_msg`
const NO_COPY: &str = "Unable to avoid copy while creating an array as requested.\n\
    If using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` to allow a copy when \
    needed (no behavior change in NumPy 1.x).\n\
    For more details, see https://numpy.org/devdocs/numpy_2_0_migration_guide.html\
    #adapting-to-changes-in-the-copy-keyword.";

/// The argument `dtype=` of a function that makes arrays: nothing, a DType class, for which a dtype
/// is found, or a dtype.
#[derive(Clone, Default)]
pub struct Request<'py> {
    pub arg: Option<TypeArg>,
    /// The dtype as an object, which the new array shows as `a.dtype`.
    pub object: Option<Object<'py>>,
}

impl From<TypeArg> for Request<'_> {
    fn from(arg: TypeArg) -> Self {
        Request { arg: Some(arg), object: None }
    }
}

impl<'py> Request<'py> {
    /// Any object that stands for a dtype; `None` for nothing
    /// (`PyArray_DTypeOrDescrConverterOptional`).
    pub fn parse(object: &Object<'py>) -> PyResult<Request<'py>> {
        // The most frequent ones.
        if let Some(dtype) = dtype::of(object)
            && dtype::is_plain(dtype.num())
        {
            let arg = Some(TypeArg::Instance(dtype.clone()));
            return Ok(Request { arg, object: Some(object.clone()) });
        }
        if object.as_ptr() == (&raw mut ffi::PyFloat_Type).cast() {
            let own = dtype::object(object.py(), &DType::F64)?;
            return Ok(Request { arg: Some(TypeArg::Instance(DType::F64)), object: Some(own) });
        }
        let arg = dtype::convert::optional_type_arg(object)?;
        let object = match &arg {
            Some(TypeArg::Instance(_)) if dtype::of(object).is_some() => Some(object.clone()),
            Some(TypeArg::Instance(own)) => Some(dtype::object(object.py(), own)?),
            _ => None,
        };
        Ok(Request { arg, object })
    }

    /// A dtype as an argument: texts without a size and dates without a unit stand for what is
    /// needed (`PyArray_ExtractDTypeAndDescriptor`).
    pub fn of(dtype: Option<&DType>) -> Request<'py> {
        Request { arg: dtype.map(DType::to_type_arg), object: None }
    }

    /// Let a new array show the object that was given.
    pub fn keep(&self, made: &Object<'py>) {
        if let Some(object) = &self.object {
            array::keep_dtype_object(made, object);
        }
    }

    /// Is it exactly the dtype object of the array?
    fn is_dtype_of(&self, array: &Object<'py>) -> PyResult<bool> {
        let array = array::this(array);
        match (&self.object, &self.arg) {
            (Some(object), _) => Ok(array.dtype_object(object.py())?.is(object)),
            (None, Some(TypeArg::Instance(dtype))) => Ok(array.borrow().dtype().is_same(dtype)),
            _ => Ok(true),
        }
    }
}

/// `np.asarray(object, dtype)` as a handle; arrays that have the dtype are not copied. Any conversion
/// is allowed.
pub fn to_array(object: &Object<'_>, dtype: Option<&DType>) -> PyResult<NdArray> {
    if dtype.is_none()
        && let Some(array) = array::extract(object)
    {
        return Ok(array);
    }
    let made = from_any(object, dtype)?;
    Ok(array::this(&made).handle())
}

/// An array for a single value or a list of them: more dimensions are an error.
pub fn to_vector(object: &Object<'_>) -> PyResult<NdArray> {
    let (made, _) = from_any_with(object, &Request::default(), 0, 1, Need::default())?;
    Ok(array::this(&made).handle())
}

/// `np.asanyarray(object, dtype)`: arrays that have the dtype are returned as they are
/// (`PyArray_FromAny` with `NPY_ARRAY_FORCECAST`).
pub fn from_any<'py>(object: &Object<'py>, dtype: Option<&DType>) -> PyResult<Object<'py>> {
    if array::is_array(object)
        && dtype.is_none_or(|d| array::this(object).borrow().dtype().is_same(d))
    {
        return Ok(object.clone());
    }
    from_any_with(object, &Request::of(dtype), 0, MAXDIMS, Need::FORCE_CAST).map(|(made, _)| made)
}

/// The operand for an argument of a ufunc: Python numbers keep their weak type.
#[inline]
pub fn operand(object: &Object<'_>) -> PyResult<Operand> {
    if let Some(array) = array::extract(object) {
        return Ok(Operand::Array(array));
    }
    if object.is_exact_instance_of::<PyFloat>() {
        return Ok(object.extract::<f64>()?.into());
    }
    if object.is_exact_instance_of::<PyInt>() {
        return Ok(pyint::from_index(object)?.into());
    }
    if let Ok(value) = object.cast_exact::<PyComplex>() {
        return Ok(c128::new(value.real(), value.imag()).into());
    }
    to_array(object, None).map(Operand::Array)
}

/// A single element with a value, which may not be a sequence unless the dtype has fields: a new
/// array without dimensions (`PyArray_Pack`).
pub fn element(dtype: &DType, value: &Object<'_>) -> PyResult<NdArray> {
    use crate::runtime::OrRaise;
    let made = NdArray::zeros((), dtype).or_raise()?;
    // SAFETY: a new element.
    unsafe { pack::pack(value, dtype, made.data_ptr())? };
    Ok(made)
}

/// Assign to one element of a writeable array (`PyArray_Pack`).
///
/// # Safety
/// `at` must be the address of an element of `array`.
#[inline]
pub unsafe fn store(value: &Object<'_>, array: &NdArray, at: *mut u8) -> PyResult<()> {
    // SAFETY: the element is valid, and `array` keeps its memory alive.
    unsafe { pack::pack(value, array.dtype(), at) }
}
