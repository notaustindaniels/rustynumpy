//! The compiled modules of `numpy.random`.

mod bitgens;
mod capi;
mod docs;
mod draw;
mod function;
mod generator;
mod integers;
mod legacy;
mod sampling;
mod seed;
mod state;

use crate::array::storage::Checked;
use crate::prelude::*;
use crate::support::convert::shape_arg;
use crate::support::docs::{Docs, class_doc, document, document_attributes, document_functions};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::sync::PyOnceLock;
use pyo3::types::PyInt;
use rustynumpy_core::Element;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::random_kernels::{ErrorKind as RandomErrorKind, RandomError, constraints};

/// Creates one of the modules, or returns `None` if there is none of that name.
pub fn create<'py>(py: Python<'py>, name: &str) -> PyResult<Option<Bound<'py, PyModule>>> {
    static READY: PyOnceLock<()> = PyOnceLock::new();
    let module = match name {
        "_common" => common,
        "_bounded_integers" => bounded_integers,
        "bit_generator" => seed::module,
        "_mt19937" => bitgens::mt19937_module,
        "_pcg64" => bitgens::pcg64_module,
        "_philox" => bitgens::philox_module,
        "_sfc64" => bitgens::sfc64_module,
        "_generator" => generator::module,
        "mtrand" => legacy::module,
        _ => return Ok(None),
    };
    READY.get_or_try_init(py, || {
        seed::init(py)?;
        bitgens::init(py)?;
        generator::init(py)?;
        legacy::init(py)?;
        function::init(py)?;
        for class in seed::CLASSES
            .iter()
            .chain(&bitgens::CLASSES)
            .chain([&&generator::GENERATOR, &&legacy::RANDOM_STATE])
        {
            function::wrap_methods(&class.bind(py))?;
        }
        Ok::<_, PyErr>(())
    })?;
    if name != "bit_generator" {
        // Defines the abstract classes that the others need.
        native(py, "bit_generator")?;
    }
    module(py).map(Some)
}

/// Another module of this library.
fn native<'py>(py: Python<'py>, name: &str) -> PyResult<Obj<'py>> {
    py.import(concat!(package!(), "._rust"))?.getattr(name)
}

/// The package itself, `np`.
fn np(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import(package!())
}

fn common(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._common"))?;
    m.setattr(
        "namedtuple",
        imported_from!(py, "collections", "namedtuple")?,
    )?;
    m.setattr("np", np(py)?)?;
    m.setattr("sys", py.import("sys")?)?;
    m.setattr("interface", bitgens::interface(py)?)?;
    m.setattr("__all__", ["interface"])?;
    capi::common(&m)?;
    Ok(m)
}

fn bounded_integers(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._bounded_integers"))?;
    m.setattr("np", np(py)?)?;
    m.setattr("__all__", PyList::empty(py))?;
    capi::bounded(&m)?;
    Ok(m)
}

/// Runs `f` while holding a lock, like `with lock:`.
///
/// Locks are reentrant: `f` must not hold references into a generator while it
/// calls Python code.
fn with_lock<T>(lock: &Obj<'_>, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    /// Releases the lock if `f` panics.
    struct Guard<'a, 'py>(&'a Obj<'py>);

    impl Guard<'_, '_> {
        fn exit(&self) -> PyResult<()> {
            let py = self.0.py();
            let none = py.None();
            self.0
                .call_method1(intern!(py, "__exit__"), (&none, &none, &none))?;
            Ok(())
        }
    }

    impl Drop for Guard<'_, '_> {
        fn drop(&mut self) {
            if let Err(err) = self.exit() {
                err.write_unraisable(self.0.py(), Some(self.0));
            }
        }
    }

    lock.call_method0(intern!(lock.py(), "__enter__"))?;
    let guard = Guard(lock);
    let result = f();
    let released = guard.exit();
    std::mem::forget(guard);
    released.and(result)
}

/// Converts an argument that is a C integer in Cython. Everything with
/// `__int__` is allowed, so floats are truncated.
///
/// The message for a number that does not fit depends on whether Cython reads the digits of
/// the number itself: up to two of 30 bits each if the type has more bits than one digit.
fn c_integer<T: TryFrom<i128>>(obj: &Obj<'_>, c_name: &str) -> PyResult<T> {
    // SAFETY: only looks at the slots of a valid type.
    let has_int = unsafe {
        let number = (*ffi::Py_TYPE(obj.as_ptr())).tp_as_number;
        !number.is_null() && (*number).nb_int.is_some()
    };
    if !has_int {
        return Err(PyTypeError::new_err("an integer is required"));
    }
    // SAFETY: calls that slot on a live object.
    let number =
        unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Long(obj.as_ptr()))? };
    let value: i128 = match number.extract() {
        Ok(value) => value,
        Err(_) if number.lt(0)? => i128::MIN,
        Err(_) => i128::MAX,
    };
    T::try_from(value).map_err(|_| {
        let is_unsigned = T::try_from(-1).is_err();
        PyOverflowError::new_err(if is_unsigned && value < 0 {
            format!("can't convert negative value to {c_name}")
        } else if is_unsigned && u64::try_from(value).is_err() {
            "Python int too large to convert to C unsigned long".to_owned()
        } else if !is_unsigned && value.unsigned_abs() >> 60 != 0 {
            let read_as = if size_of::<T>() == 4 { "int" } else { "long" };
            format!("Python int too large to convert to C {read_as}")
        } else {
            format!("value too large to convert to {c_name}")
        })
    })
}

/// Converts an argument that is a `Py_ssize_t` in Cython: anything with `__index__`.
fn c_ssize(obj: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: plain C API calls on live objects.
    unsafe {
        let index = Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Index(obj.as_ptr()))?;
        match ffi::PyLong_AsSsize_t(index.as_ptr()) {
            -1 => PyErr::take(obj.py()).map_or(Ok(-1), Err),
            value => Ok(value),
        }
    }
}

/// `np.any(np.<ufunc>(a, b))`
fn any_of<'py>(ufunc: &str, a: &Obj<'py>, b: &Obj<'py>) -> PyResult<bool> {
    let np = np(a.py())?;
    let truth = np.getattr(ufunc)?.call1((a, b))?;
    np.call_method1("any", (truth,))?.is_truthy()
}

/// `np.all(np.<ufunc>(a, b))`
fn all_of<'py>(ufunc: &str, a: &Obj<'py>, b: &Obj<'py>) -> PyResult<bool> {
    let np = np(a.py())?;
    let truth = np.getattr(ufunc)?.call1((a, b))?;
    np.call_method1("all", (truth,))?.is_truthy()
}

/// The number of elements that NumPy computes for a shape. The product can wrap around.
fn product(shape: &[isize]) -> isize {
    shape.iter().fold(1, |n, &dim| n.wrapping_mul(dim))
}

/// The product of the lengths in the argument `size`. `None` means that there may be something
/// wrong with it, which only `np.prod(size)` knows, whose error comes before the one about the
/// shape. This includes everything but integers: bytes or objects with `__index__` can be the shape
/// of an array, but have no product.
fn size_product(size: &Obj<'_>) -> Option<isize> {
    let is_int = |obj: &Obj<'_>| obj.is_exact_instance_of::<PyInt>();
    let is_plain = match size.cast::<PyTuple>() {
        Ok(size) => size.iter().all(|dim| is_int(&dim)),
        Err(_) => is_int(size),
    };
    let shape = if is_plain { shape_arg(size).ok() } else { None };
    shape.map(|shape| product(&shape))
}

/// `np.prod(size) == 0`
fn is_empty_size(size: &Obj<'_>) -> PyResult<bool> {
    match size_product(size) {
        Some(product) => Ok(product == 0),
        None => np(size.py())?.call_method1("prod", (size,))?.eq(0),
    }
}

/// The dtype of a Rust number type.
fn dtype_of<T: Element>() -> DType {
    DTypeClass::Num(T::TYPE).default_dtype()
}

/// A new one-dimensional array with these elements.
fn array_of<'py, T: Element>(py: Python<'py>, values: &[T]) -> PyResult<Arr<'py>> {
    let array = PyArray::empty(py, &[values.len() as isize], &dtype_of::<T>(), Order::C)?;
    // SAFETY: a new contiguous array of that many elements.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), array.data().cast(), values.len());
    }
    Ok(array)
}

/// The elements of an array.
///
/// # Safety
/// The array must be contiguous and aligned, and have the type `T`.
unsafe fn elements<'a, T: Element>(array: &'a Arr<'_>) -> &'a [T] {
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts(array.data().cast(), array.size()) }
}

/// The elements of a one-dimensional array or sequence.
fn elements_of<T: Element>(obj: &Obj<'_>) -> PyResult<Vec<T>> {
    let wanted = ArrayFlags::CARRAY | ArrayFlags::FORCECAST;
    let array = crate::array::ctors::as_array_of(obj, &dtype_of::<T>(), wanted)?;
    // SAFETY: a contiguous and aligned array of this type.
    Ok(unsafe { elements(&array) }.to_vec())
}

/// The exception for an error of the kernels.
fn random_error(err: RandomError) -> PyErr {
    let message = err.message().to_owned();
    match err.kind() {
        RandomErrorKind::Type => PyTypeError::new_err(message),
        RandomErrorKind::Overflow => PyOverflowError::new_err(message),
        RandomErrorKind::Memory => pyo3::exceptions::PyMemoryError::new_err(message),
        _ => pyo3::exceptions::PyValueError::new_err(message),
    }
}

trait OrRaiseRandom<T> {
    fn or_raise(self) -> PyResult<T>;
}

impl<T> OrRaiseRandom<T> for Result<T, RandomError> {
    fn or_raise(self) -> PyResult<T> {
        self.map_err(random_error)
    }
}

/// `self.__class__.__name__`
fn class_name<'py>(obj: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = obj.py();
    obj.getattr(intern!(py, "__class__"))?
        .getattr(intern!(py, "__name__"))
}

/// The class attributes of `Generator` and `RandomState`.
fn class_attributes(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let attributes = PyDict::new(py);
    attributes.set_item("_poisson_lam_max", constraints::POISSON_LAM_MAX)?;
    Ok(attributes)
}

/// Finishes the functions of a module. Those with the given names appear as if they came
/// from the package `random`, where users find them.
fn finish_functions(m: &Bound<'_, PyModule>, docs: &'static Docs, public: &[&str]) -> PyResult<()> {
    document_functions(m, docs)?;
    function::wrap_functions(m)?;
    public
        .iter()
        .try_for_each(|name| set_module(&m.getattr(*name)?))
}

fn set_module(function: &Obj<'_>) -> PyResult<()> {
    function.setattr("__module__", full_name!(".random"))
}
