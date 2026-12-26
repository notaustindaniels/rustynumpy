//! Objects that offer themselves as arrays: with a buffer, `__array_struct__`,
//! `__array_interface__` or `__array__` (`_array_from_array_like` and the functions it calls in
//! `_core/src/multiarray/ctors.c`).

use std::ffi::{c_char, c_int, c_void};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyCapsule, PyCapsuleMethods, PyDict, PyInt, PyList, PyMemoryView, PyString,
    PyTuple, PyType,
};
use rustynumpy_core::args::{MAXDIMS, Order, c_strides, checked_nbytes};
use rustynumpy_core::create;
use rustynumpy_core::dtype::{TypeArg, TypeNum};
use rustynumpy_core::warnings::Category;

use super::memory::{Memory, extent, from_memoryview, wrong_ndim};
use super::{NO_COPY, Request, pack};
use crate::array::buffer::Chunk;
use crate::array::lookup::{is_basic, on_instance};
use crate::array::{self, make};
use crate::dtype;
use crate::runtime::args::index_or;
use crate::runtime::warnings::warn;
use crate::runtime::{Object, OrRaise};

/// The array for an array-like object.
pub struct Converted<'py> {
    pub array: Object<'py>,
    /// Made by `__array__(copy=True)`, so that no other copy is necessary.
    pub copied: bool,
}

/// The array for an object that is no array itself; `None` if it does not offer one. `__array__`
/// gets to see the dtype and `copy`.
pub fn convert<'py>(
    object: &Object<'py>,
    request: Option<&Request<'py>>,
    copy: Option<bool>,
) -> PyResult<Option<Converted<'py>>> {
    if is_basic(object) {
        return Ok(None);
    }
    let not_copied = |array| Ok(Some(Converted { array, copied: false }));
    // Bytes and strings are scalars.
    // SAFETY: a valid object.
    let has_buffer = unsafe { ffi::PyObject_CheckBuffer(object.as_ptr()) } != 0
        && !object.is_instance_of::<PyBytes>()
        && !object.is_instance_of::<PyString>();
    if has_buffer && let Ok(view) = PyMemoryView::from(object) {
        return not_copied(from_memoryview(&view)?);
    }
    if let Some(array) = from_struct(object)? {
        return not_copied(array);
    }
    if let Some(array) = from_interface(object)? {
        return not_copied(array);
    }
    from_method(object, request, copy)
}

/// The attribute of a class instead of an instance is something like a property.
fn is_descriptor(object: &Object<'_>, attribute: &Object<'_>) -> bool {
    object.is_instance_of::<PyType>() && attribute.hasattr("__get__").unwrap_or(false)
}

// ---------------------------------------------------------------------------------------------
// __array_struct__

/// `PyArrayInterface` in `ndarraytypes.h`
#[repr(C)]
struct Interface {
    two: c_int,
    nd: c_int,
    typekind: c_char,
    itemsize: c_int,
    flags: c_int,
    shape: *mut isize,
    strides: *mut isize,
    data: *mut c_void,
    descr: *mut ffi::PyObject,
}

const F_CONTIGUOUS: c_int = 0x0002;
const NOT_SWAPPED: c_int = 0x0200;
const WRITEABLE: c_int = 0x0400;
const HAS_DESCR: c_int = 0x0800;

/// `PyArray_FromStructInterface`
fn from_struct<'py>(object: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let py = object.py();
    let Some(attribute) = on_instance(object, pyo3::intern!(py, "__array_struct__"))? else {
        return Ok(None);
    };
    let invalid = || PyValueError::new_err("invalid __array_struct__");
    let Ok(capsule) = attribute.cast_exact::<PyCapsule>() else {
        return if is_descriptor(object, &attribute) { Ok(None) } else { Err(invalid()) };
    };
    let pointer = capsule.pointer_checked(None).map_err(|_| invalid())?.cast::<Interface>();
    // SAFETY: a capsule without a name in this attribute holds this structure, says the protocol.
    let interface = unsafe { pointer.as_ref() };
    if interface.two != 2 {
        return Err(invalid());
    }
    let mut dtype = None;
    if interface.flags & HAS_DESCR != 0 {
        // SAFETY: the flag tells that it is an object.
        let given = unsafe { Bound::from_borrowed_ptr_or_opt(py, interface.descr) };
        dtype = given.and_then(|given| dtype::from_object(&given).ok());
    }
    let dtype = match dtype {
        Some(dtype) => dtype,
        None => {
            let order = if interface.flags & NOT_SWAPPED != 0 { '<' } else { '>' };
            let kind = interface.typekind as u8 as char;
            let name = format!("{order}{kind}{}", interface.itemsize);
            dtype::from_object(PyString::new(py, &name).as_any())?
        }
    };
    let ndim = usize::try_from(interface.nd).ok().filter(|&ndim| ndim <= MAXDIMS);
    let ndim = ndim.ok_or_else(wrong_ndim)?;
    // SAFETY: null or lists of `nd` numbers.
    let list = |list: *mut isize| unsafe {
        (!list.is_null()).then(|| std::slice::from_raw_parts(list, ndim))
    };
    let shape = list(interface.shape).unwrap_or(&[]);
    if shape.len() < ndim {
        return Err(invalid());
    }
    // Both the object and the capsule can own the memory.
    let owners = PyTuple::new(py, [object, &attribute])?.into_any();
    let memory = Memory {
        data: interface.data.cast(),
        dtype: &dtype,
        shape,
        strides: list(interface.strides),
        fortran: interface.flags & F_CONTIGUOUS != 0,
        writeable: interface.flags & WRITEABLE != 0,
        base: owners.clone(),
        owner: owners,
    };
    // SAFETY: the object promises that.
    unsafe { memory.into_array() }.map(Some)
}

// ---------------------------------------------------------------------------------------------
// __array_interface__

/// Is it what `descr` contains if there is nothing to tell (`_is_default_descr`)?
fn is_default_descr(descr: &Object<'_>, typestr: &Object<'_>) -> PyResult<bool> {
    let Ok(list) = descr.cast::<PyList>() else { return Ok(false) };
    if list.len() != 1 {
        return Ok(false);
    }
    let first = list.get_item(0)?;
    let Ok(field) = first.cast::<PyTuple>() else { return Ok(false) };
    if field.len() != 2 {
        return Ok(false);
    }
    let name = field.get_item(0)?;
    match name.cast::<PyString>() {
        Ok(name) if name.len()? == 0 => typestr.eq(field.get_item(1)?),
        _ => Ok(false),
    }
}

/// Where `__array_interface__` finds the elements.
enum Data<'py> {
    /// Nothing is said: the object itself is the element.
    Missing,
    Pointer {
        at: *mut u8,
        writeable: bool,
    },
    Buffer {
        chunk: Chunk,
        offset: isize,
        base: Object<'py>,
    },
}

/// `PyArray_FromInterface`
fn from_interface<'py>(object: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let py = object.py();
    let Some(interface) = on_instance(object, pyo3::intern!(py, "__array_interface__"))? else {
        return Ok(None);
    };
    let Ok(interface) = interface.cast::<PyDict>() else {
        if is_descriptor(object, &interface) {
            return Ok(None);
        }
        return Err(PyValueError::new_err("Invalid __array_interface__ value, must be a dict"));
    };
    let Some(typestr) = interface.get_item("typestr")? else {
        return Err(PyValueError::new_err("Missing __array_interface__ typestr"));
    };
    if !typestr.is_instance_of::<PyBytes>() && !typestr.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("__array_interface__ typestr must be a string"));
    }
    let mut dtype = dtype::from_object(&typestr)?;
    if dtype.num() == TypeNum::Void
        && let Some(descr) = interface.get_item("descr")?
        && !is_default_descr(&descr, &typestr)?
        && let Some(new) = dtype::optional_from_object(&descr)?
    {
        dtype = new;
    }

    let shape = match interface.get_item("shape")? {
        None if interface.contains("data")? => {
            return Err(PyValueError::new_err("Missing __array_interface__ shape"));
        }
        None => Vec::new(),
        Some(shape) => {
            let Ok(shape) = shape.cast::<PyTuple>() else {
                return Err(PyTypeError::new_err("shape must be a tuple"));
            };
            if shape.len() > MAXDIMS {
                return Err(PyValueError::new_err(format!(
                    "number of dimensions must be within [0, {MAXDIMS}], got {}",
                    shape.len()
                )));
            }
            integers(shape)?
        }
    };
    let data = find_data(object, interface)?;
    // The errors of the shape come before those of the strides.
    let lengths = make::lengths(&shape)?;
    let new_array = || create::zeros_order(&lengths, &dtype, Order::C).or_raise();
    let made = match &data {
        Data::Missing => {
            let made = new_array()?;
            if made.size() > 1 {
                return Err(PyValueError::new_err("cannot coerce scalar to array with size > 1"));
            }
            // An array without elements needs an object that could be one, too.
            let element = if made.size() == 1 {
                made.clone()
            } else {
                create::zeros((), made.dtype()).or_raise()?
            };
            // SAFETY: the only element of a new array.
            unsafe { pack::pack(object, element.dtype(), element.data_ptr())? };
            Some(array::new(py, made)?)
        }
        Data::Pointer { at, .. } if at.is_null() => {
            let sized = new_array()?;
            if sized.size() != 0 && sized.dtype().itemsize() != 0 {
                return Err(PyValueError::new_err(
                    "data is NULL but array contains data, in older versions of NumPy this may \
                     have used the scalar path.  To get the scalar path you must leave the data \
                     field undefined.",
                ));
            }
            None
        }
        _ => {
            checked_nbytes(&lengths, dtype.itemsize()).or_raise()?;
            None
        }
    };

    let strides = match interface.get_item("strides")? {
        Some(strides) if !strides.is_none() => {
            let Ok(strides) = strides.cast::<PyTuple>() else {
                return Err(PyTypeError::new_err("strides must be a tuple"));
            };
            if strides.len() != shape.len() {
                return Err(PyValueError::new_err("mismatch in length of strides and shape"));
            }
            Some(integers(strides)?)
        }
        _ => None,
    };
    if let Some(made) = made {
        // Strides mean nothing without a second element.
        return Ok(Some(made));
    }
    if let Data::Pointer { at, .. } = &data
        && at.is_null()
    {
        // Nothing to point to: NumPy allocates memory, but keeps the object as well.
        let made = create::zeros_order(&lengths, &dtype, Order::C).or_raise()?;
        let made = array::new(py, made)?;
        array::set_base(&made, object.clone())?;
        return Ok(Some(made));
    }
    let (at, writeable, base, owner) = match data {
        Data::Missing => (std::ptr::null_mut(), true, object.clone(), object.clone()),
        Data::Pointer { at, writeable } => (at, writeable, object.clone(), object.clone()),
        Data::Buffer { chunk, offset, base } => {
            // NumPy reads outside of the buffer if the numbers are wrong.
            let packed = c_strides(&lengths, dtype.itemsize());
            let own = strides.as_deref().unwrap_or(&packed);
            let inside = extent(dtype.itemsize(), &lengths, own).is_some_and(|(low, high)| {
                low == high
                    || (offset.checked_add(low).is_some_and(|n| n >= 0)
                        && offset.checked_add(high).is_some_and(|n| n <= chunk.len as isize))
            });
            if !inside {
                return Err(PyValueError::new_err(
                    "__array_interface__ data is too small for the requested array",
                ));
            }
            let at = chunk.pointer.wrapping_offset(offset);
            (at, chunk.writeable, base, chunk.owner.into_bound(py))
        }
    };
    let memory = Memory {
        data: at,
        dtype: &dtype,
        shape: &shape,
        strides: strides.as_deref(),
        fortran: false,
        writeable,
        base,
        owner,
    };
    // SAFETY: the object promises that its pointer is valid, and buffers were checked.
    unsafe { memory.into_array() }.map(Some)
}

fn integers(values: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    values.iter().map(|value| index_or(&value, "an integer is required")).collect()
}

fn find_data<'py>(object: &Object<'py>, interface: &Bound<'py, PyDict>) -> PyResult<Data<'py>> {
    let Some(data) = interface.get_item("data")? else { return Ok(Data::Missing) };
    if let Ok(pair) = data.cast::<PyTuple>() {
        if pair.len() != 2 {
            return Err(PyTypeError::new_err(
                "__array_interface__ data must be a 2-tuple with (data pointer integer, read-only \
                 flag)",
            ));
        }
        let pointer = pair.get_item(0)?;
        if !pointer.is_instance_of::<PyInt>() {
            return Err(PyTypeError::new_err(
                "first element of __array_interface__ data tuple must be an integer.",
            ));
        }
        // SAFETY: an `int`.
        let at = unsafe { ffi::PyLong_AsVoidPtr(pointer.as_ptr()) };
        if at.is_null()
            && let Some(error) = PyErr::take(object.py())
        {
            return Err(error);
        }
        let writeable = !pair.get_item(1)?.is_truthy()?;
        return Ok(Data::Pointer { at: at.cast(), writeable });
    }
    let base = if data.is_none() { object.clone() } else { data };
    let chunk = Chunk::plain(&base)?;
    let offset = match interface.get_item("offset")? {
        None => 0,
        Some(offset) => {
            // SAFETY: a valid object.
            let value = unsafe { ffi::PyLong_AsLongLong(offset.as_ptr()) };
            if value == -1 && PyErr::take(object.py()).is_some() {
                return Err(PyTypeError::new_err("__array_interface__ offset must be an integer"));
            }
            value as isize
        }
    };
    Ok(Data::Buffer { chunk, offset, base })
}

// ---------------------------------------------------------------------------------------------
// __array__

/// `PyArray_FromArrayAttr_int`
fn from_method<'py>(
    object: &Object<'py>,
    request: Option<&Request<'py>>,
    copy: Option<bool>,
) -> PyResult<Option<Converted<'py>>> {
    let py = object.py();
    let Some(method) = on_instance(object, pyo3::intern!(py, "__array__"))? else {
        return Ok(None);
    };
    if is_descriptor(object, &method) {
        return Ok(None);
    }
    let dtype = match request {
        Some(request) => request.dtype_object(py)?,
        None => None,
    };
    let args = match dtype {
        Some(dtype) => PyTuple::new(py, [dtype])?,
        None => PyTuple::empty(py),
    };
    let mut copied = copy == Some(true);
    let result = match copy {
        // Only what is not the default is passed, because old methods do not know the argument.
        None => method.call1(&args)?,
        Some(copy) => {
            let kwargs = PyDict::new(py);
            kwargs.set_item(pyo3::intern!(py, "copy"), PyBool::new(py, copy))?;
            match method.call(&args, Some(&kwargs)) {
                Ok(result) => result,
                Err(error) if lacks_copy(py, &error) => {
                    warn(
                        py,
                        Category::Deprecation,
                        "__array__ implementation doesn't accept a copy keyword, so passing \
                         copy=False failed. __array__ must implement 'dtype' and 'copy' keyword \
                         arguments. To learn more, see the migration guide \
                         https://numpy.org/devdocs/numpy_2_0_migration_guide.html\
                         #adapting-to-changes-in-the-copy-keyword",
                    )?;
                    if !copy {
                        return Err(PyValueError::new_err(NO_COPY));
                    }
                    copied = false;
                    method.call1(&args)?
                }
                Err(error) => return Err(error),
            }
        }
    };
    if !array::is_array(&result) {
        return Err(PyValueError::new_err("object __array__ method not producing an array"));
    }
    Ok(Some(Converted { array: result, copied }))
}

/// Did the call fail because the method has no argument `copy`?
fn lacks_copy(py: Python<'_>, error: &PyErr) -> bool {
    error.is_instance_of::<PyTypeError>(py)
        && error.value(py).str().is_ok_and(|text| {
            text.to_string_lossy().contains("__array__() got an unexpected keyword argument 'copy'")
        })
}

impl<'py> Request<'py> {
    /// The dtype as an object, unless only a class was asked for.
    fn dtype_object(&self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        match (&self.object, &self.arg) {
            (Some(object), Some(TypeArg::Instance(_))) => Ok(Some(object.clone())),
            (None, Some(TypeArg::Instance(dtype))) => dtype::object(py, dtype).map(Some),
            _ => Ok(None),
        }
    }
}
