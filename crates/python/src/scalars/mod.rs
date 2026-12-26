//! NumPy scalars (`_core/src/multiarray/scalartypes.c.src`, `scalarapi.c`,
//! `_core/src/umath/scalarmath.c.src`).
//!
//! | file | contents |
//! |---|---|
//! | [`types`] | the types and their place in the hierarchy |
//! | [`layout`] | the memory of the instances |
//! | [`create`] | `np.float32(object)` and the other constructors |
//! | [`generic`] | the attributes and methods that all scalars share with arrays |
//! | [`methods`] | methods of single types |
//! | [`math`], [`number`](mod@number) | operators of numbers |
//! | [`quick`] | short cuts for the frequent operations |
//! | [`text`] | `repr`, `str`, `format` and the functions for digits |
//! | [`void`], [`object`] | items of `numpy.void`, and `numpy.object_` |
//! | [`buffer`] | the buffer protocol |
//! | [`hash`] | hashes |
//! | [`pickle`] | pickling and copying |
//!
//! [`from_ptr`] and [`from_array0d`] make scalars from elements, [`to_array0d`] is the way back.

pub mod buffer;
pub mod create;
pub mod generic;
pub mod hash;
pub mod layout;
pub mod math;
pub mod methods;
mod number;
pub mod object;
pub mod pickle;
mod quick;
pub mod text;
pub mod types;
pub mod void;

use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyString, PyType};
use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, DTypeClass, ScalarType, TypeNum};

use crate::runtime::{Object, OrRaise, imports, objects};
use crate::{array, dtype};
use layout::{Kind, Void, for_kind};

/// Is the object an instance of `numpy.generic` (`PyArray_IsScalar(object, Generic)`)?
#[inline]
pub fn is_scalar(object: &Object<'_>) -> bool {
    types::GENERIC.is_instance(object)
}

/// Is it a scalar of a builtin dtype, and not of a subclass?
#[inline]
pub fn is_exact_scalar(object: &Object<'_>) -> bool {
    types::exact(object.get_type_ptr()).is_some()
}

/// The value of a NumPy integer as an index; `None` for all other objects.
#[inline]
pub fn exact_index(object: &Object<'_>) -> Option<isize> {
    use number::{Loose, Loosen};
    let num = types::exact(object.get_type_ptr()).filter(|num| num.is_integer())?;
    let value = for_kind!(num,
        // SAFETY: the type was checked.
        K => unsafe { layout::value::<K>(object.as_ptr()) }.loosen(),
        _ => return None,
    );
    match value {
        Loose::Signed(value) => isize::try_from(value).ok(),
        Loose::Unsigned(value) => isize::try_from(value).ok(),
        _ => None,
    }
}

/// The scalar for an array without dimensions (`PyArray_ToScalar`).
#[inline]
pub fn from_array0d<'py>(array: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: the only element of the array.
    unsafe { element_at(array, |handle| Ok(handle.data_ptr())) }
}

/// The scalar for the element of an array object that `find` looks for. This is quicker than
/// [`from_ptr`] with a handle.
///
/// # Safety
/// `find` must return the address of an element.
#[inline]
pub unsafe fn element_at<'py>(
    array: &Object<'py>,
    find: impl FnOnce(&NdArray) -> PyResult<*mut u8>,
) -> PyResult<Object<'py>> {
    let (dtype, at) = {
        let handle = array::this(array).borrow();
        let at = find(&handle)?;
        // SAFETY: the caller promises an element.
        if let Some(number) = unsafe { plain_number(array.py(), &handle, at) } {
            return number;
        }
        (handle.dtype().clone(), at)
    };
    // SAFETY: as above. No Python code runs that could give the array other memory before the element
    // is read.
    unsafe { from_ptr(&dtype, at, array) }
}

/// The scalar for the frequent types, for which no reference to the array is needed.
///
/// # Safety
/// `at` must be the address of an element of the array.
#[inline]
unsafe fn plain_number<'py>(
    py: Python<'py>,
    handle: &NdArray,
    at: *const u8,
) -> Option<PyResult<Object<'py>>> {
    let dtype = handle.dtype();
    if dtype.is_swapped() {
        return None;
    }
    // SAFETY: passed on.
    unsafe { number(py, dtype.num(), at) }
}

/// The scalar for a number in native byte order; `None` for other types.
///
/// # Safety
/// `at` must be the address of an element of the type.
#[inline]
pub unsafe fn number<'py>(
    py: Python<'py>,
    num: TypeNum,
    at: *const u8,
) -> Option<PyResult<Object<'py>>> {
    // SAFETY: passed on.
    for_kind!(num, K => Some(layout::make::<K>(py, unsafe { read::<K>(at) })), _ => None)
}

/// # Safety
/// `at` must be the address of an element of the type.
#[inline(always)]
unsafe fn read<K: Kind>(at: *const u8) -> K::Value {
    use rustynumpy_core::element::Element;
    // SAFETY: passed on.
    unsafe { K::Value::read(at) }
}

/// The scalar for an element (`PyArray_Scalar`). Elements of object arrays are returned as they are,
/// and elements with fields stay a view of the array.
///
/// # Safety
/// `at` must be the address of an element of the array `base`, and `dtype` that of the element.
#[inline]
pub unsafe fn from_ptr<'py>(
    dtype: &DType,
    at: *mut u8,
    base: &Object<'py>,
) -> PyResult<Object<'py>> {
    let py = base.py();
    if !dtype.is_swapped()
        // SAFETY: passed on.
        && let Some(number) = unsafe { number(py, dtype.num(), at) }
    {
        return number;
    }
    // SAFETY: passed on.
    unsafe { other_from_ptr(dtype, at, base) }
}

/// The scalar for an element that has been cut out of the array `base`, as an array without
/// dimensions. Unlike [`from_ptr`], this takes the memory from `element`, so that `base` may have
/// got other memory since then.
pub fn from_element<'py>(element: NdArray, base: &Object<'py>) -> PyResult<Object<'py>> {
    debug_assert_eq!(element.ndim(), 0);
    if element.dtype().num() == TypeNum::Void {
        return void_from_element(element, base);
    }
    // SAFETY: the only element, which `element` keeps alive. For these types `base` is not used.
    unsafe { from_ptr(element.dtype(), element.data_ptr(), base) }
}

fn void_from_element<'py>(element: NdArray, base: &Object<'py>) -> PyResult<Object<'py>> {
    let py = base.py();
    let owner = array::this(base);
    let is_own = owner.borrow().dtype().is_copy_of(element.dtype());
    let descr = if is_own { owner.dtype_object(py)? } else { dtype::object(py, element.dtype())? };
    let class = void_class(py, element.dtype())?;
    match element.dtype().has_fields() {
        true => layout::make_void(&class, element, descr, Some(base)),
        false => layout::make_void(&class, element.copy().or_raise()?, descr, None),
    }
}

/// [`from_ptr`] for elements that are no numbers in native byte order.
///
/// # Safety
/// As above.
unsafe fn other_from_ptr<'py>(
    dtype: &DType,
    at: *mut u8,
    base: &Object<'py>,
) -> PyResult<Object<'py>> {
    let py = base.py();
    // SAFETY: the caller promises an element.
    let bytes = || unsafe { std::slice::from_raw_parts(at, dtype.itemsize()) };
    let num = dtype.num();
    match num {
        TypeNum::String => {
            let bytes = bytes();
            let length = bytes.iter().rposition(|&b| b != 0).map_or(0, |last| last + 1);
            make_bytes(py, &bytes[..length])
        }
        TypeNum::Unicode => {
            // SAFETY: passed on.
            let text = unsafe { objects::load(py, dtype, at)? };
            make_text(&text)
        }
        TypeNum::DateTime | TypeNum::TimeDelta => {
            let mut value = [0u8; 8];
            value.copy_from_slice(bytes());
            let value = i64::from_ne_bytes(value);
            let value = if dtype.is_swapped() { value.swap_bytes() } else { value };
            let class = match num {
                TypeNum::DateTime => &types::DATETIME64,
                _ => &types::TIMEDELTA64,
            };
            layout::make_datetime(py, class, value, dtype.datetime_meta())
        }
        TypeNum::Void => {
            let element = {
                let handle = array::this(base).borrow();
                let storage = handle.storage();
                let start = (at as usize).wrapping_sub(storage.as_ptr() as usize);
                let end = start.checked_add(dtype.itemsize());
                // The scalar will keep the memory that the array has now. An iterator, for example,
                // may still walk through what the array had before `resize`.
                if dtype.itemsize() != 0 && end.is_none_or(|end| end > storage.nbytes()) {
                    return Err(PyRuntimeError::new_err(
                        "the array has been given other memory while its elements were in use",
                    ));
                }
                // SAFETY: a single element of the array.
                unsafe { handle.view_raw(at, dtype.clone(), Dims::new(), Strides::new()) }
            };
            void_from_element(element, base)
        }
        // SAFETY: passed on.
        TypeNum::Object | TypeNum::VString | TypeNum::User => unsafe {
            objects::load(py, dtype, at)
        },
        // SAFETY: passed on.
        _ => for_kind!(num,
            K => layout::make::<K>(py, unsafe { layout::read_swapped::<K>(at) }),
            _ => unreachable!("all types were listed")
        ),
    }
}

/// The type of the elements of a `void` dtype: `numpy.void` or a class derived from it.
pub fn void_class<'py>(py: Python<'py>, dtype: &DType) -> PyResult<Bound<'py, PyType>> {
    match dtype.scalar_type() {
        Some(ScalarType::Record) => Ok(imports::RECORD.get(py)?.clone().cast_into()?),
        Some(ScalarType::Other { class, .. }) => {
            let class = dtype::attached(py, class);
            match class.cast_into::<PyType>() {
                Ok(class) if is_void_class(&class) => Ok(class),
                _ => types::VOID.get(py),
            }
        }
        None => types::VOID.get(py),
    }
}

fn is_void_class(class: &Bound<'_, PyType>) -> bool {
    // SAFETY: both are types.
    unsafe { ffi::PyType_IsSubtype(class.as_type_ptr(), types::VOID.as_ptr()) != 0 }
}

/// A new `numpy.bytes_`.
pub fn make_bytes<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Object<'py>> {
    make_bytes_as(&types::BYTES.get(py)?, bytes)
}

/// A new instance of `numpy.bytes_` or a class derived from it.
fn make_bytes_as<'py>(class: &Bound<'py, PyType>, bytes: &[u8]) -> PyResult<Object<'py>> {
    let made = layout::allocate(class, bytes.len())?;
    // SAFETY: a new `bytes` object of this length, followed by a zero.
    unsafe {
        let raw = made.as_ptr().cast::<ffi::PyBytesObject>();
        // The hash is not known yet.
        #[allow(deprecated)]
        (&raw mut (*raw).ob_shash).write(-1);
        let to = ffi::PyBytes_AS_STRING(made.as_ptr()).cast_mut().cast::<u8>();
        to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
    }
    Ok(made)
}

/// The `numpy.str_` with the text of a Python string.
pub fn make_text<'py>(text: &Object<'py>) -> PyResult<Object<'py>> {
    let py = text.py();
    let class = types::STR.get(py)?;
    create::superclass_new(
        &raw mut ffi::PyUnicode_Type,
        &class,
        (text,).into_pyobject(py)?.as_any(),
        None,
    )
}

/// The scalar for the only element of `element`, which belongs to nobody else.
pub fn from_handle<'py>(py: Python<'py>, element: NdArray) -> PyResult<Object<'py>> {
    // SAFETY: the only element.
    if let Some(number) = unsafe { plain_number(py, &element, element.data_ptr()) } {
        return number;
    }
    from_array0d(&array::new(py, element)?)
}

/// The builtin type a scalar belongs to; that of the base class for subclasses. `None` if it is no
/// scalar, or one of a dtype that was registered later.
#[inline]
pub fn number_of(object: &Object<'_>) -> Option<TypeNum> {
    let class = object.get_type_ptr();
    if let Some(num) = types::exact(class) {
        return Some(num);
    }
    if !is_scalar(object) {
        return None;
    }
    types::CONCRETE.iter().find(|(_, own)| own.is_instance(object)).map(|(num, _)| *num)
}

/// The dtype of a scalar (`PyArray_DescrFromScalar`).
pub fn dtype_of(object: &Object<'_>) -> PyResult<DType> {
    match number_of(object) {
        Some(TypeNum::String) => Ok(DType::bytes(object.cast::<PyBytes>()?.as_bytes().len())),
        Some(TypeNum::Unicode) => Ok(DType::str_(object.cast::<PyString>()?.len()?)),
        Some(TypeNum::DateTime | TypeNum::TimeDelta) => Ok(match layout::datetime_of(object) {
            Some((TypeNum::DateTime, _, meta)) => DType::datetime(meta),
            Some((_, _, meta)) => DType::timedelta(meta),
            None => unreachable!("the type was checked"),
        }),
        Some(TypeNum::Void) => match Void::of(object) {
            Some(void) => Ok(void.element().dtype().clone()),
            None => unreachable!("the type was checked"),
        },
        Some(num) => Ok(DType::builtin(num)),
        None => dtype::convert::from_scalar_type(&object.get_type()),
    }
}

/// The object for the dtype of a scalar.
pub fn dtype_object_of<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    match Void::of(object) {
        Some(void) => Ok(void.dtype(object.py())),
        None => dtype::object(object.py(), &dtype_of(object)?),
    }
}

/// The value of a scalar as an array without dimensions (`PyArray_FromScalar`). It is a new one,
/// except for elements with fields of an array, which share its memory.
pub fn to_array0d(object: &Object<'_>) -> PyResult<NdArray> {
    let Some(num) = number_of(object) else {
        let dtype = dtype_of(object)?;
        let made = NdArray::zeros((), &dtype).or_raise()?;
        // SAFETY: a new element. Dtypes that were registered know their scalars.
        match dtype.class() {
            DTypeClass::User(_) => unsafe {
                objects::store(object, &dtype, made.data_ptr())?;
            },
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "a scalar of type '{}' has no dtype",
                    objects::type_name(object)
                )));
            }
        }
        return Ok(made);
    };
    let filled = |bytes: &[u8], dtype: DType| {
        let made = NdArray::zeros((), &dtype).or_raise()?;
        // SAFETY: a new element with room for as many bytes as the dtype says.
        unsafe { made.data_ptr().copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        Ok(made)
    };
    match num {
        TypeNum::String => {
            let bytes = object.cast::<PyBytes>()?.as_bytes();
            // An array of text without a length gets room for one character.
            filled(bytes, DType::bytes(bytes.len().max(1)))
        }
        TypeNum::Unicode => {
            let text = object.cast::<PyString>()?;
            let made = NdArray::zeros((), DType::str_(text.len()?.max(1))).or_raise()?;
            // SAFETY: a new element with room for as many code points as the string has.
            let failed = unsafe {
                let to = made.data_ptr().cast();
                ffi::PyUnicode_AsUCS4(text.as_ptr(), to, text.len()? as isize, 0).is_null()
            };
            if failed && text.len()? > 0 { Err(PyErr::fetch(object.py())) } else { Ok(made) }
        }
        TypeNum::DateTime | TypeNum::TimeDelta => {
            let Some((num, value, meta)) = layout::datetime_of(object) else {
                unreachable!("the type was checked");
            };
            let dtype = match num {
                TypeNum::DateTime => DType::datetime(meta),
                _ => DType::timedelta(meta),
            };
            filled(&value.to_ne_bytes(), dtype)
        }
        TypeNum::Void => {
            let Some(void) = Void::of(object) else { unreachable!("the type was checked") };
            match void.base(object.py()) {
                Some(_) => Ok(void.element().clone()),
                None => void.element().copy().or_raise(),
            }
        }
        _ => for_kind!(num,
            K => {
                // SAFETY: the type was checked.
                let value = unsafe { layout::value::<K>(object.as_ptr()) };
                Ok(NdArray::from_elem(value).with_dtype(DType::builtin(K::NUM)))
            },
            _ => Err(pyo3::exceptions::PyTypeError::new_err("an object is no scalar")),
        ),
    }
}

/// [`to_array0d`] as an array object. Its base is the scalar if they share memory.
pub fn to_array_object<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    let py = object.py();
    let handle = to_array0d(object)?;
    match Void::of(object) {
        Some(void) => {
            let shared = void.base(py).map(|_| object.clone());
            let made = array::create(py, &array::NDARRAY.get(py)?, handle, None, shared)?;
            array::keep_dtype_object(&made, &void.dtype(py));
            Ok(made)
        }
        None => array::new(py, handle),
    }
}
