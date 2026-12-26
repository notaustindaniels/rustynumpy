//! Things that C code can do with arrays, scalars and dtypes and Python code
//! cannot, or not directly.

use super::arguments::{no_arguments, single, unpack, unpack_optional};
use crate::array::ctors::{Memory, Wanted, check_from_any, from_array, new_copy, view_memory};
use crate::array::{element, file, object};
use crate::castingimpl;
use crate::descr::{HostData, fields};
use crate::prelude::*;
use crate::scalar::{self, VoidScalarObject};
use crate::support::convert::{parsed_int, parsed_long, parsed_ssize, wrong_argument};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::PyFloat;
use rustynumpy_core::dims::MAXDIMS;
use std::ffi::{CStr, c_int as int, c_void};
use std::ptr::null_mut;
use std::sync::atomic::AtomicIsize;

/// `fromstring_null_term_c_api(text)`: the numbers in a text that ends with a zero
/// byte (`PyArray_FromString` without a length).
pub fn fromstring_null_term<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let text = single(args, "fromstring_null_term_c_api")?;
    // SAFETY: returns the start of a text that ends with a zero byte, or fails.
    let text = unsafe {
        let start = ffi::PyBytes_AsString(text.as_ptr());
        if start.is_null() {
            return Err(PyErr::fetch(py));
        }
        CStr::from_ptr(start)
    };
    let dtype = DType::builtin(TypeNum::Double);
    Ok(file::from_text(py, text.to_bytes(), &dtype, None, " ")?.into_any())
}

/// `create_custom_field_dtype(dtype, type, error_path)`: a struct with a single
/// object in it, whose scalar type can be any class.
///
/// C code gets such a dtype from `PyArray_RegisterDataType`. It has to fill in a
/// struct for that, and `error_path` chooses a mistake to make there. Nothing can
/// go wrong here, so all that is left of these mistakes is what NumPy says about
/// them. In NumPy the dtype has a class and a number of its own; here it has those
/// of `void`, and so can be compared with such dtypes and cast to them.
pub fn custom_field_dtype<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [descr, class, error_path] = unpack(args, "create_custom_field_dtype")?;
    let Ok(descr) = descr.cast::<PyDescr>() else {
        return Err(wrong_argument("", 1, full_name!(".dtype"), descr));
    };
    let Ok(class) = class.cast::<PyType>() else {
        return Err(wrong_argument("", 2, "type", class));
    };
    let error_path = parsed_int(error_path)?;
    let dtype = descr.dtype();
    let is_single_field = dtype.num() == TypeNum::Void
        && fields(dtype).is_some_and(|fields| fields.len() == 1)
        && dtype.has_refs()
        && dtype.itemsize() == size_of::<*mut ffi::PyObject>();
    if !is_single_field {
        return Err(PyValueError::new_err(
            "Bad dtype passed to test function, must be an object containing void with a \
             single field.",
        ));
    }
    match error_path {
        0 => {}
        1 => {
            return Err(PyValueError::new_err(format!(
                "Failed to register dtype for {}: Legacy user dtypes using `NPY_ITEM_IS_POINTER` \
                 or `NPY_ITEM_REFCOUNT` are unsupported.  It is possible to create such a dtype \
                 only if it is a structured dtype with names and fields hardcoded at \
                 registration time.\nPlease contact the NumPy developers if this used to work \
                 but now fails.",
                class.str()?.to_string_lossy()
            )));
        }
        2 => {
            return Err(PyRuntimeError::new_err(format!(
                "During creation/wrapping of legacy DType, the original class was not of \
                 PyArrayDescr_Type (it is replaced in this step). The extension creating a \
                 custom DType for type {} must be modified to ensure `Py_TYPE(descr) == \
                 &PyArrayDescr_Type` or that of an existing dtype (with the assumption it is \
                 just copied over and can be replaced).",
                class.str()?.to_string_lossy()
            )));
        }
        _ => {
            return Err(PyValueError::new_err(
                "invalid error argument to test function.",
            ));
        }
    }
    let mut host = HostData::of(dtype).map_or_else(HostData::default, |host| host.duplicate(py));
    host.typeobj = Some(class.clone().unbind());
    Ok(PyDescr::from_dtype(py, &host.attach(dtype)).into_any())
}

/// `corrupt_or_fix_bufferinfo(obj)`: puts something wrong where an array or a
/// `void` scalar keeps what its buffers need, as extension modules do that were
/// compiled for a shorter struct. The next call puts it right again.
pub fn corrupt_or_fix_buffer_info<'py>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let obj = single(args, "corrupt_or_fix_bufferinfo")?;
    let itself = obj.as_ptr().cast::<c_void>();
    // SAFETY: the types tell the layouts. Pointers to objects are recognised as
    // wrong, because they are aligned.
    unsafe {
        let info = if let Ok(array) = obj.cast::<PyArray>() {
            &raw mut (*array.as_array_ptr()).buffer_info
        } else if scalar::typenum_of(obj) == Some(TypeNum::Void) {
            &raw mut (*obj.as_ptr().cast::<VoidScalarObject>()).buffer_info
        } else {
            return Err(PyTypeError::new_err(
                "argument must be an array or void scalar",
            ));
        };
        if (*info).is_null() {
            *info = itself;
        } else if *info == itself {
            *info = null_mut();
        } else {
            return Err(PyTypeError::new_err(
                "buffer was already exported, this test doesn't support that",
            ));
        }
    }
    Ok(py.None().into_bound(py))
}

/// `incref_elide(array)`: a copy of the array, and the copy added to itself. The
/// copy must survive this, although there is only one reference to it.
pub fn incref_elide<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [array] = unpack(args, "incref_elide")?;
    let copy = new_copy(array.cast::<PyArray>()?, Order::Keep)?;
    let sum = copy.add(&copy)?;
    Ok((copy, sum).into_pyobject(py)?.into_any())
}

/// `incref_elide_l(list)`: adds the fifth item to itself without taking a
/// reference to it. If the sum took the place of the item, the list would show it.
pub fn incref_elide_l<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [list] = unpack(args, "incref_elide_l")?;
    let item = list.cast::<PyList>()?.get_item(4)?;
    let is_plain = item
        .cast::<PyArray>()
        .is_ok_and(|array| array.is_base_class() && !array.dtype().has_refs());
    if !is_plain {
        // Its `__add__` could take it out of the list.
        return item.add(&item);
    }
    let borrowed = item.as_ptr();
    drop(item);
    // SAFETY: the list has a reference, and adding numbers runs no code that could
    // take it away before the operands get references of their own.
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Add(borrowed, borrowed)) }
}

/// `npy_char_deprecation()`: the dtype with the number that `NPY_CHAR` had.
pub fn char_deprecation<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    no_arguments(args, "npy_char_deprecation")?;
    const NPY_CHAR: i32 = 26;
    match TypeNum::from_number(NPY_CHAR) {
        Some(num) => Ok(PyDescr::builtin(py, num).clone().into_any()),
        None => Err(PyValueError::new_err("Invalid data-type for array")),
    }
}

fn array_arg<'a, 'py>(args: &Args<'a, 'py>, func: &str) -> PyResult<&'a Arr<'py>> {
    single(args, func)?
        .cast::<PyArray>()
        .map_err(|_| PyTypeError::new_err("test needs ndarray input"))
}

/// A contiguous copy that will be written back, or the array itself if it is
/// contiguous already.
fn writeback_copy<'py>(array: &Arr<'py>) -> PyResult<Arr<'py>> {
    let flags = ArrayFlags::CARRAY | ArrayFlags::WRITEBACKIFCOPY;
    from_array(array, None, flags.into())
}

pub fn create_writebackifcopy<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let array = array_arg(args, "npy_create_writebackifcopy")?;
    Ok(writeback_copy(array)?.into_any())
}

/// Drops the copy without writing it back first, which gives a warning.
pub fn abuse_writebackifcopy<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let array = array_arg(args, "npy_abuse_writebackifcopy")?;
    drop(writeback_copy(array)?);
    Ok(py.None().into_bound(py))
}

pub fn resolve<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    object::resolve_writeback(array_arg(args, "npy_resolve")?)?;
    Ok(py.None().into_bound(py))
}

pub fn discard<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    object::discard_writeback(array_arg(args, "npy_discard")?);
    Ok(py.None().into_bound(py))
}

/// `npy_ensurenocopy(obj)`: fails if an array of the object would be a copy.
pub fn ensure_no_copy<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let obj = single(args, "npy_ensurenocopy")?;
    let flags = ArrayFlags::ENSURENOCOPY;
    check_from_any(obj, &Wanted::ANYTHING, 0, MAXDIMS, flags.into())?;
    Ok(py.None().into_bound(py))
}

/// `get_all_cast_information()`: a list of dicts.
pub fn all_casts<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    no_arguments(args, "get_all_cast_information")?;
    Ok(castingimpl::all_casts(py)?.into_any())
}

const BUFFER_FLAGS: [(&str, int); 17] = [
    ("SIMPLE", ffi::PyBUF_SIMPLE),
    ("WRITABLE", ffi::PyBUF_WRITABLE),
    ("STRIDES", ffi::PyBUF_STRIDES),
    ("ND", ffi::PyBUF_ND),
    ("C_CONTIGUOUS", ffi::PyBUF_C_CONTIGUOUS),
    ("F_CONTIGUOUS", ffi::PyBUF_F_CONTIGUOUS),
    ("ANY_CONTIGUOUS", ffi::PyBUF_ANY_CONTIGUOUS),
    ("INDIRECT", ffi::PyBUF_INDIRECT),
    ("FORMAT", ffi::PyBUF_FORMAT),
    ("STRIDED", ffi::PyBUF_STRIDED),
    ("STRIDED_RO", ffi::PyBUF_STRIDED_RO),
    ("RECORDS", ffi::PyBUF_RECORDS),
    ("RECORDS_RO", ffi::PyBUF_RECORDS_RO),
    ("FULL", ffi::PyBUF_FULL),
    ("FULL_RO", ffi::PyBUF_FULL_RO),
    ("CONTIG", ffi::PyBUF_CONTIG),
    ("CONTIG_RO", ffi::PyBUF_CONTIG_RO),
];

/// `get_buffer_info(obj, flags)`: the shape and the strides of a buffer of the
/// object, each `None` if the buffer does not have it.
pub fn buffer_info<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj, names] = unpack(args, "get_buffer_info")?;
    let mut flags = 0;
    for i in 0..names.len()? {
        let name = names.get_item(i)?;
        let mut found = None;
        for (known, flag) in BUFFER_FLAGS {
            if name.eq(known)? {
                found = Some(flag);
                break;
            }
        }
        flags |= found.ok_or_else(|| PyValueError::new_err("invalid flag used."))?;
    }
    let mut view = std::mem::MaybeUninit::<ffi::Py_buffer>::uninit();
    // SAFETY: the buffer is filled in if there is no error, and released once.
    // `ndim` is the length of the shape and the strides if there are any.
    unsafe {
        if ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), flags) != 0 {
            return Err(PyErr::fetch(py));
        }
        let mut view = view.assume_init();
        let tuple = |numbers: *const isize| {
            (!numbers.is_null())
                .then(|| {
                    let numbers = (0..view.ndim as usize).map(|i| *numbers.add(i));
                    PyTuple::new(py, numbers.collect::<Dims>())
                })
                .transpose()
        };
        let info = (tuple(view.shape), tuple(view.strides));
        ffi::PyBuffer_Release(&mut view);
        Ok((info.0?, info.1?).into_pyobject(py)?.into_any())
    }
}

/// `get_c_wrapping_array(writeable)`: an array without elements that does not own
/// its memory, but does not know who does.
pub fn c_wrapping_array<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    static MEMORY: AtomicIsize = AtomicIsize::new(0);
    let writeable = single(args, "get_c_wrapping_array")?.is_truthy()?;
    let memory = Memory {
        data: MEMORY.as_ptr().cast(),
        strides: None,
        flags: if writeable {
            ArrayFlags::WRITEABLE
        } else {
            ArrayFlags::NONE
        },
        base: None,
        subtype: None,
        finalize: None,
    };
    let descr = PyDescr::from_dtype(py, &DType::of::<isize>());
    // SAFETY: the memory is never freed, and there is nothing to read from it.
    Ok(unsafe { view_memory(&descr, &[0], memory)? }.into_any())
}

/// `array_indexing(mode, obj, i, value=None)`: gets an item of a sequence if the
/// mode is 0, and sets it if the mode is 1.
pub fn sequence_item<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([mode, obj, i], [value]) = unpack_optional(args, "array_indexing")?;
    let mode = parsed_int(mode)?;
    let i = parsed_ssize(i)?;
    // SAFETY: plain C API calls on live objects. Without a value, the item is deleted.
    unsafe {
        match mode {
            0 => Bound::from_owned_ptr_or_err(py, ffi::PySequence_GetItem(obj.as_ptr(), i)),
            1 => {
                let value = value.map_or(null_mut(), |value| value.as_ptr());
                match ffi::PySequence_SetItem(obj.as_ptr(), i, value) {
                    0 => Ok(py.None().into_bound(py)),
                    _ => Err(PyErr::fetch(py)),
                }
            }
            _ => Err(PyValueError::new_err("invalid mode. 0: item 1: assign")),
        }
    }
}

/// `test_as_c_array(array, i, j=0, k=0)`: an element of an array of doubles with up
/// to three dimensions.
///
/// In NumPy this tests `PyArray_AsCArray`, which makes a contiguous copy and a table
/// of the addresses of its rows. Only the copy is of use here. The checks for the
/// index and the dtype are missing in NumPy.
pub fn c_array_item<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([array, i], [j, k]) = unpack_optional(args, "test_as_c_array")?;
    let Ok(array) = array.cast::<PyArray>() else {
        return Err(wrong_argument("", 1, full_name!(".ndarray"), array));
    };
    let mut index = [parsed_long(i)?, 0, 0];
    for (index, given) in index[1..].iter_mut().zip([j, k]) {
        *index = given.map_or(Ok(0), parsed_long)?;
    }
    if !(1..=3).contains(&array.ndim()) {
        return Err(PyValueError::new_err("array.ndim not in [1, 3]"));
    }
    let array = from_array(array, None, ArrayFlags::CARRAY.into())?;
    if array.dtype().num() != TypeNum::Double {
        return Err(PyTypeError::new_err("test needs an array of doubles"));
    }
    let mut offset = 0;
    for ((&i, &len), &stride) in index.iter().zip(array.dims()).zip(array.strides()) {
        if !(0..len as i64).contains(&i) {
            return Err(PyIndexError::new_err("index out of bounds"));
        }
        offset += i as isize * stride;
    }
    // SAFETY: the element is in the array, and it is a double.
    let value: f64 = unsafe { element::load(array.dtype(), array.data().offset(offset)) };
    Ok(PyFloat::new(py, value).into_any())
}
