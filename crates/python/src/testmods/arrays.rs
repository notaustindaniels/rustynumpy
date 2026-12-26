//! Functions about arrays: copies that are written back, buffers, single elements and arrays that
//! only C code can make (`_core/src/multiarray/_multiarray_tests.c.src`).

use std::ffi::{c_int, c_long, c_void};

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use rustynumpy_core::NdArray;
use rustynumpy_core::args::{MAXDIMS, Order};
use rustynumpy_core::array::ArrayFlags;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::raw;
use rustynumpy_core::storage::Storage;

use crate::array::{self, NDARRAY};
use crate::parse_tuple;
use crate::runtime::args::{number, optional, required, typed};
use crate::runtime::{Method, Object, OrRaise};
use crate::scalars::layout::Void;
use crate::{coerce, dtype};

fn none<'py>(py: Python<'py>) -> PyResult<Object<'py>> {
    Ok(py.None().into_bound(py))
}

fn need_array(object: &Object<'_>) -> PyResult<()> {
    match array::is_array(object) {
        true => Ok(()),
        false => Err(PyTypeError::new_err("test needs ndarray input")),
    }
}

// ---------------------------------------------------------------------------------------------
// copies that are written back

/// `PyArray_FromArray(array, NULL, NPY_ARRAY_CARRAY | NPY_ARRAY_WRITEBACKIFCOPY)`
fn as_carray<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    need_array(object)?;
    let handle = array::this(object).handle();
    let wanted = ArrayFlags::C_CONTIGUOUS | ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE;
    if handle.flags().contains(wanted) {
        return Ok(object.clone());
    }
    let copy = array::new_like(object, Order::C, None, true)?;
    array::this(&copy).handle().assign(&handle).or_raise()?;
    array::set_writeback_base(&copy, object)?;
    Ok(copy)
}

/// `npy_create_writebackifcopy(array)`
pub const CREATE_WRITEBACK: Method =
    Method::one_arg(c"npy_create_writebackifcopy", |_, object| as_carray(object));

/// `npy_abuse_writebackifcopy(array)`: drops the copy without writing it back.
pub const ABUSE_WRITEBACK: Method = Method::one_arg(c"npy_abuse_writebackifcopy", |slf, object| {
    drop(as_carray(object)?);
    none(slf.py())
});

pub const RESOLVE: Method = Method::one_arg(c"npy_resolve", |slf, object| {
    need_array(object)?;
    // The C function forgets errors, which would be reported by the next one that looks for some.
    array::resolve_writeback(object)?;
    none(slf.py())
});

pub const DISCARD: Method = Method::one_arg(c"npy_discard", |slf, object| {
    need_array(object)?;
    array::discard_writeback(object);
    none(slf.py())
});

/// `npy_ensurenocopy(object)`: fails if the object is not an array.
pub const ENSURE_NO_COPY: Method = Method::one_arg(c"npy_ensurenocopy", |slf, object| {
    let need = coerce::Need { no_copy: true, ..Default::default() };
    coerce::from_any_with(object, &Default::default(), 0, MAXDIMS, need)?;
    none(slf.py())
});

/// `fromstring_null_term_c_api(bytes)`: numbers from text that ends with a zero.
pub const FROM_TEXT: Method = Method::one_arg(c"fromstring_null_term_c_api", |slf, object| {
    let Ok(bytes) = object.cast::<PyBytes>() else {
        let ty = object.get_type().name()?;
        return Err(PyTypeError::new_err(format!("expected bytes, {ty} found")));
    };
    let text = bytes.as_bytes().split(|&byte| byte == 0).next().unwrap_or_default();
    array::new(slf.py(), raw::fromstring(text, DType::F64, " ").or_raise()?)
});

// ---------------------------------------------------------------------------------------------
// buffers

const BUFFER_FLAGS: [(&str, c_int); 17] = [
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

/// `get_buffer_info(object, flags)`: shape and strides of the buffer that the object exports for a
/// list of names of flags.
pub const BUFFER_INFO: Method = Method::varargs(c"get_buffer_info", |slf, args| {
    let py = slf.py();
    parse_tuple!(args, c"OO", object: required(), names: required());
    let mut flags = 0;
    for i in 0..names.len()? {
        let name = names.get_item(i)?;
        let known = BUFFER_FLAGS.iter().find(|(own, _)| name.eq(*own).is_ok_and(|same| same));
        let Some((_, flag)) = known else {
            return Err(PyValueError::new_err("invalid flag used."));
        };
        flags |= flag;
    }
    let mut view = std::mem::MaybeUninit::<ffi::Py_buffer>::uninit();
    // SAFETY: Python fills the view unless it fails.
    let mut view = unsafe {
        if ffi::PyObject_GetBuffer(object.as_ptr(), view.as_mut_ptr(), flags) < 0 {
            return Err(PyErr::fetch(py));
        }
        view.assume_init()
    };
    let ndim = view.ndim as usize;
    let list = |values: *const isize| {
        // SAFETY: lists of a buffer have an item for each dimension.
        (!values.is_null()).then(|| unsafe { std::slice::from_raw_parts(values, ndim) }.to_vec())
    };
    let (shape, strides) = (list(view.shape), list(view.strides));
    // SAFETY: released once, and not used any more.
    unsafe { ffi::PyBuffer_Release(&mut view) };
    let tuple = |values: Option<Vec<isize>>| values.map(|v| PyTuple::new(py, v)).transpose();
    Ok((tuple(shape)?, tuple(strides)?).into_pyobject(py)?.into_any())
});

/// `corrupt_or_fix_bufferinfo(a)`: treat the array or scalar as if a subclass in C had written over
/// the place for the layouts of its buffers, or end that.
pub const CORRUPT_BUFFER_INFO: Method =
    Method::one_arg(c"corrupt_or_fix_bufferinfo", |slf, object| {
        let done = if array::is_array(object) {
            array::buffer::toggle_overwritten(object)
        } else if let Some(void) = Void::of(object) {
            void.toggle_overwritten()
        } else {
            return Err(PyTypeError::new_err("argument must be an array or void scalar"));
        };
        if !done {
            return Err(PyTypeError::new_err(
                "buffer was already exported, this test doesn't support that",
            ));
        }
        none(slf.py())
    });

// ---------------------------------------------------------------------------------------------
// elements

/// `array_indexing(mode, sequence, index[, value])`: `PySequence_GetItem` and `PySequence_SetItem`
pub const INDEXING: Method = Method::varargs(c"array_indexing", |slf, args| {
    parse_tuple!(args, c"iOn|O", mode: number(0i32), sequence: required(), i: number(0isize),
        value: optional());
    let py = slf.py();
    match mode {
        // SAFETY: a valid object; the function returns a new reference or fails.
        0 => unsafe {
            Bound::from_owned_ptr_or_err(py, ffi::PySequence_GetItem(sequence.as_ptr(), i))
        },
        1 => {
            let value = value.as_ref().map_or(std::ptr::null_mut(), |value| value.as_ptr());
            // SAFETY: valid objects; without a value the item is deleted.
            if unsafe { ffi::PySequence_SetItem(sequence.as_ptr(), i, value) } < 0 {
                return Err(PyErr::fetch(py));
            }
            none(py)
        }
        _ => Err(PyValueError::new_err("invalid mode. 0: item 1: assign")),
    }
});

/// `test_as_c_array(array, i[, j, k])`: an element of an array of `float64`.
///
/// `PyArray_AsCArray` makes nested pointers for C code. Handles do not need them, so that this is
/// what they have for it: an array in C order. The C function reads anything it is given.
pub const AS_C_ARRAY: Method = Method::varargs(c"test_as_c_array", |slf, args| {
    let ndarray = NDARRAY.get(slf.py())?;
    parse_tuple!(args, c"O!l|ll", array: typed(&ndarray), i: number(0 as c_long),
        j: number(0 as c_long), k: number(0 as c_long));
    let Some(array) = array else { unreachable!("a required argument") };
    let handle = array::this(&array).handle();
    if !(1..=3).contains(&handle.ndim()) {
        return Err(PyValueError::new_err("array.ndim not in [1, 3]"));
    }
    let dense = handle.copy_order(Order::C).or_raise()?;
    let mut position = 0;
    for (index, &length) in [i, j, k].into_iter().zip(dense.shape()) {
        let index = usize::try_from(index).ok().filter(|&index| index < length);
        let Some(index) = index else {
            return Err(PyIndexError::new_err("index out of bounds"));
        };
        position = position * length + index;
    }
    let elements = dense.to_vec::<f64>().or_raise()?;
    Ok(elements[position].into_pyobject(slf.py())?.into_any())
});

/// `incref_elide(array)`: a copy of the array and its double. Although only one reference to the
/// copy exists, the sum must not be written into it.
pub const INCREF_ELIDE: Method = Method::varargs(c"incref_elide", |slf, args| {
    parse_tuple!(args, c"O", array: required());
    need_array(&array)?;
    let copy = array::shape::new_copy(&array, Order::K)?;
    let sum = copy.add(&copy)?;
    Ok((copy, sum).into_pyobject(slf.py())?.into_any())
});

/// `incref_elide_l(list)`: the double of the fifth item, to which only the list has a reference.
pub const INCREF_ELIDE_LIST: Method = Method::varargs(c"incref_elide_l", |slf, args| {
    parse_tuple!(args, c"O", list: required());
    // SAFETY: the list keeps the item, which is borrowed on purpose.
    unsafe {
        let item = ffi::PyList_GetItem(list.as_ptr(), 4);
        if item.is_null() {
            return Err(PyErr::fetch(slf.py()));
        }
        Bound::from_owned_ptr_or_err(slf.py(), ffi::PyNumber_Add(item, item))
    }
});

// ---------------------------------------------------------------------------------------------
// arrays that Python cannot make

/// `get_c_wrapping_array(writeable)`: an empty array around memory that nobody owns.
pub const C_WRAPPING_ARRAY: Method = Method::one_arg(c"get_c_wrapping_array", |slf, writeable| {
    let writeable = writeable.is_truthy()?;
    let place = std::ptr::dangling_mut::<i64>().cast::<u8>();
    // SAFETY: there are no elements at the address, which is aligned.
    let empty = unsafe {
        let storage = Storage::foreign(place, 0, writeable, Box::new(()));
        let (shape, strides) = (smallvec::smallvec![0], smallvec::smallvec![8]);
        NdArray::from_raw_parts(storage, place, DType::INTP, shape, strides, writeable)
    };
    array::new(slf.py(), empty)
});

/// `npy_char_deprecation()`: the dtype with a number that NumPy no longer has.
pub const CHAR_DEPRECATION: Method = Method::no_args(c"npy_char_deprecation", |slf| {
    const NPY_CHAR: i32 = 26;
    match TypeNum::from_num(NPY_CHAR) {
        Some(num) => dtype::builtin(slf.py(), num),
        None => Err(PyValueError::new_err("Invalid data-type for array")),
    }
});

/// The function that `ctypes` finds by its name in the library: gives back its argument.
#[unsafe(no_mangle)]
pub extern "C" fn forward_pointer(pointer: *mut c_void) -> *mut c_void {
    pointer
}
