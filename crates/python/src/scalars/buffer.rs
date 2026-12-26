//! The buffers of scalars (`*_getbuffer` in `_core/src/multiarray/scalartypes.c.src`,
//! `void_getbuffer` in `buffer.c`), and where their value is (`scalar_value` in `scalarapi.c`).

use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;

use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::dtype::pep3118::{Placement, format_of};
use rustynumpy_core::dtype::{DTypeClass, TypeNum};

use super::layout::{self, Kind, Text, Void, for_kind};
use super::{dtype_of, number_of};
use crate::runtime::objects::type_name;
use crate::runtime::{Object, OrRaise};

/// The address of the value of a scalar.
pub fn address(object: &Object<'_>) -> PyResult<*const u8> {
    let raw = object.as_ptr();
    let Some(num) = number_of(object) else {
        let dtype = dtype_of(object)?;
        // Types of other packages have their value right behind the head.
        return match dtype.class() {
            DTypeClass::User(_) => {
                let offset = size_of::<ffi::PyObject>().next_multiple_of(dtype.alignment());
                // SAFETY: instances of the type contain an element.
                Ok(unsafe { raw.cast::<u8>().add(offset) })
            }
            _ => Err(PyTypeError::new_err(format!(
                "a scalar of type '{}' has no value",
                type_name(object)
            ))),
        };
    };
    match num {
        // SAFETY: the types were checked.
        TypeNum::String => Ok(unsafe { ffi::PyBytes_AS_STRING(raw).cast() }),
        // SAFETY: as above.
        TypeNum::Unicode => Ok(unsafe { Text::of(object) }.exported(object)?.0.cast()),
        TypeNum::Void => Ok(Void::of(object).map_or(ptr::null(), |v| v.element().data_ptr())),
        TypeNum::DateTime | TypeNum::TimeDelta => Ok(layout::datetime_address(object)),
        // SAFETY: as above.
        _ => for_kind!(num,
            K => Ok(unsafe { layout::address::<K>(raw) }),
            _ => Err(PyTypeError::new_err("an object is no scalar"))
        ),
    }
}

const fn wants(flags: c_int, flag: c_int) -> bool {
    flags & flag == flag
}

/// Fill in a read-only buffer without dimensions.
fn fill(
    slf: &Object<'_>,
    view: &mut ffi::Py_buffer,
    flags: c_int,
    at: *const u8,
    length: usize,
    format: *const c_char,
) -> PyResult<()> {
    if wants(flags, ffi::PyBUF_WRITABLE) {
        return Err(PyBufferError::new_err("scalar buffer is readonly"));
    }
    view.ndim = 0;
    view.len = length as isize;
    view.itemsize = length as isize;
    view.shape = ptr::null_mut();
    view.strides = ptr::null_mut();
    view.suboffsets = ptr::null_mut();
    view.internal = ptr::null_mut();
    view.readonly = 1;
    view.buf = at.cast_mut().cast();
    view.format = if wants(flags, ffi::PyBUF_FORMAT) { format.cast_mut() } else { ptr::null_mut() };
    view.obj = slf.clone().into_ptr();
    Ok(())
}

/// The buffer of a number.
pub(super) fn number<K: Kind>(
    slf: &Object<'_>,
    view: &mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    let format: &CStr = match K::NUM {
        TypeNum::Bool => c"?",
        TypeNum::Byte => c"b",
        TypeNum::UByte => c"B",
        TypeNum::Short => c"h",
        TypeNum::UShort => c"H",
        TypeNum::Int => c"i",
        TypeNum::UInt => c"I",
        TypeNum::Long => c"l",
        TypeNum::ULong => c"L",
        TypeNum::LongLong => c"q",
        TypeNum::ULongLong => c"Q",
        TypeNum::Half => c"e",
        TypeNum::Float => c"f",
        TypeNum::Double => c"d",
        TypeNum::LongDouble => c"g",
        TypeNum::CFloat => c"Zf",
        TypeNum::CDouble => c"Zd",
        TypeNum::CLongDouble => c"Zg",
        _ => unreachable!("only numbers and `bool` have a kind"),
    };
    // SAFETY: the slot of this type.
    let at = unsafe { layout::address::<K>(slf.as_ptr()) };
    fill(slf, view, flags, at, size_of::<K::Value>(), format.as_ptr())
}

/// The buffer of a `numpy.str_`, whose only element is the whole text.
pub(super) fn string(slf: &Object<'_>, view: &mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    // SAFETY: the slot of this type.
    let (points, format, length) = unsafe { Text::of(slf) }.exported(slf)?;
    fill(slf, view, flags, points.cast(), 4 * length, format)
}

/// The buffer of a date or a time: eight bytes, as Python has no format for them.
pub(super) fn datetime(slf: &Object<'_>, view: &mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    static LENGTH: isize = 8;
    fill(slf, view, flags, layout::datetime_address(slf), 8, c"B".as_ptr())?;
    view.ndim = 1;
    view.itemsize = 1;
    view.shape = (&raw const LENGTH).cast_mut();
    Ok(())
}

/// The buffer of a `numpy.void`.
pub(super) fn void(slf: &Object<'_>, view: &mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    let Some(void) = Void::of(slf) else {
        unreachable!("the slot of this type");
    };
    if wants(flags, ffi::PyBUF_WRITABLE) {
        return Err(PyBufferError::new_err("scalar buffer is readonly"));
    }
    let element = void.element();
    if wants(flags, ffi::PyBUF_FORMAT) && void.is_overwritten() {
        return Err(crate::array::buffer::overwritten(slf));
    }
    let format = match wants(flags, ffi::PyBUF_FORMAT) {
        true => void.format(|| {
            let format = format_of(element.dtype(), Placement::Scalar).or_raise()?;
            CString::new(format).map_err(|e| PyValueError::new_err(e.to_string()))
        })?,
        false => ptr::null(),
    };
    fill(slf, view, flags, element.data_ptr(), element.itemsize(), format)
}

/// `numpy.generic` offers the bytes of scalars of registered dtypes, whose format is not known.
pub(super) fn registered(
    slf: &Object<'_>,
    view: &mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    if wants(flags, ffi::PyBUF_FORMAT) {
        return Err(PyTypeError::new_err(format!(
            "NumPy scalar {} can only exported as a buffer without format.",
            crate::runtime::text::lossy(&slf.repr()?)
        )));
    }
    if wants(flags, ffi::PyBUF_WRITABLE) {
        return Err(PyBufferError::new_err("scalar buffer is readonly"));
    }
    let dtype = dtype_of(slf)?;
    if !matches!(dtype.class(), DTypeClass::User(_)) {
        return Err(PyTypeError::new_err(format!(
            "user-defined scalar {} registered for built-in dtype {dtype}? This should be \
             impossible.",
            crate::runtime::text::lossy(&slf.repr()?)
        )));
    }
    fill(slf, view, flags, address(slf)?, dtype.itemsize(), ptr::null())
}
