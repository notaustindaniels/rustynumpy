//! Arguments as `PyArg_ParseTuple` takes them apart in the C code.

use crate::prelude::*;
use pyo3::exceptions::PyOverflowError;
use std::ffi::c_long;

/// A fixed number of positional arguments. `name` is that of the function, which
/// only shows up in the message about keywords, because the formats in the C code
/// do not have it.
pub fn unpack<'a, 'py, const N: usize>(
    args: &Args<'a, 'py>,
    name: &str,
) -> PyResult<&'a [Obj<'py>; N]> {
    args.no_keywords(name)?;
    args.exactly("")
}

/// Like [`unpack`], with some more arguments that can be left out.
pub fn unpack_optional<'a, 'py, const N: usize, const M: usize>(
    args: &Args<'a, 'py>,
    name: &str,
) -> PyResult<([&'a Obj<'py>; N], [Option<&'a Obj<'py>>; M])> {
    args.no_keywords(name)?;
    args.between("", N, N + M)?;
    let given = args.positional;
    Ok((
        std::array::from_fn(|i| &given[i]),
        std::array::from_fn(|i| given.get(N + i)),
    ))
}

/// The argument of a function that takes just one (`METH_O`).
pub fn single<'a, 'py>(args: &Args<'a, 'py>, name: &str) -> PyResult<&'a Obj<'py>> {
    args.one(&qualified(name))
}

/// Fails if there are any arguments (`METH_NOARGS`).
pub fn no_arguments(args: &Args<'_, '_>, name: &str) -> PyResult<()> {
    args.none(&qualified(name))
}

/// What Python itself calls a function in its messages.
fn qualified(name: &str) -> String {
    format!("{}.{name}", full_name!("._core._multiarray_tests"))
}

/// Turns the result of a conversion that returns -1 if it fails into a `Result`.
fn checked<T: From<i8> + PartialEq>(py: Python<'_>, value: T) -> PyResult<T> {
    if value == T::from(-1)
        && let Some(err) = PyErr::take(py)
    {
        return Err(err);
    }
    Ok(value)
}

/// The format `L`.
pub fn long_long(obj: &Obj<'_>) -> PyResult<i64> {
    // SAFETY: a live object.
    checked(obj.py(), unsafe { ffi::PyLong_AsLongLong(obj.as_ptr()) })
}

/// The format `l`.
pub fn long(obj: &Obj<'_>) -> PyResult<c_long> {
    // SAFETY: a live object.
    checked(obj.py(), unsafe { ffi::PyLong_AsLong(obj.as_ptr()) })
}

/// The format `i`.
pub fn c_int(obj: &Obj<'_>) -> PyResult<i32> {
    let value = long(obj)?;
    i32::try_from(value).map_err(|_| {
        PyOverflowError::new_err(if value > 0 {
            "signed integer is greater than maximum"
        } else {
            "signed integer is less than minimum"
        })
    })
}

/// The format `n`.
pub fn ssize(obj: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: returns a new reference or fails.
    let index =
        unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Index(obj.as_ptr()))? };
    int_as_ssize(&index)
}

/// `PyLong_AsSsize_t`, which does not take anything but integers.
pub fn int_as_ssize(obj: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: a live object.
    checked(obj.py(), unsafe { ffi::PyLong_AsSsize_t(obj.as_ptr()) })
}
