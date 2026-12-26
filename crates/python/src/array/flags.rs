//! `ndarray.flags` (`_core/src/multiarray/flagsobject.c`).

use pyo3::exceptions::{PyAttributeError, PyKeyError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyBytes, PyString, PyTuple};
use rustynumpy_core::array::ArrayFlags;

use super::{is_array, this};
use crate::runtime::{
    Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot, types,
};

/// The flags an array had when it was asked for them, and the array, to change them.
struct Flags {
    /// `None` for scalars.
    array: Option<Py<PyAny>>,
    flags: ArrayFlags,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Flags {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &FLAGS;
}

/// `numpy._core.multiarray.flagsobj`
pub static FLAGS: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._core.multiarray.flagsobj")
        .instances_of::<Flags>()
        .slots(SLOTS)
        .properties(PROPERTIES)
        .build(py)
});

/// The flags object of an array, or of a scalar for `None` (`PyArray_NewFlagsObject`).
pub fn object<'py>(py: Python<'py>, array: Option<&Object<'py>>) -> PyResult<Object<'py>> {
    let flags = array.map_or(ArrayFlags::SCALAR, |a| this(a).borrow().flags());
    types::new_instance(py, None, Flags { array: array.map(|a| a.clone().unbind()), flags })
}

/// The flags object of a `numpy.void`, which has flags of its own.
pub fn of_scalar(py: Python<'_>, flags: ArrayFlags) -> PyResult<Object<'_>> {
    types::new_instance(py, None, Flags { array: None, flags })
}

static SLOTS: &[Slot] = &[
    slot::tp_new(|_, args, _| {
        // Another object than an array gives the flags of a scalar.
        let args = args.cast::<PyTuple>()?;
        if args.len() > 1 {
            return Err(PyTypeError::new_err(format!(
                "flagsobj expected at most 1 argument, got {}",
                args.len()
            )));
        }
        object(args.py(), args.iter().next().as_ref().filter(|a| is_array(a)))
    }),
    slot::tp_repr(print),
    slot::tp_str(print),
    slot::mp_subscript(|slf, key| {
        let name = match key.cast::<PyBytes>() {
            Ok(key) => String::from_utf8_lossy(key.as_bytes()).into_owned(),
            Err(_) => match key.cast::<PyString>() {
                Ok(key) => ascii(key)?,
                Err(_) => return Err(unknown()),
            },
        };
        match name.as_str() {
            // Core knows these too, but only the properties have the warnings of Python.
            "W" | "WRITEABLE" => warned(slf, ArrayFlags::writeable),
            "B" | "BEHAVED" => warned(slf, ArrayFlags::behaved),
            "CA" | "CARRAY" => warned(slf, ArrayFlags::carray),
            name => boolean(slf.py(), get(slf).flags.get(name).map_err(|_| unknown())?),
        }
    }),
    slot::mp_ass_subscript(|slf, key, value| {
        let name = match key.cast::<PyBytes>() {
            Ok(key) => String::from_utf8_lossy(key.as_bytes()).into_owned(),
            Err(_) => match key.cast::<PyString>() {
                Ok(key) => ascii(key).map_err(|_| unknown())?,
                Err(_) => return Err(unknown()),
            },
        };
        match name.as_str() {
            "WRITEABLE" | "W" => set_writeable(slf, value),
            "ALIGNED" | "A" => set_aligned(slf, value),
            "WRITEBACKIFCOPY" | "X" => set_writebackifcopy(slf, value),
            _ => Err(unknown()),
        }
    }),
    slot::tp_richcompare(|slf, other, op| {
        let py = slf.py();
        let equal = types::data::<Flags>(other).map(|other| get(slf).flags == other.flags);
        match (equal, CompareOp::from_raw(op)) {
            (Some(equal), Some(CompareOp::Eq)) => boolean(py, equal),
            (Some(equal), Some(CompareOp::Ne)) => boolean(py, !equal),
            _ => Ok(py.NotImplemented().into_bound(py)),
        }
    }),
];

static PROPERTIES: &[Property] = &[
    Property::read_only(c"contiguous", |slf| flag(slf, ArrayFlags::C_CONTIGUOUS)),
    Property::read_only(c"c_contiguous", |slf| flag(slf, ArrayFlags::C_CONTIGUOUS)),
    Property::read_only(c"f_contiguous", |slf| flag(slf, ArrayFlags::F_CONTIGUOUS)),
    Property::read_only(c"fortran", |slf| flag(slf, ArrayFlags::F_CONTIGUOUS)),
    Property::new(
        c"writebackifcopy",
        |slf| flag(slf, ArrayFlags::WRITEBACKIFCOPY),
        set_writebackifcopy,
    ),
    Property::read_only(c"owndata", |slf| flag(slf, ArrayFlags::OWNDATA)),
    Property::new(c"aligned", |slf| flag(slf, ArrayFlags::ALIGNED), set_aligned),
    Property::new(c"writeable", |slf| warned(slf, ArrayFlags::writeable), set_writeable),
    Property::read_only(c"_writeable_no_warn", |slf| flag(slf, ArrayFlags::WRITEABLE)),
    Property::write_only(c"_warn_on_write", set_warn_on_write),
    Property::read_only(c"fnc", |slf| boolean(slf.py(), get(slf).flags.fnc())),
    Property::read_only(c"forc", |slf| boolean(slf.py(), get(slf).flags.forc())),
    Property::read_only(c"behaved", |slf| warned(slf, ArrayFlags::behaved)),
    Property::read_only(c"carray", |slf| warned(slf, ArrayFlags::carray)),
    Property::read_only(c"farray", |slf| boolean(slf.py(), get(slf).flags.farray())),
    Property::read_only(c"num", |slf| Ok(get(slf).flags.num().into_pyobject(slf.py())?.into_any())),
];

fn get<'a>(slf: &'a Object<'_>) -> &'a Flags {
    match types::data(slf) {
        Some(flags) => flags,
        None => unreachable!("Python checks the type of `self`"),
    }
}

fn boolean(py: Python<'_>, value: bool) -> PyResult<Object<'_>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

fn flag<'py>(slf: &Object<'py>, flag: ArrayFlags) -> PyResult<Object<'py>> {
    boolean(slf.py(), get(slf).flags.contains(flag))
}

/// Flags that say that the array can be written to; for some arrays that is about to change.
fn warned<'py>(
    slf: &Object<'py>,
    read: fn(ArrayFlags) -> rustynumpy_core::Result<bool>,
) -> PyResult<Object<'py>> {
    boolean(slf.py(), read(get(slf).flags).or_raise()?)
}

fn print<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(PyString::new(slf.py(), &get(slf).flags.to_string()).into_any())
}

fn unknown() -> PyErr {
    PyKeyError::new_err("Unknown flag")
}

fn ascii(text: &Bound<'_, PyString>) -> PyResult<String> {
    // SAFETY: a string.
    let bytes = unsafe {
        Bound::from_owned_ptr_or_err(text.py(), ffi::PyUnicode_AsASCIIString(text.as_ptr()))?
    };
    Ok(String::from_utf8_lossy(bytes.cast::<PyBytes>()?.as_bytes()).into_owned())
}

/// Call `setflags` of the array, which subclasses can override, with `value` at `position` of the
/// arguments `write`, `align` and `uic`.
fn set(slf: &Object<'_>, value: Option<&Object<'_>>, name: &str, position: usize) -> PyResult<()> {
    let py = slf.py();
    let Some(value) = value else {
        return Err(PyAttributeError::new_err(format!("Cannot delete flags {name} attribute")));
    };
    let Some(array) = &get(slf).array else {
        return Err(PyValueError::new_err("Cannot set flags on array scalars."));
    };
    let mut args = [None; 3];
    args[position] = Some(value.is_truthy()?);
    array.bind(py).call_method1(pyo3::intern!(py, "setflags"), (args[0], args[1], args[2]))?;
    Ok(())
}

fn set_writeable(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    set(slf, value, "writeable", 0)
}

fn set_aligned(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    set(slf, value, "aligned", 1)
}

fn set_writebackifcopy(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    set(slf, value, "writebackifcopy", 2)
}

/// Mark the array so that writing to it issues a warning, for `broadcast_arrays`.
fn set_warn_on_write(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyAttributeError::new_err("Cannot delete flags _warn_on_write attribute"));
    };
    let value = value.is_truthy()?;
    match &get(slf).array {
        Some(array) => this(array.bind(slf.py())).update(|a| a.set_warn_on_write(value)).or_raise(),
        None => Err(PyValueError::new_err("Cannot set flags on array scalars.")),
    }
}
