//! `arr.flags` (`flagsobject.c`).

use crate::prelude::*;
use crate::support::{StaticType, leak_table, warn_with};
use pyo3::basic::CompareOp;
use pyo3::exceptions::*;
use std::ffi::c_int;
use std::ptr::null_mut;

#[repr(C)]
struct FlagsObject {
    ob_base: ffi::PyObject,
    /// The array the flags belong to; null for the flags of scalars.
    arr: *mut ffi::PyObject,
    flags: c_int,
}

static TYPE: StaticType = StaticType::new();

/// `PyArray_NewFlagsObject`
pub fn new<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    create(array.py(), Some(array), array.flags())
}

/// The flags of array scalars.
pub fn for_scalar(py: Python<'_>) -> PyResult<Obj<'_>> {
    create(
        py,
        None,
        ArrayFlags::C_CONTIGUOUS
            | ArrayFlags::OWNDATA
            | ArrayFlags::F_CONTIGUOUS
            | ArrayFlags::ALIGNED,
    )
}

pub fn create<'py>(
    py: Python<'py>,
    array: Option<&Arr<'py>>,
    flags: ArrayFlags,
) -> PyResult<Obj<'py>> {
    // SAFETY: the fields are set right after the allocation.
    unsafe {
        let ty = TYPE.as_ptr();
        let alloc = (*ty).tp_alloc.expect("types have tp_alloc");
        let obj = Bound::from_owned_ptr_or_err(py, alloc(ty, 0))?;
        let this = obj.as_ptr().cast::<FlagsObject>();
        (*this).arr = array.map_or(null_mut(), |array| array.clone().into_ptr());
        (*this).flags = flags.0 as c_int;
        Ok(obj)
    }
}

fn flagsobj_new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    match args.positional {
        [] => for_scalar(cls.py()),
        [arg] => match arg.cast::<PyArray>() {
            Ok(array) => new(array),
            Err(_) => for_scalar(cls.py()),
        },
        args => Err(PyTypeError::new_err(format!(
            "flagsobj expected at most 1 argument, got {}",
            args.len()
        ))),
    }
}

unsafe fn dealloc(_py: Python<'_>, slf: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone.
    unsafe {
        ffi::Py_XDECREF((*slf.cast::<FlagsObject>()).arr);
        let free = (*ffi::Py_TYPE(slf)).tp_free.expect("types have tp_free");
        free(slf.cast());
    }
}

fn flags_of(slf: &Obj<'_>) -> ArrayFlags {
    // SAFETY: the functions below only see instances of the type.
    ArrayFlags(unsafe { (*slf.as_ptr().cast::<FlagsObject>()).flags } as _)
}

fn array_of<'a, 'py>(slf: &'a Obj<'py>) -> Option<&'a Arr<'py>> {
    // SAFETY: null or an array that the object owns.
    unsafe {
        let arr = &(*slf.as_ptr().cast::<FlagsObject>()).arr;
        (!arr.is_null()).then(|| Bound::ref_from_ptr(slf.py(), arr).cast_unchecked())
    }
}

fn bool_object(py: Python<'_>, value: bool) -> PyResult<Obj<'_>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

fn all<'py>(slf: &Obj<'py>, flags: ArrayFlags) -> PyResult<Obj<'py>> {
    bool_object(slf.py(), flags_of(slf).contains(flags))
}

/// Like [`all`] for flags whose meaning depends on an array being writeable.
fn all_warn<'py>(slf: &Obj<'py>, flags: ArrayFlags) -> PyResult<Obj<'py>> {
    warn_if_broadcast(slf.py(), flags_of(slf))?;
    all(slf, flags)
}

fn warn_if_broadcast(py: Python<'_>, flags: ArrayFlags) -> PyResult<()> {
    if !flags.contains(ArrayFlags::WARN_ON_WRITE) {
        return Ok(());
    }
    warn_with(
        py.get_type::<PyFutureWarning>().as_any(),
        "future versions will not create a writeable array from broadcast_array. Set the writable flag \
         explicitly to avoid this warning.",
        1,
    )
}

/// `array.flags.writeable`
pub fn is_writeable(array: &Arr<'_>) -> PyResult<bool> {
    warn_if_broadcast(array.py(), array.flags())?;
    Ok(array.flags().contains(ArrayFlags::WRITEABLE))
}

fn contiguous<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::C_CONTIGUOUS)
}

fn fortran<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::F_CONTIGUOUS)
}

fn writebackifcopy<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::WRITEBACKIFCOPY)
}

fn owndata<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::OWNDATA)
}

fn aligned<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::ALIGNED)
}

fn writeable_no_warn<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all(slf, ArrayFlags::WRITEABLE)
}

fn writeable<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all_warn(slf, ArrayFlags::WRITEABLE)
}

fn behaved<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all_warn(slf, ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE)
}

fn carray<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    all_warn(
        slf,
        ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE | ArrayFlags::C_CONTIGUOUS,
    )
}

fn forc<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let flags = flags_of(slf);
    bool_object(
        slf.py(),
        flags.contains(ArrayFlags::F_CONTIGUOUS) || flags.contains(ArrayFlags::C_CONTIGUOUS),
    )
}

fn fnc<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let flags = flags_of(slf);
    bool_object(
        slf.py(),
        flags.contains(ArrayFlags::F_CONTIGUOUS) && !flags.contains(ArrayFlags::C_CONTIGUOUS),
    )
}

/// As in NumPy, any one of the flags is enough here.
fn farray<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let flags = flags_of(slf);
    let any = ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE | ArrayFlags::F_CONTIGUOUS;
    bool_object(
        slf.py(),
        (flags & any) != ArrayFlags::NONE && !flags.contains(ArrayFlags::C_CONTIGUOUS),
    )
}

fn num<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(flags_of(slf).0.into_pyobject(slf.py())?.into_any())
}

/// Sets one flag through `arr.setflags`, whose argument it is.
fn set(slf: &Obj<'_>, value: Option<&Obj<'_>>, name: &str, argument: usize) -> PyResult<()> {
    let py = slf.py();
    let Some(value) = value else {
        return Err(PyAttributeError::new_err(format!(
            "Cannot delete flags {name} attribute"
        )));
    };
    let Some(array) = array_of(slf) else {
        return Err(PyValueError::new_err("Cannot set flags on array scalars."));
    };
    let value = value.is_truthy()?;
    let args: [Obj<'_>; 3] = std::array::from_fn(|i| match i == argument {
        true => PyBool::new(py, value).to_owned().into_any(),
        false => py.None().into_bound(py),
    });
    array
        .call_method1(intern!(py, "setflags"), PyTuple::new(py, args)?)
        .map(|_| ())
}

fn set_writeable(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    set(slf, value, "writeable", 0)
}

fn set_aligned(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    set(slf, value, "aligned", 1)
}

fn set_writebackifcopy(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    set(slf, value, "writebackifcopy", 2)
}

fn warn_on_write<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(PyAttributeError::new_err(format!(
        "attribute '_warn_on_write' of '{}._core.multiarray.flagsobj' objects is not readable",
        package!()
    )))
}

fn set_warn_on_write(slf: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyAttributeError::new_err(
            "Cannot delete flags _warn_on_write attribute",
        ));
    };
    if !value.is_truthy()? {
        return Err(PyValueError::new_err(
            "cannot clear '_warn_on_write', set writeable True to clear this private flag",
        ));
    }
    match array_of(slf) {
        Some(array) if array.flags().contains(ArrayFlags::WRITEABLE) => {
            array.set_flag(ArrayFlags::WARN_ON_WRITE, true);
            Ok(())
        }
        _ => Err(PyValueError::new_err(
            "cannot set '_warn_on_write' flag when 'writable' is False",
        )),
    }
}

/// The text of a `str` or `bytes` key.
fn key_text(key: &Obj<'_>) -> Option<String> {
    if let Ok(text) = key.cast::<PyString>() {
        return text.to_str().ok().map(str::to_owned);
    }
    String::from_utf8(key.cast::<PyBytes>().ok()?.as_bytes().to_vec()).ok()
}

fn unknown_flag() -> PyErr {
    PyKeyError::new_err("Unknown flag")
}

fn subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    match key_text(key).as_deref() {
        Some("C" | "CONTIGUOUS" | "C_CONTIGUOUS") => contiguous(slf),
        Some("F" | "FORTRAN" | "F_CONTIGUOUS") => fortran(slf),
        Some("W" | "WRITEABLE") => writeable(slf),
        Some("B" | "BEHAVED") => behaved(slf),
        Some("O" | "OWNDATA") => owndata(slf),
        Some("A" | "ALIGNED") => aligned(slf),
        Some("X" | "WRITEBACKIFCOPY") => writebackifcopy(slf),
        Some("CA" | "CARRAY") => carray(slf),
        Some("FA" | "FARRAY") => farray(slf),
        Some("FNC") => fnc(slf),
        Some("FORC") => forc(slf),
        _ => Err(unknown_flag()),
    }
}

fn assign(slf: &Obj<'_>, key: &Obj<'_>, value: Option<&Obj<'_>>) -> PyResult<()> {
    match key_text(key).as_deref() {
        Some("W" | "WRITEABLE") => set_writeable(slf, value),
        Some("A" | "ALIGNED") => set_aligned(slf, value),
        Some("X" | "WRITEBACKIFCOPY") => set_writebackifcopy(slf, value),
        _ => Err(unknown_flag()),
    }
}

fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let flags = flags_of(slf);
    let mut text = String::new();
    for (name, flag) in [
        ("C_CONTIGUOUS", ArrayFlags::C_CONTIGUOUS),
        ("F_CONTIGUOUS", ArrayFlags::F_CONTIGUOUS),
        ("OWNDATA", ArrayFlags::OWNDATA),
        ("WRITEABLE", ArrayFlags::WRITEABLE),
        ("ALIGNED", ArrayFlags::ALIGNED),
        ("WRITEBACKIFCOPY", ArrayFlags::WRITEBACKIFCOPY),
    ] {
        text += &format!(
            "  {name} : {}",
            if flags.contains(flag) {
                "True"
            } else {
                "False"
            }
        );
        if flag == ArrayFlags::WRITEABLE && flags.contains(ArrayFlags::WARN_ON_WRITE) {
            text += "  (with WARN_ON_WRITE=True)";
        }
        text += "\n";
    }
    Ok(PyString::new(slf.py(), &text).into_any())
}

fn richcompare<'py>(slf: &Obj<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let same_type = TYPE.is_type_of(other);
    match op {
        CompareOp::Eq if same_type => bool_object(py, flags_of(slf) == flags_of(other)),
        CompareOp::Ne if same_type => bool_object(py, flags_of(slf) != flags_of(other)),
        _ => Ok(py.NotImplemented().into_bound(py)),
    }
}

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(TYPE.bind(py))
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the struct layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!("._core.multiarray.flagsobj"),
            size_of::<FlagsObject>(),
            |t| {
                t.tp_dealloc = Some(slot!(dealloc dealloc));
                t.tp_new = Some(slot!(new flagsobj_new));
                t.tp_repr = Some(slot!(unary PyAny, repr));
                t.tp_str = Some(slot!(unary PyAny, repr));
                t.tp_richcompare = Some(slot!(richcompare PyAny, richcompare));
                t.tp_hash = Some(ffi::PyObject_HashNotImplemented);
                t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                    mp_length: None,
                    mp_subscript: Some(slot!(subscript PyAny, subscript)),
                    mp_ass_subscript: Some(slot!(assign PyAny, assign)),
                }]);
                t.tp_getset = getset!(PyAny {
                    "contiguous" => contiguous;
                    "c_contiguous" => contiguous;
                    "f_contiguous" => fortran;
                    "fortran" => fortran;
                    "writebackifcopy" => writebackifcopy, set set_writebackifcopy;
                    "owndata" => owndata;
                    "aligned" => aligned, set set_aligned;
                    "writeable" => writeable, set set_writeable;
                    "_writeable_no_warn" => writeable_no_warn;
                    "_warn_on_write" => warn_on_write, set set_warn_on_write;
                    "fnc" => fnc;
                    "forc" => forc;
                    "behaved" => behaved;
                    "carray" => carray;
                    "farray" => farray;
                    "num" => num;
                });
            },
        )
    }
}
