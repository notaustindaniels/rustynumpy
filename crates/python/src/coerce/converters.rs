//! Converters for arguments that are not arrays: shapes, orders, casting rules and so on
//! (`_core/src/multiarray/conversion_utils.c`).
//!
//! They fit [`parse_args!`](crate::parse_args) and [`with`](crate::runtime::args::with). Those for
//! which `None` means "not given" return an `Option`.

use std::ffi::{c_int, c_long};

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList, PySequence, PyString, PyTuple};
use rustynumpy_core::args::{Casting, MAXDIMS, NewShape, Order};
use rustynumpy_core::index::funcs::{ClipMode, ClipModes};
use rustynumpy_core::linear::products::CorrelateMode;
use rustynumpy_core::sorting::{SearchSide, SelectKind, SortKind};

use crate::runtime::args::{index_or, int_from_index};
use crate::runtime::{Object, imports, objects, text};

/// `copy=` of functions that make arrays (`NPY_COPYMODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyMode {
    /// `False` and `_CopyMode.NEVER`: fail if a copy is needed.
    Never = 0,
    Always = 1,
    IfNeeded = 2,
}

/// One dimension; numbers that are too large have their own error (`dimension_from_scalar`).
fn dimension(object: &Object<'_>) -> PyResult<isize> {
    int_from_index(object).map_err(|error| {
        match error.is_instance_of::<PyOverflowError>(object.py()) {
            true => PyValueError::new_err("Maximum allowed dimension exceeded"),
            false => error,
        }
    })
}

/// An integer or a sequence of them (`PyArray_IntpConverter`): shapes and strides.
pub fn shape(object: &Object<'_>) -> PyResult<NewShape> {
    if object.is_none() {
        return Err(PyTypeError::new_err("Use () not None as shape arguments"));
    }
    match items(object) {
        Some(items) if items.len() > MAXDIMS => Err(PyValueError::new_err(format!(
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
            items.len()
        ))),
        Some(items) => items.iter().map(dimension).collect(),
        None => single(object).map(|n| [n].into_iter().collect()),
    }
}

/// The items of a sequence; `None` for `int` and what cannot be read as a sequence.
fn items<'py>(object: &Object<'py>) -> Option<Vec<Object<'py>>> {
    if let Ok(tuple) = object.cast_exact::<PyTuple>() {
        return Some(tuple.iter().collect());
    }
    if object.is_exact_instance_of::<PyInt>() {
        return None;
    }
    // SAFETY: a valid object. `PySequence_List` leaves an exception, which `list` clears.
    unsafe {
        if ffi::PySequence_Check(object.as_ptr()) == 0 {
            return None;
        }
        let list = Bound::from_owned_ptr_or_err(
            object.py(),
            ffi::PySequence_List(object.cast_unchecked::<PySequence>().as_ptr()),
        );
        list.ok().map(|list| list.cast_unchecked::<PyList>().iter().collect())
    }
}

fn single(object: &Object<'_>) -> PyResult<isize> {
    dimension(object).map_err(|error| {
        if !error.is_instance_of::<PyTypeError>(object.py()) {
            return error;
        }
        match text::short_repr(object, 100) {
            Ok(shown) => PyTypeError::new_err(format!(
                "expected a sequence of integers or a single integer, got '{shown}'"
            )),
            Err(error) => error,
        }
    })
}

/// At most the first `limit` numbers of a sequence, or a single one (`PyArray_IntpFromSequence`).
pub fn leading_ints(object: &Object<'_>, limit: usize) -> PyResult<Vec<isize>> {
    match items(object) {
        Some(items) => items.iter().take(limit).map(dimension).collect(),
        None => Ok(vec![single(object)?]),
    }
}

/// [`shape`], but `None` for `None` (`PyArray_OptionalIntpConverter`).
pub fn optional_shape(object: &Object<'_>) -> PyResult<Option<NewShape>> {
    if object.is_none() { Ok(None) } else { shape(object).map(Some) }
}

/// A C `int` with the message `message` for other types (`PyArray_PyIntAsInt_ErrMsg`).
fn int_or(object: &Object<'_>, message: &'static str) -> PyResult<c_int> {
    let value = index_or(object, message)?;
    c_int::try_from(value).map_err(|_| PyValueError::new_err("integer won't fit into a C int"))
}

/// `PyArray_PyIntAsInt`
pub fn int(object: &Object<'_>) -> PyResult<c_int> {
    int_or(object, "an integer is required")
}

/// `axis=`: `None` for `None`, which stands for all axes or a flat view (`PyArray_AxisConverter`).
pub fn axis(object: &Object<'_>) -> PyResult<Option<isize>> {
    if object.is_none() {
        return Ok(None);
    }
    int_or(object, "an integer is required for the axis").map(|axis| Some(axis as isize))
}

/// Give the text of a `str` or `bytes` to `parse`, which returns `None` for texts it does not know
/// (`string_converter_helper`).
fn keyword<T>(
    object: &Object<'_>,
    name: &str,
    message: &str,
    parse: impl Fn(&str) -> PyResult<Option<T>>,
) -> PyResult<T> {
    let py = object.py();
    let unknown = || match object.repr() {
        Ok(shown) => {
            PyValueError::new_err(format!("{name} {message} (got {})", text::lossy(&shown)))
        }
        Err(error) => error,
    };
    let string = if object.is_instance_of::<PyBytes>() {
        // SAFETY: a valid object; null stands for UTF-8 and "strict".
        let decoded = unsafe {
            let made = ffi::PyUnicode_FromEncodedObject(
                object.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
            );
            Bound::from_owned_ptr_or_err(py, made)
        };
        decoded.map_err(|_| unknown())?
    } else if object.is_instance_of::<PyString>() {
        object.clone()
    } else {
        return Err(PyTypeError::new_err(format!(
            "{name} must be str, not {}",
            objects::type_name(object)
        )));
    };
    parse(string.cast::<PyString>()?.to_str()?)?.ok_or_else(unknown)
}

/// `order=`, or `None` for `None` (`PyArray_OrderConverter`).
pub fn order(object: &Object<'_>) -> PyResult<Option<Order>> {
    if object.is_none() {
        return Ok(None);
    }
    keyword(object, "order", "must be one of 'C', 'F', 'A', or 'K'", |s| Ok(s.parse().ok()))
        .map(Some)
}

/// `casting=` (`PyArray_CastingConverter`).
pub fn casting(object: &Object<'_>) -> PyResult<Casting> {
    let message = "must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe'";
    keyword(object, "casting", message, |s| Ok(s.parse().ok().filter(|c| *c != Casting::SameValue)))
}

/// `casting=` of `astype`, which also knows `same_value` (`PyArray_CastingConverterSameValue`).
pub fn casting_same_value(object: &Object<'_>) -> PyResult<Casting> {
    let message = "must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', 'same_value'";
    keyword(object, "casting", message, |s| Ok(s.parse().ok()))
}

/// The first character of the byte order, or `None` if it is not known
/// (`PyArray_ByteorderConverter`).
pub fn byteorder(object: &Object<'_>) -> PyResult<char> {
    keyword(object, "byteorder", "not recognized", |s| {
        Ok(match s.as_bytes().first() {
            Some(c @ (b'>' | b'<' | b'=' | b'|')) => Some(*c as char),
            Some(b'b' | b'B') => Some('>'),
            Some(b'l' | b'L') => Some('<'),
            Some(b'n' | b'N') => Some('='),
            Some(b'i' | b'I') => Some('|'),
            Some(b's' | b'S') => Some('S'),
            _ => None,
        })
    })
}

/// `kind=` of sorts, or `None` for `None` (`PyArray_SortkindConverter`).
pub fn sort_kind(object: &Object<'_>) -> PyResult<Option<SortKind>> {
    if object.is_none() {
        return Ok(None);
    }
    keyword(object, "sort kind", "must be one of 'quick', 'heap', or 'stable'", |s| {
        Ok(match s.as_bytes().first() {
            Some(b'q' | b'Q') => Some(SortKind::Quicksort),
            Some(b'h' | b'H') => Some(SortKind::Heapsort),
            Some(b'm' | b'M' | b's' | b'S') => Some(SortKind::Stable),
            _ => None,
        })
    })
    .map(Some)
}

/// `kind=` of partitions, of which there is only one (`PyArray_SelectkindConverter`).
pub fn select_kind(object: &Object<'_>) -> PyResult<SelectKind> {
    keyword(object, "select kind", "must be 'introselect'", |s| {
        Ok((s == "introselect").then_some(SelectKind::Introselect))
    })
}

/// `side=` of `searchsorted` (`PyArray_SearchsideConverter`).
pub fn search_side(object: &Object<'_>) -> PyResult<SearchSide> {
    keyword(object, "search side", "must be 'left' or 'right'", |s| match s {
        "left" => Ok(Some(SearchSide::Left)),
        "right" => Ok(Some(SearchSide::Right)),
        _ if s.starts_with(['l', 'L', 'r', 'R']) => {
            Err(PyValueError::new_err("search side must be one of 'left' or 'right'"))
        }
        _ => Ok(None),
    })
}

/// `mode=` of functions that take indices: a string, or one of the constants `CLIP`, `WRAP` and
/// `RAISE`. `None` is `Raise` (`PyArray_ClipmodeConverter`).
pub fn clip_mode(object: &Object<'_>) -> PyResult<ClipMode> {
    if object.is_none() {
        return Ok(ClipMode::Raise);
    }
    if object.is_instance_of::<PyString>() || object.is_instance_of::<PyBytes>() {
        let message = "must be one of 'clip', 'raise', or 'wrap'";
        return keyword(object, "clipmode", message, |s| match s {
            "clip" => Ok(Some(ClipMode::Clip)),
            "wrap" => Ok(Some(ClipMode::Wrap)),
            "raise" => Ok(Some(ClipMode::Raise)),
            _ if s.starts_with(['c', 'C', 'w', 'W', 'r', 'R']) => {
                Err(PyValueError::new_err("Use one of 'clip', 'raise', or 'wrap' for clip mode"))
            }
            _ => Ok(None),
        });
    }
    match int(object) {
        Ok(0) => Ok(ClipMode::Clip),
        Ok(1) => Ok(ClipMode::Wrap),
        Ok(2) => Ok(ClipMode::Raise),
        Ok(_) => Err(PyValueError::new_err(
            "integer clipmode must be RAISE, WRAP, or CLIP from 'numpy._core.multiarray'",
        )),
        Err(_) => Err(PyTypeError::new_err("clipmode not understood")),
    }
}

/// `mode=` for `n` axes: one for all of them, or a list or tuple with one for each
/// (`PyArray_ConvertClipmodeSequence`).
pub fn clip_modes(object: Option<&Object<'_>>, n: usize) -> PyResult<ClipModes> {
    let Some(object) = object else { return Ok(ClipModes::default()) };
    if !object.is_instance_of::<PyTuple>() && !object.is_instance_of::<PyList>() {
        return clip_mode(object).map(ClipModes::All);
    }
    let length = object.len()?;
    if length != n {
        return Err(PyValueError::new_err(format!(
            "list of clipmodes has wrong length ({length} instead of {n})"
        )));
    }
    let modes = object.try_iter()?.map(|mode| clip_mode(&mode?)).collect::<PyResult<Vec<_>>>()?;
    Ok(ClipModes::Each(modes))
}

/// `mode=` of `correlate`: a string or a number (`PyArray_CorrelatemodeConverter`).
pub fn correlate_mode(object: &Object<'_>) -> PyResult<CorrelateMode> {
    if object.is_instance_of::<PyString>() {
        return keyword(object, "mode", "must be one of 'valid', 'same', or 'full'", |s| match s {
            "valid" => Ok(Some(CorrelateMode::Valid)),
            "same" => Ok(Some(CorrelateMode::Same)),
            "full" => Ok(Some(CorrelateMode::Full)),
            _ if s.starts_with(['v', 'V', 's', 'S', 'f', 'F']) => Err(PyValueError::new_err(
                "Use one of 'valid', 'same', or 'full' for convolve/correlate mode",
            )),
            _ => Ok(None),
        });
    }
    match int(object) {
        Ok(0) => Ok(CorrelateMode::Valid),
        Ok(1) => Ok(CorrelateMode::Same),
        Ok(2) => Ok(CorrelateMode::Full),
        Ok(_) => Err(PyValueError::new_err("integer convolve/correlate mode must be 0, 1, or 2")),
        Err(_) => Err(PyTypeError::new_err("convolve/correlate mode not understood")),
    }
}

fn is_copy_mode(object: &Object<'_>) -> PyResult<bool> {
    Ok(object.get_type().is(imports::COPY_MODE.get(object.py())?))
}

/// `copy=` of `np.array` and `reshape`: `None`, a truth value or a `_CopyMode`
/// (`PyArray_CopyConverter`).
pub fn copy_mode(object: &Object<'_>) -> PyResult<CopyMode> {
    if object.is_none() {
        return Ok(CopyMode::IfNeeded);
    }
    if object.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(
            "strings are not allowed for 'copy' keyword. Use True/False/None instead.",
        ));
    }
    let mode = match is_copy_mode(object)? {
        true => object.getattr("value")?.extract::<c_long>()?,
        false => object.is_truthy()?.into(),
    };
    Ok(match mode {
        0 => CopyMode::Never,
        2 => CopyMode::IfNeeded,
        _ => CopyMode::Always,
    })
}

/// `copy=` of `astype`: may the result be the array itself? (`PyArray_AsTypeCopyConverter`)
pub fn astype_copy(object: &Object<'_>) -> PyResult<bool> {
    if is_copy_mode(object)? {
        return Err(PyValueError::new_err(
            "_CopyMode enum is not allowed for astype function. Use true/false instead.",
        ));
    }
    object.is_truthy()
}

/// `out=`: an array, or `None` for `None` (`PyArray_OutputConverter`).
pub fn output<'py>(object: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    if object.is_none() {
        Ok(None)
    } else if crate::array::is_array(object) {
        Ok(Some(object.clone()))
    } else {
        Err(PyTypeError::new_err("output must be an array"))
    }
}

/// `device=`, which can only be the string `cpu` (`PyArray_DeviceConverterOptional`).
pub fn device(object: &Object<'_>) -> PyResult<()> {
    if object.is_none() || object.cast::<PyString>().is_ok_and(|s| s == "cpu") {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "Device not understood. Only \"cpu\" is allowed, but received: {}",
        text::lossy(&object.str()?)
    )))
}
