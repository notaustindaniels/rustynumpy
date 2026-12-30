//! Converting arguments to the values NumPy's functions work with
//! (`conversion_utils.c`).

use crate::array::ARRAY_TYPE;
use crate::array::storage::keep;
use crate::prelude::*;
use crate::support::types::check_exact;
use crate::support::{View, type_name_of, warn_with};
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::types::PyInt;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::dtype::ByteOrderChange;
pub use rustynumpy_core::flags::CopyMode;
use rustynumpy_core::flags::{ClipMode, CorrelateMode, SearchSide, SortFlags};
use std::ffi::{c_long, c_longlong};

/// An empty vector with room for `count` values. The lengths of arrays, for example those of
/// `np.broadcast_to`, and of other sequences can be larger than the memory.
pub fn vec_for<T>(count: usize) -> PyResult<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(count)
        .map_err(|_| PyMemoryError::new_err(()))?;
    Ok(vec)
}

/// `PyArray_PyIntAsIntp`: anything with `__index__`, except bools.
#[inline]
pub fn int_arg(obj: &Obj<'_>) -> PyResult<isize> {
    int_arg_or(obj, "an integer is required")
}

/// Like [`int_arg`] with another message for objects that are no integers.
pub fn int_arg_or(obj: &Obj<'_>, message: &'static str) -> PyResult<isize> {
    // SAFETY: plain C API calls on live objects.
    unsafe {
        if ffi::PyLong_CheckExact(obj.as_ptr()) != 0 {
            let value = ffi::PyLong_AsSsize_t(obj.as_ptr());
            if value == -1
                && let Some(err) = PyErr::take(obj.py())
            {
                return Err(if err.is_instance_of::<PyOverflowError>(obj.py()) {
                    PyOverflowError::new_err("Python int too large to convert to C long")
                } else {
                    err
                });
            }
            return Ok(value);
        }
        if obj.is_instance_of::<PyBool>() || crate::scalar::typenum_of(obj) == Some(TypeNum::Bool) {
            return Err(PyTypeError::new_err(message));
        }
        let index = Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Index(obj.as_ptr()))?;
        let value = ffi::PyLong_AsSsize_t(index.as_ptr());
        if value == -1
            && let Some(err) = PyErr::take(obj.py())
        {
            return Err(if err.is_instance_of::<PyOverflowError>(obj.py()) {
                PyOverflowError::new_err("Python int too large to convert to C long")
            } else {
                err
            });
        }
        Ok(value)
    }
}

// The source may be Py_ssize_t or C long. The latter already fits
// an int on Windows. Keep each parser's exception for wider inputs.
fn as_c_int(value: impl TryInto<i32>, overflow: impl FnOnce() -> PyErr) -> PyResult<i32> {
    value.try_into().map_err(|_| overflow())
}

/// `PyArray_PyIntAsInt`: an integer that fits a C `int`.
pub fn c_int_arg(obj: &Obj<'_>) -> PyResult<i32> {
    c_int_arg_or(obj, "an integer is required")
}

pub fn c_int_arg_or(obj: &Obj<'_>, message: &'static str) -> PyResult<i32> {
    as_c_int(int_arg_or(obj, message)?, || {
        PyValueError::new_err("integer won't fit into a C int")
    })
}

/// `PyArray_PythonPyIntFromInt`: almost what `PyArg_Parse` does for `i` (see
/// [`parsed_int`]), but with other messages. Bools count as integers here.
pub fn python_int_arg(obj: &Obj<'_>) -> PyResult<i32> {
    // SAFETY: plain C API calls on live objects.
    unsafe {
        if ffi::PyFloat_Check(obj.as_ptr()) != 0 {
            return Err(PyTypeError::new_err("integer argument expected, got float"));
        }
        let value = ffi::PyLong_AsLong(obj.as_ptr());
        if value == -1
            && let Some(err) = PyErr::take(obj.py())
        {
            return Err(err);
        }
        as_c_int(value, || {
            PyOverflowError::new_err("Python int too large to convert to C int")
        })
    }
}

/// Converts an integer with a function of CPython that returns -1 if it fails.
fn parsed<T: PartialEq + From<i8>>(
    obj: &Obj<'_>,
    convert: unsafe extern "C" fn(*mut ffi::PyObject) -> T,
) -> PyResult<T> {
    // SAFETY: a live object, and the interpreter is attached.
    let value = unsafe { convert(obj.as_ptr()) };
    if value == T::from(-1)
        && let Some(err) = PyErr::take(obj.py())
    {
        return Err(err);
    }
    Ok(value)
}

/// An argument that NumPy leaves to `PyArg_ParseTupleAndKeywords` with the format `i`, which
/// has messages of its own.
pub fn parsed_int(obj: &Obj<'_>) -> PyResult<i32> {
    let value = parsed_long(obj)?;
    as_c_int(value, || {
        PyOverflowError::new_err(match value {
            ..0 => "signed integer is less than minimum",
            _ => "signed integer is greater than maximum",
        })
    })
}

/// The format `l`. See [`parsed_int`].
pub fn parsed_long(obj: &Obj<'_>) -> PyResult<c_long> {
    parsed(obj, ffi::PyLong_AsLong)
}

/// The format `L`. See [`parsed_int`].
pub fn parsed_long_long(obj: &Obj<'_>) -> PyResult<c_longlong> {
    parsed(obj, ffi::PyLong_AsLongLong)
}

/// The format `n`. See [`parsed_int`].
pub fn parsed_ssize(obj: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: returns a new reference or fails.
    let index =
        unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Index(obj.as_ptr()))? };
    parsed_index(&index)
}

/// `PyLong_AsSsize_t`, which does not take anything but integers.
pub fn parsed_index(obj: &Obj<'_>) -> PyResult<isize> {
    parsed(obj, ffi::PyLong_AsSsize_t)
}

/// `dimension_from_scalar`
pub fn dimension(obj: &Obj<'_>) -> PyResult<isize> {
    int_arg(obj).map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(obj.py()) {
            PyValueError::new_err("Maximum allowed dimension exceeded")
        } else {
            err
        }
    })
}

/// The number of characters of a `str` or bytes of a `bytes`. A subclass can define another length
/// with `__len__`.
pub fn text_len(obj: &Obj<'_>) -> Option<usize> {
    if let Ok(bytes) = obj.cast::<PyBytes>() {
        return Some(bytes.as_bytes().len());
    }
    let text = obj.cast::<PyString>().ok()?;
    // SAFETY: a live `str`, for which this does not fail.
    Some(unsafe { ffi::PyUnicode_GetLength(text.as_ptr()) } as usize)
}

/// A string from code points, which can include surrogates.
pub fn string_from_ucs4<'py>(py: Python<'py>, text: &[u32]) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new string or fails.
    unsafe {
        let kind = ffi::PyUnicode_4BYTE_KIND as i32;
        let text = ffi::PyUnicode_FromKindAndData(kind, text.as_ptr().cast(), text.len() as isize);
        Bound::from_owned_ptr_or_err(py, text)
    }
}

/// The first 100 characters of an object's `repr`, like `%.100R`.
pub fn short_repr(obj: &Obj<'_>) -> PyResult<String> {
    let repr = obj.repr()?;
    let text = repr.to_string_lossy();
    Ok(match text.char_indices().nth(100) {
        Some((end, _)) => text[..end].to_owned(),
        None => text.into_owned(),
    })
}

/// Whether the type of an object has the C function for items with a number
/// (`PySequence_Check`), which says little about the object.
pub fn is_sequence(obj: &Obj<'_>) -> bool {
    // SAFETY: a check of a live object.
    unsafe { ffi::PySequence_Check(obj.as_ptr()) != 0 }
}

/// The number of items (`PySequence_Size`). Mappings do not have one.
pub fn sequence_len(obj: &Obj<'_>) -> PyResult<usize> {
    // SAFETY: called with a live object. The result is negative if there is an exception.
    let len = unsafe { ffi::PySequence_Size(obj.as_ptr()) };
    usize::try_from(len).map_err(|_| PyErr::fetch(obj.py()))
}

/// An item (`PySequence_GetItem`).
pub fn sequence_item<'py>(obj: &Obj<'py>, i: isize) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PySequence_GetItem(obj.as_ptr(), i)) }
}

/// The items of a sequence argument, or `None` for a single integer.
pub fn sequence_items<'py>(obj: &Obj<'py>) -> Option<FastSequence<'py>> {
    if obj.is_exact_instance_of::<PyInt>() || !is_sequence(obj) {
        return None;
    }
    // Objects that merely look like sequences are treated as integers.
    FastSequence::new(obj, c"expected a sequence of integers or a single integer.").ok()
}

/// A list or tuple with the items of any iterable (`PySequence_Fast`).
#[derive(Clone)]
pub struct FastSequence<'py>(Obj<'py>);

impl<'py> FastSequence<'py> {
    pub fn new(obj: &Obj<'py>, message: &std::ffi::CStr) -> PyResult<FastSequence<'py>> {
        // SAFETY: returns a new reference or fails.
        unsafe {
            Bound::from_owned_ptr_or_err(
                obj.py(),
                ffi::PySequence_Fast(obj.as_ptr(), message.as_ptr()),
            )
            .map(FastSequence)
        }
    }

    /// The current length; the list may change while Python code runs.
    #[inline]
    pub fn len(&self) -> usize {
        // SAFETY: `ob_size` of a list or tuple.
        unsafe { ffi::Py_SIZE(self.0.as_ptr()) as usize }
    }

    /// The item at `i`, or `None` past the end.
    #[inline]
    pub fn get(&self, i: usize) -> Option<Obj<'py>> {
        if i >= self.len() {
            return None;
        }
        let ptr = self.0.as_ptr();
        // SAFETY: the index is in range; the item is borrowed from the
        // container, which we take a reference from right away.
        unsafe {
            let item = if ffi::PyList_Check(ptr) != 0 {
                ffi::PyList_GET_ITEM(ptr, i as isize)
            } else {
                ffi::PyTuple_GET_ITEM(ptr, i as isize)
            };
            Some(Bound::from_borrowed_ptr(self.0.py(), item))
        }
    }

    /// The item at `i`, borrowed from the sequence.
    ///
    /// # Safety
    /// `i` must be less than [`len`](Self::len).
    #[inline]
    pub unsafe fn item_ptr(&self, i: usize) -> *mut ffi::PyObject {
        debug_assert!(i < self.len());
        let ptr = self.0.as_ptr();
        // SAFETY: the index is in range.
        unsafe {
            if ffi::PyList_Check(ptr) != 0 {
                ffi::PyList_GET_ITEM(ptr, i as isize)
            } else {
                ffi::PyTuple_GET_ITEM(ptr, i as isize)
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = Obj<'py>> + '_ {
        (0..).map_while(|i| self.get(i))
    }

    pub fn as_any(&self) -> &Obj<'py> {
        &self.0
    }
}

/// `PyArray_IntpConverter`: a shape, given as one integer or a sequence.
pub fn shape_arg(obj: &Obj<'_>) -> PyResult<Dims> {
    if obj.is_none() {
        return Err(PyTypeError::new_err("Use () not None as shape arguments"));
    }
    int_sequence(obj)
}

/// `PyArray_OptionalIntpConverter`
pub fn optional_shape_arg(obj: Option<&Obj<'_>>) -> PyResult<Option<Dims>> {
    obj.filter(|obj| !obj.is_none()).map(shape_arg).transpose()
}

/// One integer or a sequence of up to [`MAXDIMS`] integers.
pub fn int_sequence(obj: &Obj<'_>) -> PyResult<Dims> {
    if let Some(items) = sequence_items(obj) {
        let len = items.len();
        if len > MAXDIMS {
            return Err(PyValueError::new_err(format!(
                "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {len}"
            )));
        }
        // Converting an item can change the list.
        let missing = || PyIndexError::new_err("list index out of range");
        let sizes = (0..len).map(|i| dimension(&items.get(i).ok_or_else(missing)?));
        return sizes.collect();
    }
    Ok(Dims::from_slice(&[single_dimension(obj)?]))
}

/// The scalar alternative to a sequence of dimensions in the C converters.
pub fn single_dimension(obj: &Obj<'_>) -> PyResult<isize> {
    match dimension(obj) {
        Ok(value) => Ok(value),
        Err(err) if err.is_instance_of::<PyTypeError>(obj.py()) => {
            Err(PyTypeError::new_err(format!(
                "expected a sequence of integers or a single integer, got '{}'",
                short_repr(obj)?
            )))
        }
        Err(err) => Err(err),
    }
}

/// NumPy 2 uses NPY_MIN_INT for NPY_RAVEL_AXIS. NPY_MAXDIMS is an
/// ordinary (out-of-range) axis, including for binary clients.
#[inline]
pub fn ravel_axis(axis: i32) -> Option<i32> {
    (axis != i32::MIN).then_some(axis)
}

/// `PyArray_AxisConverter`: `None` stands for the flattened array.
#[inline]
pub fn axis_arg(obj: Option<&Obj<'_>>) -> PyResult<Option<isize>> {
    match obj {
        Some(obj) if !obj.is_none() => {
            let axis = c_int_arg_or(obj, "an integer is required for the axis")?;
            Ok(ravel_axis(axis).map(|n| n as isize))
        }
        _ => Ok(None),
    }
}

/// Checks an axis against the number of dimensions and makes it non-negative
/// (`check_and_adjust_axis`).
pub fn normalize_axis(axis: isize, ndim: usize) -> PyResult<usize> {
    rustynumpy_core::dims::normalize_axis(axis, ndim).or_raise()
}

/// `PyArray_ConvertMultiAxis`: which axes a reduction runs over.
pub fn multi_axis_arg(obj: Option<&Obj<'_>>, ndim: usize) -> PyResult<SmallVec<[bool; 8]>> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(SmallVec::from_elem(true, ndim));
    };
    let mut flags = SmallVec::from_elem(false, ndim);
    if let Ok(axes) = obj.cast::<PyTuple>() {
        for item in axes.iter() {
            let axis = c_int_arg_or(&item, "integers are required for the axis tuple elements")?;
            let axis = normalize_axis(axis as isize, ndim)?;
            if std::mem::replace(&mut flags[axis], true) {
                return Err(PyValueError::new_err("duplicate value in 'axis'"));
            }
        }
        return Ok(flags);
    }
    let axis = c_int_arg_or(obj, "an integer is required for the axis")?;
    // 0-d arrays accept the axes of a 1-d array, for backwards compatibility.
    if ndim == 0 && (axis == 0 || axis == -1) {
        return Ok(flags);
    }
    flags[normalize_axis(axis as isize, ndim)?] = true;
    Ok(flags)
}

/// `PyArray_BoolConverter`, with a default for arguments that were not given.
#[inline]
pub fn bool_arg(obj: Option<&Obj<'_>>, default: bool) -> PyResult<bool> {
    match obj {
        Some(obj) => obj.is_truthy(),
        None => Ok(default),
    }
}

/// `PyArray_OptionalBoolConverter`: `None` also means the default.
#[inline]
pub fn optional_bool_arg(obj: Option<&Obj<'_>>, default: bool) -> PyResult<bool> {
    bool_arg(obj.filter(|obj| !obj.is_none()), default)
}

/// `PyArray_CopyConverter`
pub fn copy_arg(obj: Option<&Obj<'_>>, default: CopyMode) -> PyResult<CopyMode> {
    let Some(obj) = obj else { return Ok(default) };
    let py = obj.py();
    if obj.is_none() {
        return Ok(CopyMode::IfNeeded);
    }
    if let Ok(flag) = obj.cast_exact::<PyBool>() {
        return Ok(if flag.is_true() {
            CopyMode::Always
        } else {
            CopyMode::Never
        });
    }
    if obj.get_type().is(imported!(py, "", "_CopyMode")?) {
        return Ok(match obj.getattr("value")?.extract::<i32>()? {
            0 => CopyMode::Never,
            1 => CopyMode::Always,
            _ => CopyMode::IfNeeded,
        });
    }
    if obj.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(
            "strings are not allowed for 'copy' keyword. Use True/False/None instead.",
        ));
    }
    Ok(if obj.is_truthy()? {
        CopyMode::Always
    } else {
        CopyMode::Never
    })
}

/// `PyArray_AsTypeCopyConverter`
pub fn astype_copy_arg(obj: Option<&Obj<'_>>) -> PyResult<bool> {
    let Some(obj) = obj else { return Ok(true) };
    if obj.get_type().is(imported!(obj.py(), "", "_CopyMode")?) {
        return Err(PyValueError::new_err(
            "_CopyMode enum is not allowed for astype function. Use true/false instead.",
        ));
    }
    obj.is_truthy()
}

/// Parses an option given as `str` or `bytes` (`string_converter_helper`). The
/// parser returns `Err(None)` for unknown values.
fn option<T>(
    obj: &Obj<'_>,
    name: &str,
    allowed: &str,
    parse: impl FnOnce(&str) -> Result<T, Option<PyErr>>,
) -> PyResult<T> {
    let not_understood = || -> PyResult<PyErr> {
        Ok(PyValueError::new_err(format!(
            "{name} {allowed} (got {})",
            obj.repr()?.to_string_lossy()
        )))
    };
    let decoded;
    let text = if let Ok(text) = obj.cast::<PyString>() {
        text.to_str()?
    } else if let Ok(bytes) = obj.cast::<PyBytes>() {
        decoded = bytes.as_bytes();
        match std::str::from_utf8(decoded) {
            Ok(text) => text,
            Err(_) => return Err(not_understood()?),
        }
    } else {
        return Err(PyTypeError::new_err(format!(
            "{name} must be str, not {}",
            type_name_of(obj)
        )));
    };
    match parse(text) {
        Ok(value) => Ok(value),
        Err(Some(err)) => Err(err),
        Err(None) => Err(not_understood()?),
    }
}

/// `PyArray_OrderConverter`. `None` is the same as leaving the argument out.
pub fn order_arg(obj: Option<&Obj<'_>>, default: Order) -> PyResult<Order> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(default);
    };
    option(
        obj,
        "order",
        "must be one of 'C', 'F', 'A', or 'K'",
        |text| {
            Ok(match text {
                "C" | "c" => Order::C,
                "F" | "f" => Order::F,
                "A" | "a" => Order::Any,
                "K" | "k" => Order::Keep,
                _ => return Err(None),
            })
        },
    )
}

fn parse_casting(text: &str) -> Option<Casting> {
    Some(match text {
        "no" => Casting::No,
        "equiv" => Casting::Equiv,
        "safe" => Casting::Safe,
        "same_kind" => Casting::SameKind,
        "unsafe" => Casting::Unsafe,
        _ => return None,
    })
}

/// `PyArray_CastingConverter`
pub fn casting_arg(obj: Option<&Obj<'_>>, default: Casting) -> PyResult<Casting> {
    let Some(obj) = obj else { return Ok(default) };
    option(
        obj,
        "casting",
        "must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe'",
        |text| parse_casting(text).ok_or(None),
    )
}

/// `PyArray_CastingConverterSameValue`
pub fn casting_arg_same_value(obj: Option<&Obj<'_>>, default: Casting) -> PyResult<Casting> {
    let Some(obj) = obj else { return Ok(default) };
    let allowed = "must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', 'same_value'";
    option(obj, "casting", allowed, |text| match text {
        "same_value" => Ok(Casting::SameValue),
        _ => parse_casting(text).ok_or(None),
    })
}

/// `PyArray_SortkindConverter`; `None` leaves the choice to the caller.
pub fn sortkind_arg(obj: Option<&Obj<'_>>) -> PyResult<Option<SortFlags>> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(None);
    };
    option(
        obj,
        "sort kind",
        "must be one of 'quick', 'heap', or 'stable'",
        |text| {
            Ok(Some(match text.as_bytes().first() {
                Some(b'q' | b'Q') => SortFlags::NONE,
                Some(b'h' | b'H') => SortFlags::HEAP,
                Some(b'm' | b'M' | b's' | b'S') => SortFlags::STABLE,
                _ => return Err(None),
            }))
        },
    )
}

/// `PyArray_SelectkindConverter`: there is only one algorithm.
pub fn check_selectkind(obj: Option<&Obj<'_>>) -> PyResult<()> {
    let Some(obj) = obj else { return Ok(()) };
    option(obj, "select kind", "must be 'introselect'", |text| {
        if text == "introselect" {
            Ok(())
        } else {
            Err(None)
        }
    })
}

/// Options that may be abbreviated in the lookup but must then be spelled out.
fn exact<T>(value: T, spelled_out: bool, message: &'static str) -> Result<T, Option<PyErr>> {
    if spelled_out {
        Ok(value)
    } else {
        Err(Some(PyValueError::new_err(message)))
    }
}

/// `PyArray_SearchsideConverter`
pub fn searchside_arg(obj: Option<&Obj<'_>>, default: SearchSide) -> PyResult<SearchSide> {
    let Some(obj) = obj else { return Ok(default) };
    let message = "search side must be one of 'left' or 'right'";
    option(
        obj,
        "search side",
        "must be 'left' or 'right'",
        |text| match text.as_bytes().first() {
            Some(b'l' | b'L') => exact(SearchSide::Left, text == "left", message),
            Some(b'r' | b'R') => exact(SearchSide::Right, text == "right", message),
            _ => Err(None),
        },
    )
}

/// `PyArray_ClipmodeConverter`
pub fn clipmode_arg(obj: Option<&Obj<'_>>) -> PyResult<ClipMode> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(ClipMode::Raise);
    };
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        let message = "Use one of 'clip', 'raise', or 'wrap' for clip mode";
        return option(
            obj,
            "clipmode",
            "must be one of 'clip', 'raise', or 'wrap'",
            |text| match text.as_bytes().first() {
                Some(b'c' | b'C') => exact(ClipMode::Clip, text == "clip", message),
                Some(b'w' | b'W') => exact(ClipMode::Wrap, text == "wrap", message),
                Some(b'r' | b'R') => exact(ClipMode::Raise, text == "raise", message),
                _ => Err(None),
            },
        );
    }
    match c_int_arg(obj) {
        Ok(0) => Ok(ClipMode::Clip),
        Ok(1) => Ok(ClipMode::Wrap),
        Ok(2) => Ok(ClipMode::Raise),
        Ok(_) => Err(PyValueError::new_err(concat!(
            "integer clipmode must be RAISE, WRAP, or CLIP from '",
            package!(),
            "._core.multiarray'"
        ))),
        Err(_) => Err(PyTypeError::new_err("clipmode not understood")),
    }
}

/// `PyArray_ConvertClipmodeSequence`: one mode for each of `n` axes.
pub fn clipmode_sequence_arg(obj: Option<&Obj<'_>>, n: usize) -> PyResult<Vec<ClipMode>> {
    if let Some(obj) = obj
        && (obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>())
    {
        let len = obj.len()?;
        if len != n {
            return Err(PyValueError::new_err(format!(
                "list of clipmodes has wrong length ({len} instead of {n})"
            )));
        }
        return obj
            .try_iter()?
            .map(|item| clipmode_arg(Some(&item?)))
            .collect();
    }
    Ok(vec![clipmode_arg(obj)?; n])
}

/// `PyArray_CorrelatemodeConverter`
pub fn correlate_mode_arg(
    obj: Option<&Obj<'_>>,
    default: CorrelateMode,
) -> PyResult<CorrelateMode> {
    let Some(obj) = obj else { return Ok(default) };
    if obj.is_instance_of::<PyString>() {
        let message = "Use one of 'valid', 'same', or 'full' for convolve/correlate mode";
        return option(
            obj,
            "mode",
            "must be one of 'valid', 'same', or 'full'",
            |text| match text.as_bytes().first() {
                Some(b'v' | b'V') => exact(CorrelateMode::Valid, text == "valid", message),
                Some(b's' | b'S') => exact(CorrelateMode::Same, text == "same", message),
                Some(b'f' | b'F') => exact(CorrelateMode::Full, text == "full", message),
                _ => Err(None),
            },
        );
    }
    match c_int_arg(obj) {
        Ok(0) => Ok(CorrelateMode::Valid),
        Ok(1) => Ok(CorrelateMode::Same),
        Ok(2) => Ok(CorrelateMode::Full),
        Ok(_) => Err(PyValueError::new_err(
            "integer convolve/correlate mode must be 0, 1, or 2",
        )),
        Err(_) => Err(PyTypeError::new_err(
            "convolve/correlate mode not understood",
        )),
    }
}

/// `PyArray_ByteorderConverter`
pub fn byteorder_arg(obj: &Obj<'_>) -> PyResult<ByteOrderChange> {
    option(obj, "byteorder", "not recognized", |text| {
        Ok(match text.as_bytes().first() {
            Some(b'>' | b'b' | b'B') => ByteOrderChange::Big,
            Some(b'<' | b'l' | b'L') => ByteOrderChange::Little,
            Some(b'=' | b'n' | b'N') => ByteOrderChange::Native,
            Some(b'|' | b'i' | b'I') => ByteOrderChange::Ignore,
            Some(b's' | b'S') => ByteOrderChange::Swap,
            _ => return Err(None),
        })
    })
}

/// `PyArray_DeviceConverterOptional`: arrays only live in main memory.
pub fn check_device(obj: Option<&Obj<'_>>) -> PyResult<()> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(());
    };
    if let Ok(text) = obj.cast::<PyString>()
        && text.to_str().is_ok_and(|text| text == "cpu")
    {
        return Ok(());
    }
    let message = PyString::new(
        obj.py(),
        "Device not understood. Only \"cpu\" is allowed, but received: ",
    );
    // The text of the object may have lone surrogates in it.
    Err(PyValueError::new_err(message.add(obj.str()?)?.unbind()))
}

/// `PyArray_OutputConverter`: an optional `out=` array.
pub fn out_arg<'a, 'py>(obj: Option<&'a Obj<'py>>) -> PyResult<Option<&'a Arr<'py>>> {
    match obj {
        Some(obj) if !obj.is_none() => obj
            .cast::<PyArray>()
            .map(Some)
            .map_err(|_| PyTypeError::new_err("output must be an array")),
        _ => Ok(None),
    }
}

/// Drops arguments that were given as `np._NoValue` (`_not_NoValue`).
pub fn not_no_value<'a, 'py>(obj: Option<&'a Obj<'py>>) -> PyResult<Option<&'a Obj<'py>>> {
    match obj {
        Some(obj) if obj.is(imported!(obj.py(), "._globals", "_NoValue")?) => Ok(None),
        obj => Ok(obj),
    }
}

/// Memory borrowed from an object with the buffer interface.
pub struct Chunk<'py> {
    pub data: *mut u8,
    pub len: usize,
    pub writeable: bool,
    /// Keeps the memory alive.
    pub base: Obj<'py>,
    /// See [`Hold`].
    pub hold: Hold<'py>,
}

/// What tells the owner of a buffer that arrays use its memory: a memoryview. Objects such as a
/// `bytearray` do not move their memory as long as there is one.
///
/// NumPy often only has a reference to the owner, and reads released memory after the `bytearray`
/// was resized for example.
pub struct Hold<'py>(Option<Obj<'py>>);

impl<'py> Hold<'py> {
    /// Nothing if the memory stays where it is in any case.
    ///
    /// Memory maps are not told either, since programs close them while there are still arrays that
    /// they do not use any more. Those with `multiprocessing.shared_memory` do so because its
    /// documentation says that they can.
    fn of(obj: &Obj<'py>) -> PyResult<Hold<'py>> {
        let py = obj.py();
        let stays =
            |obj: &Obj<'_>| obj.is_exact_instance_of::<PyBytes>() || check_exact(obj, &ARRAY_TYPE);
        if stays(obj) {
            return Ok(Hold(None));
        }
        let Ok(view) = memoryview(obj) else {
            // It has no buffer, or not of this kind. Whoever asks for one says so.
            return Ok(Hold(None));
        };
        let owner = view.getattr("obj")?;
        let is_map = || match imported_from!(py, "mmap", "mmap") {
            Ok(class) => owner.is_instance(class),
            // Not every platform has them.
            Err(_) => Ok(false),
        };
        Ok(Hold((!stays(&owner) && !is_map()?).then_some(view)))
    }

    /// Holds the memory for as long as an array lives. Views of the array refer to it, since its
    /// base is not an array.
    pub fn while_alive(self, array: &Arr<'py>) {
        if let Some(view) = self.0 {
            keep(array, view.unbind());
        }
    }
}

/// `memoryview(obj)`
fn memoryview<'py>(obj: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyMemoryView_FromObject(obj.as_ptr())) }
}

/// Borrows the memory of an object, writeable if it allows that.
pub fn borrow<'py>(obj: &Obj<'py>, flags: std::ffi::c_int, base: Obj<'py>) -> PyResult<Chunk<'py>> {
    let hold = Hold::of(obj)?;
    let (view, writeable) = View::writeable_or_not(hold.0.as_ref().unwrap_or(obj), flags)?;
    Ok(Chunk {
        data: view.buf.cast(),
        len: view.len as usize,
        writeable,
        base,
        hold,
    })
}

/// `PyArray_BufferConverter`
pub fn buffer_arg<'py>(obj: Option<&Obj<'py>>) -> PyResult<Option<Chunk<'py>>> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(None);
    };
    let mut chunk = borrow(
        obj,
        ffi::PyBUF_ANY_CONTIGUOUS | ffi::PyBUF_SIMPLE,
        obj.clone(),
    )?;
    if chunk.data.is_null() {
        // An empty buffer without an address is like none.
        return Ok(None);
    }
    // Refer to the exporter itself rather than to a memoryview of it.
    // SAFETY: a live object.
    if unsafe { ffi::PyMemoryView_Check(obj.as_ptr()) } != 0 {
        let exporter = obj.getattr("obj")?;
        if !exporter.is_none() {
            chunk.base = exporter;
        }
    }
    Ok(Some(chunk))
}

/// Whether an object wants to know when a buffer of it is no longer used.
fn wants_release(obj: &Obj<'_>) -> bool {
    // SAFETY: a live object with a valid type.
    unsafe {
        let procs = (*obj.get_type_ptr()).tp_as_buffer;
        !procs.is_null() && (*procs).bf_releasebuffer.is_some()
    }
}

/// The memory of an object for `np.frombuffer`. Exporters that want to know when
/// it is no longer used are held through a memoryview.
pub fn memory_of<'py>(obj: &Obj<'py>) -> PyResult<Chunk<'py>> {
    let base = if wants_release(obj) {
        memoryview(obj)?
    } else {
        obj.clone()
    };
    borrow(&base, ffi::PyBUF_SIMPLE, base.clone())
}

/// `VisibleDeprecationWarning`
pub fn visible_deprecation(py: Python<'_>, message: &str) -> PyResult<()> {
    warn_with(
        imported!(py, ".exceptions", "VisibleDeprecationWarning")?,
        message,
        1,
    )
}

/// The error of `PyArg_ParseTuple` for an argument that has to be of some class.
/// The name of the function is empty if its format does not have it.
pub fn wrong_argument(func: &str, position: usize, class: &str, found: &Obj<'_>) -> PyErr {
    let found = if found.is_none() {
        "None".to_string()
    } else {
        type_name_of(found)
    };
    let func = if func.is_empty() {
        String::new()
    } else {
        format!("{func}() ")
    };
    PyTypeError::new_err(format!(
        "{func}argument {position} must be {class}, not {found}"
    ))
}

/// The text of an argument with the format `s` of `PyArg_ParseTuple`.
pub fn text_arg<'a>(obj: &'a Obj<'_>, func: &str, position: usize) -> PyResult<&'a str> {
    match obj.cast::<PyString>() {
        Ok(text) => match text.to_str()? {
            text if text.contains('\0') => Err(PyValueError::new_err("embedded null character")),
            text => Ok(text),
        },
        Err(_) => Err(wrong_argument(func, position, "str", obj)),
    }
}

/// An argument with the format `s#` of `PyArg_ParseTuple`.
pub enum TextOrBuffer<'a> {
    Text(&'a str),
    Buffer(View),
}

impl TextOrBuffer<'_> {
    pub fn bytes(&self) -> &[u8] {
        match self {
            TextOrBuffer::Text(text) => text.as_bytes(),
            TextOrBuffer::Buffer(view) => view.bytes(),
        }
    }
}

/// The text or the memory of an argument with the format `s#` of `PyArg_ParseTuple`.
pub fn text_or_buffer<'a>(
    obj: &'a Obj<'_>,
    func: &str,
    position: usize,
) -> PyResult<TextOrBuffer<'a>> {
    if let Ok(text) = obj.cast::<PyString>() {
        return Ok(TextOrBuffer::Text(text.to_str()?));
    }
    if wants_release(obj) {
        let class = "read-only bytes-like object";
        return Err(wrong_argument(func, position, class, obj));
    }
    View::of(obj, ffi::PyBUF_SIMPLE).map(TextOrBuffer::Buffer)
}

/// A string that may also be given as UTF-8 encoded bytes.
pub fn text_or_bytes<'py>(obj: &Obj<'py>) -> PyResult<Bound<'py, PyString>> {
    if let Ok(text) = obj.cast::<PyString>() {
        return Ok(text.clone());
    }
    if !obj.is_instance_of::<PyBytes>() {
        // From `PyUnicode_AsUTF8AndSize`.
        return Err(PyTypeError::new_err(
            "bad argument type for built-in operation",
        ));
    }
    // SAFETY: returns a new string or fails.
    unsafe {
        let text =
            ffi::PyUnicode_FromEncodedObject(obj.as_ptr(), std::ptr::null(), std::ptr::null());
        Ok(Bound::from_owned_ptr_or_err(obj.py(), text)?.cast_into_unchecked())
    }
}
