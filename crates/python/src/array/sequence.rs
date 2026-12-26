//! `a[index]`, iteration and the rest of the sequence protocol (the slots in
//! `_core/src/multiarray/mapping.c` and `sequence.c`, `array_iter` in `arrayobject.c`).

use std::ffi::c_void;

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyTuple};
use rustynumpy_core::args::Order;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::index::{Index, Indices};
use smallvec::SmallVec;

use super::convert::wrap;
use super::shape::new_copy;
use super::{
    Array, NDARRAY, create, extract, is_array, is_exact, new, require_writeable, this, view_of,
};
use crate::coerce;
use crate::index::{self, Kind};
use crate::runtime::{Object, OrRaise, Slot, call, imports, slot, types};
use crate::scalars;

pub(super) static SLOTS: &[Slot] = &[
    slot::sq_length(length),
    item_slot(item),
    slot::sq_ass_item(assign_item),
    slot::sq_contains(contains),
    slot::sq_concat(|_, _| {
        Err(PyTypeError::new_err(
            "Concatenation operation is not implemented for NumPy arrays, use np.concatenate() \
             instead. Please do not rely on this error; it may not be given on all Python \
             implementations.",
        ))
    }),
    slot::mp_length(length),
    subscript_slot(subscript),
    slot::mp_ass_subscript(assign_subscript),
];

fn length(slf: &Object<'_>) -> PyResult<isize> {
    match this(slf).borrow().shape().first() {
        Some(&n) => Ok(n as isize),
        None => Err(PyTypeError::new_err("len() of unsized object")),
    }
}

/// `iter(a)`: the entries `a[0]`, `a[1]`, ... until there is an `IndexError`.
pub(super) fn iter<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    if this(slf).borrow().ndim() == 0 {
        return Err(PyTypeError::new_err("iteration over a 0-d array"));
    }
    // SAFETY: a valid object; the call returns a new reference or an exception.
    unsafe { Bound::from_owned_ptr_or_err(slf.py(), ffi::PySeqIter_New(slf.as_ptr())) }
}

/// `el in a`, which is `(a == el).any()`
fn contains(slf: &Object<'_>, element: &Object<'_>) -> PyResult<bool> {
    let equal = slf.rich_compare(element, pyo3::basic::CompareOp::Eq)?;
    let equal = match is_array(&equal) {
        true => equal,
        false => coerce::from_any(&equal, None)?,
    };
    imports::ANY.get(slf.py())?.call1((equal,))?.is_truthy()
}

// ---------------------------------------------------------------------------------------------
// one index

/// The address of `a[i]` for an array with one axis.
fn address(handle: &NdArray, i: isize) -> PyResult<*mut u8> {
    let length = handle.shape()[0];
    match wrap(i, length) {
        Some(i) => Ok(handle.data_ptr().wrapping_offset(i as isize * handle.strides()[0])),
        None => Err(PyIndexError::new_err(format!(
            "index {i} is out of bounds for axis 0 with size {length}"
        ))),
    }
}

/// `a[i]` for an array with axes.
fn entry<'py>(slf: &Object<'py>, ndim: usize, i: isize) -> PyResult<Object<'py>> {
    match ndim {
        // SAFETY: the address of an element.
        1 => unsafe { scalars::element_at(slf, |handle| address(handle, i)) },
        _ => view_at(slf, Index::Int(i)),
    }
}

fn view_at<'py>(slf: &Object<'py>, index: Index) -> PyResult<Object<'py>> {
    let view = this(slf).borrow().basic_view(&[index]);
    view_of(slf, view.or_raise()?)
}

/// Python has added the length to negative indices. If the result is still negative, the message
/// should show what was given.
fn given(handle: &NdArray, i: isize) -> PyResult<isize> {
    match handle.shape().first() {
        None => Err(PyIndexError::new_err("too many indices for array")),
        Some(&length) if i < 0 => Ok(i - length as isize),
        Some(_) => Ok(i),
    }
}

fn item<'py>(slf: &Object<'py>, i: isize) -> PyResult<Object<'py>> {
    let (i, ndim) = {
        let handle = this(slf).borrow();
        (given(&handle, i)?, handle.ndim())
    };
    entry(slf, ndim, i)
}

/// The element of an array with one axis, if it is a number and nothing can go wrong. `call::ffi_call`
/// would take as long as all the rest, so that this must do without: it neither panics nor drops
/// references to Python objects.
#[inline(always)]
fn quick_element<'py>(slf: &Object<'py>, i: isize) -> Option<Object<'py>> {
    let handle = this(slf).try_borrow()?;
    let (&[length], &[stride]) = (handle.shape(), handle.strides()) else { return None };
    let dtype = handle.dtype();
    let i = wrap(i, length)?;
    if dtype.is_swapped() {
        return None;
    }
    let at = handle.data_ptr().wrapping_offset((i as isize).wrapping_mul(stride));
    // SAFETY: the address of an element.
    unsafe { scalars::number(slf.py(), dtype.num(), at)?.ok() }
}

/// `sq_item`, which iteration uses. `full` can do everything.
const fn item_slot<F>(_full: F) -> Slot
where
    F: for<'a, 'py> Fn(&'a Object<'py>, isize) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<F>(slf: *mut ffi::PyObject, i: isize) -> *mut ffi::PyObject
    where
        F: for<'a, 'py> Fn(&'a Object<'py>, isize) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes an array, from a thread that is attached.
        unsafe {
            // Python has added the length to negative indices already.
            if i >= 0
                && let Some(found) = quick_element(call::borrow(Python::assume_attached(), &slf), i)
            {
                return found.into_ptr();
            }
            call::index::<F>(slf, i)
        }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_sq_item, entry::<F> as *mut c_void) }
}

/// `mp_subscript`. `full` can do everything.
const fn subscript_slot<F>(_full: F) -> Slot
where
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<F>(
        slf: *mut ffi::PyObject,
        index: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject
    where
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: as above. The conversion of an `int` cannot fail otherwise.
        unsafe {
            if ffi::PyLong_CheckExact(index) != 0 {
                let mut overflow = 0;
                let i = ffi::PyLong_AsLongLongAndOverflow(index, &mut overflow);
                if overflow == 0
                    && let Ok(i) = isize::try_from(i)
                    && let Some(found) =
                        quick_element(call::borrow(Python::assume_attached(), &slf), i)
                {
                    return found.into_ptr();
                }
            }
            call::binary::<F>(slf, index)
        }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_mp_subscript, entry::<F> as *mut c_void) }
}

fn deletion() -> PyErr {
    PyValueError::new_err("cannot delete array elements")
}

fn assign_item(slf: &Object<'_>, i: isize, value: Option<&Object<'_>>) -> PyResult<()> {
    let value = value.ok_or_else(deletion)?;
    require_writeable(slf, "assignment destination")?;
    let handle = this(slf).handle();
    let i = given(&handle, i)?;
    assign_entry(&handle, i, value)
}

/// `a[i] = value` for an array with axes.
fn assign_entry(handle: &NdArray, i: isize, value: &Object<'_>) -> PyResult<()> {
    if handle.ndim() == 1 {
        let at = address(handle, i)?;
        // SAFETY: the address of an element of this array, which is writeable.
        return unsafe { coerce::store(value, handle, at) };
    }
    coerce::copy_object(&handle.basic_view(&[Index::Int(i)]).or_raise()?, value)
}

// ---------------------------------------------------------------------------------------------
// any index

/// The index if it is an `int` or a NumPy integer that can be used as such.
#[inline]
pub(super) fn integer(handle: &NdArray, index: &Object<'_>) -> Option<isize> {
    if handle.ndim() == 0 {
        return None;
    }
    if !index.is_exact_instance_of::<PyInt>() {
        return scalars::exact_index(index);
    }
    let mut overflow = 0;
    // SAFETY: an `int`; numbers that do not fit are reported by `overflow`.
    let value = unsafe { ffi::PyLong_AsLongLongAndOverflow(index.as_ptr(), &mut overflow) };
    if overflow == 0 { isize::try_from(value).ok() } else { None }
}

/// The address of the element for a tuple with an `int` for each axis.
fn element(handle: &NdArray, index: &Object<'_>) -> PyResult<Option<*mut u8>> {
    if !index.is_exact_instance_of::<PyTuple>() {
        return Ok(None);
    }
    let Ok(index) = index.cast::<PyTuple>() else { return Ok(None) };
    if index.len() != handle.ndim() {
        return Ok(None);
    }
    let mut integers = SmallVec::<[isize; 8]>::new();
    for i in index.as_slice() {
        match integer(handle, i) {
            Some(i) => integers.push(i),
            None => return Ok(None),
        }
    }
    handle.element_ptr(&integers).or_raise().map(Some)
}

/// `a[index]` (`array_subscript`)
pub(super) fn subscript<'py>(slf: &Object<'py>, index: &Object<'py>) -> PyResult<Object<'py>> {
    let array = this(slf);
    // The most frequent indices, without a handle of their own. The borrow ends here: the code below
    // can call `__array_finalize__`.
    let (ndim, i) = {
        let handle = array.borrow();
        (handle.ndim(), integer(&handle, index))
    };
    if let Some(i) = i {
        return entry(slf, ndim, i);
    }
    if ndim != 0
        && let Ok(slice) = index.cast::<PySlice>()
    {
        return view_at(slf, Index::Slice(index::bounds(slice)?));
    }
    let handle = array.handle();
    // SAFETY: only the address is used.
    if index.as_ptr() == unsafe { ffi::Py_Ellipsis() } {
        return view_of(slf, handle);
    }
    if let Some(at) = element(&handle, index)? {
        // SAFETY: the address of an element.
        return unsafe { scalars::from_ptr(handle.dtype(), at, slf) };
    }
    if handle.dtype().has_fields()
        && let Some(view) = index::field_view(&handle, index)?
    {
        return view_of(slf, view);
    }
    let mut parts = Indices::new();
    let kind = index::parse(&handle, index, &mut parts)?;
    if kind != Kind::Fancy {
        let result = handle.basic_view(&parts).or_raise()?;
        return match kind {
            // Not `from_ptr`: `__index__` can have resized the array.
            Kind::Element => scalars::from_element(result, slf),
            Kind::ScalarArrays => new_copy(&view_of(slf, result)?, Order::K),
            _ => view_of(slf, result),
        };
    }
    let (result, base) = handle.index_with_base(&parts).or_raise()?;
    let py = slf.py();
    let wrap = |result| match base {
        None => new(py, result),
        Some(base) => {
            let base = types::new_instance(py, None, Array::from_handle(base))?;
            create(py, &NDARRAY.get(py)?, result, None, Some(base))
        }
    };
    match is_exact(slf) {
        true => wrap(result),
        false => {
            let elements = wrap(result.clone())?;
            create(py, &slf.get_type(), result, Some(slf), Some(elements))
        }
    }
}

/// `a[index] = value` (`array_assign_subscript`)
pub(super) fn assign_subscript(
    slf: &Object<'_>,
    index: &Object<'_>,
    value: Option<&Object<'_>>,
) -> PyResult<()> {
    let value = value.ok_or_else(deletion)?;
    require_writeable(slf, "assignment destination")?;
    let handle = this(slf).handle();
    if let Some(i) = integer(&handle, index)
        && (handle.ndim() == 1 || is_exact(slf))
    {
        return assign_entry(&handle, i, value);
    }
    if let Some(at) = element(&handle, index)? {
        // SAFETY: the address of an element of this array, which is writeable.
        return unsafe { coerce::store(value, &handle, at) };
    }
    if handle.dtype().has_fields()
        && let Some(view) = index::field_view(&handle, index)?
    {
        return coerce::copy_object(&view, value);
    }
    let mut parts = Indices::new();
    let kind = index::parse(&handle, index, &mut parts)?;
    match kind {
        Kind::Element => {
            let element = handle.basic_view(&parts).or_raise()?;
            // SAFETY: the address of an element of this array, which is writeable.
            unsafe { coerce::store(value, &handle, element.data_ptr()) }
        }
        Kind::Whole if slf.is(value) => Ok(()),
        Kind::Whole => coerce::copy_object(&handle, value),
        Kind::View if !is_exact(slf) => {
            // Subclasses find the part to assign to in their own way.
            let part = slf.get_item(index)?;
            if !is_array(&part) {
                return Err(PyRuntimeError::new_err("Getitem not returning array"));
            }
            require_writeable(&part, "assignment destination")?;
            coerce::copy_object(&this(&part).handle(), value)
        }
        Kind::View | Kind::ScalarArrays => {
            coerce::copy_object(&handle.basic_view(&parts).or_raise()?, value)
        }
        Kind::Fancy => {
            // An index that cannot be right is reported before the value is looked at.
            index::check_integers(&handle, &parts)?;
            // SAFETY: a valid object.
            let is_sequence = unsafe { ffi::PySequence_Check(value.as_ptr()) } != 0;
            let space = || handle.space_for_values(&parts).or_raise();
            let source = if let Some(array) = extract(value) {
                array
            } else if handle.dtype().is_refcounted()
                && is_sequence
                && let Some(space) = space()?
            {
                coerce::copy_object(&space, value)?;
                space
            } else {
                coerce::to_array(value, Some(handle.dtype()))?
            };
            handle.set_i(parts, &source).or_raise()
        }
    }
}
