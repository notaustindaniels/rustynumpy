//! Dtype and shape of nested sequences (`PyArray_DiscoverDTypeAndShape` and its helpers in
//! `_core/src/multiarray/array_coercion.c`).
//!
//! All arrays and sequences that are met on the way are remembered in a [`Cache`], in the order in
//! which `super::pack` needs them again. So `__array__` and the like are called once.

use std::ptr;

use pyo3::exceptions::{PyKeyError, PyMemoryError, PyRecursionError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyInt, PyString, PyTuple};
use rustynumpy_core::args::{Dims, MAXDIMS, Order, fmt_tuple};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast;
use rustynumpy_core::dtype::{DType, DTypeClass, TypeArg, TypeNum, cast_dtype_to_class};
use rustynumpy_core::object::ObjectRef;

use super::scalar::{class_of, dtype_of};
use super::{Request, array_like};
use crate::array;
use crate::runtime::{Object, OrRaise, objects};

/// An array or a sequence that a part of the object was converted to.
pub struct Cached<'py> {
    /// The part itself.
    pub converted: Object<'py>,
    /// An array, or a `list` or `tuple` with the items.
    pub value: Object<'py>,
    pub is_sequence: bool,
    /// In how many sequences the part lies.
    pub depth: usize,
}

pub type Cache<'py> = Vec<Cached<'py>>;

/// What an object looks like as an array.
pub struct Found<'py> {
    /// `None` for sequences without elements, if no dtype was asked for.
    pub dtype: Option<DType>,
    pub shape: Dims,
    /// Empty for scalars. Starts with an array only if the whole object is one.
    pub cache: Cache<'py>,
    /// `__array__(copy=True)` made the array.
    pub copied: bool,
}

/// Look at an object, which may be anything (`PyArray_DiscoverDTypeAndShape`).
///
/// The result has at most `max_dims` dimensions, unless the object is a single array. `copy` is for
/// `__array__`.
pub fn discover<'py>(
    object: &Object<'py>,
    max_dims: usize,
    request: &Request<'py>,
    copy: Option<bool>,
) -> PyResult<Found<'py>> {
    let (class, dtype) = match &request.arg {
        None => (None, None),
        Some(TypeArg::Class(class)) => (Some(*class), None),
        Some(TypeArg::Instance(dtype)) => (Some(dtype.class()), Some(dtype)),
    };
    let mut state = State {
        request,
        class,
        dtype: dtype.cloned(),
        dtype_was_set: dtype.is_some(),
        shape: [0; MAXDIMS],
        cache: Cache::new(),
        is_ragged: false,
        leaf_was_reached: false,
        // The old character dtype `'c'` takes strings apart.
        splits_strings: dtype.is_some_and(|d| d.num() == TypeNum::String && d.char() == 'c'),
        keeps_tuples: dtype.is_some_and(|d| {
            d.num() == TypeNum::Void && (d.has_fields() || d.subarray_parts().is_some())
        }),
        copied: false,
        plain_type: ptr::null_mut(),
        plain_int: false,
    };
    let ndim = state.visit(object, 0, max_dims, copy)?;
    let State { mut dtype, mut cache, .. } = state;
    let shape = Dims::from_slice(&state.shape[..ndim]);
    if state.is_ragged {
        if class != Some(TypeNum::Object.into()) {
            return Err(ragged_error(&shape, max_dims));
        }
        // It can be too deep, but not deeper than the array.
        cache.retain(|part| part.depth <= ndim);
    }
    if dtype.is_none() {
        dtype = class.map(default_dtype);
    }
    Ok(Found { dtype, shape, cache, copied: state.copied })
}

#[cold]
fn ragged_error(shape: &[usize], max_dims: usize) -> PyErr {
    PyValueError::new_err(if shape.len() == max_dims {
        // Not ragged, only too deep, as `[1, [2, 3]]` for one dimension.
        format!(
            "setting an array element with a sequence. The requested array would exceed the \
             maximum number of dimension of {max_dims}."
        )
    } else {
        format!(
            "setting an array element with a sequence. The requested array has an inhomogeneous \
             shape after {} dimensions. The detected shape was {} + inhomogeneous part.",
            shape.len(),
            fmt_tuple(shape)
        )
    })
}

/// The dtype of an array without elements when only the class is known (the slot `default_descr`).
pub fn default_dtype(class: DTypeClass) -> DType {
    match class.type_num() {
        Some(TypeNum::String) => DType::bytes(1),
        Some(TypeNum::Unicode) => DType::str_(1),
        Some(TypeNum::Void) => DType::void(8),
        _ => class.default_dtype(),
    }
}

struct State<'a, 'py> {
    request: &'a Request<'py>,
    /// The class that was asked for.
    class: Option<DTypeClass>,
    /// What was found so far, or the dtype that was asked for.
    dtype: Option<DType>,
    dtype_was_set: bool,
    shape: [usize; MAXDIMS],
    cache: Cache<'py>,
    is_ragged: bool,
    /// The number of dimensions is known: a scalar or array was found.
    leaf_was_reached: bool,
    splits_strings: bool,
    keeps_tuples: bool,
    copied: bool,
    /// Another object of this type next to the last one changes nothing.
    plain_type: *mut ffi::PyTypeObject,
    /// The same for an `int` that fits into `int64`.
    plain_int: bool,
}

impl<'py> State<'_, 'py> {
    /// Fit `new` below `depth` into the shape. Returns false if it does not fit, and the number of
    /// dimensions shrinks to what does (`update_shape`).
    fn update_shape(
        &mut self,
        depth: usize,
        max_dims: &mut usize,
        new: &[usize],
        is_sequence: bool,
    ) -> bool {
        let mut fits = true;
        let mut count = new.len();
        let known = self.leaf_was_reached;
        if depth + count > *max_dims {
            fits = false;
            count = max_dims.saturating_sub(depth);
        } else if !is_sequence && *max_dims != depth + count {
            // Sequences leave the limit alone, because what is in them comes later.
            *max_dims = depth + count;
            fits = !known;
        }
        for (i, &length) in new[..count].iter().enumerate() {
            let own = &mut self.shape[depth + i];
            if !known {
                *own = length;
            } else if *own != length {
                fits = false;
                *max_dims = if is_sequence { depth } else { *max_dims - (count - i) };
                break;
            }
        }
        if !is_sequence {
            self.leaf_was_reached = true;
        }
        fits
    }

    /// Take another dtype into account (`handle_promotion`).
    fn promote(&mut self, new: DType) -> PyResult<()> {
        let Some(old) = &self.dtype else {
            self.dtype = Some(new);
            return Ok(());
        };
        let same = old.is_same(&new) && old.ext().is_none() && !old.is_swapped();
        if same && old.num() != TypeNum::Void {
            return Ok(());
        }
        self.dtype = Some(match rustynumpy_core::dtype::promote_types(&new, old) {
            Ok(dtype) => dtype,
            Err(error) if self.class.is_some() => return Err(error).or_raise(),
            // The shape is still of interest.
            Err(_) => DType::builtin(TypeNum::Object),
        });
        Ok(())
    }

    /// An element of the array (`handle_scalar`).
    fn scalar(
        &mut self,
        object: &Object<'py>,
        depth: usize,
        max_dims: &mut usize,
        class: Option<DTypeClass>,
    ) -> PyResult<()> {
        if !self.update_shape(depth, max_dims, &[], false) {
            self.is_ragged = true;
            return Ok(());
        }
        if self.dtype_was_set {
            return Ok(());
        }
        let dtype = match class.or(self.class) {
            None => DType::builtin(TypeNum::Object),
            Some(class) => dtype_of(object, class)?,
        };
        let dtype = match self.class {
            Some(fixed) => cast_dtype_to_class(&dtype, fixed).or_raise()?,
            None => dtype,
        };
        self.promote(dtype)
    }

    /// Returns the number of dimensions, which only shrinks (`..._Recursive`).
    fn visit(
        &mut self,
        object: &Object<'py>,
        depth: usize,
        mut max_dims: usize,
        copy: Option<bool>,
    ) -> PyResult<usize> {
        if depth < max_dims && self.is_plain_sequence(object) {
            return self.sequence(object, depth, max_dims, copy);
        }
        let splits = self.splits_strings
            && match (object.cast::<PyBytes>(), object.cast::<PyString>()) {
                (Ok(bytes), _) => bytes.as_bytes().len() != 1,
                (_, Ok(text)) => text.len()? != 1,
                _ => false,
            };
        if !splits {
            if let Some(class) = class_of(object, self.class, true)? {
                self.scalar(object, depth, &mut max_dims, Some(class))?;
                self.remember_plain(object, class);
                return Ok(max_dims);
            }
            if let Some(ndim) = self.array(object, depth, max_dims, copy)? {
                return Ok(ndim);
            }
            let is_sequence = is_sequence(object)?;
            let is_element = self.keeps_tuples && object.is_instance_of::<PyTuple>();
            if depth == max_dims || !is_sequence || is_element {
                self.scalar(object, depth, &mut max_dims, None)?;
                self.is_ragged |= is_sequence && !is_element;
                return Ok(max_dims);
            }
        }
        self.sequence(object, depth, max_dims, copy)
    }

    /// Is it a list or tuple that no dtype takes for an element?
    #[inline]
    fn is_plain_sequence(&self, object: &Object<'py>) -> bool {
        let ty = object.get_type_ptr();
        (ty == &raw mut ffi::PyList_Type || ty == &raw mut ffi::PyTuple_Type && !self.keeps_tuples)
            && !matches!(self.class, Some(DTypeClass::User(_)))
    }

    /// See if others of the same type next to the object can be skipped.
    fn remember_plain(&mut self, object: &Object<'py>, class: DTypeClass) {
        if self.splits_strings {
            return;
        }
        if class == DTypeClass::PyInt && !self.dtype_was_set {
            // SAFETY: exactly an `int`, because only its type stands for this class.
            self.plain_int = unsafe { fits_int64(object.as_ptr()) };
        } else if self.dtype_was_set
            || !(class.is_parametric()
                || matches!(class, DTypeClass::User(user) if !user.get().is_legacy())
                // The dtype of an instance of a class derived from `int` depends on its value.
                || object.is_instance_of::<PyInt>() && !object.is_instance_of::<PyBool>())
        {
            self.plain_type = object.get_type_ptr();
        }
    }

    /// Arrays and objects that can be converted to one.
    fn array(
        &mut self,
        object: &Object<'py>,
        depth: usize,
        mut max_dims: usize,
        copy: Option<bool>,
    ) -> PyResult<Option<usize>> {
        let found = if array::is_array(object) {
            object.clone()
        } else {
            let request = if self.dtype_was_set { Some(self.request) } else { None };
            match array_like::convert(object, request, copy)? {
                Some(found) => {
                    self.copied |= found.copied;
                    found.array
                }
                None => return Ok(None),
            }
        };
        let handle = array::this(&found).handle();
        self.cache.push(Cached {
            converted: object.clone(),
            value: found,
            is_sequence: false,
            depth,
        });
        let shape = handle.shape();
        if depth == 0 {
            // A single array can have more dimensions than what it is assigned to.
            self.shape[..shape.len()].copy_from_slice(shape);
            max_dims = shape.len();
        } else if !self.update_shape(depth, &mut max_dims, shape, false) {
            self.is_ragged = true;
            return Ok(Some(max_dims));
        }
        if !self.dtype_was_set
            && let Some(dtype) = dtype_of_array(object.py(), &handle, self.class)?
        {
            self.promote(dtype)?;
        }
        Ok(Some(max_dims))
    }

    fn sequence(
        &mut self,
        object: &Object<'py>,
        depth: usize,
        mut max_dims: usize,
        copy: Option<bool>,
    ) -> PyResult<usize> {
        let py = object.py();
        let message = c"Could not convert object to sequence";
        // SAFETY: a valid object; the call returns a new reference or fails.
        let items = unsafe {
            let items = ffi::PySequence_Fast(object.as_ptr(), message.as_ptr());
            Bound::from_owned_ptr_or_err(py, items)
        };
        let items = match items {
            Ok(items) => items,
            Err(error) if error.is_instance_of::<PyKeyError>(py) => {
                // It looks like a dictionary.
                self.scalar(object, depth, &mut max_dims, None)?;
                return Ok(max_dims);
            }
            Err(error) => return Err(error),
        };
        let size = Items::new(&items).len();
        self.cache.push(Cached {
            converted: object.clone(),
            value: items.clone(),
            is_sequence: true,
            depth,
        });
        if !self.update_shape(depth, &mut max_dims, &[size], true) {
            self.is_ragged = true;
            return Ok(max_dims);
        }
        if size == 0 {
            // There is nothing below it.
            self.leaf_was_reached = true;
            return Ok(depth + 1);
        }
        py.check_signals()?;
        // The result is a copy anyway.
        let copy = if copy == Some(true) { None } else { copy };
        let items = Items::new(&items);
        self.forget_plain();
        for i in 0..size {
            // Python code that ran for an item before can have changed the list.
            let item = items.get_raw(i).ok_or_else(changed_length)?;
            // SAFETY: the list holds the item, and nothing runs until `is_plain` is through.
            if unsafe { self.is_plain(item) } {
                continue;
            }
            // SAFETY: as above.
            let item = unsafe { Bound::from_borrowed_ptr(py, item) };
            max_dims = self.visit(&item, depth + 1, max_dims, copy)?;
        }
        self.forget_plain();
        Ok(max_dims)
    }

    fn forget_plain(&mut self) {
        self.plain_type = ptr::null_mut();
        self.plain_int = false;
    }

    /// # Safety
    /// `item` must be a valid object.
    #[inline(always)]
    unsafe fn is_plain(&self, item: *mut ffi::PyObject) -> bool {
        // SAFETY: the caller promises a valid object, and the type is checked before `fits_int64`.
        unsafe {
            let ty = ffi::Py_TYPE(item);
            ty == self.plain_type
                || (self.plain_int && ty == &raw mut ffi::PyLong_Type && fits_int64(item))
        }
    }
}

/// # Safety
/// `int` must be an instance of `int`.
#[inline(always)]
unsafe fn fits_int64(int: *mut ffi::PyObject) -> bool {
    let mut overflow = 0;
    // SAFETY: this cannot raise an error for an `int`.
    unsafe { ffi::PyLong_AsLongLongAndOverflow(int, &mut overflow) };
    overflow == 0
}

pub(super) fn changed_length() -> PyErr {
    PyRuntimeError::new_err(
        "Inconsistent object during array creation? Content of sequences changed (length \
         inconsistent).",
    )
}

/// Is it a sequence that knows its length?
fn is_sequence(object: &Object<'_>) -> PyResult<bool> {
    let py = object.py();
    // SAFETY: a valid object.
    let length = unsafe {
        if ffi::PySequence_Check(object.as_ptr()) == 0 {
            return Ok(false);
        }
        ffi::PySequence_Size(object.as_ptr())
    };
    if length >= 0 {
        return Ok(true);
    }
    match PyErr::take(py) {
        // To go on after these could end in a crash.
        Some(error)
            if error.is_instance_of::<PyRecursionError>(py)
                || error.is_instance_of::<PyMemoryError>(py) =>
        {
            Err(error)
        }
        _ => Ok(false),
    }
}

/// The items of a `list` or `tuple`. The list can change whenever Python code runs, so each access
/// looks at its length.
#[derive(Clone, Copy)]
pub(super) struct Items {
    object: *mut ffi::PyObject,
    is_list: bool,
}

impl Items {
    /// `object` is a result of `PySequence_Fast`, which has to stay alive longer than the items.
    #[inline]
    pub fn new(object: &Object<'_>) -> Items {
        // SAFETY: a valid object.
        let is_list = unsafe { ffi::PyList_Check(object.as_ptr()) } != 0;
        debug_assert!(is_list || object.is_instance_of::<PyTuple>());
        Items { object: object.as_ptr(), is_list }
    }

    #[inline(always)]
    pub fn len(self) -> usize {
        // SAFETY: the type was checked.
        let length = unsafe {
            if self.is_list {
                ffi::PyList_GET_SIZE(self.object)
            } else {
                ffi::PyTuple_GET_SIZE(self.object)
            }
        };
        length as usize
    }

    /// The item without a reference of its own.
    #[inline(always)]
    pub fn get_raw(self, i: usize) -> Option<*mut ffi::PyObject> {
        if i >= self.len() {
            return None;
        }
        // SAFETY: the type and the index were checked.
        Some(unsafe {
            if self.is_list {
                ffi::PyList_GET_ITEM(self.object, i as isize)
            } else {
                ffi::PyTuple_GET_ITEM(self.object, i as isize)
            }
        })
    }
}

/// The dtype of the class that holds all elements of an array; `None` for object arrays without
/// elements (`find_descriptor_from_array`).
fn dtype_of_array(
    py: Python<'_>,
    array: &NdArray,
    class: Option<DTypeClass>,
) -> PyResult<Option<DType>> {
    let Some(class) = class else {
        return Ok(Some(array.dtype().clone()));
    };
    if !class.is_parametric() || array.dtype().num() != TypeNum::Object {
        return cast::adapt_dtype(array, class).or_raise().map(Some);
    }
    let request = Request::default();
    let mut state = State {
        request: &request,
        class: Some(class),
        dtype: None,
        dtype_was_set: false,
        shape: [0; MAXDIMS],
        cache: Cache::new(),
        is_ragged: false,
        leaf_was_reached: false,
        splits_strings: false,
        keeps_tuples: false,
        copied: false,
        plain_type: ptr::null_mut(),
        plain_int: false,
    };
    // A copy, because converting an element can change the array.
    let elements = array.copy_order(Order::C).or_raise()?;
    for i in 0..elements.size() {
        let at = elements.data_ptr().wrapping_add(i * elements.itemsize());
        // SAFETY: an element of a contiguous array of objects.
        let element = objects::from_element(py, unsafe { ObjectRef::load(at) });
        let own = class_of(&element, Some(class), true)?;
        state.scalar(&element, 0, &mut 0, own)?;
    }
    Ok(state.dtype)
}

/// The dtype that an array is cast to if only its class is known. Looks at the elements if the array
/// holds objects or, for dates, strings (`PyArray_AdaptDescriptorToArray`).
pub fn adapt(py: Python<'_>, array: &NdArray, class: DTypeClass) -> PyResult<DType> {
    Ok(dtype_of_array(py, array, Some(class))?.unwrap_or_else(|| default_dtype(class)))
}
