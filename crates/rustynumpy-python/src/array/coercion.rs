//! Turning nested Python objects into arrays (`array_coercion.c`).
//!
//! Creating an array takes two passes. [`discover`] finds the shape and dtype
//! and remembers every sequence and array it saw, because an iterator or
//! `__array__` can only be asked once. [`assign_from_cache`] then fills the new
//! array from what was remembered.

use super::storage::Checked;
use super::{ctors, element};
use crate::casting::cast_descr_to_class;
use crate::datetime::convert::{self as time, TimeKind};
use crate::descr::user::{Hooks, is_python_scalar};
use crate::index::mapping;
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::{CopyMode, FastSequence, is_sequence, text_len, vec_for};
use crate::support::{foreign, type_name_of};
use pyo3::exceptions::*;
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::dims::{MAXDIMS, check_flat_ndim};
use rustynumpy_core::dtype::{self, DTypeClass, promote_types};
use rustynumpy_core::object::ObjPtr;
use rustynumpy_core::{refs, transfer};
use std::collections::VecDeque;

/// The class for exact Python types, and for the exact types of array scalars.
/// `Some(None)` stands for types that are known not to be scalars.
#[inline]
pub fn class_of_type(ty: *mut ffi::PyTypeObject) -> Option<Option<DTypeClass>> {
    if ty == &raw mut ffi::PyFloat_Type {
        return Some(Some(DTypeClass::PyFloat));
    }
    if ty == &raw mut ffi::PyLong_Type {
        return Some(Some(DTypeClass::PyInt));
    }
    if ty == &raw mut ffi::PyList_Type
        || ty == &raw mut ffi::PyTuple_Type
        || ty == super::ARRAY_TYPE.as_ptr()
    {
        return Some(None);
    }
    if ty == &raw mut ffi::PyBool_Type {
        return Some(Some(DTypeClass::Num(TypeNum::Bool)));
    }
    if ty == &raw mut ffi::PyUnicode_Type {
        return Some(Some(DTypeClass::Num(TypeNum::Unicode)));
    }
    if ty == &raw mut ffi::PyBytes_Type {
        return Some(Some(DTypeClass::Num(TypeNum::String)));
    }
    if ty == &raw mut ffi::PyComplex_Type {
        return Some(Some(DTypeClass::PyComplex));
    }
    scalar::exact_typenum(ty).map(|num| Some(DTypeClass::Num(num)))
}

/// Whether objects of exactly this type can be stored by the class without the
/// detour over the dtype the type would normally get.
fn is_known_scalar_type(class: DTypeClass, obj: &Obj<'_>) -> bool {
    let ty = obj.get_type_ptr();
    if let DTypeClass::Num(TypeNum::User(own)) = class {
        return crate::capi::modern::known(own, ty).unwrap_or_else(|| (Hooks::of(own).knows)(ty));
    }
    if is_python_scalar(ty) {
        return true;
    }
    let DTypeClass::Num(num) = class else {
        return false;
    };
    match num {
        num if num.is_signed() => scalar::is_scalar(obj),
        TypeNum::Datetime | TypeNum::Timedelta => {
            obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyString>()
        }
        TypeNum::String | TypeNum::Unicode => scalar::typenum_of(obj) == Some(TypeNum::Datetime),
        TypeNum::VString => matches!(
            scalar::exact_typenum(ty),
            Some(num) if num.is_number() || num.is_bool() || num.is_datetime() || num == TypeNum::Unicode
        ),
        _ => false,
    }
}

/// Finds which dtype class an object belongs to, or `None` if it does not look
/// like a scalar (`discover_dtype_from_pyobject`). Subclasses of Python's own
/// scalar types only count while `discovering` a dtype.
#[inline]
fn discover_class(
    obj: &Obj<'_>,
    discovering: bool,
    fixed: Option<DTypeClass>,
) -> PyResult<Option<DTypeClass>> {
    // SAFETY: a live object.
    let ty = unsafe { ffi::Py_TYPE(obj.as_ptr()) };
    if let Some(class) = fixed {
        let exact = match class {
            DTypeClass::Num(num) => ty == scalar::type_for(num),
            _ => false,
        };
        if exact || is_known_scalar_type(class, obj) {
            return Ok(fixed);
        }
    }
    if let Some(class) = class_of_type(ty) {
        return Ok(class);
    }
    if scalar::is_scalar(obj) {
        return Ok(Some(DTypeClass::Num(scalar::api::dtype_num(obj)?)));
    }
    if !discovering {
        return Ok(None);
    }
    let num = if obj.is_instance_of::<PyBytes>() {
        TypeNum::Byte
    } else if obj.is_instance_of::<PyString>() {
        TypeNum::Unicode
    } else if obj.is_instance_of::<PyFloat>() {
        TypeNum::Double
    } else if obj.is_instance_of::<PyComplex>() {
        TypeNum::CDouble
    } else if obj.is_instance_of::<PyInt>() {
        int_typenum(obj)?
    } else {
        return Ok(None);
    };
    Ok(Some(DTypeClass::Num(num)))
}

/// The default type for a Python integer: the first of `int64`, `uint64` and
/// `object` that holds it.
#[inline]
fn int_typenum(obj: &Obj<'_>) -> PyResult<TypeNum> {
    let mut overflow = 0;
    // SAFETY: plain C API calls on a live object.
    unsafe {
        let value = ffi::PyLong_AsLongLongAndOverflow(obj.as_ptr(), &mut overflow);
        if overflow == 0 {
            if value == -1
                && let Some(err) = PyErr::take(obj.py())
            {
                return Err(err);
            }
            return Ok(TypeNum::integer(size_of::<isize>(), true).expect("exists"));
        }
        if overflow > 0 {
            let value = ffi::PyLong_AsUnsignedLongLong(obj.as_ptr());
            if value != u64::MAX || PyErr::take(obj.py()).is_none() {
                return Ok(TypeNum::ULongLong);
            }
        }
    }
    Ok(TypeNum::Object)
}

/// The dtype instance of `class` that holds an object without loss
/// (`discover_descr_from_pyobject`).
pub fn discover_descr(class: DTypeClass, obj: &Obj<'_>) -> PyResult<DType> {
    let num = match class {
        DTypeClass::PyInt => return Ok(DType::builtin(int_typenum(obj)?)),
        DTypeClass::PyFloat => return Ok(DType::builtin(TypeNum::Double)),
        DTypeClass::PyComplex => return Ok(DType::builtin(TypeNum::CDouble)),
        DTypeClass::Num(num) => num,
    };
    if let TypeNum::User(own) = num
        && let Some(result) = crate::capi::modern::discover(own, obj)
    {
        return result;
    }
    match num {
        TypeNum::String | TypeNum::Unicode => {
            let unit = if num == TypeNum::Unicode { 4 } else { 1 };
            let length = match text_len(obj) {
                Some(length) => length,
                None => text_len(obj.str()?.as_any()).expect("a str"),
            };
            if length > i32::MAX as usize / unit {
                return Err(PyTypeError::new_err(
                    "string too large to store inside array.",
                ));
            }
            Ok(DType::builtin(num).with_itemsize(length * unit))
        }
        TypeNum::Void => {
            if scalar::typenum_of(obj) == Some(TypeNum::Void) {
                return Ok(scalar::api::descr_of(obj)?.dtype().clone());
            }
            let Ok(bytes) = obj.cast::<PyBytes>() else {
                return Err(PyTypeError::new_err(format!(
                    "A bytes-like object is required, not '{}'",
                    type_name_of(obj)
                )));
            };
            let length = bytes.as_bytes().len();
            if length > i32::MAX as usize {
                return Err(PyTypeError::new_err(
                    "byte-like to large to store inside array.",
                ));
            }
            Ok(DType::void(length))
        }
        TypeNum::Datetime | TypeNum::Timedelta => {
            let kind = if num == TypeNum::Datetime {
                TimeKind::Datetime
            } else {
                TimeKind::Timedelta
            };
            let meta = time::discover_meta(obj, kind)?;
            Ok(DType::builtin(num).with_datetime_meta(meta))
        }
        TypeNum::VString => {
            // Fails for objects without a text form.
            element::string_data(obj, true)?;
            Ok(DType::builtin(num))
        }
        num => Ok(DType::builtin(num)),
    }
}

/// Stores any object into an element (`PyArray_Pack`). Scalars of other types
/// are cast with the rules of array casts, anything unknown is left to the
/// dtype.
///
/// # Safety
/// `item` must be writable and hold a valid or zeroed element.
pub unsafe fn pack(dtype: &DType, value: &Obj<'_>, item: *mut u8) -> PyResult<()> {
    let num = dtype.num();
    // SAFETY: guaranteed by the caller.
    unsafe {
        if num == TypeNum::Object {
            return element::setitem(dtype, value, item);
        }
        let own = DTypeClass::Num(num);
        let class = match discover_class(value, false, Some(own))? {
            None => {
                if let Ok(array) = value.cast_exact::<PyArray>()
                    && array.ndim() == 0
                {
                    if array.dtype().ptr_eq(dtype) && !dtype.has_refs() {
                        std::ptr::copy(array.data(), item, dtype.itemsize());
                        return Ok(());
                    }
                    let from = array.dtype().clone();
                    return transfer::cast_element(&from, array.data(), dtype, item).or_raise();
                }
                return element::setitem(dtype, value, item);
            }
            Some(class) if class == own => return element::setitem(dtype, value, item),
            Some(class) => class,
        };
        let from = discover_descr(class, value)?;
        // Aligned for every type.
        let mut buffer: SmallVec<[u128; 4]> = SmallVec::from_elem(0, from.itemsize().div_ceil(16));
        let data = buffer.as_mut_ptr().cast::<u8>();
        element::setitem(&from, value, data)?;
        let result = transfer::cast_element(&from, data, dtype, item).or_raise();
        if from.has_refs() {
            refs::clear_strided(&from, data, 0, 1);
        }
        result
    }
}

/// Something found while looking through the nested sequences.
struct Found<'py> {
    /// The object in the sequence it came from.
    converted: Obj<'py>,
    value: Value<'py>,
    depth: usize,
}

enum Value<'py> {
    Sequence(FastSequence<'py>),
    /// An array, or what an array-like was converted to.
    Array(Arr<'py>),
}

type Cache<'py> = VecDeque<Found<'py>>;

/// What [`discover`] found out about an object.
pub struct Discovery<'py> {
    pub shape: Dims,
    /// The requested dtype, or the one found. `None` if there were no elements
    /// to find it from.
    pub dtype: Option<DType>,
    /// Sequences and arrays in the order they were seen. Empty if the object is
    /// a scalar.
    cache: Cache<'py>,
    /// `__array__` was asked for a copy and made one.
    pub copied_by_array: bool,
}

impl<'py> Discovery<'py> {
    /// Whether the object itself is a scalar.
    pub fn is_scalar(&self) -> bool {
        self.cache.is_empty()
    }

    /// The array if the object is one, or was converted to one as a whole.
    pub fn single_array(&self) -> Option<&Arr<'py>> {
        match &self.cache.front()?.value {
            Value::Array(array) => Some(array),
            Value::Sequence(_) => None,
        }
    }
}

struct Discoverer<'py> {
    fixed: Option<DTypeClass>,
    descriptor_was_set: bool,
    dtype: Option<DType>,
    shape: [isize; MAXDIMS],
    cache: Cache<'py>,
    max_dims_was_reached: bool,
    ragged: bool,
    strings_as_sequences: bool,
    tuples_as_elements: bool,
    copied_by_array: bool,
}

/// Finds the shape and dtype of an array made from `obj`
/// (`PyArray_DiscoverDTypeAndShape`).
///
/// The dtype can be `requested`, or just its class `fixed`. `copy` is passed on
/// to `__array__` methods.
pub fn discover<'py>(
    obj: &Obj<'py>,
    max_dims: usize,
    fixed: Option<DTypeClass>,
    requested: Option<&DType>,
    copy: CopyMode,
) -> PyResult<Discovery<'py>> {
    discover_after(None, obj, max_dims, fixed, requested, copy)
}

/// The dtype of an array that could hold what all of these objects contain
/// (`PyArray_DTypeFromObject`, called for one after the other).
pub fn common_dtype(objects: &[&Obj<'_>]) -> PyResult<DType> {
    if let Some(dtype) = shared_dtype(objects) {
        return Ok(dtype);
    }
    let mut dtype = None;
    for obj in objects {
        dtype = discover_after(dtype, obj, MAXDIMS, None, None, CopyMode::Always)?.dtype;
    }
    Ok(dtype.map_or_else(
        || DType::builtin(TypeNum::Double),
        |dtype| dtype.to_native(),
    ))
}

/// The dtype of all these objects, if they are arrays of the same numbers in native byte order.
fn shared_dtype(objects: &[&Obj<'_>]) -> Option<DType> {
    let mut dtypes = objects
        .iter()
        .map(|obj| Some(obj.cast::<PyArray>().ok()?.dtype()));
    let first = dtypes.next()??;
    let is_shared = first.num().is_numeric()
        && first.is_native()
        && dtypes.all(|dtype| dtype.is_some_and(|dtype| dtype.ptr_eq(first)));
    is_shared.then(|| first.clone())
}

/// The dtype of an array that could hold what `obj` contains next to elements of dtype
/// `before` (`PyArray_DescrFromObject`).
pub fn dtype_after(before: &DType, obj: &Obj<'_>) -> PyResult<DType> {
    let before = Some(before.clone());
    let found = discover_after(before, obj, MAXDIMS, None, None, CopyMode::Always)?;
    Ok(found.dtype.expect("there was one before"))
}

/// [`discover`], where the elements must share an array with some of dtype `before`.
fn discover_after<'py>(
    before: Option<DType>,
    obj: &Obj<'py>,
    max_dims: usize,
    fixed: Option<DTypeClass>,
    requested: Option<&DType>,
    copy: CopyMode,
) -> PyResult<Discovery<'py>> {
    let mut state = Discoverer {
        fixed,
        descriptor_was_set: requested.is_some(),
        dtype: requested.cloned().or(before),
        shape: [0; MAXDIMS],
        cache: Default::default(),
        max_dims_was_reached: false,
        ragged: false,
        strings_as_sequences: false,
        tuples_as_elements: false,
        copied_by_array: false,
    };
    if let Some(dtype) = requested {
        state.strings_as_sequences = crate::descr::is_char(dtype);
        state.tuples_as_elements =
            dtype.num() == TypeNum::Void && (dtype.has_fields() || dtype.has_subarray());
    }
    let ndim = state.visit(obj, 0, max_dims, copy, requested)?;
    let shape = Dims::from_slice(&state.shape[..ndim]);
    if state.ragged {
        // Only object arrays that were asked for explicitly can hold sequences
        // as elements.
        if fixed != Some(DTypeClass::Num(TypeNum::Object)) {
            return Err(PyValueError::new_err(if ndim != max_dims {
                format!(
                    "setting an array element with a sequence. The requested array has an inhomogeneous shape \
                     after {ndim} dimensions. The detected shape was {} + inhomogeneous part.",
                    PyTuple::new(obj.py(), &shape[..])?.repr()?
                )
            } else {
                format!(
                    "setting an array element with a sequence. The requested array would exceed the maximum number \
                     of dimension of {max_dims}."
                )
            }));
        }
        // Whatever is nested deeper is an element now.
        state.cache.retain(|found| found.depth <= ndim);
    }
    if state.dtype.is_none()
        && let Some(class) = fixed
    {
        state.dtype = Some(class.default_dtype());
    }
    Ok(Discovery {
        shape,
        dtype: state.dtype,
        cache: state.cache,
        copied_by_array: state.copied_by_array,
    })
}

impl<'py> Discoverer<'py> {
    /// Takes the shape of something found at depth `ndim` into account. Returns
    /// whether it fits to what was found before (`update_shape`).
    fn update_shape(
        &mut self,
        ndim: usize,
        max_ndim: &mut usize,
        new: &[isize],
        sequence: bool,
    ) -> bool {
        let mut fits = true;
        let mut new_ndim = new.len();
        if ndim + new_ndim > *max_ndim {
            // Too deep: only the first dimensions count.
            fits = false;
            new_ndim = *max_ndim - ndim;
        } else if !sequence && *max_ndim != ndim + new_ndim {
            *max_ndim = ndim + new_ndim;
            if self.max_dims_was_reached {
                // Earlier elements were nested deeper than this one.
                fits = false;
            }
        }
        for (i, &len) in new[..new_ndim].iter().enumerate() {
            let old = &mut self.shape[ndim + i];
            if !self.max_dims_was_reached {
                *old = len;
            } else if len != *old {
                fits = false;
                if sequence {
                    *max_ndim = ndim;
                } else {
                    *max_ndim -= new_ndim - i;
                }
                break;
            }
        }
        if !sequence {
            self.max_dims_was_reached = true;
        }
        fits
    }

    /// Combines the dtype of another element with the ones before.
    #[inline]
    fn promote(&mut self, dtype: DType) -> PyResult<()> {
        let Some(old) = &self.dtype else {
            self.dtype = Some(dtype);
            return Ok(());
        };
        // Two equal dtypes can have another one in common: the native or packed form.
        if old.ptr_eq(&dtype) && dtype.is_native() && dtype.num() != TypeNum::Void {
            return Ok(());
        }
        self.dtype = Some(match promote_types(&dtype, old) {
            Ok(dtype) => dtype,
            Err(err) if self.fixed.is_some() => return Err(crate::support::to_pyerr(err)),
            Err(_) => DType::builtin(TypeNum::Object),
        });
        Ok(())
    }

    /// Handles an element (`handle_scalar`). Without a class, the fixed dtype
    /// decides what to do with it, and otherwise it becomes an object.
    fn scalar(
        &mut self,
        obj: &Obj<'_>,
        ndim: usize,
        mut max_dims: usize,
        class: Option<DTypeClass>,
    ) -> PyResult<usize> {
        if !self.update_shape(ndim, &mut max_dims, &[], false) {
            self.ragged = true;
            return Ok(max_dims);
        }
        if self.descriptor_was_set {
            return Ok(max_dims);
        }
        let found = self.scalar_descr(obj, class)?;
        self.promote(found)?;
        Ok(max_dims)
    }

    fn scalar_descr(&self, obj: &Obj<'_>, class: Option<DTypeClass>) -> PyResult<DType> {
        let Some(class) = class.or(self.fixed) else {
            return Ok(DType::builtin(TypeNum::Object));
        };
        let descr = discover_descr(class, obj)?;
        match self.fixed {
            None => Ok(descr),
            Some(fixed) => cast_descr_to_class(&descr, fixed),
        }
    }

    /// Looks at `obj`, which is `ndim` sequences deep. Returns the greatest
    /// number of dimensions the array can have.
    fn visit(
        &mut self,
        obj: &Obj<'py>,
        ndim: usize,
        mut max_dims: usize,
        copy: CopyMode,
        requested: Option<&DType>,
    ) -> PyResult<usize> {
        let py = obj.py();
        let is_text = self.strings_as_sequences && text_len(obj).is_some_and(|len| len != 1);
        if !is_text {
            if let Some(class) = discover_class(obj, true, self.fixed)? {
                return self.scalar(obj, ndim, max_dims, Some(class));
            }
            let array = match obj.cast::<PyArray>() {
                Ok(array) => Some(array.clone()),
                Err(_) => {
                    let descr = requested.map(|dtype| PyDescr::from_dtype(py, dtype));
                    ctors::from_array_like(
                        obj,
                        descr.as_ref(),
                        false,
                        copy,
                        &mut self.copied_by_array,
                    )?
                }
            };
            if let Some(array) = array {
                return self.array(obj, array, ndim, max_dims);
            }
            let mut is_sequence = is_sequence(obj);
            if is_sequence && let Err(err) = obj.len() {
                if err.is_instance_of::<PyRecursionError>(py)
                    || err.is_instance_of::<PyMemoryError>(py)
                {
                    return Err(err);
                }
                is_sequence = false;
            }
            if self.tuples_as_elements && obj.is_instance_of::<PyTuple>() {
                is_sequence = false;
            }
            if ndim == max_dims || !is_sequence {
                let max_dims = self.scalar(obj, ndim, max_dims, None)?;
                self.ragged |= is_sequence;
                return Ok(max_dims);
            }
        }
        let sequence = match FastSequence::new(obj, c"Could not convert object to sequence") {
            Ok(sequence) => sequence,
            // Mappings look like sequences until one asks for item 0.
            Err(err) if err.is_instance_of::<PyKeyError>(py) => {
                return self.scalar(obj, ndim, max_dims, None);
            }
            Err(err) => return Err(err),
        };
        self.cache.push_back(Found {
            converted: obj.clone(),
            value: Value::Sequence(sequence.clone()),
            depth: ndim,
        });
        let len = sequence.len();
        if !self.update_shape(ndim, &mut max_dims, &[len as isize], true) {
            self.ragged = true;
            return Ok(max_dims);
        }
        if len == 0 {
            // Nothing in here says how deep the nesting goes.
            self.max_dims_was_reached = true;
            return Ok(ndim + 1);
        }
        py.check_signals()?;
        // The elements get copied into the new array in any case.
        let copy = if copy == CopyMode::Always {
            CopyMode::IfNeeded
        } else {
            copy
        };
        for i in 0..len {
            // Shorter now if looking at an element changed the list.
            let Some(item) = sequence.get(i) else { break };
            max_dims = self.visit(&item, ndim + 1, max_dims, copy, requested)?;
        }
        Ok(max_dims)
    }

    fn array(
        &mut self,
        obj: &Obj<'py>,
        array: Arr<'py>,
        ndim: usize,
        mut max_dims: usize,
    ) -> PyResult<usize> {
        let shape = Dims::from_slice(array.dims());
        self.cache.push_back(Found {
            converted: obj.clone(),
            value: Value::Array(array.clone()),
            depth: ndim,
        });
        if ndim == 0 {
            // Is reported as too deep later if it is.
            self.shape[..shape.len()].copy_from_slice(&shape);
            max_dims = shape.len();
        } else if !self.update_shape(ndim, &mut max_dims, &shape, false) {
            self.ragged = true;
            return Ok(max_dims);
        }
        if self.descriptor_was_set {
            return Ok(max_dims);
        }
        if let Some(dtype) = descr_from_array(&array, self.fixed)? {
            self.promote(dtype)?;
        }
        Ok(max_dims)
    }
}

/// The dtype to use for the elements of an array that is converted to a class,
/// `None` if it has no elements to tell (`find_descriptor_from_array`).
fn descr_from_array(array: &Arr<'_>, class: Option<DTypeClass>) -> PyResult<Option<DType>> {
    let Some(class) = class else {
        return Ok(Some(array.dtype().clone()));
    };
    let num = array.dtype().num();
    let is_parametric = match class {
        DTypeClass::Num(TypeNum::User(own)) => own.class().is_parametric(),
        DTypeClass::Num(n) => n.is_flexible() || n.is_datetime() || n == TypeNum::VString,
        _ => false,
    };
    if is_parametric && num == TypeNum::Object {
        check_flat_ndim(array.ndim()).or_raise()?;
        // The objects know how long the strings must be, for example.
        let mut elements = Discoverer {
            fixed: Some(class),
            descriptor_was_set: false,
            dtype: None,
            shape: [0; MAXDIMS],
            cache: Default::default(),
            max_dims_was_reached: false,
            ragged: false,
            strings_as_sequences: false,
            tuples_as_elements: false,
            copied_by_array: false,
        };
        for item in object_elements(array)? {
            let item_class = discover_class(&item, true, Some(class))?;
            elements.scalar(&item, 0, 0, item_class)?;
        }
        return Ok(elements.dtype);
    }
    if class == DTypeClass::Num(TypeNum::Datetime)
        && matches!(num, TypeNum::String | TypeNum::Unicode)
    {
        let generic = DType::builtin(TypeNum::Datetime);
        // SAFETY: the elements of an array are valid.
        let dtype = unsafe {
            dtype::adapt_to_array(&array.raw(), &generic, &mut |_| {
                unreachable!("the elements are no objects")
            })
        };
        return dtype.or_raise().map(Some);
    }
    cast_descr_to_class(array.dtype(), class).map(Some)
}

/// The dtype that `arr.astype(dtype)` ends up with, where the dtype can be just
/// a class (`PyArray_AdaptDescriptorToArray`).
pub fn adapt_to_array(array: &Arr<'_>, class: DTypeClass) -> PyResult<DType> {
    Ok(descr_from_array(array, Some(class))?.unwrap_or_else(|| class.default_dtype()))
}

/// Finds the dtypes of objects for an iterator (see
/// [`IterOptions::discover_dtype`](rustynumpy_core::nditer::IterOptions::discover_dtype)).
pub fn discover_for_iterator(
    py: Python<'_>,
) -> impl Fn(ObjPtr, TypeNum) -> rustynumpy_core::Result<DType> {
    move |obj, num| {
        // SAFETY: a pointer from an array of objects. Null stands for `None`.
        let obj = unsafe { Bound::from_borrowed_ptr_or_opt(py, obj.cast()) };
        let obj = obj.unwrap_or_else(|| py.None().into_bound(py));
        discover_descr(DTypeClass::Num(num), &obj).map_err(foreign)
    }
}

/// Every element of an object array in C order.
fn object_elements<'py>(array: &Arr<'py>) -> PyResult<Vec<Obj<'py>>> {
    let py = array.py();
    let raw = array.raw();
    let mut items = vec_for(raw.size())?;
    let ops = [(raw.data, &raw.strides[..])];
    rustynumpy_core::raw::StridedLoop::new_c_order(&raw.shape, ops)
        .for_each(|[data], [stride], n| {
            for i in 0..n {
                // SAFETY: elements are owned references or null.
                items.push(unsafe {
                    let ptr = data
                        .offset(i as isize * stride)
                        .cast::<*mut ffi::PyObject>()
                        .read_unaligned();
                    Bound::from_borrowed_ptr_or_opt(py, ptr)
                        .unwrap_or_else(|| py.None().into_bound(py))
                });
            }
            Ok(())
        })
        .expect("does not fail");
    Ok(items)
}

/// Every element of an array in C order as a Python object.
pub fn elements<'py>(array: &Arr<'py>) -> PyResult<Vec<Obj<'py>>> {
    let raw = array.raw();
    let mut items = vec_for(raw.size())?;
    element::for_each(&raw, |item| {
        // SAFETY: the address of an element.
        items.push(unsafe { element::getitem(array.py(), &raw.dtype, item)? });
        Ok(())
    })?;
    Ok(items)
}

fn changed_during_creation(detail: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "Inconsistent object during array creation? Content of sequences changed ({detail})."
    ))
}

/// What a sequence is assigned to: an array or a row of one.
trait Rows: Sized {
    /// The length and the stride of the first axis.
    fn first_axis(&self) -> (usize, isize);
    fn first_element(&self) -> *mut u8;
    fn element_dtype(&self) -> &DType;
    fn whole(&self) -> RawArray;
    /// What the item `i` of a nested sequence is assigned to.
    fn row(&self, i: usize) -> PyResult<Self>;
}

/// The part of an array that begins at `data` and has the axes from `depth` on.
struct PlainRows<'a> {
    array: &'a RawArray,
    depth: usize,
    data: *mut u8,
}

impl Rows for PlainRows<'_> {
    fn first_axis(&self) -> (usize, isize) {
        let (shape, strides) = (&self.array.shape, &self.array.strides);
        (shape[self.depth] as usize, strides[self.depth])
    }

    fn first_element(&self) -> *mut u8 {
        self.data
    }

    fn element_dtype(&self) -> &DType {
        &self.array.dtype
    }

    fn whole(&self) -> RawArray {
        let RawArray {
            shape,
            strides,
            dtype,
            ..
        } = self.array;
        let (shape, strides) = (&shape[self.depth..], &strides[self.depth..]);
        RawArray::new(self.data, shape, strides, dtype.clone(), true)
    }

    fn row(&self, i: usize) -> PyResult<Self> {
        let (_, stride) = self.first_axis();
        Ok(PlainRows {
            array: self.array,
            depth: self.depth + 1,
            data: self.data.wrapping_offset(i as isize * stride),
        })
    }
}

/// A subclass makes the rows itself, and may give them another shape: those of a matrix have
/// two axes. Converting an element can change them, which has no effect here.
impl Rows for Checked<'_> {
    fn first_axis(&self) -> (usize, isize) {
        match (&self.layout.shape[..], &self.layout.strides[..]) {
            ([len, ..], [stride, ..]) => (*len as usize, *stride),
            _ => (1, 0),
        }
    }

    fn first_element(&self) -> *mut u8 {
        self.layout.data
    }

    fn element_dtype(&self) -> &DType {
        &self.layout.dtype
    }

    fn whole(&self) -> RawArray {
        self.layout.clone()
    }

    fn row(&self, i: usize) -> PyResult<Self> {
        mapping::row(&self.array, i as isize).map(Checked::new)
    }
}

/// Fills an array with what was found in nested sequences
/// (`PyArray_AssignFromCache`).
///
/// # Safety
/// `array` must be writable, with the shape that was found.
pub unsafe fn assign_from_cache(array: &RawArray, found: Discovery<'_>) -> PyResult<()> {
    let rows = PlainRows {
        array,
        depth: 0,
        data: array.data,
    };
    // SAFETY: guaranteed by the caller.
    unsafe { assign_all(&rows, array.ndim(), found.cache) }
}

/// [`assign_from_cache`] for an array of a subclass.
///
/// # Safety
/// See [`assign_from_cache`].
pub unsafe fn assign_from_cache_to(array: &Arr<'_>, found: Discovery<'_>) -> PyResult<()> {
    let rows = Checked::new(array.clone());
    // SAFETY: guaranteed by the caller.
    unsafe { assign_all(&rows, rows.layout.ndim(), found.cache) }
}

unsafe fn assign_all(rows: &impl Rows, ndim: usize, mut cache: Cache<'_>) -> PyResult<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { assign_level(rows, 0, ndim, &mut cache)? };
    if !cache.is_empty() {
        return Err(changed_during_creation("cache not consumed"));
    }
    Ok(())
}

/// Assigns the next sequence or array to an array with `ndim` axes, or to a row of it that has
/// lost the first `depth` of them.
unsafe fn assign_level(
    rows: &impl Rows,
    depth: usize,
    ndim: usize,
    cache: &mut Cache<'_>,
) -> PyResult<()> {
    let Some(found) = cache.pop_front().filter(|found| found.depth == depth) else {
        return Err(changed_during_creation("length inconsistent"));
    };
    let sequence = match found.value {
        Value::Array(src) => {
            // SAFETY: guaranteed by the caller.
            return unsafe {
                transfer::assign_array(&rows.whole(), &src.raw(), None, Casting::Unsafe)
            }
            .or_raise();
        }
        Value::Sequence(sequence) => sequence,
    };
    let (len, stride) = rows.first_axis();
    let is_last = depth + 1 == ndim;
    let mut i = 0;
    if is_last && cache.is_empty() && sequence.len() == len {
        // SAFETY: guaranteed by the caller.
        i = unsafe {
            fill_simple(
                rows.element_dtype(),
                &sequence,
                rows.first_element(),
                stride,
            )
        };
    }
    while i < len {
        let value = sequence.get(i).filter(|_| sequence.len() == len);
        let value = value.ok_or_else(|| changed_during_creation("length inconsistent"))?;
        // SAFETY: within the axis.
        unsafe {
            if is_last {
                let item = rows.first_element().offset(i as isize * stride);
                pack(rows.element_dtype(), &value, item)?;
                // Array-likes that count as elements were remembered, too. The depth tells
                // them from the next row, which can be the same object.
                let is_element = |next: &Found<'_>| next.depth == ndim && next.converted.is(&value);
                if cache.front().is_some_and(is_element) {
                    cache.pop_front();
                }
            } else {
                assign_level(&rows.row(i)?, depth + 1, ndim, cache)?;
            }
        }
        i += 1;
    }
    Ok(())
}

/// Stores the leading elements that need no thought: Python floats and small
/// integers in arrays of their default dtype. Returns how many there were.
unsafe fn fill_simple(
    dtype: &DType,
    sequence: &FastSequence<'_>,
    data: *mut u8,
    stride: isize,
) -> usize {
    let len = sequence.len();
    let default_int = TypeNum::integer(size_of::<i64>(), true).expect("exists");
    if dtype.ptr_eq(DType::builtin_ref(TypeNum::Double)) {
        for i in 0..len {
            // SAFETY: the item is within the list, which cannot change without
            // running Python code; the element is within the axis.
            unsafe {
                let item = sequence.item_ptr(i);
                if ffi::PyFloat_CheckExact(item) == 0 {
                    return i;
                }
                data.offset(i as isize * stride)
                    .cast::<f64>()
                    .write_unaligned(ffi::PyFloat_AS_DOUBLE(item));
            }
        }
        return len;
    }
    if dtype.ptr_eq(DType::builtin_ref(default_int)) {
        for i in 0..len {
            // SAFETY: as above.
            unsafe {
                let item = sequence.item_ptr(i);
                if ffi::PyLong_CheckExact(item) == 0 {
                    return i;
                }
                let mut overflow = 0;
                let value = ffi::PyLong_AsLongLongAndOverflow(item, &mut overflow);
                if overflow != 0 {
                    return i;
                }
                data.offset(i as isize * stride)
                    .cast::<i64>()
                    .write_unaligned(value);
            }
        }
        return len;
    }
    0
}

/// `_discover_array_parameters(obj, dtype=None)`: the dtype and shape of
/// `np.array(obj, dtype)`.
pub fn discover_array_parameters<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([obj], [dtype]) = args.parse_required("_discover_array_parameters", [""], ["|dtype"])?;
    let dtype = crate::descr::construct::DTypeArg::optional(dtype)?.for_object(obj)?;
    let requested = dtype.descr.as_ref().map(|descr| descr.dtype().clone());
    let found = discover(
        obj,
        MAXDIMS,
        dtype.class,
        requested.as_ref(),
        CopyMode::Never,
    )?;
    let descr = found.dtype.map(|dtype| PyDescr::from_dtype(py, &dtype));
    Ok((descr, PyTuple::new(py, &found.shape[..])?)
        .into_pyobject(py)?
        .into_any())
}
