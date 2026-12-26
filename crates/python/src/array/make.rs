//! Making array objects (`PyArray_NewFromDescr_int` and `PyArray_NewLikeArray` in `ctors.c`,
//! `array_new` in `arrayobject.c`, `array__reconstruct` in `multiarraymodule.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyType};
use rustynumpy_core::args::{
    Dims, Order, Strides, c_strides, checked_nbytes, f_strides, with_subarray,
};
use rustynumpy_core::array::overlap::offset_bounds;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::storage::Storage;

use super::{Array, NDARRAY, buffer, set_base, this};
use crate::coerce::{self, converters};
use crate::runtime::args::{long_long, optional, typed, with};
use crate::runtime::{Object, OrRaise, types};
use crate::{dtype, parse_tuple, scalars};

/// A new `numpy.ndarray` for a result: without base, and the owner of its data if nothing else uses
/// that.
#[inline]
pub fn new(py: Python<'_>, handle: NdArray) -> PyResult<Object<'_>> {
    types::new_instance(py, None, Array::from_handle(owned(handle)))
}

/// Memory that nothing else refers to belongs to the array, whatever the core crate made of it.
#[inline(always)]
fn owned(mut handle: NdArray) -> NdArray {
    if !handle.flags().contains(ArrayFlags::OWNDATA)
        && handle.storage().is_unique()
        && handle.storage().is_exclusive()
    {
        handle.set_flag(ArrayFlags::OWNDATA, true);
    }
    handle
}

/// A new array of the type `class` (`PyArray_NewFromDescr_int`).
///
/// `base` is the object the memory belongs to, for views. `like` is what `__array_finalize__` of a
/// subclass gets to see: the array the new one was made from.
#[inline]
pub fn create<'py>(
    py: Python<'py>,
    class: &Bound<'py, PyType>,
    mut handle: NdArray,
    like: Option<&Object<'py>>,
    base: Option<Object<'py>>,
) -> PyResult<Object<'py>> {
    let made = match base {
        Some(base) => {
            handle.set_flag(ArrayFlags::OWNDATA, false);
            handle.set_flag(ArrayFlags::WRITEBACKIFCOPY, false);
            let made =
                types::new_instance(py, class_or_default(class), Array::from_handle(handle))?;
            set_base(&made, base)?;
            made
        }
        None => {
            types::new_instance(py, class_or_default(class), Array::from_handle(owned(handle)))?
        }
    };
    if let Some(like) = like
        && this(&made).base.get() != like.as_ptr()
        && let Some(like) = types::data::<Array>(like)
    {
        share_dtype_object(this(&made), like, py)?;
    }
    finalize(class, &made, like)?;
    Ok(made)
}

/// Copies, and views of views, have the dtype object of the original. Plain dtypes have only one
/// object anyway, and a view of its base asks that.
#[inline]
fn share_dtype_object(made: &Array, like: &Array, py: Python<'_>) -> PyResult<()> {
    let shared = {
        let (own, other) = (made.borrow(), like.borrow());
        let dtype = own.dtype();
        dtype.is_copy_of(other.dtype())
            && !(dtype.num() < TypeNum::User && dtype.is_copy_of(&DType::builtin(dtype.num())))
    };
    if shared {
        made.set_dtype_object(&like.dtype_object(py)?);
    }
    Ok(())
}

fn class_or_default<'a, 'py>(class: &'a Bound<'py, PyType>) -> Option<&'a Bound<'py, PyType>> {
    if class.as_type_ptr() == NDARRAY.as_ptr() { None } else { Some(class) }
}

/// A view of `array` with the layout and dtype of `handle`: of the same type and with `array` as base.
#[inline]
pub fn view_of<'py>(array: &Object<'py>, handle: NdArray) -> PyResult<Object<'py>> {
    create(array.py(), &array.get_type(), handle, Some(array), Some(array.clone()))
}

/// Call `__array_finalize__` for an instance of a subclass, unless it is inherited from `ndarray`.
fn finalize<'py>(
    class: &Bound<'py, PyType>,
    array: &Object<'py>,
    like: Option<&Object<'py>>,
) -> PyResult<()> {
    if class.as_type_ptr() == NDARRAY.as_ptr() {
        return Ok(());
    }
    let py = array.py();
    let name = pyo3::intern!(py, "__array_finalize__");
    static INHERITED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let inherited =
        INHERITED.get_or_try_init(py, || NDARRAY.get(py)?.getattr(name).map(Bound::unbind))?;
    let function = class.getattr(name)?;
    if function.is(inherited) {
        return Ok(());
    }
    if let Ok(capsule) = function.cast_exact::<PyCapsule>() {
        type Finalize = unsafe extern "C" fn(*mut ffi::PyObject, *mut ffi::PyObject) -> i32;
        let pointer = capsule.pointer_checked(None)?;
        // SAFETY: a capsule under this name holds a `PyArray_FinalizeFunc`.
        let failed = unsafe {
            let finalize: Finalize = std::mem::transmute(pointer.as_ptr());
            finalize(array.as_ptr(), like.map_or(std::ptr::null_mut(), |l| l.as_ptr())) < 0
        };
        return if failed { Err(PyErr::fetch(py)) } else { Ok(()) };
    }
    match like {
        Some(like) => function.call1((array, like))?,
        None => function.call1((array, py.None()))?,
    };
    Ok(())
}

/// Remember the object that was given as `dtype=` for the array made with it, so that
/// `result.dtype is dtype`.
pub fn keep_dtype_object(array: &Object<'_>, given: &Object<'_>) {
    let array = this(array);
    if dtype::of(given).is_some_and(|d| array.borrow().dtype().is_same(d)) {
        array.set_dtype_object(given);
    }
}

/// An uninitialised array with the layout of `prototype`; object arrays are full of `None`
/// (`PyArray_NewLikeArray`). With `subok` it has the type of the prototype too.
pub fn new_like<'py>(
    prototype: &Object<'py>,
    order: Order,
    dtype: Option<&DType>,
    subok: bool,
) -> PyResult<Object<'py>> {
    let py = prototype.py();
    let handle = this(prototype).handle();
    let opts = create::LikeOpts { order, dtype: dtype.cloned(), ..Default::default() };
    let made = create::empty_like_with(&handle, &opts).or_raise()?;
    coerce::memory::fill_with_none(&made);
    match subok {
        true => create(py, &prototype.get_type(), made, Some(prototype), None),
        false => new(py, made),
    }
}

/// Arrays without dimensions as scalars, and everything else as it is (`PyArray_Return`).
#[inline]
pub fn scalar_or_array<'py>(result: Object<'py>) -> PyResult<Object<'py>> {
    match types::data::<Array>(&result) {
        Some(array) if array.borrow().ndim() == 0 => scalars::from_array0d(&result),
        _ => Ok(result),
    }
}

/// The lengths of a new array.
pub fn lengths(shape: &[isize]) -> PyResult<Dims> {
    shape
        .iter()
        .map(|&n| usize::try_from(n))
        .collect::<Result<Dims, _>>()
        .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))
}

/// `ndarray(shape, dtype=float, buffer=None, offset=0, strides=None, order=None)`
pub(super) fn tp_new<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O&|O&O&LO&O&:ndarray",
        [c"shape", c"dtype", c"buffer", c"offset", c"strides", c"order"],
        shape: with(converters::shape),
        dtype: with(|o| Ok((o.clone().unbind(), dtype::from_object(o)?))),
        buffer: with(|o| buffer::Chunk::of(o)),
        offset: long_long(0),
        strides: with(converters::optional_shape),
        order: with(converters::order),
    );
    let py = class.py();
    let mut shape = shape.unwrap_or_default();
    let (given, dtype) = match dtype {
        Some((given, dtype)) => (Some(given), dtype),
        None => (None, DType::F64),
    };
    let buffer = buffer.flatten();
    let strides = strides.flatten();
    let fortran = order.flatten() == Some(Order::F);
    let itemsize = dtype.itemsize();
    let offset = offset as isize;

    if let Some(strides) = &strides {
        if strides.len() != shape.len() {
            return Err(PyValueError::new_err(
                "strides, if given, must be the same length as shape",
            ));
        }
        let (length, offset) = buffer.as_ref().map_or((0, 0), |b| (b.len, offset));
        if !strides_fit(itemsize, length, offset, &shape, strides) {
            return Err(PyValueError::new_err(
                "strides is incompatible with shape of requested array and size of buffer",
            ));
        }
    }

    let made = match buffer {
        None => {
            let shape = lengths(&shape)?;
            let order = if fortran { Order::F } else { Order::C };
            let handle = NdArray::zeros_order(&shape, &dtype, order);
            let mut handle = handle.or_raise()?;
            coerce::memory::fill_with_none(&handle);
            if let Some(strides) = strides {
                let strides = all_strides(&dtype, strides.iter().copied().collect());
                let layout = handle.view_layout(0, handle.shape().into(), strides).or_raise()?;
                handle.set_layout(&layout);
            }
            create(py, class, handle, None, None)?
        }
        Some(buffer) => {
            if dtype.num() == TypeNum::VString {
                return Err(PyTypeError::new_err(format!(
                    "cannot create a {} array from a buffer",
                    dtype.legacy_str()
                )));
            }
            let too_small = || PyTypeError::new_err("buffer is too small for requested array");
            if shape.len() == 1 && shape[0] == -1 {
                let rest = (buffer.len as isize).wrapping_sub(offset);
                shape[0] = rest.checked_div(itemsize as isize).unwrap_or(-1);
            } else if strides.is_none() {
                let size = shape.iter().fold(itemsize as isize, |n, &m| n.wrapping_mul(m));
                if (buffer.len as isize) < offset.wrapping_add(size) {
                    return Err(too_small());
                }
            }
            let shape = lengths(&shape)?;
            let strides = match strides {
                Some(strides) => strides.iter().copied().collect(),
                None if fortran => f_strides(&shape, itemsize),
                None => c_strides(&shape, itemsize),
            };
            checked_nbytes(&shape, itemsize).or_raise()?;
            let (low, high) = offset_bounds(itemsize, &shape, &strides);
            let offset = if low == high {
                // Nothing is read, so NumPy does not mind an offset outside of the buffer.
                offset.clamp(0, buffer.len as isize)
            } else if offset.checked_add(low).is_none_or(|n| n < 0)
                || offset.checked_add(high).is_none_or(|n| n > buffer.len as isize)
            {
                // NumPy lets `offset` lead to anywhere before the buffer.
                return Err(too_small());
            } else {
                offset
            };
            let base = buffer.base.bind(py).clone();
            let handle = foreign(buffer, offset, &dtype, shape, strides)?;
            create(py, class, handle, None, Some(base))?
        }
    };
    if let Some(given) = given {
        keep_dtype_object(&made, given.bind(py));
    }
    Ok(made)
}

/// The strides together with those of the axes that a subarray dtype adds.
fn all_strides(dtype: &DType, mut strides: Strides) -> Strides {
    let (base, shape) = dtype.array_parts();
    strides.extend_from_slice(&c_strides(&shape, base.itemsize()));
    strides
}

/// The memory of another object as an array. The caller has checked that the elements lie inside.
pub(crate) fn foreign(
    buffer: buffer::Chunk,
    offset: isize,
    dtype: &DType,
    shape: Dims,
    strides: Strides,
) -> PyResult<NdArray> {
    let strides = all_strides(dtype, strides);
    let (base, inner) = dtype.array_parts();
    let shape = with_subarray(&shape, &inner).or_raise()?;
    let dtype = base.clone();
    let writeable = buffer.writeable;
    // SAFETY: the owner keeps the memory for as long as it lives. Only files in memory can be closed
    // before, which the user must not do while the array is used.
    let storage = unsafe {
        Storage::foreign(buffer.pointer, buffer.len, writeable, Box::new(buffer.owner))
            .with_references(&dtype)
    };
    let data = storage.as_ptr().wrapping_offset(offset);
    // SAFETY: the caller has checked the layout. Whether the bytes are references is up to the user,
    // as in NumPy.
    Ok(unsafe { NdArray::from_raw_parts(storage, data, dtype, shape, strides, writeable) })
}

/// Do all elements lie inside of `length` bytes, seen from the first element at `offset`? No length
/// means just as many as the elements need (`PyArray_CheckStrides`).
pub(super) fn strides_fit(
    itemsize: usize,
    length: usize,
    offset: isize,
    shape: &[isize],
    strides: &[isize],
) -> bool {
    let wide = |n: isize| n as i128;
    let length = match length {
        0 => shape.iter().fold(itemsize as i128, |n, &m| n.saturating_mul(wide(m))),
        n => n as i128,
    };
    let (mut low, mut high) = (0i128, itemsize as i128);
    for (&n, &stride) in shape.iter().zip(strides) {
        if n == 0 {
            (low, high) = (0, 0);
            break;
        }
        let reach = wide(stride).saturating_mul(wide(n) - 1);
        if reach > 0 {
            high = high.saturating_add(reach);
        } else {
            low = low.saturating_add(reach);
        }
    }
    high <= length - wide(offset) && low >= -wide(offset)
}

/// `_reconstruct(subtype, shape, dtype)`: an array that `__setstate__` fills later.
pub fn reconstruct<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, c"O!O&O&:_reconstruct",
        class: typed(&py.get_type::<PyType>()),
        shape: with(converters::shape),
        dtype: with(dtype::from_object),
    );
    let class = match class {
        Some(class) => class.cast_into::<PyType>()?,
        None => NDARRAY.get(py)?,
    };
    if !class.is_subclass(NDARRAY.get(py)?.as_any())? {
        return Err(PyTypeError::new_err(
            "_reconstruct: First argument must be a sub-type of ndarray",
        ));
    }
    let shape = lengths(&shape.unwrap_or_default())?;
    let handle = create::empty(&shape, dtype.unwrap_or(DType::F64)).or_raise()?;
    create(py, &class, handle, None, None)
}

/// `set_typeDict(dict)`: the names that `np.dtype` knows besides its own ones.
pub fn set_type_dict<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:set_typeDict", dict: optional());
    if let Some(dict) = dict {
        *TYPE_DICT.lock().unwrap_or_else(|e| e.into_inner()) = Some(dict.unbind());
    }
    Ok(slf.py().None().into_bound(slf.py()))
}

static TYPE_DICT: std::sync::Mutex<Option<Py<PyAny>>> = std::sync::Mutex::new(None);

/// The dictionary given to [`set_type_dict`].
pub fn type_dict(py: Python<'_>) -> Option<Object<'_>> {
    TYPE_DICT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|d| d.bind(py).clone())
}
