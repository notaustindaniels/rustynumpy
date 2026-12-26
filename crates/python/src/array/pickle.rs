//! Pickling and deep copies (`array_reduce`, `array_setstate`, `array_deepcopy` in
//! `_core/src/multiarray/methods.c`).

use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString, PyTuple};
use rustynumpy_core::args::{Axis, Dims, Order, Strides};
use rustynumpy_core::array::{ArrayFlags, AstypeOpts, NdArray};
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::storage::Storage;

use super::convert::{bytes, flat_list, for_each_address, has_references};
use super::shape::new_copy;
use super::{buffer, clear, is_exact, keep_dtype_object, make, set_base, this, view_of};
use crate::coerce::{self, converters};
use crate::dtype;
use crate::parse_tuple;
use crate::runtime::args::{number, required, typed};
use crate::runtime::{Object, OrRaise, imports, objects};

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

// ---------------------------------------------------------------------------------------------
// deep copies

/// Places of the objects in an element. Those in subarrays are left out, as in NumPy.
fn object_offsets(dtype: &DType, at: usize, found: &mut Vec<usize>) {
    if let Some(fields) = dtype.fields() {
        fields.iter().for_each(|f| object_offsets(&f.dtype, at + f.offset, found));
    } else if dtype.num() == TypeNum::Object {
        found.push(at);
    }
}

/// `__deepcopy__(memo, /)`
pub(super) fn deepcopy<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:__deepcopy__", memo: required());
    let copy = new_copy(slf, Order::K)?;
    let handle = this(&copy).handle();
    let mut offsets = Vec::new();
    object_offsets(handle.dtype(), 0, &mut offsets);
    if offsets.is_empty() {
        return Ok(copy);
    }
    let py = slf.py();
    let function = py.import("copy")?.getattr("deepcopy")?;
    for_each_address(&handle, |_, at| {
        for &offset in &offsets {
            // SAFETY: an object in an element of an array that is ours alone.
            unsafe {
                let old = objects::load(py, &DType::OBJECT, at.add(offset))?;
                let new = function.call1((old, &memo))?;
                ObjectRef::store(objects::to_element(new), at.add(offset));
            }
        }
        Ok(())
    })?;
    Ok(copy)
}

// ---------------------------------------------------------------------------------------------
// pickles

/// `__reduce__()`: `_reconstruct` makes an empty array, and `__setstate__` gets the rest.
pub(super) fn reduce<'py>(slf: &Object<'py>, _args: &Object<'py>) -> PyResult<Object<'py>> {
    const VERSION: i32 = 1;
    let py = slf.py();
    let function = imports::RECONSTRUCT.get(py)?;
    let handle = this(slf).handle();
    let data = match has_references(handle.dtype()) {
        true => flat_list(slf, &handle)?.into_any(),
        false => bytes(py, &handle, Order::A)?.into_any(),
    };
    let state = (
        VERSION,
        slf.getattr(pyo3::intern!(py, "shape"))?,
        this(slf).dtype_object(py)?,
        handle.flags().fnc(),
        data,
    );
    let empty = (slf.get_type(), (0,), PyBytes::new(py, b"b"));
    Ok((function, empty, state).into_pyobject(py)?.into_any())
}

/// `__reduce_ex__(protocol, /)`: from protocol 5 on, the elements of plain arrays are a buffer that
/// `pickle` need not copy.
pub(super) fn reduce_ex<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"i", protocol: number(0i32));
    let handle = this(slf).handle();
    let plain = is_exact(slf) && !handle.dtype().has_object() && handle.itemsize() != 0;
    if protocol >= 5
        && plain
        && let Some(reduced) = reduce_to_buffer(slf, &handle)?
    {
        return Ok(reduced);
    }
    // Subclasses may have their own.
    slf.call_method0(pyo3::intern!(slf.py(), "__reduce__"))
}

/// `None` if the elements are not one block or the array has no buffer
/// (`array_reduce_ex_picklebuffer`).
fn reduce_to_buffer<'py>(slf: &Object<'py>, handle: &NdArray) -> PyResult<Option<Object<'py>>> {
    let py = slf.py();
    // The buffer must be in C order. `inverse` tells how to get the order of the axes back.
    let mut inverse = None;
    let (exported, order) = if handle.is_c_contiguous() {
        (slf.clone(), 'C')
    } else if handle.is_f_contiguous() {
        (view_of(slf, handle.t())?, 'F')
    } else {
        let mut axes: Vec<usize> = (0..handle.ndim()).collect();
        axes.sort_by_key(|&i| std::cmp::Reverse(handle.strides()[i].unsigned_abs()));
        let mut places = vec![0; axes.len()];
        axes.iter().enumerate().for_each(|(to, &from)| places[from] = to);
        inverse = Some(places);
        let axes = Axis::Many(axes.iter().map(|&i| i as isize).collect());
        let transposed = handle.transpose(axes).or_raise()?;
        if !transposed.is_c_contiguous() {
            return Ok(None);
        }
        (view_of(slf, transposed)?, 'K')
    };
    let Ok(buffer) = imports::PICKLE_BUFFER.get(py)?.call1((&exported,)) else {
        return Ok(None);
    };
    let function = imports::FROMBUFFER.get(py)?;
    let shape = match order {
        'K' => PyTuple::new(py, this(&exported).borrow().shape())?,
        _ => PyTuple::new(py, handle.shape())?,
    };
    let dtype = this(slf).dtype_object(py)?;
    let args = match inverse {
        Some(inverse) => {
            (buffer, dtype, shape, order, PyTuple::new(py, inverse)?).into_pyobject(py)?
        }
        None => (buffer, dtype, shape, order).into_pyobject(py)?,
    };
    Ok(Some((function, args).into_pyobject(py)?.into_any()))
}

/// `__setstate__(state, /)`
pub(super) fn setstate<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let tuple = py.get_type::<PyTuple>();
    let dtype_class = dtype::DTYPE.get(py)?;
    type State<'py> = (i32, Object<'py>, Object<'py>, i32, Object<'py>);
    let current = || -> PyResult<State<'py>> {
        parse_tuple!(args, c"(iO!O!iO):__setstate__",
            version: number(1i32), shape: typed(&tuple), dtype: typed(&dtype_class),
            fortran: number(0i32), data: required());
        Ok((version, given(shape)?, given(dtype)?, fortran, data.clone()))
    };
    // Before there was a version number.
    let old = |_| -> PyResult<State<'py>> {
        parse_tuple!(args, c"(O!O!iO):__setstate__",
            shape: typed(&tuple), dtype: typed(&dtype_class),
            fortran: number(0i32), data: required());
        Ok((0, given(shape)?, given(dtype)?, fortran, data.clone()))
    };
    let (version, shape, dtype_object, fortran, data) = current().or_else(old)?;
    if !matches!(version, 0 | 1) {
        return Err(PyValueError::new_err(format!(
            "can't handle version {version} of numpy.ndarray pickle"
        )));
    }
    let Some(dtype) = dtype::of(&dtype_object).cloned() else {
        unreachable!("the parser checks the type")
    };
    let shape = converters::shape(&shape)?;
    let mut nbytes = Some(dtype.itemsize() as isize);
    for &n in &shape {
        if n < 0 {
            return Err(PyTypeError::new_err("impossible dimension while unpickling array"));
        }
        nbytes = nbytes.and_then(|nbytes| nbytes.checked_mul(n));
    }
    let nbytes = nbytes.ok_or_else(|| PyMemoryError::new_err(()))? as usize;
    let shape = make::lengths(&shape)?;
    let order = if fortran != 0 { Order::F } else { Order::C };

    let mut base = None;
    let handle = match has_references(&dtype) {
        true => from_list(&data, &shape, &dtype, order)?,
        false => from_bytes(&data, &shape, &dtype, order, nbytes, &mut base)?,
    };
    clear(slf)?;
    let array = this(slf);
    buffer::retire(array, array.handle());
    array.replace(handle);
    keep_dtype_object(slf, &dtype_object);
    if let Some(base) = base {
        set_base(slf, base)?;
    }
    none(py)
}

/// An argument that the parser has filled.
fn given<'py>(argument: Option<Object<'py>>) -> PyResult<Object<'py>> {
    argument.ok_or_else(|| PyTypeError::new_err("incomplete state"))
}

fn from_list(data: &Object<'_>, shape: &Dims, dtype: &DType, order: Order) -> PyResult<NdArray> {
    let Ok(list) = data.cast::<PyList>() else {
        return Err(PyTypeError::new_err("object pickle not returning list"));
    };
    let handle = create::empty_order(shape, dtype, order).or_raise()?;
    if list.len() < handle.size() {
        return Err(PyValueError::new_err("list size does not match array size"));
    }
    for_each_address(&handle, |i, at| {
        // SAFETY: the address of an element of a new array.
        unsafe { coerce::store(&list.get_item(i)?, &handle, at) }
    })?;
    Ok(handle)
}

/// Small arrays get their own memory; `base` is set if the array uses that of the pickle.
fn from_bytes<'py>(
    data: &Object<'py>,
    shape: &Dims,
    dtype: &DType,
    order: Order,
    nbytes: usize,
    base: &mut Option<Object<'py>>,
) -> PyResult<NdArray> {
    let data = match data.cast::<PyString>() {
        // Pickles of Python 2.
        Ok(text) => text.call_method1("encode", ("latin1",)).map_err(|_| {
            PyValueError::new_err(
                "Failed to encode latin1 string when unpickling a Numpy array. pickle.load(a, \
                 encoding='latin1') is assumed.",
            )
        })?,
        Err(_) => data.clone(),
    };
    let Ok(bytes) = data.cast::<PyBytes>() else {
        return Err(PyTypeError::new_err("pickle not returning string"));
    };
    let source = bytes.as_bytes();
    if source.len() != nbytes {
        return Err(PyValueError::new_err("buffer size does not match array size"));
    }
    if dtype.itemsize() == 0 {
        // Copies would have room for a character in every string.
        return NdArray::zeros_order(&shape[..], dtype.to_native(), order).or_raise();
    }
    // The layout, for which no element is touched.
    let strides: Strides = {
        let mut step = dtype.itemsize() as isize;
        let mut strides: Strides = shape.iter().map(|_| 0).collect();
        let mut fill = |i: usize| {
            strides[i] = step;
            step = step.wrapping_mul(shape[i].max(1) as isize);
        };
        match order {
            Order::F => (0..shape.len()).for_each(&mut fill),
            _ => (0..shape.len()).rev().for_each(&mut fill),
        }
        strides
    };
    // SAFETY: the bytes live as long as the object that the storage holds. NumPy writes to them
    // too: they belong to the pickle, which nobody else looks at.
    let view = unsafe {
        let owner: Py<PyAny> = data.clone().unbind();
        let pointer = source.as_ptr().cast_mut();
        let storage = Storage::foreign(pointer, nbytes, true, Box::new(owner));
        let data = storage.as_ptr();
        NdArray::from_raw_parts(storage, data, dtype.clone(), shape.clone(), strides, true)
    };
    if dtype.itemsize() == 0 {
        // A copy of texts of size zero would have texts of size one.
        let storage = Storage::zeroed(0).ok_or_else(|| PyMemoryError::new_err(()))?;
        // SAFETY: elements without bytes.
        return Ok(unsafe {
            let (data, strides) = (storage.as_ptr(), view.strides().into());
            NdArray::from_raw_parts(storage, data, dtype.clone(), shape.clone(), strides, true)
        });
    }
    if dtype.is_swapped() {
        let opts = AstypeOpts { order, ..Default::default() };
        return view.astype_with(dtype.to_native(), &opts).or_raise();
    }
    if nbytes <= 1000 || !view.flags().contains(ArrayFlags::ALIGNED) {
        return view.copy_order(order).or_raise();
    }
    *base = Some(data.clone());
    Ok(view)
}
