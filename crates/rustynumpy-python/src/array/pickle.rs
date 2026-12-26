//! Pickling (`methods.c`, `multiarraymodule.c`).

use super::coercion::elements;
use super::convert::bytes_of;
use super::creation::is_fortran;
use super::ctors::{Layout, Options, allocate};
use super::methods::forward;
use super::shape::permuted;
use super::{NewArray, element, new_array, swap_contents};
use crate::prelude::*;
use crate::support::convert::{int_sequence, shape_arg};
use crate::support::type_name_of;
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use rustynumpy_core::alloc::sorted_stride_perm;
use rustynumpy_core::dtype::{ByteOrder, ByteOrderChange, ItemFlags};
use rustynumpy_core::raw::strides_for;
use rustynumpy_core::transfer;

/// Whether the elements are pickled one by one, as a list of objects.
fn pickles_as_list(dtype: &DType) -> bool {
    dtype.flags().contains(ItemFlags::LIST_PICKLE)
}

/// `ndarray.__reduce__()`
pub fn reduce<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    args.no_keywords("ndarray.__reduce__")?;
    let reconstruct = imported!(py, "._core._multiarray_umath", "_reconstruct")?;
    let initial = (slf.get_type(), (0,), PyBytes::new(py, b"b"));
    let data = if pickles_as_list(slf.dtype()) {
        PyList::new(py, elements(slf)?)?.into_any()
    } else {
        bytes_of(slf, Order::Any)?.into_any()
    };
    let shape = slf.getattr(intern!(py, "shape"))?;
    let state = (1, shape, slf.descr(), is_fortran(slf), data);
    Ok((reconstruct, initial, state).into_pyobject(py)?.into_any())
}

/// `ndarray.__reduce_ex__(protocol)`. From protocol 5 on the memory of the array is
/// not copied if possible.
pub fn reduce_ex<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [protocol] = args.exactly("ndarray.__reduce_ex__")?;
    let protocol: i32 = protocol.extract()?;
    let dtype = slf.dtype();
    if protocol >= 5
        && !dtype.has_refs()
        && slf.is_base_class()
        && dtype.itemsize() != 0
        && let Some(result) = reduce_to_buffer(slf)?
    {
        return Ok(result);
    }
    slf.as_any().call_method0(intern!(slf.py(), "__reduce__"))
}

/// `array_reduce_ex_picklebuffer`, `None` if the memory of the array has gaps or
/// cannot be exported.
fn reduce_to_buffer<'py>(slf: &Arr<'py>) -> PyResult<Option<Obj<'py>>> {
    let py = slf.py();
    let flags = slf.flags();
    let (order, contiguous, positions) = if flags.contains(ArrayFlags::C_CONTIGUOUS) {
        ("C", slf.clone(), None)
    } else if flags.contains(ArrayFlags::F_CONTIGUOUS) {
        ("F", permuted(slf, None)?, None)
    } else {
        let perm = sorted_stride_perm(slf.strides());
        let array = permuted(slf, Some(&perm))?;
        if !array.flags().contains(ArrayFlags::C_CONTIGUOUS) {
            return Ok(None);
        }
        let mut positions: SmallVec<[usize; 8]> = SmallVec::from_elem(0, perm.len());
        for (i, &axis) in perm.iter().enumerate() {
            positions[axis] = i;
        }
        ("K", array, Some(positions))
    };
    let Ok(buffer) = imported_from!(py, "pickle", "PickleBuffer")?.call1((&contiguous,)) else {
        return Ok(None);
    };
    let from_buffer = imported!(py, "._core.numeric", "_frombuffer")?;
    let result = match positions {
        Some(positions) => {
            let shape = PyTuple::new(py, contiguous.dims())?;
            let positions = PyTuple::new(py, positions)?;
            (from_buffer, (buffer, slf.descr(), shape, order, positions)).into_pyobject(py)?
        }
        None => (
            from_buffer,
            (buffer, slf.descr(), PyTuple::new(py, slf.dims())?, order),
        )
            .into_pyobject(py)?,
    };
    Ok(Some(result.into_any()))
}

/// What `__setstate__` receives.
struct State<'py> {
    version: i32,
    shape: Bound<'py, PyTuple>,
    descr: Descr<'py>,
    fortran: bool,
    data: Obj<'py>,
}

impl<'py> State<'py> {
    fn new(args: &Args<'_, 'py>) -> PyResult<State<'py>> {
        let [state] = args.exactly("ndarray.__setstate__")?;
        let expected =
            |what: String| PyTypeError::new_err(format!("__setstate__() argument 1{what}"));
        // SAFETY: a plain check.
        let is_sequence = unsafe { ffi::PySequence_Check(state.as_ptr()) != 0 }
            && !state.is_instance_of::<PyBytes>();
        if !is_sequence {
            let found = if state.is_none() {
                "None".to_string()
            } else {
                type_name_of(state)
            };
            return Err(expected(format!(" must be 4-item sequence, not {found}")));
        }
        let len = state.len()?;
        // Pickles without a version number are older.
        let first = match len {
            5 => 1,
            4 => 0,
            _ => {
                return Err(expected(format!(
                    " must be sequence of length 4, not {len}"
                )));
            }
        };
        let item = |i: usize| state.get_item(first + i);
        let wrong = |i: usize, class: &str, found: &Obj<'py>| {
            expected(format!(
                ", item {} must be {class}, not {}",
                first + i,
                type_name_of(found)
            ))
        };
        let (shape, descr) = (item(0)?, item(1)?);
        Ok(State {
            version: if first == 1 {
                state.get_item(0)?.extract()?
            } else {
                0
            },
            shape: shape
                .cast_into()
                .map_err(|err| wrong(0, "tuple", &err.into_inner()))?,
            descr: descr
                .cast_into()
                .map_err(|err| wrong(1, full_name!(".dtype"), &err.into_inner()))?,
            fortran: item(2)?.extract::<i32>()? != 0,
            data: item(3)?,
        })
    }
}

/// `ndarray.__setstate__((version, shape, dtype, is_fortran, data))`
pub fn setstate<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let State {
        version,
        shape,
        descr,
        fortran,
        data,
    } = State::new(args)?;
    if version != 0 && version != 1 {
        return Err(PyValueError::new_err(format!(
            "can't handle version {version} of numpy.ndarray pickle"
        )));
    }
    let shape = int_sequence(shape.as_any())?;
    let dtype = descr.dtype().clone();
    let itemsize = dtype.itemsize() as isize;
    let mut nbytes = itemsize;
    for &n in &shape {
        if n < 0 {
            return Err(PyTypeError::new_err(
                "impossible dimension while unpickling array",
            ));
        }
        nbytes = nbytes
            .checked_mul(n)
            .ok_or_else(|| PyMemoryError::new_err(()))?;
    }
    let options = || Options {
        zeroed: true,
        allow_empty_string: true,
        keep_dtype: true,
        ..Options::default()
    };
    let restored = if pickles_as_list(&dtype) {
        let Ok(items) = data.cast::<PyList>() else {
            return Err(PyTypeError::new_err("object pickle not returning list"));
        };
        let array = allocate(py, &dtype, &shape, Layout::fortran(fortran), options())?;
        if items.len() < array.size() {
            return Err(PyValueError::new_err(
                "too few objects in the pickle of an array",
            ));
        }
        let mut items = items.iter();
        element::for_each(&array.raw(), |place| match items.next() {
            // SAFETY: an element of a new array.
            Some(item) => unsafe { element::setitem(array.dtype(), &item, place) },
            None => Ok(()),
        })?;
        array
    } else {
        let data = match data.cast::<PyString>() {
            // SAFETY: returns a new reference or fails.
            Ok(text) => unsafe {
                Bound::from_owned_ptr_or_err(py, ffi::PyUnicode_AsLatin1String(text.as_ptr())).map_err(|_| {
                    PyValueError::new_err(
                        "Failed to encode latin1 string when unpickling a Numpy array. pickle.load(a, \
                         encoding='latin1') is assumed.",
                    )
                })?
            },
            Err(_) => data,
        };
        let Ok(bytes) = data.cast::<PyBytes>() else {
            return Err(PyTypeError::new_err("pickle not returning string"));
        };
        let content = bytes.as_bytes();
        if content.len() as isize != nbytes {
            return Err(PyValueError::new_err(
                "buffer size does not match array size",
            ));
        }
        let address = content.as_ptr() as usize;
        let aligned = nbytes == 0 || address.is_multiple_of(dtype.alignment().max(1));
        // Structs do not have a byte order of their own.
        let swapped = dtype.byteorder() == ByteOrder::Swapped;
        if aligned && !swapped && content.len() > 1000 {
            // The array uses the memory of the pickled bytes, which nobody else has.
            let order = if fortran { Order::F } else { Order::C };
            let strides = strides_for(&shape, dtype.itemsize(), order);
            let how = NewArray {
                base: Some(data.clone()),
                ..NewArray::default()
            };
            // SAFETY: the bytes object stays alive as the base of the array.
            unsafe { new_array(&descr, &shape, &strides, content.as_ptr().cast_mut(), how)? }
        } else {
            let native = if swapped {
                dtype.new_byteorder(ByteOrderChange::Native)
            } else {
                dtype.clone()
            };
            let array = allocate(py, &native, &shape, Layout::fortran(fortran), options())?;
            // SAFETY: the array is new and as large as the data.
            unsafe {
                std::ptr::copy_nonoverlapping(content.as_ptr(), array.data(), content.len());
                if swapped {
                    let swapped = RawArray {
                        dtype,
                        ..array.raw().detached()
                    };
                    transfer::swap_in_place(&swapped).or_raise()?;
                }
            }
            array
        }
    };
    swap_contents(slf, &restored);
    Ok(py.None().into_bound(py))
}

/// `ndarray.dump(file)`
pub fn dump<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    forward(slf, args, imported!(slf.py(), "._core._methods", "_dump")?)
}

/// `ndarray.dumps()`
pub fn dumps<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    forward(slf, args, imported!(slf.py(), "._core._methods", "_dumps")?)
}

/// `_reconstruct(subtype, shape, dtype)`: an empty array for `__setstate__`.
pub fn reconstruct<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [subtype, shape, dtype] = args.exactly("_reconstruct")?;
    let Ok(subtype) = subtype.cast::<PyType>() else {
        let found = type_name_of(subtype);
        return Err(PyTypeError::new_err(format!(
            "_reconstruct() argument 1 must be type, not {found}"
        )));
    };
    let shape = shape_arg(shape)?;
    let descr = crate::descr::construct::from_object(dtype, false)?;
    if !subtype.is_subclass_of::<PyArray>()? {
        return Err(PyTypeError::new_err(
            "_reconstruct: First argument must be a sub-type of ndarray",
        ));
    }
    let options = Options {
        subtype: Some(subtype),
        ..Options::default()
    };
    allocate(py, descr.dtype(), &shape, Layout::C, options).map(Bound::into_any)
}
