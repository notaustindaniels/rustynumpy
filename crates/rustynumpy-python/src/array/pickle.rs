//! Pickling (`methods.c`, `multiarraymodule.c`).

use super::coercion::elements;
use super::convert::bytes_of;
use super::creation::is_fortran;
use super::ctors::{Layout, Options, allocate};
use super::methods::forward;
use super::shape::transposed;
use super::storage::{is_variable_of_caller, retire};
use super::{NewArray, element, new_array, set_layout, swap_contents};
use crate::descr::HostData;
use crate::prelude::*;
use crate::support::convert::{int_sequence, is_sequence, parsed_int, shape_arg, wrong_argument};
use crate::support::type_name_of;
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use rustynumpy_core::alloc::sorted_stride_perm;
use rustynumpy_core::dims::check_flat_ndim;
use rustynumpy_core::dtype::{ByteOrder, ItemFlags};
use rustynumpy_core::raw::strides_for;
use rustynumpy_core::transfer;

/// Whether the elements are pickled one by one, as a list of objects. NumPy only looks at the
/// flag, which a pickle of the dtype can lack although there are references.
pub fn pickles_as_list(dtype: &DType) -> bool {
    dtype.has_refs() || dtype.flags().contains(ItemFlags::LIST_PICKLE)
}

/// `ndarray.__reduce__()`
pub fn reduce<'py>(slf: &Arr<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let reconstruct = imported!(py, "._core._multiarray_umath", "_reconstruct")?;
    let initial = (slf.get_type(), (0,), PyBytes::new(py, b"b"));
    let data = if pickles_as_list(slf.dtype()) {
        check_flat_ndim(slf.ndim()).or_raise()?;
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
    let [protocol] = args.exactly("")?;
    let protocol = parsed_int(protocol)?;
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
        ("F", transposed(slf, None)?, None)
    } else {
        let perm = sorted_stride_perm(slf.strides());
        let axes: Dims = perm.iter().map(|&axis| axis as isize).collect();
        let array = transposed(slf, Some(&axes))?;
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
    /// The sequence that these come from.
    whole: Obj<'py>,
}

impl<'py> State<'py> {
    fn new(args: &Args<'_, 'py>) -> PyResult<State<'py>> {
        let [state] = args.exactly("__setstate__")?;
        if !is_sequence(state) || state.is_instance_of::<PyBytes>() {
            let found = if state.is_none() {
                "None".to_string()
            } else {
                type_name_of(state)
            };
            return Err(unexpected(format!(" must be 4-item sequence, not {found}")));
        }
        let len = state.len()?;
        // Pickles without a version number are older. NumPy tries that format as well if
        // something else is wrong, and complains about it.
        if len == 5
            && let Ok(version) = parsed_int(&state.get_item(0)?)
            && let Ok(state) = State::items(state, 1, version)
        {
            return Ok(state);
        }
        if len != 4 {
            return Err(unexpected(format!(
                " must be sequence of length 4, not {len}"
            )));
        }
        State::items(state, 0, 0)
    }

    /// Takes the items of a sequence apart after the first ones.
    fn items(state: &Obj<'py>, first: usize, version: i32) -> PyResult<State<'py>> {
        let item = |i: usize| state.get_item(first + i);
        let wrong = |i: usize, class: &str, found: &Obj<'py>| {
            unexpected(format!(
                ", item {i} must be {class}, not {}",
                type_name_of(found)
            ))
        };
        Ok(State {
            version,
            shape: item(0)?
                .cast_into()
                .map_err(|err| wrong(0, "tuple", &err.into_inner()))?,
            descr: item(1)?
                .cast_into()
                .map_err(|err| wrong(1, full_name!(".dtype"), &err.into_inner()))?,
            fortran: parsed_int(&item(2)?)? != 0,
            data: item(3)?,
            whole: state.clone(),
        })
    }
}

fn unexpected(what: String) -> PyErr {
    PyTypeError::new_err(format!("__setstate__() argument 1{what}"))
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
        whole,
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
    let order = if fortran { Order::F } else { Order::C };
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
        check_flat_ndim(array.ndim()).or_raise()?;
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
        if aligned && !swapped && nobody_else_has(bytes, &whole) {
            // The array uses the memory of the pickled bytes.
            let memory = RawArray::scalar(content.as_ptr().cast_mut(), dtype);
            let how = NewArray {
                base: Some(data.clone()),
                ..NewArray::default()
            };
            // SAFETY: the bytes object stays alive as the base of the array.
            unsafe { new_array(&descr, &memory.with_order(&shape, order), how)? }
        } else {
            let native = if swapped {
                with_native_order(&dtype)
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
    if nbytes == 0 {
        // The strides of other new arrays are 0 if there is no memory.
        let mut layout = restored.raw().detached();
        layout.strides = strides_for(&shape, restored.itemsize(), order);
        layout.update_flags();
        // SAFETY: the array has the same shape, and no elements that take up memory.
        unsafe { set_layout(&restored, &layout)? };
    }
    swap_contents(slf, &restored);
    retire(slf, restored);
    Ok(py.None().into_bound(py))
}

/// Whether an array can use the memory of the bytes in its state, so that the elements of large
/// arrays are not in memory twice while they are unpickled.
///
/// NumPy always does so for more than 1000 bytes, and then changes `bytes` objects that the program
/// has as well. Here only the state and the memo of an unpickler may have them. A function can find
/// them in no other place than its variables, if it calls `__setstate__` itself.
fn nobody_else_has(bytes: &Bound<'_, PyBytes>, state: &Obj<'_>) -> bool {
    const SMALL: usize = 1000;
    // The third reference is ours.
    bytes.as_bytes().len() > SMALL
        && unsafe { ffi::Py_REFCNT(bytes.as_ptr()) } <= 3
        && [bytes.as_any(), state]
            .iter()
            .all(|obj| is_variable_of_caller(obj).is_ok_and(|found| !found))
}

/// The dtype of an unpickled array whose elements have been put into native order.
fn with_native_order(dtype: &DType) -> DType {
    let num = dtype.num();
    let has_metadata = HostData::of(dtype).is_some_and(|host| host.metadata.is_some());
    if num.is_flexible() || num.is_user() || num.is_datetime() || has_metadata {
        // This order is called '<' (or '>') here, and not '='.
        dtype.with_byteorder(ByteOrder::Explicit)
    } else {
        // Nothing but the type stays. The dtype may have had fields, too.
        DType::builtin(num)
    }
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
        return Err(wrong_argument("_reconstruct", 1, "type", subtype));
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
