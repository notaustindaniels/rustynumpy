//! Methods that copy, convert and reinterpret elements
//! (`_core/src/multiarray/convert.c`, their arguments in `methods.c`).

use std::ffi::{CStr, c_int};
use std::io::{BufWriter, Write};

use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString, PyTuple, PyType};
use rustynumpy_core::args::{Casting, Order, Strides};
use rustynumpy_core::array::{ArrayFlags, AstypeOpts, NdArray, ndindex};
use rustynumpy_core::dtype::{DType, Field};
use rustynumpy_core::warnings::Category;

use super::attributes::set_dtype;
use super::shape::new_copy;
use super::{NDARRAY, create, is_exact, keep_dtype_object, new, require_writeable, this, view_of};
use crate::coerce::converters::{self, CopyMode};
use crate::runtime::args::{any, int, int_from_index, number, required, text, with};
use crate::runtime::files::{self, Raw};
use crate::runtime::{Args, Object, OrRaise, imports, objects, warnings};
use crate::{coerce, dtype, parse_args, parse_tuple};

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

// ---------------------------------------------------------------------------------------------
// views

/// Who changes the dtype of the view that `view(dtype)` makes of a subclass. The subclass can say
/// so with `_set_dtype`, and could do it with a property `dtype` before there was `_set_dtype`.
#[derive(Debug, PartialEq)]
enum DtypeChange {
    /// `_set_dtype = None`: the view has its dtype when `__array_finalize__` sees it.
    BeforeFinalize,
    /// The method `_set_dtype` of the subclass.
    Method,
    /// The property `dtype` of the subclass.
    Property,
    /// This module, without telling the subclass.
    Unnoticed,
}

/// `decide_view_dtype_path`: the more specific of the two overrides wins.
fn dtype_change(class: &Bound<'_, PyType>) -> PyResult<DtypeChange> {
    let py = class.py();
    let ndarray = NDARRAY.get(py)?;
    if class.is(&ndarray) {
        return Ok(DtypeChange::BeforeFinalize);
    }
    let names = [pyo3::intern!(py, "_set_dtype"), pyo3::intern!(py, "dtype")];
    let differ = |a: &Option<Object<'_>>, b: &Option<Object<'_>>| match (a, b) {
        (Some(a), Some(b)) => !a.is(b),
        (None, None) => false,
        _ => true,
    };
    let method = class.getattr_opt(names[0])?;
    let property = class.getattr_opt(names[1])?;
    let own_method = differ(&method, &ndarray.getattr_opt(names[0])?);
    let own_property = differ(&property, &ndarray.getattr_opt(names[1])?);

    let mut method_wins = own_method || !own_property;
    if own_method && own_property {
        for base in class.mro().iter().skip(1) {
            // Classes that do not know the name say nothing about where it was overridden.
            let other = |name| base.getattr_opt(name).map(|v| v.map(Some));
            let new_method = other(names[0])?.is_some_and(|v| differ(&v, &method));
            let new_property = other(names[1])?.is_some_and(|v| differ(&v, &property));
            if new_method || new_property {
                method_wins = new_method;
                break;
            }
        }
    }
    if method_wins {
        return Ok(match method {
            Some(method) if method.is_none() => DtypeChange::BeforeFinalize,
            _ if own_method => DtypeChange::Method,
            _ => DtypeChange::Unnoticed,
        });
    }
    // SAFETY: the type of a valid object.
    let settable =
        property.is_some_and(|p| unsafe { (*ffi::Py_TYPE(p.as_ptr())).tp_descr_set.is_some() });
    Ok(if settable { DtypeChange::Property } else { DtypeChange::Unnoticed })
}

/// `a.view(dtype, class)` (`PyArray_View`).
pub fn view_as<'py>(
    slf: &Object<'py>,
    dtype: Option<&Object<'py>>,
    class: Option<&Bound<'py, PyType>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let own = slf.get_type();
    let class = class.unwrap_or(&own);
    let handle = this(slf).handle();
    let make = |handle| create(py, class, handle, Some(slf), Some(slf.clone()));
    let Some(given) = dtype else {
        return make(handle);
    };
    let dtype = dtype::from_object(given)?;
    let change = dtype_change(class)?;
    if change == DtypeChange::BeforeFinalize {
        let view = make(handle.view_dtype(dtype).or_raise()?)?;
        keep_dtype_object(&view, given);
        return Ok(view);
    }
    let view = make(handle)?;
    let object = match dtype::of(given) {
        Some(_) => given.clone(),
        None => dtype::object(py, &dtype)?,
    };
    match change {
        DtypeChange::Method => {
            view.call_method1(pyo3::intern!(py, "_set_dtype"), (object,))?;
        }
        DtypeChange::Property => {
            let name = pyo3::intern!(py, "dtype");
            // SAFETY: valid objects.
            let failed = unsafe {
                ffi::PyObject_GenericSetAttr(view.as_ptr(), name.as_ptr(), object.as_ptr())
            };
            if failed < 0 {
                return Err(PyErr::fetch(py));
            }
            warnings::warn(
                py,
                Category::Deprecation,
                "numpy.ndarray.view() used a custom `dtype` setter to change the dtype of the \
                 view.  Subclasses should implement `_set_dtype` instead. (Deprecated NumPy 2.5)",
            )?;
        }
        _ => set_dtype(&view, &object)?,
    }
    Ok(view)
}

/// `view(dtype=None, type=None)`
pub(super) fn view<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "view", dtype: "|dtype" ? any, class: "|type" ? any);
    let as_class = |object: &Object<'py>| {
        let class = object.cast::<PyType>().ok()?;
        class.is_subclass(NDARRAY.get(slf.py()).ok()?.as_any()).ok()?.then(|| class.clone())
    };
    // The first argument can be either.
    let (dtype, class) = match dtype.and_then(as_class) {
        Some(_) if class.is_some() => {
            return Err(PyValueError::new_err("Cannot specify output type twice."));
        }
        Some(found) => (None, Some(found)),
        None => {
            let found = class.map(|class| {
                as_class(class)
                    .ok_or_else(|| PyValueError::new_err("Type must be a sub-type of ndarray type"))
            });
            (dtype, found.transpose()?)
        }
    };
    view_as(slf, dtype, class.as_ref())
}

/// `getfield(dtype, offset=0)`
pub(super) fn getfield<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O&|i:getfield", [c"dtype", c"offset"],
        dtype: with(|o: &Object<'py>| Ok((o.clone(), dtype::from_object(o)?))),
        offset: number(0i32));
    let Some((given, dtype)) = dtype else { unreachable!("the argument is required") };
    let field = view_of(slf, this(slf).handle().getfield(dtype, offset as isize).or_raise()?)?;
    keep_dtype_object(&field, &given);
    Ok(field)
}

/// `setfield(value, dtype, offset=0)`
pub(super) fn setfield<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO&|i:setfield", [c"value", c"dtype", c"offset"],
        value: required(), dtype: with(dtype::from_object), offset: number(0i32));
    let Some(dtype) = dtype else { unreachable!("the argument is required") };
    require_writeable(slf, "assignment destination")?;
    let field = this(slf).handle().getfield(dtype, offset as isize).or_raise()?;
    coerce::copy_object(&field, &value)?;
    none(slf.py())
}

// ---------------------------------------------------------------------------------------------
// copies

/// `copy(order='C')`
pub(super) fn copy<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "copy", order: "|order" => converters::order; None);
    new_copy(slf, order.unwrap_or(Order::C))
}

/// `__copy__()`
pub(super) fn copy_keeping_order<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, c":__copy__",);
    new_copy(slf, Order::K)
}

/// `astype(dtype, order='K', casting='unsafe', subok=True, copy=True)`
pub(super) fn astype<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "astype",
        dtype: "dtype" => |o: &Object<'py>| Ok::<_, PyErr>((o.clone(), dtype::from_object(o)?)),
        order: "|order" => converters::order; None,
        casting: "|casting" => converters::casting_same_value; Casting::Unsafe,
        subok: "|subok" => int; 1,
        copy: "|copy" => converters::astype_copy; true,
    );
    let (given, dtype) = dtype;
    let subok = subok != 0;
    let handle = this(slf).handle();
    let opts = AstypeOpts {
        order: order.unwrap_or(Order::K),
        casting,
        copy: copy || !(subok || is_exact(slf)),
        ..Default::default()
    };
    let result = handle.astype_with(dtype, &opts).or_raise()?;
    if !opts.copy && result.storage().ptr_eq(handle.storage()) {
        return Ok(slf.clone());
    }
    let made = match subok {
        true => create(slf.py(), &slf.get_type(), result, Some(slf), None)?,
        false => new(slf.py(), result)?,
    };
    keep_dtype_object(&made, &given);
    Ok(made)
}

/// `__array__(dtype=None, *, copy=None)`: a plain `ndarray`.
pub(super) fn array<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"|O&$O&:__array__", [c"dtype", c"copy"],
        dtype: with(dtype::optional_from_object), copy: with(converters::copy_mode));
    let copy = copy.unwrap_or(CopyMode::IfNeeded);
    let handle = this(slf).handle();
    let dtype = dtype.flatten().unwrap_or_else(|| handle.dtype().clone());
    if copy != CopyMode::Always && handle.dtype().is_equivalent(&dtype) {
        return match is_exact(slf) {
            true => Ok(slf.clone()),
            false => create(py, &NDARRAY.get(py)?, handle, None, Some(slf.clone())),
        };
    }
    if copy == CopyMode::Never {
        return Err(PyValueError::new_err(
            "Unable to avoid copy while creating an array as requested.\n\
             If using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` to allow a \
             copy when needed (no behavior change in NumPy 1.x).\n\
             For more details, see \
             https://numpy.org/devdocs/numpy_2_0_migration_guide.html#adapting-to-changes-in-the-\
             copy-keyword.",
        ));
    }
    let opts = AstypeOpts { order: Order::C, ..Default::default() };
    new(py, handle.astype_with(dtype, &opts).or_raise()?)
}

/// `byteswap(inplace=False)`
pub(super) fn byteswap<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O&:byteswap", [c"inplace"],
        inplace: with(crate::runtime::args::boolean));
    let inplace = inplace.unwrap_or(false);
    if inplace {
        require_writeable(slf, "array to be byte-swapped")?;
    }
    let swapped = this(slf).handle().byteswap(inplace).or_raise()?;
    match inplace {
        true => Ok(slf.clone()),
        false => create(slf.py(), &slf.get_type(), swapped, Some(slf), None),
    }
}

/// `fill(value, /)`
pub(super) fn fill<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:fill", value: required());
    require_writeable(slf, "assignment destination")?;
    let dest = this(slf).handle();
    dest.assign(&coerce::element(dest.dtype(), &value)?).or_raise()?;
    none(slf.py())
}

// ---------------------------------------------------------------------------------------------
// Python objects

/// The natural object of the element of `slf` at `at` (`PyArray_GETITEM`). Elements that are arrays
/// themselves stay views of `slf`.
///
/// # Safety
/// `at` must be an element of `handle`, which is that of `slf`.
unsafe fn load<'py>(slf: &Object<'py>, handle: &NdArray, at: *const u8) -> PyResult<Object<'py>> {
    let dtype = handle.dtype();
    // SAFETY: passed on.
    unsafe {
        match dtype.has_fields() {
            true => load_fields(slf, handle, dtype, at),
            false => objects::load(slf.py(), dtype, at),
        }
    }
}

/// See [`load`]. `dtype` is that of the element or of a field in it.
///
/// # Safety
/// `at` must be an element of `handle`, or a field of that type in it.
unsafe fn load_fields<'py>(
    slf: &Object<'py>,
    handle: &NdArray,
    dtype: &DType,
    at: *const u8,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some(fields) = dtype.fields() {
        let load = |f: &Field| {
            // SAFETY: fields lie inside the element.
            unsafe { load_fields(slf, handle, &f.dtype, at.add(f.offset)) }
        };
        let values = fields.iter().map(load).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, values)?.into_any());
    }
    let Some((base, shape)) = dtype.subarray_parts() else {
        // SAFETY: passed on.
        return unsafe { objects::load(py, dtype, at) };
    };
    let mut strides = Strides::from_elem(0, shape.len());
    let mut step = base.itemsize() as isize;
    for (stride, &n) in strides.iter_mut().zip(shape).rev() {
        *stride = step;
        step *= n as isize;
    }
    // SAFETY: the subarray lies inside the element.
    let view = unsafe { handle.view_raw(at.cast_mut(), base.clone(), shape.into(), strides) };
    create(py, &NDARRAY.get(py)?, view, None, Some(slf.clone()))
}

/// The natural object of the only element of an array.
pub(super) fn natural<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    debug_assert_eq!(handle.size(), 1);
    // SAFETY: the array has an element.
    unsafe { load(slf, &handle, handle.data_ptr()) }
}

/// Does the dtype contain references, so that its elements go one by one into pickles
/// (`NPY_LIST_PICKLE`)?
pub(super) fn has_references(dtype: &DType) -> bool {
    const LIST_PICKLE: u64 = 0x02;
    dtype.flags() & LIST_PICKLE != 0
}

/// `item(*index)`
pub(super) fn item<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let args = args.cast::<PyTuple>()?;
    let args = match args.as_slice() {
        [only] => only.cast::<PyTuple>().unwrap_or(args),
        _ => args,
    };
    let index = |i: usize| int_from_index(&args.as_slice()[i]);
    let handle = this(slf).handle();
    let (n, ndim, size) = (args.len(), handle.ndim(), handle.size());
    let mut at = handle.data_ptr() as *const u8;
    if n == 0 {
        if size != 1 {
            return Err(PyValueError::new_err(
                "can only convert an array of size 1 to a Python scalar",
            ));
        }
    } else if n == 1 && ndim != 1 {
        let given = index(0)?;
        let Some(mut flat) = wrap(given, size) else {
            return Err(PyIndexError::new_err(format!(
                "index {given} is out of bounds for size {size}"
            )));
        };
        for (&length, &stride) in handle.shape().iter().zip(handle.strides()).rev() {
            at = at.wrapping_offset((flat % length) as isize * stride);
            flat /= length;
        }
    } else if n == ndim {
        let given = (0..n).map(index).collect::<PyResult<Vec<_>>>()?;
        for (axis, &given) in given.iter().enumerate() {
            let length = handle.shape()[axis];
            let Some(i) = wrap(given, length) else {
                return Err(PyIndexError::new_err(format!(
                    "index {given} is out of bounds for axis {axis} with size {length}"
                )));
            };
            at = at.wrapping_offset(i as isize * handle.strides()[axis]);
        }
    } else {
        return Err(PyValueError::new_err("incorrect number of indices for array"));
    }
    // SAFETY: all indices are in range.
    unsafe { load(slf, &handle, at) }
}

/// The position for an index that may count from the end.
#[inline]
pub(super) fn wrap(index: isize, length: usize) -> Option<usize> {
    let index = if index < 0 { index + length as isize } else { index };
    usize::try_from(index).ok().filter(|&i| i < length)
}

/// `tolist()`
pub(super) fn tolist<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"",);
    let handle = this(slf).handle();
    // SAFETY: the address of the first element, if there is one.
    unsafe { nested_list(slf, &handle, 0, handle.data_ptr()) }
}

/// # Safety
/// `at` must be the first element of a part of `handle` in which the axes before `axis` are fixed.
unsafe fn nested_list<'py>(
    slf: &Object<'py>,
    handle: &NdArray,
    axis: usize,
    at: *const u8,
) -> PyResult<Object<'py>> {
    let Some(&length) = handle.shape().get(axis) else {
        // SAFETY: all axes are fixed, and none of them is empty.
        return unsafe { load(slf, handle, at) };
    };
    let stride = handle.strides()[axis];
    // SAFETY: the list is not visible to Python before it is full, and each index is set once.
    unsafe {
        let list = Bound::from_owned_ptr_or_err(slf.py(), ffi::PyList_New(length as isize))?;
        let innermost = axis + 1 == handle.ndim();
        for i in 0..length as isize {
            let at = at.wrapping_offset(i * stride);
            let item = match innermost {
                true => load(slf, handle, at)?,
                false => nested_list(slf, handle, axis + 1, at)?,
            };
            ffi::PyList_SET_ITEM(list.as_ptr(), i, item.into_ptr());
        }
        Ok(list)
    }
}

/// The natural objects of all elements in C order.
pub(super) fn flat_list<'py>(slf: &Object<'py>, handle: &NdArray) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(slf.py());
    for_each_address(handle, |_, at| {
        // SAFETY: the address of an element.
        list.append(unsafe { load(slf, handle, at)? })
    })?;
    Ok(list)
}

/// Call `f` with number and address of each element in C order.
pub(super) fn for_each_address(
    handle: &NdArray,
    mut f: impl FnMut(usize, *mut u8) -> PyResult<()>,
) -> PyResult<()> {
    for (number, index) in ndindex(handle.shape()).enumerate() {
        let steps = index.iter().zip(handle.strides()).map(|(&i, &s)| i as isize * s);
        f(number, handle.data_ptr().wrapping_offset(steps.sum()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// bytes and files

/// `tobytes(order='C')`
pub(super) fn tobytes<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O&:tobytes", [c"order"], order: with(converters::order));
    let order = order.flatten().unwrap_or(Order::C);
    bytes(slf.py(), &this(slf).handle(), order).map(Bound::into_any)
}

/// The elements one after the other (`PyArray_ToString`).
pub(super) fn bytes<'py>(
    py: Python<'py>,
    handle: &NdArray,
    order: Order,
) -> PyResult<Bound<'py, PyBytes>> {
    let contiguous = match order {
        Order::C => handle.is_c_contiguous(),
        Order::F => handle.is_f_contiguous(),
        Order::A => handle.is_c_contiguous() || handle.is_f_contiguous(),
        Order::K => handle.is_c_contiguous(),
    };
    if contiguous {
        // SAFETY: the elements are one block of initialised bytes, and no code runs that could
        // change them before they are copied.
        let block = unsafe {
            match handle.nbytes() {
                0 => &[],
                n => std::slice::from_raw_parts(handle.data_ptr(), n),
            }
        };
        return Ok(PyBytes::new(py, block));
    }
    Ok(PyBytes::new(py, &handle.tobytes(order).or_raise()?))
}

/// `tofile(fid, /, sep='', format='%s')`
pub(super) fn tofile<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"O|ss:tofile", [c"file", c"sep", c"format"],
        file: required(), sep: text(), format: text());
    let file = match file.is_instance(imports::PATH_LIKE.get(py)?)? {
        true => imports::FSPATH.get(py)?.call1((file,))?,
        false => file.clone(),
    };
    let handle = this(slf).handle();
    let write = |file: &Object<'py>| -> PyResult<()> {
        let mut raw = Raw::open(file)?;
        let written = write_elements(slf, &handle, &mut raw.file, sep.unwrap_or(c""), format);
        files::chain(py, written, raw.finish())
    };
    if file.is_instance_of::<PyBytes>() || file.is_instance_of::<PyString>() {
        let opened = py.import("builtins")?.getattr("open")?.call1((file, "wb"))?;
        let written = write(&opened);
        files::chain(py, written, opened.call_method0("close").map(drop))?;
    } else {
        write(&file)?;
    }
    none(py)
}

/// `PyArray_ToFile`
fn write_elements(
    slf: &Object<'_>,
    handle: &NdArray,
    file: &mut std::fs::File,
    sep: &CStr,
    format: Option<&CStr>,
) -> PyResult<()> {
    let py = slf.py();
    let failed = |i: usize| PyOSError::new_err(format!("problem writing element {i} to file"));
    if !sep.is_empty() {
        let mut out = BufWriter::new(file);
        let format = format
            .filter(|f| !f.is_empty())
            .map(|f| PyString::from_bytes(py, f.to_bytes()))
            .transpose()?;
        let last = handle.size().wrapping_sub(1);
        for_each_address(handle, |i, at| {
            // SAFETY: the address of an element.
            let value = unsafe { load(slf, handle, at)? };
            let shown = match &format {
                None => value.str()?.into_any(),
                Some(format) => format.as_any().rem(PyTuple::new(py, [value])?)?,
            };
            // SAFETY: a valid object; for others than `str` the call fails.
            let ascii = unsafe {
                Bound::from_owned_ptr_or_err(py, ffi::PyUnicode_AsASCIIString(shown.as_ptr()))?
            };
            out.write_all(ascii.cast::<PyBytes>()?.as_bytes()).map_err(|_| failed(i))?;
            if i != last {
                out.write_all(sep.to_bytes())
                    .map_err(|_| PyOSError::new_err("problem writing separator to file"))?;
            }
            Ok(())
        })?;
        return out.flush().map_err(|_| failed(last));
    }

    if has_references(handle.dtype()) {
        return Err(PyOSError::new_err("cannot write object arrays to a file in binary mode"));
    }
    let item = handle.itemsize();
    if item == 0 {
        return Ok(());
    }
    reserve(file, handle.nbytes())?;
    // SAFETY: the bytes of initialised elements, which are only copied. The file is written with the
    // interpreter lock, so no other thread changes them.
    let block = |at: *const u8, n: usize| unsafe { std::slice::from_raw_parts(at, n) };
    if handle.is_c_contiguous() {
        let mut rest: &[u8] = match handle.nbytes() {
            0 => &[],
            n => block(handle.data_ptr(), n),
        };
        while !rest.is_empty() {
            match file.write(rest) {
                Ok(n) if n > 0 => rest = &rest[n..],
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                _ => {
                    let size = handle.size();
                    return Err(PyOSError::new_err(format!(
                        "{size} requested and {} written",
                        size - rest.len().div_ceil(item)
                    )));
                }
            }
        }
        return Ok(());
    }
    let mut out = BufWriter::new(file);
    for_each_address(handle, |i, at| out.write_all(block(at, item)).map_err(|_| failed(i)))?;
    out.flush().map_err(|_| failed(handle.size() - 1))
}

/// Fail early if a large array does not fit on the disk (`npy_fallocate`).
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn reserve(file: &mut std::fs::File, nbytes: usize) -> PyResult<()> {
    use std::io::Seek;
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn fallocate(fd: c_int, mode: c_int, offset: i64, length: i64) -> c_int;
    }
    const KEEP_SIZE: c_int = 1;
    // It is not worth a system call for small files.
    if nbytes < 16 * 1024 * 1024 {
        return Ok(());
    }
    let Ok(offset) = file.stream_position() else { return Ok(()) };
    // SAFETY: the descriptor is open.
    let failed =
        unsafe { fallocate(file.as_raw_fd(), KEEP_SIZE, offset as i64, nbytes as i64) } == -1;
    // Other errors show up when writing.
    if failed && std::io::Error::last_os_error().kind() == std::io::ErrorKind::StorageFull {
        return Err(PyOSError::new_err(format!(
            "Not enough free space to write {nbytes} bytes after offset {offset}"
        )));
    }
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn reserve(_: &mut std::fs::File, _: usize) -> PyResult<()> {
    Ok(())
}

/// The size of a new instance in bytes, with the memory of an array that owns it.
pub(super) fn size_of<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    // SAFETY: the type of a valid object.
    let basic = unsafe { (*ffi::Py_TYPE(slf.as_ptr())).tp_basicsize } as usize;
    let mut size = basic + handle.ndim() * size_of_layout();
    if handle.flags().contains(ArrayFlags::OWNDATA) {
        size += handle.nbytes();
    }
    Ok(size.into_pyobject(slf.py())?.into_any())
}

/// Length and stride of an axis.
fn size_of_layout() -> usize {
    2 * std::mem::size_of::<isize>()
}
