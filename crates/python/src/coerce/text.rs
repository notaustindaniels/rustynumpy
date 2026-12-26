//! Arrays from raw memory, texts, files and iterators: `np.frombuffer`, `np.fromstring`,
//! `np.fromfile` and `np.fromiter` (`_core/src/multiarray/ctors.c`, their arguments in
//! `multiarraymodule.c`).

use std::ffi::CStr;
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};

use pyo3::exceptions::{PyMemoryError, PyOSError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMemoryView, PyString};
use rustynumpy_core::args::Order;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeArg};

use super::Request;
use super::memory::Memory;
use super::pack::{self, Simple};
use super::text_numbers::{Characters, Source, Stop, Text, is_readable, normal_separator};
use crate::array::buffer::Chunk;
use crate::array::{self, make};
use crate::runtime::args::{number, optional, required, sized_text, text, with};
use crate::runtime::files::{self, Raw};
use crate::runtime::{Object, OrRaise, imports};
use crate::ufunc::array_function;
use crate::{dtype, parse_tuple};

/// A dtype, and the object that stood for it (`PyArray_DescrConverter`).
fn descriptor<'py>(object: &Object<'py>) -> PyResult<Request<'py>> {
    let dtype = dtype::optional_from_object(object)?.unwrap_or(DType::F64);
    Ok(Request { arg: Some(TypeArg::Instance(dtype)), object: Some(object.clone()) })
}

/// The dtype of a request that `descriptor` made.
fn dtype_of(request: &Option<Request<'_>>) -> DType {
    match request.as_ref().and_then(|request| request.arg.as_ref()) {
        Some(TypeArg::Instance(dtype)) => dtype.clone(),
        _ => DType::F64,
    }
}

fn finish<'py>(
    py: Python<'py>,
    handle: NdArray,
    request: &Option<Request<'py>>,
) -> PyResult<Object<'py>> {
    let made = array::new(py, handle)?;
    if let Some(request) = request {
        request.keep(&made);
    }
    Ok(made)
}

/// The result of the argument `like=` for the function `np.<name>`, if it has one.
fn taken_over<'py>(
    name: &str,
    like: Option<&Object<'py>>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Option<Object<'py>>> {
    match like {
        Some(like) if !like.is_none() => {
            array_function::creation_from_tuple(name, like, args, kwargs)
        }
        _ => Ok(None),
    }
}

/// `np.frombuffer(buffer, dtype=float, count=-1, offset=0, *, like=None)`
pub fn frombuffer<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"O|O&nn$O:frombuffer",
        [c"buffer", c"dtype", c"count", c"offset", c"like"],
        buffer: required(), request: with(descriptor), count: number(-1isize),
        offset: number(0isize), like: optional());
    if let Some(result) = taken_over("frombuffer", like.as_ref(), args, kwargs)? {
        return Ok(result);
    }
    let dtype = dtype_of(&request);
    let error = |message: String| Err(PyValueError::new_err(message));
    if dtype.is_refcounted() {
        return error("cannot create an OBJECT array from memory buffer".into());
    }
    if dtype.is_unsized() {
        return error("itemsize cannot be zero in type".into());
    }
    let buffer = match has_release(&buffer) {
        true => PyMemoryView::from(&buffer)?.into_any(),
        false => buffer.clone(),
    };
    let chunk = Chunk::plain(&buffer)?;
    let start = match usize::try_from(offset) {
        Ok(offset) if offset <= chunk.len => offset,
        _ => {
            return error(format!(
                "offset must be non-negative and no greater than buffer length ({})",
                chunk.len
            ));
        }
    };
    let (available, itemsize) = (chunk.len - start, dtype.itemsize());
    let count = match usize::try_from(count) {
        Ok(count) => {
            // If it wraps around, making the array fails, as in NumPy.
            if (count.wrapping_mul(itemsize) as isize) > available as isize {
                return error("buffer is smaller than requested size".into());
            }
            count
        }
        Err(_) if itemsize == 0 => {
            return error("cannot determine count if itemsize is 0".into());
        }
        Err(_) if available % itemsize != 0 => {
            return error("buffer size must be a multiple of element size".into());
        }
        Err(_) => available / itemsize,
    };
    // A dtype with dimensions adds them to those of the array.
    let (dtype, dims) = match dtype.subarray_parts() {
        Some((base, dims)) => (base.clone(), dims.to_vec()),
        None => (dtype, Vec::new()),
    };
    let shape: Vec<isize> =
        [count].into_iter().chain(dims.iter().copied()).map(|n| n as isize).collect();
    let memory = Memory {
        data: chunk.pointer.wrapping_add(start),
        dtype: &dtype,
        shape: &shape,
        strides: None,
        fortran: false,
        writeable: chunk.writeable,
        base: buffer,
        owner: chunk.owner.into_bound(py),
    };
    // SAFETY: the elements lie within the memory that the owner keeps.
    let made = unsafe { memory.into_array()? };
    if let Some(request) = &request {
        request.keep(&made);
    }
    Ok(made)
}

/// Does the object want to know when its memory is no longer used? Only a `memoryview` can tell it.
fn has_release(object: &Object<'_>) -> bool {
    // SAFETY: a valid object. Its type outlives the call.
    unsafe {
        let buffer = (*ffi::Py_TYPE(object.as_ptr())).tp_as_buffer;
        !buffer.is_null() && (*buffer).bf_releasebuffer.is_some()
    }
}

/// `np.fromstring(string, dtype=float, count=-1, *, sep, like=None)`
pub fn fromstring<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"s#|O&ns$O:fromstring",
        [c"string", c"dtype", c"count", c"sep", c"like"],
        string: sized_text(), request: with(descriptor), count: number(-1isize), sep: text(),
        like: optional());
    if let Some(result) = taken_over("fromstring", like.as_ref(), args, kwargs)? {
        return Ok(result);
    }
    let sep = sep.unwrap_or(c"");
    if sep.is_empty() {
        return Err(PyValueError::new_err(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ));
    }
    let dtype = dtype_of(&request);
    if dtype.is_refcounted() {
        return Err(PyValueError::new_err("Cannot create an object array from a string"));
    }
    if dtype.itemsize() == 0 {
        return Err(PyValueError::new_err("zero-valued itemsize"));
    }
    if !is_readable(dtype.num(), false) {
        return Err(PyValueError::new_err(
            "don't know how to read character strings with that array type",
        ));
    }
    let handle = numbers(&dtype, count, sep, &mut Text(string.unwrap_or(b"")), true)?;
    finish(py, handle, &request)
}

/// An array of the numbers in a text, all of them if `count` is negative (`array_from_text`). If
/// there are less than that, the array is shorter or, with `fill`, ends with zeros, where NumPy
/// returns memory that nobody has written to.
fn numbers(
    dtype: &DType,
    count: isize,
    sep: &CStr,
    source: &mut impl Source,
    fill: bool,
) -> PyResult<NdArray> {
    const CHUNK: usize = 4096;
    let wanted = usize::try_from(count).ok();
    let sep = normal_separator(sep.to_bytes());
    let itemsize = dtype.itemsize();
    let mut size = wanted.unwrap_or(CHUNK);
    let mut made = match fill {
        true => NdArray::zeros(size, dtype).or_raise()?,
        // SAFETY: only those elements stay that were written.
        false => unsafe { NdArray::uninit(size, dtype, Order::C) }.or_raise()?,
    };
    let mut found = 0;
    let stop = loop {
        if wanted == Some(found) {
            break None;
        }
        if found == size {
            size =
                size.checked_add(CHUNK.max(size / 2)).ok_or_else(|| PyMemoryError::new_err(()))?;
            made.resize_in_place(size, false).or_raise()?;
        }
        // SAFETY: the element is within the array, and has the type.
        let read = unsafe { source.number(dtype.num(), made.data_ptr().add(found * itemsize)) };
        if let Err(stop) = read {
            break Some(stop);
        }
        found += 1;
        if let Err(stop) = source.separator(&sep) {
            // There need not be a separator after the last number.
            break if wanted == Some(found) { None } else { Some(stop) };
        }
    };
    if stop == Some(Stop::Mismatch) {
        return Err(PyValueError::new_err(
            "string or file could not be read to its end due to unmatched data",
        ));
    }
    if found < size && !(fill && wanted.is_some()) {
        made.resize_in_place(found, false).or_raise()?;
    }
    // The numbers were written in the byte order of the processor. NumPy leaves them like that.
    if dtype.is_native() { Ok(made) } else { made.byteswap(true).or_raise() }
}

/// `np.fromfile(file, dtype=float, count=-1, sep='', offset=0, *, like=None)`
pub fn fromfile<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"O|O&nsn$O:fromfile",
        [c"file", c"dtype", c"count", c"sep", c"offset", c"like"],
        file: required(), request: with(descriptor), count: number(-1isize), sep: text(),
        offset: number(0isize), like: optional());
    if let Some(result) = taken_over("fromfile", like.as_ref(), args, kwargs)? {
        return Ok(result);
    }
    let file = match file.is_instance(imports::PATH_LIKE.get(py)?)? {
        true => imports::FSPATH.get(py)?.call1((file,))?,
        false => file.clone(),
    };
    let sep = sep.unwrap_or(c"");
    if offset != 0 && !sep.is_empty() {
        return Err(PyTypeError::new_err("'offset' argument only permitted for binary files"));
    }
    let dtype = dtype_of(&request);
    let read = |file: &Object<'py>| -> PyResult<NdArray> {
        let mut raw = Raw::open(file, false)?;
        let handle = match raw.file.seek(SeekFrom::Current(offset as i64)) {
            Ok(_) => elements(&mut raw.file, &dtype, count, sep),
            Err(error) => Err(system_error(&error)),
        };
        files::chain(py, handle, raw.finish())
    };
    let handle = if file.is_instance_of::<PyBytes>() || file.is_instance_of::<PyString>() {
        let opened = py.import("builtins")?.getattr("open")?.call1((file, "rb"))?;
        let handle = read(&opened);
        files::chain(py, handle, opened.call_method0("close").map(drop))?
    } else {
        read(&file)?
    };
    finish(py, handle, &request)
}

/// `PyErr_SetFromErrno(PyExc_OSError)`
fn system_error(error: &std::io::Error) -> PyErr {
    let Some(code) = error.raw_os_error() else {
        return PyOSError::new_err(error.to_string());
    };
    let message = error.to_string();
    let suffix = format!(" (os error {code})");
    PyOSError::new_err((code, message.strip_suffix(&suffix).unwrap_or(&message).to_owned()))
}

/// `PyArray_FromFile`
fn elements(file: &mut File, dtype: &DType, count: isize, sep: &CStr) -> PyResult<NdArray> {
    if dtype.is_refcounted() {
        return Err(PyValueError::new_err("Cannot read into object array"));
    }
    if dtype.itemsize() == 0 {
        // There is nothing to read, not even with a separator.
        let shape = make::lengths(&[count])?;
        return NdArray::zeros(&shape[..], dtype).or_raise();
    }
    if sep.is_empty() {
        return raw_elements(file, dtype, count);
    }
    if !is_readable(dtype.num(), true) {
        return Err(PyValueError::new_err("Unable to read character files of that array type"));
    }
    let start = file.stream_position();
    let mut source = Characters::new(BufReader::new(&*file));
    let made = numbers(dtype, count, sep, &mut source, false);
    let end = source.position;
    if let Ok(start) = start {
        // The buffer has read ahead. If this fails, so does the end of `fromfile`.
        let _ = file.seek(SeekFrom::Start(start.saturating_add(end)));
    }
    made
}

/// `array_fromfile_binary`
fn raw_elements(file: &mut File, dtype: &DType, count: isize) -> PyResult<NdArray> {
    let itemsize = dtype.itemsize();
    let count = if count >= 0 {
        count
    } else {
        let rest = || -> std::io::Result<i64> {
            let start = file.stream_position()?;
            let end = file.seek(SeekFrom::End(0))?;
            file.seek(SeekFrom::Start(start))?;
            Ok(end as i64 - start as i64)
        };
        let rest = { rest }().map_err(|_| PyOSError::new_err("could not seek in file"))?;
        rest as isize / itemsize as isize
    };
    let shape = make::lengths(&[count])?;
    // SAFETY: only those elements stay that were read.
    let mut made = unsafe { NdArray::uninit(&shape[..], dtype, Order::C) }.or_raise()?;
    // SAFETY: the array is in one piece, and nobody else knows it. Files cannot see the bytes that
    // are there before they write their own.
    let memory = unsafe { std::slice::from_raw_parts_mut(made.data_ptr(), made.nbytes()) };
    let mut read = 0;
    while read < memory.len() {
        match file.read(&mut memory[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            // As at the end of the file, the array gets what was there before.
            Err(_) => break,
        }
    }
    let found = read / itemsize;
    if found < count as usize {
        let mut shape = made.shape().to_vec();
        shape[0] = found;
        made.resize_in_place(&shape[..], false).or_raise()?;
    }
    Ok(made)
}

/// `np.fromiter(iter, dtype, count=-1, *, like=None)`
pub fn fromiter<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"OO&|n$O:fromiter",
        [c"iter", c"dtype", c"count", c"like"],
        iterable: required(), request: with(descriptor), count: number(-1isize), like: optional());
    if let Some(result) = taken_over("fromiter", like.as_ref(), args, kwargs)? {
        return Ok(result);
    }
    let dtype = dtype_of(&request);
    let mut items = iterable.try_iter()?;
    if dtype.is_unsized() {
        return Err(PyValueError::new_err(
            "Must specify length when using variable-size data-type.",
        ));
    }
    let expected = match count {
        // SAFETY: a valid object.
        ..0 => match unsafe { ffi::PyObject_LengthHint(iterable.as_ptr(), 0) } {
            ..0 => return Err(PyErr::fetch(py)),
            hint => hint as usize,
        },
        _ => count as usize,
    };
    let itemsize = dtype.itemsize();
    let simple = Simple::of(&dtype);
    // The elements are zero until they are packed: if an iterator fails there are some left.
    let mut made = NdArray::zeros(expected, &dtype).or_raise()?;
    let resize = |made: &mut NdArray, length: usize| {
        let mut shape = made.shape().to_vec();
        shape[0] = length;
        made.resize_in_place(&shape[..], false).or_raise()
    };
    let mut room = expected;
    let mut taken = 0;
    while count == -1 || (taken as isize) < count {
        let Some(item) = items.next() else { break };
        let item = item?;
        if taken >= room && itemsize != 0 {
            room = (taken >> 1) + if taken < 4 { 4 } else { 2 } + taken;
            resize(&mut made, room)?;
        }
        // SAFETY: there is room for the element, and the item was not told where it goes.
        unsafe {
            let at = made.data_ptr().add(taken * itemsize);
            if !simple.store(item.as_ptr(), at) {
                pack::pack(&item, &dtype, at)?;
            }
        }
        taken += 1;
    }
    if count > 0 && (taken as isize) < count {
        return Err(PyValueError::new_err(format!(
            "iterator too short: Expected {count} but iterator had only {taken} items."
        )));
    }
    if itemsize != 0 || taken != expected {
        resize(&mut made, taken)?;
    }
    finish(py, made, &request)
}
