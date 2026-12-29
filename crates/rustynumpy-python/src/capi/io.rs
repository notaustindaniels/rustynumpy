//! Array construction from external storage, C streams and Python protocols.

use super::*;
use crate::array::{creation, ctors, file, interface, storage};
use crate::support::convert::CopyMode;
use libc::FILE;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,
        72=>from_file,73=>from_string,74=>from_buffer,75=>from_iter,
        77=>get_field,78=>set_field,80=>resize,88=>to_file,89=>dump,90=>dumps,
        110=>from_interface::<false>,111=>from_interface::<true>,112=>from_attr,
        162=>as_c_array,165=>free_c_array,177=>buffer_converter,
    );
}

fn separator(p: *const c_char) -> PyResult<String> {
    if p.is_null() {
        Ok(String::new())
    } else {
        text(p)
    }
}

unsafe extern "C" fn from_file(
    stream: *mut FILE,
    dt: Object,
    count: isize,
    sep: *const c_char,
) -> Object {
    // Unlike PyArray_FromString, these three constructors require a
    // descriptor. Preserve a pending error from the caller's lookup.
    if dt.is_null() {
        return null_mut();
    }
    boundary(null_mut(), |py| {
        let dt = take_descr(py, dt)?;
        if stream.is_null() {
            return Err(null_error());
        }
        // SAFETY: stream is a readable FILE owned by the caller.
        Ok(
            unsafe { file::read_stream(py, stream, dt.dtype(), count, &separator(sep)?)? }
                .into_ptr(),
        )
    })
}
unsafe extern "C" fn to_file(
    a: Object,
    stream: *mut FILE,
    sep: *const c_char,
    format: *const c_char,
) -> c_int {
    boundary(-1, |py| {
        if stream.is_null() {
            return Err(null_error());
        }
        // SAFETY: stream is a writable FILE owned by the caller.
        unsafe {
            file::write_stream(
                &array(py, a)?,
                stream,
                &separator(sep)?,
                &separator(format)?,
            )?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn from_string(
    data: *const u8,
    len: isize,
    dt: Object,
    count: isize,
    sep: *const c_char,
) -> Object {
    boundary(null_mut(), |py| {
        let dt = if dt.is_null() {
            PyDescr::builtin(py, TypeNum::Double)
        } else {
            take_descr(py, dt)?
        };
        let d = dt.dtype();
        let sep = separator(sep)?;
        let len = if len < 0 {
            if data.is_null() {
                return Err(null_error());
            }
            // SAFETY: negative lengths denote a NUL-terminated string.
            unsafe { CStr::from_ptr(data.cast()).to_bytes().len() }
        } else {
            len as usize
        };
        if data.is_null() && len != 0 {
            return Err(null_error());
        }
        // SAFETY: len bytes of input, without an implied terminating byte.
        let bytes = unsafe { slice(data, len) };
        if !sep.is_empty() {
            return Ok(
                file::from_text(py, bytes, d, usize::try_from(count).ok(), &sep)?.into_ptr(),
            );
        }
        if d.has_refs() {
            return Err(PyValueError::new_err(
                "Cannot create an object array from a string",
            ));
        }
        let item = d.itemsize();
        if item == 0 {
            return Err(PyValueError::new_err("zero-valued itemsize"));
        }
        if count < 0 && !len.is_multiple_of(item) {
            return Err(PyValueError::new_err(
                "string size must be a multiple of element size",
            ));
        }
        let n = usize::try_from(count).unwrap_or(len / item);
        if n > len / item {
            return Err(PyValueError::new_err(
                "string is smaller than requested size",
            ));
        }
        let a = ctors::allocate(
            py,
            d,
            &[n as isize],
            ctors::Layout::C,
            ctors::Options::default(),
        )?;
        if a.raw().nbytes() < n * item {
            return Err(PyValueError::new_err("array is smaller than the input"));
        }
        if n != 0 {
            // SAFETY: a fresh flat allocation and a checked source length.
            unsafe {
                a.data().copy_from_nonoverlapping(data, n * item);
            }
        }
        Ok(a.into_ptr())
    })
}

unsafe extern "C" fn from_buffer(buf: Object, dt: Object, count: isize, offset: isize) -> Object {
    if dt.is_null() {
        return null_mut();
    }
    boundary(null_mut(), |py| {
        let dt = take_descr(py, dt)?;
        let args = [
            object(py, buf)?,
            dt.into_any(),
            count.into_pyobject(py)?.into_any(),
            offset.into_pyobject(py)?.into_any(),
        ];
        Ok(creation::frombuffer(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn from_iter(iter: Object, dt: Object, count: isize) -> Object {
    if dt.is_null() {
        return null_mut();
    }
    boundary(null_mut(), |py| {
        let dt = take_descr(py, dt)?;
        let args = [
            object(py, iter)?,
            dt.into_any(),
            count.into_pyobject(py)?.into_any(),
        ];
        Ok(creation::fromiter(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn get_field(a: Object, dt: Object, offset: c_int) -> Object {
    boundary(null_mut(), |py| {
        let dt = take_descr(py, dt)?;
        Ok(array(py, a)?
            .call_method1("getfield", (dt, offset))?
            .into_ptr())
    })
}
unsafe extern "C" fn set_field(a: Object, dt: Object, offset: c_int, value: Object) -> c_int {
    boundary(-1, |py| {
        let dt = take_descr(py, dt)?;
        array(py, a)?.call_method1("setfield", (object(py, value)?, dt, offset))?;
        Ok(0)
    })
}
unsafe extern "C" fn resize(
    a: Object,
    dims: *const arrays::Dimensions,
    refcheck: c_int,
    _order: c_int,
) -> Object {
    boundary(null_mut(), |py| {
        // SAFETY: the caller provides the new shape and its length.
        let dims = unsafe { arrays::Dimensions::get(dims)? }.to_vec();
        if a.is_null() {
            return Err(null_error());
        }
        // SAFETY: the caller keeps the array alive for PyArray_Resize.
        // A new strong reference here would make the resize count the
        // adapter as another owner, even for a uniquely owned C array.
        let input = unsafe { Bound::ref_from_ptr(py, &a) };
        storage::resize(input.cast::<PyArray>()?, &dims, refcheck != 0)?;
        Ok(py.None().into_ptr())
    })
}
unsafe extern "C" fn dump(a: Object, file: Object, protocol: c_int) -> c_int {
    boundary(-1, |py| {
        let f = imported!(py, "._core._methods", "_dump")?;
        let (a, file) = (object(py, a)?, object(py, file)?);
        if protocol < 0 {
            f.call1((a, file))?;
        } else {
            f.call1((a, file, protocol))?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn dumps(a: Object, protocol: c_int) -> Object {
    boundary(null_mut(), |py| {
        let f = imported!(py, "._core._methods", "_dumps")?;
        let a = object(py, a)?;
        Ok(if protocol < 0 {
            f.call1((a,))?
        } else {
            f.call1((a, protocol))?
        }
        .into_ptr())
    })
}

unsafe extern "C" fn from_interface<const STRUCT: bool>(o: Object) -> Object {
    boundary(null_mut(), |py| {
        let o = object(py, o)?;
        let result = if STRUCT {
            interface::from_struct(&o)?
        } else {
            interface::from_interface(&o)?
        };
        Ok(result.map_or_else(|| py.NotImplemented().into_ptr(), Bound::into_ptr))
    })
}
unsafe extern "C" fn from_attr(o: Object, dt: Object, context: Object) -> Object {
    boundary(null_mut(), |py| {
        if !context.is_null() {
            return Err(PyRuntimeError::new_err("'context' must be NULL"));
        }
        let dt = (!dt.is_null()).then(|| descr(py, dt)).transpose()?;
        let result =
            ctors::from_array_method(&object(py, o)?, dt.as_ref(), CopyMode::IfNeeded, &mut false)?;
        Ok(result.map_or_else(|| py.NotImplemented().into_ptr(), Bound::into_ptr))
    })
}

/// The first dimension(s) of a two- or three-dimensional C array consist of
/// row pointers. One allocation holds all levels, followed by no data. The
/// returned ndarray keeps the element storage alive until PyArray_Free.
unsafe extern "C" fn as_c_array(
    obj: *mut Object,
    ptr: *mut Ptr,
    dims: *mut isize,
    nd: c_int,
    dt: Object,
) -> c_int {
    boundary(-1, |py| {
        let wanted = if dt.is_null() {
            ctors::Wanted::ANYTHING
        } else {
            ctors::Wanted::from(take_descr(py, dt)?.dtype())
        };
        if !(1..=3).contains(&nd) {
            return Err(PyValueError::new_err(
                "C arrays of only 1-3 dimensions available",
            ));
        }
        let nd = nd as usize;
        // SAFETY: obj points to an input object and receives the new array.
        let a = ctors::from_any(
            &object(py, unsafe { *obj })?,
            &wanted,
            nd,
            nd,
            ArrayFlags::CARRAY.into(),
        )?
        .0;
        let data = a.data();
        let block = if nd == 1 {
            data.cast()
        } else {
            let rows = a.dims()[0] as usize;
            let cols = if nd == 3 { a.dims()[1] as usize } else { 0 };
            let bytes = rows
                .checked_mul(1 + cols)
                .and_then(|n| n.checked_mul(size_of::<Ptr>()))
                .ok_or_else(|| PyMemoryError::new_err(()))?;
            // SAFETY: a row slot per i and a column slot per (i,j), with
            // the checked size above. All addresses belong to the array.
            unsafe {
                let table = ffi::PyMem_RawMalloc(bytes).cast::<Ptr>();
                if table.is_null() {
                    return Err(PyMemoryError::new_err(()));
                }
                for i in 0..rows {
                    let first = data.wrapping_offset((i as isize).wrapping_mul(a.strides()[0]));
                    if nd == 2 {
                        table.add(i).write(first.cast());
                    } else {
                        let line = table.add(rows + i * cols);
                        table.add(i).write(line.cast());
                        for j in 0..cols {
                            line.add(j).write(
                                first
                                    .wrapping_offset((j as isize).wrapping_mul(a.strides()[1]))
                                    .cast(),
                            );
                        }
                    }
                }
                table.cast()
            }
        };
        // SAFETY: the output addresses and nd dimensions are writable.
        unsafe {
            dims.copy_from_nonoverlapping(a.dims().as_ptr(), nd);
            ptr.write(block);
            obj.write(a.into_ptr());
        }
        Ok(0)
    })
}

unsafe extern "C" fn free_c_array(a: Object, ptr: Ptr) -> c_int {
    boundary(-1, |py| {
        let nd = array(py, a)?.ndim();
        if !(1..=3).contains(&nd) {
            return Ok(-1);
        }
        // SAFETY: pair with as_c_array above. Its first argument holds the
        // strong reference and only multidimensional arrays use a table.
        unsafe {
            if nd > 1 {
                ffi::PyMem_RawFree(ptr);
            }
            ffi::Py_DECREF(a);
        }
        Ok(0)
    })
}

#[repr(C)]
struct Chunk {
    head: ffi::PyObject,
    base: Object,
    ptr: Ptr,
    len: isize,
    flags: c_int,
}

unsafe extern "C" fn buffer_converter(obj: Object, out: *mut Chunk) -> c_int {
    boundary(0, |py| {
        let o = object(py, obj)?;
        // SAFETY: the caller supplies a writable PyArray_Chunk. Its base
        // pointer is borrowed, including for memoryview.obj. This legacy
        // converter releases the Py_buffer immediately by design.
        unsafe {
            (*out).ptr = null_mut();
            (*out).flags = ArrayFlags::BEHAVED.0;
            (*out).base = null_mut();
            if o.is_none() {
                return Ok(1);
            }
            let mut view = std::mem::zeroed::<ffi::Py_buffer>();
            let flags = ffi::PyBUF_ANY_CONTIGUOUS;
            if ffi::PyObject_GetBuffer(obj, &mut view, flags | ffi::PyBUF_WRITABLE) != 0 {
                ffi::PyErr_Clear();
                (*out).flags &= !ArrayFlags::WRITEABLE.0;
                if ffi::PyObject_GetBuffer(obj, &mut view, flags) != 0 {
                    return Err(PyErr::fetch(py));
                }
            }
            (*out).ptr = view.buf;
            (*out).len = view.len;
            ffi::PyBuffer_Release(&mut view);
            (*out).base = obj;
            if ffi::PyMemoryView_Check(obj) != 0 {
                let base = o.getattr("obj")?;
                if !base.is_none() {
                    (*out).base = base.as_ptr();
                }
            }
        }
        Ok(1)
    })
}
