//! Reading and writing below Python's file objects (`npy_PyFile_Dup2` and its companions in
//! `_core/include/numpy/npy_3kcompat.h`).

use std::ffi::c_int;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{FromRawFd, IntoRawFd};

use pyo3::exceptions::PyOSError;
use pyo3::ffi;
use pyo3::prelude::*;

use super::call::Object;

/// The file behind a Python file object, at the position of the object.
///
/// Call [`Raw::finish`] when done, or the object will be confused about its position.
pub struct Raw<'a, 'py> {
    pub file: File,
    object: &'a Object<'py>,
    /// Where the descriptor was; `None` for pipes and the like, which have no position.
    original: Option<u64>,
}

/// Can the object do without a position? Only files without buffer can.
fn is_unbuffered(object: &Object<'_>) -> PyResult<bool> {
    object.is_instance(&object.py().import("io")?.getattr("RawIOBase")?)
}

/// The raw file is another one than the object has, but they share one position. `writes` is what
/// it is for.
fn duplicate(object: &Object<'_>, writes: bool) -> PyResult<File> {
    let py = object.py();
    // SAFETY: a valid object.
    let fd = unsafe { ffi::PyObject_AsFileDescriptor(object.as_ptr()) };
    if fd == -1 {
        return Err(PyErr::fetch(py));
    }
    // Python's function, which other code can have replaced, is the one that NumPy calls.
    let os = py.import("os")?;
    let copy = os.call_method1("dup", (fd,))?;
    // SAFETY: valid objects.
    let copy = unsafe { ffi::PyNumber_AsSsize_t(copy.as_ptr(), ffi::PyExc_OSError) };
    if copy == -1
        && let Some(error) = PyErr::take(py)
    {
        return Err(error);
    }
    let Ok(copy) = c_int::try_from(copy) else {
        return Err(PyOSError::new_err("Getting an 'int' from os.dup() failed"));
    };
    if copy >= 0 {
        // SAFETY: a new descriptor that nobody else closes. If it is none, all calls fail.
        let mut file = unsafe { File::from_raw_fd(copy) };
        // Even without any data these fail for a file of the wrong mode.
        let works = if writes { file.write(&[]) } else { file.read(&mut []) };
        if works.is_ok() {
            return Ok(file);
        }
        // Python closes it.
        let _ = file.into_raw_fd();
    }
    if let Err(error) = os.call_method1("close", (copy,)) {
        error.write_unraisable(py, None);
    }
    Err(PyOSError::new_err(
        "Getting a FILE* from a Python file object via _fdopen failed. If you built NumPy, you \
         probably linked with the wrong debug/release runtime",
    ))
}

impl<'a, 'py> Raw<'a, 'py> {
    /// `writes`: the file is for writing, else for reading.
    pub fn open(object: &'a Object<'py>, writes: bool) -> PyResult<Self> {
        object.call_method0("flush")?;
        let mut file = duplicate(object, writes)?;
        let Ok(original) = file.stream_position() else {
            if is_unbuffered(object)? {
                return Ok(Raw { file, object, original: None });
            }
            return Err(PyOSError::new_err("obtaining file position failed"));
        };
        let position: i64 = object.call_method0("tell")?.extract()?;
        let start = u64::try_from(position).map(SeekFrom::Start);
        if !start.is_ok_and(|start| file.seek(start).is_ok()) {
            return Err(PyOSError::new_err("seeking file failed"));
        }
        Ok(Raw { file, object, original: Some(original) })
    }

    /// Move the file object to where the file is now.
    pub fn finish(mut self) -> PyResult<()> {
        let position = self.file.stream_position();
        // Both descriptors share one position, and the object expects to find the old one.
        let restored = self.original.is_some_and(|at| self.file.seek(SeekFrom::Start(at)).is_ok());
        if !restored {
            return match is_unbuffered(self.object)? {
                true => Ok(()),
                false => Err(PyOSError::new_err("seeking file failed")),
            };
        }
        let position =
            position.map_err(|_| PyOSError::new_err("obtaining file position failed"))?;
        self.object.call_method1("seek", (position, 0)).map(drop)
    }
}

/// The result of an action and that of cleaning up after it. If both failed, the error of the
/// cleanup is raised, with the other one as its context (`npy_PyErr_ChainExceptions`).
pub fn chain<T>(py: Python<'_>, result: PyResult<T>, cleanup: PyResult<()>) -> PyResult<T> {
    match (result, cleanup) {
        (Err(first), Err(second)) => {
            // SAFETY: valid exceptions; the call takes over the reference to the first.
            unsafe {
                ffi::PyException_SetContext(
                    second.value(py).as_ptr(),
                    first.into_value(py).into_ptr(),
                );
            }
            Err(second)
        }
        (result, Ok(())) => result,
        (Ok(_), Err(error)) => Err(error),
    }
}
