//! Arrays in files and in text: `tofile`, `fromfile` and `fromstring` (`convert.c`,
//! `ctors.c`, `npy_3kcompat.h`).

use super::ctors::{Layout, Options, allocate};
use super::element;
use super::pickle::pickles_as_list;
use super::storage::resize;
use crate::descr::construct::optional_descr;
use crate::function_override::honour_like;
use crate::prelude::*;
use crate::support::convert::{parsed_ssize, text_arg, text_or_buffer};
use crate::support::detach_if;
use libc::{FILE, SEEK_CUR, SEEK_END, SEEK_SET};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use rustynumpy_core::format::error::Error as TextError;
use rustynumpy_core::format::parse::fromstring::{
    LongLong, NativeLongDouble, TextNumber, ULongLong, from_file, from_string,
};
use rustynumpy_core::format::parse::numpyos::ByteStream;
use rustynumpy_core::math::{c64, c128, f16};
use std::cell::Cell;
use std::ffi::{CStr, c_int, c_long, c_ulong};
use std::ptr::null_mut;

#[cfg(not(windows))]
use crate::support::convert::parsed_long as parsed_offset;
#[cfg(windows)]
use crate::support::convert::parsed_long_long as parsed_offset;
#[cfg(windows)]
use large_files::{fseeko, ftello, lseek, off_t};
#[cfg(not(windows))]
use libc::{fseeko, ftello, lseek, off_t};

/// What the functions for positions beyond 2 GB are called on Windows.
#[cfg(windows)]
mod large_files {
    use super::{FILE, c_int};

    #[expect(non_camel_case_types, reason = "its name everywhere else")]
    pub type off_t = i64;

    unsafe extern "C" {
        #[link_name = "_fseeki64"]
        pub fn fseeko(stream: *mut FILE, offset: off_t, origin: c_int) -> c_int;
        #[link_name = "_ftelli64"]
        pub fn ftello(stream: *mut FILE) -> off_t;
        #[link_name = "_lseeki64"]
        pub fn lseek(fd: c_int, offset: off_t, origin: c_int) -> off_t;
    }
}

/// A C stream of its own for the file behind a Python file object. The Python object
/// does not notice what happens to it before [`close`](Self::close).
struct Stream<'py> {
    file: Obj<'py>,
    handle: Cell<*mut FILE>,
    owned: bool,
    /// The position of the file descriptor before anything happened.
    start: off_t,
}

/// The file descriptor of a Python file object.
fn descriptor(file: &Obj<'_>) -> PyResult<c_int> {
    // SAFETY: a plain call.
    match unsafe { ffi::PyObject_AsFileDescriptor(file.as_ptr()) } {
        -1 => Err(PyErr::fetch(file.py())),
        fd => Ok(fd),
    }
}

/// File objects without a buffer need not have a position.
fn is_unbuffered(file: &Obj<'_>) -> PyResult<bool> {
    file.is_instance(imported_from!(file.py(), "io", "RawIOBase")?)
}

impl<'py> Stream<'py> {
    /// `npy_PyFile_Dup2`
    fn open(file: &Obj<'py>, mode: &CStr) -> PyResult<Stream<'py>> {
        let py = file.py();
        // What Python has not written yet comes first.
        file.call_method0(intern!(py, "flush"))?;
        let fd = descriptor(file)?;
        let os = py.import("os")?;
        let copy = os.call_method1("dup", (fd,))?;
        // SAFETY: a plain call.
        let copy = unsafe { ffi::PyNumber_AsSsize_t(copy.as_ptr(), ffi::PyExc_OSError) };
        if copy == -1
            && let Some(err) = PyErr::take(py)
        {
            return Err(err);
        }
        let Ok(copy) = c_int::try_from(copy) else {
            return Err(PyOSError::new_err("Getting an 'int' from os.dup() failed"));
        };
        // SAFETY: the stream takes over the new descriptor.
        let handle = unsafe { libc::fdopen(copy, mode.as_ptr()) };
        if handle.is_null() {
            if let Err(err) = os.call_method1("close", (copy,)) {
                err.write_unraisable(py, None);
            }
            return Err(PyOSError::new_err(
                "Getting a FILE* from a Python file object via _fdopen failed. If you built NumPy, you \
                 probably linked with the wrong debug/release runtime",
            ));
        }
        // SAFETY: an open stream.
        let start = unsafe { ftello(handle) };
        let stream = Stream {
            file: file.clone(),
            handle: Cell::new(handle),
            owned: true,
            start,
        };
        if start == -1 {
            return match is_unbuffered(file)? {
                true => Ok(stream),
                false => Err(PyOSError::new_err("obtaining file position failed")),
            };
        }
        let position: off_t = file.call_method0(intern!(py, "tell"))?.extract()?;
        if !stream.seek(position, SEEK_SET) {
            return Err(PyOSError::new_err("seeking file failed"));
        }
        Ok(stream)
    }

    fn seek(&self, offset: off_t, origin: c_int) -> bool {
        // SAFETY: an open stream.
        unsafe { fseeko(self.handle.get(), offset, origin) == 0 }
    }

    /// The position in the file, if it has one.
    fn position(&self) -> Option<off_t> {
        // SAFETY: an open stream.
        let position = unsafe { ftello(self.handle.get()) };
        (position != -1).then_some(position)
    }

    /// Moves the Python file object to where the stream is
    /// (`npy_PyFile_DupClose2`).
    fn close(self) -> PyResult<()> {
        let position = self.position();
        // SAFETY: an open stream that is not used again.
        unsafe { libc::fclose(self.handle.replace(null_mut())) };
        // Python expects its descriptor to be where it was before.
        let fd = descriptor(&self.file)?;
        // SAFETY: a plain call.
        if unsafe { lseek(fd, self.start, SEEK_SET) } == -1 {
            return match is_unbuffered(&self.file)? {
                true => Ok(()),
                false => Err(PyOSError::new_err("seeking file failed")),
            };
        }
        let position =
            position.ok_or_else(|| PyOSError::new_err("obtaining file position failed"))?;
        self.file
            .call_method1(intern!(self.file.py(), "seek"), (position, 0))?;
        Ok(())
    }

    /// `size` items of `itemsize` bytes. Returns how many were read.
    ///
    /// # Safety
    /// There must be room for them.
    unsafe fn read(&self, data: *mut u8, itemsize: usize, size: usize) -> usize {
        // SAFETY: guaranteed by the caller.
        unsafe { libc::fread(data.cast(), itemsize, size, self.handle.get()) }
    }

    /// Returns how many items were written.
    fn write(&self, bytes: &[u8], itemsize: usize) -> usize {
        // SAFETY: a valid slice.
        unsafe {
            libc::fwrite(
                bytes.as_ptr().cast(),
                itemsize,
                bytes.len() / itemsize,
                self.handle.get(),
            )
        }
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        let handle = self.handle.get();
        if self.owned && !handle.is_null() {
            // SAFETY: an open stream that is not used again.
            unsafe { libc::fclose(handle) };
        }
    }
}

/// Reads single bytes from a stream.
pub(crate) struct Bytes(pub(crate) *mut FILE);

impl ByteStream for Bytes {
    fn getc(&mut self) -> Option<u8> {
        // SAFETY: an open stream. `EOF` is negative.
        u8::try_from(unsafe { libc::fgetc(self.0) }).ok()
    }

    fn ungetc(&mut self, byte: u8) {
        // SAFETY: an open stream.
        unsafe { libc::ungetc(byte.into(), self.0) };
    }
}

/// The result of an operation and of the clean-up after it
/// (`npy_PyErr_ChainExceptions`).
fn chain<T>(py: Python<'_>, result: PyResult<T>, cleanup: PyResult<()>) -> PyResult<T> {
    match (result, cleanup) {
        (result, Ok(())) => result,
        (Ok(_), Err(err)) => Err(err),
        (Err(first), Err(second)) => {
            // SAFETY: takes over the reference to the first exception.
            unsafe {
                ffi::PyException_SetContext(
                    second.value(py).as_ptr(),
                    first.into_value(py).into_ptr(),
                )
            };
            Err(second)
        }
    }
}

/// Calls `action` with a stream for a file, which may be given by its name.
fn with_stream<'py, T>(
    file: &Obj<'py>,
    mode: &CStr,
    action: impl FnOnce(&Stream<'py>) -> PyResult<T>,
) -> PyResult<T> {
    let py = file.py();
    let use_file = |file: &Obj<'py>| {
        let stream = Stream::open(file, mode)?;
        let result = action(&stream);
        chain(py, result, stream.close())
    };
    if !file.is_instance_of::<PyBytes>() && !file.is_instance_of::<PyString>() {
        return use_file(file);
    }
    let file =
        imported_from!(py, "builtins", "open")?.call1((file, mode.to_str().expect("ASCII")))?;
    let result = use_file(&file);
    chain(
        py,
        result,
        file.call_method0(intern!(py, "close")).map(drop),
    )
}

/// The name of a file that is given as path object (`NpyPath_PathlikeToFspath`).
fn fspath<'py>(file: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = file.py();
    if file.is_instance(imported_from!(py, "os", "PathLike")?)? {
        imported_from!(py, "os", "fspath")?.call1((file,))
    } else {
        Ok(file.clone())
    }
}

/// An argument with the format `s` that is empty by default.
fn optional_text<'a>(obj: Option<&'a Obj<'_>>, func: &str, position: usize) -> PyResult<&'a str> {
    obj.map_or(Ok(""), |obj| text_arg(obj, func, position))
}

/// `ndarray.tofile(file, sep="", format="%s")`
pub fn tofile<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (file, sep, format) = args.parse_c_with(
        "tofile",
        ["file"],
        ["sep", "format"],
        |[file], [sep, format]| {
            let (file, sep) = (file?, optional_text(sep, "tofile", 2)?);
            Ok((file, sep, optional_text(format, "tofile", 3)?))
        },
    )?;
    with_stream(&fspath(file)?, c"wb", |stream| match sep {
        "" => write_binary(slf, stream),
        _ => write_text(slf, stream, sep, format),
    })?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// Finds out early if there is no room for a large file (`npy_fallocate`).
#[cfg(target_os = "linux")]
fn allocate_file(stream: &Stream<'_>, nbytes: usize) -> PyResult<()> {
    if nbytes < 16 * 1024 * 1024 {
        return Ok(());
    }
    let handle = stream.handle.get();
    // SAFETY: an open stream.
    let (failed, offset) = unsafe {
        libc::fflush(handle);
        let offset = ftello(handle);
        (
            libc::fallocate(
                libc::fileno(handle),
                libc::FALLOC_FL_KEEP_SIZE,
                offset,
                nbytes as off_t,
            ) == -1,
            offset,
        )
    };
    // Not all file systems can do that.
    if failed && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOSPC) {
        return Err(PyOSError::new_err(format!(
            "Not enough free space to write {nbytes} bytes after offset {offset}"
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn allocate_file(_: &Stream<'_>, _: usize) -> PyResult<()> {
    Ok(())
}

fn write_binary(array: &Arr<'_>, stream: &Stream<'_>) -> PyResult<()> {
    let py = array.py();
    if pickles_as_list(array.dtype()) {
        return Err(PyOSError::new_err(
            "cannot write object arrays to a file in binary mode",
        ));
    }
    let (size, itemsize) = (array.size(), array.itemsize());
    if itemsize == 0 || size == 0 {
        return Ok(());
    }
    allocate_file(stream, size * itemsize)?;
    if array.flags().contains(ArrayFlags::C_CONTIGUOUS) {
        // SAFETY: the array is contiguous.
        let bytes = unsafe { std::slice::from_raw_parts(array.data(), size * itemsize) };
        let written = detach_if(py, true, || stream.write(bytes, itemsize));
        if written < size {
            return Err(PyOSError::new_err(format!(
                "{size} requested and {written} written"
            )));
        }
        return Ok(());
    }
    let mut index = 0;
    element::for_each(&array.raw(), |item| {
        // SAFETY: the address of an element.
        let bytes = unsafe { std::slice::from_raw_parts(item, itemsize) };
        if stream.write(bytes, itemsize) < 1 {
            return Err(PyOSError::new_err(format!(
                "problem writing element {index} to file"
            )));
        }
        index += 1;
        Ok(())
    })
}

fn write_text(array: &Arr<'_>, stream: &Stream<'_>, sep: &str, format: &str) -> PyResult<()> {
    let py = array.py();
    let format = (!format.is_empty()).then(|| PyString::new(py, format));
    let mut index = 0;
    element::for_each(&array.raw(), |item| {
        if index > 0 && stream.write(sep.as_bytes(), 1) < sep.len() {
            return Err(PyOSError::new_err("problem writing separator to file"));
        }
        // SAFETY: the address of an element.
        let item = unsafe { element::getitem_of(py, array.dtype(), item, Some(array))? };
        let text = match &format {
            None => item.str()?,
            Some(format) => format.rem((item,))?.cast_into()?,
        };
        // SAFETY: returns a new reference or fails.
        let text = unsafe {
            let bytes = ffi::PyUnicode_AsASCIIString(text.as_ptr());
            Bound::from_owned_ptr_or_err(py, bytes)?.cast_into_unchecked::<PyBytes>()
        };
        let bytes = text.as_bytes();
        if !bytes.is_empty() && stream.write(bytes, 1) < bytes.len() {
            return Err(PyOSError::new_err(format!(
                "problem writing element {index} to file"
            )));
        }
        index += 1;
        Ok(())
    })
}

/// Reads numbers from text.
trait Source {
    fn read<T: TextNumber>(
        &mut self,
        separator: &[u8],
        count: Option<usize>,
    ) -> Result<Vec<T>, TextError>;
}

impl Source for &[u8] {
    fn read<T: TextNumber>(
        &mut self,
        separator: &[u8],
        count: Option<usize>,
    ) -> Result<Vec<T>, TextError> {
        from_string(self, separator, count)
    }
}

impl Source for Bytes {
    fn read<T: TextNumber>(
        &mut self,
        separator: &[u8],
        count: Option<usize>,
    ) -> Result<Vec<T>, TextError> {
        from_file(self, separator, count)
    }
}

/// `array_from_text`. If there are fewer numbers than requested, the rest of the
/// array is zero.
///
/// Like in NumPy, the numbers are in native byte order, whatever the dtype says.
fn read_text<'py>(
    py: Python<'py>,
    mut source: impl Source,
    dtype: &DType,
    count: Option<usize>,
    separator: &str,
) -> PyResult<(Arr<'py>, usize)> {
    macro_rules! read {
        ($type:ty) => {{
            let separator = separator.as_bytes();
            let items = detach_if(py, true, || source.read::<$type>(separator, count));
            let items = items.map_err(|err| PyValueError::new_err(err.message().to_string()))?;
            let size = count.unwrap_or(items.len()) as isize;
            // With no count, NumPy shrinks a nonempty allocation to
            // fit. Empty text keeps the stride of that original buffer,
            // unlike an explicit count of zero.
            let shrink = count.is_none() && size == 0;
            let array = allocate(
                py,
                dtype,
                &[if shrink { 1 } else { size }],
                Layout::C,
                Options {
                    zeroed: true,
                    ..Options::default()
                },
            )?;
            if shrink {
                resize(&array, &[0], false)?;
            }
            debug_assert_eq!(size_of::<$type>(), dtype.itemsize());
            // SAFETY: the types have the same representation, and the array is
            // contiguous, although it need not be aligned.
            unsafe {
                let bytes = items.len() * size_of::<$type>();
                std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), array.data(), bytes);
            }
            Ok((array, items.len()))
        }};
    }
    match dtype.num() {
        TypeNum::Bool => read!(bool),
        TypeNum::Byte => read!(i8),
        TypeNum::UByte => read!(u8),
        TypeNum::Short => read!(i16),
        TypeNum::UShort => read!(u16),
        TypeNum::Int => read!(i32),
        TypeNum::UInt => read!(u32),
        TypeNum::Long => read!(c_long),
        TypeNum::ULong => read!(c_ulong),
        TypeNum::LongLong | TypeNum::Datetime | TypeNum::Timedelta => read!(LongLong),
        TypeNum::ULongLong => read!(ULongLong),
        TypeNum::Half => read!(f16),
        TypeNum::Float => read!(f32),
        TypeNum::Double => read!(f64),
        TypeNum::LongDouble => read!(NativeLongDouble),
        TypeNum::CFloat => read!(c64),
        TypeNum::CDouble => read!(c128),
        _ => unreachable!("the caller has checked the dtype"),
    }
}

/// Whether there is a syntax for the elements. Times are only read from strings.
fn has_text(dtype: &DType, times: bool) -> bool {
    (dtype.num().is_number() && dtype.num() != TypeNum::CLongDouble)
        || dtype.num() == TypeNum::Bool
        || (times && dtype.num().is_datetime())
}

/// `np.fromstring(string, dtype=float, count=-1, *, sep, like=None)`
pub fn fromstring<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (text, descr, count, sep, like) = args.parse_c_with(
        "fromstring",
        ["string"],
        ["dtype", "count", "sep", "$like"],
        |[string], [dtype, count, sep, like]| {
            Ok((
                text_or_buffer(string?, "fromstring", 1)?,
                optional_descr(dtype)?,
                count.map_or(Ok(-1), parsed_ssize)?,
                optional_text(sep, "fromstring", 4)?,
                like,
            ))
        },
    )?;
    honour_like!("fromstring", like, args);
    if sep.is_empty() {
        return Err(PyValueError::new_err(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ));
    }
    let descr = descr.unwrap_or_else(|| PyDescr::builtin(py, TypeNum::Double));
    let count = usize::try_from(count).ok();
    Ok(from_text(py, text.bytes(), descr.dtype(), count, sep)?.into_any())
}

/// Reads numbers with a separator between them (`PyArray_FromString`).
pub fn from_text<'py>(
    py: Python<'py>,
    text: &[u8],
    dtype: &DType,
    count: Option<usize>,
    separator: &str,
) -> PyResult<Arr<'py>> {
    if dtype.has_refs() {
        return Err(PyValueError::new_err(
            "Cannot create an object array from a string",
        ));
    }
    if dtype.itemsize() == 0 {
        return Err(PyValueError::new_err("zero-valued itemsize"));
    }
    if !has_text(dtype, true) {
        return Err(PyValueError::new_err(
            "don't know how to read character strings with that array type",
        ));
    }
    Ok(read_text(py, text, dtype, count, separator)?.0)
}

/// `np.fromfile(file, dtype=float, count=-1, sep="", offset=0, *, like=None)`
pub fn fromfile<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (file, descr, count, sep, offset, like) = args.parse_c_with(
        "fromfile",
        ["file"],
        ["dtype", "count", "sep", "offset", "$like"],
        |[file], [dtype, count, sep, offset, like]| {
            Ok((
                file?,
                optional_descr(dtype)?,
                count.map_or(Ok(-1), parsed_ssize)?,
                optional_text(sep, "fromfile", 4)?,
                offset.map_or(Ok(0), parsed_offset)?,
                like,
            ))
        },
    )?;
    honour_like!("fromfile", like, args);
    let file = fspath(file)?;
    if offset != 0 && !sep.is_empty() {
        return Err(PyTypeError::new_err(
            "'offset' argument only permitted for binary files",
        ));
    }
    let descr = descr.unwrap_or_else(|| PyDescr::builtin(py, TypeNum::Double));
    let array = with_stream(&file, c"rb", |stream| {
        if !stream.seek(offset, SEEK_CUR) {
            // SAFETY: sets an exception for the error of the call before.
            unsafe { ffi::PyErr_SetFromErrno(ffi::PyExc_OSError) };
            return Err(PyErr::fetch(py));
        }
        read_file(py, stream, descr.dtype(), count, sep)
    })?;
    Ok(array.into_any())
}

/// `PyArray_FromFile`
fn read_file<'py>(
    py: Python<'py>,
    stream: &Stream<'py>,
    dtype: &DType,
    count: isize,
    sep: &str,
) -> PyResult<Arr<'py>> {
    if dtype.has_refs() {
        return Err(PyValueError::new_err("Cannot read into object array"));
    }
    if dtype.itemsize() == 0 {
        let options = Options {
            allow_empty_string: true,
            ..Options::default()
        };
        return allocate(py, dtype, &[count], Layout::C, options);
    }
    let requested = usize::try_from(count).ok();
    let (array, found) = if sep.is_empty() {
        read_binary(py, stream, dtype, requested)?
    } else if has_text(dtype, false) {
        read_text(py, Bytes(stream.handle.get()), dtype, requested, sep)?
    } else {
        return Err(PyValueError::new_err(
            "Unable to read character files of that array type",
        ));
    };
    // NumPy keeps the rest of the array, which has no contents, if the size of the file was wrong.
    if (found as isize) < array.dims()[0] {
        let mut shape = Dims::from_slice(array.dims());
        shape[0] = found as isize;
        resize(&array, &shape, false)?;
    }
    Ok(array)
}

/// `array_fromfile_binary`
fn read_binary<'py>(
    py: Python<'py>,
    stream: &Stream<'py>,
    dtype: &DType,
    count: Option<usize>,
) -> PyResult<(Arr<'py>, usize)> {
    let itemsize = dtype.itemsize();
    let count = match count {
        Some(count) => count as isize,
        None => {
            let remaining = || {
                let start = stream.position()?;
                let end = stream.seek(0, SEEK_END).then(|| stream.position())??;
                stream.seek(start, SEEK_SET).then_some(end - start)
            };
            let remaining =
                remaining().ok_or_else(|| PyOSError::new_err("could not seek in file"))?;
            // Negative, and an error, if the position is behind the end.
            (remaining / itemsize as off_t) as isize
        }
    };
    if dtype.check_storage().is_err() {
        // A padded zero-byte subarray expands to an empty result. The
        // declared bytes are file padding, never writable array memory.
        let total = rustynumpy_core::alloc::allocation_size(&[count], itemsize).or_raise()?;
        let (base, inner) = super::ctors::undecorate(dtype);
        let mut shape = Dims::from_slice(&[count]);
        shape.extend_from_slice(&inner);
        let opts = Options {
            allow_empty_string: true,
            ..Options::default()
        };
        let array = allocate(py, &base, &shape, Layout::C, opts)?;
        if array.raw().nbytes() != 0 {
            return Err(PyValueError::new_err("invalid padded subarray"));
        }
        let found = detach_if(py, true, || {
            let mut buf = [0u8; 8192];
            let mut consumed = 0;
            while consumed < total {
                let want = buf.len().min(total - consumed);
                // SAFETY: read at most the size of the scratch buffer.
                let got = unsafe { stream.read(buf.as_mut_ptr(), 1, want) };
                consumed += got;
                if got < want {
                    break;
                }
            }
            consumed / itemsize
        });
        return Ok((array, found));
    }
    let array = allocate(py, dtype, &[count], Layout::C, Options::default())?;
    let (data, count) = (array.data(), count as usize);
    if count > array.raw().nbytes() / itemsize {
        return Err(PyValueError::new_err("array is smaller than the input"));
    }
    // SAFETY: a new array of this size.
    let found = detach_if(py, true, || unsafe { stream.read(data, itemsize, count) });
    Ok((array, found))
}

/// The C API borrows the FILE at its current offset. Unlike a stream from a
/// Python file, it needs neither descriptor duplication nor a closing seek.
unsafe fn borrowed(py: Python<'_>, handle: *mut FILE) -> Stream<'_> {
    Stream {
        file: py.None().into_bound(py),
        handle: Cell::new(handle),
        owned: false,
        start: 0,
    }
}

/// # Safety
/// The caller supplies a readable FILE for the duration of the call.
pub(crate) unsafe fn read_stream<'py>(
    py: Python<'py>,
    handle: *mut FILE,
    dtype: &DType,
    count: isize,
    sep: &str,
) -> PyResult<Arr<'py>> {
    // SAFETY: the C caller keeps the stream open.
    read_file(py, &unsafe { borrowed(py, handle) }, dtype, count, sep)
}

/// # Safety
/// The caller supplies a writable FILE for the duration of the call.
pub(crate) unsafe fn write_stream(
    a: &Arr<'_>,
    handle: *mut FILE,
    sep: &str,
    format: &str,
) -> PyResult<()> {
    // SAFETY: the C caller keeps the stream open.
    let stream = unsafe { borrowed(a.py(), handle) };
    if sep.is_empty() {
        write_binary(a, &stream)
    } else {
        write_text(a, &stream, sep, format)
    }
}
