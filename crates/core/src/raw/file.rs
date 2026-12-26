//! `np.fromfile` and `np.fromstring` (`PyArray_FromFile`, `PyArray_FromString` and
//! `array_from_text` of `multiarray/ctors.c`, `array_fromfile` of
//! `multiarray/multiarraymodule.c`).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use rustynumpy_math::half;

use super::text::{self, Stop, Stream};
use crate::args::{Dims, Strides, c_strides};
use crate::array::{ArrayFlags, NdArray};
use crate::dtype::{DType, IntoDType, TypeNum};
use crate::element::{Element, c64};
use crate::error::{Error, ErrorKind, Result};
use crate::pytext::{ascii_strtod, repr_str};
use crate::{bail, err};

/// Options of [`fromfile_with`] and [`fromfile_from`].
#[derive(Clone, Debug)]
pub struct FromfileOpts {
    /// `float64` if there is none.
    pub dtype: Option<DType>,
    /// Number of elements; if it is negative, all that are left.
    pub count: isize,
    /// Text between the numbers of a text file, or empty for a binary file. A space stands
    /// for any amount of white space.
    pub sep: String,
    /// So many bytes are skipped first. Only for binary files.
    pub offset: i64,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FromfileOpts {
    fn default() -> Self {
        FromfileOpts { dtype: None, count: -1, sep: String::new(), offset: 0, __more: () }
    }
}

/// Read a binary file: `np.fromfile(file, dtype)`.
pub fn fromfile(file: impl AsRef<Path>, dtype: impl IntoDType) -> Result<NdArray> {
    let opts = FromfileOpts { dtype: Some(dtype.into_dtype()?), ..Default::default() };
    fromfile_with(file, &opts)
}

/// `np.fromfile(file, dtype, count, sep, offset)`
pub fn fromfile_with(file: impl AsRef<Path>, opts: &FromfileOpts) -> Result<NdArray> {
    check_options(opts)?;
    let path = file.as_ref();
    let mut file = File::open(path).map_err(|e| os_error(&e, Some(path)))?;
    // Python refuses directories when it opens them.
    if file.metadata().is_ok_and(|m| m.is_dir()) {
        bail!(Os, "[Errno 21] Is a directory: {}", quoted(path));
    }
    fromfile_from(&mut file, opts)
}

fn check_options(opts: &FromfileOpts) -> Result<()> {
    check_separator(&opts.sep)?;
    if opts.offset != 0 && !opts.sep.is_empty() {
        bail!(Type, "'offset' argument only permitted for binary files");
    }
    Ok(())
}

/// Python does not let NULs through to C.
pub(super) fn check_separator(sep: &str) -> Result<()> {
    if sep.contains('\0') { Err(err!(Value, "embedded null character")) } else { Ok(()) }
}

/// Like [`fromfile_with`], but read from the current position of an open file. Afterwards the
/// position is behind the last byte that was used.
///
/// ```
/// use std::io::Cursor;
/// use rustynumpy_core::raw::{FromfileOpts, fromfile_from};
/// let mut file = Cursor::new("1, 2,  3");
/// let opts = FromfileOpts { sep: ",".into(), count: 2, ..Default::default() };
/// assert_eq!(fromfile_from(&mut file, &opts)?.to_vec::<f64>()?, [1.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromfile_from(file: &mut (impl Read + Seek), opts: &FromfileOpts) -> Result<NdArray> {
    check_options(opts)?;
    // NumPy cannot read what has no position, like a pipe.
    file.stream_position().map_err(|_| err!(Os, "obtaining file position failed"))?;
    file.seek(SeekFrom::Current(opts.offset)).map_err(|e| os_error(&e, None))?;
    let dtype = &opts.dtype.clone().unwrap_or(DType::F64);
    if dtype.is_refcounted() {
        bail!(Value, "Cannot read into object array");
    }
    if dtype.itemsize() == 0 {
        return NdArray::zeros([length(opts.count as i64)?], dtype);
    }
    if opts.sep.is_empty() {
        return read_binary(file, dtype, opts.count);
    }
    let mut stream = Stream::new(&mut *file);
    let result = scan_text(&mut stream, dtype, opts.count, &opts.sep);
    let (unused, status) = stream.finish();
    status.map_err(|e| os_error(&e, None))?;
    if unused > 0 {
        file.seek(SeekFrom::Current(-(unused as i64))).map_err(|e| os_error(&e, None))?;
    }
    result
}

fn length(count: i64) -> Result<usize> {
    usize::try_from(count).map_err(|_| err!(Value, "negative dimensions are not allowed"))
}

/// `array_fromfile_binary`
fn read_binary(file: &mut (impl Read + Seek), dtype: &DType, count: isize) -> Result<NdArray> {
    let itemsize = dtype.itemsize();
    let count = if count >= 0 {
        count as i64
    } else {
        let left = || -> io::Result<i64> {
            let start = file.stream_position()?;
            let end = file.seek(SeekFrom::End(0))?;
            file.seek(SeekFrom::Start(start))?;
            Ok((end as i64).wrapping_sub(start as i64))
        }();
        left.map_err(|_| err!(Os, "could not seek in file"))? / itemsize as i64
    };
    let count = length(count)?;
    // Zeros, because `Read` must not see memory without a value.
    let mut out = NdArray::zeros([count], dtype)?;
    // SAFETY: a new array without references, which nobody else has access to.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.data_ptr(), out.nbytes()) };
    let mut len = 0;
    while len < bytes.len() {
        match file.read(&mut bytes[len..]) {
            Ok(0) => break,
            Ok(n) => len += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(os_error(&e, None)),
        }
    }
    let read = len / itemsize;
    if read < count {
        shorten(&mut out, read)?;
    }
    Ok(out)
}

/// Keep the first `len` rows of a new array.
fn shorten(a: &mut NdArray, len: usize) -> Result<()> {
    let mut shape: Vec<isize> = a.shape().iter().map(|&n| n as isize).collect();
    shape[0] = len as isize;
    a.resize_in_place(shape, false)
}

/// Options of [`fromstring_with`].
#[derive(Clone, Debug)]
pub struct FromstringOpts {
    /// `float64` if there is none.
    pub dtype: Option<DType>,
    /// Number of elements; if it is negative, all that there are.
    pub count: isize,
    /// Text between the numbers, which must not be empty. A space stands for any amount of
    /// white space.
    pub sep: String,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FromstringOpts {
    fn default() -> Self {
        FromstringOpts { dtype: None, count: -1, sep: String::new(), __more: () }
    }
}

/// Read numbers from text: `np.fromstring(string, dtype, sep=sep)`.
///
/// ```
/// use rustynumpy_core::raw::fromstring;
/// assert_eq!(fromstring("1, 2,3", "i4", ",")?.to_vec::<i32>()?, [1, 2, 3]);
/// assert!(fromstring("1 2 x", "i4", " ").is_err());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromstring(string: impl AsRef<[u8]>, dtype: impl IntoDType, sep: &str) -> Result<NdArray> {
    let dtype = Some(dtype.into_dtype()?);
    fromstring_with(string, &FromstringOpts { dtype, sep: sep.into(), ..Default::default() })
}

/// `np.fromstring(string, dtype, count, sep=sep)`
///
/// If there are fewer than `count` numbers, the rest of the array is zero.
pub fn fromstring_with(string: impl AsRef<[u8]>, opts: &FromstringOpts) -> Result<NdArray> {
    check_separator(&opts.sep)?;
    if opts.sep.is_empty() {
        bail!(Value, "The binary mode of fromstring is removed, use frombuffer instead");
    }
    let dtype = &opts.dtype.clone().unwrap_or(DType::F64);
    if dtype.is_refcounted() {
        bail!(Value, "Cannot create an object array from a string");
    }
    if dtype.itemsize() == 0 {
        bail!(Value, "zero-valued itemsize");
    }
    parse_text(string.as_ref(), dtype, opts.count, &opts.sep)
}

/// Read elements of `dtype` from a string with the functions that NumPy uses for them.
fn parse_text(string: &[u8], dtype: &DType, count: isize, sep: &str) -> Result<NdArray> {
    let sep = text::clean_separator(sep);
    let mut rest = string;
    macro_rules! read {
        ($parse:expr) => {{
            let parse = $parse;
            let next = |rest: &mut &[u8]| {
                let (value, len) = parse(rest);
                if len == 0 {
                    return Err(if rest.is_empty() { Stop::End } else { Stop::Unmatched });
                }
                *rest = &rest[len..];
                Ok(value)
            };
            let skip = |rest: &mut &[u8]| text::skip_separator(rest, &sep);
            collect(&mut rest, count, dtype, false, next, skip)
        }};
    }
    macro_rules! read_as {
        ($parse:path, $convert:expr) => {
            read!(|s: &[u8]| {
                let (value, len) = $parse(s);
                (($convert)(value), len)
            })
        };
    }
    match dtype.num() {
        TypeNum::Bool => read_as!(ascii_strtod, |v| v != 0.0),
        TypeNum::Byte => read_as!(text::py_signed, |v| v as i8),
        TypeNum::UByte => read_as!(text::py_unsigned, |v| v as u8),
        TypeNum::Short => read_as!(text::py_signed, |v| v as i16),
        TypeNum::UShort => read_as!(text::py_unsigned, |v| v as u16),
        TypeNum::Int => read_as!(text::py_signed, |v| v as i32),
        TypeNum::UInt => read_as!(text::py_unsigned, |v| v as u32),
        TypeNum::Long => read!(text::py_signed),
        TypeNum::ULong => read!(text::py_unsigned),
        TypeNum::LongLong | TypeNum::DateTime | TypeNum::TimeDelta => read!(text::c_signed),
        TypeNum::ULongLong => read!(text::c_unsigned),
        TypeNum::Half => read_as!(ascii_strtod, half::from_f64),
        TypeNum::Float => read_as!(ascii_strtod, |v| v as f32),
        TypeNum::Double => read!(ascii_strtod),
        TypeNum::LongDouble => read!(text::long_double),
        TypeNum::CFloat => {
            read_as!(text::complex, |v: crate::c128| c64::new(v.re as f32, v.im as f32))
        }
        TypeNum::CDouble => read!(text::complex),
        _ => bail!(Value, "don't know how to read character strings with that array type"),
    }
}

/// Read elements of `dtype` from a file with the functions that NumPy uses for them.
fn scan_text<R: Read>(
    file: &mut Stream<R>,
    dtype: &DType,
    count: isize,
    sep: &str,
) -> Result<NdArray> {
    let sep = text::clean_separator(sep);
    macro_rules! read {
        ($scan:ident, $convert:expr) => {{
            let next = |file: &mut Stream<R>| file.$scan().map($convert);
            collect(file, count, dtype, true, next, |file| file.skip_separator(&sep))
        }};
    }
    match dtype.num() {
        TypeNum::Bool => read!(float, |v| v != 0.0),
        TypeNum::Byte => read!(signed, |v| v as i8),
        TypeNum::UByte => read!(unsigned, |v| v as u8),
        TypeNum::Short => read!(signed, |v| v as i16),
        TypeNum::UShort => read!(unsigned, |v| v as u16),
        TypeNum::Int => read!(signed, |v| v as i32),
        TypeNum::UInt => read!(unsigned, |v| v as u32),
        TypeNum::Long | TypeNum::LongLong => read!(signed, |v| v),
        TypeNum::ULong | TypeNum::ULongLong => read!(unsigned, |v| v),
        TypeNum::Half => read!(float, half::from_f64),
        TypeNum::Float => read!(float, |v| v as f32),
        TypeNum::Double | TypeNum::LongDouble => read!(float, |v| v),
        TypeNum::CFloat => read!(complex, |v| c64::new(v.re as f32, v.im as f32)),
        TypeNum::CDouble => read!(complex, |v| v),
        _ => bail!(Value, "Unable to read character files of that array type"),
    }
}

/// `array_from_text`: read elements until there are `count`, or as many as there are if that
/// is negative.
///
/// With `shrink`, the array is as long as the number of elements that were found; otherwise it
/// has `count` elements in any case.
fn collect<S, T: Element + Send + Sync>(
    source: &mut S,
    count: isize,
    dtype: &DType,
    shrink: bool,
    mut next: impl FnMut(&mut S) -> Result<T, Stop>,
    mut skip: impl FnMut(&mut S) -> Result<(), Stop>,
) -> Result<NdArray> {
    let wanted = usize::try_from(count).ok();
    // Dtypes with the same memory as `T`: other names of it, dates, and other byte orders.
    let native = dtype.to_native();
    let mut fixed = wanted.map(|n| NdArray::zeros([n], &native)).transpose()?;
    let mut found: Vec<T> = Vec::new();
    let mut len = 0;
    let mut stop = None;
    while wanted.is_none_or(|n| len < n) {
        let value = match next(source) {
            Ok(value) => value,
            Err(why) => {
                stop = Some(why);
                break;
            }
        };
        match &fixed {
            // SAFETY: `len` is smaller than the length of the array.
            Some(out) => unsafe { T::write(out.data_ptr().add(len * size_of::<T>()), value) },
            None => {
                found.try_reserve(1).map_err(|_| err!(Memory, ""))?;
                found.push(value);
            }
        }
        len += 1;
        if let Err(why) = skip(source) {
            // There need not be a separator after the last element.
            stop = Some(if wanted == Some(len) { Stop::End } else { why });
            break;
        }
    }
    if stop == Some(Stop::Unmatched) {
        bail!(Value, "string or file could not be read to its end due to unmatched data");
    }
    let out = match fixed.take() {
        Some(mut out) => {
            if shrink && len < out.size() {
                shorten(&mut out, len)?;
            }
            out
        }
        None => {
            found.shrink_to_fit();
            NdArray::from_vec(found)
        }
    };
    // NumPy leaves the numbers in native byte order in any case, so that they are wrong.
    let out = if dtype.is_native() { out } else { out.byteswap(true)? };
    let shape = Dims::from_slice(out.shape());
    let strides = if wanted.is_none() {
        c_strides(&shape, dtype.itemsize())
    } else {
        Strides::from_slice(out.strides())
    };
    // SAFETY: `T` is what elements of `dtype` consist of but for the byte order, and nobody
    // else has the array.
    let mut out = unsafe {
        let (storage, data) = (out.storage().clone(), out.data_ptr());
        NdArray::from_raw_parts(storage, data, dtype.clone(), shape, strides, true)
    };
    out.set_flag(ArrayFlags::OWNDATA, true);
    Ok(out)
}

/// The exception that Python raises for a failed system call.
pub(super) fn os_error(e: &io::Error, path: Option<&Path>) -> Error {
    let kind = match e.kind() {
        io::ErrorKind::NotFound => ErrorKind::FileNotFound,
        _ => ErrorKind::Os,
    };
    let (number, text) = match (e.raw_os_error(), e.kind()) {
        (Some(number), _) => {
            let text = e.to_string();
            (number, text.strip_suffix(&format!(" (os error {number})")).unwrap_or(&text).into())
        }
        // Rust finds the NUL in the name before the system sees it.
        (None, io::ErrorKind::InvalidInput) if path.is_some() => {
            return err!(Value, "embedded null byte");
        }
        // Not from the system, for example from a `Cursor`.
        (None, io::ErrorKind::InvalidInput) => (22, "Invalid argument".to_owned()),
        (None, _) => return Error::new(kind, e.to_string()),
    };
    let path = path.map(|p| format!(": {}", quoted(p))).unwrap_or_default();
    Error::new(kind, format!("[Errno {number}] {text}{path}"))
}

/// `repr(path)`. Bytes that are no text are surrogates in Python.
fn quoted(path: &Path) -> String {
    let mut text = Vec::new();
    for part in path.as_os_str().as_encoded_bytes().utf8_chunks() {
        text.extend(part.valid().chars().map(u32::from));
        text.extend(part.invalid().iter().map(|&b| 0xdc00 + u32::from(b)));
    }
    repr_str(&text)
}
