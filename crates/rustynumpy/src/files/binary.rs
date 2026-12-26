//! Elements without a header: `fromfile`, `fromstring` and `tofile`
//! (`numpy/_core/src/multiarray/{ctors,convert}.c`).

use crate::args::options::options;
use crate::args::{Input, io_error};
use crate::error::Result;
use crate::lib::format;
use crate::strings::format_rows;
use crate::{Array, ArrayView, DType, Kind, Source, Target, calls, float64};
use rustynumpy_core::{DType as EngineDType, Error, ErrorKind, TypeNum};
use std::io::{self, Write};

options! {
    /// Options of [`np::fromfile`](crate::fromfile). The dtype can also be given directly.
    FromFile from dtype {
        /// `dtype=`: what the elements are, by default `np::float64`.
        dtype: dtype;
        /// `count=`: how many elements to read. By default all that there are.
        count: some_integer;
        /// `sep=`: the text between the numbers, if the file contains text. Spaces stand for any
        /// number of spaces, tabs and new lines.
        sep: into(String) = String::new();
        /// `offset=`: how many bytes to skip at the start of a file that does not contain text.
        offset: integer = 0;
    }
}

/// `np.fromfile(file, dtype, count, sep, offset)`: reads numbers that follow one another, with
/// nothing that says what they are.
///
/// ```
/// # use rustynumpy as np;
/// use np::FromFile;
/// // The two channels of a recording, after a header of 4 bytes.
/// let bytes = b"RIFF\x01\x00\x02\x00\x03\x00\x04\x00";
/// let samples = np::fromfile(bytes, FromFile::new().dtype("<i2").offset(4))?;
/// assert_eq!(samples.reshape((-1, 2))?, [[1, 2], [3, 4]]);
///
/// let text = b"1.5, 2, 3e2";
/// assert_eq!(np::fromfile(text, FromFile::new().sep(","))?, [1.5, 2.0, 300.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Bytes at the end that are fewer than an element are ignored. This reads what
/// [`tofile`](ArrayView::tofile) writes. [`np::save`](crate::save) and [`np::load`](crate::load)
/// also keep the dtype and the shape. A `&mut` of a reader is read up to the end, even if `count`
/// is smaller and there is text.
///
/// # Errors
/// If the file cannot be read, or has something else than numbers in its text.
#[track_caller]
pub fn fromfile(file: impl Source, options: impl Into<FromFile>) -> Result<Array> {
    let options = options.into();
    let dtype = options.dtype.get()?.cloned().unwrap_or(float64);
    if options.offset != 0 && !options.sep.is_empty() {
        return Err(Error::type_(
            "'offset' argument only permitted for binary files",
        ))?;
    }
    let count = options.count.and_then(|count| usize::try_from(count).ok());
    Ok(file.read_with(|mut input| match &options.sep[..] {
        "" => {
            input.skip(options.offset)?;
            read_binary(&mut input, &dtype, count)
        }
        sep => calls::from_text_stream(io::BufReader::new(input), &dtype, count, sep),
    })?)
}

fn read_binary(
    input: &mut Input<'_>,
    dtype: &DType,
    count: Option<usize>,
) -> rustynumpy_core::Result<Array> {
    let itemsize = dtype.itemsize();
    if dtype.engine().has_refs() {
        return Err(Error::value("Cannot read into object array"));
    }
    if itemsize == 0 {
        let count = count.map_or(-1, |count| count as isize);
        return Array::zeroed(&[count], dtype);
    }
    let known = input
        .remaining()
        .map(|len| (len / itemsize as u64) as usize);
    let count = match (known, count) {
        (Some(known), count) => known.min(count.unwrap_or(known)),
        (None, count) => {
            let len = count.unwrap_or(usize::MAX).saturating_mul(itemsize);
            let bytes = input.read_up_to(len)?;
            return array_of_bytes(&bytes, dtype);
        }
    };
    let mut array = Array::zeroed(&[count as isize], dtype)?;
    let found = {
        let mut elements = array.elements_mut()?;
        let place = calls::as_bytes_mut(&mut elements).expect("a new array without strings");
        input.read_full(place)?
    };
    match found / itemsize {
        found if found == count => Ok(array),
        // The file became shorter in the meantime.
        found => array_of_bytes(
            &calls::as_bytes(&array).expect("a new array")[..found * itemsize],
            dtype,
        ),
    }
}

/// The elements with these bytes. An incomplete one at the end is left out.
pub(crate) fn array_of_bytes(bytes: &[u8], dtype: &DType) -> rustynumpy_core::Result<Array> {
    let count = bytes.len() / dtype.itemsize();
    let mut array = Array::zeroed(&[count as isize], dtype)?;
    let mut elements = array.elements_mut()?;
    calls::as_bytes_mut(&mut elements)
        .expect("a new array without strings")
        .copy_from_slice(&bytes[..count * dtype.itemsize()]);
    drop(elements);
    Ok(array)
}

options! {
    /// Options of [`np::fromstring`](crate::fromstring). The dtype can also be given directly.
    FromString from dtype {
        /// `dtype=`: what the elements are, by default `np::float64`.
        dtype: dtype;
        /// `count=`: how many numbers to read. By default all that there are.
        count: some_integer;
    }
}

/// `np.fromstring(string, dtype, count, sep=sep)`: reads numbers from text.
///
/// `sep` is what stands between them. It has no default, so it comes before the options. Spaces
/// in it stand for any number of spaces, tabs and new lines.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::fromstring("1 2  3.5", " ", ())?, [1.0, 2.0, 3.5]);
/// assert_eq!(np::fromstring("1, 2, 3", ",", "i4")?, [1, 2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::loadtxt`](crate::loadtxt) reads tables.
///
/// # Errors
/// If there is something else than numbers in the text, or not as many as `count`.
#[track_caller]
pub fn fromstring(
    string: impl AsRef<[u8]>,
    sep: &str,
    options: impl Into<FromString>,
) -> Result<Array> {
    let options = options.into();
    if sep.is_empty() {
        return Err(Error::value(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ))?;
    }
    let dtype = options.dtype.get()?.cloned().unwrap_or(float64);
    let count = options.count.and_then(|count| usize::try_from(count).ok());
    Ok(calls::from_text(string.as_ref(), &dtype, count, sep)?)
}

options! {
    /// Options of [`tofile`](crate::ArrayView::tofile). The separator can also be given directly.
    ToFile from value(sep: &str) {
        /// `sep=`: writes text, with this between the elements.
        sep: into(String) = String::new();
        /// `format=`: how an element is written as text, like `"%.3f"`.
        format: into(String) = "%s".to_owned();
    }
}

/// # Files
impl ArrayView<'_> {
    /// `a.tofile(file, sep, format)`: writes the elements in C order, and nothing that says what
    /// they are. [`np::fromfile`](crate::fromfile) reads them.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut bytes = Vec::new();
    /// np::array([1, 2]).astype(">i2")?.tofile(&mut bytes, ())?;
    /// assert_eq!(bytes, [0, 1, 0, 2]);
    ///
    /// let mut text = Vec::new();
    /// np::array([[1.0, 2.5], [3.0, 4.0]]).tofile(&mut text, ", ")?;
    /// assert_eq!(text, b"1.0, 2.5, 3.0, 4.0");
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// [`np::save`](crate::save) also writes the dtype and the shape, and
    /// [`np::savetxt`](crate::savetxt) writes a table.
    ///
    /// # Errors
    /// If the file cannot be written.
    #[track_caller]
    pub fn tofile(&self, file: impl Target, options: impl Into<ToFile>) -> Result<()> {
        let ToFile { sep, format } = options.into();
        if sep.is_empty() {
            if self.raw().dtype.has_refs() {
                return Err(Error::new(
                    ErrorKind::Os,
                    "cannot write object arrays to a file in binary mode",
                ))?;
            }
            return Ok(file.write_with("", |out| format::write_elements(out, self))?);
        }
        Ok(file.write_with("", |out| write_text(out, self, &sep, &format))?)
    }
}

fn write_text(
    out: &mut dyn Write,
    array: &ArrayView<'_>,
    sep: &str,
    format: &str,
) -> rustynumpy_core::Result<()> {
    // The elements become numbers of Python, whose floats always have 64 bits.
    let double = match array.dtype().kind() {
        Kind::Float => Some(TypeNum::Double),
        Kind::Complex => Some(TypeNum::CDouble),
        _ => None,
    };
    let array = match double {
        Some(num) => array.cast_to(&EngineDType::builtin(num))?.0,
        None => array.clone(),
    };
    let format = if format.is_empty() { "%s" } else { format };
    let text = format_rows(format, vec![array.ravel()?])?.join(sep);
    out.write_all(text.as_bytes()).map_err(io_error)
}
