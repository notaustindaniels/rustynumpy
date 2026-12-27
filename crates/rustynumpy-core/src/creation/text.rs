//! Numbers from text (`array_from_text`, `PyArray_FromString`, `PyArray_FromFile`).

use crate::alloc::Allocated;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::format::error::Error as TextError;
use crate::format::parse::fromstring::{
    LongLong, NativeLongDouble, TextNumber, ULongLong, from_file, from_string,
};
use crate::format::parse::numpyos::ByteStream;
use crate::math::{c64, c128, f16};
use std::ffi::{c_long, c_ulong};

/// Reads numbers from a string (`np.fromstring` with a separator).
///
/// Whitespace in the separator stands for any amount of it, and whitespace around the
/// separator is ignored. An error in the text is a `ValueError`.
///
/// The array has `count` elements if that is given. If there are fewer numbers in the text,
/// the others are zero. Without a `count` everything is read. Also returns how many numbers
/// there were. Like in NumPy, the numbers are in native byte order, whatever the dtype says.
pub fn from_text(
    text: &[u8],
    dtype: &DType,
    count: Option<usize>,
    separator: &[u8],
) -> Result<(Allocated, usize)> {
    if dtype.has_refs() {
        return Err(Error::value("Cannot create an object array from a string"));
    }
    if dtype.itemsize() == 0 {
        return Err(Error::value("zero-valued itemsize"));
    }
    if !has_syntax(dtype.num()) {
        return Err(Error::value(
            "don't know how to read character strings with that array type",
        ));
    }
    read(text, dtype, count, separator)
}

/// Reads numbers from a stream (`np.fromfile` with a separator).
///
/// See [`from_text`], but note that the accepted syntax is not entirely the same, and that
/// the array has no more elements than there are numbers.
pub fn from_text_stream(
    stream: &mut impl ByteStream,
    dtype: &DType,
    count: Option<usize>,
    separator: &[u8],
) -> Result<Allocated> {
    if dtype.has_refs() {
        return Err(Error::value("Cannot read into object array"));
    }
    if dtype.itemsize() == 0 {
        let count = count.map_or(-1, |count| count as isize);
        return Allocated::uninit(&[count], dtype.clone(), Order::C);
    }
    // There is no format for times.
    if !has_syntax(dtype.num()) || dtype.num().is_datetime() {
        return Err(Error::value(
            "Unable to read character files of that array type",
        ));
    }
    let (mut array, found) = read(Stream(stream), dtype, count, separator)?;
    if count.is_some_and(|count| found < count) {
        array.resize(&[found as isize])?;
    }
    Ok(array)
}

/// Whether there is a function `@TYPE@_fromstr`.
fn has_syntax(num: TypeNum) -> bool {
    (num.is_number() && num != TypeNum::CLongDouble) || num == TypeNum::Bool || num.is_datetime()
}

/// Where numbers are read from.
trait Source {
    fn numbers<T: TextNumber>(
        self,
        separator: &[u8],
        count: Option<usize>,
    ) -> std::result::Result<Vec<T>, TextError>;
}

impl Source for &[u8] {
    fn numbers<T: TextNumber>(
        self,
        separator: &[u8],
        count: Option<usize>,
    ) -> std::result::Result<Vec<T>, TextError> {
        from_string(self, separator, count)
    }
}

struct Stream<'a, S>(&'a mut S);

impl<S: ByteStream> Source for Stream<'_, S> {
    fn numbers<T: TextNumber>(
        self,
        separator: &[u8],
        count: Option<usize>,
    ) -> std::result::Result<Vec<T>, TextError> {
        from_file(self.0, separator, count)
    }
}

fn read(
    source: impl Source,
    dtype: &DType,
    count: Option<usize>,
    separator: &[u8],
) -> Result<(Allocated, usize)> {
    use TypeNum::*;
    let reader = match dtype.num() {
        Bool => read_as::<bool, _>,
        Byte => read_as::<i8, _>,
        UByte => read_as::<u8, _>,
        Short => read_as::<i16, _>,
        UShort => read_as::<u16, _>,
        Int => read_as::<i32, _>,
        UInt => read_as::<u32, _>,
        Long => read_as::<c_long, _>,
        ULong => read_as::<c_ulong, _>,
        LongLong | Datetime | Timedelta => read_as::<self::LongLong, _>,
        ULongLong => read_as::<self::ULongLong, _>,
        Half => read_as::<f16, _>,
        Float => read_as::<f32, _>,
        LongDouble => read_as::<NativeLongDouble, _>,
        CFloat => read_as::<c64, _>,
        CDouble => read_as::<c128, _>,
        _ => read_as::<f64, _>,
    };
    reader(source, dtype, count, separator)
}

fn read_as<T: TextNumber, S: Source>(
    source: S,
    dtype: &DType,
    count: Option<usize>,
    separator: &[u8],
) -> Result<(Allocated, usize)> {
    assert_eq!(size_of::<T>(), dtype.itemsize());
    // Too large arrays are found out before anything is read.
    let array = count
        .map(|count| {
            let count = isize::try_from(count).unwrap_or(isize::MAX);
            Allocated::zeros(&[count], dtype.clone(), Order::C)
        })
        .transpose()?;
    let numbers: Vec<T> = source
        .numbers(separator, count)
        .map_err(|err| Error::value(err.message().to_string()))?;
    let array = match array {
        Some(array) => array,
        None => {
            let shape = [numbers.len() as isize];
            let mut array = Allocated::uninit(&shape, dtype.clone(), Order::C)?;
            // NumPy shrinks a larger array, which keeps its strides even if nothing is left.
            array.set_layout(&shape, &[size_of::<T>() as isize]);
            array
        }
    };
    // SAFETY: there are no more numbers than elements, which have the same representation.
    unsafe {
        let bytes = numbers.len() * size_of::<T>();
        std::ptr::copy_nonoverlapping(numbers.as_ptr().cast(), array.data, bytes);
    }
    Ok((array, numbers.len()))
}
