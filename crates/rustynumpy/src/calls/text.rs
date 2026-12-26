//! Arrays from numbers and text.

use super::*;
use crate::element::room_for;

/// Fills an array with a range: `array[0]`, `array[1]`, and then with the same distance.
pub fn arange(start: f64, stop: f64, step: f64, dtype: &DType) -> Result<Array> {
    // SAFETY: the result was written completely.
    unsafe { wrap(engine::creation::arange(start, stop, step, dtype.engine())?) }
}

/// `np.fromstring(text, dtype, count, sep)`, for text. NumPy returns uninitialized memory if there
/// are fewer than `count` numbers; here this is an error.
pub fn from_text(
    text: &[u8],
    dtype: &DType,
    count: Option<usize>,
    separator: &str,
) -> Result<Array> {
    let (array, found) =
        engine::creation::from_text(text, dtype.engine(), count, separator.as_bytes())?;
    if count.is_some_and(|count| found < count) {
        return Err(Error::value("string is smaller than requested size"));
    }
    // SAFETY: the result was written completely.
    unsafe { wrap(array) }
}

/// `np.fromfile(file, dtype, count, sep)`, for text.
pub fn from_text_stream(
    reader: impl std::io::BufRead,
    dtype: &DType,
    count: Option<usize>,
    separator: &str,
) -> Result<Array> {
    let mut stream = engine::format::parse::numpyos::ReadStream::new(reader);
    let array = engine::creation::from_text_stream(
        &mut stream,
        dtype.engine(),
        count,
        separator.as_bytes(),
    )?;
    // SAFETY: the result was written completely. Without bytes in the elements, there is nothing
    // to write.
    unsafe { wrap(array) }
}

/// The strings of an array of strings of any length, in C order. Missing ones have the text that
/// NumPy converts them to.
pub fn strings(array: &ArrayView<'_>) -> Result<Vec<String>> {
    let info = array
        .raw()
        .dtype
        .vstring_info()
        .expect("strings of any length");
    let mut strings = room_for(array.raw())?;
    array.for_each_element(|item| {
        // SAFETY: a valid element, that nobody changes while the array is borrowed.
        let text = unsafe { engine::vstring::get(item) };
        strings.push(text.unwrap_or(info.missing_text()).to_owned());
    });
    Ok(strings)
}

/// An array of strings of any length. `None` stands for missing ones.
pub fn of_strings<'s>(strings: impl ExactSizeIterator<Item = Option<&'s str>>) -> Result<Array> {
    let dtype = engine::DType::vstring(engine::vstring::VStringInfo::default());
    let count = strings.len();
    let array = Allocated::zeros(&[count as isize], dtype, Order::C)?;
    // Not more than there is room for: anybody can write an iterator whose length is wrong.
    for (i, text) in strings.take(count).enumerate() {
        // SAFETY: one of the elements, which all are valid from the start.
        unsafe { engine::vstring::set(array.data.add(i * array.itemsize()), text)? };
    }
    // SAFETY: all elements are valid.
    unsafe { wrap(array) }
}

/// Changes the case of the letters in each string.
pub fn map_case(array: &ArrayView<'_>, method: CaseMethod) -> Result<Array> {
    if !matches!(
        array.raw().dtype.num(),
        TypeNum::String | TypeNum::Unicode | TypeNum::VString
    ) {
        return Err(Error::type_("string operation on non-string array"));
    }
    // SAFETY: an array of strings that can be read.
    let result = unsafe { engine::strings::map_case(array.raw(), method)? };
    let result = result.expect("missing strings are no Python objects here");
    // SAFETY: the engine has written all elements.
    unsafe { wrap(result) }
}
