//! `np.fromregex`

use super::encoding::Encoding;
use crate::{Array, IntoDType, Result, Source};
use regex::Regex;
use rustynumpy_core::{Error, ErrorKind};

/// `np.fromregex(file, regexp, dtype)`: a structured array from the parts of a text that match a
/// regular expression. Each group of the expression, `(...)`, is the text of one field.
///
/// Needs the feature `regex` of this crate.
///
/// ```
/// # use rustynumpy as np;
/// let text = b"1312 foo\n1534  bar\n 444   qux";
/// let table = np::fromregex(text, r"(\d+)\s+(...)", [("num", "i8"), ("key", "S3")])?;
/// assert_eq!(table.field("num")?, [1312, 1534, 444]);
/// assert_eq!(table.field("key")?, np::array(["foo", "bar", "qux"]).astype("S3")?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The syntax of the expression is that of the crate `regex`, which is almost the same as in
/// Python, but has no references to earlier groups and does not look ahead or behind. An
/// expression without groups is one field. The file has to be text in UTF-8.
///
/// # Errors
/// If the file cannot be read, the expression is not valid, the dtype has not as many fields as
/// there are groups, or a text cannot be converted.
#[track_caller]
pub fn fromregex(file: impl Source, regexp: &str, dtype: impl IntoDType) -> Result<Array> {
    let dtype = crate::dtype(dtype)?;
    let Some(names) = dtype.names() else {
        return Err(Error::new(
            ErrorKind::Type,
            "dtype must be a structured datatype.",
        ))?;
    };
    let regex = Regex::new(regexp).map_err(|error| Error::value(error.to_string()))?;
    let text = file.read_with(|mut input| Encoding::Utf8.read_all(&mut input))?;

    // The whole match is a group, too. It counts only if there is no other one.
    let groups = regex.captures_len();
    let groups = if groups == 1 { 0..1 } else { 1..groups };
    if groups.len() != names.len() {
        return Err(Error::value(format!(
            "could not assign tuple of length {} to structure with {} fields.",
            groups.len(),
            names.len()
        )))?;
    }
    let matches: Vec<_> = regex.captures_iter(&text).collect();
    let mut result = Array::zeroed(&[matches.len() as isize], &dtype)?;
    for (group, name) in groups.zip(&names) {
        let texts = matches.iter().map(|found| found.get(group));
        let texts: Vec<&str> = texts
            .map(|part| part.map_or("", |part| part.as_str()))
            .collect();
        result.field_mut(name)?.assign(texts)?;
    }
    Ok(result)
}
