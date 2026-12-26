//! Helpers of `genfromtxt` (`lib/_iotools.py`): splitting lines, names of fields and dtypes.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::tokenize::is_space;
use crate::bail;
use crate::dtype::{DType, FieldSpec, ScalarType};
use crate::error::{Error, Result};
use crate::pytext::{FormatArg, percent_format};
use crate::strings::unicode;

/// How [`LineSplitter`] and `genfromtxt` find the fields of a line.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum Delimiter {
    /// Any white space.
    #[default]
    Whitespace,
    /// This text. If it is empty, any white space.
    Text(String),
    /// Every field has this many characters. If this is 0, any white space.
    Width(isize),
    /// The number of characters of each field.
    Widths(Vec<isize>),
}

impl From<&str> for Delimiter {
    fn from(text: &str) -> Delimiter {
        Delimiter::Text(text.to_owned())
    }
}
impl From<isize> for Delimiter {
    fn from(width: isize) -> Delimiter {
        Delimiter::Width(width)
    }
}
impl From<Vec<isize>> for Delimiter {
    fn from(widths: Vec<isize>) -> Delimiter {
        Delimiter::Widths(widths)
    }
}
impl<const N: usize> From<[isize; N]> for Delimiter {
    fn from(widths: [isize; N]) -> Delimiter {
        Delimiter::Widths(widths.into())
    }
}

/// Splits a line at a delimiter or at given places.
///
/// ```
/// use rustynumpy_core::io::text::{Delimiter, LineSplitter};
///
/// let split = LineSplitter::new(Delimiter::from(","), Some("#"), true);
/// assert_eq!(split.split("1, 2,,3 # comment")?, ["1", "2", "", "3"]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct LineSplitter {
    places: Places,
    comments: Option<Vec<u32>>,
    autostrip: bool,
}

#[derive(Clone, Debug)]
enum Places {
    Whitespace,
    Text(Vec<u32>),
    Width(isize),
    /// Where the fields start and end, possibly from the end of the line.
    Slices(Vec<(isize, isize)>),
}

impl Default for LineSplitter {
    fn default() -> LineSplitter {
        LineSplitter::new(Delimiter::Whitespace, Some("#"), true)
    }
}

pub(super) fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

/// `text.strip()`
pub(super) fn strip(text: &[u32]) -> &[u32] {
    let range = strip_range(text, 0..text.len(), is_space);
    &text[range]
}

/// The part of `range` that is left without the characters at its ends.
fn strip_range(text: &[u32], range: Range<usize>, is_blank: impl Fn(u32) -> bool) -> Range<usize> {
    let part = &text[range.clone()];
    let Some(first) = part.iter().position(|&c| !is_blank(c)) else {
        return range.end..range.end;
    };
    let last = part.iter().rposition(|&c| !is_blank(c)).unwrap_or(first);
    range.start + first..range.start + last + 1
}

/// Where `what`, which is not empty, starts in `text`.
pub(super) fn find(text: &[u32], what: &[u32]) -> Option<usize> {
    match what {
        [c] => text.iter().position(|x| x == c),
        _ => text.windows(what.len()).position(|w| w == what),
    }
}

/// The bounds of `text[start:stop]`.
fn slice_bounds(len: usize, (start, stop): (isize, isize)) -> Range<usize> {
    let bound = |i: isize| {
        let i = if i < 0 { i.saturating_add_unsigned(len).max(0) } else { i };
        (i as usize).min(len)
    };
    let (start, stop) = (bound(start), bound(stop));
    start..stop.max(start)
}

impl LineSplitter {
    /// `comments` starts the part of a line that is ignored; `autostrip` removes white space
    /// around the fields.
    pub fn new(delimiter: Delimiter, comments: Option<&str>, autostrip: bool) -> LineSplitter {
        let places = match delimiter {
            Delimiter::Whitespace | Delimiter::Width(0) => Places::Whitespace,
            Delimiter::Text(text) if text.is_empty() => Places::Whitespace,
            Delimiter::Text(text) => Places::Text(code_points(&text)),
            Delimiter::Width(width) => Places::Width(width),
            Delimiter::Widths(widths) => {
                let mut start = 0isize;
                let next = |&width: &isize| {
                    let previous = start;
                    start = start.wrapping_add(width);
                    (previous, start)
                };
                Places::Slices(widths.iter().map(next).collect())
            }
        };
        LineSplitter { places, comments: comments.map(code_points), autostrip }
    }

    /// The fields of a line. An empty comment text is a `ValueError`.
    pub fn split(&self, line: &str) -> Result<Vec<String>> {
        let codes = code_points(line);
        let mut fields = Vec::new();
        self.split_ranges(&codes, &mut fields)?;
        let text = |c: &u32| char::from_u32(*c).unwrap_or(char::REPLACEMENT_CHARACTER);
        Ok(fields.into_iter().map(|field| codes[field].iter().map(text).collect()).collect())
    }

    /// Put the places of the fields of a line into `out`.
    pub(super) fn split_ranges(&self, line: &[u32], out: &mut Vec<Range<usize>>) -> Result<()> {
        out.clear();
        let mut line = line;
        if let Some(comments) = &self.comments {
            if comments.is_empty() {
                bail!(Value, "empty separator");
            }
            line = &line[..find(line, comments).unwrap_or(line.len())];
        }
        let is_newline = |c: u32| c == 0x0a || c == 0x0d;
        let whole = 0..line.len();
        match &self.places {
            Places::Whitespace => {
                let mut start = None;
                for (i, &c) in line.iter().enumerate() {
                    match (is_space(c), start) {
                        (true, Some(from)) => {
                            out.push(from..i);
                            start = None;
                        }
                        (false, None) => start = Some(i),
                        _ => {}
                    }
                }
                out.extend(start.map(|from| from..line.len()));
            }
            Places::Text(delimiter) => {
                let part = strip_range(line, whole, |c| c == 0x20 || is_newline(c));
                if part.is_empty() {
                    return Ok(());
                }
                let mut start = part.start;
                while let Some(i) = find(&line[start..part.end], delimiter) {
                    out.push(start..start + i);
                    start += i + delimiter.len();
                }
                out.push(start..part.end);
            }
            Places::Width(width) => {
                let part = strip_range(line, whole, is_newline);
                if let Ok(width) = usize::try_from(*width) {
                    let mut start = part.start;
                    while start < part.end {
                        let end = start.saturating_add(width).min(part.end);
                        out.push(start..end);
                        start = end;
                    }
                }
            }
            Places::Slices(slices) => {
                if !line.is_empty() {
                    out.extend(slices.iter().map(|&slice| slice_bounds(line.len(), slice)));
                }
            }
        }
        if self.autostrip {
            for field in out {
                *field = strip_range(line, field.clone(), is_space);
            }
        }
        Ok(())
    }
}

/// What to do with the case of names. Parses from `"upper"` and `"lower"`; only the first
/// letter counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaseSensitive {
    /// `True`: keep it.
    #[default]
    Yes,
    /// `False` or `"upper"`
    Upper,
    /// `"lower"`
    Lower,
}

impl std::str::FromStr for CaseSensitive {
    type Err = Error;

    fn from_str(s: &str) -> Result<CaseSensitive> {
        match s.chars().next() {
            Some('u') => Ok(CaseSensitive::Upper),
            Some('l') => Ok(CaseSensitive::Lower),
            _ => bail!(Value, "unrecognized case_sensitive value {s}."),
        }
    }
}

impl From<bool> for CaseSensitive {
    fn from(sensitive: bool) -> CaseSensitive {
        if sensitive { CaseSensitive::Yes } else { CaseSensitive::Upper }
    }
}

/// Makes names of fields out of any text: characters that are not allowed are deleted, spaces
/// replaced, and names that are excluded or not unique get something appended.
///
/// ```
/// use rustynumpy_core::io::text::NameValidator;
///
/// let names = NameValidator::default().validate(&["with space", "file", ""], "f%i", None)?;
/// assert_eq!(names, ["with_space", "file_", "f0"]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct NameValidator {
    /// Names that get a `_` appended, in addition to `return`, `file` and `print`.
    pub excludelist: Vec<String>,
    /// Characters to delete. `None` stands for all that are special in some way; `"` is always
    /// deleted.
    pub deletechars: Option<String>,
    pub case_sensitive: CaseSensitive,
    /// If it is empty, spaces stay as they are.
    pub replace_space: String,
}

impl Default for NameValidator {
    fn default() -> NameValidator {
        NameValidator {
            excludelist: Vec::new(),
            deletechars: None,
            case_sensitive: CaseSensitive::Yes,
            replace_space: "_".to_owned(),
        }
    }
}

const DEFAULT_EXCLUDE_LIST: [&str; 3] = ["return", "file", "print"];
const DEFAULT_DELETE_CHARS: &str = r"~!@#$%^&*()-=+~\|]}[{';: /?.>,<";

/// `fmt % i`
pub(super) fn default_name(fmt: &str, i: usize) -> Result<String> {
    percent_format(fmt, &[FormatArg::Int(i.into())])
}

impl NameValidator {
    /// Valid names for `names`. Empty ones become `defaultfmt % i`. With `nbfields`, names are
    /// added or left out until there are that many.
    pub fn validate<S: AsRef<str>>(
        &self,
        names: &[S],
        defaultfmt: &str,
        nbfields: Option<usize>,
    ) -> Result<Vec<String>> {
        let mut names: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
        if let Some(n) = nbfields {
            names.resize(n, "");
        }
        let given: HashSet<&str> = names.iter().copied().collect();
        let deletechars = self.deletechars.as_deref().unwrap_or(DEFAULT_DELETE_CHARS);
        let is_deleted = |c: char| c == '"' || deletechars.contains(c);
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut empty = 0;
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let codes = code_points(name);
            let codes = match self.case_sensitive {
                CaseSensitive::Yes => codes,
                CaseSensitive::Upper => unicode::upper(&codes),
                CaseSensitive::Lower => unicode::lower(&codes),
            };
            let mut item: String =
                strip(&codes).iter().filter_map(|&c| char::from_u32(c)).collect();
            if !self.replace_space.is_empty() {
                item = item.replace(' ', &self.replace_space);
            }
            item.retain(|c| !is_deleted(c));
            if item.is_empty() {
                item = default_name(defaultfmt, empty)?;
                while given.contains(item.as_str()) {
                    empty += 1;
                    let next = default_name(defaultfmt, empty)?;
                    if next == item {
                        // NumPy tries forever.
                        bail!(
                            Value,
                            "defaultfmt gives the same name for all numbers: {defaultfmt}"
                        );
                    }
                    item = next;
                }
                empty += 1;
            } else if DEFAULT_EXCLUDE_LIST.contains(&item.as_str())
                || self.excludelist.contains(&item)
            {
                item.push('_');
            }
            let count = seen.entry(item.clone()).or_insert(0);
            out.push(if *count > 0 { format!("{item}_{count}") } else { item });
            *count += 1;
        }
        Ok(out)
    }
}

/// The dtypes of the columns for [`easy_dtype`] and `genfromtxt`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Formats {
    /// One dtype for all columns, or one with fields.
    DType(DType),
    /// The dtype of each column.
    List(Vec<DType>),
}

impl From<DType> for Formats {
    fn from(dtype: DType) -> Formats {
        Formats::DType(dtype)
    }
}
impl From<Vec<DType>> for Formats {
    fn from(dtypes: Vec<DType>) -> Formats {
        Formats::List(dtypes)
    }
}

/// Splits `"a, b"` into names.
pub(super) fn split_names(names: &str) -> Vec<String> {
    names.split(',').map(str::to_owned).collect()
}

/// `easy_dtype`: a dtype whose fields have the given names, made valid by `validator`. Missing
/// names follow `defaultfmt`.
pub fn easy_dtype<S: AsRef<str>>(
    formats: &Formats,
    names: Option<&[S]>,
    defaultfmt: &str,
    validator: &NameValidator,
) -> Result<DType> {
    let dtype = match formats {
        Formats::DType(dtype) => dtype,
        Formats::List(formats) => {
            let names = match names {
                Some(names) => validator.validate(names, defaultfmt, Some(formats.len())),
                None => validator.validate(&vec![""; formats.len()], defaultfmt, None),
            }?;
            let field = |(name, dtype): (String, &DType)| FieldSpec::new(name, dtype.clone());
            let fields: Vec<_> = names.into_iter().zip(formats).map(field).collect();
            return DType::from_dict(&fields, None, false);
        }
    };
    let old: Option<Vec<&str>> = dtype.names().map(Iterator::collect);
    match (names, old) {
        (Some(names), None) => {
            // Only the type counts, so that strings lose their length.
            let format = type_dtype(dtype);
            let names = validator.validate(names, defaultfmt, None)?;
            let fields: Vec<_> =
                names.into_iter().map(|name| FieldSpec::new(name, format.clone())).collect();
            DType::from_list(&fields, false)
        }
        (Some(names), Some(old)) => {
            dtype.with_names(&validator.validate(names, defaultfmt, Some(old.len()))?)
        }
        (None, Some(old)) => {
            let is_numbered = old.iter().enumerate().all(|(i, name)| *name == format!("f{i}"));
            let names = if is_numbered && defaultfmt != "f%i" {
                validator.validate(&vec![""; old.len()], defaultfmt, None)
            } else {
                validator.validate(&old, defaultfmt, None)
            }?;
            dtype.with_names(&names)
        }
        (None, None) => Ok(dtype.clone()),
    }
}

/// `np.dtype(dtype.type)`
pub(super) fn type_dtype(dtype: &DType) -> DType {
    match dtype.scalar_type() {
        Some(ScalarType::Record) | None => dtype.class().default_dtype(),
        Some(_) => dtype.clone(),
    }
}

/// Does the dtype have fields that have fields themselves?
pub fn has_nested_fields(dtype: &DType) -> bool {
    dtype.fields().is_some_and(|fields| fields.iter().any(|f| f.dtype.fields().is_some()))
}

/// The dtypes of the fields of a dtype, and of their fields. A subarray counts once, or as many
/// times as it has elements with `flatten_base`.
pub fn flatten_dtype(dtype: &DType, flatten_base: bool) -> Vec<DType> {
    match dtype.fields() {
        Some(fields) => fields.iter().flat_map(|f| flatten_dtype(&f.dtype, flatten_base)).collect(),
        None => {
            let count = if flatten_base { dtype.shape().iter().product() } else { 1 };
            vec![dtype.base().clone(); count]
        }
    }
}
