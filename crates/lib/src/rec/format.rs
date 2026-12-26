//! `format_parser`, which makes a dtype of formats, names and titles, and `find_duplicate`.

use std::collections::HashMap;
use std::hash::Hash;

use rustynumpy_core::dtype::{FieldSpec, Title};
use rustynumpy_core::pytext::repr_str;
use rustynumpy_core::strings::unicode::is_space;
use rustynumpy_core::{DType, Result, bail, err};

/// The format of one field.
#[derive(Clone, Debug)]
pub enum Format {
    DType(DType),
    /// Anything that `np.dtype` takes, such as `"f8"` or `"(2,3)i4"`.
    Text(String),
}

/// The formats of all fields.
#[derive(Clone, Debug)]
pub enum Formats {
    /// The fields of a dtype, or a single field.
    DType(DType),
    /// Formats separated by commas, such as `"i4, 2f8, S5"`.
    Text(String),
    List(Vec<Format>),
}

impl From<DType> for Format {
    fn from(dtype: DType) -> Format {
        Format::DType(dtype)
    }
}
impl From<&DType> for Format {
    fn from(dtype: &DType) -> Format {
        Format::DType(dtype.clone())
    }
}
impl From<&str> for Format {
    fn from(text: &str) -> Format {
        Format::Text(text.to_owned())
    }
}
impl From<String> for Format {
    fn from(text: String) -> Format {
        Format::Text(text)
    }
}

impl From<DType> for Formats {
    fn from(dtype: DType) -> Formats {
        Formats::DType(dtype)
    }
}
impl From<&DType> for Formats {
    fn from(dtype: &DType) -> Formats {
        Formats::DType(dtype.clone())
    }
}
impl From<&str> for Formats {
    fn from(text: &str) -> Formats {
        Formats::Text(text.to_owned())
    }
}
impl From<String> for Formats {
    fn from(text: String) -> Formats {
        Formats::Text(text)
    }
}
impl<T: Into<Format>> From<Vec<T>> for Formats {
    fn from(formats: Vec<T>) -> Formats {
        Formats::List(formats.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Format>, const N: usize> From<[T; N]> for Formats {
    fn from(formats: [T; N]) -> Formats {
        Formats::List(formats.into_iter().map(Into::into).collect())
    }
}

/// Names of fields.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FieldNames {
    /// Names separated by commas.
    Text(String),
    List(Vec<String>),
}

impl From<&str> for FieldNames {
    fn from(names: &str) -> FieldNames {
        FieldNames::Text(names.to_owned())
    }
}
impl From<String> for FieldNames {
    fn from(names: String) -> FieldNames {
        FieldNames::Text(names)
    }
}
impl From<Vec<String>> for FieldNames {
    fn from(names: Vec<String>) -> FieldNames {
        FieldNames::List(names)
    }
}
impl From<&[&str]> for FieldNames {
    fn from(names: &[&str]) -> FieldNames {
        FieldNames::List(names.iter().map(|&n| n.to_owned()).collect())
    }
}
impl From<Vec<&str>> for FieldNames {
    fn from(names: Vec<&str>) -> FieldNames {
        names[..].into()
    }
}
impl<const N: usize> From<[&str; N]> for FieldNames {
    fn from(names: [&str; N]) -> FieldNames {
        names[..].into()
    }
}

/// Options of [`format_parser`].
#[derive(Clone, Debug, Default)]
pub struct FormatParserOpts {
    /// Names of the fields. Those without one are called `f0`, `f1` and so on, after their
    /// position. Names that are too many are ignored.
    pub names: Option<FieldNames>,
    /// Titles of the first fields.
    pub titles: Option<Vec<String>>,
    /// Align the fields like a C compiler does.
    pub aligned: bool,
    /// Byte order of all fields: `>` or `b`, `<` or `l`, `=` or `n`, `s` for the other one, `|`
    /// or `i` to change nothing.
    pub byteorder: Option<String>,
    #[doc(hidden)]
    pub __more: (),
}

/// `s.strip()`
fn strip(s: &str) -> String {
    s.trim_matches(|c| is_space(c as u32)).to_owned()
}

/// The dtype with the given formats and names: `np.rec.format_parser(formats, names, titles,
/// aligned, byteorder).dtype`.
///
/// Without formats this is an error, as in NumPy.
///
/// ```
/// use rustynumpy_lib::rec::{FormatParserOpts, format_parser};
/// let opts = FormatParserOpts { names: Some("a, b".into()), ..Default::default() };
/// let dtype = format_parser("f8, i4, S5", &opts)?;
/// assert_eq!(dtype.to_string(), "[('a', '<f8'), ('b', '<i4'), ('f2', 'S5')]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn format_parser(formats: impl Into<Formats>, opts: &FormatParserOpts) -> Result<DType> {
    parse(Some(&formats.into()), opts)
}

/// [`format_parser`] for formats that may be missing.
pub(super) fn parse(formats: Option<&Formats>, opts: &FormatParserOpts) -> Result<DType> {
    let mut fields = field_formats(formats, opts.aligned)?;
    let names = match &opts.names {
        Some(FieldNames::Text(names)) if !names.is_empty() => names.split(',').map(strip).collect(),
        Some(FieldNames::List(names)) => names.iter().map(|n| strip(n)).collect(),
        _ => Vec::new(),
    };
    let mut names = names.into_iter();
    for (i, field) in fields.iter_mut().enumerate() {
        field.name = names.next().unwrap_or_else(|| format!("f{i}"));
    }
    let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
    let duplicates = find_duplicate(&names);
    if !duplicates.is_empty() {
        let names: Vec<String> = duplicates.iter().map(|name| repr(name)).collect();
        bail!(Value, "Duplicate field names: [{}]", names.join(", "));
    }
    for (field, title) in fields.iter_mut().zip(opts.titles.iter().flatten()) {
        field.title = Some(Title::Str(strip(title)));
    }
    let dtype = DType::from_dict(&fields, None, false)?;
    match &opts.byteorder {
        None => Ok(dtype),
        Some(order) => dtype.newbyteorder(byteorder(order)?),
    }
}

fn repr(text: &str) -> String {
    repr_str(&text.chars().map(u32::from).collect::<Vec<_>>())
}

/// Dtypes and offsets of the fields, whose names do not count.
fn field_formats(formats: Option<&Formats>, aligned: bool) -> Result<Vec<FieldSpec>> {
    let dtype = match formats {
        None => bail!(Value, "Need formats argument"),
        Some(Formats::DType(dtype)) => dtype.clone(),
        Some(Formats::Text(text)) => DType::from_text(text, aligned)?,
        Some(Formats::List(formats)) => {
            let fields = formats.iter().enumerate().map(|(i, format)| {
                let dtype = match format {
                    Format::DType(dtype) => dtype.clone(),
                    Format::Text(text) => DType::from_text(text, aligned)?,
                };
                Ok(FieldSpec::new(format!("f{i}"), dtype))
            });
            DType::from_list(&fields.collect::<Result<Vec<_>>>()?, aligned)?
        }
    };
    let has_names = dtype.names().is_some();
    let dtype = match has_names {
        true => dtype,
        false => DType::from_list(&[FieldSpec::new("f1", dtype)], aligned)?,
    };
    let fields = dtype.fields().unwrap_or_default().iter();
    Ok(fields.map(|f| FieldSpec::new("", f.dtype.clone()).at(f.offset)).collect())
}

/// `_byteorderconv[byteorder[0]]`
fn byteorder(order: &str) -> Result<&'static str> {
    Ok(match order.chars().next() {
        None => bail!(Index, "string index out of range"),
        Some('b' | 'B' | '>') => ">",
        Some('l' | 'L' | '<') => "<",
        Some('n' | 'N' | '=') => "=",
        Some('s' | 'S') => "s",
        Some('i' | 'I' | '|') => "|",
        Some(other) => return Err(err!(Key, "{other}")),
    })
}

/// The entries that a list has more than once, in the order in which they come first
/// (`np.rec.find_duplicate`).
///
/// ```
/// use rustynumpy_lib::rec::find_duplicate;
/// assert_eq!(find_duplicate(&["b", "a", "c", "a", "b", "a"]), ["b", "a"]);
/// ```
pub fn find_duplicate<T: Eq + Hash + Clone>(list: &[T]) -> Vec<T> {
    let mut counts: HashMap<&T, usize> = HashMap::new();
    for item in list {
        *counts.entry(item).or_default() += 1;
    }
    let mut out = Vec::new();
    for item in list {
        if counts.remove(item).is_some_and(|n| n > 1) {
            out.push(item.clone());
        }
    }
    out
}
