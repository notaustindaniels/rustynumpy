//! Dtypes in the headers of `.npy` files: `dtype_to_descr`, `descr_to_dtype`
//! (`lib/_format_impl.py`) and `drop_metadata` (`lib/_utils_impl.py`).

use super::literal::Literal;
use crate::bail;
use crate::dtype::{DType, Descr, FieldSpec, IntoDType, Title, TupleArg, TypeNum};
use crate::error::Result;
use crate::pyint::PyInt;
use crate::warnings::{Category, warn};

/// The dtype without metadata, also in its fields (`numpy.lib.format.drop_metadata`).
///
/// Dtypes with field titles cannot be rebuilt, as in NumPy: if they have metadata, they are a
/// `ValueError`.
pub fn drop_metadata(dtype: &DType) -> Result<DType> {
    Ok(without_metadata(dtype)?.unwrap_or_else(|| dtype.clone()))
}

/// `None` if there is no metadata.
fn without_metadata(dtype: &DType) -> Result<Option<DType>> {
    if let Some(fields) = dtype.fields() {
        let mut found = dtype.metadata().is_some();
        let mut specs = Vec::with_capacity(fields.len());
        for field in fields {
            let plain = without_metadata(&field.dtype)?;
            found |= plain.is_some();
            let plain = plain.unwrap_or_else(|| field.dtype.clone());
            let mut spec = FieldSpec::new(field.name.clone(), plain).at(field.offset);
            spec.title = field.title.clone();
            specs.push(spec.clone());
            // `dtype.fields` has the titles as keys too, and all keys become names.
            match &field.title {
                Some(Title::Str(title)) => specs.push(FieldSpec { name: title.clone(), ..spec }),
                Some(Title::Object(_)) if found => bail!(Value, "field names must be strings"),
                _ => {}
            }
        }
        if !found {
            return Ok(None);
        }
        let align = dtype.is_aligned_struct();
        return Ok(Some(DType::from_dict(&specs, Some(dtype.itemsize()), align)?));
    }
    if let Some((base, shape)) = dtype.subarray_parts() {
        let plain = without_metadata(base)?;
        if dtype.metadata().is_none() && plain.is_none() {
            return Ok(None);
        }
        let base = plain.unwrap_or_else(|| base.clone());
        return Ok(Some(DType::subarray(base, shape)?));
    }
    if dtype.metadata().is_none() {
        return Ok(None);
    }
    Ok(Some(dtype.typestr().parse()?))
}

/// The description of a dtype that a file header holds (`numpy.lib.format.dtype_to_descr`).
///
/// Metadata is left out and dtypes that do not come with NumPy are saved as objects, both with a
/// warning. Overlapping or unordered fields are a `ValueError`.
pub fn dtype_to_descr(dtype: &DType) -> Result<Descr> {
    let plain = without_metadata(dtype)?;
    if plain.is_some() {
        warn(
            Category::User,
            "metadata on a dtype is not saved to an npy/npz. Use another format (such as \
             pickle) to store it.",
        )?;
    }
    let dtype = plain.as_ref().unwrap_or(dtype);
    if dtype.fields().is_some() {
        return Ok(Descr::Fields(dtype.descr()?));
    }
    if !dtype.class().is_legacy() {
        warn(
            Category::User,
            "Custom dtypes are saved as python objects using the pickle protocol. Loading this \
             file requires allow_pickle=True to be set.",
        )?;
        return Ok(Descr::Type("|O".to_owned(), None));
    }
    Ok(Descr::Type(dtype.typestr(), None))
}

/// The items of an object that Python can iterate over.
fn iterate(value: &Literal) -> Result<Vec<Literal>> {
    Ok(match value {
        Literal::Tuple(items) | Literal::List(items) | Literal::Set(items) => items.clone(),
        Literal::Str(s) => s.iter().map(|&c| Literal::Str(vec![c])).collect(),
        Literal::Bytes(b) => b.iter().map(|&c| Literal::Int(PyInt::from(c))).collect(),
        Literal::Dict(entries) => entries.iter().map(|(key, _)| key.clone()).collect(),
        other => bail!(Type, "'{}' object is not iterable", other.type_name()),
    })
}

/// The dtype for a description out of a file header (`numpy.lib.format.descr_to_dtype`).
///
/// Unlike `np.dtype`, it takes nameless `|V` fields for the padding they are. Field titles that
/// are no strings are not supported.
pub fn descr_to_dtype(descr: &Literal) -> Result<DType> {
    match descr {
        Literal::Str(_) => return type_string(descr),
        Literal::Tuple(items) => {
            let mut items = items.iter();
            let base = items.next().map(descr_to_dtype).transpose()?;
            return match (base, items.next()) {
                (Some(base), Some(item)) => with_item(base, item),
                _ => bail!(Index, "tuple index out of range"),
            };
        }
        _ => {}
    }
    let mut fields = Vec::new();
    let mut offset = 0;
    for field in iterate(descr)? {
        if !matches!(
            field,
            Literal::Str(_)
                | Literal::Bytes(_)
                | Literal::Tuple(_)
                | Literal::List(_)
                | Literal::Set(_)
                | Literal::Dict(_)
        ) {
            bail!(Type, "object of type '{}' has no len()", field.type_name());
        }
        let (name, dtype) = match &iterate(&field)?[..] {
            [name, descr] => (name.clone(), descr_to_dtype(descr)?),
            [name, descr, shape] => (name.clone(), with_item(descr_to_dtype(descr)?, shape)?),
            items => return wrong_length(items.len(), 3),
        };
        let plain_void = dtype.num() == TypeNum::Void && dtype.fields().is_none();
        let size = dtype.itemsize();
        if !(plain_void && matches!(&name, Literal::Str(s) if s.is_empty())) {
            let (title, name) = match &name {
                Literal::Tuple(items) => match &items[..] {
                    [title, name] => (Some(title.clone()), name.clone()),
                    items => return wrong_length(items.len(), 2),
                },
                _ => (None, name),
            };
            fields.push((name, title, dtype, offset));
        }
        offset += size;
    }
    let mut specs = Vec::with_capacity(fields.len());
    for (name, title, dtype, offset) in fields {
        specs.push(field_spec(&name, title.as_ref(), dtype)?.at(offset));
    }
    if i32::try_from(offset).is_err() {
        bail!(Value, "integer won't fit into a C int");
    }
    DType::from_dict(&specs, Some(offset), false)
}

fn wrong_length<T>(found: usize, expected: usize) -> Result<T> {
    if found < expected {
        bail!(Value, "not enough values to unpack (expected {expected}, got {found})");
    }
    bail!(Value, "too many values to unpack (expected {expected})")
}

fn field_spec(name: &Literal, title: Option<&Literal>, dtype: DType) -> Result<FieldSpec> {
    if !matches!(name, Literal::Str(_)) {
        bail!(Value, "field names must be strings");
    }
    let text = |s: &Literal| match s.as_str() {
        Some(s) => Ok(s),
        None => bail!(NotImplemented, "field names and titles with single surrogates"),
    };
    let spec = FieldSpec::new(text(name)?, dtype);
    Ok(match title {
        None | Some(Literal::None) => spec,
        Some(title @ Literal::Str(_)) => spec.titled(text(title)?),
        Some(_) => bail!(NotImplemented, "field titles in files must be strings"),
    })
}

fn type_string(text: &Literal) -> Result<DType> {
    match text.as_str() {
        Some(text) => text.as_str().into_dtype(),
        None => bail!(Type, "data type {} not understood", text.repr()?),
    }
}

/// `np.dtype((dtype, item))`. What is no dtype can be a shape, for which NumPy takes any sequence
/// of integers, bytes too.
fn with_item(dtype: DType, item: &Literal) -> Result<DType> {
    let ints = |items: &[Literal]| -> Option<Vec<PyInt>> {
        let int = |v: &Literal| if let Literal::Int(n) = v { Some(n.clone()) } else { None };
        items.iter().map(int).collect()
    };
    match item {
        Literal::Int(n) => return DType::from_tuple(dtype, TupleArg::Int(n)),
        Literal::Tuple(items) if let Some(ints) = ints(items) => {
            return DType::from_tuple(dtype, TupleArg::Ints(&ints));
        }
        _ => {}
    }
    if let Ok(view) = dtype_of(item) {
        return DType::from_tuple(dtype, TupleArg::DType(&view));
    }
    let shape = match item {
        Literal::List(_) | Literal::Str(_) | Literal::Bytes(_) => ints(&iterate(item)?),
        _ => None,
    };
    DType::from_tuple(dtype, shape.as_deref().map_or(TupleArg::Invalid, TupleArg::Ints))
}

/// `np.dtype(value)` for objects other than integers. The text of errors does not matter: the
/// only use of this is to find out whether something is a dtype.
fn dtype_of(value: &Literal) -> Result<DType> {
    let none = || crate::err!(Type, "Cannot interpret '{}' as a data type", value.type_name());
    match value {
        Literal::None => Ok(DType::builtin(TypeNum::Double)),
        Literal::Str(_) => type_string(value),
        Literal::Bytes(b) => match std::str::from_utf8(b) {
            Ok(text) if text.is_ascii() => text.into_dtype(),
            _ => Err(none()),
        },
        Literal::Tuple(items) => match &items[..] {
            [base, item] => with_item(dtype_of(base)?, item),
            _ => Err(none()),
        },
        Literal::List(items) => {
            let fields: Result<Vec<_>> = items.iter().map(list_field).collect();
            DType::from_list(&fields?, false)
        }
        Literal::Dict(_) if value.get("names").is_some() => dict_dtype(value),
        Literal::Dict(entries) => {
            let mut fields = Vec::with_capacity(entries.len());
            for (name, entry) in entries {
                let Literal::Tuple(entry) = entry else { return Err(none()) };
                let (format, offset, title) = match &entry[..] {
                    [format, offset] => (format, offset, None),
                    [format, offset, title] => (format, offset, Some(title)),
                    _ => return Err(none()),
                };
                fields.push(field_spec(name, title, dtype_of(format)?)?.at(size(offset)?));
            }
            DType::from_field_dict(&fields, false)
        }
        _ => Err(none()),
    }
}

fn size(value: &Literal) -> Result<usize> {
    let n = if let Literal::Int(n) = value { n.as_i64() } else { None };
    match n.map(usize::try_from) {
        Some(Ok(n)) => Ok(n),
        _ => bail!(Value, "offsets and sizes must be integers that are not negative"),
    }
}

/// `(name, format)` or `(name, format, shape)`
fn list_field(value: &Literal) -> Result<FieldSpec> {
    let items: &[Literal] = if let Literal::Tuple(items) = value { items } else { &[] };
    let (name, dtype) = match items {
        [name, format] => (name, dtype_of(format)?),
        [name, format, shape] => (name, with_item(dtype_of(format)?, shape)?),
        _ => bail!(Type, "a field is a tuple of a name, a format and maybe a shape"),
    };
    match name {
        Literal::Tuple(names) if let [title, name] = &names[..] => {
            field_spec(name, Some(title), dtype)
        }
        name => field_spec(name, None, dtype),
    }
}

/// `{'names': .., 'formats': .., 'offsets': .., 'titles': .., 'itemsize': .., 'aligned': ..}`
fn dict_dtype(value: &Literal) -> Result<DType> {
    let list = |key: &str| value.get(key).map(iterate).transpose();
    let names = list("names")?.unwrap_or_default();
    let formats = list("formats")?.unwrap_or_default();
    let (offsets, titles) = (list("offsets")?, list("titles")?);
    let same = |v: &Option<Vec<Literal>>| v.as_ref().is_none_or(|v| v.len() == names.len());
    if formats.len() != names.len() || !same(&offsets) || !same(&titles) {
        bail!(Value, "the lists of a dtype dictionary must have the same length");
    }
    let mut fields = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let title = titles.as_ref().map(|t| &t[i]);
        let mut spec = field_spec(name, title, dtype_of(&formats[i])?)?;
        spec.offset = offsets.as_ref().map(|o| size(&o[i])).transpose()?;
        fields.push(spec);
    }
    let itemsize = value.get("itemsize").map(size).transpose()?;
    let align = matches!(value.get("aligned"), Some(Literal::Bool(true)));
    DType::from_dict(&fields, itemsize, align)
}
