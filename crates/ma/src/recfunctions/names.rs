//! What the fields of a dtype are called and how they contain each other.

use rustynumpy_core::{DType, Result, bail};

use super::names_of;

/// An entry of [`get_names`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FieldName {
    Name(String),
    /// The name of a field with fields of its own, and theirs.
    Nested(String, Vec<FieldName>),
}

/// The names of all fields, together with those inside of them: `get_names(dtype)`.
///
/// ```
/// use rustynumpy_core::dtype::FieldSpec;
/// use rustynumpy_core::DType;
/// use rustynumpy_ma::recfunctions::{get_fieldstructure, get_names, get_names_flat};
/// let inner = DType::from_list(&[FieldSpec::new("x", DType::I32)], false)?;
/// let fields = [FieldSpec::new("a", DType::F64), FieldSpec::new("b", inner)];
/// let dtype = DType::from_list(&fields, false)?;
/// assert_eq!(format!("{:?}", get_names(&dtype)?), r#"[Name("a"), Nested("b", [Name("x")])]"#);
/// assert_eq!(get_names_flat(&dtype)?, ["a", "b", "x"]);
/// assert_eq!(get_fieldstructure(&dtype)?[2], ("x".to_owned(), vec!["b".to_owned()]));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn get_names(adtype: &DType) -> Result<Vec<FieldName>> {
    let entry = |name: String| {
        let current = &adtype.get_field(&name)?.dtype;
        Ok(match current.names() {
            Some(_) => {
                let inner = get_names(current)?;
                FieldName::Nested(name, inner)
            }
            None => FieldName::Name(name),
        })
    };
    names_of(adtype)?.into_iter().map(entry).collect()
}

/// The names of all fields in one list, each followed by those inside of it.
pub fn get_names_flat(adtype: &DType) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for name in names_of(adtype)? {
        let current = &adtype.get_field(&name)?.dtype;
        out.push(name);
        if current.names().is_some() {
            out.extend(get_names_flat(current)?);
        }
    }
    Ok(out)
}

/// Names and dtypes of the innermost fields. A dtype without fields is a single one without a
/// name. Fields with titles are an error, as in NumPy.
///
/// ```
/// use rustynumpy_core::DType;
/// use rustynumpy_ma::recfunctions::flatten_descr;
/// let fields = flatten_descr(&"i4, f8".parse()?)?;
/// assert_eq!(fields, [("f0".to_owned(), DType::I32), ("f1".to_owned(), DType::F64)]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn flatten_descr(ndtype: &DType) -> Result<Vec<(String, DType)>> {
    let Some(fields) = ndtype.fields() else {
        return Ok(vec![(String::new(), ndtype.clone())]);
    };
    let mut out = Vec::new();
    for f in fields {
        if f.title.is_some() {
            bail!(Value, "too many values to unpack (expected 2)");
        }
        if f.dtype.names().is_some() {
            out.extend(flatten_descr(&f.dtype)?);
        } else {
            out.push((f.name.clone(), f.dtype.clone()));
        }
    }
    Ok(out)
}

/// For the name of every field, the names of the fields around it:
/// `get_fieldstructure(dtype)`.
pub fn get_fieldstructure(adtype: &DType) -> Result<Vec<(String, Vec<String>)>> {
    get_fieldstructure_with(adtype, None, Vec::new())
}

/// `get_fieldstructure(dtype, lastname, parents)`: `lastname` is the field that has the dtype,
/// and `parents` what is known already. Python has a dictionary there: an entry for a name
/// takes the place of an older one.
pub fn get_fieldstructure_with(
    adtype: &DType,
    lastname: Option<&str>,
    mut parents: Vec<(String, Vec<String>)>,
) -> Result<Vec<(String, Vec<String>)>> {
    add_structure(adtype, lastname.filter(|name| !name.is_empty()), &mut parents)?;
    Ok(parents)
}

fn add_structure(
    adtype: &DType,
    lastname: Option<&str>,
    parents: &mut Vec<(String, Vec<String>)>,
) -> Result<()> {
    fn insert(parents: &mut Vec<(String, Vec<String>)>, name: &str, value: Vec<String>) {
        match parents.iter_mut().find(|(key, _)| key == name) {
            Some((_, old)) => *old = value,
            None => parents.push((name.to_owned(), value)),
        }
    }
    let last = || lastname.map(str::to_owned);
    for name in names_of(adtype)? {
        let current = &adtype.get_field(&name)?.dtype;
        if current.names().is_some() {
            insert(parents, &name, last().into_iter().collect());
            add_structure(current, Some(name.as_str()), parents)?;
        } else {
            let known = parents.iter().find(|(key, _)| Some(key.as_str()) == lastname);
            let mut path = known.map(|(_, path)| path.clone()).unwrap_or_default();
            path.extend(last());
            insert(parents, &name, path);
        }
    }
    Ok(())
}
