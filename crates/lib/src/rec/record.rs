//! `record`: an element of a record array.

use std::fmt;

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::dtype::Field;
use rustynumpy_core::object;
use rustynumpy_core::printing::{array_format, scalar_format, scalar_repr, scalar_str};
use rustynumpy_core::{DType, Index, NdArray, Result, Scalar, TypeNum, bail, err};

use super::recarray::{RecValue, with_type_of, write_or_error};

/// Element of a structured array whose fields are attributes (`np.record`). It shares the memory
/// of the array it was taken from.
///
/// ```
/// use rustynumpy_lib::rec;
/// let r = rec::fromrecords([(1i64, "one"), (2, "two")])?;
/// let two = r.i(1)?.into_record().unwrap();
/// two.set_attr("f0", 22)?;
/// assert_eq!(two.pprint()?, "f0: 22\nf1: two");
/// assert_eq!(r.i(1)?.to_string(), "(22, 'two')");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct Record(NdArray);

impl Record {
    /// The caller gives an array without dimensions, whose elements have fields.
    pub(super) fn new(a: NdArray) -> Record {
        Record(a)
    }

    /// The only element of `a` as a record that shares its memory (`a[()]` with the dtype
    /// `(np.record, a.dtype)`).
    pub fn from_array(a: &NdArray) -> Result<Record> {
        if a.ndim() != 0 || a.dtype().num() != TypeNum::Void || a.dtype().names().is_none() {
            bail!(Type, "a record is an element with fields, not {:?}", a.dtype());
        }
        let dtype = a.dtype().to_record()?;
        Ok(Record(a.view().with_dtype(dtype)))
    }

    /// The record as an array without dimensions, with the same memory.
    pub fn as_array(&self) -> &NdArray {
        &self.0
    }
    /// See [`Record::as_array`].
    pub fn into_array(self) -> NdArray {
        self.0
    }

    /// The dtype, which has the record type.
    pub fn dtype(&self) -> &DType {
        self.0.dtype()
    }

    /// `len(record)`: the number of fields.
    pub fn len(&self) -> usize {
        self.dtype().len()
    }
    /// Has the record no fields?
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn field(&self, name: &str) -> Result<&Field> {
        let missing = || err!(Attribute, "'record' object has no attribute '{name}'");
        self.dtype().field(name).ok_or_else(missing)
    }

    fn records(&self, a: NdArray) -> Result<RecValue> {
        let a = with_type_of(self.dtype(), a)?;
        Ok(if a.ndim() == 0 { RecValue::Record(Record(a)) } else { RecValue::Array(a) })
    }

    /// `record.name`: the value of a field, given by its name or title. Fields of its own make it
    /// a record again.
    pub fn attr(&self, name: &str) -> Result<RecValue> {
        let field = self.field(name)?;
        let value = self.0.getfield(&field.dtype, field.offset as isize)?;
        if value.dtype().names().is_some() {
            return self.records(value);
        }
        Ok(RecValue::Array(value))
    }

    /// `record.name = value`
    pub fn set_attr(&self, name: &str, value: impl IntoArray) -> Result<()> {
        let field = self.field(name)?;
        self.0.getfield(&field.dtype, field.offset as isize)?.set_index(&[], value)
    }

    /// The name of the field at a position.
    fn name_at(&self, index: isize) -> Result<&str> {
        let mut names = self.dtype().names().into_iter().flatten();
        let i = if index < 0 { index.checked_add_unsigned(self.len()) } else { Some(index) };
        i.and_then(|i| names.nth(usize::try_from(i).ok()?))
            // NumPy has counted from the end already, and prints a C `int`.
            .ok_or_else(|| err!(Index, "invalid index ({})", i.unwrap_or(index) as i32))
    }

    /// `record[index]` for the name or the position of a field, or a list of names.
    pub fn get(&self, index: impl Into<Index>) -> Result<RecValue> {
        let index = match index.into() {
            Index::Int(i) => Index::Field(self.name_at(i)?.to_owned()),
            index => index,
        };
        let is_array = matches!(index, Index::Ellipsis);
        let value = self.0.index(&[index])?;
        if is_array || value.ndim() > 0 || value.dtype().names().is_none() {
            return Ok(RecValue::Array(value));
        }
        self.records(value)
    }

    /// `record[index] = value` for the name or the position of a field.
    pub fn set(&self, index: impl Into<Index>, value: impl IntoArray) -> Result<()> {
        let name = match index.into() {
            Index::Int(i) => self.name_at(i)?.to_owned(),
            Index::Field(name) => name,
            _ => bail!(Index, "invalid index"),
        };
        self.0.field_view(&name)?.set_index(&[], value)
    }

    /// The names and values of all fields, one on each line.
    pub fn pprint(&self) -> Result<String> {
        let names: Vec<&str> = self.dtype().names().into_iter().flatten().collect();
        let Some(width) = names.iter().map(|name| name.chars().count()).max() else {
            bail!(Value, "max() iterable argument is empty");
        };
        let rows = names.iter().map(|name| {
            let value = match self.attr(name)? {
                RecValue::Array(a) if a.ndim() > 0 => array_format(&a, "")?,
                RecValue::Array(a) => match a.to_scalar()? {
                    Scalar::Object(o) => object::runtime().str(&o)?,
                    value => scalar_format(&value, "")?,
                },
                RecValue::Records(r) => r.to_str()?,
                RecValue::Record(r) => r.to_str()?,
            };
            Ok(format!("{name:>width$}: {value}"))
        });
        Ok(rows.collect::<Result<Vec<_>>>()?.join("\n"))
    }

    /// `str(record)`
    pub fn to_str(&self) -> Result<String> {
        scalar_str(&self.0.to_scalar()?)
    }
    /// `repr(record)`
    pub fn to_repr(&self) -> Result<String> {
        scalar_repr(&self.0.to_scalar()?)
    }
}

/// `str(record)`. Errors become part of the text.
impl fmt::Display for Record {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_str())
    }
}
/// `repr(record)`. Errors become part of the text.
impl fmt::Debug for Record {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_repr())
    }
}

impl IntoArray for Record {
    fn into_nested(self) -> Nested {
        Nested::Scalars(self.0)
    }
}
impl IntoArray for &Record {
    fn into_nested(self) -> Nested {
        Nested::Scalars(self.0.clone())
    }
}
