//! `recarray`: arrays whose fields are attributes.

use std::fmt;
use std::ops::Deref;

use rustynumpy_core::args::{IntoNewShape, SignedArg, fmt_tuple};
use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::index::IntoIndex;
use rustynumpy_core::printing::{Array2StringOpts, Legacy, array2string_with, get_printoptions};
use rustynumpy_core::raw::Buffer;
use rustynumpy_core::{DType, Ellipsis, Index, NdArray, Order, Result, TypeNum, bail, err};

use super::format::{self, FieldNames, FormatParserOpts, Formats};
use super::memory::{self, RecShape};
use super::record::Record;

/// Array whose elements are [`Record`]s (`np.rec.recarray`). Dereferences to the plain array,
/// whose dtype has the record type (see [`DType::is_record`]) if it has fields.
///
/// ```
/// use rustynumpy_lib::rec::RecArray;
/// let r = RecArray::new(2, "i4, f8")?;
/// r.set_attr("f1", [0.5, 1.5])?;
/// r.set_i(0, (7, 2.5))?;
/// assert_eq!(r.attr("f1")?.into_array().to_vec::<f64>()?, [2.5, 1.5]);
/// let record = r.i(0)?.into_record().unwrap();
/// assert_eq!(record.to_string(), "(7, 2.5)");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct RecArray(NdArray);

/// Options of [`RecArray::new_with`].
#[derive(Clone)]
pub struct RecArrayOpts {
    /// The dtype. By default it is made of `formats`, `names`, `titles`, `aligned` and
    /// `byteorder`, which have no effect if it is given.
    pub dtype: Option<DType>,
    /// Memory that the array uses instead of its own.
    pub buf: Option<Buffer>,
    /// Where the elements start in `buf`, in bytes.
    pub offset: isize,
    /// Bytes from one element to the next along each axis.
    pub strides: Option<Vec<isize>>,
    pub formats: Option<Formats>,
    pub names: Option<FieldNames>,
    pub titles: Option<Vec<String>>,
    pub byteorder: Option<String>,
    pub aligned: bool,
    /// The order of new memory, and of a buffer without `strides`.
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

/// The memory shows only as its presence.
impl fmt::Debug for RecArrayOpts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecArrayOpts")
            .field("buf", &self.buf.is_some())
            .field("dtype", &self.dtype)
            .field("offset", &self.offset)
            .field("strides", &self.strides)
            .field("formats", &self.formats)
            .field("names", &self.names)
            .field("titles", &self.titles)
            .field("byteorder", &self.byteorder)
            .field("aligned", &self.aligned)
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

impl Default for RecArrayOpts {
    fn default() -> Self {
        RecArrayOpts {
            dtype: None,
            buf: None,
            offset: 0,
            strides: None,
            formats: None,
            names: None,
            titles: None,
            byteorder: None,
            aligned: false,
            order: Order::C,
            __more: (),
        }
    }
}

/// What an index or a field of a record array is.
#[derive(Clone, Debug)]
pub enum RecValue {
    /// Values without fields, or a value on its own as an array without dimensions.
    Array(NdArray),
    Records(RecArray),
    /// A single element with fields.
    Record(Record),
}

impl RecValue {
    /// The values as a plain array, which shares their memory.
    pub fn as_array(&self) -> &NdArray {
        match self {
            RecValue::Array(a) => a,
            RecValue::Records(r) => r,
            RecValue::Record(r) => r.as_array(),
        }
    }
    /// See [`RecValue::as_array`].
    pub fn into_array(self) -> NdArray {
        match self {
            RecValue::Array(a) => a,
            RecValue::Records(r) => r.0,
            RecValue::Record(r) => r.into_array(),
        }
    }
    /// The record array, if it is one.
    pub fn into_records(self) -> Option<RecArray> {
        if let RecValue::Records(r) = self { Some(r) } else { None }
    }
    /// The record, if it is one.
    pub fn into_record(self) -> Option<Record> {
        if let RecValue::Record(r) = self { Some(r) } else { None }
    }
}

/// `str(value)`
impl fmt::Display for RecValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecValue::Record(r) => r.fmt(f),
            other => other.as_array().fmt(f),
        }
    }
}

/// A field, by its name or title, or by its position. Negative positions count from the end.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FieldKey {
    Name(String),
    Position(isize),
}

impl From<&str> for FieldKey {
    fn from(name: &str) -> FieldKey {
        FieldKey::Name(name.to_owned())
    }
}
impl From<String> for FieldKey {
    fn from(name: String) -> FieldKey {
        FieldKey::Name(name)
    }
}
macro_rules! positions {
    ($($t:ty),*) => {$(
        impl From<$t> for FieldKey {
            fn from(position: $t) -> FieldKey {
                FieldKey::Position(position.to_isize())
            }
        }
    )*};
}
positions!(i32, i64, isize, usize);

/// `obj.view(dtype=(dtype.type, obj.dtype))`: nested fields get the scalar type of the outer ones.
pub(super) fn with_type_of(dtype: &DType, a: NdArray) -> Result<NdArray> {
    let class = DType::builtin(dtype.num()).with_scalar_type(dtype.scalar_type().cloned());
    a.view_dtype(class.with_view(a.dtype())?)
}

/// The position that an index has for each axis if it selects a single element, which Python
/// gives as a scalar.
fn element_position(index: &[Index], ndim: usize) -> Option<Vec<Index>> {
    if index.len() != ndim {
        return None;
    }
    let position = |entry: &Index| match entry {
        Index::Int(i) => Some(Index::Int(*i)),
        Index::Array(a) if a.ndim() == 0 && a.dtype().num().is_integer() => {
            let i = a.astype(DType::I64).ok()?.item::<i64>().ok()?;
            Some(Index::Int(i as isize))
        }
        _ => None,
    };
    index.iter().map(position).collect()
}

impl RecArray {
    /// New record array of zeros.
    pub fn new(shape: impl Into<RecShape>, dtype: impl IntoDType) -> Result<RecArray> {
        let opts = RecArrayOpts { dtype: Some(dtype.into_dtype()?), ..Default::default() };
        RecArray::new_with(shape, &opts)
    }

    /// `np.rec.recarray(shape, dtype, buf, offset, strides, formats, names, titles, byteorder,
    /// aligned, order)`. New memory is filled with zeros.
    ///
    /// ```
    /// use rustynumpy_lib::rec::{RecArray, RecArrayOpts};
    /// let opts = RecArrayOpts {
    ///     formats: Some("u1, >u2".into()),
    ///     names: Some("a, b".into()),
    ///     buf: Some(b"\0\x01\0\x02\x03\0\x04".into()),
    ///     offset: 1,
    ///     ..Default::default()
    /// };
    /// let r = RecArray::new_with(2, &opts)?;
    /// assert_eq!(r.to_string(), "[(1, 2) (3, 4)]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn new_with(shape: impl Into<RecShape>, opts: &RecArrayOpts) -> Result<RecArray> {
        let dtype = match &opts.dtype {
            Some(dtype) => dtype.clone(),
            None => {
                let names = FormatParserOpts {
                    names: opts.names.clone(),
                    titles: opts.titles.clone(),
                    aligned: opts.aligned,
                    byteorder: opts.byteorder.clone(),
                    ..Default::default()
                };
                format::parse(opts.formats.as_ref(), &names)?
            }
        };
        let buf = opts.buf.clone().map(memory::bytes_of).transpose()?;
        let strides = opts.strides.as_deref();
        let shape = shape.into().lengths();
        let dtype = dtype.to_record()?;
        memory::ndarray(&shape, &dtype, buf.as_ref(), opts.offset, strides, opts.order)
            .map(RecArray)
    }

    /// `a.view(np.recarray)`: the same memory. Elements with fields become records.
    pub fn from_ndarray(a: NdArray) -> RecArray {
        let dtype = a.dtype();
        let is_plain = dtype.num() == TypeNum::Void && dtype.names().is_some();
        if !is_plain || dtype.is_record() {
            return RecArray(a);
        }
        let dtype = dtype.to_record().expect("the fields of a valid dtype");
        RecArray(a.view().with_dtype(dtype))
    }

    /// The plain array with the same memory.
    pub fn as_array(&self) -> &NdArray {
        &self.0
    }
    /// See [`RecArray::as_array`].
    pub fn into_array(self) -> NdArray {
        self.0
    }

    /// What NumPy makes of a plain result.
    fn wrap(&self, a: NdArray) -> Result<RecValue> {
        if a.dtype().names().is_none() {
            return Ok(RecValue::Array(a));
        }
        let a = if a.dtype().num() == TypeNum::Void { with_type_of(self.dtype(), a)? } else { a };
        Ok(RecValue::Records(RecArray::from_ndarray(a)))
    }

    /// `r.name`: the values of a field, given by its name or title. In contrast to NumPy, names
    /// that arrays have for something else work, too.
    pub fn attr(&self, name: &str) -> Result<RecValue> {
        match self.dtype().field(name) {
            Some(f) => self.wrap(self.0.getfield(&f.dtype, f.offset as isize)?),
            None => bail!(Attribute, "recarray has no attribute {name}"),
        }
    }

    /// `r.name = value`
    pub fn set_attr(&self, name: &str, value: impl IntoArray) -> Result<()> {
        match self.dtype().field(name) {
            Some(f) => {
                self.0.require_writeable("assignment destination")?;
                self.0.getfield(&f.dtype, f.offset as isize)?.set_i(Ellipsis, value)
            }
            None => bail!(Attribute, "record array has no attribute {name}"),
        }
    }

    /// The name behind a key.
    fn field_name(&self, key: FieldKey) -> Result<String> {
        let no_fields = || err!(Type, "'NoneType' object is not subscriptable");
        let mut names = self.dtype().names().ok_or_else(no_fields)?;
        match key {
            FieldKey::Position(i) => {
                let i = if i < 0 { i.checked_add_unsigned(names.len()) } else { Some(i) };
                let name = i.and_then(|i| names.nth(usize::try_from(i).ok()?));
                name.map(str::to_owned).ok_or_else(|| err!(Index, "tuple index out of range"))
            }
            FieldKey::Name(name) if self.dtype().field(&name).is_some() => Ok(name),
            FieldKey::Name(name) => Err(err!(Key, "{name}")),
        }
    }

    /// `r.field(key)`: like [`attr`](RecArray::attr), also for the position of a field.
    pub fn field(&self, key: impl Into<FieldKey>) -> Result<RecValue> {
        self.attr(&self.field_name(key.into())?)
    }

    /// `r.field(key, value)`: like [`set_attr`](RecArray::set_attr), also for the position of a
    /// field.
    pub fn set_field(&self, key: impl Into<FieldKey>, value: impl IntoArray) -> Result<()> {
        self.set_attr(&self.field_name(key.into())?, value)
    }

    /// `r[index]`
    pub fn i(&self, index: impl IntoIndex) -> Result<RecValue> {
        self.index(&index.into_index())
    }

    /// `r[index]` for a list of entries: see [`RecArray::i`].
    pub fn index(&self, index: &[Index]) -> Result<RecValue> {
        let Some(position) = element_position(index, self.ndim()) else {
            return self.wrap(self.0.index(index)?);
        };
        let element = self.0.basic_view(&position)?;
        if element.dtype().names().is_some() && element.dtype().num() == TypeNum::Void {
            return Ok(RecValue::Record(Record::new(element)));
        }
        element.copy().map(RecValue::Array)
    }

    /// `r[index] = value`
    pub fn set_i(&self, index: impl IntoIndex, value: impl IntoArray) -> Result<()> {
        self.0.set_i(index, value)
    }

    /// `r.copy()`
    pub fn copy(&self) -> Result<RecArray> {
        self.0.copy().map(RecArray)
    }

    /// `r.view(dtype)`: the same bytes as another dtype, whose elements become records if they
    /// have fields.
    pub fn view_dtype(&self, dtype: impl IntoDType) -> Result<RecArray> {
        self.0.view_dtype(dtype).map(RecArray::from_ndarray)
    }

    /// `r.reshape(shape)`
    pub fn reshape(&self, shape: impl IntoNewShape) -> Result<RecArray> {
        self.0.reshape(shape).map(RecArray)
    }

    /// `str(r)`
    pub fn to_str(&self) -> Result<String> {
        rustynumpy_core::printing::array_str(&self.0)
    }

    /// `repr(r)`: a call of [`array`](super::array) if the elements are records or have no fields.
    pub fn to_repr(&self) -> Result<String> {
        let mut dtype = self.dtype().clone();
        let is_void = dtype.num() == TypeNum::Void;
        let is_record = dtype.is_record();
        let (prefix, suffix) = match is_record || !is_void {
            true => ("rec.array(", ")"),
            false => ("array(", ").view(numpy.recarray)"),
        };
        if is_record {
            dtype = dtype.with_scalar_type(None);
        }
        let list = if self.size() > 0 || self.shape() == [0] {
            let opts = Array2StringOpts {
                separator: ", ".to_owned(),
                prefix: prefix.to_owned(),
                suffix: ",".to_owned(),
                ..Default::default()
            };
            array2string_with(&self.0, &opts)?
        } else {
            format!("[], shape={}", fmt_tuple(self.shape()))
        };
        // A space that old versions had at the end of the line.
        let space = if get_printoptions()?.legacy <= Legacy::V1_13 { " " } else { "" };
        let indent = prefix.len();
        Ok(format!("{prefix}{list},{space}\n{:indent$}dtype={dtype}{suffix}", ""))
    }
}

/// `str(r)`. Errors become part of the text.
impl fmt::Display for RecArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
/// `repr(r)`, see [`RecArray::to_repr`]. Errors become part of the text.
impl fmt::Debug for RecArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_repr())
    }
}

/// Write a text, or what went wrong with it, because these traits must not fail.
pub(super) fn write_or_error(f: &mut fmt::Formatter<'_>, text: Result<String>) -> fmt::Result {
    match text {
        Ok(text) => f.pad(&text),
        Err(e) => write!(f, "<unprintable: {e}>"),
    }
}

impl Deref for RecArray {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.0
    }
}
impl From<RecArray> for NdArray {
    fn from(r: RecArray) -> NdArray {
        r.0
    }
}
impl IntoArray for RecArray {
    fn into_nested(self) -> Nested {
        Nested::Array(self.0)
    }
}
impl IntoArray for &RecArray {
    fn into_nested(self) -> Nested {
        Nested::Array(self.0.clone())
    }
}
