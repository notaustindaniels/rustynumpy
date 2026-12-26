//! `np.rec`: arrays with fields, made from columns, rows or bytes.
//!
//! In Rust these are ordinary structured arrays. What a `recarray` of NumPy adds is that
//! `r.x` is short for `r["x"]`; here it is `r.field("x")?`.
//!
//! ```
//! # use rustynumpy as np;
//! let people = np::rec::array([("Ada", 36, 1.65), ("Grace", 85, 1.68)], "U10,i4,f8")?;
//! assert_eq!(people.field("f1")?, [36, 85]);
//!
//! let options = np::rec::FromRecords::new().names("name,age,height");
//! let people = np::rec::array([("Ada", 36, 1.65), ("Grace", 85, 1.68)], options)?;
//! assert_eq!(people.field("name")?, ["Ada", "Grace"]);
//! # Ok::<(), np::Error>(())
//! ```

use crate::args::options::options;
use crate::args::{GivenDType, ListItem, Strings};
use crate::array::check_shape;
use crate::dtype::{Endian, dtype_of_fields};
use crate::error::Result;
use crate::files::array_of_bytes;
use crate::{Array, ArrayList, ArrayView, DType, Field, NewShape, Source};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::{self as engine, Error};

options! {
    /// Options of [`format_parser`]. `()` stands for the defaults.
    FormatParser {
        /// `titles=`: second names for the fields.
        titles: into(Strings) = Strings::default();
        /// `aligned=`: whether to place the fields as a C compiler does.
        aligned: flag;
        /// `byteorder=`: the order of the bytes, for all fields.
        byteorder: some(Endian);
    }
}

options! {
    /// Options of [`array()`], [`fromarrays`] and [`fromrecords`]. The dtype can also be given
    /// directly.
    FromRecords from dtype {
        /// `dtype=`: the names and dtypes of the fields.
        dtype: dtype;
        /// `shape=`: the shape of the result.
        shape: some_into(NewShape);
        /// `formats=`: the dtypes of the fields, like `"i4,f8"` or `["i4", "f8"]`, if there is no
        /// `dtype`. The default is what fits to the values.
        formats: into(Strings) = Strings::default();
        /// `names=`: the names of the fields, like `"x,y"` or `["x", "y"]`. The default is `f0`,
        /// `f1` and so on.
        names: into(Strings) = Strings::default();
        /// `titles=`: second names for the fields.
        titles: into(Strings) = Strings::default();
        /// `aligned=`: whether to place the fields as a C compiler does.
        aligned: flag;
        /// `byteorder=`: the order of the bytes, for all fields.
        byteorder: some(Endian);
    }
}

options! {
    /// Options of [`fromfile`] and [`fromstring`]. The dtype can also be given directly.
    FromFile from dtype {
        /// `dtype=`: the names and dtypes of the fields.
        dtype: dtype;
        /// `shape=`: the shape of the result. The default is as many records as there are.
        shape: some_into(NewShape);
        /// `offset=`: how many bytes to skip at the start.
        offset: integer = 0;
        /// `formats=`: the dtypes of the fields, like `"i4,f8"` or `["i4", "f8"]`, if there is no
        /// `dtype`.
        formats: into(Strings) = Strings::default();
        /// `names=`: the names of the fields, like `"x,y"` or `["x", "y"]`. The default is `f0`,
        /// `f1` and so on.
        names: into(Strings) = Strings::default();
        /// `titles=`: second names for the fields.
        titles: into(Strings) = Strings::default();
        /// `aligned=`: whether to place the fields as a C compiler does.
        aligned: flag;
        /// `byteorder=`: the order of the bytes, for all fields.
        byteorder: some(Endian);
    }
}

/// `np.rec.find_duplicate(list)`: the names that are in a list more than once.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::rec::find_duplicate(&["x", "y", "x", "z"]), ["x"]);
/// ```
pub fn find_duplicate<S: AsRef<str>>(list: &[S]) -> Vec<String> {
    let mut duplicates: Vec<String> = Vec::new();
    for (i, name) in list.iter().enumerate() {
        let name = name.as_ref();
        let is_in = |list: &[S]| list.iter().any(|other| other.as_ref() == name);
        if !is_in(&list[..i]) && is_in(&list[i + 1..]) {
            duplicates.push(name.to_owned());
        }
    }
    duplicates
}

/// `np.rec.format_parser(formats, names, titles, ...).dtype`: a structured dtype from the dtypes
/// and the names of its fields.
///
/// ```
/// # use rustynumpy as np;
/// let dtype = np::rec::format_parser("f8,i4,S5", ["x", "n", "label"], ())?;
/// assert_eq!(dtype, np::dtype([("x", "f8"), ("n", "i4"), ("label", "S5")])?);
/// // Fields without a name are called f1, f2, ...
/// let dtype = np::rec::format_parser(["f8", "i4"], "x", ())?;
/// assert_eq!(dtype.names().unwrap(), ["x", "f1"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a format is unknown, or a name is used twice.
#[track_caller]
pub fn format_parser(
    formats: impl Into<Strings>,
    names: impl Into<Strings>,
    options: impl Into<FormatParser>,
) -> Result<DType> {
    let options = options.into();
    let formats =
        formats_of(&formats.into())?.ok_or_else(|| Error::value("Need formats argument"))?;
    Ok(parse_formats(formats, &names.into(), &options)?)
}

/// The dtypes of the fields, unless there are none.
fn formats_of(formats: &Strings) -> engine::Result<Option<Vec<DType>>> {
    let formats = match formats.as_slice() {
        [] => return Ok(None),
        [one] => match crate::dtype(&one[..])? {
            dtype if dtype.names().is_none() => vec![dtype],
            dtype => dtype
                .fields()
                .into_iter()
                .map(|field| field.dtype)
                .collect(),
        },
        list => list
            .iter()
            .map(|format| crate::dtype(&format[..]))
            .collect::<Result<_>>()?,
    };
    Ok(Some(formats))
}

/// `format_parser(formats, names, ...)`
fn parse_formats(
    formats: Vec<DType>,
    names: &Strings,
    options: &FormatParser,
) -> engine::Result<DType> {
    let mut names: Vec<String> = names
        .split_commas()
        .into_iter()
        .take(formats.len())
        .map(|name| name.trim().to_owned())
        .collect();
    names.extend((names.len()..formats.len()).map(|i| format!("f{i}")));
    let duplicates = find_duplicate(&names);
    if !duplicates.is_empty() {
        let list: Vec<String> = duplicates.iter().map(|name| repr_str(name)).collect();
        return Err(Error::value(format!(
            "Duplicate field names: [{}]",
            list.join(", ")
        )));
    }
    let titles = options.titles.as_slice().iter().map(|title| title.trim());
    let mut titles = titles.map(str::to_owned);
    let fields = names.into_iter().zip(formats).map(|(name, dtype)| Field {
        name,
        dtype,
        offset: 0,
        title: titles.next(),
    });
    let dtype = dtype_of_fields(fields, options.aligned)?;
    Ok(match options.byteorder {
        Some(order) => dtype.new_byteorder(order),
        None => dtype,
    })
}

/// The dtype by one of the two ways to give it.
macro_rules! given_dtype {
    ($options:expr) => {{
        let options = &$options;
        let parser = FormatParser {
            titles: options.titles.clone(),
            aligned: options.aligned,
            byteorder: options.byteorder,
        };
        given_dtype(&options.dtype, &options.formats, &options.names, &parser)
    }};
}

fn given_dtype(
    dtype: &GivenDType,
    formats: &Strings,
    names: &Strings,
    parser: &FormatParser,
) -> engine::Result<Option<DType>> {
    if let Some(dtype) = dtype.get()? {
        return Ok(Some(dtype.clone()));
    }
    formats_of(formats)?
        .map(|formats| parse_formats(formats, names, parser))
        .transpose()
}

/// `np.rec.fromarrays(arrayList, dtype, ...)`: a structured array from its columns.
///
/// ```
/// # use rustynumpy as np;
/// use np::rec::FromRecords;
/// let x = np::array([1.5, 2.5, 3.5]);
/// let points = np::rec::fromarrays((&x, [1, 2, 3]), FromRecords::new().names("x,n"))?;
/// assert_eq!(points.dtype(), np::dtype([("x", "f8"), ("n", "i8")])?);
/// assert_eq!(points.field("x")?, x);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Without a dtype the fields have those of the arrays, which are copied.
///
/// # Errors
/// If the arrays have different shapes, or are not as many as the fields.
#[track_caller]
pub fn fromarrays(array_list: impl ArrayList, options: impl Into<FromRecords>) -> Result<Array> {
    Ok(from_columns(&array_list.views(), &options.into())?)
}

fn from_columns(columns: &[ArrayView<'_>], options: &FromRecords) -> engine::Result<Array> {
    let dtype = match given_dtype!(options)? {
        Some(dtype) => dtype,
        None => {
            let formats = columns.iter().map(ArrayView::dtype).collect();
            let parser = FormatParser {
                titles: options.titles.clone(),
                aligned: options.aligned,
                byteorder: options.byteorder,
            };
            parse_formats(formats, &options.names, &parser)?
        }
    };
    let fields = dtype.fields();
    if fields.len() != columns.len() || columns.is_empty() {
        return Err(Error::value(
            "mismatch between the number of fields and the number of arrays",
        ));
    }
    // The elements of fields can be arrays, whose axes the columns have at the end.
    let inner_ndim = |field: &Field| field.dtype.subdtype().map_or(0, |(_, shape)| shape.len());
    let shape = match &options.shape {
        Some(shape) => shape.0.0.to_vec(),
        None => crate::dims_of(columns[0].shape()).to_vec(),
    };
    let shape = &shape[..shape.len().saturating_sub(inner_ndim(&fields[0]))];
    let mut array = Array::zeroed(shape, &dtype)?;
    for (i, (column, field)) in columns.iter().zip(&fields).enumerate() {
        let ndim = column.ndim().saturating_sub(inner_ndim(field));
        if *crate::dims_of(&column.shape()[..ndim]) != *shape {
            return Err(Error::value(format!(
                "array-shape mismatch in array {i} (\"{}\")",
                field.name
            )));
        }
        array.field_mut(&field.name)?.assign(column)?;
    }
    Ok(array)
}

/// Rows with values of different types, for [`np::rec::array`](array()): a slice, a `Vec` or a
/// `[T; N]` of tuples with up to 12 numbers, strings or arrays.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of records",
    label = "expected a list of tuples like `[(\"a\", 1, 2.5), (\"b\", 2, 3.5)]`",
    note = "use `np::rec::fromarrays` if you have the columns"
)]
pub trait Records {
    /// The values of each field.
    #[doc(hidden)]
    fn columns(&self) -> Vec<Array>;
}

/// A tuple.
#[doc(hidden)]
pub trait Record: Sized {
    /// Integers without a type are `int64` in literals like `[(1, 2), (3, 4)]`, as they are in
    /// [`np::array`](crate::array()).
    fn columns(records: &[Self], is_literal: bool) -> Vec<Array>;
}

impl<R: Records + ?Sized> Records for &R {
    fn columns(&self) -> Vec<Array> {
        (**self).columns()
    }
}

impl<R: Record> Records for [R] {
    fn columns(&self) -> Vec<Array> {
        R::columns(self, false)
    }
}

impl<R: Record> Records for Vec<R> {
    fn columns(&self) -> Vec<Array> {
        R::columns(self, false)
    }
}

impl<R: Record, const N: usize> Records for [R; N] {
    fn columns(&self) -> Vec<Array> {
        R::columns(self, true)
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: ListItem + Clone),*> Record for ($($T,)*) {
            fn columns(records: &[Self], is_literal: bool) -> Vec<Array> {
                vec![$({
                    let column: Vec<$T> = records.iter().map(|record| record.$i.clone()).collect();
                    let column = match is_literal {
                        true => $T::literal(&column),
                        false => $T::view(&column),
                    };
                    column.into_owned()
                }),*]
            }
        }
    )*};
}

tuples! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
    (A 0 B 1 C 2 D 3 E 4)
    (A 0 B 1 C 2 D 3 E 4 F 5)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7 I 8)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7 I 8 J 9)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7 I 8 J 9 K 10)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7 I 8 J 9 K 10 L 11)
}

/// `np.rec.fromrecords(recList, dtype, ...)`: a structured array from a list of tuples.
///
/// ```
/// # use rustynumpy as np;
/// let rows = [(456, "dbe", 1.2), (2, "de", 1.3)];
/// let records = np::rec::fromrecords(rows, np::rec::FromRecords::new().names("n,name,x"))?;
/// assert_eq!(records.field("name")?, ["dbe", "de"]);
/// assert_eq!(records.dtype(), np::dtype([("n", "i8"), ("name", "U3"), ("x", "f8")])?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a value cannot be converted, or a tuple does not have as many values as there are fields.
#[track_caller]
pub fn fromrecords(rec_list: impl Records, options: impl Into<FromRecords>) -> Result<Array> {
    let mut options = options.into();
    let shape = options.shape.take();
    let array = from_columns(&views(&rec_list.columns()), &options)?;
    match shape {
        Some(shape) => Ok(array.reshaped(&shape.0.0)?.into_owned()),
        None => Ok(array),
    }
}

fn views<'a>(columns: &'a [Array]) -> Vec<ArrayView<'a>> {
    columns.iter().map(|column| column.view()).collect()
}

/// `np.rec.array(obj, dtype, ...)`: a structured array from a list of tuples.
///
/// ```
/// # use rustynumpy as np;
/// let dtype = [("name", "U10"), ("age", "i4")];
/// let people = np::rec::array([("Ada", 36), ("Grace", 85)], dtype)?;
/// assert_eq!(people.field("age")?.max(())?.item::<i32>()?, 85);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is the same as [`fromrecords`]. What else NumPy's function accepts has functions of its
/// own: [`fromarrays`], [`fromstring`] and [`fromfile`].
///
/// # Errors
/// If a value cannot be converted, or a tuple does not have as many values as there are fields.
#[track_caller]
pub fn array(obj: impl Records, options: impl Into<FromRecords>) -> Result<Array> {
    fromrecords(obj, options)
}

/// `np.rec.fromstring(datastring, dtype, ...)`: a structured array from its bytes.
///
/// ```
/// # use rustynumpy as np;
/// let bytes = [1, 0, 7, 2, 0, 8];
/// let records = np::rec::fromstring(bytes, [("id", "<u2"), ("kind", "u1")])?;
/// assert_eq!(records.field("id")?, [1, 2]);
/// assert_eq!(records.field("kind")?, [7, 8]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Bytes at the end that are fewer than a record are ignored.
///
/// # Errors
/// If there is no dtype, or there are fewer bytes than the shape needs.
#[track_caller]
pub fn fromstring(datastring: impl AsRef<[u8]>, options: impl Into<FromFile>) -> Result<Array> {
    let options = options.into();
    let Some(dtype) = given_dtype!(options)? else {
        return Err(Error::type_("fromstring() needs a 'dtype' or 'formats' argument").into());
    };
    let bytes = datastring.as_ref();
    let offset = usize::try_from(options.offset).ok();
    let Some(bytes) = offset.and_then(|offset| bytes.get(offset..)) else {
        return Err(Error::value(format!(
            "offset must be non-negative and no greater than buffer length ({})",
            bytes.len()
        ))
        .into());
    };
    let shape = shape_for(&options, &dtype, bytes.len())?;
    let size = check_shape(&shape, dtype.itemsize())? * dtype.itemsize();
    let Some(bytes) = bytes.get(..size) else {
        return Err(Error::type_("buffer is too small for requested array").into());
    };
    Ok(array_of_bytes(bytes, &dtype)?
        .reshaped(&shape)?
        .into_owned())
}

/// The shape of the result, where -1 becomes as much as fits to the number of bytes.
fn shape_for(options: &FromFile, dtype: &DType, len: usize) -> engine::Result<Vec<isize>> {
    let mut shape = match &options.shape {
        Some(shape) => shape.0.0.to_vec(),
        None => vec![-1],
    };
    if let Some(unknown) = shape.iter().position(|&dim| dim == -1) {
        shape[unknown] = 1;
        let size = check_shape(&shape, dtype.itemsize())? * dtype.itemsize();
        shape[unknown] = len.checked_div(size).unwrap_or(0) as isize;
    }
    Ok(shape)
}

/// `np.rec.fromfile(fd, dtype, ...)`: a structured array from a file that contains its bytes.
///
/// ```
/// # use rustynumpy as np;
/// let points = np::rec::array([(0.5, 10, "a"), (1.5, 20, "b")], "f8,i4,S5")?;
/// let mut file = Vec::new();
/// points.tofile(&mut file, ())?;
/// let options = np::rec::FromFile::new().formats("f8,i4,S5").names("x,n,label");
/// assert_eq!(np::rec::fromfile(&file, options)?.field("n")?, [10, 20]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The file is a path or another [`Source`], as in [`np::fromfile`](crate::fromfile).
///
/// # Errors
/// If there is no dtype, or the file is too short for the shape.
#[track_caller]
pub fn fromfile(fd: impl Source, options: impl Into<FromFile>) -> Result<Array> {
    let options = options.into();
    let Some(dtype) = given_dtype!(options)? else {
        return Err(Error::type_("fromfile() needs a 'dtype' or 'formats' argument").into());
    };
    Ok(fd.read_with(|mut input| {
        input.skip(options.offset)?;
        let is_known = |shape: &NewShape| !shape.0.0.contains(&-1);
        let bytes = match options.shape.as_ref().is_some_and(is_known) {
            true => {
                let shape = shape_for(&options, &dtype, 0)?;
                let size = check_shape(&shape, dtype.itemsize())? * dtype.itemsize();
                let bytes = input.read_up_to(size)?;
                if bytes.len() < size {
                    return Err(Error::value(
                        "Not enough bytes left in file for specified shape and type.",
                    ));
                }
                bytes
            }
            false => input.read_all()?,
        };
        let shape = shape_for(&options, &dtype, bytes.len())?;
        let size = check_shape(&shape, dtype.itemsize())? * dtype.itemsize();
        let array = array_of_bytes(&bytes[..size], &dtype)?;
        Ok(array.reshaped(&shape)?.into_owned())
    })?)
}
