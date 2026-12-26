//! `fromarrays`, `fromrecords`, `fromstring`, `fromfile` and `array`.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use rustynumpy_core::args::NewShape;
use rustynumpy_core::create::{self, ArrayOpts, IntoArray, Nested};
use rustynumpy_core::dtype::pep3118::{Placement, format_of};
use rustynumpy_core::raw::{self, Buffer};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Error, ErrorKind, NdArray, Order, Result, Scalar, bail, err};

use super::format::{self, FieldNames, Format, FormatParserOpts, Formats};
use super::memory::{self, RecShape, zero_as_none};
use super::recarray::RecArray;
use super::values::{self, ObjectArray, children, is_sequence};

macro_rules! options {
    ($(
        $(#[$doc:meta])*
        $name:ident { $($(#[$field_doc:meta])* $field:ident: $t:ty = $default:expr,)* }
    )*) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $name {
            /// The dtype. By default it is made of `formats`, `names`, `titles`, `aligned` and
            /// `byteorder`, which have no effect if it is given.
            pub dtype: Option<DType>,
            /// The shape, inferred by default.
            pub shape: Option<RecShape>,
            /// The formats of the fields.
            pub formats: Option<Formats>,
            /// See [`FormatParserOpts::names`].
            pub names: Option<FieldNames>,
            /// See [`FormatParserOpts::titles`].
            pub titles: Option<Vec<String>>,
            /// See [`FormatParserOpts::aligned`].
            pub aligned: bool,
            /// See [`FormatParserOpts::byteorder`].
            pub byteorder: Option<String>,
            $($(#[$field_doc])* pub $field: $t,)*
            #[doc(hidden)]
            pub __more: (),
        }
        impl Default for $name {
            fn default() -> Self {
                $name {
                    dtype: None,
                    shape: None,
                    formats: None,
                    names: None,
                    titles: None,
                    aligned: false,
                    byteorder: None,
                    $($field: $default,)*
                    __more: (),
                }
            }
        }
        impl $name {
            fn parser(&self) -> FormatParserOpts {
                FormatParserOpts {
                    names: self.names.clone(),
                    titles: self.titles.clone(),
                    aligned: self.aligned,
                    byteorder: self.byteorder.clone(),
                    ..Default::default()
                }
            }
            /// The dtype that the options describe.
            fn describe(&self) -> Result<DType> {
                match &self.dtype {
                    Some(dtype) => Ok(dtype.clone()),
                    None => format::parse(self.formats.as_ref(), &self.parser()),
                }
            }
        }
    )*};
}
options! {
    /// Options of [`fromarrays_with`].
    FromarraysOpts {}
    /// Options of [`fromrecords_with`].
    FromrecordsOpts {}
    /// Options of [`fromstring`].
    FromstringOpts {
        /// Where to start, in bytes.
        offset: isize = 0,
    }
    /// Options of [`fromfile`].
    FromfileOpts {
        /// So many bytes are skipped first. Negative numbers have no effect.
        offset: i64 = 0,
    }
    /// Options of [`array_with`]. If `dtype` or `formats` is given, the names and titles of the
    /// other options are part of the dtype already when it is used.
    RecOpts {
        /// Where to start in bytes or in a file.
        offset: i64 = 0,
        /// Bytes from one element to the next along each axis, for a new array.
        strides: Option<Vec<isize>> = None,
        /// Copy the elements of an array. If not, the result shares their memory.
        copy: bool = true,
    }
}

/// `shape[:end]`, where `end` may be negative.
fn cut(shape: &[usize], end: isize) -> &[usize] {
    let n = shape.len();
    let end = if end < 0 { n.saturating_sub(end.unsigned_abs()) } else { n.min(end as usize) };
    &shape[..end]
}

/// Record array with one field for each array: `np.rec.fromarrays(arrays)`.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_lib::rec::fromarrays;
/// let r = fromarrays(&[array([1i64, 2])?, array(["a", "bc"])?])?;
/// assert_eq!(r.to_string(), "[(1, 'a') (2, 'bc')]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromarrays<A: IntoArray + Clone>(arrays: &[A]) -> Result<RecArray> {
    fromarrays_with(arrays, &FromarraysOpts::default())
}

/// `np.rec.fromarrays(arrays, dtype, shape, formats, names, titles, aligned, byteorder)`
pub fn fromarrays_with<A: IntoArray + Clone>(
    arrays: &[A],
    opts: &FromarraysOpts,
) -> Result<RecArray> {
    let arrays = arrays.iter().map(|a| create::asarray(a.clone())).collect::<Result<Vec<_>>>()?;
    let mut shape = match zero_as_none(opts.shape.clone())? {
        Some(shape) => shape.lengths(),
        None => match arrays.first() {
            Some(a) => a.shape().iter().map(|&n| n as isize).collect(),
            None => bail!(Index, "list index out of range"),
        },
    };
    let dtype = if opts.dtype.is_none() && opts.formats.is_none() {
        let formats = arrays.iter().map(|a| Format::from(a.dtype())).collect();
        format::parse(Some(&Formats::List(formats)), &opts.parser())?
    } else {
        opts.describe()?
    };
    if dtype.len() != arrays.len() {
        bail!(Value, "mismatch between the number of fields and the number of arrays");
    }
    // The first array may have more dimensions, for the elements of its field.
    let inner = dtype.get_field_at(0)?.dtype.ndim();
    shape.truncate(shape.len().saturating_sub(inner));

    let out = memory::ndarray(&shape, &dtype.to_record()?, None, 0, None, Order::C)?;
    for (k, (a, field)) in arrays.iter().zip(dtype.fields().unwrap_or_default()).enumerate() {
        let outer = cut(a.shape(), a.ndim() as isize - field.dtype.ndim() as isize);
        if !outer.iter().map(|&n| n as isize).eq(shape.iter().copied()) {
            bail!(Value, "array-shape mismatch in array {k} (\"{}\")", field.name);
        }
        out.field_view(&field.name)?.set_i(rustynumpy_core::Ellipsis, a)?;
    }
    Ok(RecArray::from_ndarray(out))
}

/// Record array of a list of tuples: `np.rec.fromrecords(records)`. The dtype of each field
/// comes from all of its values.
///
/// ```
/// use rustynumpy_lib::rec::fromrecords;
/// let r = fromrecords([(456i64, "dbe", 1.2), (2, "de", 1.3)])?;
/// assert_eq!(r.dtype().to_string(), "(numpy.record, [('f0', '<i8'), ('f1', '<U3'), ('f2', '<f8')])");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromrecords(records: impl IntoArray) -> Result<RecArray> {
    fromrecords_with(records, &FromrecordsOpts::default())
}

/// `np.rec.fromrecords(records, dtype, shape, formats, names, titles, aligned, byteorder)`.
/// A list of lists instead of tuples works, with a warning.
pub fn fromrecords_with(records: impl IntoArray, opts: &FromrecordsOpts) -> Result<RecArray> {
    let records = records.into_nested();
    if opts.dtype.is_none() && opts.formats.is_none() {
        let objects = ObjectArray::new(&records);
        let Some(&n) = objects.shape().last() else {
            bail!(Index, "tuple index out of range");
        };
        let columns = (0..n).map(|i| create::array(objects.column(i)?));
        let opts = FromarraysOpts {
            shape: opts.shape.clone(),
            names: opts.names.clone(),
            titles: opts.titles.clone(),
            aligned: opts.aligned,
            byteorder: opts.byteorder.clone(),
            ..Default::default()
        };
        return fromarrays_with(&columns.collect::<Result<Vec<_>>>()?, &opts);
    }

    let dtype = opts.describe()?.to_record()?;
    let array_opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    match create::array_with(records.clone(), &array_opts) {
        Ok(a) => {
            let a = match &opts.shape {
                Some(shape) => a.reshape(shape.lengths())?,
                None => a,
            };
            Ok(RecArray::from_ndarray(a))
        }
        Err(e) if e.is_type_error() || is_value_error(e.kind()) => {
            let out = fill_by_record(&records, &dtype, opts.shape.clone())?;
            warnings::warn(
                Category::Future,
                "fromrecords expected a list of tuples, may have received a list of lists \
                 instead. In the future that will raise an error",
            )?;
            Ok(out)
        }
        Err(e) => Err(e),
    }
}

fn is_value_error(kind: ErrorKind) -> bool {
    use ErrorKind::*;
    matches!(kind, Value | Axis | Unicode | UnicodeEncode | UnicodeDecode)
}

/// Array whose elements are assigned one by one, each as a tuple.
fn fill_by_record(records: &Nested, dtype: &DType, shape: Option<RecShape>) -> Result<RecArray> {
    let shape = match zero_as_none(shape)? {
        Some(shape) => shape.lengths(),
        None => NewShape::from_slice(&[values::length(records)? as isize]),
    };
    if shape.len() > 1 {
        bail!(Value, "Can only deal with 1-d array.");
    }
    let out = memory::ndarray(&shape, dtype, None, 0, None, Order::C)?;
    if out.ndim() == 0 {
        bail!(Index, "too many indices for array: array is 0-dimensional, but 1 were indexed");
    }
    let items = children(records)?;
    for k in 0..out.size() {
        let item = entry(records, items.as_deref(), k)?;
        out.set_i(k as isize, Nested::Tuple(tuple_of(&item)?))?;
    }
    Ok(RecArray::from_ndarray(out))
}

/// `value[k]` with the entries of `value`, if it is a list or an array.
fn entry(value: &Nested, items: Option<&[Nested]>, k: usize) -> Result<Nested> {
    if let Some(items) = items {
        return items.get(k).cloned().ok_or_else(|| match value {
            Nested::Array(a) => {
                let n = a.shape()[0];
                err!(Index, "index {k} is out of bounds for axis 0 with size {n}")
            }
            Nested::Tuple(_) => err!(Index, "tuple index out of range"),
            _ => err!(Index, "list index out of range"),
        });
    }
    let a = match value {
        Nested::Array(_) => {
            bail!(Index, "too many indices for array: array is 0-dimensional, but 1 were indexed")
        }
        Nested::Scalars(a) | Nested::Values(a) => a,
        _ => bail!(Type, "'int' object is not subscriptable"),
    };
    let element = a.to_scalar()?;
    let past_end = match element {
        _ if a.dtype().names().is_some() => format!("invalid index ({k})"),
        Scalar::Str(_) => "string index out of range".to_owned(),
        Scalar::Bytes(_) => "index out of range".to_owned(),
        _ if matches!(value, Nested::Scalars(_)) => {
            bail!(Index, "invalid index to scalar variable.")
        }
        _ => bail!(Type, "'{}' object is not subscriptable", values::type_name(value, &element)),
    };
    tuple_of(value)?.get(k).cloned().ok_or_else(|| err!(Index, "{past_end}"))
}

/// `tuple(value)`
fn tuple_of(value: &Nested) -> Result<Vec<Nested>> {
    if let Some(items) = children(value)? {
        return Ok(items);
    }
    let not_iterable = |name: &str| err!(Type, "'{name}' object is not iterable");
    let a = match value {
        Nested::Scalars(a) | Nested::Values(a) => a,
        Nested::Array(_) => bail!(Type, "iteration over a 0-d array"),
        _ => return Err(not_iterable("int")),
    };
    if let Some(names) = a.dtype().names() {
        let fields = names.map(|name| {
            Ok(match a.field_view(name)? {
                field if field.ndim() == 0 => Nested::Scalars(field),
                field => Nested::Array(field),
            })
        });
        return fields.collect();
    }
    Ok(match a.to_scalar()? {
        Scalar::Str(text) => text
            .into_iter()
            .map(|c| Nested::Values(NdArray::from_scalar(&Scalar::Str(vec![c]))))
            .collect(),
        Scalar::Bytes(bytes) => bytes.into_iter().map(|b| (b as i64).into_nested()).collect(),
        other => return Err(not_iterable(&values::type_name(value, &other))),
    })
}

/// Record array that uses the given bytes: `np.rec.fromstring(bytes, ..)`. One of `dtype` and
/// `formats` is needed. The array cannot be written to if the memory is read-only.
///
/// ```
/// use rustynumpy_lib::rec::{FromstringOpts, fromstring};
/// let opts = FromstringOpts { formats: Some(">u2, u1".into()), ..Default::default() };
/// assert_eq!(fromstring(b"\0\x01\x02\x01\0\xff", &opts)?.to_string(), "[(  1,   2) (256, 255)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromstring(bytes: impl Into<Buffer>, opts: &FromstringOpts) -> Result<RecArray> {
    if opts.dtype.is_none() && opts.formats.is_none() {
        bail!(Type, "fromstring() needs a 'dtype' or 'formats' argument");
    }
    let dtype = opts.describe()?;
    refuse_references(&dtype)?;
    let bytes = memory::bytes_of(bytes)?;
    let shape = match zero_as_none(opts.shape.clone())? {
        None | Some(RecShape::Int(-1)) => {
            if dtype.itemsize() == 0 {
                bail!(ZeroDivision, "integer division or modulo by zero");
            }
            let left = (bytes.size() as isize).wrapping_sub(opts.offset);
            NewShape::from_slice(&[left.div_euclid(dtype.itemsize() as isize)])
        }
        Some(shape) => shape.lengths(),
    };
    let dtype = dtype.to_record()?;
    memory::ndarray(&shape, &dtype, Some(&bytes), opts.offset, None, Order::C)
        .map(RecArray::from_ndarray)
}

fn refuse_references(dtype: &DType) -> Result<()> {
    if dtype.has_object() {
        bail!(
            Value,
            "Cannot create record array for dtype {dtype}. Arrays containing references are not \
             supported."
        );
    }
    Ok(())
}

fn os_error(e: io::Error) -> Error {
    err!(Os, "{e}")
}

/// Record array of the contents of a binary file: `np.rec.fromfile(path, ..)`. One of `dtype` and
/// `formats` is needed. One length of the shape can be -1, which is the default.
pub fn fromfile(path: impl AsRef<Path>, opts: &FromfileOpts) -> Result<RecArray> {
    let shape = check_file_options(opts)?;
    let path = path.as_ref();
    // Reading nothing fails like Python does if the file cannot be opened.
    let nothing = raw::FromfileOpts { count: 0, ..Default::default() };
    raw::fromfile_with(path, &nothing)?;
    read(&mut File::open(path).map_err(os_error)?, shape, opts)
}

/// [`fromfile`] for an open file, from its current position on. The position is behind the array
/// afterwards.
///
/// ```
/// use std::io::Cursor;
/// use rustynumpy_lib::rec::{FromfileOpts, fromfile_from};
/// let opts = FromfileOpts { formats: Some("u1, u1".into()), offset: 1, ..Default::default() };
/// let r = fromfile_from(&mut Cursor::new([0, 1, 2, 3, 4]), &opts)?;
/// assert_eq!(r.to_string(), "[(1, 2) (3, 4)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromfile_from(file: &mut (impl Read + Seek), opts: &FromfileOpts) -> Result<RecArray> {
    let shape = check_file_options(opts)?;
    read(file, shape, opts)
}

fn check_file_options(opts: &FromfileOpts) -> Result<NewShape> {
    if opts.dtype.is_none() && opts.formats.is_none() {
        bail!(Type, "fromfile() needs a 'dtype' or 'formats' argument");
    }
    let shape = zero_as_none(opts.shape.clone())?;
    Ok(shape.map_or_else(|| NewShape::from_slice(&[-1]), |shape| shape.lengths()))
}

/// The number of bytes behind the current position (`get_remaining_size`).
fn remaining_size(file: &mut impl Seek) -> io::Result<i64> {
    let position = file.stream_position()?;
    let end = file.seek(SeekFrom::End(0))?;
    file.seek(SeekFrom::Start(position))?;
    Ok(end as i64 - position as i64)
}

fn read(
    file: &mut (impl Read + Seek),
    mut shape: NewShape,
    opts: &FromfileOpts,
) -> Result<RecArray> {
    if opts.offset > 0 {
        file.seek(SeekFrom::Current(opts.offset)).map_err(os_error)?;
    }
    let size = remaining_size(file).map_err(os_error)?;
    let dtype = opts.describe()?;
    refuse_references(&dtype)?;
    let itemsize = dtype.itemsize() as i64;
    let product = |shape: &[isize]| shape.iter().fold(1i64, |n, &m| n.wrapping_mul(m as i64));
    let mut nbytes = product(&shape).wrapping_mul(itemsize);
    if nbytes < 0 {
        let Some(open) = shape.iter().position(|&n| n == -1) else {
            bail!(Value, "-1 is not in list");
        };
        shape[open] = size.div_euclid(nbytes.wrapping_neg()) as isize;
        nbytes = product(&shape).wrapping_mul(itemsize);
    }
    if nbytes > size {
        bail!(Value, "Not enough bytes left in file for specified shape and type.");
    }
    let out = memory::ndarray(&shape, &dtype.to_record()?, None, 0, None, Order::C)?;
    // NumPy reads into the buffer of the array, which not all dtypes have.
    format_of(out.dtype(), Placement::of(&out))?;
    let mut bytes = Vec::new();
    file.take(out.nbytes() as u64).read_to_end(&mut bytes).map_err(os_error)?;
    if bytes.len() as i64 != nbytes {
        bail!(Os, "Didn't read as many bytes as expected");
    }
    // SAFETY: the new array is contiguous, has as many bytes, and any bytes are elements of its
    // dtype, which has no references.
    unsafe { out.data_ptr().copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    Ok(RecArray::from_ndarray(out))
}

/// What [`array`] makes a record array of.
#[derive(Clone)]
#[non_exhaustive]
pub enum RecSource {
    /// Nothing (`None`): a new array of zeros, for which the options need a shape.
    Empty,
    /// Bytes, see [`fromstring`]. Give them as `RecSource::Bytes(bytes.into())`.
    Bytes(Buffer),
    /// An array, a list of tuples as for [`fromrecords`], or a list of arrays as for
    /// [`fromarrays`].
    Value(Nested),
}

impl<T: IntoArray> From<T> for RecSource {
    fn from(value: T) -> RecSource {
        RecSource::Value(value.into_nested())
    }
}

/// Record array of almost anything: `np.rec.array(source)`.
///
/// ```
/// use rustynumpy_lib::rec::array;
/// let r = array([(1i64, 2.0), (3, 4.0)])?;
/// assert_eq!(r.shape(), [2]);
/// // Lists of anything but tuples are the values of the fields.
/// assert_eq!(array([[1i64, 3].as_slice(), &[2, 4]].map(rustynumpy_core::NdArray::from_slice))?.to_string(),
///     "[(1, 2) (3, 4)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn array(source: impl Into<RecSource>) -> Result<RecArray> {
    array_with(source, &RecOpts::default())
}

/// `np.rec.array(source, dtype, shape, offset, strides, formats, names, titles, aligned,
/// byteorder, copy)`
pub fn array_with(source: impl Into<RecSource>, opts: &RecOpts) -> Result<RecArray> {
    let source = source.into();
    let text = match &source {
        RecSource::Value(Nested::Scalars(a) | Nested::Values(a)) if a.ndim() == 0 => {
            Some(a.dtype().kind())
        }
        _ => None,
    };
    if matches!(source, RecSource::Empty) || text == Some('U') {
        need_formats(opts)?;
    }
    let dtype =
        (opts.dtype.is_some() || opts.formats.is_some()).then(|| opts.describe()).transpose()?;
    // With a dtype, the other options have done their work.
    let rest = if dtype.is_none() { opts.clone() } else { RecOpts::default() };
    let shape = opts.shape.clone();
    let value = match source {
        RecSource::Value(value) => value,
        RecSource::Empty => {
            let Some(shape) = shape else {
                bail!(Value, "Must define a shape if obj is None");
            };
            let dtype = dtype.unwrap_or(DType::VOID0).to_record()?;
            let strides = opts.strides.as_deref();
            let a = memory::ndarray(&shape.lengths(), &dtype, None, 0, strides, Order::C)?;
            return Ok(RecArray::from_ndarray(a));
        }
        RecSource::Bytes(bytes) => return of_bytes(bytes, dtype, opts),
    };
    match &value {
        Nested::Scalars(a) | Nested::Values(a) if text == Some('S') => {
            return of_bytes(a.tobytes(Order::C)?.into(), dtype, opts);
        }
        value if is_sequence(value) => {
            let items = children(value)?.unwrap_or_default();
            return match items.first() {
                None if matches!(value, Nested::Tuple(_)) => {
                    Err(err!(Index, "tuple index out of range"))
                }
                None => Err(err!(Index, "list index out of range")),
                Some(first) if is_sequence(first) => {
                    let opts = FromrecordsOpts {
                        dtype,
                        shape,
                        names: rest.names,
                        titles: rest.titles,
                        aligned: rest.aligned,
                        byteorder: rest.byteorder,
                        ..Default::default()
                    };
                    fromrecords_with(value.clone(), &opts)
                }
                Some(_) => {
                    let opts = FromarraysOpts {
                        dtype,
                        shape,
                        names: rest.names,
                        titles: rest.titles,
                        aligned: rest.aligned,
                        byteorder: rest.byteorder,
                        ..Default::default()
                    };
                    fromarrays_with(&items, &opts)
                }
            };
        }
        _ => {}
    }
    let (a, copy) = match value {
        Nested::Array(a) => (a, opts.copy),
        Nested::Scalars(a) if text != Some('U') => (a, true),
        _ => bail!(Value, "Unknown input type"),
    };
    let a = match dtype {
        Some(dtype) if *a.dtype() != dtype => a.view_dtype(dtype)?,
        _ => a,
    };
    Ok(RecArray::from_ndarray(if copy { a.copy()? } else { a }))
}

fn need_formats(opts: &RecOpts) -> Result<()> {
    if opts.dtype.is_none() && opts.formats.is_none() {
        bail!(Value, "Must define formats (or dtype) if object is None, string, or an open file");
    }
    Ok(())
}

fn of_bytes(bytes: Buffer, dtype: Option<DType>, opts: &RecOpts) -> Result<RecArray> {
    let (shape, offset) = (opts.shape.clone(), opts.offset as isize);
    fromstring(bytes, &FromstringOpts { dtype, shape, offset, ..Default::default() })
}

/// [`array_with`] for an open file, see [`fromfile_from`]. The options need `dtype` or `formats`.
pub fn array_from(file: &mut (impl Read + Seek), opts: &RecOpts) -> Result<RecArray> {
    need_formats(opts)?;
    let (dtype, shape) = (Some(opts.describe()?), opts.shape.clone());
    fromfile_from(file, &FromfileOpts { dtype, shape, offset: opts.offset, ..Default::default() })
}

/// `np.rec.array` without a copy, for arrays: the same memory.
impl From<NdArray> for RecArray {
    fn from(a: NdArray) -> RecArray {
        RecArray::from_ndarray(a)
    }
}
