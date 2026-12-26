//! `np.lib.format`: the file format `.npy`.
//!
//! [`np::save`](crate::save) and [`np::load`](crate::load) are what programs usually need. The
//! functions here read and write the parts of a file: the magic string with the version, the
//! header, and the elements.
//!
//! ```
//! # use rustynumpy as np;
//! use np::lib::format;
//!
//! let mut file = Vec::new();
//! format::write_array(&mut file, np::zeros((2, 3), "<f4")?, ())?;
//!
//! let mut reader = &file[..];
//! assert_eq!(format::read_magic(&mut reader)?, (1, 0));
//! let header = format::read_array_header_1_0(&mut reader, ())?;
//! assert_eq!(header.shape, [2, 3]);
//! assert_eq!(header.dtype, np::float32);
//! assert!(!header.fortran_order);
//! // The elements are left.
//! assert_eq!(reader.len(), 24);
//! # Ok::<(), np::Error>(())
//! ```

mod literal;

use crate::args::options::options;
use crate::args::{Input, IntoInteger, IntoShape, io_error};
use crate::error::Result;
use crate::text::unencodable;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType, Source, Target, calls};
use literal::Literal;
use rustynumpy_core::dtype::{StructBuilder, Title};
use rustynumpy_core::format::pyrepr::{repr_bytes, repr_str};
use rustynumpy_core::{self as engine, DType as EngineDType, Error, ErrorKind};
use std::fmt::Write as _;
use std::io::Write;

/// The bytes that each file starts with.
pub const MAGIC_PREFIX: &[u8; 6] = b"\x93NUMPY";
/// The length of the magic string, which has the version after the prefix.
pub const MAGIC_LEN: usize = MAGIC_PREFIX.len() + 2;
/// The elements start at a multiple of this.
pub const ARRAY_ALIGN: usize = 64;

/// There is so much space in a header that the number of rows can become the largest possible
/// one without moving the elements.
const GROWTH_AXIS_MAX_DIGITS: usize = 21;

/// Headers that are longer are refused, unless the caller allows them.
pub(crate) const MAX_HEADER_SIZE: usize = 10_000;

/// The version of the format: `(major, minor)`.
type Version = (u8, u8);

/// What the header of a file says about the array.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct ArrayHeader {
    /// The shape of the array.
    pub shape: Vec<usize>,
    /// Whether the elements are in Fortran order, where the first index changes fastest.
    pub fortran_order: bool,
    /// What the elements are.
    pub dtype: DType,
}

impl ArrayHeader {
    /// A header for a file whose elements are written by other means.
    ///
    /// # Errors
    /// If there is no such dtype, or a length is negative.
    #[track_caller]
    pub fn new(
        shape: impl IntoShape,
        fortran_order: bool,
        dtype: impl IntoDType,
    ) -> Result<ArrayHeader> {
        let shape = shape.into_shape().0;
        crate::array::check_shape(&shape, 1)?;
        Ok(ArrayHeader {
            shape: shape.iter().map(|&n| n as usize).collect(),
            fortran_order,
            dtype: crate::dtype(dtype)?,
        })
    }
}

options! {
    /// Options of [`write_array`].
    WriteArray from value(version: (u8, u8)) {
        /// `version=`: the version of the format, `(1, 0)`, `(2, 0)` or `(3, 0)`. By default the
        /// first one that can be used.
        version: some((u8, u8));
    }
}

/// `np.lib.format.magic(major, minor)`: the bytes that a file with this version starts with.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(&np::lib::format::magic(1, 0), b"\x93NUMPY\x01\x00");
/// ```
pub fn magic(major: u8, minor: u8) -> [u8; MAGIC_LEN] {
    let mut magic = [major; MAGIC_LEN];
    magic[..MAGIC_PREFIX.len()].copy_from_slice(MAGIC_PREFIX);
    magic[MAGIC_LEN - 1] = minor;
    magic
}

/// `np.lib.format.read_magic(fp)`: reads the magic string, and returns the version of the format.
///
/// # Errors
/// If the file does not start like a `.npy` file.
#[track_caller]
pub fn read_magic(fp: impl Source) -> Result<(u8, u8)> {
    Ok(fp.read_with(|mut input| read_version(&mut input))?)
}

fn read_version(input: &mut Input<'_>) -> engine::Result<Version> {
    version_of(&input.read_up_to(MAGIC_LEN)?)
}

/// The version of the format, from the first [`MAGIC_LEN`] bytes of a file.
pub(crate) fn version_of(magic: &[u8]) -> engine::Result<Version> {
    if magic.len() < MAGIC_LEN {
        return Err(too_short("magic string", MAGIC_LEN, magic.len()));
    }
    let (prefix, version) = magic.split_at(MAGIC_PREFIX.len());
    if prefix != MAGIC_PREFIX {
        return Err(Error::value(format!(
            "the magic string is not correct; expected {}, got {}",
            repr_bytes(MAGIC_PREFIX),
            repr_bytes(prefix)
        )));
    }
    Ok((version[0], version[1]))
}

/// `_read_bytes`
fn read_part(input: &mut Input<'_>, len: usize, part: &str) -> engine::Result<Vec<u8>> {
    let bytes = input.read_up_to(len)?;
    if bytes.len() < len {
        return Err(too_short(part, len, bytes.len()));
    }
    Ok(bytes)
}

fn too_short(part: &str, expected: usize, got: usize) -> Error {
    Error::value(format!(
        "EOF: reading {part}, expected {expected} bytes got {got}"
    ))
}

fn check_version(version: Version) -> engine::Result<()> {
    match version {
        (1..=3, 0) => Ok(()),
        (major, minor) => Err(Error::value(format!(
            "we only support format version (1,0), (2,0), and (3,0), not ({major}, {minor})"
        ))),
    }
}

/// `np.lib.format.read_array_header_1_0(fp, max_header_size)`: reads the header of a file with
/// version `(1, 0)`, after [`read_magic`].
///
/// # Errors
/// If the header is damaged, or longer than `max_header_size`, which is 10000 by default.
#[track_caller]
pub fn read_array_header_1_0(
    fp: impl Source,
    max_header_size: impl IntoInteger,
) -> Result<ArrayHeader> {
    let limit = header_limit(max_header_size);
    Ok(fp.read_with(|mut input| read_header(&mut input, (1, 0), limit))?)
}

/// `np.lib.format.read_array_header_2_0(fp, max_header_size)`: reads the header of a file with
/// version `(2, 0)`, after [`read_magic`].
///
/// # Errors
/// If the header is damaged, or longer than `max_header_size`, which is 10000 by default.
#[track_caller]
pub fn read_array_header_2_0(
    fp: impl Source,
    max_header_size: impl IntoInteger,
) -> Result<ArrayHeader> {
    let limit = header_limit(max_header_size);
    Ok(fp.read_with(|mut input| read_header(&mut input, (2, 0), limit))?)
}

fn header_limit(given: impl IntoInteger) -> usize {
    match given.into_integer() {
        Some(limit) => limit.max(0) as usize,
        None => MAX_HEADER_SIZE,
    }
}

/// `_read_array_header`
fn read_header(
    input: &mut Input<'_>,
    version: Version,
    max_header_size: usize,
) -> engine::Result<ArrayHeader> {
    let size = if version == (1, 0) { 2 } else { 4 };
    let len = read_part(input, size, "array header length")?;
    let len = len
        .iter()
        .rev()
        .fold(0, |len, &byte| len << 8 | usize::from(byte));
    let header = read_part(input, len, "array header")?;
    let header = match version {
        (3, _) => String::from_utf8(header).map_err(|error| {
            Error::new(
                ErrorKind::UnicodeDecode,
                format!("the header is not valid UTF-8: {}", error.utf8_error()),
            )
        })?,
        _ => header.into_iter().map(char::from).collect(),
    };
    let len = header.chars().count();
    if len > max_header_size {
        return Err(Error::value(format!(
            "Header info length ({len}) is large and may not be safe to load securely.\nTo allow \
             loading, adjust `max_header_size` or fully trust the `.npy` file using \
             `allow_pickle=True`.\nFor safety against large resource use or crashes, sandboxing \
             may be necessary."
        )));
    }
    let mut dict = literal::parse(&header, false);
    if dict.is_none() && version <= (2, 0) {
        dict = literal::parse(&header, true);
        if dict.is_some() {
            warn(
                WarningKind::User,
                "Reading `.npy` or `.npz` file required additional header parsing as it was \
                 created on Python 2. Save the file again to speed up loading and avoid this \
                 warning.",
            );
        }
    }
    match dict {
        Some(dict) => ArrayHeader::from_literal(&dict),
        None => Err(Error::value(format!(
            "Cannot parse header: {}",
            repr_str(&header)
        ))),
    }
}

impl ArrayHeader {
    fn from_literal(header: &Literal) -> engine::Result<ArrayHeader> {
        let Literal::Dict(entries) = header else {
            return Err(Error::value(format!(
                "Header is not a dictionary: {header}"
            )));
        };
        // The last of several entries with the same name counts.
        let entry = |name: &str| {
            let mut entries = entries.iter().rev();
            entries.find_map(|(key, value)| match key {
                Literal::Str(key) if key == name => Some(value),
                _ => None,
            })
        };
        let is_known = |key: &Literal| matches!(key, Literal::Str(key) if ["descr", "fortran_order", "shape"].contains(&&key[..]));
        let (Some(descr), Some(fortran_order), Some(shape), true) = (
            entry("descr"),
            entry("fortran_order"),
            entry("shape"),
            entries.iter().all(|(key, _)| is_known(key)),
        ) else {
            let mut keys: Vec<String> = entries.iter().map(|(key, _)| key.to_string()).collect();
            keys.sort();
            return Err(Error::value(format!(
                "Header does not contain the correct keys: [{}]",
                keys.join(", ")
            )));
        };
        let lengths = match shape {
            Literal::Tuple(lengths) => lengths
                .iter()
                .map(|len| match len {
                    Literal::Int(len) => usize::try_from(*len).ok(),
                    _ => None,
                })
                .collect(),
            _ => None,
        };
        let Some(lengths) = lengths else {
            return Err(Error::value(format!("shape is not valid: {shape}")));
        };
        let Literal::Bool(fortran_order) = *fortran_order else {
            return Err(Error::value(format!(
                "fortran_order is not a valid bool: {fortran_order}"
            )));
        };
        Ok(ArrayHeader {
            shape: lengths,
            fortran_order,
            dtype: checked_dtype(descr)?,
        })
    }

    fn of_array(array: &ArrayView<'_>) -> ArrayHeader {
        ArrayHeader {
            shape: array.shape().to_vec(),
            fortran_order: array.is_f_contiguous() && !array.is_c_contiguous(),
            dtype: array.dtype(),
        }
    }

    fn to_literal(&self) -> engine::Result<Literal> {
        let shape = self.shape.iter().map(|&len| Literal::Int(len as i64));
        let entries = [
            ("descr", descr(self.dtype.engine())?),
            ("fortran_order", Literal::Bool(self.fortran_order)),
            ("shape", Literal::Tuple(shape.collect())),
        ];
        let entries = entries.map(|(key, value)| (Literal::Str(key.to_owned()), value));
        Ok(Literal::Dict(entries.into()))
    }
}

/// `np.lib.format.header_data_from_array_1_0(array)`: the header for an array.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::zeros((2, 3), ())?;
/// assert!(!np::lib::format::header_data_from_array_1_0(&a).fortran_order);
/// assert!(np::lib::format::header_data_from_array_1_0(a.t()).fortran_order);
/// # Ok::<(), np::Error>(())
/// ```
pub fn header_data_from_array_1_0(array: impl ArrayLike) -> ArrayHeader {
    ArrayHeader::of_array(&array.asarray())
}

/// `np.lib.format.write_array_header_1_0(fp, d)`: writes the magic string and the header, with
/// version `(1, 0)` of the format. The elements have to follow.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::format::{self, ArrayHeader};
/// let mut file = Vec::new();
/// format::write_array_header_1_0(&mut file, &ArrayHeader::new(3, false, "<i2")?)?;
/// for number in [1i16, 2, 3] {
///     file.extend(number.to_le_bytes());
/// }
/// assert_eq!(np::load(&file)?, [1, 2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the header is too long, has characters that are not in Latin-1, or cannot be written.
#[track_caller]
pub fn write_array_header_1_0(fp: impl Target, d: &ArrayHeader) -> Result<()> {
    let header = wrap_header(d, Some((1, 0)))?;
    Ok(fp.write_with("", |out| out.write_all(&header).map_err(io_error))?)
}

/// `np.lib.format.write_array_header_2_0(fp, d)`: writes the magic string and the header, with
/// version `(2, 0)` of the format. The elements have to follow.
///
/// # Errors
/// If the header has characters that are not in Latin-1, or cannot be written.
#[track_caller]
pub fn write_array_header_2_0(fp: impl Target, d: &ArrayHeader) -> Result<()> {
    let header = wrap_header(d, Some((2, 0)))?;
    Ok(fp.write_with("", |out| out.write_all(&header).map_err(io_error))?)
}

/// The bytes up to the elements: `_write_array_header`.
fn wrap_header(header: &ArrayHeader, version: Option<Version>) -> engine::Result<Vec<u8>> {
    let Literal::Dict(entries) = header.to_literal()? else {
        unreachable!("headers are dictionaries");
    };
    let mut text = "{".to_owned();
    for (key, value) in entries {
        write!(text, "{key}: {value}, ").expect("strings can be written to");
    }
    text.push('}');
    let growth_axis = match header.fortran_order {
        true => header.shape.last(),
        false => header.shape.first(),
    };
    if let Some(len) = growth_axis {
        let digits = len.to_string().len();
        text.extend(std::iter::repeat_n(' ', GROWTH_AXIS_MAX_DIGITS - digits));
    }
    if let Some(version) = version {
        return with_magic(&text, version);
    }
    // `_wrap_header_guess_version`
    if let Ok(header) = with_magic(&text, (1, 0)) {
        return Ok(header);
    }
    if let Ok(header) = with_magic(&text, (2, 0)) {
        warn(
            WarningKind::User,
            "Stored array in format 2.0. It can only be read by NumPy >= 1.9",
        );
        return Ok(header);
    }
    let header = with_magic(&text, (3, 0))?;
    warn(
        WarningKind::User,
        "Stored array in format 3.0. It can only be read by NumPy >= 1.17",
    );
    Ok(header)
}

/// `_wrap_header`
fn with_magic(text: &str, version: Version) -> engine::Result<Vec<u8>> {
    let text = match version {
        (3, _) => text.as_bytes().to_vec(),
        _ => encode_latin1(text)?,
    };
    let size = if version == (1, 0) { 2 } else { 4 };
    let len = text.len() + 1;
    let padding = ARRAY_ALIGN - (MAGIC_LEN + size + len) % ARRAY_ALIGN;
    let len = len + padding;
    if len >> (8 * size) != 0 {
        return Err(Error::value(format!(
            "Header length {} too big for version=({}, {})",
            text.len() + 1,
            version.0,
            version.1
        )));
    }
    let mut header = magic(version.0, version.1).to_vec();
    header.extend_from_slice(&len.to_le_bytes()[..size]);
    header.extend_from_slice(&text);
    header.resize(header.len() + padding, b' ');
    header.push(b'\n');
    Ok(header)
}

/// `text.encode("latin1")`
pub(crate) fn encode_latin1(text: &str) -> engine::Result<Vec<u8>> {
    let codes: Vec<u32> = text.chars().map(u32::from).collect();
    let is_unknown = |code: &u32| *code > 0xff;
    if let Some(start) = codes.iter().position(is_unknown) {
        let count = codes[start..].iter().take_while(|code| is_unknown(code));
        let range = start..start + count.count();
        let reason = "ordinal not in range(256)";
        return Err(unencodable("latin-1", &codes, range, reason));
    }
    Ok(codes.into_iter().map(|code| code as u8).collect())
}

/// `np.lib.format.write_array(fp, array, version)`: writes an array with its header. This is what
/// [`np::save`](crate::save) does.
///
/// ```
/// # use rustynumpy as np;
/// let mut file = Vec::new();
/// np::lib::format::write_array(&mut file, [1.5, 2.5], (2, 0))?;
/// assert_eq!(&file[..8], np::lib::format::magic(2, 0));
/// assert_eq!(np::load(&file)?, [1.5, 2.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the header does not fit the version, the file cannot be written, or these are strings of
/// any length, for which the format has no place.
#[track_caller]
pub fn write_array(
    fp: impl Target,
    array: impl ArrayLike,
    options: impl Into<WriteArray>,
) -> Result<()> {
    let version = options.into().version;
    let array = array.asarray();
    if let Some(version) = version {
        check_version(version)?;
    }
    Ok(fp.write_with("", |out| write_to(out, &array, version))?)
}

/// Writes the header and the elements.
pub(crate) fn write_to(
    out: &mut dyn Write,
    array: &ArrayView<'_>,
    version: Option<Version>,
) -> engine::Result<()> {
    let header = wrap_header(&ArrayHeader::of_array(array), version)?;
    out.write_all(&header).map_err(io_error)?;
    let in_order = match array.is_f_contiguous() {
        true if !array.is_c_contiguous() => array.t(),
        _ => array.clone(),
    };
    write_elements(out, &in_order)
}

/// Writes the bytes of all elements in C order.
pub(crate) fn write_elements(out: &mut dyn Write, array: &ArrayView<'_>) -> engine::Result<()> {
    if array.itemsize() == 0 {
        return Ok(());
    }
    if let Some(bytes) = calls::as_bytes(array) {
        return out.write_all(bytes).map_err(io_error);
    }
    /// How many bytes are collected before they are written.
    const BUFFER_SIZE: usize = 1 << 18;
    let mut buffer = Vec::with_capacity(BUFFER_SIZE);
    let mut result = Ok(());
    array.for_each_bytes(|item| {
        if result.is_ok() {
            buffer.extend_from_slice(item);
            if buffer.len() >= BUFFER_SIZE {
                result = out.write_all(&buffer);
                buffer.clear();
            }
        }
    });
    result
        .and_then(|()| out.write_all(&buffer))
        .map_err(io_error)
}

/// `np.lib.format.read_array(fp, max_header_size=…)`: reads an array with its header. This is what
/// [`np::load`](crate::load) does, but here the limit for the header can be changed, which is
/// 10000 characters by default. Only structs with many fields need more.
///
/// ```
/// # use rustynumpy as np;
/// let mut file = Vec::new();
/// np::save(&mut file, [1.5, 2.5])?;
/// assert_eq!(np::lib::format::read_array(&file, 100_000)?, [1.5, 2.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the file is damaged or incomplete, its header is too long, or it contains objects of
/// Python.
#[track_caller]
pub fn read_array(fp: impl Source, max_header_size: impl IntoInteger) -> Result<Array> {
    let limit = header_limit(max_header_size);
    Ok(fp.read_with(|mut input| read_from(&mut input, limit))?)
}

/// Reads a whole file.
pub(crate) fn read_from(input: &mut Input<'_>, max_header_size: usize) -> engine::Result<Array> {
    let version = read_version(input)?;
    read_after_magic(input, version, max_header_size)
}

/// Reads the header and the elements.
pub(crate) fn read_after_magic(
    input: &mut Input<'_>,
    version: Version,
    max_header_size: usize,
) -> engine::Result<Array> {
    check_version(version)?;
    let header = read_header(input, version, max_header_size)?;
    let mut shape = crate::dims_of(&header.shape);
    if !header.fortran_order {
        return read_elements(input, &shape, &header);
    }
    shape.reverse();
    let array = read_elements(input, &shape, &header)?;
    Ok(array.t().into_owned())
}

/// Reads elements in C order. The shape comes from the file: before there is an array, there have
/// to be as many bytes.
fn read_elements(
    input: &mut Input<'_>,
    shape: &[isize],
    header: &ArrayHeader,
) -> engine::Result<Array> {
    let itemsize = header.dtype.itemsize();
    let size = crate::array::check_shape(shape, itemsize)?;
    let len = size * itemsize;
    let incomplete = |found: usize| {
        let shape = header.shape.iter().map(|&len| Literal::Int(len as i64));
        Error::value(format!(
            "Failed to read all data for array. Expected {} = {size} elements, could only read \
             {} elements. (file seems not fully written?)",
            Literal::Tuple(shape.collect()),
            found / itemsize
        ))
    };
    let is_there = match input.remaining() {
        Some(remaining) if remaining < len as u64 => return Err(incomplete(remaining as usize)),
        remaining => remaining.is_some(),
    };
    let read_first = match is_there {
        true => None,
        false => Some(input.read_up_to(len)?),
    };
    if let Some(bytes) = &read_first
        && bytes.len() < len
    {
        return Err(incomplete(bytes.len()));
    }
    let mut array = Array::zeroed(shape, &header.dtype)?;
    let mut elements = array.elements_mut()?;
    let place = calls::as_bytes_mut(&mut elements).expect("a new array without strings");
    match read_first {
        Some(bytes) => place.copy_from_slice(&bytes),
        None => {
            let found = input.read_full(place)?;
            if found < len {
                return Err(incomplete(found));
            }
        }
    }
    drop(elements);
    Ok(array)
}

/// `np.lib.format.dtype_to_descr(dtype)`: how the header of a file describes a dtype.
///
/// In Python this is a string, or a list of the fields. Here it is the `repr` of that:
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::format::dtype_to_descr;
/// assert_eq!(dtype_to_descr("f4")?, "'<f4'");
/// assert_eq!(dtype_to_descr([("x", "i2"), ("name", "S5")])?, "[('x', '<i2'), ('name', '|S5')]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no description: fields that overlap have none, nor have strings of any length.
#[track_caller]
pub fn dtype_to_descr(dtype: impl IntoDType) -> Result<String> {
    let dtype = crate::dtype(dtype)?;
    Ok(descr(dtype.engine())?.to_string())
}

/// `dtype_to_descr` and `dtype.descr`
fn descr(dtype: &EngineDType) -> engine::Result<Literal> {
    if dtype.vstring_info().is_some() {
        return Err(Error::value(
            "Object arrays cannot be saved when allow_pickle=False. NumPy pickles strings of any \
             length; convert them to the dtype \"U\" first.",
        ));
    }
    let text = |text: String| Literal::Str(text);
    if let Some((base, shape)) = dtype.subarray_info() {
        return Ok(Literal::Tuple(vec![descr(base)?, shape_literal(shape)]));
    }
    let Some(fields) = dtype.fields() else {
        return Ok(text(dtype.typestr()));
    };
    let gap = |len: usize| Literal::Tuple(vec![text(String::new()), text(format!("|V{len}"))]);
    let mut list = Vec::new();
    let mut offset = 0;
    for field in fields {
        if field.offset < offset {
            return Err(Error::value(
                "dtype.descr is not defined for types with overlapping or out-of-order fields",
            ));
        }
        if field.offset > offset {
            list.push(gap(field.offset - offset));
        }
        let name = text(field.name.to_string());
        let name = match &field.title {
            Some(Title::Str(title)) => Literal::Tuple(vec![text(title.to_string()), name]),
            _ => name,
        };
        list.push(Literal::Tuple(match field.dtype.subarray_info() {
            Some((base, shape)) => vec![name, descr(base)?, shape_literal(shape)],
            None => vec![name, descr(&field.dtype)?],
        }));
        offset = field.offset + field.dtype.itemsize();
    }
    if dtype.itemsize() > offset {
        list.push(gap(dtype.itemsize() - offset));
    }
    Ok(Literal::List(list))
}

fn shape_literal(shape: &[isize]) -> Literal {
    Literal::Tuple(shape.iter().map(|&len| Literal::Int(len as i64)).collect())
}

/// `np.lib.format.descr_to_dtype(descr)`: the dtype that a header describes, see
/// [`dtype_to_descr`].
///
/// ```
/// # use rustynumpy as np;
/// let dtype = np::lib::format::descr_to_dtype("[('x', '<i2'), ('', '|V2'), ('y', '<f4')]")?;
/// assert_eq!(dtype.names().unwrap(), ["x", "y"]);
/// assert_eq!(dtype.field("y").unwrap().offset, 4);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this does not describe a dtype.
#[track_caller]
pub fn descr_to_dtype(descr: &str) -> Result<DType> {
    let literal = literal::parse(descr, false).ok_or_else(|| {
        Error::value(format!(
            "descr is not a valid dtype descriptor: {}",
            repr_str(descr)
        ))
    })?;
    Ok(checked_dtype(&literal)?)
}

/// The dtype that is in a file.
fn checked_dtype(descr: &Literal) -> engine::Result<DType> {
    let dtype = parse_descr(descr)
        .ok_or_else(|| Error::value(format!("descr is not a valid dtype descriptor: {descr}")))?;
    if dtype.has_refs() {
        return Err(Error::value(
            "Object arrays cannot be loaded when allow_pickle=False",
        ));
    }
    DType::new(dtype)
}

/// `descr_to_dtype`. `None` if the description is not valid.
fn parse_descr(descr: &Literal) -> Option<EngineDType> {
    let shape_of = |shape: &Literal| {
        let len = |len: &Literal| match len {
            Literal::Int(len) => isize::try_from(*len).ok(),
            _ => None,
        };
        match shape {
            Literal::Tuple(shape) => shape.iter().map(len).collect::<Option<Vec<_>>>(),
            shape => len(shape).map(|len| vec![len]),
        }
    };
    let subarray = |base: &Literal, shape: &Literal| {
        let (base, shape) = (parse_descr(base)?, shape_of(shape)?);
        match shape.is_empty() {
            true => Some(base),
            false => EngineDType::subarray(base, &shape).ok(),
        }
    };
    let fields = match descr {
        Literal::Str(text) => return EngineDType::parse(text).ok(),
        Literal::Tuple(parts) => {
            let [base, shape] = &parts[..] else {
                return None;
            };
            return subarray(base, shape);
        }
        Literal::List(fields) => fields,
        _ => return None,
    };
    let mut builder = StructBuilder::new(false);
    let mut offset = 0;
    for field in fields {
        let Literal::Tuple(field) = field else {
            return None;
        };
        let (name, dtype) = match &field[..] {
            [name, base] => (name, parse_descr(base)?),
            [name, base, shape] => (name, subarray(base, shape)?),
            _ => return None,
        };
        let (title, name) = match name {
            Literal::Str(name) => (None, name),
            Literal::Tuple(names) => match &names[..] {
                [Literal::Str(title), Literal::Str(name)] => (Some(title), name),
                _ => return None,
            },
            _ => return None,
        };
        let size = isize::try_from(dtype.itemsize()).ok()?;
        // Bytes without a name are a gap.
        let is_gap =
            name.is_empty() && dtype.num() == engine::TypeNum::Void && dtype.fields().is_none();
        if !is_gap {
            let title = title.map(|title| Title::Str(title.as_str().into()));
            let name = || Ok(name.as_str().into());
            builder.place(title, dtype, Some(offset), name).ok()?;
        }
        offset += size;
    }
    builder.finish_with(|| Ok(Some(offset))).ok()
}
