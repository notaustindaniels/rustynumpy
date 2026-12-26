//! The `.npy` format: magic string, headers and array data (`lib/_format_impl.py`).

use std::any::Any;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind as IoKind, Read, Write};
use std::sync::Arc;

use rustynumpy_math::fpe::FpFlags;

use super::descr::{descr_to_dtype, dtype_to_descr};
use super::lexer::without_long_suffixes;
use super::literal::{Literal, ParseError, literal_eval};
use super::{PickleArgs, PickleEncoding, PickleHooks, Unpickled, from_io, no_hooks, read_full};
use crate::args::{Dims, NewShape, fmt_tuple};
use crate::array::NdArray;
use crate::dtype::{DType, Descr};
use crate::error::{Error, ErrorKind, Result};
use crate::pyint::PyInt;
use crate::warnings::{Category, warn};
use crate::{bail, errstate, pytext};

/// What every `.npy` file begins with.
pub const MAGIC_PREFIX: &[u8; 6] = b"\x93NUMPY";
/// Length of the magic string: the prefix and two bytes for the version.
pub const MAGIC_LEN: usize = MAGIC_PREFIX.len() + 2;
/// The array data begins at a multiple of this, so that files can be mapped into memory.
pub const ARRAY_ALIGN: usize = 64;
/// Streams are read and written in pieces of this many bytes.
pub const BUFFER_SIZE: usize = 1 << 18;
/// Headers leave space for this many digits of the length along the axis that can grow.
pub const GROWTH_AXIS_MAX_DIGITS: usize = 21;
/// The keys of the dictionary in a header.
pub const EXPECTED_KEYS: [&str; 3] = ["descr", "fortran_order", "shape"];
/// Default limit for the length of a header.
pub const MAX_HEADER_SIZE: usize = 10_000;

/// Version of the file format: `(major, minor)`.
pub type Version = (u8, u8);

/// Options of [`write_array_with`].
#[derive(Clone, Debug)]
pub struct WriteArrayOpts {
    /// `None` is the oldest version that can store the data.
    pub version: Option<Version>,
    pub allow_pickle: bool,
    /// What saves object arrays.
    pub pickle: Option<Arc<dyn PickleHooks>>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for WriteArrayOpts {
    fn default() -> Self {
        WriteArrayOpts { version: None, allow_pickle: true, pickle: None, __more: () }
    }
}

/// Options of [`read_array_with`].
#[derive(Clone, Debug)]
pub struct ReadArrayOpts {
    /// Load object arrays, and trust the file: there is no limit for the header then.
    pub allow_pickle: bool,
    /// What loads object arrays.
    pub pickle: Option<Arc<dyn PickleHooks>>,
    /// How to read `str` objects that Python 2 pickled.
    pub encoding: PickleEncoding,
    /// Use the names of Python 3 for modules that Python 2 pickled.
    pub fix_imports: bool,
    pub max_header_size: usize,
    /// The stream is a file of the operating system. NumPy reads those in another way, and a
    /// file that is too short gives another message.
    pub is_file: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ReadArrayOpts {
    fn default() -> Self {
        ReadArrayOpts {
            allow_pickle: false,
            pickle: None,
            encoding: PickleEncoding::Ascii,
            fix_imports: true,
            max_header_size: MAX_HEADER_SIZE,
            is_file: false,
            __more: (),
        }
    }
}

/// What a header says, before it becomes text (`header_data_from_array_1_0`).
#[derive(Clone, Debug)]
pub struct HeaderData {
    pub descr: Descr,
    pub fortran_order: bool,
    pub shape: Dims,
}

/// A header that was read from a file.
#[derive(Clone, Debug)]
pub struct ArrayHeader {
    /// As the file has it: entries may be negative or too large.
    pub shape: Vec<PyInt>,
    /// Which entries of the shape are truth values. Python takes them for the integers 0 and 1,
    /// but not as the length of an axis.
    truth_values: Vec<bool>,
    pub fortran_order: bool,
    pub dtype: DType,
}

/// Is this a file of the operating system ([`File`], maybe buffered) rather than some other
/// stream?
pub fn isfileobj(stream: &dyn Any) -> bool {
    stream.is::<File>() || stream.is::<BufReader<File>>() || stream.is::<BufWriter<File>>()
}

/// The magic string for a version of the format.
pub fn magic(major: i64, minor: i64) -> Result<[u8; MAGIC_LEN]> {
    let Ok(major) = u8::try_from(major) else {
        bail!(Value, "major version must be 0 <= major < 256");
    };
    let Ok(minor) = u8::try_from(minor) else {
        bail!(Value, "minor version must be 0 <= minor < 256");
    };
    Ok(magic_bytes((major, minor)))
}

fn magic_bytes((major, minor): Version) -> [u8; MAGIC_LEN] {
    let mut out = [major; MAGIC_LEN];
    out[..MAGIC_PREFIX.len()].copy_from_slice(MAGIC_PREFIX);
    out[MAGIC_LEN - 1] = minor;
    out
}

pub(super) fn check_version(version: Version) -> Result<()> {
    if !matches!(version, (1..=3, 0)) {
        bail!(Value, "we only support format version (1,0), (2,0), and (3,0), not {version:?}");
    }
    Ok(())
}

/// Read `size` bytes or fail with NumPy's message (`_read_bytes`). Memory is not allocated
/// before the data is there.
fn read_bytes<R: Read + ?Sized>(fp: &mut R, size: usize, what: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    fp.take(size as u64).read_to_end(&mut out).map_err(from_io)?;
    if out.len() != size {
        return end_of_file(what, size, out.len());
    }
    Ok(out)
}

fn end_of_file<T>(what: &str, expected: usize, got: usize) -> Result<T> {
    bail!(Value, "EOF: reading {what}, expected {expected} bytes got {got}")
}

/// Read the magic string; gives the version of the format.
pub fn read_magic<R: Read + ?Sized>(fp: &mut R) -> Result<Version> {
    let bytes = read_bytes(fp, MAGIC_LEN, "magic string")?;
    let (prefix, version) = bytes.split_at(MAGIC_PREFIX.len());
    if prefix != MAGIC_PREFIX {
        bail!(
            Value,
            "the magic string is not correct; expected {}, got {}",
            pytext::repr_bytes(MAGIC_PREFIX),
            pytext::repr_bytes(prefix)
        );
    }
    Ok((version[0], version[1]))
}

// ----------------------------------------------------------------------- //
// Writing
// ----------------------------------------------------------------------- //

/// The header for an array. Issues the warnings of [`dtype_to_descr`].
pub fn header_data_from_array_1_0(a: &NdArray) -> Result<HeaderData> {
    Ok(HeaderData {
        shape: Dims::from_slice(a.shape()),
        fortran_order: !a.is_c_contiguous() && a.is_f_contiguous(),
        descr: dtype_to_descr(a.dtype())?,
    })
}

/// The text in the encoding of a version, or an error like that of `str.encode`.
fn encode(text: &str, version: Version) -> Result<Vec<u8>> {
    if version == (3, 0) {
        return Ok(text.as_bytes().to_vec());
    }
    let latin1 = |c: char| u8::try_from(u32::from(c)).ok();
    if let Some(bytes) = text.chars().map(latin1).collect() {
        return Ok(bytes);
    }
    let text: Vec<u32> = text.chars().map(u32::from).collect();
    let start = text.iter().position(|&c| c > 0xff).unwrap_or(0);
    let length = text[start..].iter().take_while(|&&c| c > 0xff).count();
    let reason = "ordinal not in range(256)";
    Err(Error::unicode_encode("latin-1", &text, start, start + length, reason))
}

/// Magic string, length, text and padding.
fn wrap_header(text: &str, version: Version) -> Result<Vec<u8>> {
    let text = encode(text, version)?;
    let size_field = if version == (1, 0) { 2 } else { 4 };
    // The text ends with a newline.
    let length = text.len() + 1;
    let padding = ARRAY_ALIGN - (MAGIC_LEN + size_field + length) % ARRAY_ALIGN;
    let too_big =
        || Error::value(format!("Header length {length} too big for version={version:?}"));
    let mut out = magic_bytes(version).to_vec();
    if size_field == 2 {
        let total = u16::try_from(length + padding).map_err(|_| too_big())?;
        out.extend(total.to_le_bytes());
    } else {
        let total = u32::try_from(length + padding).map_err(|_| too_big())?;
        out.extend(total.to_le_bytes());
    }
    out.extend(text);
    out.resize(out.len() + padding, b' ');
    out.push(b'\n');
    Ok(out)
}

/// The header in the oldest version that can hold it.
fn wrap_header_guess_version(text: &str) -> Result<Vec<u8>> {
    match wrap_header(text, (1, 0)) {
        Err(e) if matches!(e.kind(), ErrorKind::Value | ErrorKind::UnicodeEncode) => {}
        done => return done,
    }
    match wrap_header(text, (2, 0)) {
        Err(e) if e.kind() == ErrorKind::UnicodeEncode => {}
        done => {
            let out = done?;
            warn(
                Category::User,
                "Stored array in format 2.0. It can only be read by NumPy >= 1.9",
            )?;
            return Ok(out);
        }
    }
    let out = wrap_header(text, (3, 0))?;
    warn(Category::User, "Stored array in format 3.0. It can only be read by NumPy >= 1.17")?;
    Ok(out)
}

/// The bytes of a file up to the array data; `None` takes the oldest version that works.
pub(super) fn header_bytes(d: &HeaderData, version: Option<Version>) -> Result<Vec<u8>> {
    let mut text = format!(
        "{{'descr': {}, 'fortran_order': {}, 'shape': {}, }}",
        d.descr,
        if d.fortran_order { "True" } else { "False" },
        fmt_tuple(&d.shape)
    );
    let growing = if d.fortran_order { d.shape.last() } else { d.shape.first() };
    if let Some(n) = growing {
        // No length has more digits than there is space for.
        let digits = n.to_string().len();
        text.extend(std::iter::repeat_n(' ', GROWTH_AXIS_MAX_DIGITS.saturating_sub(digits)));
    }
    match version {
        Some(version) => wrap_header(&text, version),
        None => wrap_header_guess_version(&text),
    }
}

/// Write a header in version 1.0 of the format.
pub fn write_array_header_1_0<W: Write + ?Sized>(fp: &mut W, d: &HeaderData) -> Result<()> {
    fp.write_all(&header_bytes(d, Some((1, 0)))?).map_err(from_io)
}

/// Write a header in version 2.0 of the format, which can be longer than 64 KiB.
pub fn write_array_header_2_0<W: Write + ?Sized>(fp: &mut W, d: &HeaderData) -> Result<()> {
    fp.write_all(&header_bytes(d, Some((2, 0)))?).map_err(from_io)
}

/// Write an array with its header.
pub fn write_array<W: Write + ?Sized>(fp: &mut W, a: &NdArray) -> Result<()> {
    write_array_with(fp, a, &WriteArrayOpts::default())
}

/// [`write_array`] with all options.
pub fn write_array_with<W: Write + ?Sized>(
    fp: &mut W,
    a: &NdArray,
    opts: &WriteArrayOpts,
) -> Result<()> {
    if write_beginning(fp, a, opts)? { write_elements(fp, a) } else { Ok(()) }
}

/// [`write_array_with`] for a file that nothing else uses.
pub(super) fn write_array_to_file(
    file: &mut File,
    a: &NdArray,
    opts: &WriteArrayOpts,
) -> Result<()> {
    if !write_beginning(file, a, opts)? {
        return Ok(());
    }
    if a.nbytes() == 0 || !(a.is_c_contiguous() || a.is_f_contiguous()) {
        return write_elements(file, a);
    }
    // SAFETY: a contiguous array has `nbytes` initialised bytes at `data_ptr`. Writing them is up
    // to the operating system, so no other code changes them meanwhile.
    let bytes = unsafe { std::slice::from_raw_parts(a.data_ptr(), a.nbytes()) };
    file.write_all(bytes).map_err(from_io)
}

/// Write the header, and pickled objects too. The result tells whether elements must follow.
fn write_beginning<W: Write + ?Sized>(
    fp: &mut W,
    a: &NdArray,
    opts: &WriteArrayOpts,
) -> Result<bool> {
    if let Some(version) = opts.version {
        check_version(version)?;
    }
    let header = header_bytes(&header_data_from_array_1_0(a)?, opts.version)?;
    fp.write_all(&header).map_err(from_io)?;
    let dtype = a.dtype();
    if dtype.has_object() || dtype.is_refcounted() || !dtype.class().is_legacy() {
        if !opts.allow_pickle {
            if dtype.has_object() || dtype.is_refcounted() {
                bail!(Value, "Object arrays cannot be saved when allow_pickle=False");
            }
            bail!(Value, "User-defined dtypes cannot be saved when allow_pickle=False");
        }
        let hooks = opts.pickle.as_deref().ok_or_else(|| no_hooks("saved"))?;
        let bytes = hooks.dumps(a)?;
        fp.write_all(&bytes).map_err(from_io)?;
        return Ok(false);
    }
    Ok(true)
}

/// The bytes of all elements, in the order in which files store them. They are copied to a
/// buffer first: the writer may be foreign code that changes the array.
fn write_elements<W: Write + ?Sized>(fp: &mut W, a: &NdArray) -> Result<()> {
    if a.nbytes() == 0 {
        return Ok(());
    }
    // `last` is the axis that is copied in one go. Contiguous arrays are one long row.
    let size = a.itemsize();
    let contiguous = a.is_c_contiguous() || a.is_f_contiguous();
    let (outer, outer_strides, last, stride) = match (a.shape(), a.strides()) {
        ([outer @ .., last], [outer_strides @ .., stride]) if !contiguous => {
            (outer, outer_strides, *last, *stride)
        }
        _ => (&[][..], &[][..], a.size(), size as isize),
    };
    let per_piece = (BUFFER_SIZE / size).max(1);
    let mut buffer: Vec<u8> = Vec::with_capacity(a.size().min(per_piece) * size);
    let mut index = vec![0usize; outer.len()];
    let mut row = a.data_ptr().cast_const();
    loop {
        let mut item = row;
        let mut left = last;
        while left > 0 {
            if buffer.len() == per_piece * size {
                fp.write_all(&buffer).map_err(from_io)?;
                buffer.clear();
            }
            let n = left.min(per_piece - buffer.len() / size);
            // SAFETY: these are `n` elements of one row of the array, whose bytes are all
            // initialised.
            unsafe { append(&mut buffer, item, n, stride, size) };
            item = item.wrapping_offset(n as isize * stride);
            left -= n;
        }
        let Some(axis) = (0..outer.len()).rev().find(|&i| index[i] + 1 < outer[i]) else { break };
        for i in axis + 1..outer.len() {
            row = row.wrapping_offset(-(index[i] as isize * outer_strides[i]));
            index[i] = 0;
        }
        index[axis] += 1;
        row = row.wrapping_offset(outer_strides[axis]);
    }
    fp.write_all(&buffer).map_err(from_io)
}

/// Append `n` elements of `size` bytes, which are `stride` bytes apart, to the buffer.
///
/// # Safety
/// All of them must be readable and initialised.
unsafe fn append(buffer: &mut Vec<u8>, from: *const u8, n: usize, stride: isize, size: usize) {
    /// The same for a size from `N` to `2 * N`: an element is its first and its last `N` bytes.
    unsafe fn halves<const N: usize>(
        to: *mut u8,
        from: *const u8,
        n: usize,
        stride: isize,
        size: usize,
    ) {
        for i in 0..n {
            // SAFETY: the caller promises it. Arrays of bytes need no alignment.
            unsafe {
                let (item, to) = (from.offset(i as isize * stride), to.add(i * size));
                to.cast::<[u8; N]>().write(item.cast::<[u8; N]>().read());
                if size > N {
                    let rest = size - N;
                    to.add(rest).cast::<[u8; N]>().write(item.add(rest).cast::<[u8; N]>().read());
                }
            }
        }
    }
    buffer.reserve(n * size);
    // SAFETY: there is room for `n * size` bytes after the end, all of which get a value.
    unsafe {
        let to = buffer.as_mut_ptr().add(buffer.len());
        match size {
            _ if stride == size as isize => std::ptr::copy_nonoverlapping(from, to, n * size),
            1 => halves::<1>(to, from, n, stride, 1),
            2 => halves::<2>(to, from, n, stride, 2),
            4 => halves::<4>(to, from, n, stride, 4),
            8 => halves::<8>(to, from, n, stride, 8),
            16 => halves::<16>(to, from, n, stride, 16),
            3 => halves::<2>(to, from, n, stride, 3),
            5..8 => halves::<4>(to, from, n, stride, size),
            9..16 => halves::<8>(to, from, n, stride, size),
            17..=32 => halves::<16>(to, from, n, stride, size),
            _ => {
                for i in 0..n {
                    let item = from.offset(i as isize * stride);
                    std::ptr::copy_nonoverlapping(item, to.add(i * size), size);
                }
            }
        }
        buffer.set_len(buffer.len() + n * size);
    }
}

// ----------------------------------------------------------------------- //
// Reading
// ----------------------------------------------------------------------- //

/// Read a header in version 1.0 of the format, after the magic string. Headers longer than
/// `max_header_size` characters are an error.
pub fn read_array_header_1_0<R: Read + ?Sized>(
    fp: &mut R,
    max_header_size: usize,
) -> Result<ArrayHeader> {
    read_array_header(fp, (1, 0), max_header_size)
}

/// Read a header in version 2.0 of the format, after the magic string. Headers longer than
/// `max_header_size` characters are an error.
pub fn read_array_header_2_0<R: Read + ?Sized>(
    fp: &mut R,
    max_header_size: usize,
) -> Result<ArrayHeader> {
    read_array_header(fp, (2, 0), max_header_size)
}

/// Read a header in any version of the format, after the magic string and version.
pub fn read_array_header<R: Read + ?Sized>(
    fp: &mut R,
    version: Version,
    max_header_size: usize,
) -> Result<ArrayHeader> {
    const LENGTH: &str = "array header length";
    let length = match version {
        (1, 0) => {
            let b = read_bytes(fp, 2, LENGTH)?;
            usize::from(u16::from_le_bytes([b[0], b[1]]))
        }
        (2 | 3, 0) => {
            let b = read_bytes(fp, 4, LENGTH)?;
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        }
        _ => bail!(Value, "Invalid version {version:?}"),
    };
    let bytes = read_bytes(fp, length, "array header")?;
    let text: Vec<char> = if version == (3, 0) {
        crate::cast::strings::decode_utf8(&bytes)?.chars().collect()
    } else {
        bytes.iter().map(|&b| char::from(b)).collect()
    };
    if text.len() > max_header_size {
        bail!(
            Value,
            "Header info length ({}) is large and may not be safe to load securely.\n\
             To allow loading, adjust `max_header_size` or fully trust the `.npy` file using \
             `allow_pickle=True`.\n\
             For safety against large resource use or crashes, sandboxing may be necessary.",
            text.len()
        );
    }
    parse_header(&header_value(&text, version)?)
}

/// The value of the text of a header.
fn header_value(text: &[char], version: Version) -> Result<Literal> {
    let cannot_parse = |text: &[char]| {
        let text: Vec<u32> = text.iter().map(|&c| u32::from(c)).collect();
        crate::err!(Value, "Cannot parse header: {}", pytext::repr_str(&text))
    };
    match literal_eval(text) {
        Ok(value) => return Ok(value),
        Err(ParseError::Error(e)) => return Err(e),
        Err(ParseError::Syntax) if version > (2, 0) => return Err(cannot_parse(text)),
        Err(ParseError::Syntax) => {}
    }
    let text = without_long_suffixes(text).map_err(|e| e.into_token_error())?;
    match literal_eval(&text) {
        Ok(value) => {
            warn(
                Category::User,
                "Reading `.npy` or `.npz` file required additional header parsing as it was \
                 created on Python 2. Save the file again to speed up loading and avoid this \
                 warning.",
            )?;
            Ok(value)
        }
        Err(ParseError::Error(e)) => Err(e),
        Err(ParseError::Syntax) => Err(cannot_parse(&text)),
    }
}

fn parse_header(d: &Literal) -> Result<ArrayHeader> {
    let Literal::Dict(entries) = d else {
        bail!(Value, "Header is not a dictionary: {}", d.repr()?);
    };
    let [Some(descr), Some(fortran_order), Some(shape)] = EXPECTED_KEYS.map(|key| d.get(key))
    else {
        return wrong_keys(entries);
    };
    if entries.len() != EXPECTED_KEYS.len() {
        return wrong_keys(entries);
    }
    let dims = match shape {
        Literal::Tuple(dims) => dims,
        _ => bail!(Value, "shape is not valid: {}", shape.repr()?),
    };
    if !dims.iter().all(|n| matches!(n, Literal::Int(_) | Literal::Bool(_))) {
        bail!(Value, "shape is not valid: {}", shape.repr()?);
    }
    let Literal::Bool(fortran_order) = *fortran_order else {
        bail!(Value, "fortran_order is not a valid bool: {}", fortran_order.repr()?);
    };
    let dtype = descr_to_dtype(descr).or_else(|e| {
        if !e.is_type_error() {
            return Err(e);
        }
        let text = descr.repr()?;
        Err(crate::err!(Value, "descr is not a valid dtype descriptor: {text}").with_cause(e))
    })?;
    let int = |n: &Literal| match n {
        Literal::Int(n) => n.clone(),
        n => PyInt::from(i32::from(*n == Literal::Bool(true))),
    };
    Ok(ArrayHeader {
        shape: dims.iter().map(int).collect(),
        truth_values: dims.iter().map(|n| matches!(n, Literal::Bool(_))).collect(),
        fortran_order,
        dtype,
    })
}

fn wrong_keys<T>(entries: &[(Literal, Literal)]) -> Result<T> {
    let keys: Vec<&Literal> = entries.iter().map(|(key, _)| key).collect();
    let keys = Literal::List(Literal::sorted(&keys)?).repr()?;
    bail!(Value, "Header does not contain the correct keys: {keys}")
}

impl ArrayHeader {
    /// The shape as the tuple that is in the file, where `True` and `False` may stand for 1 and 0.
    pub fn shape_literal(&self) -> Literal {
        let entry = |(n, &truth_value): (&PyInt, &bool)| match truth_value {
            true => Literal::Bool(n.as_i64() == Some(1)),
            false => Literal::Int(n.clone()),
        };
        Literal::Tuple(self.shape.iter().zip(&self.truth_values).map(entry).collect())
    }

    /// Number of elements, which wraps around like `np.multiply.reduce(shape)` does.
    fn count(&self) -> Result<i64> {
        let too_large =
            || Error::new(ErrorKind::Overflow, "Python int too large to convert to C long");
        let mut bits = Vec::with_capacity(self.shape.len());
        for n in &self.shape {
            bits.push(n.as_i64().or(n.as_u64().map(|n| n as i64)).ok_or_else(too_large)?);
        }
        let unsigned = self.shape.iter().filter(|n| n.as_i64().is_none()).count();
        let truth_values = self.truth_values.iter().filter(|&&b| b).count();
        if unsigned > 0 && unsigned + truth_values < bits.len() {
            // `int64` and `uint64` have only `float64` in common. The processor turns what is too
            // large afterwards into the smallest integer.
            for (bits, n) in bits.iter_mut().zip(&self.shape) {
                *bits = match n.as_i64().map(|n| n as f64) {
                    Some(x) if x < 2f64.powi(63) => x as i64,
                    _ => i64::MIN,
                };
            }
            errstate::report("reduce", FpFlags::INVALID)?;
        }
        let count = bits.into_iter().fold(1, i64::wrapping_mul);
        Ok(count)
    }

    /// The shape of a new array.
    pub(super) fn dims(&self) -> Result<Dims> {
        if self.truth_values.contains(&true) {
            bail!(Type, "an integer is required");
        }
        let n = |n: &PyInt| match (n.as_i64(), n.is_negative()) {
            (Some(n), false) => Ok(n as usize),
            (_, true) => bail!(Value, "negative dimensions are not allowed"),
            _ => bail!(Overflow, "Python int too large to convert to C long"),
        };
        self.shape.iter().map(n).collect()
    }

    /// The shape as an argument of `reshape`, where one length may be unknown. For files in
    /// Fortran order it is the reverse.
    fn new_shape(&self) -> Result<NewShape> {
        let n = |(n, &truth_value): (&PyInt, &bool)| {
            if truth_value {
                bail!(Type, "an integer is required");
            }
            match n.as_i64().map(isize::try_from) {
                Some(Ok(n)) => Ok(n),
                _ => bail!(Value, "Maximum allowed dimension exceeded"),
            }
        };
        let axes = self.shape.iter().zip(&self.truth_values);
        if self.fortran_order { axes.rev().map(n).collect() } else { axes.map(n).collect() }
    }
}

/// Read an array with its header.
pub fn read_array<R: Read>(fp: &mut R) -> Result<NdArray> {
    match read_array_with(fp, &ReadArrayOpts::default())? {
        Unpickled::Array(a) => Ok(a),
        // Without `allow_pickle` nothing is unpickled.
        Unpickled::Object(_) => bail!(Runtime, "an array was expected"),
    }
}

/// [`read_array`] with all options. The pickle of an object array may hold any object.
pub fn read_array_with<R: Read>(fp: &mut R, opts: &ReadArrayOpts) -> Result<Unpickled> {
    let limit = if opts.allow_pickle { usize::MAX } else { opts.max_header_size };
    let version = read_magic(fp)?;
    check_version(version)?;
    let header = read_array_header(fp, version, limit)?;
    let count = header.count()?;
    if header.dtype.has_object() || header.dtype.is_refcounted() {
        if !opts.allow_pickle {
            bail!(Value, "Object arrays cannot be loaded when allow_pickle=False");
        }
        let hooks = opts.pickle.as_deref().ok_or_else(|| no_hooks("loaded"))?;
        let args = PickleArgs { encoding: opts.encoding, fix_imports: opts.fix_imports };
        return hooks.loads(fp, &args).map_err(|e| match e.kind() {
            ErrorKind::Unicode | ErrorKind::UnicodeDecode | ErrorKind::UnicodeEncode => {
                let text = format!(
                    "Unpickling a python object failed: {}\n\
                     You may need to pass the encoding= option to numpy.load",
                    hooks.error_repr(&e)
                );
                Error::new(ErrorKind::Unicode, text).with_cause(e)
            }
            _ => e,
        });
    }
    let flat = if opts.is_file {
        read_file_elements(fp, &header, count)?
    } else {
        read_stream_elements(fp, &header.dtype, count)?
    };
    if i64::try_from(flat.size()) != Ok(count) {
        return not_all_data(&header, count, flat.size());
    }
    let a = flat.reshape(header.new_shape()?)?;
    Ok(Unpickled::Array(if header.fortran_order { a.t() } else { a }))
}

fn not_all_data<T>(header: &ArrayHeader, count: i64, found: usize) -> Result<T> {
    bail!(
        Value,
        "Failed to read all data for array. Expected {} = {count} elements, could only read \
         {found} elements. (file seems not fully written?)",
        header.shape_literal().repr()?
    )
}

/// A new array and the memory of its elements.
fn with_bytes<T>(a: &NdArray, fill: impl FnOnce(&mut [u8]) -> T) -> T {
    debug_assert!(!a.dtype().is_refcounted() && a.is_c_contiguous());
    // SAFETY: the array is zeroed, contiguous and holds no references. It was just made, so no
    // other handle can reach its memory while `fill` runs.
    fill(unsafe { std::slice::from_raw_parts_mut(a.data_ptr(), a.nbytes()) })
}

/// Memory that is zeroed by the operating system only when it is used, so a header that claims
/// a huge array costs nothing before the data is there.
fn new_array(count: usize, dtype: &DType) -> Result<NdArray> {
    NdArray::zeros(count, dtype)
}

/// Read from a stream, in pieces.
fn read_stream_elements<R: Read>(fp: &mut R, dtype: &DType, count: i64) -> Result<NdArray> {
    let Ok(count) = usize::try_from(count) else {
        bail!(Value, "negative dimensions are not allowed");
    };
    let a = new_array(count, dtype)?;
    let size = dtype.itemsize();
    if size > 0 && a.nbytes() > 0 {
        let piece = BUFFER_SIZE / BUFFER_SIZE.min(size) * size;
        with_bytes(&a, |bytes| {
            for piece in bytes.chunks_mut(piece) {
                let got = read_full(fp, piece)?;
                if got < piece.len() {
                    return end_of_file("array data", piece.len(), got);
                }
            }
            Ok(())
        })?;
    }
    Ok(a)
}

/// Read from a file, like `np.fromfile`.
fn read_file_elements<R: Read>(fp: &mut R, header: &ArrayHeader, count: i64) -> Result<NdArray> {
    let dtype = &header.dtype;
    let size = dtype.itemsize();
    let inner: usize = dtype.subarray_parts().map_or(1, |(_, shape)| shape.iter().product());
    let Ok(wanted) = usize::try_from(count) else {
        // A negative count asks for everything there is, which is never the right number.
        let mut rest = 0u64;
        let mut buffer = vec![0; BUFFER_SIZE];
        loop {
            match fp.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => rest += n as u64,
                Err(e) if e.kind() == IoKind::Interrupted => {}
                Err(e) => return Err(from_io(e)),
            }
        }
        let found = (rest as usize).checked_div(size).unwrap_or(0) * inner;
        return not_all_data(header, count, found);
    };
    let a = new_array(wanted, dtype)?;
    if a.nbytes() > 0 {
        let got = with_bytes(&a, |bytes| read_full(fp, bytes))?;
        if got < a.nbytes() {
            return not_all_data(header, count, got / size * inner);
        }
    }
    Ok(a)
}
