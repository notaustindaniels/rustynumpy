//! `.npy` and `.npz` files, `memmap` and `DataSource` (`load` and `save` of
//! `lib/_npyio_impl.py`).
//!
//! Object arrays are stored as Python pickles. Rust cannot make or read those, so functions that
//! meet one use the [`PickleHooks`] in their options.

mod datasource;
mod descr;
mod format;
mod lexer;
mod literal;
mod memmap;
mod npz;
mod zip;
mod zip_write;

use std::fs::File;
use std::io::{ErrorKind as IoKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use crate::array::NdArray;
use crate::bail;
use crate::error::{Detail, Error, ErrorKind, Result};
use crate::object::ObjectRef;
use crate::pytext;

pub use datasource::{DataFile, DataSource, Repository};
pub use descr::{descr_to_dtype, drop_metadata, dtype_to_descr};
pub use format::{
    ARRAY_ALIGN, ArrayHeader, BUFFER_SIZE, EXPECTED_KEYS, GROWTH_AXIS_MAX_DIGITS, HeaderData,
    MAGIC_LEN, MAGIC_PREFIX, MAX_HEADER_SIZE, ReadArrayOpts, Version, WriteArrayOpts,
    header_data_from_array_1_0, isfileobj, magic, read_array, read_array_header,
    read_array_header_1_0, read_array_header_2_0, read_array_with, read_magic, write_array,
    write_array_header_1_0, write_array_header_2_0, write_array_with,
};
pub use literal::Literal;
pub use memmap::{
    Memmap, MemmapMode, MemmapOpts, OpenMemmapOpts, memmap, memmap_file, memmap_with, open_memmap,
    open_memmap_with,
};
pub use npz::{
    NpzFile, NpzItem, ReadSeek, SavezOpts, savez, savez_compressed, savez_compressed_with,
    savez_seek_to, savez_to, savez_with,
};

// ----------------------------------------------------------------------- //
// Pickles
// ----------------------------------------------------------------------- //

/// How to read `str` objects of Python 2 in pickles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PickleEncoding {
    /// `"ASCII"`
    #[default]
    Ascii,
    /// `"latin1"`
    Latin1,
    /// `"bytes"`
    Bytes,
}

impl PickleEncoding {
    /// The value of the `encoding` argument of `pickle.load`.
    pub fn as_str(self) -> &'static str {
        match self {
            PickleEncoding::Ascii => "ASCII",
            PickleEncoding::Latin1 => "latin1",
            PickleEncoding::Bytes => "bytes",
        }
    }
}

impl FromStr for PickleEncoding {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "ASCII" => PickleEncoding::Ascii,
            "latin1" => PickleEncoding::Latin1,
            "bytes" => PickleEncoding::Bytes,
            _ => bail!(Value, "encoding must be 'ASCII', 'latin1', or 'bytes'"),
        })
    }
}

/// Arguments of `pickle.load`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PickleArgs {
    pub encoding: PickleEncoding,
    pub fix_imports: bool,
}

/// The content of a file that may hold any object.
#[derive(Debug)]
pub enum Unpickled {
    Array(NdArray),
    Object(ObjectRef),
}

/// The functions of Python's `pickle` module that files with objects need.
pub trait PickleHooks: std::fmt::Debug {
    /// `pickle.dumps(a, protocol=4)`
    fn dumps(&self, a: &NdArray) -> Result<Vec<u8>>;

    /// `pickle.load(stream, ..)`. It should not read more than the pickle.
    ///
    /// Python objects cannot come out of the reader; its errors are those of this crate if
    /// [`std::io::Error::downcast`] finds an [`Error`] in them.
    fn loads(&self, stream: &mut dyn Read, args: &PickleArgs) -> Result<Unpickled>;

    /// `repr` of an exception that [`PickleHooks::loads`] raised.
    fn error_repr(&self, error: &Error) -> String {
        let name = error.kind().python_name();
        let quoted = |s: &str| pytext::repr_str(&s.chars().map(u32::from).collect::<Vec<_>>());
        match error.detail() {
            Detail::Decode { encoding, bytes, start, end, reason } => format!(
                "{name}({}, {}, {start}, {end}, {})",
                quoted(encoding),
                pytext::repr_bytes(bytes),
                quoted(reason)
            ),
            Detail::Encode { encoding, text, start, end, reason } => format!(
                "{name}({}, {}, {start}, {end}, {})",
                quoted(encoding),
                pytext::repr_str(text),
                quoted(reason)
            ),
            _ => format!("{name}({})", quoted(&error.message())),
        }
    }
}

fn no_hooks(what: &str) -> Error {
    crate::err!(
        NotImplemented,
        "object arrays are {what} as Python pickles, which needs the `pickle` option"
    )
}

// ----------------------------------------------------------------------- //
// Files
// ----------------------------------------------------------------------- //

/// An error of a stream. Errors of this crate that went through a [`Read`] or [`Write`]
/// come out unchanged.
pub(in crate::io) fn from_io(e: std::io::Error) -> Error {
    match e.downcast::<Error>() {
        Ok(e) => e,
        Err(e) => os_error(&e, None),
    }
}

fn to_io(e: Error) -> std::io::Error {
    std::io::Error::other(e)
}

/// The text of Python's `OSError`: `[Errno 2] No such file or directory: 'x'`.
pub(in crate::io) fn os_error(e: &std::io::Error, path: Option<&Path>) -> Error {
    let kind = match e.kind() {
        IoKind::NotFound => ErrorKind::FileNotFound,
        IoKind::UnexpectedEof => ErrorKind::Eof,
        _ => ErrorKind::Os,
    };
    let mut text = e.to_string();
    if let Some(code) = e.raw_os_error() {
        let suffix = format!(" (os error {code})");
        text = format!("[Errno {code}] {}", text.strip_suffix(&suffix).unwrap_or(&text));
    }
    if let Some(path) = path {
        text = format!("{text}: {}", repr_path(path));
    }
    Error::new(kind, text)
}

fn repr_path(path: &Path) -> String {
    pytext::repr_str(&path.to_string_lossy().chars().map(u32::from).collect::<Vec<_>>())
}

/// `open(path, 'rb')`, which unlike the operating system refuses directories.
fn open_to_read(path: &Path) -> Result<File> {
    let file = File::open(path).map_err(|e| os_error(&e, Some(path)))?;
    refuse_directory(&file, path)?;
    Ok(file)
}

pub(in crate::io) fn refuse_directory(file: &File, path: &Path) -> Result<()> {
    if file.metadata().is_ok_and(|m| m.is_dir()) {
        bail!(Os, "[Errno 21] Is a directory: {}", repr_path(path));
    }
    Ok(())
}

fn create_file(path: &Path) -> Result<File> {
    File::create(path).map_err(|e| os_error(&e, Some(path)))
}

/// Fill the buffer unless the stream ends before that; gives the number of bytes.
fn read_full<R: Read + ?Sized>(fp: &mut R, buffer: &mut [u8]) -> Result<usize> {
    let mut done = 0;
    while done < buffer.len() {
        match fp.read(&mut buffer[done..]) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == IoKind::Interrupted => {}
            Err(e) => return Err(from_io(e)),
        }
    }
    Ok(done)
}

/// The path with a suffix, unless it has that already.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut path = path.as_os_str().to_owned();
    if !path.as_encoded_bytes().ends_with(suffix.as_bytes()) {
        path.push(suffix);
    }
    path.into()
}

// ----------------------------------------------------------------------- //
// save
// ----------------------------------------------------------------------- //

/// Options of [`save_with`] and [`save_to`].
#[derive(Clone, Debug)]
pub struct SaveOpts {
    pub allow_pickle: bool,
    /// What saves object arrays.
    pub pickle: Option<Arc<dyn PickleHooks>>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SaveOpts {
    fn default() -> Self {
        SaveOpts { allow_pickle: true, pickle: None, __more: () }
    }
}

impl SaveOpts {
    fn write_array_opts(&self) -> WriteArrayOpts {
        WriteArrayOpts {
            allow_pickle: self.allow_pickle,
            pickle: self.pickle.clone(),
            ..WriteArrayOpts::default()
        }
    }
}

/// `np.save(path, a)`: write an array to a `.npy` file. The path gets this suffix if it has
/// another one.
pub fn save(path: impl AsRef<Path>, a: &NdArray) -> Result<()> {
    save_with(path, a, &SaveOpts::default())
}

/// [`save`] with all options.
pub fn save_with(path: impl AsRef<Path>, a: &NdArray, opts: &SaveOpts) -> Result<()> {
    let mut file = create_file(&with_suffix(path.as_ref(), ".npy"))?;
    format::write_array_to_file(&mut file, a, &opts.write_array_opts())
}

/// `np.save(stream, a)`. Several arrays can follow each other in a stream.
pub fn save_to(mut stream: impl Write, a: &NdArray, opts: &SaveOpts) -> Result<()> {
    write_array_with(&mut stream, a, &opts.write_array_opts())
}

// ----------------------------------------------------------------------- //
// load
// ----------------------------------------------------------------------- //

/// Options of [`load_with`], [`load_from`] and [`load_mmap`].
#[derive(Clone, Debug)]
pub struct LoadOpts {
    /// Load pickled objects, and trust the file: there is no limit for headers then.
    pub allow_pickle: bool,
    /// What loads pickled objects.
    pub pickle: Option<Arc<dyn PickleHooks>>,
    /// Use the names of Python 3 for modules that Python 2 pickled.
    pub fix_imports: bool,
    /// How to read `str` objects that Python 2 pickled.
    pub encoding: PickleEncoding,
    /// Headers of more characters are an error, unless `allow_pickle` is set.
    pub max_header_size: usize,
    /// For [`load_from`]: the stream is a file of the operating system. See
    /// [`ReadArrayOpts::is_file`].
    pub is_file: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for LoadOpts {
    fn default() -> Self {
        LoadOpts {
            allow_pickle: false,
            pickle: None,
            fix_imports: true,
            encoding: PickleEncoding::Ascii,
            max_header_size: MAX_HEADER_SIZE,
            is_file: false,
            __more: (),
        }
    }
}

impl LoadOpts {
    fn read_array_opts(&self, is_file: bool) -> ReadArrayOpts {
        ReadArrayOpts {
            allow_pickle: self.allow_pickle,
            pickle: self.pickle.clone(),
            encoding: self.encoding,
            fix_imports: self.fix_imports,
            max_header_size: self.max_header_size,
            is_file,
            ..ReadArrayOpts::default()
        }
    }
}

/// What a file contained.
#[derive(Debug)]
#[non_exhaustive]
pub enum Loaded<'a> {
    /// The array of a `.npy` file, or an array out of a pickle.
    Array(NdArray),
    /// Any other pickled object.
    Object(ObjectRef),
    /// An archive of arrays.
    Npz(NpzFile<'a>),
    /// The array of a `.npy` file, mapped into memory ([`load_mmap`]).
    Memmap(Memmap),
}

impl From<Unpickled> for Loaded<'_> {
    fn from(v: Unpickled) -> Self {
        match v {
            Unpickled::Array(a) => Loaded::Array(a),
            Unpickled::Object(o) => Loaded::Object(o),
        }
    }
}

/// The kinds of files that `np.load` knows.
enum FileType {
    Npy,
    Npz,
    Pickle,
}

/// Look at the beginning of a stream and go back to it.
fn file_type(stream: &mut (impl Read + Seek)) -> Result<FileType> {
    let mut magic = [0; MAGIC_PREFIX.len()];
    let n = read_full(stream, &mut magic)?;
    if n == 0 {
        bail!(Eof, "No data left in file");
    }
    stream.seek(SeekFrom::Current(-(n as i64))).map_err(from_io)?;
    Ok(if magic.starts_with(b"PK\x03\x04") || magic.starts_with(b"PK\x05\x06") {
        FileType::Npz
    } else if &magic == MAGIC_PREFIX {
        FileType::Npy
    } else {
        FileType::Pickle
    })
}

/// `np.load(path)` for a `.npy` file: the array in it. Use [`load_npz`] for archives and
/// [`load_with`] for files that may be either.
pub fn load(path: impl AsRef<Path>) -> Result<NdArray> {
    match load_with(path, &LoadOpts::default())? {
        Loaded::Array(a) => Ok(a),
        _ => bail!(Type, "this file is an archive of arrays; `load_npz` opens it"),
    }
}

/// `np.load(path, ..)`: whatever the file contains.
pub fn load_with(path: impl AsRef<Path>, opts: &LoadOpts) -> Result<Loaded<'static>> {
    let path = path.as_ref();
    let file = open_to_read(path)?;
    load_any(file, Some(path), opts)
}

/// `np.load(stream, ..)`: one array of a stream, which afterwards is at the end of that array.
/// An archive keeps the stream.
pub fn load_from<'a>(stream: impl Read + Seek + 'a, opts: &LoadOpts) -> Result<Loaded<'a>> {
    load_any(stream, None, opts)
}

fn load_any<'a>(
    mut stream: impl Read + Seek + 'a,
    path: Option<&Path>,
    opts: &LoadOpts,
) -> Result<Loaded<'a>> {
    match file_type(&mut stream)? {
        FileType::Npz => {
            let name = path.map(|p| p.to_string_lossy().into_owned());
            Ok(Loaded::Npz(NpzFile::with_name(Box::new(stream), name, opts)?))
        }
        FileType::Npy => {
            Ok(read_array_with(&mut stream, &opts.read_array_opts(opts.is_file || path.is_some()))?
                .into())
        }
        FileType::Pickle => {
            if !opts.allow_pickle {
                bail!(
                    Value,
                    "This file contains pickled (object) data. If you trust the file you can load \
                     it unsafely using the `allow_pickle=` keyword argument or `pickle.load()`."
                );
            }
            let hooks = opts.pickle.as_deref().ok_or_else(|| no_hooks("loaded"))?;
            let args = PickleArgs { encoding: opts.encoding, fix_imports: opts.fix_imports };
            let loaded = hooks.loads(&mut stream, &args).map_err(|e| {
                let file = path.map_or_else(|| "<stream>".to_owned(), repr_path);
                let text = format!("Failed to interpret file {file} as a pickle");
                Error::new(ErrorKind::Unpickling, text).with_cause(e)
            })?;
            Ok(loaded.into())
        }
    }
}

/// `np.load(path)` for a `.npz` file: a view of the archive that loads arrays when they are
/// asked for.
pub fn load_npz(path: impl AsRef<Path>) -> Result<NpzFile<'static>> {
    match load_with(path, &LoadOpts::default())? {
        Loaded::Npz(npz) => Ok(npz),
        _ => bail!(Type, "this file is no archive of arrays; `load` reads it"),
    }
}

/// `np.load(path, mmap_mode=mode, ..)`: `.npy` files are mapped into memory, for all others this
/// is [`load_with`].
///
/// # Safety
/// The file must not change or get shorter while the map exists, except through the map. See
/// [`memmap()`].
pub unsafe fn load_mmap(
    path: impl AsRef<Path>,
    mode: MemmapMode,
    opts: &LoadOpts,
) -> Result<Loaded<'static>> {
    let path = path.as_ref();
    let mut file = open_to_read(path)?;
    if !matches!(file_type(&mut file)?, FileType::Npy) {
        return load_any(file, Some(path), opts);
    }
    drop(file);
    let open_opts = OpenMemmapOpts {
        max_header_size: if opts.allow_pickle { usize::MAX } else { opts.max_header_size },
        ..OpenMemmapOpts::default()
    };
    // SAFETY: the caller promises it.
    Ok(Loaded::Memmap(unsafe { open_memmap_with(path, mode, &open_opts) }?))
}
