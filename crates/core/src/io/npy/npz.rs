//! Archives of arrays: `NpzFile`, `savez` and `savez_compressed` (`lib/_npyio_impl.py`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use super::format::{
    MAGIC_PREFIX, ReadArrayOpts, WriteArrayOpts, read_array_with, write_array_with,
};
use super::zip::ZipArchive;
use super::zip_write::{Sink, WriteSeek, ZipWriter};
use super::{LoadOpts, PickleHooks, Unpickled, create_file, open_to_read, with_suffix};
use crate::array::NdArray;
use crate::error::Result;
use crate::object::ObjectRef;
use crate::{bail, pytext};

/// A stream that archives can be read from.
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek + ?Sized> ReadSeek for T {}

/// The content of a member of an archive.
#[derive(Debug)]
#[non_exhaustive]
pub enum NpzItem {
    Array(NdArray),
    /// An object array may turn out to be some other object.
    Object(ObjectRef),
    /// The bytes of a member that is no `.npy` file.
    Bytes(Vec<u8>),
}

/// An open `.npz` file. Arrays are loaded when they are asked for, and again every time.
///
/// Members can be asked for with or without the suffix `.npy`.
pub struct NpzFile<'a> {
    /// `None` once the file is closed.
    archive: RefCell<Option<Rc<ZipArchive<'a>>>>,
    /// The name of the file, for `repr`.
    name: Option<String>,
    files: Vec<String>,
    /// Names of the members by the keys that find them.
    members: HashMap<String, String>,
    opts: ReadArrayOpts,
}

impl NpzFile<'static> {
    /// Open an archive (`np.load(path, ..)`).
    pub fn open(path: impl AsRef<Path>, opts: &LoadOpts) -> Result<NpzFile<'static>> {
        let path = path.as_ref();
        let name = path.to_string_lossy().into_owned();
        NpzFile::with_name(Box::new(open_to_read(path)?), Some(name), opts)
    }
}

impl<'a> NpzFile<'a> {
    /// The archive in a stream (`NpzFile(stream, ..)`).
    pub fn new(stream: impl Read + Seek + 'a, opts: &LoadOpts) -> Result<NpzFile<'a>> {
        NpzFile::with_name(Box::new(stream), None, opts)
    }

    pub(super) fn with_name(
        stream: Box<dyn ReadSeek + 'a>,
        name: Option<String>,
        opts: &LoadOpts,
    ) -> Result<NpzFile<'a>> {
        let archive = ZipArchive::new(stream)?;
        let mut files = Vec::new();
        let mut members = HashMap::new();
        for member in archive.names() {
            let key = member.strip_suffix(".npy").unwrap_or(member);
            files.push(key.to_owned());
            members.insert(key.to_owned(), member.to_owned());
        }
        // Full names win over names without the suffix.
        members.extend(archive.names().map(|m| (m.to_owned(), m.to_owned())));
        let archive = RefCell::new(Some(Rc::new(archive)));
        Ok(NpzFile { archive, name, files, members, opts: opts.read_array_opts(false) })
    }

    /// The names of all members, without the suffix `.npy`.
    pub fn files(&self) -> &[String] {
        &self.files
    }
    /// `npz.keys()`, in the order of the archive.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.files.iter().map(|name| &**name)
    }
    /// `len(npz)`
    pub fn len(&self) -> usize {
        self.files.len()
    }
    /// Has the archive no members?
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
    /// `key in npz`
    pub fn contains(&self, key: &str) -> bool {
        self.members.contains_key(key)
    }

    /// `npz[key]`
    pub fn getitem(&self, key: &str) -> Result<NpzItem> {
        let Some(member) = self.members.get(key) else {
            bail!(Key, "{key} is not a file in the archive");
        };
        // The hooks below may close the file, so this must keep the archive alive.
        let archive = self.archive.borrow().clone();
        let Some(archive) = archive else {
            bail!(Attribute, "'NoneType' object has no attribute 'open'");
        };
        let mut reader = archive.open(member)?;
        if reader.peek(MAGIC_PREFIX.len())? != MAGIC_PREFIX {
            return Ok(NpzItem::Bytes(reader.read_all()?));
        }
        Ok(match read_array_with(&mut reader, &self.opts)? {
            Unpickled::Array(a) => NpzItem::Array(a),
            Unpickled::Object(o) => NpzItem::Object(o),
        })
    }

    /// `npz[key]` for a member that is an array. Others are a `TypeError`.
    pub fn array(&self, key: &str) -> Result<NdArray> {
        match self.getitem(key)? {
            NpzItem::Array(a) => Ok(a),
            _ => bail!(Type, "{key} is not an array"),
        }
    }

    /// `npz.get(key)`: `None` if there is no such member.
    pub fn get(&self, key: &str) -> Result<Option<NpzItem>> {
        if self.contains(key) { self.getitem(key).map(Some) } else { Ok(None) }
    }

    /// `npz.items()`: every name with its content, loaded as the iterator goes on.
    pub fn items(&self) -> impl Iterator<Item = Result<(&str, NpzItem)>> {
        self.files.iter().map(|key| Ok((&**key, self.getitem(key)?)))
    }

    /// `npz.values()`
    pub fn values(&self) -> impl Iterator<Item = Result<NpzItem>> {
        self.files.iter().map(|key| self.getitem(key))
    }

    /// `getattr(npz.f, name)`: like [`NpzFile::getitem`], but a missing name is an
    /// `AttributeError`.
    pub fn f(&self, name: &str) -> Result<NpzItem> {
        if !self.contains(name) {
            bail!(Attribute, "{name}");
        }
        self.getitem(name)
    }

    /// Close the file. The names of the members stay known. Reads that are going on in a
    /// callback of this file still finish.
    pub fn close(&self) {
        // Dropping the stream may run foreign code, so the borrow must end before.
        let archive = self.archive.borrow_mut().take();
        drop(archive);
    }
}

/// `repr(npz)`: the name and the first five members.
impl fmt::Debug for NpzFile<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 5;
        let closed = self.archive.borrow().is_none();
        let name = self.name.as_deref().filter(|_| !closed).unwrap_or("object");
        let name: Vec<u32> = name.chars().map(u32::from).collect();
        let shown = self.files[..self.files.len().min(SHOWN)].join(", ");
        let more = if self.files.len() > SHOWN { "..." } else { "" };
        write!(f, "NpzFile {} with keys: {shown}{more}", pytext::repr_str(&name))
    }
}

impl fmt::Display for NpzFile<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

// ----------------------------------------------------------------------- //
// savez
// ----------------------------------------------------------------------- //

/// Options of [`savez_with`] and its relatives.
#[derive(Clone, Debug)]
pub struct SavezOpts {
    pub allow_pickle: bool,
    /// What saves object arrays.
    pub pickle: Option<Arc<dyn PickleHooks>>,
    /// Compress the members, for the functions that write to a stream. [`savez_compressed`] does
    /// it always and [`savez`] never.
    pub compress: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SavezOpts {
    fn default() -> Self {
        SavezOpts { allow_pickle: true, pickle: None, compress: false, __more: () }
    }
}

/// `np.savez(path, *args, **kwds)`: write several arrays to an uncompressed `.npz` file. Arrays
/// without a name are called `arr_0`, `arr_1`, ... and come after the others.
pub fn savez(path: impl AsRef<Path>, args: &[&NdArray], kwds: &[(&str, &NdArray)]) -> Result<()> {
    savez_with(path, args, kwds, &SavezOpts::default())
}

/// [`savez`] with all options.
pub fn savez_with(
    path: impl AsRef<Path>,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
    opts: &SavezOpts,
) -> Result<()> {
    save_file(path.as_ref(), args, kwds, &SavezOpts { compress: false, ..opts.clone() })
}

/// `np.savez_compressed(path, *args, **kwds)`: [`savez`] with deflated members.
pub fn savez_compressed(
    path: impl AsRef<Path>,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
) -> Result<()> {
    savez_compressed_with(path, args, kwds, &SavezOpts::default())
}

/// [`savez_compressed`] with all options.
pub fn savez_compressed_with(
    path: impl AsRef<Path>,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
    opts: &SavezOpts,
) -> Result<()> {
    save_file(path.as_ref(), args, kwds, &SavezOpts { compress: true, ..opts.clone() })
}

/// [`savez`] to a stream that cannot seek. The sizes of the members come after their data.
pub fn savez_to(
    mut stream: impl Write,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
    opts: &SavezOpts,
) -> Result<()> {
    save_archive(Sink::Stream(&mut stream), &name_arrays(args, kwds)?, opts)
}

/// [`savez`] to a stream that can seek, from its current position on.
pub fn savez_seek_to(
    mut stream: impl Write + Seek,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
    opts: &SavezOpts,
) -> Result<()> {
    save_archive(Sink::Seekable(&mut stream), &name_arrays(args, kwds)?, opts)
}

/// All arrays with their names, in the order in which they are written.
fn name_arrays<'b>(
    args: &[&'b NdArray],
    kwds: &[(&str, &'b NdArray)],
) -> Result<Vec<(String, &'b NdArray)>> {
    let mut all: Vec<(String, &NdArray)> =
        kwds.iter().map(|&(name, a)| (name.to_owned(), a)).collect();
    for (i, &a) in args.iter().enumerate() {
        let name = format!("arr_{i}");
        if kwds.iter().any(|(other, _)| *other == name) {
            bail!(Value, "Cannot use un-named variables and keyword {name}");
        }
        all.push((name, a));
    }
    Ok(all)
}

fn save_file(
    path: &Path,
    args: &[&NdArray],
    kwds: &[(&str, &NdArray)],
    opts: &SavezOpts,
) -> Result<()> {
    let arrays = name_arrays(args, kwds)?;
    let mut file: File = create_file(&with_suffix(path, ".npz"))?;
    let file: &mut dyn WriteSeek = &mut file;
    save_archive(Sink::Seekable(file), &arrays, opts)
}

/// `_savez`. If an array cannot be saved, the archive still becomes a valid one with everything
/// up to it.
fn save_archive(sink: Sink<'_>, arrays: &[(String, &NdArray)], opts: &SavezOpts) -> Result<()> {
    let mut zip = ZipWriter::new(sink, opts.compress)?;
    let array_opts = WriteArrayOpts {
        allow_pickle: opts.allow_pickle,
        pickle: opts.pickle.clone(),
        ..WriteArrayOpts::default()
    };
    let written = arrays.iter().try_for_each(|(name, a)| {
        zip.add(&format!("{name}.npy"), |stream| write_array_with(stream, a, &array_opts))
    });
    let finished = zip.finish();
    written.and(finished)
}
