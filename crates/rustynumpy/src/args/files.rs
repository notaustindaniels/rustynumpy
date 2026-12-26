//! What functions read from and write to.

use rustynumpy_core as engine;
use rustynumpy_core::{Error, ErrorKind};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, Take, Write};
use std::path::{Path, PathBuf};

/// Where functions like [`np::load`](crate::load) and [`np::loadtxt`](crate::loadtxt) read from:
///
/// * the path of a file: `&str`, `String`, `&Path` or `PathBuf`,
/// * bytes that are the contents of a file: `&[u8]`, `&Vec<u8>` or `b"..."`,
/// * an open `File`, or `&mut` of anything else that implements [`Read`].
///
/// ```
/// # use rustynumpy as np;
/// let text = "1 2\n3 4\n";
/// assert_eq!(np::loadtxt(text.as_bytes(), ())?, [[1.0, 2.0], [3.0, 4.0]]);
/// // Any reader would do.
/// let mut reader = std::io::Cursor::new(text);
/// assert_eq!(np::loadtxt(&mut reader, ())?, [[1.0, 2.0], [3.0, 4.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A string is a path, not text that is read. Text needs an `.as_bytes()`, as above.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "cannot read from `{Self}`",
    label = "expected a path, a `File`, bytes, or `&mut` of a reader",
    note = "a string is the path of a file; text needs `.as_bytes()`"
)]
pub trait Source {
    /// Opens the file if this is a path, and calls the function.
    #[doc(hidden)]
    fn read_with<R>(self, read: impl FnOnce(Input<'_>) -> engine::Result<R>) -> engine::Result<R>;
}

/// Where functions like [`np::save`](crate::save) and [`np::savetxt`](crate::savetxt) write to:
///
/// * the path of a file, which is replaced if it exists: `&str`, `String`, `&Path` or `PathBuf`,
/// * an open `File`, or `&mut` of anything else that implements [`Write`], like a `Vec<u8>`.
///
/// ```
/// # use rustynumpy as np;
/// let mut text = Vec::new();
/// np::savetxt(&mut text, [[1.0, 2.0], [3.0, 4.0]], "%g")?;
/// assert_eq!(text, b"1 2\n3 4\n");
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "cannot write to `{Self}`",
    label = "expected a path, a `File`, or `&mut` of a writer"
)]
pub trait Target {
    /// Creates the file if this is a path, and calls the function. The name of the file gets the
    /// extension unless it has it already.
    #[doc(hidden)]
    fn write_with(
        self,
        extension: &str,
        write: impl FnOnce(&mut dyn Write) -> engine::Result<()>,
    ) -> engine::Result<()>;
}

/// An open [`Source`].
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct Input<'a> {
    /// What the source is called in messages.
    pub(crate) name: String,
    kind: InputKind<'a>,
}

enum InputKind<'a> {
    File(&'a File),
    Bytes(&'a [u8]),
    Reader(&'a mut dyn Read),
    /// A reader that is known to have as many bytes.
    Part(Take<&'a mut dyn Read>),
}

impl<'a> Input<'a> {
    pub(crate) fn reader(reader: &'a mut dyn Read) -> Input<'a> {
        Input {
            name: "<reader>".to_owned(),
            kind: InputKind::Reader(reader),
        }
    }

    /// The next `len` bytes of a reader, which has them.
    pub(crate) fn of_len(reader: &'a mut dyn Read, len: u64) -> Input<'a> {
        Input {
            name: "<reader>".to_owned(),
            kind: InputKind::Part(reader.take(len)),
        }
    }

    /// How many bytes there are until the end, if that is known. There may be fewer: files can
    /// change.
    pub(crate) fn remaining(&self) -> Option<u64> {
        match &self.kind {
            InputKind::File(file) => {
                let mut file: &File = file;
                let metadata = file.metadata().ok()?;
                let position = file.stream_position().ok()?;
                // Files that are no files have the length 0.
                metadata
                    .is_file()
                    .then(|| metadata.len().saturating_sub(position))
            }
            InputKind::Bytes(bytes) => Some(bytes.len() as u64),
            InputKind::Reader(_) => None,
            InputKind::Part(reader) => Some(reader.limit()),
        }
    }

    /// Ignores bytes at the start.
    pub(crate) fn skip(&mut self, len: isize) -> engine::Result<()> {
        let len = u64::try_from(len)
            .map_err(|_| Error::new(ErrorKind::Os, "[Errno 22] Invalid argument"))?;
        std::io::copy(&mut self.by_ref().take(len), &mut std::io::sink()).map_err(io_error)?;
        Ok(())
    }

    /// Everything up to the end.
    pub(crate) fn read_all(&mut self) -> engine::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.read_to_end(&mut bytes).map_err(io_error)?;
        Ok(bytes)
    }

    /// Keeps the source. What cannot be read in any order is read into memory.
    pub(crate) fn into_archive(mut self) -> engine::Result<Archive> {
        match self.kind {
            InputKind::File(file) => file.try_clone().map(Archive::File).map_err(io_error),
            _ => self.read_all().map(Archive::Bytes),
        }
    }

    /// As many bytes as there are, but not more than `len`. A file that claims to be larger than
    /// it is does not make this allocate more memory than it needs.
    pub(crate) fn read_up_to(&mut self, len: usize) -> engine::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.take(len as u64)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        Ok(bytes)
    }

    /// Fills the buffer as far as there are bytes, and returns how many.
    pub(crate) fn read_full(&mut self, buffer: &mut [u8]) -> engine::Result<usize> {
        let mut len = 0;
        while len < buffer.len() {
            match self.read(&mut buffer[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(io_error(error)),
            }
        }
        Ok(len)
    }
}

impl Read for Input<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match &mut self.kind {
            InputKind::File(file) => file.read(buffer),
            InputKind::Bytes(bytes) => bytes.read(buffer),
            InputKind::Reader(reader) => reader.read(buffer),
            InputKind::Part(reader) => reader.read(buffer),
        }
    }
}

/// A source that can be read in any order.
#[derive(Debug)]
pub(crate) enum Archive {
    File(File),
    Bytes(Vec<u8>),
}

/// The error of an operation on a file or stream.
pub(crate) fn io_error(error: std::io::Error) -> Error {
    crate::Error::from(error).into()
}

/// The error of an operation on a file with this path, in the words of Python.
fn path_error(error: std::io::Error, path: &Path) -> Error {
    let Some(code) = error.raw_os_error() else {
        return io_error(error);
    };
    let text = error.to_string();
    let (code, text) = match error.kind() {
        // Python has the same words for these on every system.
        std::io::ErrorKind::NotFound => (2, "No such file or directory"),
        std::io::ErrorKind::PermissionDenied => (13, "Permission denied"),
        _ => {
            let suffix = format!(" (os error {code})");
            (code, text.strip_suffix(&suffix).unwrap_or(&text))
        }
    };
    let path = engine::format::pyrepr::repr_str(&path.to_string_lossy());
    Error::new(ErrorKind::Os, format!("[Errno {code}] {text}: {path}"))
}

impl Source for &Path {
    fn read_with<R>(self, read: impl FnOnce(Input<'_>) -> engine::Result<R>) -> engine::Result<R> {
        let file = File::open(self).map_err(|error| path_error(error, self))?;
        read(Input {
            name: self.to_string_lossy().into_owned(),
            kind: InputKind::File(&file),
        })
    }
}

impl Target for &Path {
    fn write_with(
        self,
        extension: &str,
        write: impl FnOnce(&mut dyn Write) -> engine::Result<()>,
    ) -> engine::Result<()> {
        let mut path = self.as_os_str().to_owned();
        if !path.as_encoded_bytes().ends_with(extension.as_bytes()) {
            path.push(extension);
        }
        let path = Path::new(&path);
        let file = File::create(path).map_err(|error| path_error(error, path))?;
        file.write_with(extension, write)
    }
}

impl Source for &File {
    fn read_with<R>(self, read: impl FnOnce(Input<'_>) -> engine::Result<R>) -> engine::Result<R> {
        read(Input {
            name: "<file>".to_owned(),
            kind: InputKind::File(self),
        })
    }
}

impl Target for &File {
    fn write_with(
        mut self,
        extension: &str,
        write: impl FnOnce(&mut dyn Write) -> engine::Result<()>,
    ) -> engine::Result<()> {
        (&mut self).write_with(extension, write)
    }
}

impl Source for &[u8] {
    fn read_with<R>(self, read: impl FnOnce(Input<'_>) -> engine::Result<R>) -> engine::Result<R> {
        read(Input {
            name: "<bytes>".to_owned(),
            kind: InputKind::Bytes(self),
        })
    }
}

impl<S: Read + ?Sized> Source for &mut S {
    fn read_with<R>(
        mut self,
        read: impl FnOnce(Input<'_>) -> engine::Result<R>,
    ) -> engine::Result<R> {
        read(Input::reader(&mut self))
    }
}

impl<W: Write + ?Sized> Target for &mut W {
    fn write_with(
        self,
        _: &str,
        write: impl FnOnce(&mut dyn Write) -> engine::Result<()>,
    ) -> engine::Result<()> {
        let mut buffered = BufWriter::new(self);
        write(&mut buffered)?;
        buffered.flush().map_err(io_error)
    }
}

/// Types that are used like one of those above.
macro_rules! sources {
    ($([$($n:ident)?] $t:ty: $x:ident => $source:expr;)*) => {$(
        impl$(<const $n: usize>)? Source for $t {
            fn read_with<R>(
                self,
                read: impl FnOnce(Input<'_>) -> engine::Result<R>,
            ) -> engine::Result<R> {
                let $x = self;
                $source.read_with(read)
            }
        }
    )*};
}

sources! {
    [] &str: path => Path::new(path);
    [] &String: path => Path::new(path);
    [] String: path => Path::new(&path);
    [] &PathBuf: path => path.as_path();
    [] PathBuf: path => path.as_path();
    [] File: file => (&file);
    [] &Vec<u8>: bytes => bytes.as_slice();
    [] Vec<u8>: bytes => bytes.as_slice();
    [N] &[u8; N]: bytes => bytes.as_slice();
}

macro_rules! targets {
    ($($t:ty: $x:ident => $target:expr;)*) => {$(
        impl Target for $t {
            fn write_with(
                self,
                extension: &str,
                write: impl FnOnce(&mut dyn Write) -> engine::Result<()>,
            ) -> engine::Result<()> {
                let $x = self;
                $target.write_with(extension, write)
            }
        }
    )*};
}

targets! {
    &str: path => Path::new(path);
    &String: path => Path::new(path);
    String: path => Path::new(&path);
    &PathBuf: path => path.as_path();
    PathBuf: path => path.as_path();
    File: file => (&file);
}
