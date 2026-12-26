//! Temporary files and directories that remove themselves: `tempdir` and `temppath`.

use std::fs;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io;
use std::ops::Deref;
use std::path::{Path, PathBuf};

use rustynumpy_core::{Error, ErrorKind, Result, bail};

use super::text::quoted;

/// Keyword arguments of [`tempdir_with`] and [`temppath_with`].
#[derive(Clone, Debug, Default)]
pub struct TempOpts {
    /// End of the name.
    pub suffix: String,
    /// Start of the name; `tmp` by default.
    pub prefix: Option<String>,
    /// Where to create it; by default in the directory for temporary files of the system.
    pub dir: Option<PathBuf>,
    #[doc(hidden)]
    pub __more: (),
}

/// A directory that is removed with everything in it when this value is dropped.
#[derive(Debug)]
pub struct TempDir {
    path: PathBuf,
    is_open: bool,
}

/// A file that is removed when this value is dropped.
#[derive(Debug)]
pub struct TempPath {
    path: PathBuf,
    is_open: bool,
}

/// A new directory that disappears at the end of its scope: `with np.testing.tempdir() as path`.
///
/// ```
/// use rustynumpy_lib::testing::tempdir;
///
/// let dir = tempdir()?;
/// std::fs::write(dir.join("a.txt"), "1 2 3").unwrap();
/// let path = dir.to_path_buf();
/// drop(dir);
/// assert!(!path.exists());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn tempdir() -> Result<TempDir> {
    tempdir_with(&TempOpts::default())
}

/// [`tempdir`] with a name of this form in this directory. Only the user can read it.
pub fn tempdir_with(opts: &TempOpts) -> Result<TempDir> {
    let create = |path: &Path| {
        #[allow(unused_mut)]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(path)
    };
    Ok(TempDir { path: create_new(opts, create)?, is_open: true })
}

/// A new empty file that disappears at the end of its scope:
/// `with np.testing.temppath() as path`.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::testing::{TempOpts, temppath_with};
///
/// let path = temppath_with(&TempOpts { suffix: ".npy".into(), ..Default::default() })?;
/// rustynumpy_core::io::npy::save(&*path, &NdArray::from_vec(vec![1, 2, 3]))?;
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn temppath() -> Result<TempPath> {
    temppath_with(&TempOpts::default())
}

/// [`temppath`] with a name of this form in this directory. Only the user can read it.
pub fn temppath_with(opts: &TempOpts) -> Result<TempPath> {
    let create = |path: &Path| {
        let mut options = fs::OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(path).map(drop)
    };
    Ok(TempPath { path: create_new(opts, create)?, is_open: true })
}

/// Calls `create` with random names until one is new.
fn create_new(opts: &TempOpts, create: impl Fn(&Path) -> io::Result<()>) -> Result<PathBuf> {
    let TempOpts { suffix, prefix, dir, __more: () } = opts;
    let dir = dir.clone().unwrap_or_else(std::env::temp_dir);
    let dir = std::path::absolute(&dir).map_err(|e| os_error(&e, &dir))?;
    let prefix = prefix.as_deref().unwrap_or("tmp");
    for _ in 0..10_000 {
        let path = dir.join(format!("{prefix}{}{suffix}", random_name()));
        match create(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(os_error(&e, &path)),
        }
    }
    bail!(Os, "[Errno 17] No usable temporary file name found")
}

/// Eight characters, as in the names of Python's `tempfile`.
fn random_name() -> String {
    const CHARACTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    // Every state has other random keys.
    let mut bits = RandomState::new().build_hasher().finish();
    let mut name = String::new();
    for _ in 0..8 {
        name.push(CHARACTERS[(bits % CHARACTERS.len() as u64) as usize].into());
        bits /= CHARACTERS.len() as u64;
    }
    name
}

/// An error of the operating system with Python's text.
fn os_error(e: &io::Error, path: &Path) -> Error {
    let kind = match e.kind() {
        io::ErrorKind::NotFound => ErrorKind::FileNotFound,
        _ => ErrorKind::Os,
    };
    let mut text = e.to_string();
    if let Some(code) = e.raw_os_error() {
        let suffix = format!(" (os error {code})");
        text = format!("[Errno {code}] {}", text.strip_suffix(&suffix).unwrap_or(&text));
    }
    Error::new(kind, format!("{text}: {}", quoted(&path.to_string_lossy())))
}

macro_rules! temporary {
    ($($name:ident, $remove:path;)*) => {$(
        impl $name {
            pub fn path(&self) -> &Path {
                &self.path
            }

            /// Remove it now. In contrast to dropping the value this reports errors, for
            /// example if it does not exist any more, as the end of Python's `with` does.
            pub fn close(mut self) -> Result<()> {
                self.is_open = false;
                $remove(&self.path).map_err(|e| os_error(&e, &self.path))
            }
        }
        impl Drop for $name {
            fn drop(&mut self) {
                if self.is_open {
                    // Nobody could handle an error here.
                    let _ = $remove(&self.path);
                }
            }
        }
        impl Deref for $name {
            type Target = Path;
            fn deref(&self) -> &Path {
                &self.path
            }
        }
        impl AsRef<Path> for $name {
            fn as_ref(&self) -> &Path {
                &self.path
            }
        }
    )*};
}
temporary! {
    TempDir, fs::remove_dir_all;
    TempPath, fs::remove_file;
}
