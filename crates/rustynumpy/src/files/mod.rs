//! Reading and writing files (`numpy/lib/_npyio_impl.py`).

mod binary;
mod encoding;
#[cfg(feature = "regex")]
mod fromregex;
mod genfromtxt;
mod loadtxt;
mod names;
mod npz;
mod savetxt;
mod zip;

pub use binary::*;
#[cfg(feature = "regex")]
pub use fromregex::*;
pub use genfromtxt::*;
pub use loadtxt::*;
pub use names::NameCase;
pub use npz::*;
pub use savetxt::*;

use crate::error::Result;
use crate::lib::format;
use crate::{Array, DType, Source, Target, Value, calls};
use rustynumpy_core::{Error, ErrorKind};

/// `np.save(file, arr)`: writes an array to a file with the format `.npy`.
///
/// ```no_run
/// # use rustynumpy as np;
/// let weights = np::ones((3, 4), np::float32)?;
/// np::save("weights.npy", &weights)?;
/// assert_eq!(np::load("weights.npy")?, weights);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A path gets the extension `.npy` unless it has it already. Several arrays can be written to
/// one file, or to anything else that is a [`Target`]:
///
/// ```
/// # use rustynumpy as np;
/// let mut file = Vec::new();
/// np::save(&mut file, [1, 2, 3])?;
/// np::save(&mut file, 0.5)?;
///
/// let mut reader = &file[..];
/// assert_eq!(np::load(&mut reader)?, [1, 2, 3]);
/// assert_eq!(np::load(&mut reader)?, 0.5);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the file cannot be written, or these are strings of any length. NumPy stores these as
/// objects of Python; `a.astype("U")?` can be saved.
#[track_caller]
pub fn save(file: impl Target, arr: impl Value) -> Result<()> {
    let arr = arr.value().into_view();
    Ok(file.write_with(".npy", |out| format::write_to(out, &arr, None))?)
}

/// `np.load(file)`: reads an array from a file with the format `.npy`, see [`np::save`](save).
///
/// Files with the extension `.npz` have several arrays: [`NpzFile`] opens them.
///
/// Files with objects of Python cannot be read, since they may contain any program. They are the
/// only ones that NumPy does not load by default, either. A damaged file is an error, too, and so
/// is one with more than 10000 characters in its header, for which there is
/// [`np::lib::format::read_array`](format::read_array).
///
/// # Errors
/// If the file cannot be read, is not complete, or has another format.
#[track_caller]
pub fn load(file: impl Source) -> Result<Array> {
    Ok(file.read_with(|mut input| {
        let start = input.read_up_to(format::MAGIC_LEN)?;
        if start.is_empty() {
            return Err(Error::new(ErrorKind::Eof, "No data left in file"));
        }
        if zip::is_archive(&start) {
            return Err(Error::value(
                "this is a .npz file, which contains several arrays: use \
                 np::NpzFile::open(file)?.get(name)? to load one of them",
            ));
        }
        if !start.starts_with(format::MAGIC_PREFIX) {
            return Err(Error::value(
                "This file contains pickled (object) data. If you trust the file you can load it \
                 unsafely using the `allow_pickle=` keyword argument or `pickle.load()`.",
            ));
        }
        let version = format::version_of(&start)?;
        format::read_after_magic(&mut input, version, format::MAX_HEADER_SIZE)
    })?)
}

/// An array of byte strings, which consist of characters from Latin-1.
fn bytes_of<S: AsRef<str>>(texts: &[S]) -> rustynumpy_core::Result<Array> {
    let texts: Vec<Vec<u8>> = texts
        .iter()
        .map(|text| format::encode_latin1(text.as_ref()))
        .collect::<Result<_, _>>()?;
    let longest = texts.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut array = Array::zeroed(&[texts.len() as isize], &DType::bytes(longest))?;
    let mut elements = array.elements_mut()?;
    let bytes = calls::as_bytes_mut(&mut elements).expect("a new array of bytes");
    for (item, text) in bytes.chunks_exact_mut(longest).zip(&texts) {
        item[..text.len()].copy_from_slice(text);
    }
    drop(elements);
    Ok(array)
}
