//! Files with several arrays: `.npz`.

use super::zip;
use crate::args::Operand;
use crate::error::Result;
use crate::lib::format;
use crate::{Array, Source, Target, Value};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::{Error, ErrorKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// Arrays with names, for [`np::savez`](savez): a tuple of up to 12 pairs like
/// `(("weights", &weights), ("epoch", 7))`, a list of pairs, or a map.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of arrays with names",
    label = "expected pairs like `((\"x\", &x), (\"y\", &y))`",
    note = "arrays without a name, which are `arr_0`, `arr_1`, ... in NumPy, need one here"
)]
pub trait NamedArrays {
    #[doc(hidden)]
    fn arrays(&self) -> Vec<(&str, Operand<'_>)>;
}

/// `(name, array)`
#[doc(hidden)]
pub trait NamedArray {
    fn array(&self) -> (&str, Operand<'_>);
}

impl<N: AsRef<str>, A: Value> NamedArray for (N, A) {
    fn array(&self) -> (&str, Operand<'_>) {
        (self.0.as_ref(), self.1.value())
    }
}

impl<A: Value> NamedArrays for (&str, A) {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        vec![self.array()]
    }
}

impl<L: NamedArrays + ?Sized> NamedArrays for &L {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        (**self).arrays()
    }
}

impl<A: NamedArray> NamedArrays for [A] {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        self.iter().map(A::array).collect()
    }
}

impl<A: NamedArray> NamedArrays for Vec<A> {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        self[..].arrays()
    }
}

impl<A: NamedArray, const N: usize> NamedArrays for [A; N] {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        self[..].arrays()
    }
}

impl<N: AsRef<str>, A: Value> NamedArrays for BTreeMap<N, A> {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        self.iter()
            .map(|(name, array)| (name.as_ref(), array.value()))
            .collect()
    }
}

impl<N: AsRef<str>, A: Value, S> NamedArrays for HashMap<N, A, S> {
    fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
        self.iter()
            .map(|(name, array)| (name.as_ref(), array.value()))
            .collect()
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: NamedArray),*> NamedArrays for ($($T,)*) {
            fn arrays(&self) -> Vec<(&str, Operand<'_>)> {
                vec![$(self.$i.array()),*]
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

/// `np.savez(file, **kwds)`: writes several arrays to one file, each with a name.
///
/// ```no_run
/// # use rustynumpy as np;
/// let (weights, bias) = (np::ones((3, 4), np::float32)?, np::zeros(4, ())?);
/// np::savez("model.npz", (("weights", &weights), ("bias", &bias), ("epoch", 7)))?;
///
/// let model = np::NpzFile::open("model.npz")?;
/// assert_eq!(model.files(), ["weights", "bias", "epoch"]);
/// assert_eq!(model.get("weights")?, weights);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A path gets the extension `.npz` unless it has it already.
///
/// The names can also be computed:
///
/// ```
/// # use rustynumpy as np;
/// let layers = [np::ones(2, ())?, np::zeros(3, ())?];
/// let named: Vec<_> = layers.iter().enumerate().map(|(i, a)| (format!("layer{i}"), a)).collect();
/// let mut file = Vec::new();
/// np::savez(&mut file, &named)?;
/// assert_eq!(np::NpzFile::open(&file)?.get("layer1")?, [0.0; 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Every array needs a name. The file is a zip archive like those that NumPy writes, except that
/// it does not contain the time: the same arrays always give the same file.
///
/// # Errors
/// If a name occurs twice, and those of [`np::save`](crate::save).
#[track_caller]
pub fn savez(file: impl Target, kwds: impl NamedArrays) -> Result<()> {
    Ok(write(file, kwds.arrays(), false)?)
}

/// `np.savez_compressed(file, **kwds)`: like [`np::savez`](savez), but the file is compressed.
///
/// ```
/// # use rustynumpy as np;
/// let (mut plain, mut compressed) = (Vec::new(), Vec::new());
/// let mask = np::zeros(100_000, np::bool_)?;
/// np::savez(&mut plain, ("mask", &mask))?;
/// np::savez_compressed(&mut compressed, ("mask", &mask))?;
/// assert!(compressed.len() < plain.len() / 100);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::savez`](savez).
#[track_caller]
pub fn savez_compressed(file: impl Target, kwds: impl NamedArrays) -> Result<()> {
    Ok(write(file, kwds.arrays(), true)?)
}

fn write(
    file: impl Target,
    arrays: Vec<(&str, Operand<'_>)>,
    compress: bool,
) -> rustynumpy_core::Result<()> {
    let mut names = HashSet::new();
    if let Some((name, _)) = arrays.iter().find(|(name, _)| !names.insert(*name)) {
        return Err(Error::value(format!(
            "the name {} is given twice",
            repr_str(name)
        )));
    }
    file.write_with(".npz", |out| {
        let mut archive = zip::Writer::new(out, compress);
        for (name, array) in arrays {
            let array = array.into_view();
            archive.add(format!("{name}.npy"), |out| {
                format::write_to(out, &array, None)
            })?;
        }
        archive.finish()
    })
}

/// An open `.npz` file: several arrays with names, see [`np::savez`](savez).
///
/// An array is read, and its checksum compared, each time [`get`](Self::get) asks for it.
pub struct NpzFile {
    name: String,
    archive: zip::Reader,
}

impl NpzFile {
    /// `np.load(file)`: opens a file with the format `.npz`.
    ///
    /// What is not a file, but a reader, is read into memory.
    ///
    /// # Errors
    /// If the file cannot be read, or is no `.npz` file.
    #[track_caller]
    pub fn open(file: impl Source) -> Result<NpzFile> {
        Ok(file.read_with(|input| {
            let name = input.name.clone();
            let archive = zip::Reader::new(input.into_archive()?)?;
            Ok(NpzFile { name, archive })
        })?)
    }

    /// `f.files`: the names of the arrays, in the order in which they were written.
    pub fn files(&self) -> Vec<&str> {
        let names = self.archive.names();
        names
            .map(|name| name.strip_suffix(".npy").unwrap_or(name))
            .collect()
    }

    /// `name in f`
    pub fn contains(&self, name: &str) -> bool {
        let mut names = self.archive.names();
        names.any(|file| file == name || file.strip_suffix(".npy") == Some(name))
    }

    /// `f[name]`: reads one of the arrays.
    ///
    /// # Errors
    /// A `KeyError` if there is no array with this name, and an error if the file is damaged.
    #[track_caller]
    pub fn get(&self, name: &str) -> Result<Array> {
        let read = |mut input: crate::args::Input<'_>| {
            format::read_from(&mut input, format::MAX_HEADER_SIZE)
        };
        let with_extension = format!("{name}.npy");
        for file in [name, &with_extension] {
            if let Some(array) = self.archive.open(file, read)? {
                return Ok(array);
            }
        }
        Err(Error::new(
            ErrorKind::Key,
            repr_str(&format!("{name} is not a file in the archive")),
        ))?
    }
}

/// `repr(f)`
impl fmt::Debug for NpzFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MAX_NAMES: usize = 5;
        let files = self.files();
        let names = files[..files.len().min(MAX_NAMES)].join(", ");
        let dots = if files.len() > MAX_NAMES { "..." } else { "" };
        write!(
            f,
            "NpzFile {} with keys: {names}{dots}",
            repr_str(&self.name)
        )
    }
}
