//! Replacing single characters.

use crate::error::Result;
use crate::text::{characters, from_characters};
use crate::{Array, ArrayLike, ArrayView, Kind};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use std::collections::HashMap;

/// Which characters [`translate`] replaces by which others. [`maketrans`] makes one.
#[derive(Clone, Debug, Default)]
pub struct Table {
    /// The new character, or `None` if the old one disappears.
    map: HashMap<u32, Option<u32>>,
}

impl Table {
    /// Removes these characters, too. This is the third argument of `str.maketrans`, and
    /// `deletechars=` of `np.strings.translate`.
    #[doc(alias = "deletechars")]
    pub fn delete(mut self, chars: &str) -> Table {
        self.map.extend(chars.chars().map(|old| (old.into(), None)));
        self
    }
}

/// `str.maketrans(x, y)`: a table for [`translate`], which replaces the first character of `x` by the
/// first one of `y`, and so on.
///
/// # Errors
/// If the strings do not have the same length.
#[track_caller]
pub fn maketrans(x: &str, y: &str) -> Result<Table> {
    if x.chars().count() != y.chars().count() {
        let message = "the first two maketrans arguments must have equal length";
        return Err(Error::value(message).into());
    }
    let pairs = x.chars().zip(y.chars());
    let map = pairs
        .map(|(old, new)| (old.into(), Some(new.into())))
        .collect();
    Ok(Table { map })
}

/// `np.strings.translate(a, table)`: replaces single characters by others, or removes them.
///
/// ```
/// # use rustynumpy as np;
/// use np::strings::{maketrans, translate};
/// let rna = translate(["GATTACA", "CTAG"], &maketrans("GCTA", "CGAU")?)?;
/// assert_eq!(rna, ["CUAAUGU", "GAUC"]);
///
/// let numbers = translate(["1.234,5", "7,25"], &maketrans(",", ".")?.delete("."))?;
/// assert_eq!(numbers.astype(np::float64)?, [1234.5, 7.25]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// What NumPy takes as `deletechars` for byte strings is a part of the table here.
///
/// # Errors
/// If these are no strings, or if the table has something for byte strings that is no byte.
#[track_caller]
pub fn translate(a: impl ArrayLike, table: &Table) -> Result<Array> {
    Ok(translated(&a.asarray(), table)?)
}

fn translated(a: &ArrayView<'_>, table: &Table) -> engine::Result<Array> {
    let mut texts = characters(a)?;
    for text in &mut texts {
        let new = |code: &u32| table.map.get(code).copied().unwrap_or(Some(*code));
        *text = text.iter().filter_map(new).collect();
    }
    let (kind, itemsize) = (a.dtype().kind(), a.itemsize());
    let length = if kind == Kind::Bytes {
        itemsize
    } else {
        itemsize / 4
    };
    from_characters(&texts, kind, Some(length), &a.raw().shape)
}
