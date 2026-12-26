//! Results that are several arrays.

use crate::Array;
use crate::args::{Index, IntoIndex, Item};
use crate::error::Result;
use rustynumpy_core as engine;
use std::fmt;
use std::ops::{Deref, DerefMut};

/// What Python says if the number of values is wrong.
pub(crate) fn unpack_error(len: usize, expected: usize) -> engine::Error {
    engine::Error::value(match len > expected {
        true => format!("too many values to unpack (expected {expected}, got {len})"),
        false => format!("not enough values to unpack (expected {expected}, got {len})"),
    })
}

/// Several arrays, where NumPy returns a tuple whose length is only known at run time. This is
/// what [`np::nonzero`](crate::nonzero) returns: an array for each axis.
///
/// It can be used like a slice, and [`unpack`](Self::unpack) does what `x, y = ...` does in
/// Python:
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[0, 1], [2, 0]]);
/// let [rows, columns] = np::nonzero(&a)?.unpack()?;
/// assert_eq!((rows, columns), (np::array([0, 1]), np::array([1, 0])));
/// # Ok::<(), np::Error>(())
/// ```
///
/// As an index, it selects what a tuple of these arrays selects:
///
/// ```
/// # use rustynumpy as np;
/// # let a = np::array([[0, 1], [2, 0]]);
/// assert_eq!(a.get(np::nonzero(&a)?)?, [1, 2]);
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Default)]
pub struct Arrays(pub(crate) Vec<Array>);

impl Arrays {
    /// The arrays, whose number has to be `N`.
    ///
    /// # Errors
    /// If there are more or fewer.
    #[track_caller]
    pub fn unpack<const N: usize>(self) -> Result<[Array; N]> {
        match self.0.try_into() {
            Ok(arrays) => Ok(arrays),
            Err(arrays) => {
                let arrays: Vec<Array> = arrays;
                Err(unpack_error(arrays.len(), N))?
            }
        }
    }

    /// The arrays as a `Vec`.
    pub fn into_vec(self) -> Vec<Array> {
        self.0
    }
}

impl Deref for Arrays {
    type Target = [Array];

    fn deref(&self) -> &[Array] {
        &self.0
    }
}

impl DerefMut for Arrays {
    fn deref_mut(&mut self) -> &mut [Array] {
        &mut self.0
    }
}

impl From<Vec<Array>> for Arrays {
    fn from(arrays: Vec<Array>) -> Arrays {
        Arrays(arrays)
    }
}

impl IntoIterator for Arrays {
    type Item = Array;
    type IntoIter = std::vec::IntoIter<Array>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a Arrays {
    type Item = &'a Array;
    type IntoIter = std::slice::Iter<'a, Array>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIndex<'a> for Arrays {
    fn into_index(self) -> Index<'a> {
        Index(
            self.0
                .into_iter()
                .map(|array| Item::Array(array.into()))
                .collect(),
        )
    }
}

impl<'a> IntoIndex<'a> for &Arrays {
    fn into_index(self) -> Index<'a> {
        self.clone().into_index()
    }
}

/// The tuple as Python prints it: `(array([0, 1]), array([1, 0]))`.
impl fmt::Debug for Arrays {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(")?;
        for (i, array) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt::Debug::fmt(array, f)?;
        }
        f.write_str(if self.0.len() == 1 { ",)" } else { ")" })
    }
}

/// The same as `{:?}`, as in Python.
impl fmt::Display for Arrays {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
