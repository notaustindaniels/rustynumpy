//! Results that are several arrays.

use crate::args::{Index, IntoIndex, Item};
use crate::error::Result;
use crate::{Array, ArrayView};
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
/// what [`np::nonzero`](crate::nonzero) returns: an array for each axis. If they may share memory
/// with the argument of the function, the type is `Arrays<ArrayView<'_>>`.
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
#[derive(Clone)]
pub struct Arrays<A = Array>(pub(crate) Vec<A>);

impl<A> Arrays<A> {
    /// The arrays, whose number has to be `N`.
    ///
    /// # Errors
    /// If there are more or fewer.
    #[track_caller]
    pub fn unpack<const N: usize>(self) -> Result<[A; N]> {
        match self.0.try_into() {
            Ok(arrays) => Ok(arrays),
            Err(arrays) => {
                let arrays: Vec<A> = arrays;
                Err(unpack_error(arrays.len(), N))?
            }
        }
    }

    /// The arrays as a `Vec`.
    pub fn into_vec(self) -> Vec<A> {
        self.0
    }
}

impl<A> Default for Arrays<A> {
    fn default() -> Self {
        Arrays(Vec::new())
    }
}

impl<A> Deref for Arrays<A> {
    type Target = [A];

    fn deref(&self) -> &[A] {
        &self.0
    }
}

impl<A> DerefMut for Arrays<A> {
    fn deref_mut(&mut self) -> &mut [A] {
        &mut self.0
    }
}

impl<A> From<Vec<A>> for Arrays<A> {
    fn from(arrays: Vec<A>) -> Self {
        Arrays(arrays)
    }
}

impl<A> IntoIterator for Arrays<A> {
    type Item = A;
    type IntoIter = std::vec::IntoIter<A>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, A> IntoIterator for &'a Arrays<A> {
    type Item = &'a A;
    type IntoIter = std::slice::Iter<'a, A>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, A: Into<ArrayView<'a>>> IntoIndex<'a> for Arrays<A> {
    fn into_index(self) -> Index<'a> {
        let arrays = self.0.into_iter();
        Index(arrays.map(|array| Item::Array(array.into())).collect())
    }
}

impl<'a, A: Clone + Into<ArrayView<'a>>> IntoIndex<'a> for &Arrays<A> {
    fn into_index(self) -> Index<'a> {
        self.clone().into_index()
    }
}

/// The tuple as Python prints it: `(array([0, 1]), array([1, 0]))`.
impl<A: fmt::Debug> fmt::Debug for Arrays<A> {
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
impl<A: fmt::Debug> fmt::Display for Arrays<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
