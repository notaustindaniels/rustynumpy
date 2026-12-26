//! `a[index]` and `a[index] = value`.

use super::{Array, ArrayView};
use crate::args::{IntoIndex, Trusted};
use crate::error::Result;
use crate::{Scalar, calls};
use rustynumpy_core as engine;
use std::convert::Infallible;

/// # Elements and parts
impl<'a> ArrayView<'a> {
    /// `a[index]`
    ///
    /// What is selected with integers and ranges shares the memory of this array, unless it is
    /// only a small part of it. What lists and masks select is copied, as in NumPy.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::s;
    ///
    /// let a = np::arange(12)?.reshape((3, 4))?;
    /// assert_eq!(a.get(1)?, [4, 5, 6, 7]);
    /// assert_eq!(a.get((1, 2))?, 6);
    /// assert_eq!(a.get((.., -1))?, [3, 7, 11]);
    /// assert_eq!(a.get((1.., 2..))?, [[6, 7], [10, 11]]);
    /// assert_eq!(a.get(([0, 2], [1, 1]))?, [1, 9]);
    /// assert_eq!(a.get(a.greater(9))?, [10, 11]);
    /// // Negative bounds and steps, in the notation of Python.
    /// assert_eq!(a.get(s![::-1, 1:-1])?, [[9, 10], [5, 6], [1, 2]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// A single element is an array without dimensions. Use [`at`](Self::at) to get a Rust
    /// value.
    ///
    /// # Errors
    /// An `IndexError` if the index does not fit the array.
    #[track_caller]
    pub fn get<'i>(&self, index: impl IntoIndex<'i>) -> Result<ArrayView<'a>> {
        Ok(calls::get(self, &index.into_index())?.without_ties()?)
    }

    /// One element as a Rust value: the same as `a.get(index)?.item::<T>()?`, but faster.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[1.5, 2.5], [3.5, 4.5]]);
    /// let x: f64 = a.at((0, -1))?;
    /// assert_eq!(x, 2.5);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// For loops over many elements, [`typed`](Self::typed) is still much faster.
    ///
    /// # Errors
    /// An `IndexError` if the index does not fit the array, and those of [`item`](Self::item).
    #[track_caller]
    #[inline]
    pub fn at<'i, T: Scalar>(&self, index: impl IntoIndex<'i>) -> Result<T> {
        if let Some(offset) = index.offset(&self.raw.shape, &self.raw.strides, Trusted) {
            // SAFETY: that of an element.
            return Ok(unsafe { T::read_at(self, offset) }?);
        }
        self.get(index)?.item()
    }

    /// `a[name]`: a field of a structured array. It shares the memory of this array.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut points = np::zeros(2, [("x", "f8"), ("y", "f8")])?;
    /// points.field_mut("y")?.assign([3, 4])?;
    /// assert_eq!(points.field("y")?, [3.0, 4.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such field.
    #[track_caller]
    pub fn field(&self, name: &str) -> Result<ArrayView<'a>> {
        let raw = engine::index::field(&self.raw, name)?;
        // SAFETY: a part of each element.
        Ok(unsafe { self.with_raw(raw) })
    }

    /// `a[[name, ...]]`: several fields of a structured array. The result shares the memory of
    /// this array, and has gaps where the other fields are.
    ///
    /// # Errors
    /// If there is no field with one of the names.
    #[track_caller]
    pub fn fields<S: AsRef<str>>(&self, names: impl AsRef<[S]>) -> Result<ArrayView<'a>> {
        let raw = engine::index::fields(&self.raw, names.as_ref())?;
        // SAFETY: the same elements, of which fewer fields are named.
        Ok(unsafe { self.with_raw(raw) })
    }
}

/// Only there to explain what to write instead of `a[0]`: there is no array in `a` that a
/// reference could point to.
#[doc(hidden)]
#[diagnostic::on_unimplemented(
    message = "arrays cannot be indexed with `[]`",
    label = "use `.get(index)?` for a view, `.at::<f64>(index)?` for a number, `.set(index, value)?` to assign"
)]
pub trait Brackets {}

impl<I: Brackets> std::ops::Index<I> for ArrayView<'_> {
    type Output = Infallible;

    fn index(&self, _: I) -> &Infallible {
        unreachable!("nothing implements this trait")
    }
}

impl<I: Brackets> std::ops::Index<I> for Array {
    type Output = Infallible;

    fn index(&self, _: I) -> &Infallible {
        unreachable!("nothing implements this trait")
    }
}

impl<I: Brackets> std::ops::IndexMut<I> for Array {
    fn index_mut(&mut self, _: I) -> &mut Infallible {
        unreachable!("nothing implements this trait")
    }
}
