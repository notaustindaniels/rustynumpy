//! Elements as Rust values.

use super::typed::TypedIter;
use super::{Array, ArrayView};
use crate::args::ListItem;
use crate::element::room_for;
use crate::element::sealed::Convert;
use crate::error::Result;
use crate::{Element, Scalar, calls};
use rustynumpy_core as engine;
use std::fmt;
use std::ops::Range;

/// # Conversions to Rust values
impl<'a> ArrayView<'a> {
    /// `a.item()`: the only element of an array.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1.5, 2.5]);
    /// let total: f64 = a.sum(())?.item()?;
    /// let largest = a.argmax(())?.item::<usize>()?;
    /// assert_eq!((total, largest), (4.0, 1));
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The type may be another one than that of the dtype, as long as nothing can get lost.
    /// This is what `np.can_cast` says. Integers can also be converted to smaller types, if the
    /// number fits. The type `String` is the text of any element.
    ///
    /// # Errors
    /// A `ValueError` if there is not exactly one element, a `TypeError` if information could
    /// get lost (use [`astype`](Self::astype) if that is what you want), and an `OverflowError`
    /// if an integer does not fit.
    #[track_caller]
    #[inline]
    pub fn item<T: Scalar>(&self) -> Result<T> {
        Ok(self.only_item()?)
    }

    #[inline]
    pub(crate) fn only_item<T: Scalar>(&self) -> engine::Result<T> {
        if self.size() != 1 {
            return Err(engine::Error::value(
                "can only convert an array of size 1 to a Python scalar",
            ));
        }
        // SAFETY: that of the only element.
        unsafe { T::read_at(self, 0) }
    }

    /// `bool(a)`: whether the only element is true, for `if a.any(())?.truth()?`.
    ///
    /// # Errors
    /// If there is not exactly one element.
    #[track_caller]
    pub fn truth(&self) -> Result<bool> {
        match self.size() {
            1 => Ok(calls::count_nonzero(self)? > 0),
            0 => Err(engine::Error::value(
                "The truth value of an empty array is ambiguous. Use `array.size() > 0` to check \
                 that an array is not empty.",
            ))?,
            _ => Err(engine::Error::value(
                "The truth value of an array with more than one element is ambiguous. Use \
                 a.any(()) or a.all(())",
            ))?,
        }
    }

    /// The parts along the first axis, if their number is known: `x, y, z = a` in Python.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let [x, y, z]: [f64; 3] = np::array([1, 2, 3]).unpack()?;
    /// assert_eq!(x + y + z, 6.0);
    /// let [first, second]: [np::ArrayView<'_>; 2] = np::array([[1, 2], [3, 4]]).unpack()?;
    /// assert_eq!(first + second, [4, 6]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there are more or fewer parts, or those of [`item`](Self::item).
    #[track_caller]
    pub fn unpack<T: Unpack<'a>, const N: usize>(&self) -> Result<[T; N]> {
        let parts = self.rows()?;
        if parts.len() != N {
            return Err(crate::arrays::unpack_error(parts.len(), N))?;
        }
        let parts: engine::Result<Vec<T>> = parts.map(T::from_part).collect();
        match parts?.try_into() {
            Ok(parts) => Ok(parts),
            Err(_) => unreachable!("counted before"),
        }
    }

    /// All elements in C order. They are converted like by [`item`](Self::item).
    #[track_caller]
    pub fn to_vec<T: Scalar>(&self) -> Result<Vec<T>> {
        Ok(T::read_all(self)?)
    }

    /// The elements in C order. They are converted like by [`item`](Self::item).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[1, 2], [3, 4]]);
    /// for x in a.iter::<i64>()? {
    ///     println!("{x}");
    /// }
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// To go over the rows, use the array itself: `for row in &a`.
    #[track_caller]
    pub fn iter<T: Scalar>(&self) -> Result<Iter<'_, T>> {
        Ok(Iter(T::iterate(self)?))
    }

    /// Makes a new array out of what a function returns for each element.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1.0, 4.0]);
    /// assert_eq!(a.map(|x: f64| x > 2.0)?, [false, true]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// Use the functions of this crate where possible: they are much faster.
    #[track_caller]
    pub fn map<T: Scalar, U: Element>(&self, f: impl FnMut(T) -> U) -> Result<Array> {
        // If `f` panics, the vector is dropped as it is.
        let mut values = room_for(&self.raw)?;
        values.extend(T::iterate(self)?.map(f));
        Ok(Array::of_vec(values)
            .reshaped(&self.raw.shape)?
            .into_owned())
    }

    /// The parts along the first axis, for example the rows of a matrix. `for row in &a` does
    /// the same, and `for mut row in &mut a` to change them.
    ///
    /// # Errors
    /// If the array has no dimensions.
    #[track_caller]
    pub fn rows(&self) -> Result<IntoIter<'a>> {
        match self.raw.shape.first() {
            Some(&len) => Ok(IntoIter {
                array: self.clone(),
                rest: 0..len,
            }),
            None => Err(engine::Error::type_("iteration over a 0-d array"))?,
        }
    }
}

/// The elements of an array as Rust values. From [`ArrayView::iter`].
pub struct Iter<'a, T: Scalar>(<T as Convert>::Iter<'a>);

impl<T: Scalar> Iterator for Iter<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        self.0.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }

    #[inline]
    fn fold<B, F: FnMut(B, T) -> B>(self, init: B, f: F) -> B {
        self.0.fold(init, f)
    }
}

impl<T: Scalar> ExactSizeIterator for Iter<'_, T> {}

impl<T: Scalar> fmt::Debug for Iter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        opaque(f, "Iter", self.size_hint().0)
    }
}

/// Iterators show how much is left.
pub(super) fn opaque(f: &mut fmt::Formatter<'_>, name: &str, len: usize) -> fmt::Result {
    f.debug_struct(name)
        .field("len", &len)
        .finish_non_exhaustive()
}

/// The elements of an array, which either are values of `T`, or were converted at once.
#[allow(missing_debug_implementations)]
pub enum Elements<'a, T> {
    Same(TypedIter<'a, T>),
    Converted(std::vec::IntoIter<T>),
}

impl<T: Copy> Iterator for Elements<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        match self {
            Elements::Same(elements) => elements.next().copied(),
            Elements::Converted(elements) => elements.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Elements::Same(elements) => elements.size_hint(),
            Elements::Converted(elements) => elements.size_hint(),
        }
    }

    #[inline]
    fn fold<B, F: FnMut(B, T) -> B>(self, init: B, f: F) -> B {
        match self {
            Elements::Same(elements) => elements.copied().fold(init, f),
            Elements::Converted(elements) => elements.fold(init, f),
        }
    }
}

impl<T: Copy> ExactSizeIterator for Elements<'_, T> {}

/// The parts of an array along the first axis. From [`ArrayView::rows`], or a `for` loop over an
/// array.
#[derive(Clone)]
pub struct IntoIter<'a> {
    array: ArrayView<'a>,
    rest: Range<isize>,
}

impl<'a> IntoIter<'a> {
    fn part(&self, i: isize) -> ArrayView<'a> {
        // SAFETY: some of the elements of the array.
        unsafe { self.array.with_raw(self.array.raw.index_axis(0, i)) }
    }
}

impl<'a> Iterator for IntoIter<'a> {
    type Item = ArrayView<'a>;

    fn next(&mut self) -> Option<ArrayView<'a>> {
        self.rest.next().map(|i| self.part(i))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.rest.size_hint()
    }

    fn nth(&mut self, n: usize) -> Option<ArrayView<'a>> {
        self.rest.nth(n).map(|i| self.part(i))
    }
}

impl DoubleEndedIterator for IntoIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.rest.next_back().map(|i| self.part(i))
    }
}

impl ExactSizeIterator for IntoIter<'_> {}

impl fmt::Debug for IntoIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

macro_rules! rows {
    ($([$($a:lifetime)?] $t:ty => $rows:lifetime;)*) => {$(
        /// `for row in a`: the parts along the first axis.
        ///
        /// # Panics
        /// If the array has no dimensions, as in NumPy.
        impl$(<$a>)? IntoIterator for $t {
            type Item = ArrayView<$rows>;
            type IntoIter = IntoIter<$rows>;

            #[track_caller]
            fn into_iter(self) -> IntoIter<$rows> {
                match self.rows() {
                    Ok(rows) => rows,
                    Err(error) => crate::error::fail(error),
                }
            }
        }
    )*};
}

rows! {
    [] Array => 'static;
    [] &Array => 'static;
    ['a] ArrayView<'a> => 'a;
    ['a] &ArrayView<'a> => 'a;
}

/// An array with one more dimension than the items: `(0..10).map(|i| i * i).collect::<Array>()`.
///
/// The elements have exactly the dtype of their Rust type, like those of a `Vec`.
impl<T: ListItem> FromIterator<T> for Array {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Array {
        T::array(iter.into_iter().collect())
    }
}

/// What [`ArrayView::unpack`] makes of the parts of an array: numbers, strings or arrays.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "an array cannot be unpacked into `{Self}`",
    label = "expected a number type, `bool`, `String`, `ArrayView` or `Array`"
)]
pub trait Unpack<'a>: Sized {
    #[doc(hidden)]
    fn from_part(part: ArrayView<'a>) -> engine::Result<Self>;
}

impl<T: Scalar> Unpack<'_> for T {
    fn from_part(part: ArrayView<'_>) -> engine::Result<T> {
        part.only_item()
    }
}

impl<'a> Unpack<'a> for ArrayView<'a> {
    fn from_part(part: ArrayView<'a>) -> engine::Result<ArrayView<'a>> {
        Ok(part)
    }
}

impl<'a> Unpack<'a> for Array {
    fn from_part(part: ArrayView<'a>) -> engine::Result<Array> {
        Ok(part.into_owned())
    }
}
