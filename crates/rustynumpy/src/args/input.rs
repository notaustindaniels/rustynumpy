//! Arrays, and what can be used as such.

use super::{IntoIndex, ListItem, Single};
use crate::error::{Error, Result};
use crate::{Array, ArrayView, ArrayViewMut, DType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::math::{c64, c128, f16};
use rustynumpy_core::ufunc::Literal;

/// Whatever can be used as an array: arrays and views, numbers, strings, `Vec`s, slices and
/// `[T; N]` of numbers and strings, also nested ones, and references to all of these.
///
/// Lists have the dtypes that [`np::array`](crate::array) says. But a single number takes the
/// role of a Python number: it has no dtype of its own, but adapts to the other operands,
/// whatever its Rust type is.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([1.0f32, 2.0]);
/// assert_eq!((&a * 2.5).dtype(), np::float32);
/// assert_eq!((&a * [2.5, 2.5]).dtype(), np::float64);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Functions of your own can accept all of this, too:
///
/// ```
/// use rustynumpy as np;
/// use rustynumpy::prelude::*;
///
/// fn norm(x: impl ArrayLike) -> np::Result<Array> {
///     let x = x.asarray();
///     np::sqrt((&x * &x).sum(())?)
/// }
/// assert_eq!(norm([3, 4])?, 5.0);
/// assert_eq!(norm(&np::array([3.0, 4.0]))?, 5.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A single `bool` is no array. This prevents a mistake: in Python, `a == b` is an array, but
/// here it is one `bool`, which says whether the arrays are equal. Use
/// [`a.equal(&b)`](ArrayView::equal) to compare the elements, and `np::array(true)` if you
/// really want an array of one `bool`. What can be stored in an array is a [`Value`], which
/// includes `true` and `false`.
///
/// This trait cannot be implemented by other crates. Give your types a method that returns an
/// array, or implement `From<&MyType> for ArrayView<'_>`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as an array",
    label = "neither an array, nor a number, nor a list of numbers",
    note = "`a == b` compares whole arrays and is one `bool`; `a.equal(&b)` compares the elements",
    note = "a `Result` needs a `?`; for a `Vec` of arrays or of `Vec`s use `np::stack`",
    note = "arrays, numbers, strings, `[T; N]`, `&[T]` and `Vec<T>` of these, and references to all of them are array-like"
)]
pub trait ArrayLike {
    /// What this is as an argument that is only borrowed.
    #[doc(hidden)]
    fn operand(&self) -> Operand<'_>;

    /// What this is as an argument that was given away: the result may take the memory of an
    /// array.
    #[doc(hidden)]
    #[inline]
    fn take_operand(&mut self) -> Operand<'_> {
        // Not `self.operand()`, which is that of `&mut Self`.
        Self::operand(self)
    }

    /// `np.asarray(x)` without copying, if possible. A single number gets the dtype that it has
    /// in Python.
    fn asarray(&self) -> ArrayView<'_> {
        self.operand().into_view()
    }
}

/// An argument of a function.
#[doc(hidden)]
#[derive(Debug)]
pub enum Operand<'a> {
    Borrowed(&'a ArrayView<'a>),
    /// Given away by the caller.
    Owned(ArrayView<'a>),
    /// Made for the call. It may use the memory of the argument.
    View(ArrayView<'a>),
    /// Adapts to the other operands.
    Number(Number),
}

/// A number without a dtype, like those of Python.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Int(i128),
    Float(f64),
    Complex(c128),
}

impl Number {
    #[inline]
    pub(crate) fn literal(self) -> Literal {
        match self {
            Number::Int(number) => Literal::int(number),
            Number::Float(number) => Literal::float(number),
            Number::Complex(number) => Literal::complex(number),
        }
    }

    /// `float(number)`. The imaginary part is lost.
    pub(crate) fn to_f64(self) -> f64 {
        match self {
            Number::Int(number) => number as f64,
            Number::Float(number) => number,
            Number::Complex(number) => number.re,
        }
    }

    /// `np.asarray(number)`
    pub(crate) fn array(self) -> Array {
        match self {
            Number::Int(number) => match i64::try_from(number) {
                Ok(number) => Array::of_number(number),
                // Rust has no larger types that can be used as a number here.
                Err(_) => Array::of_number(number as u64),
            },
            Number::Float(number) => Array::of_number(number),
            Number::Complex(number) => Array::of_number(number),
        }
    }
}

impl<'a> Operand<'a> {
    pub(crate) fn into_view(self) -> ArrayView<'a> {
        match self {
            Operand::Borrowed(array) => array.view(),
            Operand::Owned(array) | Operand::View(array) => array,
            Operand::Number(number) => number.array().0,
        }
    }

    /// `np.asarray(x, dtype)` as the functions of NumPy use it that write into arrays. The numbers
    /// of a list are converted one by one like those of Python, while the dtype of an array counts,
    /// which therefore stays as it is.
    pub(crate) fn adapt_list(self, dtype: &DType) -> engine::Result<Operand<'a>> {
        let Operand::View(list) = self else {
            return Ok(self);
        };
        let is_real =
            |kind: Kind| kind != Kind::Complex && (kind == Kind::Bool || kind.is_number());
        if !is_real(list.dtype().kind()) || !is_real(dtype.kind()) || list.dtype() == *dtype {
            return Ok(Operand::View(list));
        }
        let converted = list.cast_to(dtype.engine())?;
        if list.dtype().kind().is_integer() && dtype.kind().is_integer() {
            let changed = crate::flatnonzero(converted.not_equal(&list))?;
            if changed.size() > 0 {
                let number = calls::get(&list.ravel()?, &changed.get(0)?.into_index())?;
                let number = Single::of_python(&number);
                // This is an error, and says which number it was.
                calls::assign(
                    &mut *Array::zeroed(&[], dtype)?.elements_mut()?,
                    &number.operand(),
                )?;
            }
        }
        Ok(Operand::View(converted.0))
    }

    /// An array to keep. Only the elements of a borrowed slice are copied.
    pub(crate) fn into_array(self) -> Array {
        match self {
            Operand::Borrowed(array) => array.to_owned(),
            Operand::Owned(array) | Operand::View(array) => array.into_owned(),
            Operand::Number(number) => number.array(),
        }
    }
}

/// For functions that calculate with their arguments before these become arrays.
impl ArrayLike for Operand<'_> {
    fn operand(&self) -> Operand<'_> {
        match self {
            Operand::Borrowed(array) => Operand::Borrowed(array),
            Operand::Owned(array) | Operand::View(array) => Operand::Borrowed(array),
            Operand::Number(number) => Operand::Number(*number),
        }
    }
}

impl<T: ArrayLike + ?Sized> ArrayLike for &T {
    #[inline]
    fn operand(&self) -> Operand<'_> {
        (**self).operand()
    }
}

impl<T: ArrayLike + ?Sized> ArrayLike for &mut T {
    #[inline]
    fn operand(&self) -> Operand<'_> {
        (**self).operand()
    }
}

impl<T: ArrayLike + ?Sized> ArrayLike for Box<T> {
    #[inline]
    fn operand(&self) -> Operand<'_> {
        (**self).operand()
    }

    #[inline]
    fn take_operand(&mut self) -> Operand<'_> {
        (**self).take_operand()
    }
}

impl ArrayLike for ArrayView<'_> {
    #[inline]
    fn operand(&self) -> Operand<'_> {
        Operand::Borrowed(self)
    }

    #[inline]
    fn take_operand(&mut self) -> Operand<'_> {
        Operand::Owned(std::mem::take(self))
    }
}

impl ArrayLike for Array {
    #[inline]
    fn operand(&self) -> Operand<'_> {
        Operand::Borrowed(self)
    }

    #[inline]
    fn take_operand(&mut self) -> Operand<'_> {
        Operand::Owned(std::mem::take(&mut self.0))
    }
}

impl ArrayLike for ArrayViewMut<'_> {
    fn operand(&self) -> Operand<'_> {
        Operand::View(self.view())
    }
}

impl<T: ListItem> ArrayLike for [T] {
    fn operand(&self) -> Operand<'_> {
        Operand::View(T::view(self))
    }
}

impl<T: ListItem> ArrayLike for Vec<T> {
    fn operand(&self) -> Operand<'_> {
        Operand::View(T::view(self))
    }
}

impl<T: ListItem, const N: usize> ArrayLike for [T; N] {
    fn operand(&self) -> Operand<'_> {
        Operand::View(T::literal(self))
    }
}

/// An array without dimensions that holds the string.
impl ArrayLike for str {
    fn operand(&self) -> Operand<'_> {
        Operand::View(Array::of_string(self).0)
    }
}

/// An array without dimensions that holds the string.
impl ArrayLike for String {
    fn operand(&self) -> Operand<'_> {
        Operand::View(Array::of_string(self).0)
    }
}

// Listed one by one: `impl<T: Element> ArrayLike for T` would rule out the one for references.
macro_rules! numbers {
    ($($(#[$cfg:meta])* $t:ty: $x:ident => $number:expr;)*) => {$(
        $(#[$cfg])*
        impl ArrayLike for $t {
            #[inline]
            fn operand(&self) -> Operand<'_> {
                let $x = *self;
                Operand::Number($number)
            }
        }
    )*};
}

numbers! {
    i8: x => Number::Int(x.into());
    i16: x => Number::Int(x.into());
    i32: x => Number::Int(x.into());
    i64: x => Number::Int(x.into());
    isize: x => Number::Int(x as i128);
    u8: x => Number::Int(x.into());
    u16: x => Number::Int(x.into());
    u32: x => Number::Int(x.into());
    u64: x => Number::Int(x.into());
    usize: x => Number::Int(x as i128);
    f16: x => Number::Float(x.to_f64());
    f32: x => Number::Float(x.into());
    f64: x => Number::Float(x);
    c64: x => Number::Complex(c128::new(x.re.into(), x.im.into()));
    c128: x => Number::Complex(x);
    #[cfg(feature = "half2")]
    half::f16: x => Number::Float(x.to_f64());
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f32>: x => Number::Complex(c128::new(x.re.into(), x.im.into()));
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f64>: x => Number::Complex(c128::new(x.re, x.im));
}

/// What can be stored in an array: everything that is [`ArrayLike`], and a single `bool`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be stored in an array",
    label = "neither an array, nor a number or `bool`, nor a list of these",
    note = "a `Result` needs a `?`"
)]
pub trait Value {
    #[doc(hidden)]
    fn value(&self) -> Operand<'_>;

    #[doc(hidden)]
    fn take_value(&mut self) -> Operand<'_>;
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike + ?Sized> Value for T {
    #[inline]
    fn value(&self) -> Operand<'_> {
        self.operand()
    }

    #[inline]
    fn take_value(&mut self) -> Operand<'_> {
        self.take_operand()
    }
}

/// Not a number, like in NumPy, where it has the dtype `bool`.
impl Value for bool {
    fn value(&self) -> Operand<'_> {
        Operand::View(ArrayView::of_ref(self))
    }

    fn take_value(&mut self) -> Operand<'_> {
        self.value()
    }
}

/// What the function returns that [`Array::update`] calls: a [`Value`], or a `Result` with one.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be stored in an array",
    label = "expected a function that returns an array or a number, or a `np::Result` of these"
)]
pub trait IntoValue {
    #[doc(hidden)]
    type Value: Value;

    #[doc(hidden)]
    fn into_value(self) -> Result<Self::Value>;
}

impl<T: Value> IntoValue for T {
    type Value = T;

    fn into_value(self) -> Result<T> {
        Ok(self)
    }
}

impl<T: Value> IntoValue for std::result::Result<T, Error> {
    type Value = T;

    fn into_value(self) -> Result<T> {
        self
    }
}

/// What can become an array, for functions that return a view of their argument, or keep it,
/// like [`np::reshape`](crate::reshape): everything that is a [`Value`], and types of other
/// crates that implement `From<T> for ArrayView<'_>`.
///
/// An array or `Vec` that is given away is not copied, nor is one that is borrowed. Lists of
/// strings always are.
pub trait IntoView<'a> {
    /// `np.asarray(x)`
    fn into_view(self) -> ArrayView<'a>;
}

#[diagnostic::do_not_recommend]
impl<'a, T> IntoView<'a> for T
where
    ArrayView<'a>: From<T>,
{
    #[inline]
    fn into_view(self) -> ArrayView<'a> {
        self.into()
    }
}

/// Shares the memory.
impl From<Array> for ArrayView<'_> {
    #[inline]
    fn from(array: Array) -> Self {
        array.0
    }
}

/// Shares the memory.
impl From<&Array> for ArrayView<'_> {
    #[inline]
    fn from(array: &Array) -> Self {
        array.0.clone()
    }
}

/// Shares the memory.
impl<'a> From<&ArrayView<'a>> for ArrayView<'a> {
    #[inline]
    fn from(array: &ArrayView<'a>) -> ArrayView<'a> {
        array.clone()
    }
}

/// Borrows the elements for as long as nobody changes them.
impl<'a> From<&'a ArrayViewMut<'_>> for ArrayView<'a> {
    fn from(view: &'a ArrayViewMut<'_>) -> ArrayView<'a> {
        view.view()
    }
}

impl<'a, T: ListItem> From<&'a [T]> for ArrayView<'a> {
    fn from(list: &'a [T]) -> ArrayView<'a> {
        T::view(list)
    }
}

impl<'a, T: ListItem> From<&'a Vec<T>> for ArrayView<'a> {
    fn from(list: &'a Vec<T>) -> ArrayView<'a> {
        T::view(list)
    }
}

impl<'a, T: ListItem, const N: usize> From<&'a [T; N]> for ArrayView<'a> {
    fn from(list: &'a [T; N]) -> ArrayView<'a> {
        T::literal(list)
    }
}

/// Only copies the elements if they are borrowed. The same as
/// [`into_owned`](ArrayView::into_owned).
impl From<ArrayView<'_>> for Array {
    fn from(view: ArrayView<'_>) -> Array {
        view.into_owned()
    }
}

/// Only copies the elements if they are borrowed. The same as
/// [`to_owned`](ArrayView::to_owned).
impl From<&ArrayView<'_>> for Array {
    fn from(view: &ArrayView<'_>) -> Array {
        view.to_owned()
    }
}

/// Copies the elements.
impl<T: ListItem> From<&[T]> for Array {
    fn from(list: &[T]) -> Array {
        T::view(list).into_owned()
    }
}

/// The same conversions to an array and to a view that is one.
macro_rules! new_arrays {
    ($($(#[$doc:meta])* [$($generics:tt)*] $t:ty: $x:ident => $array:expr;)*) => {$(
        $(#[$doc])*
        impl<$($generics)*> From<$t> for Array {
            fn from($x: $t) -> Array {
                $array
            }
        }

        $(#[$doc])*
        impl<$($generics)*> From<$t> for ArrayView<'_> {
            fn from(x: $t) -> Self {
                Array::from(x).0
            }
        }
    )*};
}

new_arrays! {
    /// Takes over the memory.
    [T: ListItem] Vec<T>: list => T::array(list);
    [T: ListItem, const N: usize] [T; N]: list => T::literal(&list).into_owned();
    [] &str: text => Array::of_string(text);
    [] &String: text => Array::of_string(text);
    [] String: text => Array::of_string(&text);
}

macro_rules! from_numbers {
    ($($(#[$doc:meta])* $t:ty: $x:ident => $number:expr;)*) => {$(
        /// An array without dimensions. It has a dtype, unlike a number that is an argument of a
        /// function.
        $(#[$doc])*
        impl From<$t> for Array {
            fn from($x: $t) -> Array {
                Array::of_number($number)
            }
        }

        /// An array without dimensions. It has a dtype, unlike a number that is an argument of a
        /// function.
        $(#[$doc])*
        impl From<$t> for ArrayView<'_> {
            fn from(number: $t) -> Self {
                Array::from(number).0
            }
        }
    )*};
}

from_numbers! {
    bool: x => x;
    i8: x => x;
    i16: x => x;
    /// This is `np::int64`, which is the dtype of integers in Python.
    i32: x => i64::from(x);
    i64: x => x;
    isize: x => x;
    u8: x => x;
    u16: x => x;
    u32: x => x;
    u64: x => x;
    f16: x => x;
    f32: x => x;
    f64: x => x;
    c64: x => x;
    c128: x => x;
    #[cfg(feature = "half2")]
    half::f16: x => x;
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f32>: x => x;
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f64>: x => x;
}

/// An array without dimensions. This is `np::int64`, unless the number is too large.
impl From<usize> for Array {
    fn from(number: usize) -> Array {
        Number::Int(number as i128).array()
    }
}

/// An array without dimensions. This is `np::int64`, unless the number is too large.
impl From<usize> for ArrayView<'_> {
    fn from(number: usize) -> Self {
        Array::from(number).0
    }
}
