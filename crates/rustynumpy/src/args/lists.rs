//! Lists of numbers and strings.

use crate::{Array, ArrayView};
use rustynumpy_core::dims::Dims;

/// What the lists consist of that can be used as an array: numbers, strings, and `[T; N]` of
/// these.
///
/// A list of arrays or of `Vec`s is not an array yet, since these may be of different lengths.
/// [`np::stack`](crate::stack) makes one out of it.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "a list of `{Self}` cannot be used as an array",
    label = "lists must consist of numbers, strings, or `[T; N]` of these",
    note = "for a list of arrays, or a `Vec<Vec<T>>`, use `np::stack(&list, 0)?`"
)]
pub trait ListItem: Sized {
    /// Borrows the elements if they can be used as they are.
    #[doc(hidden)]
    fn view(list: &[Self]) -> ArrayView<'_>;

    /// Takes over the memory if possible.
    #[doc(hidden)]
    fn array(list: Vec<Self>) -> Array;

    /// The array that a `[T; N]` with these items is, which is how lists are written down in a
    /// program. Rust makes `i32` out of integers there, Python 64 bits.
    #[doc(hidden)]
    fn literal(list: &[Self]) -> ArrayView<'_> {
        Self::view(list)
    }
}

macro_rules! numbers {
    ($($(#[$cfg:meta])* $t:ty)*) => {$(
        $(#[$cfg])*
        impl ListItem for $t {
            fn view(list: &[$t]) -> ArrayView<'_> {
                ArrayView::of_slice(list)
            }

            fn array(list: Vec<$t>) -> Array {
                Array::of_vec(list)
            }
        }
    )*};
}

numbers! {
    bool i8 i16 i64 isize u8 u16 u32 u64
    f32 f64 crate::float16 crate::complex64 crate::complex128
    #[cfg(feature = "half2")]
    half::f16
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f32>
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f64>
}

impl ListItem for i32 {
    fn view(list: &[i32]) -> ArrayView<'_> {
        ArrayView::of_slice(list)
    }

    fn array(list: Vec<i32>) -> Array {
        Array::of_vec(list)
    }

    fn literal(list: &[i32]) -> ArrayView<'_> {
        let list: Vec<i64> = list.iter().map(|&number| number.into()).collect();
        Array::of_vec(list).0
    }
}

/// Sizes and indices, which NumPy has as signed integers. `np::array(&sizes) - 4` would not be
/// what one expects with unsigned ones.
impl ListItem for usize {
    fn view(list: &[usize]) -> ArrayView<'_> {
        ArrayView::of_sizes(list)
    }

    fn array(list: Vec<usize>) -> Array {
        Array::of_sizes(list)
    }
}

impl ListItem for &str {
    fn view<'a>(list: &'a [&str]) -> ArrayView<'a> {
        Array::of_strings(list).0
    }

    fn array(list: Vec<&str>) -> Array {
        Array::of_strings(&list)
    }
}

impl ListItem for String {
    fn view(list: &[String]) -> ArrayView<'_> {
        Array::of_strings(list).0
    }

    fn array(list: Vec<String>) -> Array {
        Array::of_strings(&list)
    }
}

impl<T: ListItem, const N: usize> ListItem for [T; N] {
    fn view(list: &[[T; N]]) -> ArrayView<'_> {
        split_first_axis(T::view(list.as_flattened()), list.len(), N)
    }

    fn array(list: Vec<[T; N]>) -> Array {
        let len = list.len();
        split_first_axis(T::array(list.into_flattened()).0, len, N).into_owned()
    }

    fn literal(list: &[[T; N]]) -> ArrayView<'_> {
        split_first_axis(T::literal(list.as_flattened()), list.len(), N)
    }
}

/// Gives an array of the shape `(m * n, ...)` the shape `(m, n, ...)`.
fn split_first_axis(array: ArrayView<'_>, m: usize, n: usize) -> ArrayView<'_> {
    let mut shape = Dims::from_slice(&[m as isize, n as isize]);
    shape.extend_from_slice(&array.raw().shape[1..]);
    array
        .reshaped(&shape)
        .expect("the elements are contiguous, and as many as before")
}
