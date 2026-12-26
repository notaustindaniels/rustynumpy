//! Rust values that can become arrays: numbers, strings, nested lists and tuples.

use std::ffi::CStr;

use crate::args::{Dims, c_strides};
use crate::array::{NdArray, NestedList};
use crate::dtype::DType;
use crate::element::{c64, c128, f16};
use crate::error::Result;
use crate::object::{ObjectRef, runtime};
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::scalar::Scalar;

/// A value on its way to becoming an array: the lists, tuples, numbers and
/// arrays that `np.array` accepts.
///
/// [`IntoArray`] makes these from Rust types. Build them by hand to mix types:
/// `Nested::List(vec![1i64.into_nested(), 2.5.into_nested()])`.
#[derive(Clone, Debug)]
pub enum Nested {
    /// A Python list: one more dimension.
    List(Vec<Nested>),
    /// A Python tuple: an element if the dtype has fields, otherwise a list.
    Tuple(Vec<Nested>),
    /// An array, or a stack of its elements inside of a list.
    Array(NdArray),
    /// Values with a type of their own (NumPy scalars), as a list nested as deep
    /// as the array has dimensions.
    Scalars(NdArray),
    /// Python objects of type `bool`, `int`, `float`, `complex`, `str` or `bytes`
    /// in the array dtype they have by default, as nested lists too. Only without
    /// dimensions, strings can end with null characters.
    Values(NdArray),
    /// A Python integer of any size.
    Int(PyInt),
    /// An object together with what an array makes of it. Object arrays take the object
    /// itself where they have it as an element, all others only see the second part.
    Object(ObjectRef, Box<Nested>),
}

impl Nested {
    /// The value without the object that it was made of.
    pub(crate) fn content(&self) -> &Nested {
        match self {
            Nested::Object(_, content) => content.content(),
            value => value,
        }
    }

    /// The value that an object is for `np.array`: lists, tuples and arrays are taken apart,
    /// but remain one element where their content is not wanted.
    pub fn from_object(object: &ObjectRef) -> Result<Nested> {
        runtime().nested(object)
    }
}

/// Rust values that [`array`](super::array) turns into arrays.
///
/// * Arrays keep their dtype.
/// * Numbers: `bool`, `i8` to `u64`, `f16`, `f32`, `f64`, `c64`, `c128` have the
///   dtype of the same name. `isize` and `usize` are `int64`.
/// * `&str`, `String` and `char` give `str` arrays, `&CStr` (literals like
///   `c"abc"`) gives `bytes`. The longest text determines the length.
/// * [`Scalar`]s and objects.
/// * Slices, vectors and arrays of all these, nested to any depth. They must be
///   rectangular.
/// * Tuples are elements of structured arrays if such a dtype is given.
///
/// Values convert to an explicit dtype like Python objects do: integers must
/// fit, and NaN has no integer value.
pub trait IntoArray: Sized {
    fn into_nested(self) -> Nested;

    /// The value if it is a plain number, which many functions treat apart.
    #[doc(hidden)]
    fn as_weak(&self) -> Option<WeakScalar> {
        None
    }

    /// A list of such values. Types with a dtype build one block of memory.
    #[doc(hidden)]
    fn list(items: Vec<Self>) -> Nested {
        Nested::List(items.into_iter().map(Self::into_nested).collect())
    }
}

macro_rules! elements {
    ($variant:ident: $($t:ty),*; $as_weak:item) => {$(
        impl IntoArray for $t {
            fn into_nested(self) -> Nested {
                Nested::$variant(NdArray::from_elem(self))
            }
            $as_weak
            fn list(items: Vec<$t>) -> Nested {
                Nested::$variant(NdArray::from_vec(items))
            }
        }
    )*};
}
elements!(Values: i32, i64, f64, c128; fn as_weak(&self) -> Option<WeakScalar> {
    weak((*self).into())
});
elements!(Values: bool; fn as_weak(&self) -> Option<WeakScalar> { None });
elements!(Scalars: i8, u8, i16, u16, u32, u64, f16, f32, c64;
    fn as_weak(&self) -> Option<WeakScalar> { None });

fn weak(value: Operand) -> Option<WeakScalar> {
    if let Operand::Weak(v) = value { Some(v) } else { None }
}

impl IntoArray for isize {
    fn as_weak(&self) -> Option<WeakScalar> {
        weak((*self).into())
    }
    fn into_nested(self) -> Nested {
        (self as i64).into_nested()
    }
    fn list(items: Vec<isize>) -> Nested {
        i64::list(items.into_iter().map(|v| v as i64).collect())
    }
}
impl IntoArray for usize {
    fn as_weak(&self) -> Option<WeakScalar> {
        weak((*self).into())
    }
    fn into_nested(self) -> Nested {
        PyInt::from(self).into_nested()
    }
    fn list(items: Vec<usize>) -> Nested {
        match items.iter().map(|&v| i64::try_from(v)).collect() {
            Ok(small) => i64::list(small),
            Err(_) => PyInt::list(items.into_iter().map(PyInt::from).collect()),
        }
    }
}
impl IntoArray for PyInt {
    fn as_weak(&self) -> Option<WeakScalar> {
        Some(WeakScalar::Int(self.clone()))
    }
    fn into_nested(self) -> Nested {
        match self.as_i64() {
            Some(v) => v.into_nested(),
            None => Nested::Int(self),
        }
    }
}
impl IntoArray for WeakScalar {
    fn as_weak(&self) -> Option<WeakScalar> {
        Some(self.clone())
    }
    fn into_nested(self) -> Nested {
        match self {
            WeakScalar::Int(v) => v.into_nested(),
            WeakScalar::Float(v) => v.into_nested(),
            WeakScalar::Complex(v) => v.into_nested(),
        }
    }
}
impl IntoArray for Operand {
    fn as_weak(&self) -> Option<WeakScalar> {
        weak(self.clone())
    }
    fn into_nested(self) -> Nested {
        match self {
            Operand::Array(a) => Nested::Array(a),
            Operand::Weak(v) => v.into_nested(),
        }
    }
}
impl IntoArray for NdArray {
    fn into_nested(self) -> Nested {
        Nested::Array(self)
    }
}
impl IntoArray for &NdArray {
    fn into_nested(self) -> Nested {
        Nested::Array(self.clone())
    }
}
impl IntoArray for Nested {
    fn into_nested(self) -> Nested {
        self
    }
}
impl IntoArray for &Scalar {
    fn into_nested(self) -> Nested {
        Nested::Scalars(NdArray::from_scalar(self))
    }
}
impl IntoArray for Scalar {
    fn into_nested(self) -> Nested {
        (&self).into_nested()
    }
}
impl IntoArray for ObjectRef {
    fn into_nested(self) -> Nested {
        Scalar::Object(self).into_nested()
    }
}
impl IntoArray for NestedList {
    fn into_nested(self) -> Nested {
        match self {
            NestedList::List(v) => NestedList::list(v),
            NestedList::Item(v) => v.into_nested(),
        }
    }
}

impl IntoArray for &str {
    fn into_nested(self) -> Nested {
        Nested::Values(NdArray::from_scalar(&self.into()))
    }
    fn list(items: Vec<&str>) -> Nested {
        if items.iter().any(|s| s.ends_with('\0')) {
            // Elements of a block would lose their null characters.
            return Nested::List(items.into_iter().map(|s| s.into_nested()).collect());
        }
        let width = items.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1);
        let mut text = vec![0u32; width * items.len()];
        for (row, s) in text.chunks_exact_mut(width).zip(&items) {
            for (slot, c) in row.iter_mut().zip(s.chars()) {
                *slot = c as u32;
            }
        }
        strings(text, DType::str_(width), items.len())
    }
}
impl IntoArray for String {
    fn into_nested(self) -> Nested {
        self.as_str().into_nested()
    }
    fn list(items: Vec<String>) -> Nested {
        <&str>::list(items.iter().map(String::as_str).collect())
    }
}
impl IntoArray for &String {
    fn into_nested(self) -> Nested {
        self.as_str().into_nested()
    }
    fn list(items: Vec<&String>) -> Nested {
        <&str>::list(items.into_iter().map(String::as_str).collect())
    }
}
impl IntoArray for char {
    fn into_nested(self) -> Nested {
        self.to_string().into_nested()
    }
    fn list(items: Vec<char>) -> Nested {
        let n = items.len();
        strings(items.into_iter().map(|c| c as u32).collect(), DType::str_(1), n)
    }
}
impl IntoArray for &CStr {
    fn into_nested(self) -> Nested {
        Nested::Values(NdArray::from_scalar(&self.to_bytes().into()))
    }
    fn list(items: Vec<&CStr>) -> Nested {
        let width = items.iter().map(|s| s.to_bytes().len()).max().unwrap_or(0).max(1);
        let mut text = vec![0u8; width * items.len()];
        for (row, s) in text.chunks_exact_mut(width).zip(&items) {
            row[..s.to_bytes().len()].copy_from_slice(s.to_bytes());
        }
        strings(text, DType::bytes(width), items.len())
    }
}

/// One-dimensional block of `n` strings from their characters.
fn strings<T: crate::Element>(text: Vec<T>, dtype: DType, n: usize) -> Nested {
    let step = if n == 0 { 0 } else { dtype.itemsize() as isize };
    let flat = NdArray::from_vec(text);
    // SAFETY: `text` holds `n` elements of `dtype` without gaps.
    Nested::Values(unsafe {
        flat.view_raw(flat.data_ptr(), dtype, Dims::from_slice(&[n]), [step][..].into())
    })
}

impl<T: IntoArray> IntoArray for Vec<T> {
    fn into_nested(self) -> Nested {
        T::list(self)
    }
}
impl<T: IntoArray + Clone> IntoArray for &Vec<T> {
    fn into_nested(self) -> Nested {
        T::list(self.clone())
    }
}
impl<T: IntoArray + Clone> IntoArray for &[T] {
    fn into_nested(self) -> Nested {
        T::list(self.to_vec())
    }
}
impl<T: IntoArray + Clone, const N: usize> IntoArray for &[T; N] {
    fn into_nested(self) -> Nested {
        T::list(self.to_vec())
    }
}
impl<T: IntoArray, const N: usize> IntoArray for [T; N] {
    fn into_nested(self) -> Nested {
        T::list(self.into())
    }
    fn list(items: Vec<[T; N]>) -> Nested {
        let n = items.len();
        if n == 0 || N == 0 {
            return Nested::List(items.into_iter().map(Self::into_nested).collect());
        }
        // All rows go into one block, which then gets another dimension.
        match T::list(items.into_iter().flatten().collect()) {
            Nested::Values(a) => Nested::Values(split_rows(&a, n, N)),
            Nested::Scalars(a) => Nested::Scalars(split_rows(&a, n, N)),
            Nested::List(flat) => {
                let mut flat = flat.into_iter();
                Nested::List(
                    (0..n).map(|_| Nested::List(flat.by_ref().take(N).collect())).collect(),
                )
            }
            _ => unreachable!("`list` gives a list or a block"),
        }
    }
}

/// View of a contiguous block whose first axis of length `rows * n` is split.
fn split_rows(a: &NdArray, rows: usize, n: usize) -> NdArray {
    let shape: Dims = [rows, n].iter().chain(&a.shape()[1..]).copied().collect();
    let strides = c_strides(&shape, a.itemsize());
    a.view_layout(0, shape, strides).expect("the same elements")
}

macro_rules! tuples {
    ($(($($T:ident),+))*) => {$(
        impl<$($T: IntoArray),+> IntoArray for ($($T,)+) {
            #[allow(non_snake_case)]
            fn into_nested(self) -> Nested {
                let ($($T,)+) = self;
                Nested::Tuple(vec![$($T.into_nested()),+])
            }
        }
    )*};
}
tuples! { (A) (A, B) (A, B, C) (A, B, C, D) (A, B, C, D, E) (A, B, C, D, E, F) }
