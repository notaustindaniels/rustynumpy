//! The Rust types of elements.

#![allow(unsafe_code)]

use crate::ArrayView;
use crate::args::{ListItem, Value};
use crate::array::ElementIter as Elements;
use rustynumpy_core as engine;
use rustynumpy_core::math::{c64, c128, f16};
use rustynumpy_core::{RawArray, TypeNum, transfer};
use std::fmt::Debug;
use std::mem::MaybeUninit;

/// What the crate has to know about the types. Nobody else can name these traits, therefore
/// nobody else can implement the public ones, which depend on them.
pub(crate) mod sealed {
    use super::*;

    /// # Safety
    /// The elements of arrays with the dtype `NUM` in native byte order must be values of this
    /// type, and all values of this type such elements. Only `bool` has patterns of bits that
    /// are no value.
    pub unsafe trait Memory: Copy + Send + Sync + 'static {
        const NUM: TypeNum;

        /// The value of an integer type that is equal to a number.
        fn from_integer(_number: i128) -> Option<Self> {
            None
        }
    }

    /// What elements can be converted to.
    pub trait Convert: Sized {
        type Iter<'a>: ExactSizeIterator<Item = Self>;

        /// Reads one element of an array.
        ///
        /// # Safety
        /// `offset` must be where an element is, in bytes from the first one.
        unsafe fn read_at(array: &ArrayView<'_>, offset: isize) -> engine::Result<Self>;

        /// Reads the elements in C order.
        fn read_all(array: &ArrayView<'_>) -> engine::Result<Vec<Self>>;

        /// The same, one after the other.
        fn iterate<'a>(array: &'a ArrayView<'_>) -> engine::Result<Self::Iter<'a>>;
    }
}
use sealed::{Convert, Memory};

/// A Rust type that elements of an array can be converted to: every [`Element`], and `String`.
///
/// `item`, `iter` and `to_vec` are about values and take one of these. `typed`, `into_vec` and
/// `ArrayViewMut::new` are about memory, and need an [`Element`].
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "elements of an array cannot be converted to `{Self}`",
    label = "expected `bool`, an integer type, `f16`, `f32`, `f64`, a complex type or `String`",
    note = "if this says `!`, the type is missing: write `a.item::<f64>()?` or `let x: f64 = a.item()?`"
)]
pub trait Scalar: sealed::Convert {}

/// The Rust type of a numeric dtype: `bool`, all integer types up to 64 bits,
/// [`np::float16`](type@crate::float16), `f32`, `f64`, [`np::complex64`](type@crate::complex64)
/// and [`np::complex128`](type@crate::complex128).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not the Rust type of a numeric dtype",
    label = "expected `bool`, an integer type, `f16`, `f32`, `f64` or a complex type"
)]
pub trait Element:
    sealed::Memory + Scalar + Value + ListItem + Default + PartialEq + Debug
{
}

macro_rules! elements {
    ($($(#[$cfg:meta])* $t:ty = $num:ident;)*) => {$(
        // SAFETY: NumPy's elements of this dtype have this representation.
        $(#[$cfg])*
        unsafe impl Memory for $t {
            const NUM: TypeNum = TypeNum::$num;
        }
        element!($(#[$cfg])* $t);
    )*};
}

macro_rules! integers {
    ($($t:ty = $num:ident;)*) => {$(
        // SAFETY: as above.
        unsafe impl Memory for $t {
            const NUM: TypeNum = TypeNum::$num;

            fn from_integer(number: i128) -> Option<$t> {
                <$t>::try_from(number).ok()
            }
        }
        element!($t);
    )*};
}

macro_rules! element {
    ($(#[$cfg:meta])* $t:ty) => {
        $(#[$cfg])*
        impl Convert for $t {
            type Iter<'a> = Elements<'a, $t>;

            #[inline]
            unsafe fn read_at(array: &ArrayView<'_>, offset: isize) -> engine::Result<$t> {
                let raw = array.raw();
                // SAFETY: an element of this dtype.
                unsafe { convert_one(&raw.dtype, raw.data.offset(offset)) }
            }

            fn read_all(array: &ArrayView<'_>) -> engine::Result<Vec<$t>> {
                read_all(array)
            }

            fn iterate<'a>(array: &'a ArrayView<'_>) -> engine::Result<Elements<'a, $t>> {
                match array.typed_view::<$t>() {
                    Ok(view) => Ok(Elements::Same(view.iter())),
                    Err(_) => Ok(Elements::Converted(read_all(array)?.into_iter())),
                }
            }
        }
        $(#[$cfg])*
        impl Scalar for $t {}
        $(#[$cfg])*
        impl Element for $t {}
    };
}

integers! {
    i8 = INT8; i16 = INT16; i32 = INT32; i64 = INT64; isize = INTP;
    u8 = UINT8; u16 = UINT16; u32 = UINT32; u64 = UINT64; usize = UINTP;
}
elements! {
    bool = Bool;
    f16 = FLOAT16; f32 = FLOAT32; f64 = FLOAT64; c64 = COMPLEX64; c128 = COMPLEX128;
    #[cfg(feature = "half2")]
    half::f16 = FLOAT16;
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f32> = COMPLEX64;
    #[cfg(feature = "num-complex04")]
    num_complex::Complex<f64> = COMPLEX128;
}

/// How elements become values of a Rust type.
enum Conversion {
    /// They are such values already.
    None,
    /// By a cast that preserves every value.
    Safe,
    /// Integers of another size, each of which has to be looked at.
    Integers,
}

/// Elements can be converted if `np.can_cast` allows it, and integers if they fit: the results
/// of `argmax` are of the dtype `int64`, but Rust needs a `usize`.
fn conversion<T: Element>(dtype: &engine::DType) -> engine::Result<Conversion> {
    let (from, to) = (dtype.num(), engine::DType::builtin_ref(T::NUM));
    if from == T::NUM && !dtype.is_swapped() {
        return Ok(Conversion::None);
    }
    if engine::dtype::can_cast_types(dtype, to, engine::Casting::Safe) {
        return Ok(Conversion::Safe);
    }
    if from.is_integer() && T::NUM.is_integer() {
        return Ok(Conversion::Integers);
    }
    Err(engine::Error::type_(format!(
        "cannot convert elements from {dtype:?} to {to:?} without losing information, use `astype` for that"
    )))
}

/// What is said about an integer that does not fit.
#[cold]
fn out_of_bounds<T: Element>(number: i128) -> engine::Error {
    let name = engine::DType::builtin_ref(T::NUM);
    engine::Error::overflow(format!("integer {number} out of bounds for {name}"))
}

/// Reads one element that is a value of `T`, except that a `bool` can be any byte.
///
/// # Safety
/// `data` must point to an element with the dtype of `T`, which may be unaligned.
#[inline]
unsafe fn read_value<T: Element>(data: *const u8) -> T {
    let mut value = MaybeUninit::<T>::uninit();
    // SAFETY: the element has the size of `T`. A `bool` is only valid after the byte was
    // changed to 0 or 1.
    unsafe {
        std::ptr::copy_nonoverlapping(data, value.as_mut_ptr().cast::<u8>(), size_of::<T>());
        if T::NUM.is_bool() {
            let byte = value.as_mut_ptr().cast::<u8>();
            byte.write(u8::from(byte.read() != 0));
        }
        value.assume_init()
    }
}

/// Converts one element.
///
/// # Safety
/// `data` must point to an element of the dtype that can be read.
#[inline]
unsafe fn convert_one<T: Element>(dtype: &engine::DType, data: *const u8) -> engine::Result<T> {
    if dtype.num() == T::NUM && !dtype.is_swapped() {
        // SAFETY: the dtype is that of `T`.
        return Ok(unsafe { read_value(data) });
    }
    // SAFETY: passed on.
    unsafe { convert_other(dtype, data) }
}

/// # Safety
/// As above.
unsafe fn convert_other<T: Element>(dtype: &engine::DType, data: *const u8) -> engine::Result<T> {
    match conversion::<T>(dtype)? {
        // SAFETY: the dtype is that of `T`.
        Conversion::None => Ok(unsafe { read_value(data) }),
        Conversion::Safe => {
            let mut value = MaybeUninit::<T>::uninit();
            let to = engine::DType::builtin_ref(T::NUM);
            // SAFETY: `value` has room for the element, and is written if this succeeds.
            unsafe {
                transfer::cast_element(dtype, data, to, value.as_mut_ptr().cast())?;
                Ok(read_value(value.as_ptr().cast()))
            }
        }
        // SAFETY: passed on.
        Conversion::Integers => match dtype.num().is_unsigned() {
            true => to_integer(i128::from(unsafe { convert_one::<u64>(dtype, data)? })),
            false => to_integer(i128::from(unsafe { convert_one::<i64>(dtype, data)? })),
        },
    }
}

fn to_integer<T: Element>(number: i128) -> engine::Result<T> {
    T::from_integer(number).ok_or_else(|| out_of_bounds::<T>(number))
}

fn read_all<T: Element>(array: &ArrayView<'_>) -> engine::Result<Vec<T>> {
    let raw = array.raw();
    match conversion::<T>(&raw.dtype)? {
        Conversion::None => {
            let mut values = room_for(raw)?;
            if raw.is_c_contiguous() && !T::NUM.is_bool() {
                // SAFETY: there is room for all elements, which are values of `T`, one after
                // the other.
                unsafe {
                    let target: *mut T = values.as_mut_ptr();
                    std::ptr::copy_nonoverlapping(raw.data, target.cast::<u8>(), raw.nbytes());
                    values.set_len(raw.size());
                }
            } else {
                let add = |data: *mut u8| {
                    // SAFETY: points to an element, which has the dtype of `T`.
                    values.push(unsafe { read_value(data) });
                };
                array.for_each_element(add);
            }
            Ok(values)
        }
        Conversion::Safe => read_all(&array.cast_to(&engine::DType::builtin(T::NUM))?.0),
        Conversion::Integers => {
            let convert = |number: i128| to_integer(number);
            match raw.dtype.num().is_unsigned() {
                true => read_all::<u64>(array)?
                    .into_iter()
                    .map(i128::from)
                    .map(convert)
                    .collect(),
                false => read_all::<i64>(array)?
                    .into_iter()
                    .map(i128::from)
                    .map(convert)
                    .collect(),
            }
        }
    }
}

/// A vector for one value per element. An array can have more elements than fit into the memory
/// if they are at the same place, like those of [`broadcast_to`](crate::broadcast_to).
pub(crate) fn room_for<T>(raw: &RawArray) -> engine::Result<Vec<T>> {
    let mut values = Vec::new();
    match values.try_reserve_exact(raw.size()) {
        Ok(()) => Ok(values),
        Err(_) => {
            let nbytes = raw.size().saturating_mul(raw.itemsize());
            Err(engine::Error::array_memory(nbytes, &raw.shape, &raw.dtype))
        }
    }
}

/// The text of an element, as NumPy writes it when it converts the array to strings.
impl Scalar for String {}
impl Convert for String {
    type Iter<'a> = std::vec::IntoIter<String>;

    unsafe fn read_at(array: &ArrayView<'_>, offset: isize) -> engine::Result<String> {
        let mut raw = array.raw().with_layout(&[], &[]);
        raw.data = raw.data.wrapping_offset(offset);
        // SAFETY: one of the elements.
        let mut texts = crate::text::read_all(&unsafe { array.with_raw(raw) })?;
        Ok(texts.pop().expect("there is one element"))
    }

    fn read_all(array: &ArrayView<'_>) -> engine::Result<Vec<String>> {
        crate::text::read_all(array)
    }

    fn iterate<'a>(array: &'a ArrayView<'_>) -> engine::Result<Self::Iter<'a>> {
        Ok(crate::text::read_all(array)?.into_iter())
    }
}
