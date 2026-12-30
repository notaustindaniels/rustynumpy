//! The interface between arrays and their text form.

use super::dtype::{DType, Number};
use super::{array_repr, array_str, print_options};
use rnp_math::{Complex, f16};
use std::borrow::Cow;
use std::fmt;

/// An element of an array, or the field of one.
#[derive(Clone, Debug, PartialEq)]
pub enum Element<'a> {
    Bool(bool),
    /// An element of any signed integer dtype.
    Int(i64),
    /// An element of any unsigned integer dtype.
    UInt(u64),
    Float16(f16),
    Float32(f32),
    Float64(f64),
    LongDouble(rnp_math::LongDouble),
    Complex64(Complex<f32>),
    Complex128(Complex<f64>),
    CLongDouble(rnp_math::CLongDouble),
    /// An element of an `S` dtype.  Trailing NULs are ignored.
    Bytes(Cow<'a, [u8]>),
    /// An element of a `U` dtype as code points.  Trailing NULs are ignored.
    Str(Cow<'a, [u32]>),
    /// An element of a `V` dtype without fields.
    Void(Cow<'a, [u8]>),
    /// An element of an `M8` dtype.
    Datetime {
        /// The stored number.  The smallest one stands for NaT.
        value: i64,
        /// What `np.datetime_as_string` returns, e.g. `2000-01-01T12:00`.
        iso: Cow<'a, str>,
    },
    /// An element of an `m8` dtype.  The smallest number stands for NaT.
    Timedelta(i64),
    /// An element of `StringDType`.  Missing strings are an [`Element::Object`].
    String(Cow<'a, str>),
    /// A Python object, the `na_object` of a `StringDType`, or an element of a dtype
    /// that NumPy does not know.
    Object {
        /// The text to print: `repr` for objects, `str` for other dtypes.
        repr: Cow<'a, str>,
        /// What [`array_str`] prints for an array without dimensions, usually `str` of
        /// the object.  Not used otherwise.
        str: Cow<'a, str>,
        /// Whether the object is a Python list, which is printed as `list([...])`
        /// except in subarrays.  NumPy treats lists, tuples and arrays that are
        /// elements of a subarray like further dimensions of it.  To get the same
        /// output for the latter two, `repr` has to be the text of a list.
        is_list: bool,
    },
}

/// An array that can be printed.
///
/// The functions that print arrays panic if [`PrintableArray::element`] returns another
/// variant than the dtype calls for.
pub trait PrintableArray {
    /// The size of each dimension.
    fn shape(&self) -> &[usize];

    /// The type of the elements.
    fn dtype(&self) -> &DType;

    /// The element at the given position.
    ///
    /// If the dtype has no fields, `index` has one valid index per dimension, `fields`
    /// is empty, and the variant of the result has to match the dtype.
    ///
    /// Otherwise a single field of an element is asked for.  `fields` lists the
    /// numbers of the fields to go through, starting with the outermost.  If fields
    /// are subarrays, their indices follow after the ones of the array.
    /// [`DType::locate`] translates this to an offset.
    fn element(&self, index: &[usize], fields: &[usize]) -> Element<'_>;
}

impl<A: PrintableArray + ?Sized> PrintableArray for &A {
    fn shape(&self) -> &[usize] {
        (**self).shape()
    }

    fn dtype(&self) -> &DType {
        (**self).dtype()
    }

    fn element(&self, index: &[usize], fields: &[usize]) -> Element<'_> {
        (**self).element(index, fields)
    }
}

/// Implements [`fmt::Display`] for an array: `str(array)`.
///
/// Uses the current [`print_options`].  A precision in the format string, as in
/// `{:.3}`, takes precedence over the one in the options, and a plus sign over the
/// `sign` option.
pub fn fmt_str<A: PrintableArray + ?Sized>(array: &A, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&array_str(array, &options_for(f)).map_err(|_| fmt::Error)?)
}

/// Implements [`fmt::Debug`] for an array: `repr(array)`.  See [`fmt_str`].
pub fn fmt_repr<A: PrintableArray + ?Sized>(array: &A, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&array_repr(array, &options_for(f)).map_err(|_| fmt::Error)?)
}

fn options_for(f: &fmt::Formatter<'_>) -> std::rc::Rc<super::PrintOptions> {
    let mut options = print_options();
    if f.precision().is_some() || f.sign_plus() {
        let options = std::rc::Rc::make_mut(&mut options);
        if let Some(precision) = f.precision() {
            options.precision = precision;
        }
        if f.sign_plus() {
            options.sign = super::Sign::Plus;
        }
    }
    options
}

/// The types that [`SliceArray`] can print.
pub trait PrintableElement {
    /// The corresponding dtype for all elements of a slice.
    fn dtype(elements: &[Self]) -> DType
    where
        Self: Sized;

    /// Converts a value.
    fn to_element(&self) -> Element<'_>;
}

macro_rules! printable_number {
    ($($type:ty => $number:ident, |$x:ident| $element:expr;)*) => {
        $(impl PrintableElement for $type {
            fn dtype(_: &[$type]) -> DType {
                DType::from(Number::$number)
            }

            fn to_element(&self) -> Element<'_> {
                let $x = *self;
                $element
            }
        })*
    };
}

printable_number! {
    bool => Bool, |x| Element::Bool(x);
    i8 => Int8, |x| Element::Int(x.into());
    i16 => Int16, |x| Element::Int(x.into());
    i32 => Int32, |x| Element::Int(x.into());
    i64 => Int64, |x| Element::Int(x);
    u8 => UInt8, |x| Element::UInt(x.into());
    u16 => UInt16, |x| Element::UInt(x.into());
    u32 => UInt32, |x| Element::UInt(x.into());
    u64 => UInt64, |x| Element::UInt(x);
    f16 => Float16, |x| Element::Float16(x);
    f32 => Float32, |x| Element::Float32(x);
    f64 => Float64, |x| Element::Float64(x);
    Complex<f32> => Complex64, |x| Element::Complex64(x);
    Complex<f64> => Complex128, |x| Element::Complex128(x);
}

rnp_math::extended_only! {
    printable_number! {
        rnp_math::LongDouble => LongDouble, |x| Element::LongDouble(x);
        rnp_math::CLongDouble => CLongDouble, |x| Element::CLongDouble(x);
    }
}

/// Strings print like the elements of a `U` array.
impl PrintableElement for &str {
    fn dtype(elements: &[&str]) -> DType {
        let len = elements
            .iter()
            .map(|text| text.trim_end_matches('\0').chars().count())
            .max();
        // NumPy has no empty strings.
        DType::Str {
            len: len.unwrap_or(1).max(1),
            swapped: false,
        }
    }

    fn to_element(&self) -> Element<'_> {
        Element::Str(self.chars().map(u32::from).collect())
    }
}

/// A slice that prints like a NumPy array with the same elements in C order.
///
/// ```
/// use rnp_format::arrayprint::SliceArray;
/// let array = SliceArray::new(&[1.0, 0.5, 2.25, 1e3], &[2, 2]).unwrap();
/// assert_eq!(array.to_string(), "[[1.00e+00 5.00e-01]\n [2.25e+00 1.00e+03]]");
/// assert_eq!(format!("{:?}", SliceArray::from(&[1u8, 20])), "array([ 1, 20], dtype=uint8)");
/// ```
#[derive(Clone)]
pub struct SliceArray<'a, T> {
    elements: &'a [T],
    shape: Vec<usize>,
    dtype: DType,
}

impl<'a, T: PrintableElement> SliceArray<'a, T> {
    /// Returns `None` if the shape does not match the number of elements.
    pub fn new(elements: &'a [T], shape: &[usize]) -> Option<SliceArray<'a, T>> {
        let size = shape
            .iter()
            .try_fold(1usize, |size, &n| size.checked_mul(n));
        // The product of dimensions that include a zero cannot overflow for NumPy.
        let size = if shape.contains(&0) { Some(0) } else { size };
        (size == Some(elements.len())).then(|| SliceArray {
            elements,
            shape: shape.to_vec(),
            dtype: T::dtype(elements),
        })
    }
}

/// A one-dimensional array.
impl<'a, T: PrintableElement, S: AsRef<[T]> + ?Sized> From<&'a S> for SliceArray<'a, T> {
    fn from(elements: &'a S) -> SliceArray<'a, T> {
        let elements = elements.as_ref();
        SliceArray {
            elements,
            shape: vec![elements.len()],
            dtype: T::dtype(elements),
        }
    }
}

impl<T: PrintableElement> PrintableArray for SliceArray<'_, T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn element(&self, index: &[usize], _: &[usize]) -> Element<'_> {
        let position = self
            .shape
            .iter()
            .zip(index)
            .fold(0, |position, (n, i)| position * n + i);
        self.elements[position].to_element()
    }
}

/// `str(array)` with the current [`print_options`].
impl<T: PrintableElement> fmt::Display for SliceArray<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_str(self, f)
    }
}

/// `repr(array)` with the current [`print_options`].
impl<T: PrintableElement> fmt::Debug for SliceArray<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_repr(self, f)
    }
}
