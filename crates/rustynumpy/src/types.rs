//! Questions about dtypes (`numpy/_core/numerictypes.py`, `numpy/_core/getlimits.py`).

use crate::args::{Casting, ListItem, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, IntoDType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dtype::OpType;
use std::fmt;

/// The smallest and the largest number of an integer dtype.
pub(crate) fn integer_limits(dtype: &DType) -> (i128, i128) {
    let bits = 8 * dtype.itemsize() as u32;
    match dtype.kind() {
        Kind::UnsignedInteger => (0, (1 << bits) - 1),
        _ => (-(1 << (bits - 1)), (1 << (bits - 1)) - 1),
    }
}

/// The limits of an integer dtype, from [`np::iinfo`](iinfo).
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub struct IInfo {
    /// The dtype.
    pub dtype: DType,
    /// The number of bits.
    pub bits: usize,
    /// The smallest number.
    pub min: i128,
    /// The largest number.
    pub max: i128,
}

/// The same text as in Python.
impl fmt::Display for IInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let line = "-".repeat(63);
        let IInfo {
            dtype, min, max, ..
        } = self;
        writeln!(f, "Machine parameters for {dtype}\n{line}")?;
        writeln!(f, "min = {min}\nmax = {max}\n{line}")
    }
}

/// `np.iinfo(dtype)`: the limits of an integer dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::iinfo(np::int8)?.max, 127);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is no integer dtype.
#[track_caller]
pub fn iinfo(dtype: impl IntoDType) -> Result<IInfo> {
    let dtype = dtype.into_dtype()?.unwrap_or(crate::float64);
    if !dtype.kind().is_integer() {
        return Err(Error::value(format!(
            "Invalid integer data type '{}'.",
            dtype.kind().letter()
        )))?;
    }
    let (min, max) = integer_limits(&dtype);
    Ok(IInfo {
        bits: 8 * dtype.itemsize(),
        min,
        max,
        dtype,
    })
}

/// The limits of a float dtype, from [`np::finfo`](finfo).
///
/// The numbers are `f64` for all dtypes, which can hold those of the smaller ones exactly.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub struct FInfo {
    /// The dtype. For a complex one, it is that of the real and the imaginary part.
    pub dtype: DType,
    /// The number of bits.
    pub bits: usize,
    /// The distance from 1 to the next larger number.
    pub eps: f64,
    /// The distance from 1 to the next smaller number.
    pub epsneg: f64,
    /// The largest number.
    pub max: f64,
    /// The smallest number, `-max`.
    pub min: f64,
    /// The smallest positive number with full precision.
    pub smallest_normal: f64,
    /// The smallest positive number.
    pub smallest_subnormal: f64,
    /// Another name of `smallest_normal`.
    pub tiny: f64,
    /// How many decimal digits are precise.
    pub precision: i32,
    /// `10 ** -precision`
    pub resolution: f64,
    /// The exponent of `eps`, which is a power of 2.
    pub machep: i32,
    /// The exponent of `epsneg`, which is a power of 2.
    pub negep: i32,
    /// The smallest exponent of a number with full precision.
    pub minexp: i32,
    /// The smallest power of 2 that is too large.
    pub maxexp: i32,
    /// The number of bits of the exponent.
    pub nexp: i32,
    /// The number of bits of the exponent, without the special values.
    pub iexp: i32,
    /// The number of bits of the mantissa.
    pub nmant: i32,
}

/// `np.finfo(dtype)`: the limits of a float or complex dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::finfo(np::float64)?.eps, f64::EPSILON);
/// assert_eq!(np::finfo(np::float16)?.max, 65504.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is no float or complex dtype.
#[track_caller]
pub fn finfo(dtype: impl IntoDType) -> Result<FInfo> {
    let Some(given) = dtype.into_dtype()? else {
        return Err(Error::type_("dtype must not be None"))?;
    };
    let (dtype, nmant, maxexp, precision) = match given.engine().num() {
        engine::TypeNum::FLOAT16 => (crate::float16, 10, 16, 3),
        engine::TypeNum::FLOAT32 | engine::TypeNum::COMPLEX64 => (crate::float32, 23, 128, 6),
        engine::TypeNum::FLOAT64 | engine::TypeNum::COMPLEX128 => (crate::float64, 52, 1024, 15),
        _ => {
            return Err(Error::value(format!(
                "data type {given:?} not compatible with finfo"
            )))?;
        }
    };
    let (minexp, bits) = (2 - maxexp, 8 * dtype.itemsize());
    let eps = 2f64.powi(-nmant);
    // `2 ** maxexp` itself is too large for the largest dtype.
    let max = (2.0 - eps) * 2f64.powi(maxexp - 1);
    // Rounded to the dtype, in which NumPy calculates it.
    let resolution = match nmant {
        10 => crate::math::f16::from_f64(1e-3).to_f64(),
        23 => f64::from(1e-6f32),
        _ => 1e-15,
    };
    let exponents = f64::from(maxexp - minexp);
    Ok(FInfo {
        dtype,
        bits,
        eps,
        epsneg: eps / 2.0,
        max,
        min: -max,
        smallest_normal: 2f64.powi(minexp),
        smallest_subnormal: 2f64.powi(minexp) * eps,
        tiny: 2f64.powi(minexp),
        precision,
        resolution,
        machep: -nmant,
        negep: -nmant - 1,
        minexp,
        maxexp,
        nexp: (exponents + 2.0).log2().ceil() as i32,
        iexp: exponents.log2().ceil() as i32,
        nmant,
    })
}

/// `np.promote_types(type1, type2)`: the smallest dtype that both dtypes can be converted to
/// without losing anything.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::promote_types(np::int32, np::float32)?, np::float64);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such dtype.
#[track_caller]
pub fn promote_types(type1: impl IntoDType, type2: impl IntoDType) -> Result<DType> {
    let type1 = type1.into_dtype()?.unwrap_or(crate::float64);
    let type2 = type2.into_dtype()?.unwrap_or(crate::float64);
    let common = engine::dtype::promote_types(type1.engine(), type2.engine())?;
    Ok(DType::new(common)?)
}

options! {
    /// Options of [`np::can_cast`](crate::can_cast). The kind of conversion can also be given
    /// directly.
    CanCast from value(casting: Casting) {
        /// `casting=`: which conversions are allowed.
        casting: value(Casting) = Casting::Safe;
    }
}

/// `np.can_cast(from, to, casting)`: whether elements may be converted. By default this asks
/// whether nothing can get lost.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::can_cast(np::int32, np::int64, ())?);
/// assert!(!np::can_cast(np::float64, np::float32, ())?);
/// assert!(np::can_cast(np::float64, np::float32, np::Casting::SameKind)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such dtype.
#[track_caller]
pub fn can_cast(
    from: impl IntoDType,
    to: impl IntoDType,
    options: impl Into<CanCast>,
) -> Result<bool> {
    let from = from.into_dtype()?.unwrap_or(crate::float64);
    let to = to.into_dtype()?.unwrap_or(crate::float64);
    let casting = options.into().casting.engine();
    Ok(engine::dtype::can_cast_types(
        from.engine(),
        to.engine(),
        casting,
    ))
}

/// What [`np::result_type`](result_type) looks at: a dtype, the name of one, an array, or a number.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no dtype",
    label = "expected an array, a number, a dtype, or the name of a dtype"
)]
pub trait HasDType {
    #[doc(hidden)]
    fn op_type(&self) -> engine::Result<OpType>;
}

/// The arguments of [`np::result_type`](result_type): a list, or a tuple of up to 8 different things.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a list of arrays and dtypes",
    label = "expected a slice, a `Vec`, an array or a tuple"
)]
pub trait HasDTypes {
    #[doc(hidden)]
    fn op_types(&self) -> engine::Result<Vec<OpType>>;
}

/// `np.result_type(...)`: the dtype of the result of a calculation with these arrays, numbers and
/// dtypes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones(3, np::float32)?;
/// assert_eq!(np::result_type((&a, 2))?, np::float32);
/// assert_eq!(np::result_type((&a, np::int64))?, np::float64);
/// assert_eq!(np::result_type(["i2", "u2"])?, np::int32);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no common dtype.
#[track_caller]
pub fn result_type(arrays_and_dtypes: impl HasDTypes) -> Result<DType> {
    let types = arrays_and_dtypes.op_types()?;
    if types.is_empty() {
        return Err(Error::value("at least one array or dtype is required"))?;
    }
    Ok(DType::new(engine::dtype::result_type(&types)?)?)
}

impl<T: HasDType + ?Sized> HasDType for &T {
    fn op_type(&self) -> engine::Result<OpType> {
        (**self).op_type()
    }
}

impl HasDType for DType {
    fn op_type(&self) -> engine::Result<OpType> {
        Ok(OpType::Concrete(self.engine().clone()))
    }
}

/// The name of a dtype.
impl HasDType for str {
    fn op_type(&self) -> engine::Result<OpType> {
        crate::dtype(self)?.op_type()
    }
}

// Not for everything that is `ArrayLike`, because of strings.
macro_rules! arrays {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> HasDType for $t {
            fn op_type(&self) -> engine::Result<OpType> {
                Ok(calls::op_type(&self.operand()))
            }
        }
    )*};
}

arrays! {
    [] ArrayView<'_>;
    [] Array;
    [] ArrayViewMut<'_>;
    [T: ListItem] [T];
    [T: ListItem] Vec<T>;
    [T: ListItem, const N: usize] [T; N];
    [] i8; [] i16; [] i32; [] i64; [] isize;
    [] u8; [] u16; [] u32; [] u64; [] usize;
    [] f32; [] f64; [] crate::float16; [] crate::complex64; [] crate::complex128;
}

impl<T: HasDType> HasDTypes for [T] {
    fn op_types(&self) -> engine::Result<Vec<OpType>> {
        self.iter().map(T::op_type).collect()
    }
}

macro_rules! lists {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> HasDTypes for $t {
            fn op_types(&self) -> engine::Result<Vec<OpType>> {
                self[..].op_types()
            }
        }
    )*};
}

lists! {
    [T: HasDType] &[T];
    [T: HasDType] Vec<T>;
    [T: HasDType] &Vec<T>;
    [T: HasDType, const N: usize] [T; N];
    [T: HasDType, const N: usize] &[T; N];
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: HasDType),*> HasDTypes for ($($T,)*) {
            fn op_types(&self) -> engine::Result<Vec<OpType>> {
                Ok(vec![$(self.$i.op_type()?),*])
            }
        }
    )*};
}

tuples! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
    (A 0 B 1 C 2 D 3 E 4)
    (A 0 B 1 C 2 D 3 E 4 F 5)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6)
    (A 0 B 1 C 2 D 3 E 4 F 5 G 6 H 7)
}
