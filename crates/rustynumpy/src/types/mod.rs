//! Questions about dtypes and the types of elements (`numpy/_core/numerictypes.py`,
//! `numpy/lib/_type_check_impl.py`, `numpy/_core/getlimits.py`).

mod digits;
mod kinds;
mod limits;
mod values;

pub use digits::*;
pub use kinds::*;
pub use limits::*;
pub use values::*;

pub(crate) use limits::integer_limits;

use crate::args::{Casting, ListItem, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, IntoDType, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dtype::OpType;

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
