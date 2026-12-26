//! `sum`, `mean`, `std`, `min`, `argmax`, `cumsum`, `round`, `trace`,
//! `allclose`, ... (`_methods.py`, `calculation.c`, `fromnumeric.py`, `numeric.py`)
//!
//! Every function exists as a method of [`NdArray`](crate::NdArray) and, under NumPy's name,
//! as a free function. The short form uses the defaults of NumPy; the form ending in `_with`
//! takes the keyword arguments. Results without dimensions are arrays without dimensions.

mod arg;
mod closeness;
mod cumulative;
mod moments;
mod reduce;
mod rounding;
#[cfg(test)]
mod tests;

pub use crate::ufunc::Initial;
pub use arg::{ArgmaxOpts, argmax, argmax_with, argmin, argmin_with};
pub use closeness::{
    ArrayEqualOpts, IscloseOpts, allclose, allclose_with, array_equal, array_equal_with,
    array_equiv, isclose, isclose_with,
};
pub use cumulative::{
    CumsumOpts, CumulativeSumOpts, cumprod, cumprod_with, cumsum, cumsum_with, cumulative_prod,
    cumulative_prod_with, cumulative_sum, cumulative_sum_with,
};
pub use moments::{MeanOpts, VarOpts, mean, mean_with, std, std_with, var, var_with};
pub use reduce::{
    AnyOpts, MaxOpts, PtpOpts, SumOpts, all, all_with, amax, amax_with, amin, amin_with, any,
    any_with, max, max_with, min, min_with, prod, prod_with, ptp, ptp_with, sum, sum_with,
};
#[doc(hidden)]
pub use rounding::power_of_ten;
pub use rounding::{
    RoundOpts, TraceOpts, around, around_with, round, round_with, trace, trace_with,
};

use num_bigint::BigInt;

use crate::args::{Axis, normalize_axis_index};
use crate::array::NdArray;
use crate::create::{Nested, asarray};
use crate::dtype::{DType, TypeArg, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::object::runtime;
use crate::operand::{Operand, WeakScalar};

/// The array and the axis to work on for functions that take one axis and flatten the array
/// if that is `None` (`PyArray_CheckAxis`).
fn check_axis(a: &NdArray, axis: &Axis) -> Result<(NdArray, usize)> {
    match axis {
        Axis::None if a.ndim() == 1 => Ok((a.clone(), 0)),
        Axis::None => Ok((a.ravel()?, 0)),
        Axis::One(axis) if a.ndim() == 0 => Ok((a.ravel()?, normalize_axis_index(*axis, 1, None)?)),
        _ => Ok((a.clone(), axis.single(a.ndim())?)),
    }
}

/// `dtype=` where only its type number counts: neither byte order nor unit matter. Ufuncs refuse
/// instances of new dtypes like `StringDType`, though.
fn type_number_only(dtype: &Option<TypeArg>) -> Option<TypeArg> {
    dtype.as_ref().map(|dtype| match dtype {
        dtype if !dtype.class().is_legacy() => dtype.clone(),
        dtype => TypeArg::Class(dtype.class()),
    })
}

/// A result without dimensions as Python code sees it: objects and variable-width strings are
/// returned as they are, and everything else as a NumPy scalar.
enum Single {
    Numpy(NdArray),
    Bool(bool),
    /// `int`, `float` or `complex`.
    Number(WeakScalar),
    /// Any other object, in the array that a ufunc makes of it.
    Other(NdArray),
}

impl Single {
    fn new(result: NdArray) -> Result<Single> {
        if !matches!(result.dtype().num(), TypeNum::Object | TypeNum::VString) {
            return Ok(Single::Numpy(result));
        }
        let rt = runtime();
        // SAFETY: the element of an array without dimensions.
        let object = unsafe { rt.load(result.dtype(), result.data_ptr())? };
        let convert = |dtype: DType| -> Result<NdArray> {
            let a = NdArray::zeros((), dtype)?;
            // SAFETY: the only element of a new array, which holds no reference.
            unsafe { rt.store(&object, a.dtype(), a.data_ptr())? };
            Ok(a)
        };
        let name = rt.type_name(&object);
        Ok(match name.as_str() {
            "bool" => Single::Bool(convert(DType::BOOL)?.item()?),
            "int" => match convert(DType::I64) {
                Ok(a) => Single::Number(WeakScalar::Int(a.item::<i64>()?.into())),
                Err(e) if e.kind() == ErrorKind::Overflow => {
                    match rt.str(&object)?.parse::<BigInt>() {
                        Ok(v) => Single::Number(WeakScalar::Int(v.into())),
                        Err(_) => Single::Other(asarray(object)?),
                    }
                }
                Err(e) => return Err(e),
            },
            "float" => Single::Number(WeakScalar::Float(convert(DType::F64)?.item()?)),
            "complex" => Single::Number(WeakScalar::Complex(convert(DType::C128)?.item()?)),
            name => match name.strip_prefix("numpy.").map(str::parse::<DType>) {
                Some(Ok(dtype)) if dtype.num().is_number() => Single::Numpy(convert(dtype)?),
                _ => Single::Other(asarray(Nested::from_object(&object)?)?),
            },
        })
    }

    /// The array that `np.asarray` makes of it.
    fn into_array(self) -> Result<NdArray> {
        match self {
            Single::Numpy(a) | Single::Other(a) => Ok(a),
            Single::Bool(v) => Ok(NdArray::from_elem(v)),
            Single::Number(v) => asarray(v),
        }
    }

    /// The operand that a ufunc gets.
    fn into_operand(self) -> Operand {
        match self {
            Single::Numpy(a) | Single::Other(a) => a.into(),
            Single::Bool(v) => NdArray::from_elem(v).into(),
            Single::Number(v) => Operand::Weak(v),
        }
    }
}

/// A free function for every method: `sum(&a, axis)` is `a.sum(axis)`.
macro_rules! free_functions {
    ($($(#[$doc:meta])* $name:ident $name_with:ident ($($arg:ident: $t:ty),*) $Opts:ty;)*) => {$(
        $(#[$doc])*
        pub fn $name(a: &NdArray $(, $arg: $t)*) -> Result<NdArray> {
            a.$name($($arg),*)
        }
        #[doc = concat!("[`", stringify!($name), "`] with keyword arguments.")]
        pub fn $name_with(a: &NdArray $(, $arg: $t)*, opts: &$Opts) -> Result<NdArray> {
            a.$name_with($($arg,)* opts)
        }
    )*};
}
use free_functions;
