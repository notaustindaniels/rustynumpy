//! The operator `**` of arrays (`array_power`, `array_inplace_power` and
//! `fast_scalar_power` in `multiarray/number.c`).

use crate::array::NdArray;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::operand::{Operand, WeakScalar};
use crate::ufunc::UFunc;
use crate::umath::{self, ufuncs};

/// The function that takes the place of `power` for a plain number as exponent.
fn short_cut(a: &NdArray, exponent: &Operand) -> Option<&'static UFunc> {
    let num = a.dtype().num();
    let inexact = num.is_float() || num.is_complex();
    match exponent {
        Operand::Weak(WeakScalar::Int(n)) => match n.as_i64() {
            Some(2) if num != TypeNum::Object => Some(&ufuncs::SQUARE),
            Some(-1) if inexact => Some(&ufuncs::RECIPROCAL),
            _ => None,
        },
        Operand::Weak(WeakScalar::Float(0.5)) if inexact => Some(&ufuncs::SQRT),
        _ => None,
    }
}

impl NdArray {
    /// `a ** exponent` as Python's operator computes it.
    ///
    /// This is [`power`](umath::power), except for three plain numbers: `a ** 2` is
    /// `square(a)`, and for floating point and complex arrays `a ** -1` is `reciprocal(a)`
    /// and `a ** 0.5` is `sqrt(a)`. Their results can differ from those of `power` in the
    /// last bits, and their errors and warnings name these functions.
    ///
    /// Integers to negative integer powers are a `ValueError`.
    pub fn pow(&self, exponent: impl Into<Operand>) -> Result<NdArray> {
        let exponent = exponent.into();
        match short_cut(self, &exponent) {
            Some(ufunc) => ufunc.call([self.into()]),
            None => umath::power(self, exponent),
        }
    }

    /// `a **= exponent`: [`pow`](NdArray::pow) that writes into the memory of the array. The
    /// result has to fit into it.
    pub fn pow_assign(&self, exponent: impl Into<Operand>) -> Result<()> {
        let exponent = exponent.into();
        match short_cut(self, &exponent) {
            Some(ufunc) => ufunc.call_into([self.into()], self),
            None => ufuncs::POWER.call_into([self.into(), exponent], self),
        }
    }
}
