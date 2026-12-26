//! Values that the recursions of `*val` calculate with: numbers and arrays, or whole series, since
//! `numpy.polynomial` converts a series to another basis by evaluating it at a series (`convert`
//! in `_polybase.py`).

use rustynumpy_core::{Operand, Result, bail};

use crate::basis::Basis;
use crate::number;
use crate::ops::{BinaryOp, Other};
use crate::series::Series;

/// A number, an array, or a series of the basis `K`.
///
/// The methods are Python's operators. They take `&Num`, and numbers like `2` or `0.5`, which have
/// no dtype.
#[derive(Clone, Debug)]
pub enum Num<K: Basis> {
    /// A number or an array of numbers.
    Value(Operand),
    /// A series, which makes the result one too.
    Series(Box<Series<K>>),
}

impl<K: Basis> From<&Num<K>> for Num<K> {
    fn from(v: &Num<K>) -> Num<K> {
        v.clone()
    }
}
impl<K: Basis> From<Series<K>> for Num<K> {
    fn from(v: Series<K>) -> Num<K> {
        Num::Series(Box::new(v))
    }
}
macro_rules! from_numbers {
    ($($t:ty),*) => {$(
        impl<K: Basis> From<$t> for Num<K> {
            fn from(v: $t) -> Num<K> { Num::Value(v.into()) }
        }
    )*};
}
from_numbers!(i32, i64, usize, isize, f64, Operand);

impl<K: Basis> Num<K> {
    fn apply(
        &self,
        other: Num<K>,
        values: fn(&Operand, &Operand) -> Result<Operand>,
        op: BinaryOp,
    ) -> Result<Num<K>> {
        Ok(match (self, &other) {
            (Num::Value(a), Num::Value(b)) => Num::Value(values(a, b)?),
            (Num::Series(a), Num::Series(b)) => a.binary(op, &**b, false)?.into(),
            (Num::Series(a), Num::Value(b)) => a.binary(op, Other::of_value(b)?, false)?.into(),
            (Num::Value(a), Num::Series(b)) => b.binary(op, Other::of_value(a)?, true)?.into(),
        })
    }
    /// `self + other`
    pub fn add(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::add, BinaryOp::Add)
    }
    /// `self - other`
    pub fn sub(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::subtract, BinaryOp::Sub)
    }
    /// `self * other`
    pub fn mul(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::multiply, BinaryOp::Mul)
    }
    /// `self / other`
    pub fn div(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        Ok(match (self, other.into()) {
            (Num::Value(a), Num::Value(b)) => Num::Value(number::divide(a, &b)?),
            (Num::Series(a), Num::Value(b)) => a.truediv(b)?.into(),
            (_, Num::Series(_)) => bail!(Type, "a series cannot be a divisor"),
        })
    }
}
