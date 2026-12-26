//! Values that the recursions of `*val` calculate with: numbers and arrays, or whole series, since
//! `numpy.polynomial` converts a series to another basis by evaluating it at a series (`convert`
//! in `_polybase.py`).

use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{NdArray, Operand, Result, bail, ufuncs};

use crate::basis::Basis;
use crate::number;
use crate::ops::BinaryOp;
use crate::series::Series;

/// A number, an array, or a series of the basis `K`.
///
/// The methods are Python's operators. They take `&Num`, and numbers like `2` or `0.5`, which have
/// no dtype.
#[derive(Clone, Debug)]
pub enum Num<K: Basis> {
    /// A number or an array of numbers.
    Value(Operand),
    /// An array for certain. One without axes is no scalar here: ufuncs calculate with it, which
    /// report other floating point errors than scalars do. The results are values again.
    Array(NdArray),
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
        ufunc: &UFunc,
        op: BinaryOp,
    ) -> Result<Num<K>> {
        if let Some(r) = self.by_ufunc(&other, ufunc)? {
            return Ok(r);
        }
        Ok(match (self, &other) {
            (Num::Value(a), Num::Value(b)) => Num::Value(values(a, b)?),
            (Num::Series(a), Num::Series(b)) => a.binary(op, &**b, false)?.into(),
            (Num::Series(a), Num::Value(b)) => a.binary(op, b.clone(), false)?.into(),
            (Num::Value(a), Num::Series(b)) => b.binary(op, a.clone(), true)?.into(),
            (Num::Array(_), _) | (_, Num::Array(_)) => bail!(Type, "a series has no arrays as points"),
        })
    }
    /// The result if one operand is an array for certain, and none a series.
    fn by_ufunc(&self, other: &Num<K>, ufunc: &UFunc) -> Result<Option<Num<K>>> {
        let (a, b) = match (self, other) {
            (Num::Array(a), Num::Array(b)) => (a.into(), b.into()),
            (Num::Array(a), Num::Value(b)) => (a.into(), b.clone()),
            (Num::Value(a), Num::Array(b)) => (a.clone(), b.into()),
            _ => return Ok(None),
        };
        Ok(Some(Num::Value(number::settle(ufunc.call([a, b])?)?)))
    }
    /// `self + other`
    pub fn add(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::add, &ufuncs::ADD, BinaryOp::Add)
    }
    /// `self - other`
    pub fn sub(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::subtract, &ufuncs::SUBTRACT, BinaryOp::Sub)
    }
    /// `self * other`
    pub fn mul(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        self.apply(other.into(), number::multiply, &ufuncs::MULTIPLY, BinaryOp::Mul)
    }
    /// `self / other`
    pub fn div(&self, other: impl Into<Num<K>>) -> Result<Num<K>> {
        let other = other.into();
        if let Some(r) = self.by_ufunc(&other, &ufuncs::DIVIDE)? {
            return Ok(r);
        }
        Ok(match (self, other) {
            (Num::Value(a), Num::Value(b)) => Num::Value(number::divide(a, &b)?),
            (Num::Series(a), Num::Value(b)) => a.truediv(b)?.into(),
            (Num::Array(_), _) | (_, Num::Array(_) | Num::Series(_)) => bail!(Type, "a series cannot be a divisor"),
        })
    }
}
