//! Operations that write to the array itself (`MaskedArray.__iadd__` and its neighbours in
//! `ma/core.py`).

use rustynumpy_core::create::{self, ArrayOpts};
use rustynumpy_core::index::funcs::where_;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{DType, NdArray, Operand, Result, ufuncs, umath};

use super::args::{MaOut, any, copy_where, data_of, not, quietly};
use super::domain::Domain;
use super::wrap::{MaUFuncOpts, call_ufunc};
use crate::masks::{Mask, mask_or, none_like, or_into};
use crate::{MaArg, MaskedArray, MaskedValue};

/// `dtype.type(value)`: a scalar of NumPy that changes no element of an operand.
fn neutral(dtype: &DType, value: i64) -> Result<NdArray> {
    // Text gets as long as the number; dates have no unit.
    let dtype = match dtype.kind() {
        'S' => DType::bytes(1),
        'U' => DType::str_(1),
        'm' => "m8".parse()?,
        'M' => "M8".parse()?,
        _ => dtype.clone(),
    };
    create::array_with(value, &ArrayOpts { dtype: Some(dtype), ..Default::default() })
}

/// `np.where(mask, dtype.type(value), other)`: nothing happens to masked elements.
fn neutral_where(mask: &Mask, value: i64, other: NdArray) -> Result<NdArray> {
    let neutral = neutral(other.dtype(), value)?;
    match mask {
        Mask::NoMask => where_(false, neutral, other),
        Mask::Array(m) => where_(m, neutral, other),
    }
}

macro_rules! by_ufunc {
    ($($name:ident $UFUNC:ident $doc:literal;)*) => {
        /// The operations behind `x %= 2` and similar operators, for which NumPy uses its ufuncs:
        /// see [`call_ufunc`](super::call_ufunc). They change the data also where it is masked.
        impl MaskedArray {$(
            #[doc = $doc]
            pub fn $name(&mut self, other: impl Into<MaArg>) -> Result<()> {
                self.assign_ufunc(&ufuncs::$UFUNC, other.into())
            }
        )*}
    };
}
by_ufunc! {
    imod REMAINDER "`x %= other`. The mask only covers zeros in `other` for integers.";
    iand BITWISE_AND "`x &= other`";
    ior BITWISE_OR "`x |= other`";
    ixor BITWISE_XOR "`x ^= other`";
    ilshift LEFT_SHIFT "`x <<= other`";
    irshift RIGHT_SHIFT "`x >>= other`";
}

/// `x += other` and so on, with errors in place of panics.
///
/// Elements that are masked, in `x` or in `other`, keep their data. If the operation fails, the
/// mask may have changed already, as in NumPy.
impl MaskedArray {
    /// `x += other`
    pub fn iadd(&mut self, other: impl Into<MaArg>) -> Result<()> {
        self.combine(&ufuncs::ADD, 0, &other.into())
    }
    /// `x -= other`
    pub fn isub(&mut self, other: impl Into<MaArg>) -> Result<()> {
        self.combine(&ufuncs::SUBTRACT, 0, &other.into())
    }
    /// `x *= other`
    pub fn imul(&mut self, other: impl Into<MaArg>) -> Result<()> {
        self.combine(&ufuncs::MULTIPLY, 1, &other.into())
    }
    /// `x /= other`. Quotients by zero are masked. Fails for integers, as the result has to fit
    /// the dtype.
    pub fn itruediv(&mut self, other: impl Into<MaArg>) -> Result<()> {
        self.divide_by(&ufuncs::DIVIDE, &other.into())
    }
    /// `x //= other`. Quotients by zero are masked.
    pub fn ifloordiv(&mut self, other: impl Into<MaArg>) -> Result<()> {
        self.divide_by(&ufuncs::FLOOR_DIVIDE, &other.into())
    }

    /// `x **= other`. Elements without a finite result are masked and get the fill value.
    pub fn ipow(&mut self, other: impl Into<MaArg>) -> Result<()> {
        let other = other.into();
        let exponent = neutral_where(self.mask(), 1, data_of(&other)?)?;
        quietly(|| self.write(&ufuncs::POWER, exponent))?;
        let invalid = not(&umath::isfinite(self.data())?)?;
        if any(&invalid)? {
            match self.mask() {
                Mask::Array(m) => or_into(m, &invalid)?,
                Mask::NoMask => self.set_raw_mask(invalid.clone()),
            }
            copy_where(self.data(), self.fill_value()?, &invalid)?;
        }
        let new = mask_or(other.mask(), invalid)?;
        self.set_raw_mask(mask_or(self.mask(), new)?);
        Ok(())
    }

    fn write(&self, ufunc: &UFunc, other: NdArray) -> Result<()> {
        ufunc.call_into([self.data().into(), Operand::from(other)], self.data())
    }

    fn combine(&mut self, ufunc: &UFunc, value: i64, other: &MaArg) -> Result<()> {
        if let Mask::Array(m) = other.mask() {
            if self.mask().is_nomask() && any(&m)? {
                self.set_raw_mask(none_like(self.data())?);
            }
            if let Mask::Array(own) = self.mask() {
                ufuncs::ADD.call_into([own.into(), m.into()], own)?;
            }
        }
        let other = neutral_where(self.mask(), value, data_of(other)?)?;
        self.write(ufunc, other)
    }

    fn divide_by(&mut self, ufunc: &UFunc, other: &MaArg) -> Result<()> {
        let mut data = data_of(other)?;
        let outside = Domain::SafeDivide.excludes(&[self.data(), &data])?;
        let new = mask_or(other.mask(), &outside)?;
        if any(&outside)? {
            data = neutral_where(&outside.into(), 1, data)?;
        }
        if let Mask::Array(new) = new {
            match self.mask() {
                Mask::NoMask => self.set_raw_mask(new.copy()?),
                Mask::Array(own) => or_into(own, &new)?,
            }
        }
        let data = neutral_where(self.mask(), 1, data)?;
        self.write(ufunc, data)
    }

    fn assign_ufunc(&mut self, ufunc: &UFunc, other: MaArg) -> Result<()> {
        let opts = MaUFuncOpts { out: Some(MaOut::from(&*self)), ..Default::default() };
        let mut results = call_ufunc(ufunc, &[(&*self).into(), other], &opts)?;
        if let Some(MaskedValue::Array(result)) = results.pop() {
            *self = result;
        }
        Ok(())
    }
}
