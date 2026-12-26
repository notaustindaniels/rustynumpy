//! Operators and comparisons of masked arrays (`MaskedArray.__add__` and its neighbours in
//! `ma/core.py`).

use std::ops::*;

use rustynumpy_core::create::{self, ArrayOpts, Nested};
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::{NdArray, Result, bail, c64, c128, ufuncs, warnings};

use super::args::{any_true, data_of, type_name, viewed};
use super::ufuncs as masked;
use super::wrap::apply;
use crate::array::check_fill_value;
use crate::masks::{Mask, MaskOrOpts, is_structured, mask_or_with};
use crate::{MASKED, MaArg, MaskedArray, MaskedValue};

/// The result of an operator as an array.
#[track_caller]
fn must(result: Result<MaskedValue>) -> MaskedArray {
    match result.and_then(MaskedValue::into_array) {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

#[track_caller]
fn must_work(result: Result<()>) {
    if let Err(e) = result {
        panic!("{e}");
    }
}

macro_rules! binary {
    ($($Op:ident $op:ident, $OpAssign:ident $op_assign:ident $in_place:ident, |$a:ident, $b:ident| $call:expr;)*) => {$(
        /// Panics where NumPy raises an exception.
        impl<R: Into<MaArg>> $Op<R> for &MaskedArray {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self, rhs: R) -> MaskedArray {
                let ($a, $b): (MaArg, MaArg) = (self.into(), rhs.into());
                must($call)
            }
        }
        /// Panics where NumPy raises an exception.
        impl<R: Into<MaArg>> $Op<R> for MaskedArray {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self, rhs: R) -> MaskedArray {
                (&self).$op(rhs)
            }
        }
        /// Panics where NumPy raises an exception.
        impl<R: Into<MaArg>> $OpAssign<R> for MaskedArray {
            #[track_caller]
            fn $op_assign(&mut self, rhs: R) {
                must_work(self.$in_place(rhs))
            }
        }
        binary!(@left $Op $op |$a, $b| $call; bool, i64, f64, c64, c128, &NdArray, NdArray);
    )*};
    (@left $Op:ident $op:ident |$a:ident, $b:ident| $call:expr; $($t:ty),*) => {$(
        impl $Op<&MaskedArray> for $t {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self, rhs: &MaskedArray) -> MaskedArray {
                let ($a, $b): (MaArg, MaArg) = (self.into(), rhs.into());
                must($call)
            }
        }
        impl $Op<MaskedArray> for $t {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self, rhs: MaskedArray) -> MaskedArray {
                self.$op(&rhs)
            }
        }
    )*};
}
// `%`, `&`, `|`, `^` and the shifts are NumPy's ufuncs, not those of `numpy.ma`.
binary! {
    Add add, AddAssign add_assign iadd, |a, b| masked::ADD.call(a, b);
    Sub sub, SubAssign sub_assign isub, |a, b| masked::SUBTRACT.call(a, b);
    Mul mul, MulAssign mul_assign imul, |a, b| masked::MULTIPLY.call(a, b);
    Div div, DivAssign div_assign itruediv, |a, b| masked::DIVIDE.call(a, b);
    Rem rem, RemAssign rem_assign imod, |a, b| apply(&ufuncs::REMAINDER, &[a, b]);
    BitAnd bitand, BitAndAssign bitand_assign iand, |a, b| apply(&ufuncs::BITWISE_AND, &[a, b]);
    BitOr bitor, BitOrAssign bitor_assign ior, |a, b| apply(&ufuncs::BITWISE_OR, &[a, b]);
    BitXor bitxor, BitXorAssign bitxor_assign ixor, |a, b| apply(&ufuncs::BITWISE_XOR, &[a, b]);
    Shl shl, ShlAssign shl_assign ilshift, |a, b| apply(&ufuncs::LEFT_SHIFT, &[a, b]);
    Shr shr, ShrAssign shr_assign irshift, |a, b| apply(&ufuncs::RIGHT_SHIFT, &[a, b]);
}

macro_rules! unary {
    ($($Op:ident $op:ident $UFUNC:ident;)*) => {$(
        /// Panics where NumPy raises an exception.
        impl $Op for &MaskedArray {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self) -> MaskedArray {
                must(apply(&ufuncs::$UFUNC, &[self.into()]))
            }
        }
        /// Panics where NumPy raises an exception.
        impl $Op for MaskedArray {
            type Output = MaskedArray;
            #[track_caller]
            fn $op(self) -> MaskedArray {
                (&self).$op()
            }
        }
    )*};
}
unary! {
    Neg neg NEGATIVE;
    Not not INVERT;
}

macro_rules! comparisons {
    ($($(#[$doc:meta])* $method:ident $op:ident;)*) => {
        impl MaskedArray {$(
            $(#[$doc])*
            pub fn $method(&self, other: impl Into<MaArg>) -> Result<MaskedValue> {
                self.rich_compare(other, CmpOp::$op)
            }
        )*}
    };
}
comparisons! {
    /// `x == other` for all elements: see [`MaskedArray::rich_compare`].
    eq Eq;
    /// `x != other` for all elements.
    ne Ne;
    /// `x < other` for all elements.
    lt Lt;
    /// `x <= other` for all elements.
    le Le;
    /// `x > other` for all elements.
    gt Gt;
    /// `x >= other` for all elements.
    ge Ge;
}

fn symbol(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Eq => "==",
        CmpOp::Ne => "!=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
    }
}

/// The comparison that gives the same with exchanged operands.
fn reflected(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        op => op,
    }
}

impl MaskedArray {
    /// Compare elementwise, as the operators `==`, `<`, ... of Python do.
    ///
    /// The result is masked where one of the arrays is. Below the mask, `==` tells whether both
    /// are. Structured arrays only know `==` and `!=`: masked fields count as equal, and
    /// a record is masked if all its fields are.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([1, 2, 3], [false, true, false])?;
    /// let same = x.eq([1, 2, 4])?.into_array()?;
    /// assert_eq!(same.compressed()?.to_vec::<bool>()?, [true, false]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn rich_compare(&self, other: impl Into<MaArg>, op: CmpOp) -> Result<MaskedValue> {
        let other = other.into();
        if other.is_masked_constant() {
            // Python asks the constant first, as its type is derived from that of `self`.
            return compare(&MASKED.to_array(), &self.into(), reflected(op));
        }
        compare(self, &other, op)
    }

    /// The conjugate of complex numbers, and the array itself for all other dtypes
    /// (`x.conjugate()`).
    pub fn conjugate(&self) -> Result<MaskedValue> {
        if matches!(self.dtype().kind(), 'c' | 'O') {
            return apply(&ufuncs::CONJUGATE, &[self.into()]);
        }
        if !matches!(self.dtype().kind(), 'b' | 'i' | 'u' | 'f') {
            bail!(Type, "cannot conjugate non-numeric dtype");
        }
        Ok(self.clone().into())
    }

    /// The real part (`x.real`). The data is a view, the mask a copy, and the fill value the
    /// default.
    pub fn real(&self) -> Result<MaskedArray> {
        self.part(self.data().real()?)
    }

    /// The imaginary part (`x.imag`): see [`MaskedArray::real`]. Numbers that are not complex have
    /// zeros.
    pub fn imag(&self) -> Result<MaskedArray> {
        self.part(self.data().imag()?)
    }

    fn part(&self, data: NdArray) -> Result<MaskedArray> {
        let mut out = MaskedArray::from_ndarray(data)?;
        out.set_mask(self.mask())?;
        Ok(out)
    }

    /// The only element as a number (`float(x)`): NaN with a warning if it is masked.
    pub fn to_f64(&self) -> Result<f64> {
        if self.only_element_masked()? {
            warnings::warn(
                warnings::Category::User,
                "Warning: converting a masked element to nan.",
            )?;
            return Ok(f64::NAN);
        }
        self.converted("f8")?.item()
    }

    /// The only element as an integer (`int(x)`), rounded towards zero. A masked one is a
    /// `MaskError`.
    pub fn to_i64(&self) -> Result<i64> {
        if self.only_element_masked()? {
            bail!(Mask, "Cannot convert masked element to a Python int.");
        }
        self.converted("i8")?.item()
    }

    fn only_element_masked(&self) -> Result<bool> {
        if self.size() > 1 {
            bail!(Type, "Only length-1 arrays can be converted to Python scalars");
        }
        if self.size() == 0 && !self.mask().is_nomask() {
            bail!(
                Value,
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check \
                 that an array is not empty."
            );
        }
        any_true(self.mask())
    }

    /// `x.item()` on its way to a type of Python.
    fn converted(&self, dtype: &str) -> Result<NdArray> {
        if self.size() == 0 {
            bail!(Value, "can only convert an array of size 1 to a Python scalar");
        }
        let item = Nested::Values(NdArray::from_scalar(&self.data().to_scalar()?));
        let opts = ArrayOpts { dtype: Some(dtype.parse()?), ..Default::default() };
        create::array_with(item, &opts)
    }
}

/// `MaskedArray._comparison`
fn compare(x: &MaskedArray, other: &MaArg, op: CmpOp) -> Result<MaskedValue> {
    let equality = matches!(op, CmpOp::Eq | CmpOp::Ne);
    let (smask, mut omask) = (x.mask().clone(), other.mask());
    // The result must not share the mask of `x`, which `mask_or` returns for `x == x`.
    let own = if omask.is_nomask() { smask.clone() } else { smask.map(|m| m.copy())? };
    let mut mask = mask_or_with(&own, &omask, &MaskOrOpts { copy: true, ..Default::default() })?;
    let odata = data_of(other)?;
    let mut sdata = x.data().clone();
    if let Mask::Array(m) = &mask
        && is_structured(m.dtype())
    {
        if !equality {
            return not_implemented(x, other, op);
        }
        let shape = rustynumpy_core::array::broadcast(&[x.shape(), odata.shape()])?;
        let mut all = MaskedArray::finalize(sdata.broadcast_to(&shape)?, x)?;
        all.set_raw_mask(mask.clone());
        sdata = all.filled(&odata)?;
        let trues = create::ones((), m.dtype())?;
        if omask.is_nomask() {
            omask = create::zeros((), m.dtype())?.into();
        }
        mask = m.rich_compare(&trues.into(), CmpOp::Eq)?.into();
    }
    let mut check = sdata.rich_compare(&(&odata).into(), op)?;
    if check.ndim() == 0 {
        return Ok(if any_true(&mask)? { MaskedValue::Masked } else { MaskedValue::Value(check) });
    }
    if let Mask::Array(m) = &mask {
        if equality {
            // Below the mask: do the masks agree?
            let plain = |m: &Mask| match m {
                Mask::NoMask => NdArray::from_elem(false),
                Mask::Array(m) => m.clone(),
            };
            let masks = plain(&smask).rich_compare(&plain(&omask).into(), op)?;
            check = rustynumpy_core::index::funcs::where_(m, masks, check)?;
        }
        if m.shape() != check.shape() {
            mask = m.broadcast_to(check.shape())?.copy()?.into();
        }
    }
    let mut out = MaskedArray::wrap(check, mask, x)?;
    if let Some(fill) = out.raw_fill_value().cloned() {
        out.set_raw_fill_value(Some(check_fill_value(Some(&fill.into()), out.dtype())?));
    }
    Ok(out.into())
}

/// What Python does after `MaskedArray.__lt__` for records: ask the other operand.
fn not_implemented(x: &MaskedArray, other: &MaArg, op: CmpOp) -> Result<MaskedValue> {
    if let MaArg::Nested(Nested::Array(a) | Nested::Scalars(a)) = other {
        return viewed(a.rich_compare(&x.data().into(), reflected(op))?);
    }
    bail!(
        Type,
        "'{}' not supported between instances of 'MaskedArray' and '{}'",
        symbol(op),
        type_name(other, false)
    )
}
