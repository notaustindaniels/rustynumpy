//! `a + b` and the other operators of masked arrays. They panic with NumPy's message, since they
//! cannot return an error. The functions with the names of the ufuncs do.

use super::ufunc::{self as masked_ufunc, cannot_divide};
use super::{Argument, MaskedArray, MaskedLike, MaskedValue, fill_values, masks};
use crate::args::{Number, Operand};
use crate::error::unwrap;
use crate::math::{c64, c128, f16};
use crate::ufunc::{self, UFunc};
use crate::{Array, ArrayLike as _, ArrayView, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Casting;
use std::ops::*;

// ---- How they calculate

/// The mask that the result of an operator has if `MaskedArray` does not define it, so that
/// `ndarray` calls the ufunc, and then `__array_wrap__`. Together with it comes where the operands
/// are not in the domain of the ufunc, if they are not everywhere.
fn wrapping_mask(
    ufunc: &UFunc<2, 1>,
    a: &Argument<'_>,
    b: &Argument<'_>,
) -> engine::Result<(Option<Array>, Option<Array>)> {
    let mask = masked_ufunc::either_mask(a, b)?;
    let mask = mask.map(masks::shrunk).transpose()?.flatten();
    if !std::ptr::eq(ufunc, &ufunc::REMAINDER) {
        return Ok((mask, None));
    }
    let is_outside = masked_ufunc::quietly(|| cannot_divide(&a.data(), &b.data()))?;
    let is_outside = masks::shrunk(is_outside)?;
    Ok((masks::union(mask, is_outside.clone())?, is_outside))
}

fn wrapped(ufunc: &UFunc<2, 1>, a: &Argument<'_>, b: &Argument<'_>) -> engine::Result<MaskedArray> {
    let mut result = ufunc::binary(ufunc, a.operand(), b.operand())?;
    let (mask, is_outside) = wrapping_mask(ufunc, a, b)?;
    if let Some(is_outside) = is_outside {
        result = masks::filled(&result, &is_outside, &crate::array(1))?;
    }
    let source = a.source().or(b.source());
    Ok(source
        .expect("one operand is a masked array")
        .derive(result, mask))
}

fn wrapped_unary(ufunc: &UFunc<1, 1>, a: &MaskedArray) -> engine::Result<MaskedArray> {
    let result = ufunc::unary(ufunc, Operand::Borrowed(a.data()))?;
    Ok(a.derive(result, Some(a.full_mask()?)))
}

/// `np.where(mask, a.dtype.type(x), a)`
fn with_number_where(a: Array, mask: &Array, x: i128) -> engine::Result<Array> {
    let number = Operand::Number(Number::Int(x))
        .asarray()
        .astype(a.dtype())?;
    Ok(crate::where_(mask, number, a)?)
}

/// `a += b`, `a -= b` and `a *= b`
pub fn update(
    ufunc: &UFunc<2, 1>,
    a: &mut MaskedArray,
    b: &Argument<'_>,
    neutral: i128,
) -> engine::Result<()> {
    if let Some(mask) = b.mask()
        && (a.known_mask().is_some() || masks::any(mask)?)
    {
        a.with_editable_mask(|known| Ok(ufunc::LOGICAL_OR.update(known, mask, ())?))?;
    }
    let mut other = b.data().to_owned();
    if let Some(mask) = a.known_mask() {
        other = with_number_where(other, mask, neutral)?;
    }
    change(ufunc, a, other)
}

fn change(ufunc: &UFunc<2, 1>, a: &mut MaskedArray, other: Array) -> engine::Result<()> {
    let mut other = Operand::Owned(other.into());
    let data = a.data_mut();
    data.detach(&mut other)?;
    ufunc::update(ufunc, &mut *data.elements_mut()?, other)
}

/// `a /= b` and `a //= b`
fn divide(
    ufunc: &UFunc<2, 1>,
    a: &mut MaskedArray,
    b: &Argument<'_>,
    _: i128,
) -> engine::Result<()> {
    let is_outside = cannot_divide(a.data(), &b.data())?;
    let mut other = b.data().to_owned();
    if is_outside.any_true()? {
        other = with_number_where(other, &is_outside, 1)?;
    }
    let new = masks::union(b.mask().cloned(), Some(is_outside))?.expect("there is one");
    if a.known_mask().is_some() || masks::any(&new)? {
        a.with_editable_mask(|known| Ok(ufunc::LOGICAL_OR.update(known, new, ())?))?;
    }
    if let Some(mask) = a.known_mask() {
        other = with_number_where(other, mask, 1)?;
    }
    change(ufunc, a, other)
}

/// `a **= b`
fn raise(a: &mut MaskedArray, b: &Argument<'_>) -> engine::Result<()> {
    let mut other = b.data().to_owned();
    if let Some(mask) = a.known_mask() {
        other = with_number_where(other, mask, 1)?;
    }
    masked_ufunc::quietly(|| change(&ufunc::POWER, a, other))?;
    let is_invalid = crate::logical_not(crate::isfinite(a.data())?)?;
    if is_invalid.any_true()? {
        let fill_value = a.fill()?;
        calls::copy_to(
            &mut *a.data_mut().elements_mut()?,
            &Operand::Borrowed(&fill_value),
            Casting::SameKind,
            Some(&is_invalid),
        )?;
    }
    let mask = masks::union(a.known_mask().cloned(), b.mask().cloned())?;
    let mask = masks::union(mask, Some(is_invalid))?.map(masks::shrunk);
    a.replace_known_mask(mask.transpose()?.flatten());
    Ok(())
}

/// `a %= b`, `a &= b` and the others that `ndarray` defines
fn update_wrapped(
    ufunc: &UFunc<2, 1>,
    a: &mut MaskedArray,
    b: &Argument<'_>,
    _: i128,
) -> engine::Result<()> {
    let (mask, is_outside) = wrapping_mask(ufunc, &a.argument(), b)?;
    let mut other = b.operand();
    let data = a.data_mut();
    data.detach(&mut other)?;
    ufunc::update(ufunc, &mut *data.elements_mut()?, other)?;
    if let Some(is_outside) = is_outside {
        *data = masks::filled(data, &is_outside, &crate::array(1))?;
    }
    a.replace_known_mask(mask);
    Ok(())
}

/// `_comparison`
fn compared(
    a: &MaskedArray,
    b: &Argument<'_>,
    compare: impl Fn(&Operand<'_>, &Operand<'_>) -> engine::Result<Array>,
    is_equality: bool,
) -> engine::Result<MaskedArray> {
    let other = b.data();
    let has_fields = a.dtype().names().is_some();
    let mask = match (a.known_mask(), b.mask()) {
        (None, None) if !has_fields => None,
        _ => {
            let other_mask = match b.mask() {
                Some(mask) => mask.clone(),
                None => masks::nothing(&other.raw().shape, &a.dtype())?,
            };
            masks::shrunk(masks::either(&a.full_mask()?, &other_mask)?)?
        }
    };
    let (mask, mut result) = match mask {
        Some(mask) if has_fields => {
            let data = calls::broadcast_to(a.data(), &mask.raw().shape)?;
            let filled = fill_values::checked(&b.operand(), &a.dtype())?;
            let data = masks::filled(&data, &mask, &filled)?;
            let result = compare(&Operand::Borrowed(&data), &Operand::Borrowed(&other))?;
            (Some(masks::of_records(&mask)?), result)
        }
        mask => {
            let result = compare(&Operand::Borrowed(a.data()), &Operand::Borrowed(&other))?;
            (mask, result)
        }
    };
    if result.ndim() == 0 {
        return masked_ufunc::single(result, mask);
    }
    if let Some(mask) = &mask
        && is_equality
    {
        let other_mask = match b.mask() {
            Some(mask) => mask.clone(),
            None => masks::nothing(&[], &a.dtype())?,
        };
        let masks = [a.full_mask()?, other_mask];
        let of_masks = compare(&Operand::Borrowed(&masks[0]), &Operand::Borrowed(&masks[1]))?;
        result = crate::where_(mask, of_masks, result)?;
    }
    Ok(a.derive(result, mask))
}

// ---- The operators

// As for ordinary arrays, there is one generic impl for whatever is on the right.

macro_rules! binary {
    ($(
        $Op:ident $op:ident $OpAssign:ident $op_assign:ident $UFUNC:ident $symbol:literal:
        $calculate:path, $update:ident $neutral:literal;
    )*) => {$(
        binary!(@left $Op $op $UFUNC $symbol $calculate: MaskedArray, &MaskedArray);
        binary!(@right $Op $op $UFUNC $calculate: [i64 f64 f16 c64 c128 Array &Array]
            [MaskedArray, &MaskedArray]);
        binary!(@view $Op $op $UFUNC $calculate: MaskedArray, &MaskedArray);

        #[doc = concat!("`a ", $symbol, "= b`: changes the elements that are not masked. The mask \
            grows by that of `b`.")]
        ///
        /// # Panics
        /// If the shape or dtype of the result is not that of the array.
        impl<R: MaskedLike> $OpAssign<R> for MaskedArray {
            #[track_caller]
            fn $op_assign(&mut self, other: R) {
                unwrap($update(&ufunc::$UFUNC, self, &other.argument(), $neutral));
            }
        }
    )*};
    (@left $Op:ident $op:ident $UFUNC:ident $symbol:literal $calculate:path: $($t:ty),*) => {$(
        #[doc = concat!("`a ", $symbol, " b`, element by element.")]
        ///
        /// # Panics
        /// If the shapes do not fit, or there is no such operation for the dtypes.
        impl<R: MaskedLike> $Op<R> for $t {
            type Output = MaskedArray;

            #[track_caller]
            fn $op(self, other: R) -> MaskedArray {
                unwrap($calculate(&ufunc::$UFUNC, &self.argument(), &other.argument()))
            }
        }
    )*};
    (@right $Op:ident $op:ident $UFUNC:ident $calculate:path: [$($t:ty)*] $arrays:tt) => {
        $(binary!(@number $Op $op $UFUNC $calculate: $t, $arrays);)*
    };
    (@number $Op:ident $op:ident $UFUNC:ident $calculate:path: $t:ty, [$($array:ty),*]) => {$(
        impl $Op<$array> for $t {
            type Output = MaskedArray;

            #[track_caller]
            fn $op(self, other: $array) -> MaskedArray {
                unwrap($calculate(&ufunc::$UFUNC, &self.argument(), &other.argument()))
            }
        }
    )*};
    (@view $Op:ident $op:ident $UFUNC:ident $calculate:path: $($array:ty),*) => {$(
        impl $Op<$array> for ArrayView<'_> {
            type Output = MaskedArray;

            #[track_caller]
            fn $op(self, other: $array) -> MaskedArray {
                unwrap($calculate(&ufunc::$UFUNC, &self.argument(), &other.argument()))
            }
        }

        impl $Op<$array> for &ArrayView<'_> {
            type Output = MaskedArray;

            #[track_caller]
            fn $op(self, other: $array) -> MaskedArray {
                unwrap($calculate(&ufunc::$UFUNC, &self.argument(), &other.argument()))
            }
        }
    )*};
}

binary! {
    Add add AddAssign add_assign ADD "+": masked_ufunc::binary, update 0;
    Sub sub SubAssign sub_assign SUBTRACT "-": masked_ufunc::binary, update 0;
    Mul mul MulAssign mul_assign MULTIPLY "*": masked_ufunc::binary, update 1;
    Div div DivAssign div_assign DIVIDE "/": masked_ufunc::quotient, divide 1;
    Rem rem RemAssign rem_assign REMAINDER "%": wrapped, update_wrapped 0;
    BitAnd bitand BitAndAssign bitand_assign BITWISE_AND "&": wrapped, update_wrapped 0;
    BitOr bitor BitOrAssign bitor_assign BITWISE_OR "|": wrapped, update_wrapped 0;
    BitXor bitxor BitXorAssign bitxor_assign BITWISE_XOR "^": wrapped, update_wrapped 0;
    Shl shl ShlAssign shl_assign LEFT_SHIFT "<<": wrapped, update_wrapped 0;
    Shr shr ShrAssign shr_assign RIGHT_SHIFT ">>": wrapped, update_wrapped 0;
}

macro_rules! unary {
    ($($Op:ident $op:ident $UFUNC:ident $doc:literal: $($t:ty),*;)*) => {$($(
        #[doc = $doc]
        ///
        /// # Panics
        /// If there is no such operation for the dtype.
        impl $Op for $t {
            type Output = MaskedArray;

            #[track_caller]
            fn $op(self) -> MaskedArray {
                unwrap(wrapped_unary(&ufunc::$UFUNC, &self))
            }
        }
    )*)*};
}

unary! {
    Neg neg NEGATIVE "`-a`, element by element.": MaskedArray, &MaskedArray;
    Not not INVERT "`~a`, element by element: the opposite of booleans, and all bits of integers inverted.":
        MaskedArray, &MaskedArray;
}

macro_rules! comparisons {
    ($($name:ident $symbol:literal $of_equality:literal $compare:expr;)*) => {
        /// # Operators of Python
        ///
        /// Rust has no operators for these, or they cannot return an array. Like the other
        /// operators, these methods return an array, and panic if that is not possible. The
        /// functions of [`np::ma`](crate::ma) with the same names return a `Result`.
        ///
        /// ```
        /// # use rustynumpy as np;
        /// let m = np::ma::array([1.0, -2.0, 3.0], [false, false, true])?;
        /// assert_eq!(m.abs().greater(1.5), [Some(false), Some(true), None]);
        /// assert_eq!(m.pow(2), [Some(1.0), Some(4.0), None]);
        /// # Ok::<(), np::Error>(())
        /// ```
        impl MaskedArray {$(
            #[doc = concat!("`", $symbol, "`, element by element. The result is masked where one of \
                the elements is.")]
            ///
            /// # Panics
            /// If the shapes do not fit, or the elements cannot be compared.
            #[track_caller]
            pub fn $name(&self, other: impl MaskedValue) -> MaskedArray {
                unwrap(compared(self, &other.masked_value(), $compare, $of_equality))
            }
        )*}
    };
}

comparisons! {
    equal "a == b" true |a, b| calls::equal(a, b, true);
    not_equal "a != b" true |a, b| calls::equal(a, b, false);
    less "a < b" false |a, b| ufunc::binary(&ufunc::LESS, a.operand(), b.operand());
    less_equal "a <= b" false |a, b| ufunc::binary(&ufunc::LESS_EQUAL, a.operand(), b.operand());
    greater "a > b" false |a, b| ufunc::binary(&ufunc::GREATER, a.operand(), b.operand());
    greater_equal "a >= b" false
        |a, b| ufunc::binary(&ufunc::GREATER_EQUAL, a.operand(), b.operand());
}

impl MaskedArray {
    /// `a ** b`, element by element. Results that are NaN or infinite are masked.
    ///
    /// # Panics
    /// If the shapes do not fit, or there is no such operation for the dtypes.
    #[track_caller]
    pub fn pow(&self, other: impl MaskedLike) -> MaskedArray {
        unwrap(masked_ufunc::power(&self.argument(), &other.argument()))
    }

    /// `a **= b`: changes the elements that are not masked. Results that are NaN or infinite
    /// become the fill value, and are masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([4.0, -4.0], ())?;
    /// m.pow_assign(0.5);
    /// assert_eq!(m, [Some(2.0), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Panics
    /// If the shape or dtype of the result is not that of the array.
    #[track_caller]
    pub fn pow_assign(&mut self, other: impl MaskedLike) {
        unwrap(raise(self, &other.argument()));
    }

    /// `a // b`, element by element. If `b` is 0, the result is masked.
    ///
    /// # Panics
    /// If the shapes do not fit, or there is no such operation for the dtypes.
    #[track_caller]
    pub fn floor_divide(&self, other: impl MaskedLike) -> MaskedArray {
        let (a, b) = (self.argument(), other.argument());
        unwrap(masked_ufunc::quotient(&ufunc::FLOOR_DIVIDE, &a, &b))
    }

    /// `a //= b`: changes the elements that are not masked. Where `b` is 0, they are masked.
    ///
    /// # Panics
    /// If the shape or dtype of the result is not that of the array.
    #[track_caller]
    pub fn floor_divide_assign(&mut self, other: impl MaskedLike) {
        unwrap(divide(&ufunc::FLOOR_DIVIDE, self, &other.argument(), 1));
    }

    /// `abs(a)`, element by element.
    ///
    /// # Panics
    /// If there is no such operation for the dtype.
    #[track_caller]
    pub fn abs(&self) -> MaskedArray {
        unwrap(wrapped_unary(&ufunc::ABSOLUTE, self))
    }
}
