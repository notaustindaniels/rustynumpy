//! `a + b` and the other operators. They panic with NumPy's message, since they cannot return
//! an error. The functions with the names of the ufuncs do.

use super::{Array, ArrayView, ArrayViewMut, Elements};
use crate::args::{Operand, Value};
use crate::error::unwrap;
use crate::math::{c64, c128, f16};
use crate::ufunc::{self, UFunc};
use crate::{ArrayLike, calls};
use rustynumpy_core as engine;
use std::ops::*;

// One generic impl for whatever is on the right, or else the type of a literal there would be
// ambiguous. The same goes for numbers on the left: there must be only one integer type and one
// type of floats that a literal can have. With `f32`, `(2.0 * &a).sum(())` would not compile
// anymore. `tests/inference.rs` has examples of what has to work.
//
// There is no operator for a single `bool`, which `a == b` is: `mask & (a == b)` has to be an
// error, since it means something else in Python.

macro_rules! binary {
    ($($Op:ident $op:ident $OpAssign:ident $op_assign:ident $UFUNC:ident $symbol:literal;)*) => {$(
        binary!(@view $Op $op $UFUNC $symbol: Array, ArrayView<'_>);
        binary!(@reference $Op $op $UFUNC $symbol: Array, ArrayView<'_>, ArrayViewMut<'_>);
        binary!(@number $Op $op $UFUNC: [i64 f64 f16 c64 c128]
            [Array, &Array, ArrayView<'_>, &ArrayView<'_>, &ArrayViewMut<'_>]);

        #[doc = concat!("`a ", $symbol, "= b`: changes the elements.")]
        ///
        /// # Panics
        /// If the shape or dtype of the result is not that of the array.
        impl<R: ArrayLike> $OpAssign<R> for Array {
            #[track_caller]
            fn $op_assign(&mut self, mut other: R) {
                unwrap(assign(&ufunc::$UFUNC, self, other.take_operand()));
            }
        }

        #[doc = concat!("`a ", $symbol, "= b`: changes the elements.")]
        ///
        /// # Panics
        /// If the shape or dtype of the result is not that of the array.
        impl<R: ArrayLike> $OpAssign<R> for Elements<'_> {
            #[track_caller]
            fn $op_assign(&mut self, mut other: R) {
                unwrap(ufunc::update(&ufunc::$UFUNC, self, other.take_operand()));
            }
        }

        #[doc = concat!("`a ", $symbol, "= b`: changes the elements.")]
        ///
        /// # Panics
        /// If the shape or dtype of the result is not that of the array.
        impl<R: ArrayLike> $OpAssign<R> for ArrayViewMut<'_> {
            #[track_caller]
            fn $op_assign(&mut self, mut other: R) {
                unwrap(ufunc::update(&ufunc::$UFUNC, self, other.take_operand()));
            }
        }
    )*};
    (@view $Op:ident $op:ident $UFUNC:ident $symbol:literal: $($t:ty),*) => {$(
        #[doc = concat!("`a ", $symbol, " b`, element by element.")]
        ///
        /// # Panics
        /// If the shapes do not fit, or there is no such operation for the dtypes.
        impl<R: ArrayLike> $Op<R> for $t {
            type Output = Array;

            #[track_caller]
            fn $op(mut self, mut other: R) -> Array {
                let (a, b) = (self.take_operand(), other.take_operand());
                unwrap(ufunc::binary(&ufunc::$UFUNC, a, b))
            }
        }
    )*};
    (@reference $Op:ident $op:ident $UFUNC:ident $symbol:literal: $($t:ty),*) => {$(
        #[doc = concat!("`&a ", $symbol, " b`, element by element.")]
        ///
        /// # Panics
        /// If the shapes do not fit, or there is no such operation for the dtypes.
        impl<R: ArrayLike> $Op<R> for &$t {
            type Output = Array;

            #[track_caller]
            fn $op(self, mut other: R) -> Array {
                unwrap(ufunc::binary(&ufunc::$UFUNC, self.operand(), other.take_operand()))
            }
        }
    )*};
    (@number $Op:ident $op:ident $UFUNC:ident: [$($t:ty)*] $arrays:tt) => {
        $(binary!(@left $Op $op $UFUNC: $t, $arrays);)*
    };
    (@left $Op:ident $op:ident $UFUNC:ident: $t:ty, [$($array:ty),*]) => {$(
        impl $Op<$array> for $t {
            type Output = Array;

            #[track_caller]
            fn $op(self, mut other: $array) -> Array {
                unwrap(ufunc::binary(&ufunc::$UFUNC, self.operand(), other.take_operand()))
            }
        }
    )*};
}

/// `a op= x`
fn assign(ufunc: &UFunc<2, 1>, array: &mut Array, mut x: Operand<'_>) -> engine::Result<()> {
    array.detach(&mut x)?;
    ufunc::update(ufunc, &mut *array.0.elements_mut()?, x)
}

binary! {
    Add add AddAssign add_assign ADD "+";
    Sub sub SubAssign sub_assign SUBTRACT "-";
    Mul mul MulAssign mul_assign MULTIPLY "*";
    Div div DivAssign div_assign DIVIDE "/";
    Rem rem RemAssign rem_assign REMAINDER "%";
    BitAnd bitand BitAndAssign bitand_assign BITWISE_AND "&";
    BitOr bitor BitOrAssign bitor_assign BITWISE_OR "|";
    BitXor bitxor BitXorAssign bitxor_assign BITWISE_XOR "^";
    Shl shl ShlAssign shl_assign LEFT_SHIFT "<<";
    Shr shr ShrAssign shr_assign RIGHT_SHIFT ">>";
}

macro_rules! unary {
    ($($Op:ident $op:ident $UFUNC:ident $doc:literal;)*) => {$(
        unary!(@view $Op $op $UFUNC $doc: Array, ArrayView<'_>);
        unary!(@reference $Op $op $UFUNC $doc: Array, ArrayView<'_>, ArrayViewMut<'_>);
    )*};
    (@view $Op:ident $op:ident $UFUNC:ident $doc:literal: $($t:ty),*) => {$(
        #[doc = $doc]
        ///
        /// # Panics
        /// If there is no such operation for the dtype.
        impl $Op for $t {
            type Output = Array;

            #[track_caller]
            fn $op(mut self) -> Array {
                unwrap(ufunc::unary(&ufunc::$UFUNC, self.take_operand()))
            }
        }
    )*};
    (@reference $Op:ident $op:ident $UFUNC:ident $doc:literal: $($t:ty),*) => {$(
        #[doc = $doc]
        ///
        /// # Panics
        /// If there is no such operation for the dtype.
        impl $Op for &$t {
            type Output = Array;

            #[track_caller]
            fn $op(self) -> Array {
                unwrap(ufunc::unary(&ufunc::$UFUNC, self.operand()))
            }
        }
    )*};
}

unary! {
    Neg neg NEGATIVE "`-a`, element by element.";
    Not not INVERT "`~a`, element by element: the opposite of booleans, and all bits of integers inverted.";
}

/// # Operators of Python
///
/// Rust has no operators for these, or they cannot return an array. Like the other operators,
/// these methods return an array, and panic if that is not possible. The functions with the
/// same names return a `Result`.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array([1.0, -2.0, 3.0]);
/// let is_large = x.abs().greater(1.5) & x.less(3);
/// assert_eq!(is_large, [false, true, false]);
/// assert_eq!(x.pow(2) - x.matmul(&x), [-13.0, -10.0, -5.0]);
/// ```
impl ArrayView<'_> {
    /// `a == b`, element by element. The operator `==` compares whole arrays.
    ///
    /// Elements that cannot be compared, like strings and numbers, are not equal. Structured
    /// arrays are compared field by field.
    ///
    /// # Panics
    /// If the shapes do not fit.
    #[track_caller]
    pub fn equal(&self, other: impl Value) -> Array {
        unwrap(calls::equal(&self.operand(), &other.value(), true))
    }

    /// `a != b`, element by element: the opposite of [`equal`](Self::equal).
    ///
    /// # Panics
    /// If the shapes do not fit.
    #[track_caller]
    pub fn not_equal(&self, other: impl Value) -> Array {
        unwrap(calls::equal(&self.operand(), &other.value(), false))
    }
}

macro_rules! methods {
    ($($name:ident $UFUNC:ident $symbol:literal;)*) => {
        impl ArrayView<'_> {$(
            #[doc = concat!("`", $symbol, "`, element by element.")]
            ///
            /// # Panics
            /// If the shapes do not fit, or there is no such operation for the dtypes.
            #[track_caller]
            pub fn $name(&self, mut other: impl ArrayLike) -> Array {
                unwrap(ufunc::binary(&ufunc::$UFUNC, self.operand(), other.take_operand()))
            }
        )*}
    };
}

methods! {
    less LESS "a < b";
    less_equal LESS_EQUAL "a <= b";
    greater GREATER "a > b";
    greater_equal GREATER_EQUAL "a >= b";
    pow POWER "a ** b";
    floor_divide FLOOR_DIVIDE "a // b";
}

impl ArrayView<'_> {
    /// `a @ b`: the product of matrices, or of vectors. See [`np::matmul`](crate::matmul).
    ///
    /// # Panics
    /// If the shapes do not fit, or there is no such operation for the dtypes.
    #[track_caller]
    pub fn matmul(&self, other: impl ArrayLike) -> Array {
        unwrap(ufunc::binary(
            &ufunc::MATMUL,
            self.operand(),
            other.operand(),
        ))
    }

    /// `abs(a)`, element by element.
    ///
    /// # Panics
    /// If there is no such operation for the dtype.
    #[track_caller]
    pub fn abs(&self) -> Array {
        unwrap(ufunc::unary(&ufunc::ABSOLUTE, self.operand()))
    }
}

macro_rules! equality {
    ($($t:ty)*) => {$(
        /// `np.array_equal(a, b)`: whether two arrays have the same shape and equal elements.
        /// The dtypes may differ.
        ///
        /// To compare element by element, use [`equal`](ArrayView::equal).
        ///
        /// ```
        /// # use rustynumpy as np;
        /// let a = np::array([1, 2]);
        /// assert_eq!(a, [1.0, 2.0]);
        /// assert_ne!(a, 1);
        /// assert_eq!(a.equal(1), [true, false]);
        /// ```
        ///
        /// This is only possible with an array on the left side. The result is a single `bool`,
        /// which functions do not accept as an array, so that `a == b` cannot be mistaken for
        /// a mask.
        impl<R: Value + ?Sized> PartialEq<R> for $t {
            fn eq(&self, other: &R) -> bool {
                // What cannot be compared is not equal.
                calls::array_equal(&self.operand(), &other.value()).unwrap_or(false)
            }
        }
    )*};
}
equality!(Array ArrayView<'_> ArrayViewMut<'_>);
