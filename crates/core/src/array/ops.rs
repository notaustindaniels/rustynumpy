//! Operators on arrays, with NumPy's meaning: elementwise, with broadcasting and
//! type promotion.
//!
//! Operators cannot return a `Result`, so they panic where NumPy would raise. Use
//! the functions in [`umath`] to handle errors. `a += b` writes into the memory
//! of `a`, like in Python, and all views of it see the change.

use std::ops::*;

use super::NdArray;
use crate::args::Casting;
use crate::element::{c64, c128};
use crate::error::Result;
use crate::operand::Operand;
use crate::ufunc::{UFunc, UFuncOpts};
use crate::umath::{self, ufuncs};

#[track_caller]
fn must<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

/// `a op= b`: the result has to fit into `a`.
#[track_caller]
fn in_place(ufunc: &UFunc, a: &NdArray, b: Operand) {
    let out = smallvec::smallvec![Some(a.clone())];
    let opts = UFuncOpts { out, casting: Casting::SameKind, ..Default::default() };
    must(ufunc.call_with(&[a.into(), b], &opts));
}

macro_rules! binary {
    ($($Op:ident $op:ident, $OpAssign:ident $op_assign:ident, $name:ident $UFUNC:ident;)*) => {$(
        impl<R: Into<Operand>> $Op<R> for &NdArray {
            type Output = NdArray;
            #[track_caller]
            fn $op(self, rhs: R) -> NdArray {
                must(umath::$name(self, rhs))
            }
        }
        impl<R: Into<Operand>> $Op<R> for NdArray {
            type Output = NdArray;
            #[track_caller]
            fn $op(self, rhs: R) -> NdArray {
                must(umath::$name(self, rhs))
            }
        }
        impl<R: Into<Operand>> $OpAssign<R> for NdArray {
            #[track_caller]
            fn $op_assign(&mut self, rhs: R) {
                in_place(&ufuncs::$UFUNC, self, rhs.into())
            }
        }
        // Integer literals are `i64` here because it is the only integer type.
        binary!(@left $Op $op $name bool i64 f64 c64 c128);
    )*};
    (@left $Op:ident $op:ident $name:ident $($t:ty)*) => {$(
        impl $Op<&NdArray> for $t {
            type Output = NdArray;
            #[track_caller]
            fn $op(self, rhs: &NdArray) -> NdArray {
                must(umath::$name(self, rhs))
            }
        }
        impl $Op<NdArray> for $t {
            type Output = NdArray;
            #[track_caller]
            fn $op(self, rhs: NdArray) -> NdArray {
                must(umath::$name(self, rhs))
            }
        }
    )*};
}
binary! {
    Add add, AddAssign add_assign, add ADD;
    Sub sub, SubAssign sub_assign, subtract SUBTRACT;
    Mul mul, MulAssign mul_assign, multiply MULTIPLY;
    Div div, DivAssign div_assign, divide DIVIDE;
    Rem rem, RemAssign rem_assign, remainder REMAINDER;
    BitAnd bitand, BitAndAssign bitand_assign, bitwise_and BITWISE_AND;
    BitOr bitor, BitOrAssign bitor_assign, bitwise_or BITWISE_OR;
    BitXor bitxor, BitXorAssign bitxor_assign, bitwise_xor BITWISE_XOR;
    Shl shl, ShlAssign shl_assign, left_shift LEFT_SHIFT;
    Shr shr, ShrAssign shr_assign, right_shift RIGHT_SHIFT;
}

macro_rules! unary {
    ($($Op:ident $op:ident $name:ident;)*) => {$(
        impl $Op for &NdArray {
            type Output = NdArray;
            #[track_caller]
            fn $op(self) -> NdArray {
                must(umath::$name(self))
            }
        }
        impl $Op for NdArray {
            type Output = NdArray;
            #[track_caller]
            fn $op(self) -> NdArray {
                must(umath::$name(self))
            }
        }
    )*};
}
unary! {
    Neg neg negative;
    Not not invert;
}

macro_rules! comparisons {
    ($($(#[$doc:meta])* $method:ident $name:ident;)*) => {
        impl NdArray {$(
            $(#[$doc])*
            pub fn $method(&self, other: impl Into<Operand>) -> Result<NdArray> {
                umath::$name(self, other)
            }
        )*}
    };
}
comparisons! {
    /// Elementwise `a == b`.
    eq equal;
    /// Elementwise `a != b`.
    ne not_equal;
    /// Elementwise `a < b`.
    lt less;
    /// Elementwise `a <= b`.
    le less_equal;
    /// Elementwise `a > b`.
    gt greater;
    /// Elementwise `a >= b`.
    ge greater_equal;
}
