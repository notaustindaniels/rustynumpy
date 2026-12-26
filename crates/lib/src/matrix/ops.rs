use std::ops::*;

use rustynumpy_core::linear::products::dot;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{NdArray, Operand, Result, c64, c128, ufuncs, umath};
use rustynumpy_linalg::basic::matrix_power;

use super::{Matrix, MatrixArg, asmatrix};

impl Matrix {
    /// `m * other`: the matrix product, or the product of all elements with a number. One
    /// dimension counts as a row.
    pub fn try_mul(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        let other = other.into();
        let other: Operand =
            if other.is_scalar() { other.into_operand()? } else { asmatrix(other)?.0.into() };
        Matrix::from_array(dot(&self.0, other)?)
    }

    /// `other * m`: the matrix product, or the product of all elements with a number.
    pub fn try_rmul(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        let other = other.into();
        if other.is_numpy_scalar() {
            // These do not leave the product to the matrix. Unlike `dot`, a ufunc makes negative
            // zeros and reports floating point errors under the name "multiply".
            return self.reflected(&ufuncs::MULTIPLY, other);
        }
        Matrix::from_array(dot(other.into_operand()?, &self.0)?)
    }

    /// `m *= other`: the elements of the product replace those of the matrix.
    pub fn try_mul_assign(&self, other: impl Into<MatrixArg>) -> Result<()> {
        self.assign_all(self.try_mul(other)?)
    }

    /// `m ** n`: the power of a square matrix. For negative `n` it is that of the inverse.
    ///
    /// ```
    /// use rustynumpy_lib::matrix::matrix;
    /// assert_eq!(matrix("1 1; 0 1")?.pow(5)?.to_string(), "[[1 5]\n [0 1]]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn pow(&self, n: impl Into<PyInt>) -> Result<Matrix> {
        matrix_power(&self.0, n).map(Matrix)
    }

    /// `m **= n`: the elements of the power replace those of the matrix.
    pub fn pow_assign(&self, n: impl Into<PyInt>) -> Result<()> {
        self.assign_all(self.pow(n)?)
    }

    /// `m @ other`, which is like `*`, but does not take plain numbers.
    pub fn matmul(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        self.elementwise(&ufuncs::MATMUL, other)
    }

    /// `other @ m`
    pub fn rmatmul(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        self.reflected(&ufuncs::MATMUL, other)
    }

    /// `m // other`
    pub fn floor_divide(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        self.elementwise(&ufuncs::FLOOR_DIVIDE, other)
    }

    /// `other // m`
    pub fn rfloor_divide(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
        self.reflected(&ufuncs::FLOOR_DIVIDE, other)
    }

    /// `divmod(m, other)`
    pub fn divmod(&self, other: impl Into<MatrixArg>) -> Result<(Matrix, Matrix)> {
        let (q, r) = umath::divmod(&self.0, other.into().into_operand()?)?;
        Ok((Matrix::from_array(q)?, Matrix::from_array(r)?))
    }

    /// `divmod(other, m)`
    pub fn rdivmod(&self, other: impl Into<MatrixArg>) -> Result<(Matrix, Matrix)> {
        let (q, r) = umath::divmod(other.into().into_operand()?, &self.0)?;
        Ok((Matrix::from_array(q)?, Matrix::from_array(r)?))
    }

    /// `-m`
    pub fn try_neg(&self) -> Result<Matrix> {
        umath::negative(&self.0).map(Matrix)
    }

    /// `~m`
    pub fn try_not(&self) -> Result<Matrix> {
        umath::invert(&self.0).map(Matrix)
    }

    /// `abs(m)`
    pub fn abs(&self) -> Result<Matrix> {
        umath::absolute(&self.0).map(Matrix)
    }

    /// The result of a ufunc for the matrix and another operand.
    fn elementwise(&self, ufunc: &UFunc, other: impl Into<MatrixArg>) -> Result<Matrix> {
        Matrix::from_array(ufunc.call([(&self.0).into(), other.into().into_operand()?])?)
    }

    fn reflected(&self, ufunc: &UFunc, other: impl Into<MatrixArg>) -> Result<Matrix> {
        Matrix::from_array(ufunc.call([other.into().into_operand()?, (&self.0).into()])?)
    }

    fn compare(&self, op: CmpOp, other: impl Into<MatrixArg>) -> Result<Matrix> {
        Matrix::from_array(self.0.rich_compare(&other.into().into_operand()?, op)?)
    }
}

macro_rules! comparisons {
    ($($(#[$doc:meta])* $method:ident $op:ident;)*) => {
        impl Matrix {$(
            $(#[$doc])*
            pub fn $method(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
                self.compare(CmpOp::$op, other)
            }
        )*}
    };
}
comparisons! {
    /// Elementwise `m == other`.
    eq Eq;
    /// Elementwise `m != other`.
    ne Ne;
    /// Elementwise `m < other`.
    lt Lt;
    /// Elementwise `m <= other`.
    le Le;
    /// Elementwise `m > other`.
    gt Gt;
    /// Elementwise `m >= other`.
    ge Ge;
}

#[track_caller]
fn must<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

/// The operators of `Matrix` with everything, and of numbers and arrays with a matrix.
macro_rules! operators {
    ($($Op:ident $op:ident $method:ident $reflected:ident;)*) => {$(
        impl<R: Into<MatrixArg>> $Op<R> for &Matrix {
            type Output = Matrix;
            #[track_caller]
            fn $op(self, rhs: R) -> Matrix {
                must(self.$method(rhs))
            }
        }
        impl<R: Into<MatrixArg>> $Op<R> for Matrix {
            type Output = Matrix;
            #[track_caller]
            fn $op(self, rhs: R) -> Matrix {
                must(self.$method(rhs))
            }
        }
        operators!(@left $Op $op $reflected bool i64 f64 c64 c128 NdArray &NdArray);
    )*};
    (@left $Op:ident $op:ident $reflected:ident $($t:ty)*) => {$(
        impl $Op<&Matrix> for $t {
            type Output = Matrix;
            #[track_caller]
            fn $op(self, rhs: &Matrix) -> Matrix {
                must(rhs.$reflected(self))
            }
        }
        impl $Op<Matrix> for $t {
            type Output = Matrix;
            #[track_caller]
            fn $op(self, rhs: Matrix) -> Matrix {
                must(rhs.$reflected(self))
            }
        }
    )*};
}
operators!(Mul mul try_mul try_rmul;);

impl<R: Into<MatrixArg>> MulAssign<R> for Matrix {
    #[track_caller]
    fn mul_assign(&mut self, rhs: R) {
        must(self.try_mul_assign(rhs))
    }
}

/// The operators that work elementwise.
macro_rules! elementwise {
    ($($Op:ident $op:ident, $OpAssign:ident $op_assign:ident,
       $method:ident $reflected:ident $in_place:ident, $UFUNC:ident $symbol:literal;)*) => {
        impl Matrix {$(
            #[doc = concat!("Elementwise `m ", $symbol, " other`.")]
            pub fn $method(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
                self.elementwise(&ufuncs::$UFUNC, other)
            }

            #[doc = concat!("Elementwise `other ", $symbol, " m`.")]
            pub fn $reflected(&self, other: impl Into<MatrixArg>) -> Result<Matrix> {
                self.reflected(&ufuncs::$UFUNC, other)
            }

            #[doc = concat!("Elementwise `m ", $symbol, "= other`.")]
            pub fn $in_place(&self, other: impl Into<MatrixArg>) -> Result<()> {
                ufuncs::$UFUNC
                    .call_into([(&self.0).into(), other.into().into_operand()?], &self.0)
            }
        )*}
        operators! {$($Op $op $method $reflected;)*}
        $(
            impl<R: Into<MatrixArg>> $OpAssign<R> for Matrix {
                #[track_caller]
                fn $op_assign(&mut self, rhs: R) {
                    must(self.$in_place(rhs))
                }
            }
        )*
    };
}
elementwise! {
    Add add, AddAssign add_assign, try_add try_radd try_add_assign, ADD "+";
    Sub sub, SubAssign sub_assign, try_sub try_rsub try_sub_assign, SUBTRACT "-";
    Div div, DivAssign div_assign, try_div try_rdiv try_div_assign, DIVIDE "/";
    Rem rem, RemAssign rem_assign, try_rem try_rrem try_rem_assign, REMAINDER "%";
    BitAnd bitand, BitAndAssign bitand_assign,
        try_bitand try_rbitand try_bitand_assign, BITWISE_AND "&";
    BitOr bitor, BitOrAssign bitor_assign, try_bitor try_rbitor try_bitor_assign, BITWISE_OR "|";
    BitXor bitxor, BitXorAssign bitxor_assign,
        try_bitxor try_rbitxor try_bitxor_assign, BITWISE_XOR "^";
    Shl shl, ShlAssign shl_assign, try_shl try_rshl try_shl_assign, LEFT_SHIFT "<<";
    Shr shr, ShrAssign shr_assign, try_shr try_rshr try_shr_assign, RIGHT_SHIFT ">>";
}

macro_rules! unary {
    ($($Op:ident $op:ident $method:ident;)*) => {$(
        impl $Op for &Matrix {
            type Output = Matrix;
            #[track_caller]
            fn $op(self) -> Matrix {
                must(self.$method())
            }
        }
        impl $Op for Matrix {
            type Output = Matrix;
            #[track_caller]
            fn $op(self) -> Matrix {
                must(self.$method())
            }
        }
    )*};
}
unary! {
    Neg neg try_neg;
    Not not try_not;
}
