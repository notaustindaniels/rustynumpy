//! The ufuncs of the main module, as functions and as objects.

use crate::error::Result;
use crate::ufunc::UFunc;
use crate::{Array, ArrayLike, Value};

macro_rules! ufuncs {
    ($(
        $nin:tt $nout:tt $NAME:ident $name:ident $(of $what:ident)? $(aka $($alias:ident)+)?:
        $doc:literal;
    )*) => {
        /// The objects.
        pub mod objects {
            use super::UFunc;
            $(
                #[doc = concat!("`np.", stringify!($name), "`: ", $doc)]
                pub static $NAME: UFunc<$nin, $nout> = UFunc::new(stringify!($name));
            )*
        }

        $(
            ufuncs!(@function $nin $nout $NAME $name $($what)? $doc);
            $($(
                #[doc = concat!("Another name of [`np::", stringify!($name), "`](", stringify!($name), ").")]
                pub use self::$name as $alias;
            )+)?
        )*

        /// Every ufunc, for tests.
        #[cfg(test)]
        pub(crate) const NAMES: &[(&str, usize, usize)] =
            &[$((stringify!($name), $nin, $nout)),*];
    };
    (@function 1 1 $NAME:ident $name:ident $doc:literal) => {
        #[doc = concat!("`np.", stringify!($name), "(x)`: ", $doc)]
        ///
        /// # Errors
        /// If there is no loop for the dtype.
        #[track_caller]
        pub fn $name(mut x: impl ArrayLike) -> Result<Array> {
            Ok(super::unary(&objects::$NAME, x.take_operand())?)
        }
    };
    (@function 2 1 $NAME:ident $name:ident values $doc:literal) => {
        #[doc = concat!("`np.", stringify!($name), "(x1, x2)`: ", $doc)]
        ///
        #[doc = concat!("Unlike the method [`", stringify!($name), "`](crate::ArrayView::",
            stringify!($name), "), this only compares what is comparable.")]
        ///
        /// # Errors
        /// If the shapes do not fit together, or there is no loop for the dtypes.
        #[track_caller]
        pub fn $name(mut x1: impl Value, mut x2: impl Value) -> Result<Array> {
            Ok(super::binary(&objects::$NAME, x1.take_value(), x2.take_value())?)
        }
    };
    (@function 2 1 $NAME:ident $name:ident $doc:literal) => {
        #[doc = concat!("`np.", stringify!($name), "(x1, x2)`: ", $doc)]
        ///
        /// # Errors
        /// If the shapes do not fit together, or there is no loop for the dtypes.
        #[track_caller]
        pub fn $name(mut x1: impl ArrayLike, mut x2: impl ArrayLike) -> Result<Array> {
            Ok(super::binary(&objects::$NAME, x1.take_operand(), x2.take_operand())?)
        }
    };
    (@function 1 2 $NAME:ident $name:ident $doc:literal) => {
        #[doc = concat!("`np.", stringify!($name), "(x)`: ", $doc)]
        ///
        /// # Errors
        /// If there is no loop for the dtype.
        #[track_caller]
        pub fn $name(mut x: impl ArrayLike) -> Result<(Array, Array)> {
            Ok(super::unary_with_two(&objects::$NAME, x.take_operand())?)
        }
    };
    (@function 2 2 $NAME:ident $name:ident $doc:literal) => {
        #[doc = concat!("`np.", stringify!($name), "(x1, x2)`: ", $doc)]
        ///
        /// # Errors
        /// If the shapes do not fit together, or there is no loop for the dtypes.
        #[track_caller]
        pub fn $name(mut x1: impl ArrayLike, mut x2: impl ArrayLike) -> Result<(Array, Array)> {
            Ok(super::binary_with_two(&objects::$NAME, x1.take_operand(), x2.take_operand())?)
        }
    };
}

ufuncs! {
    1 1 ABSOLUTE absolute aka abs: "the absolute value of each element.";
    2 1 ADD add: "`x1 + x2`.";
    1 1 ARCCOS arccos aka acos: "the inverse of the cosine.";
    1 1 ARCCOSH arccosh aka acosh: "the inverse of the hyperbolic cosine.";
    1 1 ARCSIN arcsin aka asin: "the inverse of the sine.";
    1 1 ARCSINH arcsinh aka asinh: "the inverse of the hyperbolic sine.";
    1 1 ARCTAN arctan aka atan: "the inverse of the tangent.";
    2 1 ARCTAN2 arctan2 aka atan2: "the angle of the point `(x2, x1)`, from -π to π.";
    1 1 ARCTANH arctanh aka atanh: "the inverse of the hyperbolic tangent.";
    2 1 BITWISE_AND bitwise_and: "`x1 & x2`.";
    1 1 BITWISE_COUNT bitwise_count: "how many bits of the absolute value are 1.";
    2 1 BITWISE_OR bitwise_or: "`x1 | x2`.";
    2 1 BITWISE_XOR bitwise_xor: "`x1 ^ x2`.";
    1 1 CBRT cbrt: "the cube root.";
    1 1 CEIL ceil: "the smallest integer that is not less than the element.";
    1 1 CONJUGATE conjugate aka conj: "the complex conjugate.";
    2 1 COPYSIGN copysign: "`x1` with the sign of `x2`.";
    1 1 COS cos: "the cosine.";
    1 1 COSH cosh: "the hyperbolic cosine.";
    1 1 DEG2RAD deg2rad: "converts degrees to radians.";
    1 1 DEGREES degrees: "converts radians to degrees.";
    2 1 DIVIDE divide aka true_divide: "`x1 / x2`, which is a float for integers, too.";
    2 2 DIVMOD divmod: "the quotient `x1 // x2` and the remainder `x1 % x2`.";
    2 1 EQUAL equal of values: "`x1 == x2` for each element.";
    1 1 EXP exp: "the exponential function.";
    1 1 EXP2 exp2: "`2 ** x`.";
    1 1 EXPM1 expm1: "`exp(x) - 1`, also precise near 0.";
    1 1 FABS fabs: "the absolute value as a float.";
    2 1 FLOAT_POWER float_power: "`x1 ** x2`, calculated with at least 64 bits.";
    1 1 FLOOR floor: "the largest integer that is not greater than the element.";
    2 1 FLOOR_DIVIDE floor_divide: "`x1 // x2`: the quotient, rounded down.";
    2 1 FMAX fmax: "the larger one of two elements. If one of them is NaN, it is the other one.";
    2 1 FMIN fmin: "the smaller one of two elements. If one of them is NaN, it is the other one.";
    2 1 FMOD fmod: "the remainder with the sign of `x1`, as in C and Rust.";
    1 2 FREXP frexp: "splits numbers into `m * 2**e`, with `m` between 0.5 and 1.";
    2 1 GCD gcd: "the greatest common divisor.";
    2 1 GREATER greater: "`x1 > x2` for each element.";
    2 1 GREATER_EQUAL greater_equal: "`x1 >= x2` for each element.";
    2 1 HEAVISIDE heaviside: "0 for negative numbers, 1 for positive ones, and `x2` for 0.";
    2 1 HYPOT hypot: "`sqrt(x1**2 + x2**2)`: the hypotenuse of a right triangle.";
    1 1 INVERT invert aka bitwise_invert bitwise_not: "`~x`: inverts all bits, or a boolean.";
    1 1 ISFINITE isfinite: "whether the element is neither infinite nor NaN.";
    1 1 ISINF isinf: "whether the element is infinite.";
    1 1 ISNAN isnan: "whether the element is NaN.";
    1 1 ISNAT isnat: "whether the date or time difference is NaT, not a time.";
    2 1 LCM lcm: "the lowest common multiple.";
    2 1 LDEXP ldexp: "`x1 * 2**x2`, the inverse of `frexp`.";
    2 1 LEFT_SHIFT left_shift aka bitwise_left_shift: "`x1 << x2`.";
    2 1 LESS less: "`x1 < x2` for each element.";
    2 1 LESS_EQUAL less_equal: "`x1 <= x2` for each element.";
    1 1 LOG log: "the natural logarithm.";
    1 1 LOG10 log10: "the logarithm to base 10.";
    1 1 LOG1P log1p: "`log(1 + x)`, also precise near 0.";
    1 1 LOG2 log2: "the logarithm to base 2.";
    2 1 LOGADDEXP logaddexp: "`log(exp(x1) + exp(x2))`, also for numbers whose exponentials would be too large.";
    2 1 LOGADDEXP2 logaddexp2: "`log2(2**x1 + 2**x2)`.";
    2 1 LOGICAL_AND logical_and: "whether both elements are true, which means not 0.";
    1 1 LOGICAL_NOT logical_not: "whether the element is false, which means 0.";
    2 1 LOGICAL_OR logical_or: "whether one of the elements is true, or both.";
    2 1 LOGICAL_XOR logical_xor: "whether exactly one of the elements is true.";
    2 1 MATMUL matmul: "`x1 @ x2`: the product of matrices in the last two axes, or of vectors.";
    2 1 MATVEC matvec: "the products of matrices in the last two axes of `x1` with vectors in the last axis of `x2`.";
    2 1 MAXIMUM maximum: "the larger one of two elements, or NaN if one of them is.";
    2 1 MINIMUM minimum: "the smaller one of two elements, or NaN if one of them is.";
    1 2 MODF modf: "the fractional and the integral part.";
    2 1 MULTIPLY multiply: "`x1 * x2`.";
    1 1 NEGATIVE negative: "`-x`.";
    2 1 NEXTAFTER nextafter: "the next float after `x1` in the direction of `x2`.";
    2 1 NOT_EQUAL not_equal of values: "`x1 != x2` for each element.";
    1 1 POSITIVE positive: "`+x`: a copy.";
    2 1 POWER power aka pow: "`x1 ** x2`. Integers must not have negative exponents.";
    1 1 RAD2DEG rad2deg: "converts radians to degrees.";
    1 1 RADIANS radians: "converts degrees to radians.";
    1 1 RECIPROCAL reciprocal: "`1 / x`. For integers this is an integer.";
    2 1 REMAINDER remainder: "`x1 % x2` with the sign of `x2`, as in Python. NumPy has the name `np.mod`, too.";
    2 1 RIGHT_SHIFT right_shift aka bitwise_right_shift: "`x1 >> x2`.";
    1 1 RINT rint: "the nearest integer. What is in the middle goes to the even one.";
    1 1 SIGN sign: "-1, 0 or 1. For complex numbers, `x / abs(x)`.";
    1 1 SIGNBIT signbit: "whether the bit for the sign is set, also that of -0.0.";
    1 1 SIN sin: "the sine.";
    1 1 SINH sinh: "the hyperbolic sine.";
    1 1 SPACING spacing: "the distance to the next larger float.";
    1 1 SQRT sqrt: "the square root, which is NaN for negative numbers.";
    1 1 SQUARE square: "`x * x`.";
    2 1 SUBTRACT subtract: "`x1 - x2`.";
    1 1 TAN tan: "the tangent.";
    1 1 TANH tanh: "the hyperbolic tangent.";
    1 1 TRUNC trunc: "the nearest integer in the direction of 0.";
    2 1 VECDOT vecdot: "the dot products of vectors in the last axes. The first ones are conjugated.";
    2 1 VECMAT vecmat: "the products of vectors in the last axis of `x1` with matrices in the last two axes of `x2`. The vectors are conjugated.";
}
