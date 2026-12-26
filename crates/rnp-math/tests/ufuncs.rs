//! Compares the element operations with NumPy: values, special cases, and the floating
//! point flags of every single call.

mod common;

use std::hint::black_box;

use common::Accuracy::{Exact, OtherLibrary, Quiet, QuietLibrary};
use common::{Element, Reference, complex_library, exact_library, library};
use rnp_math::fpstatus::{FpFlags, capture};
use rnp_math::int::Int;
use rnp_math::{Complex, Float, c64, c128, cmath, f16, half_ops, int, real};

fn reference() -> Reference {
    Reference::new(include_bytes!("data/ufuncs.bin"))
}

/// The arguments of functions of one, two and three variables.
struct Arguments<T> {
    one: Vec<T>,
    two: Vec<(T, T)>,
    three: Vec<(T, T, T)>,
}

impl<T: Element> Arguments<T> {
    fn new(reference: &Reference) -> Arguments<T> {
        Arguments {
            one: reference
                .combinations(1)
                .iter()
                .map(|x: &Vec<T>| x[0])
                .collect(),
            two: reference
                .combinations(2)
                .iter()
                .map(|x: &Vec<T>| (x[0], x[1]))
                .collect(),
            three: reference
                .combinations(3)
                .iter()
                .map(|x: &Vec<T>| (x[0], x[1], x[2]))
                .collect(),
        }
    }
}

/// Checks functions of `$module` against the reference data with the same names.
///
/// `$x` serves as the pattern for the arguments and as the arguments of the call.
macro_rules! check {
    ($reference:ident, $code:expr, $arguments:expr, $accuracy:expr, $module:ident:
     $($name:ident)*; $x:tt) => {$(
        $reference.check(
            &format!("{}/{}", stringify!($name), $code),
            0,
            $accuracy,
            $arguments,
            #[allow(unused_parens)]
            &|$x| $module::$name $x,
        );
    )*};
}

fn check_real<T: Float + Element>()
where
    f64: From<T>,
{
    let mut r = reference();
    let (c1, c2, c3) = (
        T::CODE.to_string(),
        T::CODE.to_string().repeat(2),
        T::CODE.to_string().repeat(3),
    );
    let a = Arguments::<T>::new(&r);

    check!(r, c1, &a.one, library(8), real: sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh
        arccosh arctanh exp exp2 expm1 log log2 log10 log1p cbrt; (x));
    check!(r, c1, &a.one, Exact, real: sqrt rint floor ceil trunc square reciprocal deg2rad rad2deg
        spacing modf frexp; (x));
    check!(r, c1, &a.one, Quiet, real: absolute negative sign isnan isinf isfinite signbit
        logical_not; (x));
    check!(r, c2, &a.two, library(8), real: power hypot arctan2 logaddexp logaddexp2; (x, y));
    check!(r, c2, &a.two, exact_library(), real: floor_divide remainder fmod nextafter divmod;
        (x, y));
    check!(r, c2, &a.two, Exact, real: heaviside; (x, y));
    check!(r, c2, &a.two, Quiet, real: copysign maximum minimum fmax fmin logical_and logical_or
        logical_xor; (x, y));
    check!(r, c3, &a.three, Quiet, real: clip; (x, min, max));

    let ldexp = format!("ldexp/{}i", T::CODE);
    let block = r.block(&ldexp);
    let arguments: Vec<(T, i32)> = block
        .column::<T>(0)
        .into_iter()
        .zip(block.column::<i32>(1))
        .collect();
    r.check(&ldexp, 2, Exact, &arguments, &|(x, n)| real::ldexp(x, n));
    r.check(&ldexp, 2, Exact, &arguments, &|(x, n)| {
        real::ldexp_i64(x, n as i64)
    });
    r.finish();
}

#[test]
fn float32() {
    check_real::<f32>();
}

#[test]
fn float64() {
    check_real::<f64>();
    let mut r = reference();
    let a = Arguments::<f64>::new(&r);
    check!(r, "dd", &a.two, library(8), real: float_power; (x, y));
    r.finish();
}

#[test]
fn float16() {
    let mut r = reference();
    let a = Arguments::<f16>::new(&r);

    macro_rules! check_via_f32 {
        ($accuracy:expr, $($name:ident)*) => {$(
            let name = concat!(stringify!($name), "/e");
            r.check(name, 0, $accuracy, &a.one, &|x| half_ops::via_f32(x, real::$name));
        )*};
    }
    check_via_f32!(library(8), sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh
        exp exp2 expm1 log log2 log10 log1p cbrt);
    check_via_f32!(Exact, sqrt rint floor ceil trunc deg2rad rad2deg);
    macro_rules! check_two_via_f32 {
        ($accuracy:expr, $($name:ident)*) => {$(
            let name = concat!(stringify!($name), "/ee");
            r.check(name, 0, $accuracy, &a.two, &|(x, y)| half_ops::via_f32_2(x, y, real::$name));
        )*};
    }
    check_two_via_f32!(library(8), power hypot arctan2 logaddexp logaddexp2);
    check_two_via_f32!(exact_library(), fmod);
    check_two_via_f32!(Exact, heaviside);

    check!(r, "e", &a.one, Exact, half_ops: square reciprocal spacing modf frexp; (x));
    check!(r, "e", &a.one, Quiet, half_ops: absolute negative sign isnan isinf isfinite signbit
        logical_not; (x));
    check!(r, "ee", &a.two, exact_library(), half_ops: floor_divide remainder divmod; (x, y));
    check!(r, "ee", &a.two, Exact, half_ops: nextafter; (x, y));
    check!(r, "ee", &a.two, Quiet, half_ops: copysign maximum minimum fmax fmin logical_and
        logical_or logical_xor equal not_equal less less_equal greater greater_equal; (x, y));
    check!(r, "eee", &a.three, Quiet, half_ops: clip; (x, min, max));

    let block = r.block("ldexp/ei");
    let arguments: Vec<(f16, i32)> = block
        .column::<f16>(0)
        .into_iter()
        .zip(block.column::<i32>(1))
        .collect();
    r.check("ldexp/ei", 2, Exact, &arguments, &|(x, n)| {
        half_ops::ldexp(x, n)
    });
    r.check("ldexp/ei", 2, Exact, &arguments, &|(x, n)| {
        half_ops::ldexp_i64(x, n as i64)
    });
    r.finish();
}

/// The C library of Windows does not do it.
#[test]
fn exp2_reports_underflow() {
    for x in [-2000.0, f32::MIN, f32::NEG_INFINITY] {
        let flags = if x.is_finite() {
            FpFlags::UNDERFLOW
        } else {
            FpFlags::NONE
        };
        assert_eq!(capture(|| real::exp2(black_box(x))), (0.0, flags));
        assert_eq!(capture(|| real::exp2(black_box(x as f64))), (0.0, flags));
    }
}

fn check_complex<T: Float + Element>()
where
    Complex<T>: Element,
{
    let mut r = reference();
    let code = <Complex<T> as Element>::CODE.to_string();
    let (c1, c2, c3) = (code.clone(), code.repeat(2), code.repeat(3));
    let a = Arguments::<Complex<T>>::new(&r);

    check!(r, c1, &a.one, complex_library(8), cmath: exp log sqrt sin cos tan sinh cosh tanh arcsin arccos
        arctan arcsinh arccosh arctanh exp2 expm1 log2 log10 log1p; (z));
    check!(r, c1, &a.one, QuietLibrary(8), cmath: absolute; (z));
    check!(r, c1, &a.one, Exact, cmath: square reciprocal negative conjugate rint; (z));
    // This divides by the absolute value, which comes from the library.
    let lengths = r.block(&format!("absolute/{code}")).column::<T>(0);
    let same_lengths = (a.one.iter().zip(lengths)).all(|(&z, x)| cmath::absolute(z).same(x));
    let quotient = if same_lengths {
        exact_library()
    } else {
        library(4)
    };
    check!(r, c1, &a.one, quotient, cmath: sign; (z));
    check!(r, c1, &a.one, Quiet, cmath: isnan isinf isfinite; (z));
    // Libraries compute exp(w * log(z)), whose error grows with the exponent.
    check!(r, c2, &a.two, complex_library(1024), cmath: power; (z, w));
    check!(r, c2, &a.two, Exact, cmath: multiply divide less less_equal greater greater_equal;
        (z, w));
    check!(r, c2, &a.two, Quiet, cmath: equal not_equal maximum minimum fmax fmin; (z, w));
    check!(r, c3, &a.three, Quiet, cmath: clip; (z, min, max));
    r.finish();
}

#[test]
fn complex64() {
    check_complex::<f32>();
}

#[test]
fn complex128() {
    check_complex::<f64>();
}

/// The portable complex functions, which this platform may not use otherwise.
#[test]
fn complex_functions_without_a_c_library() {
    use cmath::msun::*;
    let mut r = reference();
    macro_rules! check_msun {
        ($code:literal, $arguments:expr, $($name:ident as $numpy:ident)*) => {$(
            let name = concat!(stringify!($numpy), "/", $code);
            r.check(name, 0, OtherLibrary(8), $arguments, &|z| $name(z));
        )*};
    }
    let a = Arguments::<c128>::new(&r);
    check_msun!("D", &a.one, cexp as exp clog as log csqrt as sqrt csin as sin ccos as cos
        ctan as tan csinh as sinh ccosh as cosh ctanh as tanh casin as arcsin cacos as arccos
        catan as arctan casinh as arcsinh cacosh as arccosh catanh as arctanh);
    let a = Arguments::<c64>::new(&r);
    check_msun!("F", &a.one, cexp as exp clog as log csqrt as sqrt csin as sin ccos as cos
        ctan as tan csinh as sinh ccosh as cosh ctanh as tanh casin as arcsin cacos as arccos
        catan as arctan casinh as arcsinh cacosh as arccosh catanh as arctanh);
    r.finish();
}

fn check_int<T: Int + Element>() {
    let mut r = reference();
    let code = T::CODE.to_string();
    let (c1, c2, c3) = (code.clone(), code.repeat(2), code.repeat(3));
    let a = Arguments::<T>::new(&r);
    check!(r, c1, &a.one, Exact, int: negative absolute sign square reciprocal bitwise_count; (x));
    check!(r, c2, &a.two, Exact, int: floor_divide remainder fmod divmod gcd lcm left_shift
        right_shift maximum minimum; (x, y));
    check!(r, c3, &a.three, Exact, int: clip; (x, min, max));
    r.finish();
}

#[test]
fn integers() {
    check_int::<i8>();
    check_int::<u8>();
    check_int::<i32>();
    check_int::<u32>();
    check_int::<i64>();
    check_int::<u64>();
}

#[test]
fn comparisons_of_i64_with_u64() {
    let r = reference();
    macro_rules! check_mixed {
        ($($name:ident as $numpy:literal)*) => {$(
            let block = r.block(concat!($numpy, "/qQ"));
            for row in 0..block.rows {
                let (a, b): (i64, u64) = (block.get(0, row), block.get(1, row));
                assert_eq!(int::$name(a, b), block.get(2, row), "{}({a}, {b})", $numpy);
            }
        )*};
    }
    check_mixed!(equal_i64_u64 as "equal" not_equal_i64_u64 as "not_equal" less_i64_u64 as "less"
        less_equal_i64_u64 as "less_equal" greater_i64_u64 as "greater"
        greater_equal_i64_u64 as "greater_equal");
}
