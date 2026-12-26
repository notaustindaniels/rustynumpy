//! Loops for `float16`.
//!
//! Ported from the half precision section of `loops.c.src` and from
//! `loops_half.dispatch.c.src`. Most functions convert to `float32`, compute there and
//! round the result; see [`crate::math::half_ops`]. Reductions round only once, at the
//! end.

use super::drive::{
    Column, fill, map, map_in_order, map2_in_order, quiet, reducing, zip, zip_in_order,
    zip2_in_order,
};
use super::int::copy;
use super::isa::{Body, avx2, plain};
use super::pairwise;
use crate::math::half_ops::{self, via_f32, via_f32_2};
use crate::math::{f16, real};
use crate::ufunc::LoopFn;

/// The loop of a ufunc whose inputs are all of type `f16`.
pub(super) fn get(ufunc: &str) -> Option<LoopFn> {
    Some(match ufunc {
        "add" => plain(reducing(
            zip_in_order(half_ops::add),
            |acc, b: Column<f16>| {
                f16::from_f32(acc.to_f32() + pairwise::sum(b.len(), |i| b.get(i).to_f32()))
            },
        )),
        "subtract" => plain(in_f32(zip_in_order(half_ops::subtract), |acc, x| acc - x)),
        "multiply" => plain(in_f32(zip_in_order(half_ops::multiply), |acc, x| acc * x)),
        "divide" => plain(in_f32(zip_in_order(half_ops::divide), |acc, x| acc / x)),
        "floor_divide" => plain(zip_in_order(half_ops::floor_divide)),
        "remainder" => plain(zip_in_order(half_ops::remainder)),
        "divmod" => plain(zip2_in_order::<true, _, _, _, _, _>(half_ops::divmod)),
        "fmod" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::fmod))),
        "power" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::power))),
        "square" => plain(map_in_order(half_ops::square)),
        "reciprocal" => plain(map_in_order(half_ops::reciprocal)),
        "positive" | "conjugate" => copy::<f16>(),
        "_ones_like" => plain(fill(|| f16::ONE)),
        "absolute" => avx2(map(half_ops::absolute)),
        "fabs" => plain(map_in_order(|x| via_f32(x, f32::abs))),
        "negative" => avx2(map(half_ops::negative)),
        "sign" => plain(map_in_order(half_ops::sign)),
        "maximum" => plain(zip_in_order(half_ops::maximum)),
        "minimum" => plain(zip_in_order(half_ops::minimum)),
        "fmax" => plain(zip_in_order(half_ops::fmax)),
        "fmin" => plain(zip_in_order(half_ops::fmin)),
        "equal" => avx2(zip(|a, b| half_ops::equal(a, b) as u8)),
        "not_equal" => avx2(zip(|a, b| half_ops::not_equal(a, b) as u8)),
        "less" => avx2(zip(|a, b| half_ops::less(a, b) as u8)),
        "less_equal" => avx2(zip(|a, b| half_ops::less_equal(a, b) as u8)),
        "greater" => avx2(zip(|a, b| half_ops::greater(a, b) as u8)),
        "greater_equal" => avx2(zip(|a, b| half_ops::greater_equal(a, b) as u8)),
        "logical_and" => avx2(zip(|a, b| half_ops::logical_and(a, b) as u8)),
        "logical_or" => avx2(zip(|a, b| half_ops::logical_or(a, b) as u8)),
        "logical_xor" => avx2(zip(|a, b| half_ops::logical_xor(a, b) as u8)),
        "logical_not" => avx2(map(|x| half_ops::logical_not(x) as u8)),
        "isnan" => avx2(quiet(map(|x: f16| x.is_nan() as u8))),
        "isinf" => avx2(quiet(map(|x: f16| x.is_infinite() as u8))),
        "isfinite" => avx2(quiet(map(|x: f16| x.is_finite() as u8))),
        "signbit" => avx2(quiet(map(|x: f16| x.is_sign_negative() as u8))),
        "copysign" => avx2(zip(half_ops::copysign)),
        "nextafter" => plain(zip_in_order(half_ops::nextafter)),
        "spacing" => plain(map_in_order(half_ops::spacing)),
        "modf" => plain(map2_in_order::<false, _, _, _, _>(half_ops::modf)),
        "frexp" => plain(map2_in_order::<true, _, _, _, _>(half_ops::frexp)),
        "heaviside" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::heaviside))),
        "logaddexp" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::logaddexp))),
        "logaddexp2" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::logaddexp2))),
        "arctan2" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::arctan2))),
        "hypot" => plain(zip_in_order(|a, b| via_f32_2(a, b, real::hypot))),
        "degrees" | "rad2deg" => plain(map_in_order(|x| via_f32(x, real::rad2deg))),
        "radians" | "deg2rad" => plain(map_in_order(|x| via_f32(x, real::deg2rad))),
        "sqrt" => plain(map_in_order(|x| via_f32(x, real::sqrt))),
        "rint" => plain(map_in_order(|x| via_f32(x, real::rint))),
        "floor" => plain(map_in_order(|x| via_f32(x, real::floor))),
        "ceil" => plain(map_in_order(|x| via_f32(x, real::ceil))),
        "trunc" => plain(map_in_order(|x| via_f32(x, real::trunc))),
        "cbrt" => plain(map_in_order(|x| via_f32(x, real::cbrt))),
        "sin" => plain(map_in_order(|x| via_f32(x, real::sin))),
        "cos" => plain(map_in_order(|x| via_f32(x, real::cos))),
        "tan" => plain(map_in_order(|x| via_f32(x, real::tan))),
        "arcsin" => plain(map_in_order(|x| via_f32(x, real::arcsin))),
        "arccos" => plain(map_in_order(|x| via_f32(x, real::arccos))),
        "arctan" => plain(map_in_order(|x| via_f32(x, real::arctan))),
        "sinh" => plain(map_in_order(|x| via_f32(x, real::sinh))),
        "cosh" => plain(map_in_order(|x| via_f32(x, real::cosh))),
        "tanh" => plain(map_in_order(|x| via_f32(x, real::tanh))),
        "arcsinh" => plain(map_in_order(|x| via_f32(x, real::arcsinh))),
        "arccosh" => plain(map_in_order(|x| via_f32(x, real::arccosh))),
        "arctanh" => plain(map_in_order(|x| via_f32(x, real::arctanh))),
        "exp" => plain(map_in_order(|x| via_f32(x, real::exp))),
        "exp2" => plain(map_in_order(|x| via_f32(x, real::exp2))),
        "expm1" => plain(map_in_order(|x| via_f32(x, real::expm1))),
        "log" => plain(map_in_order(|x| via_f32(x, real::log))),
        "log2" => plain(map_in_order(|x| via_f32(x, real::log2))),
        "log10" => plain(map_in_order(|x| via_f32(x, real::log10))),
        "log1p" => plain(map_in_order(|x| via_f32(x, real::log1p))),
        _ => return None,
    })
}

/// `np.ldexp` with an exponent of type `int`.
pub(super) fn ldexp_i32() -> LoopFn {
    plain(zip_in_order(half_ops::ldexp))
}

/// `np.ldexp` with an exponent of type `int64`.
pub(super) fn ldexp_i64() -> LoopFn {
    plain(zip_in_order(half_ops::ldexp_i64))
}

/// Extends a loop by a reduction that accumulates in `f32`.
fn in_f32<L: Body>(elementwise: L, f: impl Fn(f32, f32) -> f32 + Copy + 'static) -> impl Body {
    reducing(elementwise, move |acc: f16, b: Column<f16>| {
        f16::from_f32(b.fold(acc.to_f32(), |acc, x| f(acc, x.to_f32())))
    })
}
