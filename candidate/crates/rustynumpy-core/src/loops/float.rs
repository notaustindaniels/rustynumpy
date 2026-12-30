//! Loops for `float32` and `float64`.
//!
//! Ported from the floating point sections of `loops.c.src`,
//! `loops_arithm_fp.dispatch.c.src`, `loops_unary_fp.dispatch.c.src`,
//! `loops_unary_fp_le.dispatch.c.src`, `loops_unary.dispatch.c.src`,
//! `loops_umath_fp.dispatch.c.src` and `loops_modulo.dispatch.c.src`. The functions for
//! single numbers are in [`crate::math::real`], those that NumPy has vectorised code of its
//! own for in [`crate::math::simd`].

use super::drive::{
    self, Column, custom, fill, independent, is_reduction, map, map_in_order, map2, map2_in_order,
    preserving_flags, quiet, reducing, zip, zip_commutative, zip_in_order, zip2_in_order,
};
use super::extremum::Extremum;
use super::int::copy;
use super::isa::{self, Body, Selected, avx2, avx512, avx512_exchanged, plain};
use super::pairwise;
use super::vector::{Collected, Divide, Reciprocal, SquareRoot};
use crate::math::Float;
use crate::math::real::{self, PowerKernel};
use crate::math::simd::{self, Level};

/// A function for arrays: the first element and the stride in bytes of the argument and of
/// the result, and the number of elements.
type ArrayFn<T> = unsafe fn(*const T, isize, *mut T, isize, usize);

/// The functions of [`simd`]. The loops have to use them even for a single element, because
/// they round differently from the C library.
pub(super) trait Vectorised: Float {
    const EXP: ArrayFn<Self>;
    const LOG: ArrayFn<Self>;
    const SIN: ArrayFn<Self>;
    const COS: ArrayFn<Self>;
    const TANH: ArrayFn<Self>;
}

impl Vectorised for f32 {
    const EXP: ArrayFn<f32> = simd::exp_f32_strided;
    const LOG: ArrayFn<f32> = simd::log_f32_strided;
    const SIN: ArrayFn<f32> = simd::sin_f32_strided;
    const COS: ArrayFn<f32> = simd::cos_f32_strided;
    const TANH: ArrayFn<f32> = simd::tanh_f32_strided;
}

impl Vectorised for f64 {
    const EXP: ArrayFn<f64> = simd::exp_f64_strided;
    const LOG: ArrayFn<f64> = simd::log_f64_strided;
    const SIN: ArrayFn<f64> = simd::sin_f64_strided;
    const COS: ArrayFn<f64> = simd::cos_f64_strided;
    const TANH: ArrayFn<f64> = simd::tanh_f64_strided;
}

/// The loop that applies the function which `F` returns.
#[derive(Clone, Copy)]
struct ArrayFunction<F>(F);

impl<T: Float, F: Fn() -> ArrayFn<T> + Copy + 'static> Body for ArrayFunction<F> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let (x, y) = (args[0].cast_const().cast(), args[1].cast());
        // SAFETY: forwarded from the caller.
        unsafe { self.0()(x, steps[0], y, steps[1], dims[0] as usize) }
    }
}

/// The loop of a ufunc whose inputs are all of type `T`.
pub(super) fn get<T: Vectorised>(ufunc: &str) -> Option<Selected> {
    let selected = match ufunc {
        // NumPy clears the flags after its own code, but not if that calls the C library.
        "tanh" if simd::level() > Level::Baseline || cfg!(target_arch = "aarch64") => {
            plain(quiet(ArrayFunction(|| T::TANH)))
        }
        "tanh" => plain(ArrayFunction(|| T::TANH)),
        "cos" => plain(ArrayFunction(|| T::COS)),
        "sin" => plain(ArrayFunction(|| T::SIN)),
        "exp" => plain(ArrayFunction(|| T::EXP)),
        "log" => plain(ArrayFunction(|| T::LOG)),
        _ => return common::<T>(ufunc),
    };
    // The strided math kernels dispatch inside the baseline wrapper.
    // f64 sin/cos currently use libm on every target.
    Some(match (ufunc, size_of::<T>()) {
        ("sin" | "cos", 8) => selected,
        ("exp" | "log", 8) => selected.math(isa::AVX512_ONLY),
        _ => selected.math(isa::AVX512),
    })
}

/// These functions have no long double SIMD variant.
pub(super) fn extended(ufunc: &str) -> Option<Selected> {
    use rnp_math::LongDouble as L;
    Some(match ufunc {
        "sin" => plain(map_in_order(real::sin::<L>)),
        "cos" => plain(map_in_order(real::cos::<L>)),
        "tanh" => plain(map_in_order(real::tanh::<L>)),
        "log" => plain(map_in_order(real::log::<L>)),
        "exp" => plain(map_in_order(real::exp::<L>)),
        "power" => plain(zip_in_order(real::power::<L>)),
        "sqrt" => plain(map_in_order(<L as Float>::sqrt)),
        "reciprocal" => plain(map_in_order(|x: L| <L as Float>::ONE / x)),
        "divide" => plain(zip_in_order(|x: L, y: L| x / y)),
        "frexp" => plain(map2_in_order::<true, _, _, _, _>(real::frexp::<L>)),
        "maximum" => super::extremum::extended::<true, false>(),
        "minimum" => super::extremum::extended::<false, false>(),
        "fmax" => super::extremum::extended::<true, true>(),
        "fmin" => super::extremum::extended::<false, true>(),
        _ => return common::<L>(ufunc),
    })
}

fn common<T: Float>(ufunc: &str) -> Option<Selected> {
    Some(match ufunc {
        "add" => avx2(custom!(add::<T: Float>)),
        "subtract" => avx2(reducing(zip(|a: T, b: T| a - b), |acc, b: Column<T>| {
            b.fold(acc, |acc, x| acc - x)
        })),
        "multiply" => avx2(reducing(
            zip_commutative(|a: T, b: T| a * b),
            |acc, b: Column<T>| b.fold(acc, |acc, x| acc * x),
        )),
        "divide" => avx2(reducing(
            Collected::<T, Divide, 2>::NEW,
            |acc, b: Column<T>| b.fold(acc, |acc, x| acc / x),
        )),
        "floor_divide" => plain(zip_in_order(real::floor_divide::<T>)),
        "remainder" => plain(zip_in_order(real::remainder::<T>)),
        "divmod" => plain(zip2_in_order::<true, _, _, _, _, _>(real::divmod::<T>)),
        "fmod" => plain(zip_in_order(real::fmod::<T>)),
        "power" => avx2(custom!(power::<T: Float>)),
        "float_power" => plain(zip_in_order(real::float_power::<T>)),
        "square" => avx2(map(|x: T| x * x)),
        "reciprocal" => avx2(Collected::<T, Reciprocal, 1>::NEW),
        "positive" | "conjugate" => copy::<T>(),
        "_ones_like" => plain(fill(|| T::ONE)),
        "absolute" => avx512(quiet(map(|x: T| x.abs()))),
        "fabs" => avx2(map(|x: T| x.abs())),
        "negative" => avx512(quiet(map(|x: T| -x))),
        "sign" => avx512(quiet(map(real::sign::<T>))),
        "maximum" => avx512(Extremum::<T, true, false>::NEW),
        "minimum" => avx512(Extremum::<T, false, false>::NEW),
        "fmax" => avx512(Extremum::<T, true, true>::NEW),
        "fmin" => avx512(Extremum::<T, false, true>::NEW),
        "equal" => avx512(quiet(zip_commutative(|a: T, b: T| (a == b) as u8))),
        "not_equal" => avx512(quiet(zip_commutative(|a: T, b: T| (a != b) as u8))),
        "less" => avx512(quiet(zip(|a: T, b: T| (a < b) as u8))),
        "less_equal" => avx512(quiet(zip(|a: T, b: T| (a <= b) as u8))),
        "greater" => avx512_exchanged(quiet(zip(|a: T, b: T| (a < b) as u8))),
        "greater_equal" => avx512_exchanged(quiet(zip(|a: T, b: T| (a <= b) as u8))),
        "logical_and" => avx512(quiet(zip_commutative(|a, b| {
            real::logical_and::<T>(a, b) as u8
        }))),
        "logical_or" => avx512(quiet(zip_commutative(|a, b| {
            real::logical_or::<T>(a, b) as u8
        }))),
        "logical_xor" => avx512(zip_commutative(|a, b| real::logical_xor::<T>(a, b) as u8)),
        "logical_not" => avx512(map(|x| real::logical_not::<T>(x) as u8)),
        "isnan" => avx512(quiet(map(|x: T| x.is_nan() as u8))),
        "isinf" => avx512(quiet(map(|x: T| x.is_infinite() as u8))),
        "isfinite" => avx512(quiet(map(|x: T| x.is_finite() as u8))),
        "signbit" => avx512(quiet(map(|x: T| x.is_sign_negative() as u8))),
        "copysign" => avx2(zip(|x: T, y: T| x.copysign(y))),
        "sqrt" => avx2(Collected::<T, SquareRoot, 1>::NEW),
        "rint" => avx2(map(real::rint::<T>)),
        "floor" => avx2(map(real::floor::<T>)),
        "ceil" => avx2(map(real::ceil::<T>)),
        "trunc" => avx2(map(real::trunc::<T>)),
        "degrees" | "rad2deg" => avx2(map(real::rad2deg::<T>)),
        "radians" | "deg2rad" => avx2(map(real::deg2rad::<T>)),
        "heaviside" => plain(zip_in_order(real::heaviside::<T>)),
        "logaddexp" => plain(zip_in_order(real::logaddexp::<T>)),
        "logaddexp2" => plain(zip_in_order(real::logaddexp2::<T>)),
        "arctan2" => plain(zip_in_order(real::arctan2::<T>)),
        "hypot" => plain(zip_in_order(real::hypot::<T>)),
        "nextafter" => plain(zip_in_order(real::nextafter::<T>)),
        "spacing" => plain(map_in_order(real::spacing::<T>)),
        "modf" => plain(map2_in_order::<true, _, _, _, _>(real::modf::<T>)),
        // NumPy's own code for AVX-512 does not notice signalling NaNs.
        "frexp" if simd::level() == Level::X86V4 => {
            avx512(preserving_flags(map2::<true, _, _, _, _>(
                frexp::<T, false>,
            )))
        }
        "frexp" => avx512(map2::<true, _, _, _, _>(frexp::<T, true>)),
        "tan" => plain(map_in_order(real::tan::<T>)),
        "arcsin" => plain(map_in_order(real::arcsin::<T>)),
        "arccos" => plain(map_in_order(real::arccos::<T>)),
        "arctan" => plain(map_in_order(real::arctan::<T>)),
        "sinh" => plain(map_in_order(real::sinh::<T>)),
        "cosh" => plain(map_in_order(real::cosh::<T>)),
        "arcsinh" => plain(map_in_order(real::arcsinh::<T>)),
        "arccosh" => plain(map_in_order(real::arccosh::<T>)),
        "arctanh" => plain(map_in_order(real::arctanh::<T>)),
        "exp2" => plain(map_in_order(real::exp2::<T>)),
        "expm1" => plain(map_in_order(real::expm1::<T>)),
        "log2" => plain(map_in_order(real::log2::<T>)),
        "log10" => plain(map_in_order(real::log10::<T>)),
        "log1p" => plain(map_in_order(real::log1p::<T>)),
        "cbrt" => plain(map_in_order(real::cbrt::<T>)),
        _ => return None,
    })
}

/// `np.add`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn add<T: Float>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded from the caller. The accumulator of a reduction is not one of the
    // elements that are added to it.
    unsafe {
        if !is_reduction(args, steps) {
            return zip_commutative(|a: T, b: T| a + b).run::<0>(args, dims, steps);
        }
        let acc = args[0].cast::<T>();
        let items = Column::<T>::new(args[1], steps[1], dims[0] as usize);
        *acc += match items.as_slice() {
            Some(items) => pairwise::sum_slice(items),
            None => pairwise::sum(items.len(), |i| items.get(i)),
        };
    }
}

/// The type of the exponents of `np.ldexp`.
pub(super) trait Exponent: Copy + 'static {
    /// The closest number of the smaller type. All exponents beyond that give the same
    /// results.
    fn saturate(self) -> i32;
}

impl Exponent for i32 {
    #[inline(always)]
    fn saturate(self) -> i32 {
        self
    }
}

impl Exponent for i64 {
    #[inline(always)]
    fn saturate(self) -> i32 {
        self.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }
}

/// The loop of `np.ldexp`.
pub(super) fn ldexp<T: Float, E: Exponent>() -> Selected {
    avx512(custom!(scale::<T: Float, E: Exponent>))
}

/// See [`ldexp`].
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn scale<T: Float, E: Exponent>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    /// The exponents are checked for this many elements at a time.
    const BLOCK: usize = 256;

    let n = dims[0] as usize;
    let stable = independent::<E, T>((args[1].cast_const(), steps[1]), (args[2], steps[2]), n);
    for start in (0..n).step_by(BLOCK) {
        let len = BLOCK.min(n - start);
        let at = |k: usize| args[k].wrapping_offset(start as isize * steps[k]);
        let x = (at(0).cast_const(), steps[0]);
        let e = (at(1).cast_const(), steps[1]);
        let r = (at(2), steps[2]);
        let mut powers = [T::ZERO; BLOCK];
        // SAFETY: forwarded from the caller.
        unsafe {
            // One power is enough for a single exponent.
            let (count, step) = if e.1 == 0 {
                (1, 0)
            } else {
                (len, size_of::<T>())
            };
            let exponents = Column::<E>::new(e.0, e.1, count);
            let powers = &mut powers[..count];
            let normal = match exponents.as_slice() {
                Some(e) => powers_of_two(powers, |i| e[i].saturate()),
                None => powers_of_two(powers, |i| exponents.get(i).saturate()),
            };
            if normal && stable {
                // One multiplication does it. It rounds and raises flags as it should.
                let powers = (powers.as_ptr().cast(), step as isize);
                drive::binary::<T, T, T, true>(x, powers, r, len, |x, power| x * power);
            } else {
                drive::binary_in_order(x, e, r, len, |x: T, e: E| real::ldexp(x, e.saturate()));
            }
        }
    }
}

/// Fills `powers` with the powers of two for the exponents `exponent(i)`. Returns whether all
/// of them are normal numbers; otherwise the contents are of no use.
///
/// The compiler would multiply the unused parts of its vectors as well, if this happened
/// along with the multiplications, and that can raise flags.
#[inline(always)]
fn powers_of_two<T: Float>(powers: &mut [T], exponent: impl Fn(usize) -> i32) -> bool {
    let bias = T::EXPONENT_BIAS;
    let mut normal = true;
    for (i, power) in powers.iter_mut().enumerate() {
        let e = exponent(i);
        normal &= (e > -bias) & (e <= bias);
        *power = T::from_raw_bits((e.wrapping_add(bias) as u128) << T::SIGNIFICAND_BITS);
    }
    normal
}

/// [`real::frexp`] without branches, so that the compiler can vectorise it. Signalling NaNs only
/// become quiet with `QUIETING`.
#[inline(always)]
fn frexp<T: Float, const QUIETING: bool>(x: T) -> (T, i32) {
    let bits = x.raw_bits();
    let implicit = 1 << T::SIGNIFICAND_BITS;
    let (field_mask, half_field) = (2 * T::EXPONENT_BIAS as u128 + 1, T::EXPONENT_BIAS - 1);
    let field = (bits >> T::SIGNIFICAND_BITS) & field_mask;
    let significand = bits & (implicit - 1);
    let rest = bits & !(field_mask << T::SIGNIFICAND_BITS | (implicit - 1));
    // Subnormal numbers get their first bit where the others have the implicit one.
    let shift = significand.leading_zeros() + T::SIGNIFICAND_BITS - 127;
    let shifted = significand.wrapping_shl(shift) & (implicit - 1);
    let subnormal = field == 0;
    let fraction = if subnormal { shifted } else { significand };
    let exponent = if subnormal {
        1 - shift as i32
    } else {
        field as i32
    };
    let mantissa = rest | (half_field as u128) << T::SIGNIFICAND_BITS | fraction;
    // Only the paths which quiet signalling NaNs raise invalid. Do
    // not rely on the compiler emitting a comparison against zero.
    let special = field == field_mask || (field == 0 && significand == 0);
    let is_nan = field == field_mask && significand != 0;
    if QUIETING && is_nan && significand & (implicit >> 1) == 0 {
        crate::math::fpstatus::raise_invalid();
    }
    let quiet = if QUIETING && is_nan { implicit >> 1 } else { 0 };
    (
        T::from_raw_bits(if special { bits | quiet } else { mantissa }),
        if special { 0 } else { exponent - half_field },
    )
}

/// `np.power`, which has shortcuts for some exponents if there is only one.
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn power<T: Float>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0] as usize;
    let a = (args[0].cast_const(), steps[0]);
    let b = (args[1].cast_const(), steps[1]);
    let r = (args[2], steps[2]);
    // SAFETY: forwarded from the caller.
    unsafe {
        let kernel = if b.1 == 0 && n != 0 {
            PowerKernel::for_exponent(b.0.cast::<T>().read())
        } else {
            PowerKernel::Pow
        };
        match kernel {
            PowerKernel::Reciprocal => drive::unary(a, r, n, |x: T| T::ONE / x),
            PowerKernel::OnesLike => drive::unary(a, r, n, |_: T| T::ONE),
            PowerKernel::Sqrt => drive::unary(a, r, n, |x: T| x.sqrt()),
            PowerKernel::Positive => drive::unary(a, r, n, |x: T| x),
            PowerKernel::Square => drive::unary(a, r, n, |x: T| x * x),
            PowerKernel::Pow => drive::binary_in_order(a, b, r, n, real::power::<T>),
        }
    }
}
