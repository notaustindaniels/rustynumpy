//! The algorithms of the vectorised elementary functions.
//!
//! Ported from `umath/loops_exponent_log.dispatch.c.src`,
//! `umath/loops_trigonometric.dispatch.cpp` and `umath/loops_hyperbolic.dispatch.cpp.src`.
//! The order of the operations is that of the originals because the results depend on it.

use super::vector::{MAX_LANES, TanhVector, Vector, VectorF32, copy_unaligned};
use crate::Float;
use crate::fpstatus;
use crate::libm::CMath;

/// A function of one variable together with what a loop over it has to remember.
///
/// # Safety
///
/// As for [`Vector`].
pub(super) trait Kernel<V: Vector> {
    /// Called before the loop.
    unsafe fn new() -> Self;
    /// The function values, without raising any flags that depend on what else is in the
    /// vector.
    unsafe fn eval(&mut self, x: V) -> V;
    /// Called after the loop, to raise the flags that `eval` only took note of.
    unsafe fn finish(self);
}

/// Applies a function to `len` numbers.
///
/// # Safety
///
/// `src` must be valid for reading and `dst` for writing `len` elements. They may be the
/// same, but must not overlap in any other way. They need not be aligned. For the CPU see
/// [`Vector`].
#[inline(always)]
pub(super) unsafe fn apply<V: Vector, K: Kernel<V>>(
    src: *const V::Scalar,
    dst: *mut V::Scalar,
    len: usize,
) {
    // SAFETY: the offsets stay below `len`, and in `buffer` below its length.
    unsafe {
        let mut kernel = K::new();
        let mut i = 0;
        while len - i >= V::LANES {
            kernel.eval(V::load(src.add(i))).store(dst.add(i));
            i += V::LANES;
        }
        if i < len {
            // Fill up with a number that does not raise flags in any of the functions.
            let mut buffer = [V::Scalar::ONE; MAX_LANES];
            copy_unaligned(src.add(i), buffer.as_mut_ptr(), len - i);
            kernel
                .eval(V::load(buffer.as_ptr()))
                .store(buffer.as_mut_ptr());
            copy_unaligned(buffer.as_ptr(), dst.add(i), len - i);
        }
        kernel.finish();
    }
}

/// Cody and Waite's range reduction: `x + y * (c1 + c2 + c3)`, where `y * c1` is exact.
#[inline(always)]
unsafe fn reduce_range<V: Vector>(x: V, y: V, c: [V::Scalar; 3]) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let x = y.mul_add(V::splat(c[0]), x);
        let x = y.mul_add(V::splat(c[1]), x);
        y.mul_add(V::splat(c[2]), x)
    }
}

/// `c[0] + c[1] * x + c[2] * x**2 + ...` by Horner's rule.
#[inline(always)]
unsafe fn polynomial<V: Vector, const N: usize>(x: V, c: [V::Scalar; N]) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut sum = V::splat(c[N - 1]);
        for i in (0..N - 1).rev() {
            sum = sum.mul_add(x, V::splat(c[i]));
        }
        sum
    }
}

/// `1.5 * 2**23`. Adding it to a number of magnitude `2**22` or less rounds that to an
/// integer, ties to even, and subtracting it again leaves the integer. Turns `-0` into
/// `+0`.
const ROUND_F32: f32 = 12582912.0;

/// `exp` for `f32`.
///
/// 1. `x >= xmax` gives infinity and raises `overflow`, `x <= xmin` gives zero and
///    raises `underflow`.
/// 2. Range reduction: `y = x - k * ln(2)` with `k = rint(x / ln(2))`.
/// 3. `exp(y) = P(y) / Q(y)`, where `P` has degree 5 and `Q` has degree 2. The
///    coefficients were found with Remez's algorithm.
/// 4. `exp(x) = exp(y) * 2**k`.
///
/// The largest error of all arguments is 2.52 ULP, for the one with the bits 0xc2781e37.
pub(super) struct Exp<V: Vector> {
    overflow: V::Mask,
    underflow: V::Mask,
}

impl<V: VectorF32> Kernel<V> for Exp<V> {
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe {
            Exp {
                overflow: V::none(),
                underflow: V::none(),
            }
        }
    }

    #[inline(always)]
    unsafe fn eval(&mut self, x: V) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let zero = V::splat(0.0);
            let infinity = V::splat(f32::INFINITY);
            let nan = x.is_nan();
            let too_large = V::splat(88.72283935546875).le(x);
            let too_small = x.le(V::splat(-103.97208404541015625));
            self.overflow = V::or(self.overflow, V::and_not(too_large, x.eq(infinity)));
            self.underflow = V::or(
                self.underflow,
                V::and_not(too_small, x.eq(V::splat(f32::NEG_INFINITY))),
            );
            // Avoid flags from what follows.
            let x = V::select(V::or(nan, V::or(too_large, too_small)), zero, x);

            let magic = V::splat(ROUND_F32);
            let quadrant = x
                .mul(V::splat(core::f32::consts::LOG2_E))
                .add(magic)
                .sub(magic);
            let x = reduce_range(x, quadrant, [-6.93145752e-1, -1.42860677e-6, 0.0]);
            let numerator = polynomial(
                x,
                [
                    9.999999999980870924916e-01,
                    7.257664613233124478488e-01,
                    2.473615434895520810817e-01,
                    5.114512081637298353406e-02,
                    6.757896990527504603057e-03,
                    5.082762527590693718096e-04,
                ],
            );
            let denominator = polynomial(
                x,
                [
                    1.0,
                    -2.742335390411667452936e-01,
                    2.159509375685829852307e-02,
                ],
            );
            let y = numerator.div(denominator).scale(quadrant);

            let y = V::select(nan, V::splat(f32::NAN), y);
            let y = V::select(too_large, infinity, y);
            V::select(too_small, zero, y)
        }
    }

    #[inline(always)]
    unsafe fn finish(self) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if V::mask_bits(self.overflow) != 0 {
                fpstatus::raise_overflow();
            }
            if V::mask_bits(self.underflow) != 0 {
                fpstatus::raise_underflow();
            }
        }
    }
}

/// `log` for `f32`.
///
/// 1. Range reduction: `x = y * 2**k` with `y` in `[sqrt(1/2), sqrt(2)]`.
/// 2. `log(y) = P(y - 1) / Q(y - 1)`, both of degree 5. The coefficients were found with
///    Remez's algorithm.
/// 3. `log(x) = log(y) + k * ln(2)`.
///
/// The largest error of all arguments is 3.83 ULP, for the one with the bits 0x3f486945.
pub(super) struct Log<V: Vector> {
    invalid: V::Mask,
    divide_by_zero: V::Mask,
}

impl<V: VectorF32> Kernel<V> for Log<V> {
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe {
            Log {
                invalid: V::none(),
                divide_by_zero: V::none(),
            }
        }
    }

    #[inline(always)]
    unsafe fn eval(&mut self, x: V) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let zero = V::splat(0.0);
            let one = V::splat(1.0);
            let infinity = V::splat(f32::INFINITY);
            let (is_nan, is_zero, is_infinite) = (x.is_nan(), x.eq(zero), x.eq(infinity));
            let negative = x.lt(zero);
            self.invalid = V::or(self.invalid, negative);
            self.divide_by_zero = V::or(self.divide_by_zero, is_zero);

            let (y, exponent) = V::select(negative, zero, x).split();
            // Move [0.5, sqrt(1/2)] to [1, sqrt(2)].
            let small = y.le(V::splat(core::f32::consts::FRAC_1_SQRT_2));
            let y = V::select(small, y.add(y), y);
            let exponent = V::select(small, exponent.sub(one), exponent);
            let y = y.sub(one);
            let numerator = polynomial(
                y,
                [
                    0.0,
                    9.999999999999998702752e-01,
                    2.112677543073053063722e+00,
                    1.480000633576506585156e+00,
                    3.808837741388407920751e-01,
                    2.589979117907922693523e-02,
                ],
            );
            let denominator = polynomial(
                y,
                [
                    1.0,
                    2.612677543073109236779e+00,
                    2.453006071784736363091e+00,
                    9.864942958519418960339e-01,
                    1.546476374983906719538e-01,
                    5.875095403124574342950e-03,
                ],
            );
            let y = numerator.div(denominator);
            let y = exponent.mul_add(V::splat(core::f32::consts::LN_2), y);

            let y = V::select(is_nan, V::splat(f32::NAN), y);
            let y = V::select(negative, V::splat(-f32::NAN), y);
            let y = V::select(is_zero, V::splat(f32::NEG_INFINITY), y);
            V::select(is_infinite, infinity, y)
        }
    }

    #[inline(always)]
    unsafe fn finish(self) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if V::mask_bits(self.invalid) != 0 {
                fpstatus::raise_invalid();
            }
            if V::mask_bits(self.divide_by_zero) != 0 {
                fpstatus::raise_divide_by_zero();
            }
        }
    }
}

/// `sin` for `f32`, see [`sin_cos`].
pub(super) struct Sin;

/// `cos` for `f32`, see [`sin_cos`].
pub(super) struct Cos;

macro_rules! implement_sin_cos {
    ($name:ident, $cos:literal) => {
        impl<V: VectorF32> Kernel<V> for $name {
            #[inline(always)]
            unsafe fn new() -> Self {
                $name
            }
            #[inline(always)]
            unsafe fn eval(&mut self, x: V) -> V {
                // SAFETY: guaranteed by the caller.
                unsafe { sin_cos::<V, $cos>(x) }
            }
            #[inline(always)]
            unsafe fn finish(self) {}
        }
    };
}
implement_sin_cos!(Sin, false);
implement_sin_cos!(Cos, true);

/// `sin` or `cos` for `f32`.
///
/// 1. Range reduction: `y = x - k * pi/2` with `k = rint(x / (pi/2))`. That is not
///    accurate enough for large arguments, which are left to the C library.
/// 2. Depending on `k mod 4` the result is `sin(y)`, `cos(y)`, `-sin(y)` or `-cos(y)`,
///    which are approximated by polynomials. The one for the sine is based on
///    unpublished work by T. Myklebust.
///
/// The largest error is 1.49 ULP. See also
/// <https://stackoverflow.com/questions/30463616/payne-hanek-algorithm-implementation-in-c/30465751#30465751>.
#[inline(always)]
unsafe fn sin_cos<V: VectorF32, const COS: bool>(x: V) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let zero = V::splat(0.0);
        let limit = V::splat(if COS { 71476.0625 } else { 117435.992 });
        // Avoid flags from what follows.
        let nan = x.is_nan_silent();
        let y = V::select(nan, zero, x);
        let large = limit.lt(y.abs());
        let small_x = V::select(large, zero, y);

        // The source of NumPy has a product and a sum here, which GCC fuses when it
        // compiles C++. It only makes a difference for +-3.926991.
        let magic = V::splat(ROUND_F32);
        let quadrant = small_x
            .mul_add(V::splat(core::f32::consts::FRAC_2_PI), magic)
            .sub(magic);
        let pi_2 = [
            f32::from_bits(0xbfc9_0fd8), // -0x1.921fb0p+00
            f32::from_bits(0xb4a8_885a), // -0x1.5110b4p-22
            f32::from_bits(0xa7c2_34c4), // -0x1.846988p-48
        ];
        let y = reduce_range(small_x, quadrant, pi_2);
        let y2 = y.mul(y);
        let cos = polynomial(
            y2,
            [
                1.0,
                -0.5,
                f32::from_bits(0x3d2a_aa9e), // 0x1.55553cp-05
                f32::from_bits(0xbab6_036e), // -0x1.6c06dcp-10
                f32::from_bits(0x37cc_730b), // 0x1.98e616p-16
            ],
        );
        let sin = polynomial(
            y2,
            [
                0.0,
                f32::from_bits(0xbe2a_aaab), // -0x1.555556p-03
                f32::from_bits(0x3c08_88cd), // 0x1.11119ap-07
                f32::from_bits(0xb950_35dd), // -0x1.a06bbap-13
                f32::from_bits(0x363e_9dde), // 0x1.7d3bbcp-19
            ],
        );
        let sin = sin.mul_add(y, y);

        let mut quadrant = quadrant.to_int();
        if COS {
            quadrant = V::int_add(quadrant, V::int_splat(1));
        }
        let even = V::is_zero(V::int_and(quadrant, V::int_splat(1)));
        let result = V::select(even, sin, cos);
        let positive = V::is_zero(V::int_and(quadrant, V::int_splat(2)));
        let result = V::select(positive, result, zero.sub(result));
        let result = V::select(nan, V::splat(f32::NAN), result);

        let mut large = V::mask_bits(large);
        if large == 0 {
            return result;
        }
        let (mut arguments, mut results) = ([0.0f32; MAX_LANES], [0.0f32; MAX_LANES]);
        x.store(arguments.as_mut_ptr());
        result.store(results.as_mut_ptr());
        while large != 0 {
            let lane = large.trailing_zeros() as usize;
            let x = arguments[lane % MAX_LANES];
            results[lane % MAX_LANES] = if COS { x.c_cos() } else { x.c_sin() };
            large &= large - 1;
        }
        V::load(results.as_ptr())
    }
}

/// `tanh` for `f32` and `f64`.
///
/// The range of `|x|` is split into intervals, each with its own polynomial. Where the
/// result has reached 1, the polynomial is the constant 1. The algorithm and the tables
/// are those of Intel's SVML, which publishes them at <https://github.com/numpy/SVML>.
///
/// Raises flags for no good reason, so the loop has to discard them.
pub(super) struct Tanh;

impl<V: TanhVector> Kernel<V> for Tanh {
    #[inline(always)]
    unsafe fn new() -> Self {
        Tanh
    }

    #[inline(always)]
    unsafe fn eval(&mut self, x: V) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe {
            // Multiplying an infinity by the zeros in the last row would give NaN.
            let magnitude = x.abs().min(V::splat(V::Scalar::MAX));
            // The order matters: a NaN has to turn into a number.
            let clamped = magnitude.max(V::splat(V::FIRST)).min(V::splat(V::LAST));
            let row = clamped.tanh_row();
            let row = row.as_ref();
            let y = magnitude.sub(row[0]);
            let mut result = row[V::TERMS - 1];
            for i in (1..V::TERMS - 1).rev() {
                result = result.mul_add(y, row[i]);
            }
            V::select(x.is_nan(), V::splat(V::Scalar::NAN), result.copysign(x))
        }
    }

    #[inline(always)]
    unsafe fn finish(self) {}
}

/// `exp` and `log` for `f64` with AVX-512.
///
/// The lookup tables fit into a few registers there. With AVX2 NumPy calls the C
/// library, and so do we.
#[cfg(target_arch = "x86_64")]
pub(super) mod avx512 {
    use super::*;
    use crate::simd::tables;
    use core::arch::x86_64::*;

    /// Looks up numbers in a table of 32.
    #[inline(always)]
    unsafe fn lookup32(table: *const f64, index: __m512i) -> __m512d {
        // SAFETY: the caller guarantees AVX-512 and an aligned table.
        unsafe {
            let (t0, t1) = (_mm512_load_pd(table), _mm512_load_pd(table.add(8)));
            let (t2, t3) = (_mm512_load_pd(table.add(16)), _mm512_load_pd(table.add(24)));
            let high = _mm512_test_epi64_mask(index, _mm512_set1_epi64(16));
            _mm512_mask_blend_pd(
                high,
                _mm512_permutex2var_pd(t0, index, t1),
                _mm512_permutex2var_pd(t2, index, t3),
            )
        }
    }

    /// `exp` for `f64`.
    ///
    /// After P. T. P. Tang, *Table-driven implementation of the exponential function in
    /// IEEE floating-point arithmetic*, ACM Transactions on Mathematical Software 15,
    /// 1989, pp. 144-157:
    ///
    /// 1. Range reduction: `x = (32 * m + j) * ln(2) / 32 + r` with `|r| <= ln(2) / 64`.
    /// 2. `exp(r) - 1` is approximated by a polynomial `p(r)`.
    /// 3. `exp(x) = 2**m * (2**(j/32) + 2**(j/32) * p(r))`, where `2**(j/32)` comes from
    ///    a table.
    pub(in crate::simd) struct ExpF64 {
        overflow: __mmask8,
        underflow: __mmask8,
    }

    impl Kernel<__m512d> for ExpF64 {
        #[inline(always)]
        unsafe fn new() -> Self {
            ExpF64 {
                overflow: 0,
                underflow: 0,
            }
        }

        #[inline(always)]
        unsafe fn eval(&mut self, x: __m512d) -> __m512d {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let zero = _mm512_setzero_pd();
                let infinity = _mm512_set1_pd(f64::INFINITY);
                let nan = x.is_nan();
                // log(MAX) and log(2**-1075)
                let too_large = _mm512_set1_pd(709.782712893384).lt(x);
                let too_small = x.lt(_mm512_set1_pd(-745.1332191019413));
                self.overflow |= too_large & !x.eq(infinity);
                // NumPy's version of this only raises `underflow` when the result is zero.
                // SVML, which replaces it in the binaries that NumPy publishes, and the C
                // library do so for subnormal results as well.
                let subnormal_or_zero = x.lt(_mm512_set1_pd(-708.3964185322641));
                self.underflow |= subnormal_or_zero & !x.eq(_mm512_set1_pd(f64::NEG_INFINITY));
                // 2**-54
                let near_zero = x.abs().lt(_mm512_set1_pd(f64::EPSILON / 4.0));
                let tiny_x = _mm512_maskz_mov_pd(near_zero, x);
                // Avoid flags from what follows.
                let x = _mm512_mask_mov_pd(x, nan | too_large | too_small | near_zero, zero);

                // Round x * 32 / ln(2) to the nearest integer.
                let magic = _mm512_set1_pd(6755399441055744.0);
                let k = _mm512_mul_pd(x, _mm512_set1_pd(46.16624130844683)).add(magic);
                let index = _mm512_and_si512(_mm512_castpd_si512(k), _mm512_set1_epi64(31));
                let k = k.sub(magic);

                // r = r1 + r2, which is more accurate than r alone.
                let r1 = k.mul_add(_mm512_set1_pd(f64::from_bits(0xbf96_2e42_fef0_0000)), x);
                let r2 = k.mul(_mm512_set1_pd(f64::from_bits(0xbd84_73de_6af2_78ed)));
                let r = r1.add(r2);
                let q = polynomial(
                    r,
                    [
                        0.5,
                        f64::from_bits(0x3fc5_5555_5554_8f7c),
                        f64::from_bits(0x3fa5_5555_5554_5d4e),
                        f64::from_bits(0x3f81_1115_b7aa_905e),
                        f64::from_bits(0x3f56_c172_8d73_9765),
                    ],
                );
                let p = r1.add(r.mul_add(q.mul(r), r2));

                let top = lookup32(tables::EXP_TOP.0.as_ptr(), index);
                let tail = lookup32(tables::EXP_TAIL.0.as_ptr(), index);
                // 2**m * (top + (tail + (top + tail) * p))
                let y = top.add(tail).mul_add(p, tail).add(top);
                let y = _mm512_scalef_pd(y, k.mul(_mm512_set1_pd(1.0 / 32.0)));

                let y = _mm512_mask_add_pd(y, near_zero, tiny_x, _mm512_set1_pd(1.0));
                let y = _mm512_mask_mov_pd(y, nan, _mm512_set1_pd(f64::NAN));
                let y = _mm512_mask_mov_pd(y, too_large, infinity);
                _mm512_mask_mov_pd(y, too_small, zero)
            }
        }

        #[inline(always)]
        unsafe fn finish(self) {
            if self.overflow != 0 {
                fpstatus::raise_overflow();
            }
            if self.underflow != 0 {
                fpstatus::raise_underflow();
            }
        }
    }

    /// `log` for `f64`.
    ///
    /// After P. T. P. Tang, *Table-driven implementation of the logarithm function in
    /// IEEE floating-point arithmetic*, ACM Transactions on Mathematical Software 16,
    /// 1990, pp. 378-400:
    ///
    /// 1. Range reduction: `x = 2**k * z` with `z` in `[1, 2)`.
    /// 2. `c = 1 + i/64` with `i = floor(64 * (z - 1))`.
    /// 3. With `u = 2 * (z - c) / (z + c)`, `log(z / c)` is `log((1 + u/2) / (1 - u/2))`,
    ///    which is an odd polynomial in `u`.
    /// 4. `log(x) = k * ln(2) + log(c) + log(z / c)`, where `log(c)` comes from a table.
    ///
    /// The sum cancels for `x` close to 1. These are left to the C library.
    pub(in crate::simd) struct LogF64 {
        invalid: __mmask8,
        divide_by_zero: __mmask8,
    }

    impl Kernel<__m512d> for LogF64 {
        #[inline(always)]
        unsafe fn new() -> Self {
            LogF64 {
                invalid: 0,
                divide_by_zero: 0,
            }
        }

        #[inline(always)]
        unsafe fn eval(&mut self, x: __m512d) -> __m512d {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let zero = _mm512_setzero_pd();
                let one = _mm512_set1_pd(1.0);
                let infinity = _mm512_set1_pd(f64::INFINITY);
                // Between 1 - 1/16 and 1 + 0x1.09p-4.
                let near_one = _mm512_set1_pd(0.9375).lt(x) & x.lt(_mm512_set1_pd(1.064697265625));
                let mut result = x;
                if near_one != 0xff {
                    let (is_nan, is_zero, is_infinite) = (x.is_nan(), x.eq(zero), x.eq(infinity));
                    let negative = x.lt(zero);
                    self.invalid |= negative;
                    self.divide_by_zero |= is_zero;

                    // The bits of a subnormal number, read as an integer, are the number
                    // times 2**1074. That is a normal number. See also
                    // VectorF32::split.
                    let bits = _mm512_castpd_si512(_mm512_mask_mov_pd(x, negative, zero));
                    let subnormal = x.lt(_mm512_set1_pd(f64::MIN_POSITIVE)) & !is_zero;
                    let integer = _mm512_castpd_si512(_mm512_cvtepi64_pd(bits));
                    let bits = _mm512_mask_sub_epi64(
                        bits,
                        subnormal,
                        integer,
                        _mm512_set1_epi64(1074 << 52),
                    );

                    let offset = _mm512_sub_epi64(bits, _mm512_set1_epi64(0x3ff0_0000_0000_0000));
                    let i =
                        _mm512_and_si512(_mm512_srai_epi64::<46>(offset), _mm512_set1_epi64(63));
                    let k = _mm512_cvtepi64_pd(_mm512_srai_epi64::<52>(offset));
                    let exponent_bits = _mm512_and_si512(offset, _mm512_set1_epi64(0xfff << 52));
                    let z = _mm512_castsi512_pd(_mm512_sub_epi64(bits, exponent_bits));
                    let c = _mm512_cvtepi64_pd(i).mul_add(_mm512_set1_pd(1.0 / 64.0), one);

                    let u = z.sub(c).div(z.add(c)).mul(_mm512_set1_pd(2.0));
                    let v = u.mul(u);
                    let log_z_c = polynomial(
                        v,
                        [
                            f64::from_bits(0x3fb5_5555_5555_54e6),
                            f64::from_bits(0x3f89_9999_99ba_c6d4),
                            f64::from_bits(0x3f62_4923_07f1_519f),
                            f64::from_bits(0x3f3c_8034_c85d_fff0),
                        ],
                    );
                    let log_z_c = u.mul_add(v.mul(log_z_c), u);

                    let (top, tail) = (tables::LOG_TOP.0.as_ptr(), tables::LOG_TAIL.0.as_ptr());
                    let upper_half = _mm512_test_epi64_mask(i, _mm512_set1_epi64(32));
                    let c_high = _mm512_mask_blend_pd(
                        upper_half,
                        lookup32(top, i),
                        lookup32(top.add(32), i),
                    );
                    let c_low = _mm512_mask_blend_pd(
                        upper_half,
                        lookup32(tail, i),
                        lookup32(tail.add(32), i),
                    );
                    let ln2_high = _mm512_set1_pd(f64::from_bits(0x3fe6_2e42_fefa_4000));
                    let ln2_low = _mm512_set1_pd(f64::from_bits(0xbd48_432a_1b0e_2634));
                    let sum = k.mul_add(ln2_high, c_high).add(k.mul_add(ln2_low, c_low));
                    let y = sum.add(log_z_c);

                    let y = _mm512_mask_mov_pd(y, is_nan, _mm512_set1_pd(f64::NAN));
                    let y = _mm512_mask_mov_pd(y, negative, _mm512_set1_pd(-f64::NAN));
                    let y = _mm512_mask_mov_pd(y, is_zero, _mm512_set1_pd(f64::NEG_INFINITY));
                    result = _mm512_mask_mov_pd(y, is_infinite, infinity);
                }
                if near_one != 0 {
                    let (mut arguments, mut results) = ([0.0f64; 8], [0.0f64; 8]);
                    _mm512_storeu_pd(arguments.as_mut_ptr(), x);
                    _mm512_storeu_pd(results.as_mut_ptr(), result);
                    for lane in 0..8 {
                        if near_one >> lane & 1 != 0 {
                            results[lane] = arguments[lane].c_log();
                        }
                    }
                    result = _mm512_loadu_pd(results.as_ptr());
                }
                result
            }
        }

        #[inline(always)]
        unsafe fn finish(self) {
            if self.invalid != 0 {
                fpstatus::raise_invalid();
            }
            if self.divide_by_zero != 0 {
                fpstatus::raise_divide_by_zero();
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::vector::portable::Lanes;
    use super::super::{Level, UnaryFn, level};
    use super::*;
    use crate::simd;

    /// Compares two implementations, of which the second is that of this CPU. NaNs count
    /// as equal.
    fn compare<T: Float>(x: &[T], portable: UnaryFn<T>, expected: fn(&[T], &mut [T])) {
        if level() < Level::X86V3 {
            return;
        }
        let (mut a, mut b) = (vec![T::ZERO; x.len()], vec![T::ZERO; x.len()]);
        // SAFETY: the lengths agree, and arrays work on any CPU.
        unsafe { portable(x.as_ptr(), a.as_mut_ptr(), x.len()) };
        expected(x, &mut b);
        for (i, x) in x.iter().enumerate() {
            let same = a[i].raw_bits() == b[i].raw_bits() || a[i].is_nan() && b[i].is_nan();
            assert!(same, "f({x:e}) = {:e}, not {:e}", a[i], b[i]);
        }
    }

    /// AArch64 uses the kernels with vectors made of arrays.
    #[test]
    fn portable_vectors_give_the_same_results() {
        // All exponents.
        let x: Vec<f32> = (0..=u16::MAX)
            .map(|i| f32::from_bits(i as u32 * 0x1_0001))
            .collect();
        compare(
            &x,
            apply::<Lanes<f32, 4>, Exp<Lanes<f32, 4>>>,
            simd::exp_f32,
        );
        compare(
            &x,
            apply::<Lanes<f32, 4>, Log<Lanes<f32, 4>>>,
            simd::log_f32,
        );
        compare(&x, apply::<Lanes<f32, 4>, Sin>, simd::sin_f32);
        compare(&x, apply::<Lanes<f32, 4>, Cos>, simd::cos_f32);
        compare(&x, apply::<Lanes<f32, 4>, Tanh>, simd::tanh_f32);
        let x: Vec<f64> = (0..=u16::MAX)
            .map(|i| f64::from_bits(i as u64 * 0x1_0001_0001_0001))
            .collect();
        compare(&x, apply::<Lanes<f64, 2>, Tanh>, simd::tanh_f64);
    }
}
