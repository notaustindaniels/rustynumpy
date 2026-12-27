//! Transform precisions, and the constants of the passes.
//!
//! Constants are ported from `numpy/fft/pocketfft/pocketfft_hdronly.h`, where
//! they appear as `long double` literals converted to the working precision.

use rnp_math::Float;

use crate::plan::{CfftPlan, PlanCache, RfftPlan};
use crate::simd::{Baseline, Elem, Many, Mode, One};

/// Element types supported by pocketfft, including the platform's long double.
///
/// The trait is sealed.
pub trait FftFloat: Float + Engine {}
impl FftFloat for f32 {}
impl FftFloat for f64 {}

/// Cosine and sine of a multiple of `2*pi/n`.
pub type CosSin<F> = (F, F);

/// What the passes need to know about a float type. Not nameable from outside
/// the crate, which seals [`FftFloat`].
pub trait Engine: Elem<Self> + Sized {
    /// Precision for the two tables of twiddle factors, at least double.
    type High: Float;
    /// Angle of the smallest step in the table.
    fn angle(n: usize) -> Self::High;
    /// Round the product once to the precision of the transform.
    fn from_high(x: Self::High) -> Self;

    /// Single transforms, no special CPU features.
    type One0: Mode<Self, E = Self>;
    /// Batches, no special CPU features.
    type Many0: Mode<Self>;
    /// Single transforms with AVX2.
    #[cfg(target_arch = "x86_64")]
    type One2: Mode<Self, E = Self>;
    /// Batches with AVX2.
    #[cfg(target_arch = "x86_64")]
    type Many2: Mode<Self>;

    /// `sqrt(2)`
    const SQRT2: Self;
    /// `sqrt(1/2)`
    const HSQT2: Self;
    /// `sin(2*pi/3)`
    const TW3I: Self;
    /// Fifth roots of unity 1 and 2.
    const TW5: [CosSin<Self>; 2];
    /// Seventh roots of unity 1 to 3.
    const TW7: [CosSin<Self>; 3];
    /// Eleventh roots of unity 1 to 5.
    const TW11: [CosSin<Self>; 5];

    /// Cache for [`CfftPlan::get`].
    fn complex_plans() -> &'static PlanCache<CfftPlan<Self>>
    where
        Self: FftFloat;
    /// Cache for [`RfftPlan::get`].
    fn real_plans() -> &'static PlanCache<RfftPlan<Self>>
    where
        Self: FftFloat;
}

macro_rules! coefficient {
    (LongDouble, $x:expr) => {
        extended_coefficient(stringify!($x).as_bytes())
    };
    ($f:ident, $x:expr) => {
        $x
    };
}

rnp_math::extended_only! {
    use rnp_math::LongDouble;
    impl FftFloat for LongDouble {}

    // These literals are small, normal, fixed-point decimals with at most 35
    // digits. Convert the exact fraction at compile time. Going through an f64
    // literal would lose up to 60 bits on platforms with IEEE binary128.
    const fn extended_coefficient(decimal: &[u8]) -> LongDouble {
        let negative = decimal[0] == b'-';
        let mut i = negative as usize;
        let mut numerator = 0u128;
        let mut denominator = 1u128;
        let mut fractional = false;
        while i < decimal.len() {
            let digit = decimal[i];
            if digit == b'.' {
                fractional = true;
            } else if digit != b' ' {
                assert!(digit.is_ascii_digit());
                numerator = numerator * 10 + (digit - b'0') as u128;
                if fractional { denominator *= 10; }
            }
            i += 1;
        }
        assert!(numerator != 0 && numerator < 2 * denominator);
        let mut exponent = 16383u128;
        while numerator < denominator {
            numerator *= 2;
            exponent -= 1;
        }
        let mut bits = (negative as u128) << 15 | exponent;
        numerator -= denominator;
        let mut remaining = LongDouble::FRACTION_BITS;
        while remaining != 0 {
            bits <<= 1;
            numerator *= 2;
            if numerator >= denominator {
                bits += 1;
                numerator -= denominator;
            }
            remaining -= 1;
        }
        if 2 * numerator > denominator || (2 * numerator == denominator && bits & 1 != 0) {
            bits += 1;
        }
        LongDouble::from_bits(bits)
    }
}

macro_rules! impl_engine {
    ($f:ident, $high:ty, $isa:ty, $angle:expr, $round:expr) => {
        // The literals keep the digits of the C++ source.
        #[allow(clippy::excessive_precision, clippy::approx_constant)]
        impl Engine for $f {
            type High = $high;
            fn angle(n: usize) -> Self::High {
                ($angle)(n)
            }
            fn from_high(x: Self::High) -> Self {
                ($round)(x)
            }
            type One0 = One<Baseline>;
            type Many0 = Many<Baseline>;
            #[cfg(target_arch = "x86_64")]
            type One2 = One<$isa>;
            #[cfg(target_arch = "x86_64")]
            type Many2 = Many<$isa>;

            const SQRT2: $f = coefficient!($f, 1.414213562373095048801688724209698);
            const HSQT2: $f = coefficient!($f, 0.707106781186547524400844362104849);
            const TW3I: $f = coefficient!($f, 0.8660254037844386467637231707529362);
            const TW5: [CosSin<$f>; 2] = [
                (
                    coefficient!($f, 0.3090169943749474241022934171828191),
                    coefficient!($f, 0.9510565162951535721164393333793821),
                ),
                (
                    coefficient!($f, -0.8090169943749474241022934171828191),
                    coefficient!($f, 0.5877852522924731291687059546390728),
                ),
            ];
            const TW7: [CosSin<$f>; 3] = [
                (
                    coefficient!($f, 0.6234898018587335305250048840042398),
                    coefficient!($f, 0.7818314824680298087084445266740578),
                ),
                (
                    coefficient!($f, -0.2225209339563144042889025644967948),
                    coefficient!($f, 0.9749279121818236070181316829939312),
                ),
                (
                    coefficient!($f, -0.9009688679024191262361023195074451),
                    coefficient!($f, 0.433883739117558120475768332848359),
                ),
            ];
            const TW11: [CosSin<$f>; 5] = [
                (
                    coefficient!($f, 0.8412535328311811688618116489193677),
                    coefficient!($f, 0.5406408174555975821076359543186917),
                ),
                (
                    coefficient!($f, 0.4154150130018864255292741492296232),
                    coefficient!($f, 0.9096319953545183714117153830790285),
                ),
                (
                    coefficient!($f, -0.1423148382732851404437926686163697),
                    coefficient!($f, 0.9898214418809327323760920377767188),
                ),
                (
                    coefficient!($f, -0.6548607339452850640569250724662936),
                    coefficient!($f, 0.7557495743542582837740358439723444),
                ),
                (
                    coefficient!($f, -0.9594929736144973898903680570663277),
                    coefficient!($f, 0.2817325568414296977114179153466169),
                ),
            ];

            fn complex_plans() -> &'static PlanCache<CfftPlan<$f>> {
                static PLANS: PlanCache<CfftPlan<$f>> = PlanCache::new();
                &PLANS
            }
            fn real_plans() -> &'static PlanCache<RfftPlan<$f>> {
                static PLANS: PlanCache<RfftPlan<$f>> = PlanCache::new();
                &PLANS
            }
        }
    };
}
impl_engine!(
    f32,
    f64,
    crate::simd::x86::Avx2,
    crate::twiddle::quarter_pi_over,
    |x| x as f32
);
impl_engine!(
    f64,
    f64,
    crate::simd::x86::Avx2,
    crate::twiddle::quarter_pi_over,
    |x| x
);
rnp_math::extended_only! {
    impl_engine!(LongDouble, LongDouble, Baseline,
        |n| LongDouble::PI / LongDouble::from_usize(4) / LongDouble::from_usize(n), |x| x);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit patterns gcc produces for the literals, which are rounded to 64 and
    /// then to 53 or 24 bits there and only once here.
    #[test]
    fn constants_match_gcc() {
        fn check(value: (f64, f32), bits: (u64, u32)) {
            assert_eq!((value.0.abs().to_bits(), value.1.abs().to_bits()), bits);
        }
        fn pairs<const N: usize>(
            a: [CosSin<f64>; N],
            b: [CosSin<f32>; N],
        ) -> impl Iterator<Item = (f64, f32)> {
            a.into_iter()
                .zip(b)
                .flat_map(|(a, b)| [(a.0, b.0), (a.1, b.1)])
        }
        let singles = [
            (f64::TW3I, f32::TW3I),
            (f64::HSQT2, f32::HSQT2),
            (f64::SQRT2, f32::SQRT2),
        ];
        let expected = [
            (0x3febb67ae8584caa, 0x3f5db3d7),
            (0x3fe6a09e667f3bcd, 0x3f3504f3),
            (0x3ff6a09e667f3bcd, 0x3fb504f3),
            (0x3fd3c6ef372fe950, 0x3e9e377a),
            (0x3fee6f0e134454ff, 0x3f737871),
            (0x3fe9e3779b97f4a8, 0x3f4f1bbd),
            (0x3fe2cf2304755a5e, 0x3f167918),
            (0x3fe3f3a0e28bedd1, 0x3f1f9d07),
            (0x3fe904c37505de4b, 0x3f48261c),
            (0x3fcc7b90e3024582, 0x3e63dc87),
            (0x3fef329c0558e969, 0x3f7994e0),
            (0x3fecd4bca9cb5c71, 0x3f66a5e5),
            (0x3fdbc4c04d71abc1, 0x3ede2602),
            (0x3feaeb8c8764f0ba, 0x3f575c64),
            (0x3fe14cedf8bb580b, 0x3f0a6770),
            (0x3fda9628d9c712b6, 0x3ed4b147),
            (0x3fed1bb48eee2c13, 0x3f68dda4),
            (0x3fc2375f640f44db, 0x3e11bafb),
            (0x3fefac9e043842ef, 0x3f7d64f0),
            (0x3fe4f49e7f775887, 0x3f27a4f4),
            (0x3fe82f19bb3a28a1, 0x3f4178ce),
            (0x3feeb42a9bcd5057, 0x3f75a155),
            (0x3fd207e7fd768dbf, 0x3e903f40),
        ];
        let actual = singles
            .into_iter()
            .chain(pairs(f64::TW5, f32::TW5))
            .chain(pairs(f64::TW7, f32::TW7))
            .chain(pairs(f64::TW11, f32::TW11));
        let mut count = 0;
        for (value, bits) in actual.zip(expected) {
            check(value, bits);
            count += 1;
        }
        assert_eq!(count, expected.len());
        const { assert!(f64::TW5[1].0 < 0.0 && f64::TW7[1].0 < 0.0 && f64::TW7[2].0 < 0.0) };
        const { assert!(f64::TW11[2].0 < 0.0 && f64::TW11[3].0 < 0.0 && f64::TW11[4].0 < 0.0) };
    }
}
