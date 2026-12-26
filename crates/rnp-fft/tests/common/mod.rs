//! Input data and comparisons shared by the tests.
#![allow(dead_code)]

use rnp_fft::FftFloat;
use rnp_math::{Complex, Float};

/// What the tests need besides [`FftFloat`].
pub trait Real: FftFloat + Floats<T = Self> {
    /// An exactly representable number in `[-1, 1)`.
    fn from_random(z: u64) -> Self;
    fn bits(self) -> u64;
}

impl Real for f64 {
    fn from_random(z: u64) -> f64 {
        (z >> 11) as f64 * f64::powi(2.0, -52) - 1.0
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

impl Real for f32 {
    fn from_random(z: u64) -> f32 {
        (z >> 40) as f32 * f32::powi(2.0, -23) - 1.0
    }
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

/// Number `i` of the pseudo-random stream `seed` (splitmix64).
pub fn random_bits(seed: usize, i: usize) -> u64 {
    let z = ((seed as u64) << 32)
        .wrapping_add(i as u64 + 1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn reals<T: Real>(seed: usize, count: usize) -> Vec<T> {
    (0..count)
        .map(|i| T::from_random(random_bits(seed, i)))
        .collect()
}

pub fn complexes<T: Real>(seed: usize, count: usize) -> Vec<Complex<T>> {
    let x = reals::<T>(seed, 2 * count);
    x.as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex::new(re, im))
        .collect()
}

/// Real and complex numbers as a sequence of floats.
pub trait Floats {
    type T: Real;
    fn floats(&self) -> impl Iterator<Item = Self::T>;
}
impl Floats for f32 {
    type T = f32;
    fn floats(&self) -> impl Iterator<Item = f32> {
        [*self].into_iter()
    }
}
impl Floats for f64 {
    type T = f64;
    fn floats(&self) -> impl Iterator<Item = f64> {
        [*self].into_iter()
    }
}
impl<T: Real> Floats for Complex<T> {
    type T = T;
    fn floats(&self) -> impl Iterator<Item = T> {
        [self.re, self.im].into_iter()
    }
}

/// FNV-1a over the bits of the numbers.
pub fn fnv<A: Floats>(a: &[A]) -> u64 {
    a.iter()
        .flat_map(A::floats)
        .fold(0xCBF2_9CE4_8422_2325, |h, x| {
            (h ^ x.bits()).wrapping_mul(0x100_0000_01B3)
        })
}

/// The bits of all numbers, with one value standing for all NaNs.
pub fn bits<A: Floats>(a: &[A]) -> Vec<u64> {
    a.iter()
        .flat_map(A::floats)
        .map(|x| if x.is_nan() { u64::MAX } else { x.bits() })
        .collect()
}
