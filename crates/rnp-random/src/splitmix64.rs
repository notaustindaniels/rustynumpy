//! The SplitMix64 bit generator.
//!
//! Ported from `numpy/random/src/splitmix64/splitmix64.{h,c}`, written in 2015 by
//! Sebastiano Vigna and dedicated to the public domain. NumPy ships the source
//! but exposes no class for it.

use crate::bitgen::impl_bitgen_64;

/// SplitMix64, a fast generator with only 64 bits of state, mostly useful for
/// seeding others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    /// The state, a counter with a fixed odd increment.
    pub state: u64,
    /// Non-zero if `uinteger` holds the next 32-bit output.
    pub has_uint32: i32,
    /// The buffered upper half of the last output split in two.
    pub uinteger: u32,
}

impl SplitMix64 {
    /// Creates a generator with the given state.
    pub fn new(state: u64) -> SplitMix64 {
        SplitMix64 {
            state,
            has_uint32: 0,
            uinteger: 0,
        }
    }

    #[inline]
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

impl_bitgen_64!(SplitMix64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitgen::BitGen;

    /// Outputs of Vigna's reference implementation for the seed 1234567.
    #[test]
    fn reference_output() {
        let mut rng = SplitMix64::new(1234567);
        let expected = [
            6457827717110365317,
            3203168211198807973,
            9817491932198370423,
            4593380528125082431,
            16408922859458223821,
        ];
        assert_eq!(expected.map(|_| rng.next_u64()), expected);
        let mut rng = SplitMix64::new(1234567);
        assert_eq!(rng.next_u32(), expected[0] as u32);
        assert_eq!(rng.next_u32(), (expected[0] >> 32) as u32);
    }
}
