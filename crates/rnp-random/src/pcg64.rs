//! The PCG64 and PCG64DXSM bit generators.
//!
//! Ported from `numpy/random/src/pcg64/pcg64.{h,c}` and `numpy/random/_pcg64.pyx`,
//! which derive from Melissa O'Neill's PCG library (Copyright 2014 Melissa
//! O'Neill, dual licensed under the Apache License 2.0 and the MIT licence).

use crate::bitgen::{SeedableBitGen, impl_bitgen_64};
use crate::seed_sequence::{IntoSeedSequence, SeedSequence, generate_state_u64};

const DEFAULT_MULTIPLIER: u128 = 2549297995355413924 << 64 | 4865540595714422341;
const CHEAP_MULTIPLIER: u64 = 0xda942042e4dd58b5;

/// Step of [`Pcg64::jumped`]: the golden ratio minus one, times `2**128`.
const JUMP_STEP: u128 = 0x9e3779b97f4a7c15f39cc0605cedc835;

/// State and increment after `pcg_setseq_128_srandom_r`.
fn srandom(init_state: u128, init_seq: u128) -> (u128, u128) {
    let inc = init_seq << 1 | 1;
    // One step from zero, add the seed, another step.
    let state = inc
        .wrapping_add(init_state)
        .wrapping_mul(DEFAULT_MULTIPLIER)
        .wrapping_add(inc);
    (state, inc)
}

/// Multi-step advance of a linear congruential generator, due to Forrest Brown,
/// "Random Number Generation with Arbitrary Strides" (1994). A step of
/// `2**128 - k` goes back by `k`.
fn advance_lcg(state: u128, mut delta: u128, mut mult: u128, mut plus: u128) -> u128 {
    let mut acc_mult = 1u128;
    let mut acc_plus = 0u128;
    while delta > 0 {
        if delta & 1 != 0 {
            acc_mult = acc_mult.wrapping_mul(mult);
            acc_plus = acc_plus.wrapping_mul(mult).wrapping_add(plus);
        }
        plus = mult.wrapping_add(1).wrapping_mul(plus);
        mult = mult.wrapping_mul(mult);
        delta /= 2;
    }
    acc_mult.wrapping_mul(state).wrapping_add(acc_plus)
}

macro_rules! pcg_generator {
    ($(#[$doc:meta])* $name:ident, $numpy_name:literal, $multiplier:expr) => {
        $(#[$doc])*
        ///
        /// The fields are the entries of NumPy's state dictionary; every
        /// combination of values is valid.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $name {
            /// The 128-bit state (`state['state']['state']`).
            pub state: u128,
            /// The stream increment (`state['state']['inc']`).
            pub inc: u128,
            /// Non-zero if `uinteger` holds the next 32-bit output.
            pub has_uint32: i32,
            /// The buffered upper half of the last output split in two.
            pub uinteger: u32,
        }

        impl $name {
            /// Seeds a new generator.
            pub fn new(seed: impl IntoSeedSequence) -> $name {
                $name::from_seed_sequence(&seed.into_seed_sequence())
            }

            /// Creates the generator from `seed_sequence.generate_state(4, np.uint64)`.
            pub fn from_seed_words(words: [u64; 4]) -> $name {
                let init_state = (words[0] as u128) << 64 | words[1] as u128;
                let init_seq = (words[2] as u128) << 64 | words[3] as u128;
                let (state, inc) = srandom(init_state, init_seq);
                $name {
                    state,
                    inc,
                    has_uint32: 0,
                    uinteger: 0,
                }
            }

            /// Moves the state as if `delta` 64-bit draws had been made, and
            /// drops any buffered 32-bit value. Reduce larger or negative
            /// deltas modulo `2**128`, as NumPy does.
            pub fn advance(&mut self, delta: u128) {
                self.state = advance_lcg(self.state, delta, $multiplier, self.inc);
                self.has_uint32 = 0;
                self.uinteger = 0;
            }

            /// A new generator, moved `jumps * 210306068529402873165736369884012333109`
            /// draws ahead.
            pub fn jumped(&self, jumps: u128) -> $name {
                let mut jumped = self.clone();
                jumped.advance(JUMP_STEP.wrapping_mul(jumps));
                jumped
            }
        }

        impl SeedableBitGen for $name {
            const NAME: &'static str = $numpy_name;

            fn from_seed_sequence(seed: &SeedSequence) -> $name {
                let mut words = [0; 4];
                generate_state_u64(seed.pool(), &mut words);
                $name::from_seed_words(words)
            }
        }

        impl_bitgen_64!($name);
    };
}

pcg_generator! {
    /// PCG-64 with the XSL-RR output function, NumPy's default bit generator.
    ///
    /// ```
    /// use rnp_random::{BitGen, Pcg64};
    ///
    /// // np.random.PCG64(1234).random_raw()
    /// assert_eq!(Pcg64::new(1234).next_raw(), 18016930633132456890);
    /// ```
    Pcg64, "PCG64", DEFAULT_MULTIPLIER
}

pcg_generator! {
    /// PCG-64 with the "cheap" multiplier and the DXSM output function.
    ///
    /// ```
    /// use rnp_random::{BitGen, Pcg64Dxsm};
    ///
    /// // np.random.PCG64DXSM(1234).random_raw()
    /// assert_eq!(Pcg64Dxsm::new(1234).next_raw(), 9980488623748769829);
    /// ```
    Pcg64Dxsm, "PCG64DXSM", CHEAP_MULTIPLIER as u128
}

impl Pcg64 {
    #[inline]
    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(DEFAULT_MULTIPLIER)
            .wrapping_add(self.inc);
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }
}

impl Pcg64Dxsm {
    #[inline]
    fn next(&mut self) -> u64 {
        // The output function works on the state before the step.
        let mut hi = (self.state >> 64) as u64;
        let lo = self.state as u64 | 1;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(CHEAP_MULTIPLIER);
        hi ^= hi >> 48;
        hi = hi.wrapping_mul(lo);
        self.state = self
            .state
            .wrapping_mul(CHEAP_MULTIPLIER as u128)
            .wrapping_add(self.inc);
        hi
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitgen::BitGen;

    /// From `TestPCG64.test_advance_symmetry` and friends in `test_direct.py`.
    #[test]
    fn known_advance() {
        const STEP: u128 = 0x9e3779b97f4a7c150000000000000000;
        let mut a = Pcg64::new(12345);
        let mut b = a.clone();
        a.advance(STEP.wrapping_neg());
        a.advance(STEP);
        assert_eq!(a, b);
        b.advance(3);
        for _ in 0..3 {
            a.next_u64();
        }
        assert_eq!(a, b);

        let delta: u128 = [96, 64, 32, 16, 8, 4, 2, 1]
            .iter()
            .map(|&i| 1u128 << i)
            .sum();
        let initial = 287608843259529770491897792873167516365;
        let mut a = Pcg64::new(38219308213743u64);
        assert_eq!(a.state, initial);
        a.advance(delta);
        assert_eq!(a.state, 135275564607035429730177404003164635391);
        let mut a = Pcg64Dxsm::new(38219308213743u64);
        assert_eq!(a.state, initial);
        a.advance(delta);
        assert_eq!(a.state, 277778083536782149546677086420637664879);
    }

    #[test]
    fn dxsm_advances_by_single_steps() {
        let mut a = Pcg64Dxsm::new([1, 2, 3]);
        let mut b = a.clone();
        b.advance(1000);
        for _ in 0..1000 {
            a.next_u64();
        }
        assert_eq!(a, b);
    }

    #[test]
    fn buffers_half_an_output() {
        let mut whole = Pcg64::new(7);
        let mut halves = whole.clone();
        let (a, b) = (whole.next_u64(), whole.next_u64());
        assert_eq!(halves.next_u32(), a as u32);
        assert_eq!((halves.has_uint32, halves.uinteger), (1, (a >> 32) as u32));
        // 64-bit draws ignore the buffer.
        assert_eq!(halves.next_u64(), b);
        assert_eq!(halves.next_u32(), (a >> 32) as u32);
        // The used value stays visible in the state, as in NumPy.
        assert_eq!((halves.has_uint32, halves.uinteger), (0, (a >> 32) as u32));
        halves.next_u32();
        halves.advance(0);
        assert_eq!((halves.has_uint32, halves.uinteger), (0, 0));
    }
}
