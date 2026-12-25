//! The SFC64 bit generator.
//!
//! Ported from `numpy/random/src/sfc64/sfc64.{h,c}` and `numpy/random/_sfc64.pyx`.
//! The algorithm is Chris Doty-Humphrey's Small Fast Chaotic generator.

use crate::bitgen::{SeedableBitGen, impl_bitgen_64};
use crate::seed_sequence::{IntoSeedSequence, SeedSequence, generate_state_u64};

/// SFC64, a small, fast, chaotic generator with a 256-bit state.
///
/// The fields are the entries of NumPy's state dictionary; every combination of
/// values is valid.
///
/// ```
/// use rnp_random::{BitGen, Sfc64};
///
/// // np.random.SFC64(1234).random_raw()
/// assert_eq!(Sfc64::new(1234).next_raw(), 15589695407542270895);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sfc64 {
    /// The four state words, the last being a counter (`state['state']['state']`).
    pub state: [u64; 4],
    /// Non-zero if `uinteger` holds the next 32-bit output.
    pub has_uint32: i32,
    /// The buffered upper half of the last output split in two.
    pub uinteger: u32,
}

impl Sfc64 {
    /// Seeds a new generator.
    pub fn new(seed: impl IntoSeedSequence) -> Sfc64 {
        Sfc64::from_seed_sequence(&seed.into_seed_sequence())
    }

    /// Creates the generator from `seed_sequence.generate_state(3, np.uint64)`.
    pub fn from_seed_words(words: [u64; 3]) -> Sfc64 {
        let mut rng = Sfc64 {
            state: [words[0], words[1], words[2], 1],
            has_uint32: 0,
            uinteger: 0,
        };
        for _ in 0..12 {
            rng.next();
        }
        rng
    }

    #[inline]
    fn next(&mut self) -> u64 {
        let s = &mut self.state;
        let tmp = s[0].wrapping_add(s[1]).wrapping_add(s[3]);
        s[3] = s[3].wrapping_add(1);
        s[0] = s[1] ^ (s[1] >> 11);
        s[1] = s[2].wrapping_add(s[2] << 3);
        s[2] = s[2].rotate_left(24).wrapping_add(tmp);
        tmp
    }
}

impl SeedableBitGen for Sfc64 {
    const NAME: &'static str = "SFC64";

    fn from_seed_sequence(seed: &SeedSequence) -> Sfc64 {
        let mut words = [0; 3];
        generate_state_u64(seed.pool(), &mut words);
        Sfc64::from_seed_words(words)
    }
}

impl_bitgen_64!(Sfc64);
