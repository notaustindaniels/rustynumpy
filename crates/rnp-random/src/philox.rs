//! The Philox4x64-10 bit generator.
//!
//! Ported from `numpy/random/src/philox/philox.{h,c}` and
//! `numpy/random/_philox.pyx`. The algorithm is from Random123: Salmon, Moraes,
//! Dror and Shaw, "Parallel Random Numbers: As Easy as 1, 2, 3" (SC11).

use crate::bitgen::{SeedableBitGen, impl_bitgen_64};
use crate::seed_sequence::{IntoSeedSequence, SeedSequence, generate_state_u64};

const ROUNDS: usize = 10;

#[inline]
fn mulhilo64(a: u64, b: u64) -> (u64, u64) {
    let product = a as u128 * b as u128;
    ((product >> 64) as u64, product as u64)
}

#[inline]
fn round(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let (hi0, lo0) = mulhilo64(0xD2E7470EE14C6C93, ctr[0]);
    let (hi1, lo1) = mulhilo64(0xCA5A826395121157, ctr[2]);
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

#[inline]
fn philox4x64(mut ctr: [u64; 4], mut key: [u64; 2]) -> [u64; 4] {
    ctr = round(ctr, key);
    for _ in 1..ROUNDS {
        key[0] = key[0].wrapping_add(0x9E3779B97F4A7C15);
        key[1] = key[1].wrapping_add(0xBB67AE8584CAA73B);
        ctr = round(ctr, key);
    }
    ctr
}

/// Philox 4x64, a counter-based generator: every block of four outputs is a
/// keyed bijection of a 256-bit counter.
///
/// The fields are the entries of NumPy's state dictionary; every combination of
/// values is valid.
///
/// ```
/// use rnp_random::{BitGen, Philox};
///
/// // np.random.Philox(1234).random_raw()
/// assert_eq!(Philox::new(1234).next_raw(), 10279576102656843153);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Philox {
    /// The counter, lowest word first. It is incremented before each block.
    pub counter: [u64; 4],
    /// The key.
    pub key: [u64; 2],
    /// The current block of outputs.
    pub buffer: [u64; 4],
    /// Index of the next unused output in `buffer`; a new block is generated if
    /// there is none.
    pub buffer_pos: i32,
    /// Non-zero if `uinteger` holds the next 32-bit output.
    pub has_uint32: i32,
    /// The buffered upper half of the last output split in two.
    pub uinteger: u32,
}

impl Philox {
    /// Seeds a new generator, with the counter at zero.
    pub fn new(seed: impl IntoSeedSequence) -> Philox {
        Philox::from_seed_sequence(&seed.into_seed_sequence())
    }

    /// Creates a generator with an explicit key and counter, lowest words
    /// first. NumPy obtains the key of a seeded generator from
    /// `seed_sequence.generate_state(2, np.uint64)`.
    pub fn from_key(key: [u64; 2], counter: [u64; 4]) -> Philox {
        Philox {
            counter,
            key,
            buffer: [0; 4],
            buffer_pos: 4,
            has_uint32: 0,
            uinteger: 0,
        }
    }

    /// Adds `delta`, a 256-bit integer given lowest word first, to the counter
    /// and drops all buffered values.
    ///
    /// As one counter step produces four outputs, this moves the stream by
    /// `4 * delta` draws. Reduce larger or negative deltas modulo `2**256`, as
    /// NumPy does.
    pub fn advance(&mut self, delta: [u64; 4]) {
        let mut carry = false;
        for (word, step) in self.counter.iter_mut().zip(delta) {
            let (sum, overflow1) = word.overflowing_add(carry as u64);
            let (sum, overflow2) = sum.overflowing_add(step);
            *word = sum;
            carry = overflow1 | overflow2;
        }
        self.buffer = [0; 4];
        self.buffer_pos = 4;
        self.has_uint32 = 0;
        self.uinteger = 0;
    }

    /// A new generator whose counter is `jumps * 2**128` ahead.
    pub fn jumped(&self, jumps: u128) -> Philox {
        let mut jumped = self.clone();
        jumped.advance([0, 0, jumps as u64, (jumps >> 64) as u64]);
        jumped
    }

    #[inline]
    fn next(&mut self) -> u64 {
        // A position that is out of range in either direction starts a block.
        if let Some(&out) = self.buffer.get(self.buffer_pos as usize) {
            self.buffer_pos += 1;
            return out;
        }
        for word in &mut self.counter {
            *word = word.wrapping_add(1);
            if *word != 0 {
                break;
            }
        }
        self.buffer = philox4x64(self.counter, self.key);
        self.buffer_pos = 1;
        self.buffer[0]
    }
}

impl SeedableBitGen for Philox {
    const NAME: &'static str = "Philox";

    fn from_seed_sequence(seed: &SeedSequence) -> Philox {
        let mut key = [0; 2];
        generate_state_u64(seed.pool(), &mut key);
        Philox::from_key(key, [0; 4])
    }
}

impl_bitgen_64!(Philox);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitgen::BitGen;

    /// Known answers for philox4x64-10 from Random123's `kat_vectors`.
    #[test]
    fn random123_known_answers() {
        assert_eq!(
            philox4x64([0; 4], [0; 2]),
            [
                0x16554d9eca36314c,
                0xdb20fe9d672d0fdc,
                0xd7e772cee186176b,
                0x7e68b68aec7ba23b
            ]
        );
        assert_eq!(
            philox4x64([u64::MAX; 4], [u64::MAX; 2]),
            [
                0x87b092c3013fe90b,
                0x438c3c67be8d0224,
                0x9cc7d7c69cd777b6,
                0xa09caebf594f0ba0
            ]
        );
    }

    #[test]
    fn counter_carries() {
        let mut rng = Philox::from_key([1, 2], [u64::MAX, u64::MAX, 7, 8]);
        rng.next_u64();
        assert_eq!(rng.counter, [0, 0, 8, 8]);
        let mut rng = Philox::from_key([1, 2], [u64::MAX; 4]);
        rng.next_u64();
        assert_eq!(rng.counter, [0; 4]);

        let mut rng = Philox::from_key([1, 2], [u64::MAX, u64::MAX, u64::MAX, 8]);
        rng.advance([1, u64::MAX, 0, 1]);
        assert_eq!(rng.counter, [0, u64::MAX, 0, 10]);
        rng.advance([u64::MAX; 4]);
        assert_eq!(rng.counter, [u64::MAX, u64::MAX - 1, 0, 10]);
    }

    #[test]
    fn any_buffer_position_is_safe() {
        for pos in [-1, i32::MIN, 4, 5, i32::MAX] {
            let mut rng = Philox::from_key([1, 2], [0; 4]);
            let expected = rng.clone().next_u64();
            rng.buffer_pos = pos;
            assert_eq!(rng.next_u64(), expected);
            assert_eq!(rng.buffer_pos, 1);
        }
    }
}
