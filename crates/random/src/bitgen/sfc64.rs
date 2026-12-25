//! SFC64, Chris Doty-Humphrey's small fast chaotic generator (`_sfc64.pyx`, `src/sfc64`).

use std::sync::Arc;

use rustynumpy_core::{Result, bail};

use super::{
    BitGenerator, BitGeneratorState, ISeedSequence, U32Buffer, common_methods, first_words,
    seeding, u64_to_double,
};
use crate::BitSource;

/// The state of [`SFC64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sfc64State {
    /// Three chaotic words and a counter.
    pub state: [u64; 4],
    /// Nonzero if `uinteger` is the next 32-bit value.
    pub has_uint32: i32,
    pub uinteger: u32,
}

/// The SFC64 generator: 256 bits of state, very fast, no jumping.
#[derive(Clone, Debug)]
pub struct SFC64 {
    s: [u64; 4],
    half: U32Buffer,
    seed_seq: Option<Arc<dyn ISeedSequence>>,
}
seeding!(SFC64);

#[inline]
fn step(s: &mut [u64; 4]) -> u64 {
    let out = s[0].wrapping_add(s[1]).wrapping_add(s[3]);
    s[3] = s[3].wrapping_add(1);
    s[0] = s[1] ^ (s[1] >> 11);
    s[1] = s[2].wrapping_add(s[2] << 3);
    s[2] = s[2].rotate_left(24).wrapping_add(out);
    out
}

impl SFC64 {
    fn from_seed_seq(seed_seq: Arc<dyn ISeedSequence>) -> Result<SFC64> {
        let [a, b, c] = first_words(&seed_seq.generate_state_u64(3)?)?;
        let mut s = [a, b, c, 1];
        for _ in 0..12 {
            step(&mut s);
        }
        Ok(SFC64 { s, half: U32Buffer::default(), seed_seq: Some(seed_seq) })
    }
}

impl BitSource for SFC64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        step(&mut self.s)
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.half.next(|| step(&mut self.s))
    }
    #[inline]
    fn next_double(&mut self) -> f64 {
        u64_to_double(self.next_u64())
    }
    #[inline]
    fn next_raw(&mut self) -> u64 {
        self.next_u64()
    }
}

impl BitGenerator for SFC64 {
    common_methods!("SFC64");

    fn state(&self) -> BitGeneratorState {
        BitGeneratorState::SFC64(Sfc64State {
            state: self.s,
            has_uint32: self.half.has_uint32,
            uinteger: self.half.uinteger,
        })
    }

    fn set_state(&mut self, state: &BitGeneratorState) -> Result<()> {
        let BitGeneratorState::SFC64(state) = state else {
            // NumPy forgot to format this message.
            bail!(Value, "state must be for a {{self.__class__.__name__}} RNG");
        };
        self.s = state.state;
        self.half = U32Buffer { has_uint32: state.has_uint32, uinteger: state.uinteger };
        Ok(())
    }
}
