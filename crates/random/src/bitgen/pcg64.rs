//! PCG64 (XSL-RR) and PCG64DXSM, permuted 128-bit linear congruential generators (`_pcg64.pyx`, `src/pcg64`).

use std::sync::Arc;

use rustynumpy_core::Result;

use super::seed_value::wrap_int;
use super::{
    BigInt, BitGenerator, BitGeneratorState, ISeedSequence, U32Buffer, common_methods, first_words,
    fresh_seed_seq, seeding, u64_to_double, wrong_state,
};
use crate::BitSource;

const DEFAULT_MULTIPLIER: u128 = 0x2360ed051fc65da44385df649fccf645;
const CHEAP_MULTIPLIER: u64 = 0xda942042e4dd58b5;
/// The golden ratio minus one, times 2**128.
const JUMP: u128 = 0x9e3779b97f4a7c15f39cc0605cedc835;

/// The state of [`PCG64`] and [`PCG64DXSM`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pcg64State {
    /// The state of the linear congruential generator.
    pub state: u128,
    /// Its increment, which selects the stream.
    pub inc: u128,
    /// Nonzero if `uinteger` is the next 32-bit value.
    pub has_uint32: i32,
    pub uinteger: u32,
}

/// `state = state * multiplier + inc`, modulo 2**128.
#[derive(Clone, Copy, Debug)]
struct Lcg {
    state: u128,
    inc: u128,
}

impl Lcg {
    /// `pcg_setseq_128_srandom_r`. NumPy uses it for both generators, so the first two
    /// steps of PCG64DXSM also take the default multiplier.
    fn seeded(seed: [u64; 4]) -> Lcg {
        let wide = |i: usize| (seed[i] as u128) << 64 | seed[i + 1] as u128;
        let mut lcg = Lcg { state: 0, inc: wide(2) << 1 | 1 };
        lcg.step(DEFAULT_MULTIPLIER);
        lcg.state = lcg.state.wrapping_add(wide(0));
        lcg.step(DEFAULT_MULTIPLIER);
        lcg
    }

    #[inline]
    fn step(&mut self, multiplier: u128) {
        self.state = self.state.wrapping_mul(multiplier).wrapping_add(self.inc);
    }

    /// Jump ahead by `delta` steps in logarithmic time (Brown, "Random Number Generation
    /// with Arbitrary Stride", 1994).
    fn advance(&mut self, mut delta: u128, multiplier: u128) {
        let (mut mult, mut plus) = (multiplier, self.inc);
        let (mut acc_mult, mut acc_plus) = (1u128, 0u128);
        while delta > 0 {
            if delta & 1 != 0 {
                acc_mult = acc_mult.wrapping_mul(mult);
                acc_plus = acc_plus.wrapping_mul(mult).wrapping_add(plus);
            }
            plus = mult.wrapping_add(1).wrapping_mul(plus);
            mult = mult.wrapping_mul(mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
    }
}

fn wrap_u128(v: &BigInt) -> u128 {
    let [lo, hi] = wrap_int::<2>(v);
    (hi as u128) << 64 | lo as u128
}

macro_rules! pcg64 {
    ($(#[$doc:meta])* $t:ident, $name:literal, $multiplier:expr, $next:expr) => {
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $t {
            lcg: Lcg,
            half: U32Buffer,
            seed_seq: Option<Arc<dyn ISeedSequence>>,
        }
        seeding!($t);

        impl $t {
            fn from_seed_seq(seed_seq: Arc<dyn ISeedSequence>) -> Result<$t> {
                let lcg = Lcg::seeded(first_words(&seed_seq.generate_state_u64(4)?)?);
                Ok($t { lcg, half: U32Buffer::default(), seed_seq: Some(seed_seq) })
            }

            /// Move the state as if `delta` 64-bit values had been drawn and drop a
            /// buffered 32-bit value. `delta` counts modulo 2**128, so negative steps
            /// go back. Never fails.
            pub fn advance(&mut self, delta: impl Into<BigInt>) -> Result<()> {
                self.advance_by(wrap_u128(&delta.into()));
                Ok(())
            }

            /// A copy advanced by `jumps * 210306068529402873165736369884012333109` steps.
            /// Its seed sequence is a fresh one.
            pub fn jumped(&self, jumps: impl Into<BigInt>) -> Result<$t> {
                let mut out = $t { seed_seq: Some(fresh_seed_seq()?), ..self.clone() };
                out.advance_by(wrap_u128(&jumps.into()).wrapping_mul(JUMP));
                Ok(out)
            }

            fn advance_by(&mut self, delta: u128) {
                self.lcg.advance(delta, $multiplier);
                self.half = U32Buffer::default();
            }
        }

        impl BitSource for $t {
            #[inline]
            fn next_u64(&mut self) -> u64 {
                $next(&mut self.lcg)
            }
            #[inline]
            fn next_u32(&mut self) -> u32 {
                self.half.next(|| $next(&mut self.lcg))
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

        impl BitGenerator for $t {
            common_methods!($name);

            fn state(&self) -> BitGeneratorState {
                BitGeneratorState::$t(Pcg64State {
                    state: self.lcg.state,
                    inc: self.lcg.inc,
                    has_uint32: self.half.has_uint32,
                    uinteger: self.half.uinteger,
                })
            }
            fn set_state(&mut self, state: &BitGeneratorState) -> Result<()> {
                let BitGeneratorState::$t(state) = state else {
                    return Err(wrong_state($name, "RNG"));
                };
                self.lcg = Lcg { state: state.state, inc: state.inc };
                self.half = U32Buffer { has_uint32: state.has_uint32, uinteger: state.uinteger };
                Ok(())
            }
            fn jumped(&self, jumps: BigInt) -> Result<Box<dyn BitGenerator>> {
                Ok(Box::new($t::jumped(self, jumps)?))
            }
            fn advance(&mut self, delta: BigInt) -> Result<()> {
                $t::advance(self, delta)
            }
        }
    };
}

pcg64!(
    /// PCG64, NumPy's default generator: 128-bit state, selectable stream, `advance` by
    /// any distance.
    PCG64,
    "PCG64",
    DEFAULT_MULTIPLIER,
    |lcg: &mut Lcg| {
        lcg.step(DEFAULT_MULTIPLIER);
        let hi = (lcg.state >> 64) as u64;
        (hi ^ lcg.state as u64).rotate_right((hi >> 58) as u32)
    }
);

pcg64!(
    /// PCG64 with the stronger DXSM output function and a cheaper multiplier. It outputs
    /// before stepping instead of after.
    PCG64DXSM,
    "PCG64DXSM",
    CHEAP_MULTIPLIER as u128,
    |lcg: &mut Lcg| {
        let mut hi = (lcg.state >> 64) as u64;
        let lo = lcg.state as u64 | 1;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(CHEAP_MULTIPLIER);
        hi ^= hi >> 48;
        lcg.step(CHEAP_MULTIPLIER as u128);
        hi.wrapping_mul(lo)
    }
);
