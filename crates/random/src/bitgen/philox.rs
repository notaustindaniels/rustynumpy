//! Philox 4x64-10, a counter-based generator (`_philox.pyx`, `src/philox`).

use std::sync::Arc;

use rustynumpy_core::{Result, bail};

use super::seed_value::wrap_int;
use super::{
    BigInt, BitGenerator, BitGeneratorState, ISeedSequence, Seed, U32Buffer, WideInt,
    common_methods, first_words, fresh_seed_seq, seeding, u64_to_double, wrong_state,
};
use crate::BitSource;

const BUFFER_SIZE: usize = 4;
const ROUNDS: usize = 10;

/// The state of [`Philox`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhiloxState {
    /// Number of the last generated block, least significant word first.
    pub counter: [u64; 4],
    pub key: [u64; 2],
    /// The last generated block.
    pub buffer: [u64; BUFFER_SIZE],
    /// Index of the next unused word of `buffer`; 4 or more if there is none.
    pub buffer_pos: usize,
    /// Nonzero if `uinteger` is the next 32-bit value.
    pub has_uint32: i32,
    pub uinteger: u32,
}

/// Arguments of [`Philox::with_opts`].
#[derive(Clone, Debug, Default)]
pub struct PhiloxOpts {
    /// Seed from which the key is derived. Cannot be combined with `key`.
    pub seed: Seed,
    /// Start of the counter, below 2**256; 0 by default.
    pub counter: Option<WideInt>,
    /// The key itself, below 2**128.
    pub key: Option<WideInt>,
}

/// The Philox generator: each block of four outputs is a keyed hash of a 256-bit counter, so
/// any position of the stream can be reached at once.
#[derive(Clone, Debug)]
pub struct Philox {
    counter: [u64; 4],
    key: [u64; 2],
    buffer: [u64; BUFFER_SIZE],
    buffer_pos: usize,
    half: U32Buffer,
    seed_seq: Option<Arc<dyn ISeedSequence>>,
}
seeding!(Philox);

#[inline]
fn mul_hi_lo(a: u64, b: u64) -> (u64, u64) {
    let product = a as u128 * b as u128;
    ((product >> 64) as u64, product as u64)
}

#[inline]
fn philox4x64(mut c: [u64; 4], mut key: [u64; 2]) -> [u64; 4] {
    for round in 0..ROUNDS {
        if round > 0 {
            key[0] = key[0].wrapping_add(0x9E3779B97F4A7C15);
            key[1] = key[1].wrapping_add(0xBB67AE8584CAA73B);
        }
        let (hi0, lo0) = mul_hi_lo(0xD2E7470EE14C6C93, c[0]);
        let (hi1, lo1) = mul_hi_lo(0xCA5A826395121157, c[2]);
        c = [hi1 ^ c[1] ^ key[0], lo1, hi0 ^ c[3] ^ key[1], lo0];
    }
    c
}

fn add_to_counter(counter: &mut [u64; 4], step: [u64; 4]) {
    let mut carry = false;
    for (word, step) in counter.iter_mut().zip(step) {
        let (sum, c1) = word.overflowing_add(step);
        let (sum, c2) = sum.overflowing_add(carry as u64);
        (*word, carry) = (sum, c1 || c2);
    }
}

impl Philox {
    fn from_seed_seq(seed_seq: Arc<dyn ISeedSequence>) -> Result<Philox> {
        let key = first_words(&seed_seq.generate_state_u64(2)?)?;
        Ok(Philox::from_key(key, Some(seed_seq)))
    }

    fn from_key(key: [u64; 2], seed_seq: Option<Arc<dyn ISeedSequence>>) -> Philox {
        Philox {
            counter: [0; 4],
            key,
            buffer: [0; BUFFER_SIZE],
            buffer_pos: BUFFER_SIZE,
            half: U32Buffer::default(),
            seed_seq,
        }
    }

    /// The full constructor: start from a given counter, or from a given key instead of
    /// a seed. A generator made from a key has no seed sequence.
    ///
    /// Fails with a `ValueError` if both `seed` and `key` are given or if `counter` or `key`
    /// is out of range or has the wrong number of words.
    pub fn with_opts(opts: &PhiloxOpts) -> Result<Philox> {
        let seeded = !matches!(opts.seed, Seed::Os);
        let mut out = match &opts.key {
            Some(_) if seeded => bail!(Value, "seed and key cannot be both used"),
            Some(key) => Philox::from_key(key.to_words("key")?, None),
            None => Philox::new(opts.seed.clone())?,
        };
        if let Some(counter) = &opts.counter {
            out.counter = counter.to_words("counter")?;
        }
        Ok(out)
    }

    /// `Philox(counter=counter, key=key)`: start at a given position of a given stream.
    pub fn from_key_and_counter(
        key: impl Into<WideInt>,
        counter: impl Into<WideInt>,
    ) -> Result<Philox> {
        Philox::with_opts(&PhiloxOpts {
            seed: Seed::Os,
            counter: Some(counter.into()),
            key: Some(key.into()),
        })
    }

    /// Move the counter by `delta` modulo 2**256 and drop all buffered values. Never fails.
    ///
    /// As in NumPy one step is one *block* of four 64-bit values.
    pub fn advance(&mut self, delta: impl Into<BigInt>) -> Result<()> {
        self.advance_by(wrap_int(&delta.into()));
        Ok(())
    }

    /// A copy advanced by `jumps * 2**128`. Its seed sequence is a fresh one.
    pub fn jumped(&self, jumps: impl Into<BigInt>) -> Result<Philox> {
        let mut out = Philox { seed_seq: Some(fresh_seed_seq()?), ..self.clone() };
        let [lo, hi] = wrap_int(&jumps.into());
        out.advance_by([0, 0, lo, hi]);
        Ok(out)
    }

    fn advance_by(&mut self, delta: [u64; 4]) {
        add_to_counter(&mut self.counter, delta);
        self.half = U32Buffer::default();
        self.buffer = [0; BUFFER_SIZE];
        self.buffer_pos = BUFFER_SIZE;
    }

    #[inline]
    fn next(&mut self) -> u64 {
        if let Some(&v) = self.buffer.get(self.buffer_pos) {
            self.buffer_pos += 1;
            return v;
        }
        self.refill();
        self.buffer_pos = 1;
        self.buffer[0]
    }

    fn refill(&mut self) {
        for word in &mut self.counter {
            *word = word.wrapping_add(1);
            if *word != 0 {
                break;
            }
        }
        self.buffer = philox4x64(self.counter, self.key);
    }
}

impl BitSource for Philox {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.next()
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut half = self.half;
        let v = half.next(|| self.next());
        self.half = half;
        v
    }
    #[inline]
    fn next_double(&mut self) -> f64 {
        u64_to_double(self.next())
    }
    #[inline]
    fn next_raw(&mut self) -> u64 {
        self.next()
    }
}

impl BitGenerator for Philox {
    common_methods!("Philox");

    fn state(&self) -> BitGeneratorState {
        BitGeneratorState::Philox(PhiloxState {
            counter: self.counter,
            key: self.key,
            buffer: self.buffer,
            buffer_pos: self.buffer_pos,
            has_uint32: self.half.has_uint32,
            uinteger: self.half.uinteger,
        })
    }

    fn set_state(&mut self, state: &BitGeneratorState) -> Result<()> {
        let BitGeneratorState::Philox(state) = state else {
            return Err(wrong_state("Philox", "PRNG"));
        };
        self.counter = state.counter;
        self.key = state.key;
        self.buffer = state.buffer;
        self.buffer_pos = state.buffer_pos;
        self.half = U32Buffer { has_uint32: state.has_uint32, uinteger: state.uinteger };
        Ok(())
    }
    fn jumped(&self, jumps: BigInt) -> Result<Box<dyn BitGenerator>> {
        Ok(Box::new(Philox::jumped(self, jumps)?))
    }
    fn advance(&mut self, delta: BigInt) -> Result<()> {
        Philox::advance(self, delta)
    }
}
