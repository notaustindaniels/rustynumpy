//! The Mersenne Twister MT19937 (`_mt19937.pyx`, `src/mt19937/mt19937.{c,h}`).

use std::fmt;
use std::sync::Arc;

use rustynumpy_core::dtype::{TypeNum, can_cast_types};
use rustynumpy_core::{DType, NdArray, Result, bail, err};

use super::{
    BigInt, BitGenerator, BitGeneratorState, ISeedSequence, common_methods, first_words,
    fresh_seed_seq, mt19937_jump, seeding, wrong_state,
};
use crate::BitSource;

/// Number of 32-bit words in the state.
pub(super) const N: usize = 624;
/// Distance of the second word that enters each new one.
pub(super) const M: usize = 397;

/// The state of [`MT19937`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Mt19937State {
    /// The untempered words.
    pub key: Box<[u32; N]>,
    /// Index of the next word to use, 0 to 624.
    pub pos: usize,
}

impl Mt19937State {
    /// State from the first 624 words of `key`. Fails with an `IndexError` if there are
    /// fewer and with a `ValueError` if `pos` is not in `0..=624`.
    pub fn new(key: &[u32], pos: isize) -> Result<Mt19937State> {
        Ok(Mt19937State { key: Box::new(first_words(key)?), pos: checked_pos(pos)? })
    }
}

/// NumPy stores any position and then reads outside of the state.
fn checked_pos(pos: impl TryInto<usize> + Copy + fmt::Display) -> Result<usize> {
    match pos.try_into() {
        Ok(pos) if pos <= N => Ok(pos),
        _ => bail!(Value, "state position must be between 0 and {N}, not {pos}"),
    }
}

/// Argument of [`MT19937::legacy_seeding`], the seed of `np.random.seed` and `RandomState`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LegacySeed {
    /// Fresh entropy from the operating system.
    #[default]
    Os,
    /// One integer in `[0, 2**32 - 1]`.
    Int(BigInt),
    /// A sequence of integers in `[0, 2**32 - 1]`. A sequence of one integer is not the
    /// same seed as the integer.
    Array(Vec<i64>),
}

impl LegacySeed {
    /// Seed from an array with NumPy's rules: an integer array with a single element
    /// counts as that integer whatever its shape is, others must be one-dimensional and
    /// safely castable to `int64`.
    ///
    /// For a *list* of one integer build [`LegacySeed::Array`] instead.
    pub fn from_array(a: &NdArray) -> Result<LegacySeed> {
        let num = a.dtype().num();
        if a.size() == 1 && num.is_unsigned() {
            return Ok(LegacySeed::Int(a.to_vec::<u64>()?[0].into()));
        }
        if a.size() == 1 && num.is_signed() {
            return Ok(LegacySeed::Int(a.to_vec::<i64>()?[0].into()));
        }
        if a.size() == 0 {
            bail!(Value, "Seed must be non-empty");
        }
        if !can_cast_types(num, TypeNum::Long) {
            bail!(
                Type,
                "Cannot cast {} from {:?} to {:?} according to the rule 'safe'",
                if a.size() == 1 { "scalar" } else { "array data" },
                a.dtype(),
                DType::I64
            );
        }
        // NumPy squeezes the array before it looks at the number of axes.
        if a.shape().iter().filter(|&&n| n != 1).count() != 1 {
            bail!(Value, "Seed array must be 1-d");
        }
        Ok(LegacySeed::Array(a.to_vec::<i64>()?))
    }
}

macro_rules! legacy_seed_from {
    ($($t:ty),*) => {$(
        impl From<$t> for LegacySeed {
            fn from(v: $t) -> LegacySeed {
                LegacySeed::Int(v.into())
            }
        }
    )*};
}
legacy_seed_from!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, BigInt);

impl From<Vec<i64>> for LegacySeed {
    fn from(v: Vec<i64>) -> LegacySeed {
        LegacySeed::Array(v)
    }
}
impl From<&[i64]> for LegacySeed {
    fn from(v: &[i64]) -> LegacySeed {
        LegacySeed::Array(v.to_vec())
    }
}
impl<const L: usize> From<[i64; L]> for LegacySeed {
    fn from(v: [i64; L]) -> LegacySeed {
        LegacySeed::Array(v.to_vec())
    }
}
impl From<()> for LegacySeed {
    fn from(_: ()) -> LegacySeed {
        LegacySeed::Os
    }
}

// The only `Option`, so that a literal `None` is not ambiguous.
impl From<Option<LegacySeed>> for LegacySeed {
    fn from(v: Option<LegacySeed>) -> LegacySeed {
        v.unwrap_or_default()
    }
}

/// The Mersenne Twister: 32-bit outputs from a state of 624 words.
///
/// A `u64` and a double take two outputs each, the more significant one first.
#[derive(Clone)]
pub struct MT19937 {
    key: Box<[u32; N]>,
    /// `key` after tempering: the outputs of the current block.
    out: Box<[u32; N]>,
    /// Next output; at most `N`.
    pos: usize,
    seed_seq: Option<Arc<dyn ISeedSequence>>,
}
seeding!(MT19937);

/// The word that follows a sequence starting with `a`, `b` and with `m` at distance `M`.
#[inline(always)]
pub(super) fn next_word(a: u32, b: u32, m: u32) -> u32 {
    let y = (a & 0x8000_0000) | (b & 0x7fff_ffff);
    m ^ (y >> 1) ^ ((y & 1).wrapping_neg() & 0x9908_b0df)
}

#[inline(always)]
fn temper(mut y: u32) -> u32 {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c_5680;
    y ^= (y << 15) & 0xefc6_0000;
    y ^ (y >> 18)
}

fn temper_all(key: &[u32; N], out: &mut [u32; N]) {
    for (o, &k) in out.iter_mut().zip(key) {
        *o = temper(k);
    }
}

/// Replace a block of words by the next one.
fn next_block(key: &mut [u32; N]) {
    for i in 0..N - M {
        key[i] = next_word(key[i], key[i + 1], key[i + M]);
    }
    for i in N - M..N - 1 {
        key[i] = next_word(key[i], key[i + 1], key[i + M - N]);
    }
    key[N - 1] = next_word(key[N - 1], key[0], key[M - 1]);
}

/// `mt19937_seed`: the initialisation by a single integer (also `init_genrand`).
fn key_from_u32(seed: u32) -> [u32; N] {
    let mut key = [seed; N];
    for i in 1..N {
        let last = key[i - 1];
        key[i] = 1812433253u32.wrapping_mul(last ^ (last >> 30)).wrapping_add(i as u32);
    }
    key
}

/// `mt19937_init_by_array`. `init` must not be empty.
fn key_from_words(init: &[u32]) -> [u32; N] {
    let mut key = key_from_u32(19650218);
    let mut i = 1;
    let mut mix = |multiplier: u32, plus: &dyn Fn(usize) -> u32| {
        let last = key[i - 1];
        let mixed = key[i] ^ (last ^ (last >> 30)).wrapping_mul(multiplier);
        key[i] = mixed.wrapping_add(plus(i));
        i += 1;
        if i >= N {
            key[0] = key[N - 1];
            i = 1;
        }
    };
    for (j, word) in init.iter().enumerate().cycle().take(N.max(init.len())) {
        mix(1664525, &|_| word.wrapping_add(j as u32));
    }
    for _ in 0..N - 1 {
        mix(1566083941, &|i| (i as u32).wrapping_neg());
    }
    // Guarantees a nonzero state.
    key[0] = 0x8000_0000;
    key
}

impl MT19937 {
    fn from_seed_seq(seed_seq: Arc<dyn ISeedSequence>) -> Result<MT19937> {
        // NumPy leaves the position on the last word instead of past it.
        Ok(MT19937::from_parts(key_from_sequence(&*seed_seq)?, N - 1, Some(seed_seq)))
    }

    fn from_parts(
        key: Box<[u32; N]>,
        pos: usize,
        seed_seq: Option<Arc<dyn ISeedSequence>>,
    ) -> MT19937 {
        let mut out = Box::new([0; N]);
        temper_all(&key, &mut out);
        MT19937 { key, out, pos, seed_seq }
    }

    /// Generator seeded in the way of `np.random.RandomState(seed)`.
    pub fn from_legacy_seed(seed: impl Into<LegacySeed>) -> Result<MT19937> {
        let seed = seed.into();
        if seed == LegacySeed::Os {
            return MT19937::new(());
        }
        let mut out = MT19937::from_parts(Box::new([0; N]), N, None);
        out.legacy_seeding(seed)?;
        Ok(out)
    }

    /// Reseed as `np.random.seed` does (`MT19937._legacy_seeding`), forgetting the seed
    /// sequence.
    ///
    /// Fails with a `ValueError` and leaves the generator unchanged if an integer is
    /// outside of `[0, 2**32 - 1]` or the sequence is empty.
    pub fn legacy_seeding(&mut self, seed: impl Into<LegacySeed>) -> Result<()> {
        let out_of_range = || err!(Value, "Seed must be between 0 and 2**32 - 1");
        let (key, pos) = match seed.into() {
            // NumPy keeps the position in this case.
            LegacySeed::Os => (key_from_sequence(&*fresh_seed_seq()?)?, self.pos),
            LegacySeed::Int(v) => {
                (Box::new(key_from_u32(u32::try_from(&v).map_err(|_| out_of_range())?)), N)
            }
            LegacySeed::Array(items) if items.is_empty() => bail!(Value, "Seed must be non-empty"),
            LegacySeed::Array(items) => {
                let words: Result<Vec<u32>> = items
                    .into_iter()
                    .map(|v| u32::try_from(v).map_err(|_| out_of_range()))
                    .collect();
                (Box::new(key_from_words(&words?)), N)
            }
        };
        *self = MT19937::from_parts(key, pos, None);
        Ok(())
    }

    /// A copy moved ahead by `jumps * 2**128` draws, one jump after the other; negative
    /// numbers do nothing. Its seed sequence is a fresh one.
    ///
    /// Fails with an `OverflowError` if `jumps` does not fit 64 bits.
    pub fn jumped(&self, jumps: impl Into<BigInt>) -> Result<MT19937> {
        let Ok(jumps) = i64::try_from(jumps.into()) else {
            bail!(Overflow, "Python int too large to convert to C long");
        };
        let mut key = self.key.clone();
        let mut pos = self.pos;
        for _ in 0..jumps {
            if pos >= N {
                pos = 0;
            }
            pos = mt19937_jump::jump(&mut key, pos);
        }
        Ok(MT19937::from_parts(key, pos, Some(fresh_seed_seq()?)))
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self) {
        next_block(&mut self.key);
        temper_all(&self.key, &mut self.out);
        self.pos = 0;
    }

    #[inline]
    fn next(&mut self) -> u32 {
        if self.pos >= N {
            self.refill();
        }
        let v = self.out[self.pos];
        self.pos += 1;
        v
    }

    /// Two consecutive outputs.
    #[inline]
    fn next_pair(&mut self) -> (u32, u32) {
        if let Some(&[a, b]) = self.out.get(self.pos..).and_then(|rest| rest.first_chunk()) {
            self.pos += 2;
            return (a, b);
        }
        let a = self.next();
        (a, self.next())
    }
}

fn key_from_sequence(seed_seq: &dyn ISeedSequence) -> Result<Box<[u32; N]>> {
    let mut key = Box::new(first_words(&seed_seq.generate_state_u32(N)?)?);
    // Guarantees a nonzero state.
    key[0] = 0x8000_0000;
    Ok(key)
}

impl fmt::Debug for MT19937 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MT19937")
            .field("pos", &self.pos)
            .field("seed_seq", &self.seed_seq)
            .finish_non_exhaustive()
    }
}

impl BitSource for MT19937 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let (hi, lo) = self.next_pair();
        (hi as u64) << 32 | lo as u64
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next()
    }
    #[inline]
    fn next_double(&mut self) -> f64 {
        let (a, b) = self.next_pair();
        // 27 and 26 bits, which a double holds exactly.
        let bits = ((a >> 5) as i64) << 26 | (b >> 6) as i64;
        bits as f64 / 9007199254740992.0
    }
    #[inline]
    fn next_raw(&mut self) -> u64 {
        self.next() as u64
    }
}

impl BitGenerator for MT19937 {
    common_methods!("MT19937");

    fn state(&self) -> BitGeneratorState {
        BitGeneratorState::MT19937(Mt19937State { key: self.key.clone(), pos: self.pos })
    }

    fn set_state(&mut self, state: &BitGeneratorState) -> Result<()> {
        let BitGeneratorState::MT19937(state) = state else {
            return Err(wrong_state("MT19937", "PRNG"));
        };
        checked_pos(state.pos)?;
        self.key.copy_from_slice(&*state.key);
        temper_all(&self.key, &mut self.out);
        self.pos = state.pos;
        Ok(())
    }

    fn jumped(&self, jumps: BigInt) -> Result<Box<dyn BitGenerator>> {
        Ok(Box::new(MT19937::jumped(self, jumps)?))
    }

    fn fill_raw(&mut self, mut out: &mut [u64]) {
        while !out.is_empty() {
            if self.pos >= N {
                self.refill();
            }
            let ready = &self.out[self.pos..];
            let n = ready.len().min(out.len());
            let (now, later) = out.split_at_mut(n);
            for (o, &v) in now.iter_mut().zip(ready) {
                *o = v as u64;
            }
            self.pos += n;
            out = later;
        }
    }
}
