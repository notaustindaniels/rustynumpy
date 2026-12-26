//! `SeedSequence` and its interfaces (`bit_generator.pyx`).
//!
//! The mixing functions follow Melissa E. O'Neill's C++ `seed_seq` alternative; see
//! `LICENSES/random-seed-sequence.md` for the licence.

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use num_bigint::BigInt;
use rustynumpy_core::{DType, NdArray, Result, bail, err};

use super::seed_value::{SeedValue, TupleRepr, coerce_items, coerce_to_uint32_array};
use super::{os, zeroed};

/// Default, and smallest allowed, number of 32-bit words in the entropy pool.
pub const DEFAULT_POOL_SIZE: usize = 4;

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;

/// A source of seed words for bit generators (`ISeedSequence` and
/// `ISpawnableSeedSequence`).
///
/// Generators accept any implementation. Implementations that cannot spawn keep the
/// default [`ISeedSequence::spawn`], which fails.
pub trait ISeedSequence: Any + fmt::Debug + Send + Sync {
    /// `n_words` words of 32 bits.
    fn generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>>;

    /// `n_words` words of 64 bits.
    fn generate_state_u64(&self, n_words: usize) -> Result<Vec<u64>>;

    /// `n_children` new, independent seed sequences. Later calls continue where this
    /// one stopped.
    fn spawn(&self, n_children: isize) -> Result<Vec<Arc<dyn ISeedSequence>>> {
        let _ = n_children;
        Err(not_spawnable())
    }
}

pub(super) fn not_spawnable() -> rustynumpy_core::Error {
    err!(Type, "The underlying SeedSequence does not implement spawning.")
}

impl dyn ISeedSequence {
    /// This object as a concrete type, for example [`SeedSequence`].
    pub fn downcast_ref<T: ISeedSequence>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref()
    }
}

pub(super) fn child_count(n_children: isize) -> Result<usize> {
    usize::try_from(n_children).map_err(|_| err!(Value, "n_children must be non-negative"))
}

/// A seed sequence without entropy, for generators that need no seed. Asking it for state
/// fails with `NotImplementedError`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeedlessSeedSequence;

impl ISeedSequence for SeedlessSeedSequence {
    fn generate_state_u32(&self, _n_words: usize) -> Result<Vec<u32>> {
        bail!(NotImplemented, "seedless SeedSequences cannot generate state")
    }
    fn generate_state_u64(&self, _n_words: usize) -> Result<Vec<u64>> {
        bail!(NotImplemented, "seedless SeedSequences cannot generate state")
    }
    fn spawn(&self, n_children: isize) -> Result<Vec<Arc<dyn ISeedSequence>>> {
        let n = child_count(n_children)?;
        let mut children: Vec<Arc<dyn ISeedSequence>> = Vec::new();
        if children.try_reserve_exact(n).is_err() {
            // Python gives no message when a list is too long.
            bail!(Memory, "");
        }
        children.resize(n, Arc::new(*self));
        Ok(children)
    }
}

/// Optional arguments of [`SeedSequence::with_opts`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SeedSequenceOpts {
    /// Position in the tree of spawned sequences: extra entropy, normally set by `spawn`.
    pub spawn_key: Vec<SeedValue>,
    /// Number of 32-bit words in the entropy pool, at least 4.
    pub pool_size: usize,
    /// Number of children already spawned; only for restoring a saved sequence.
    pub n_children_spawned: u32,
}

impl Default for SeedSequenceOpts {
    fn default() -> Self {
        SeedSequenceOpts {
            spawn_key: Vec::new(),
            pool_size: DEFAULT_POOL_SIZE,
            n_children_spawned: 0,
        }
    }
}

/// Everything needed to rebuild a [`SeedSequence`] (`SeedSequence.state`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SeedSequenceState {
    pub entropy: SeedValue,
    pub spawn_key: Vec<SeedValue>,
    pub pool_size: usize,
    pub n_children_spawned: u32,
}

/// Mixes entropy into high-quality initial states for bit generators, reproducibly.
///
/// ```
/// use rustynumpy_random::bitgen::SeedSequence;
/// let seq = SeedSequence::new(42)?;
/// assert_eq!(
///     seq.generate_state_u32(4)?,
///     [3444837047, 2669555309, 2046530742, 3581440988]
/// );
/// let children = seq.spawn(2)?;
/// assert_eq!(children[1].spawn_key(), [1.into()]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub struct SeedSequence {
    entropy: SeedValue,
    spawn_key: Vec<SeedValue>,
    pool: Vec<u32>,
    // Atomic because generators share their sequence and spawning advances it.
    n_children_spawned: AtomicU32,
}

impl SeedSequence {
    /// A sequence with the default pool size and no spawn key.
    ///
    /// Fails with a `ValueError` for negative integers and malformed strings and with a
    /// `TypeError` for a string that is not inside a sequence and for nested sequences.
    pub fn new(entropy: impl Into<SeedValue>) -> Result<SeedSequence> {
        Self::with_opts(Some(entropy.into()), &SeedSequenceOpts::default())
    }

    /// A sequence with fresh entropy from the operating system (`SeedSequence(None)`).
    pub fn from_os() -> Result<SeedSequence> {
        Self::with_opts(None, &SeedSequenceOpts::default())
    }

    /// The full constructor. `None` takes `pool_size * 32` bits from the operating system.
    pub fn with_opts(entropy: Option<SeedValue>, opts: &SeedSequenceOpts) -> Result<SeedSequence> {
        if opts.pool_size < DEFAULT_POOL_SIZE {
            bail!(Value, "The size of the entropy pool should be at least {DEFAULT_POOL_SIZE}");
        }
        let entropy = match entropy {
            None => SeedValue::Int(BigInt::from(os::random_bits(opts.pool_size)?)),
            Some(SeedValue::Str(s)) => {
                bail!(Type, "SeedSequence expects int or sequence of ints for entropy not {s}")
            }
            Some(value) => value,
        };
        let words = assemble_entropy(&entropy, &opts.spawn_key, opts.pool_size)?;
        let pool = entropy_pool(&words, opts.pool_size)?;
        Ok(SeedSequence {
            entropy,
            spawn_key: opts.spawn_key.clone(),
            pool,
            n_children_spawned: AtomicU32::new(opts.n_children_spawned),
        })
    }

    /// Rebuild a sequence from [`SeedSequence::state`].
    pub fn from_state(state: &SeedSequenceState) -> Result<SeedSequence> {
        Self::with_opts(
            Some(state.entropy.clone()),
            &SeedSequenceOpts {
                spawn_key: state.spawn_key.clone(),
                pool_size: state.pool_size,
                n_children_spawned: state.n_children_spawned,
            },
        )
    }

    /// The constructor arguments that reproduce this sequence.
    pub fn state(&self) -> SeedSequenceState {
        SeedSequenceState {
            entropy: self.entropy.clone(),
            spawn_key: self.spawn_key.clone(),
            pool_size: self.pool_size(),
            n_children_spawned: self.n_children_spawned(),
        }
    }

    /// The entropy given to, or drawn by, the constructor.
    pub fn entropy(&self) -> &SeedValue {
        &self.entropy
    }
    /// See [`SeedSequenceOpts::spawn_key`].
    pub fn spawn_key(&self) -> &[SeedValue] {
        &self.spawn_key
    }
    /// The mixed entropy.
    pub fn pool(&self) -> &[u32] {
        &self.pool
    }
    /// Number of words in the pool.
    pub fn pool_size(&self) -> usize {
        self.pool.len()
    }
    /// How many children `spawn` has produced so far.
    pub fn n_children_spawned(&self) -> u32 {
        self.n_children_spawned.load(Ordering::Relaxed)
    }

    /// `n_words` words of 32 bits. The same call always gives the same words.
    pub fn generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>> {
        words_from_pool(&self.pool, n_words)
    }

    /// `n_words` words of 64 bits, each made of two consecutive 32-bit words, the lower
    /// half first.
    pub fn generate_state_u64(&self, n_words: usize) -> Result<Vec<u64>> {
        // Counts that overflow are refused like any other impossible size.
        let halves = self.generate_state_u32(n_words.saturating_mul(2))?;
        let mut state = zeroed(n_words)?;
        for (word, &[lo, hi]) in state.iter_mut().zip(halves.as_chunks::<2>().0) {
            *word = lo as u64 | (hi as u64) << 32;
        }
        Ok(state)
    }

    /// `SeedSequence.generate_state(n_words, dtype)`: an array of `uint32` or `uint64`. Other
    /// dtypes are a `ValueError`.
    pub fn generate_state(&self, n_words: usize, dtype: &DType) -> Result<NdArray> {
        if *dtype == DType::U32 {
            Ok(NdArray::from_vec(self.generate_state_u32(n_words)?))
        } else if *dtype == DType::U64 {
            Ok(NdArray::from_vec(self.generate_state_u64(n_words)?))
        } else {
            bail!(Value, "only support uint32 or uint64")
        }
    }

    /// `n_children` independent sequences with the spawn keys `spawn_key + (i,)`.
    ///
    /// `i` continues from the last call, also when several threads or generators share
    /// this sequence. Fails with an `OverflowError` if the count of children
    /// would exceed 32 bits.
    pub fn spawn(&self, n_children: isize) -> Result<Vec<SeedSequence>> {
        let n = child_count(n_children)?;
        let mut first = self.n_children_spawned();
        let end = loop {
            // NumPy never stops counting if the end does not fit.
            let end = u32::try_from(n).ok().and_then(|n| first.checked_add(n));
            let end =
                end.ok_or_else(|| err!(Overflow, "value too large to convert to uint32_t"))?;
            let relaxed = Ordering::Relaxed;
            match self.n_children_spawned.compare_exchange(first, end, relaxed, relaxed) {
                Ok(_) => break end,
                Err(now) => first = now,
            }
        };
        let mut opts = SeedSequenceOpts {
            spawn_key: self.spawn_key.clone(),
            pool_size: self.pool_size(),
            n_children_spawned: 0,
        };
        opts.spawn_key.push(0.into());
        (first..end)
            .map(|i| {
                *opts.spawn_key.last_mut().unwrap() = i.into();
                SeedSequence::with_opts(Some(self.entropy.clone()), &opts)
            })
            .collect()
    }
}

impl ISeedSequence for SeedSequence {
    fn generate_state_u32(&self, n_words: usize) -> Result<Vec<u32>> {
        self.generate_state_u32(n_words)
    }
    fn generate_state_u64(&self, n_words: usize) -> Result<Vec<u64>> {
        self.generate_state_u64(n_words)
    }
    fn spawn(&self, n_children: isize) -> Result<Vec<Arc<dyn ISeedSequence>>> {
        let children = self.spawn(n_children)?;
        Ok(children.into_iter().map(|c| Arc::new(c) as Arc<dyn ISeedSequence>).collect())
    }
}

/// A clone counts its children separately from then on.
impl Clone for SeedSequence {
    fn clone(&self) -> Self {
        SeedSequence {
            entropy: self.entropy.clone(),
            spawn_key: self.spawn_key.clone(),
            pool: self.pool.clone(),
            n_children_spawned: AtomicU32::new(self.n_children_spawned()),
        }
    }
}

/// `repr(seed_sequence)`: arguments that differ from their defaults, one per line.
impl fmt::Display for SeedSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SeedSequence(\n    entropy={},\n", self.entropy)?;
        if !self.spawn_key.is_empty() {
            writeln!(f, "    spawn_key={},", TupleRepr(&self.spawn_key))?;
        }
        if self.pool_size() != DEFAULT_POOL_SIZE {
            writeln!(f, "    pool_size={},", self.pool_size())?;
        }
        if self.n_children_spawned() != 0 {
            writeln!(f, "    n_children_spawned={},", self.n_children_spawned())?;
        }
        f.write_str(")")
    }
}
impl fmt::Debug for SeedSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

fn hashmix(value: u32, hash: &mut u32) -> u32 {
    let mut v = value ^ *hash;
    *hash = hash.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let v = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    v ^ (v >> XSHIFT)
}

/// `SeedSequence.pool` for the words of the entropy, which end with those of the spawn key.
pub fn entropy_pool(entropy: &[u32], pool_size: usize) -> Result<Vec<u32>> {
    let mut pool: Vec<u32> = zeroed(pool_size)?;
    let mut hash = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        // Keep running the hash when the entropy is shorter than the pool.
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hash);
    }
    // Let late words affect early ones.
    for src in 0..pool.len() {
        for dst in 0..pool.len() {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut hash));
            }
        }
    }
    for &word in entropy.iter().skip(pool.len()) {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(word, &mut hash));
        }
    }
    Ok(pool)
}

/// `SeedSequence.generate_state(n_words)` for the pool of a sequence.
pub fn words_from_pool(pool: &[u32], n_words: usize) -> Result<Vec<u32>> {
    let mut state = zeroed(n_words)?;
    let mut hash = INIT_B;
    for (word, &data) in state.iter_mut().zip(pool.iter().cycle()) {
        let mut v = data ^ hash;
        hash = hash.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash);
        *word = v ^ (v >> XSHIFT);
    }
    Ok(state)
}

fn assemble_entropy(
    entropy: &SeedValue,
    spawn_key: &[SeedValue],
    pool_size: usize,
) -> Result<Vec<u32>> {
    let mut words = coerce_to_uint32_array(entropy)?;
    let key = coerce_items(spawn_key)?;
    if !key.is_empty() && words.len() < pool_size {
        // Without the padding a spawn key could be mistaken for entropy. Sequences
        // without a key stay unpadded because older NumPy versions did not pad.
        words.resize(pool_size, 0);
    }
    words.extend(key);
    Ok(words)
}
