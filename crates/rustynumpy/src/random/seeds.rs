//! Where the state of a bit generator comes from.

use super::kernel::SeedSequence as Sequence;
use super::kernel::seed_sequence::{Entropy, IntoSeedSequence, entropy_from_str};
use crate::args::{Integer, Operand};
use crate::dtype::{Kind, uint32, uint64};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType};
use rustynumpy_core as engine;
use rustynumpy_core::select::check_safe_cast;
use std::fmt;

/// `np.random.SeedSequence`: mixes entropy, so that also similar seeds lead to generators that have
/// nothing to do with each other.
///
/// Everything that takes a [`Seed`] uses one. It is only needed for independent streams, one for
/// each thread or experiment:
///
/// ```
/// # use rustynumpy as np;
/// use np::random::{SeedSequence, default_rng};
///
/// let mut root = SeedSequence::new(12345)?;
/// let mut rngs = Vec::new();
/// for child in root.spawn(3)? {
///     rngs.push(default_rng(child)?);
/// }
/// assert_ne!(rngs[0].random(())?, rngs[1].random(())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`Generator::spawn`](super::Generator::spawn) does the same in one step.
#[derive(Clone, PartialEq, Eq)]
pub struct SeedSequence(pub(super) Sequence);

/// What a random number generator can start from: a non-negative integer, a list or array of
/// them, a string with a large one (`"0x1f..."` or decimal digits), a [`SeedSequence`], or `()`
/// for one that is different every time.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a seed",
    label = "expected an integer, a list or array of integers, a `SeedSequence`, or `()`",
    note = "`Generator::new` makes a generator out of a bit generator"
)]
pub trait Seed {
    #[doc(hidden)]
    fn into_seed_sequence(self) -> engine::Result<SeedSequence>;
}

/// What [`RandomState`](super::RandomState) and [`np::random::seed`](super::seed) can start from:
/// an integer below 2³², a list or array of these, or `()` for something different every time.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a seed",
    label = "expected an integer below 2**32, a list or array of these, or `()`"
)]
pub trait LegacySeed {
    #[doc(hidden)]
    fn into_legacy_seed(self) -> engine::Result<LegacySeedKind>;
}

#[doc(hidden)]
#[derive(Debug)]
pub enum LegacySeedKind {
    /// Entropy of the operating system.
    Fresh,
    Number(u32),
    List(Vec<u32>),
}

impl SeedSequence {
    /// `np.random.SeedSequence(entropy)`
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::SeedSequence;
    /// let sequence = SeedSequence::new(42)?;
    /// assert_eq!(sequence.generate_state(2, ())?, [3444837047u32, 2669555309]);
    ///
    /// // Without a seed: note it down to repeat the calculation.
    /// let sequence = SeedSequence::new(())?;
    /// assert_eq!(SeedSequence::new(sequence.entropy())?, sequence);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a number is negative or none, or a string does not contain one.
    #[track_caller]
    pub fn new(entropy: impl Seed) -> Result<SeedSequence> {
        Ok(entropy.into_seed_sequence()?)
    }

    /// `spawn_key=`: with another position in the tree of sequences that [`spawn`](Self::spawn)
    /// makes. This gives a child without the parent:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::SeedSequence;
    /// let children = SeedSequence::new(42)?.spawn(5)?;
    /// assert_eq!(children[3], SeedSequence::new(42)?.with_spawn_key([3])?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a number is negative or none.
    #[track_caller]
    pub fn with_spawn_key(&self, spawn_key: impl ArrayLike) -> Result<SeedSequence> {
        let key = words(&spawn_key.asarray())?;
        let old = &self.0;
        Ok(SeedSequence(build(
            old,
            key,
            old.pool_size(),
            old.n_children_spawned(),
        )?))
    }

    /// `pool_size=`: with another number of 32-bit words for the entropy. The default is 4, and 8
    /// is good for large programs that need even more independent streams.
    ///
    /// # Errors
    /// If this is less than 4.
    #[track_caller]
    pub fn with_pool_size(&self, pool_size: impl Integer) -> Result<SeedSequence> {
        let pool_size = usize::try_from(pool_size.to_isize()).unwrap_or(0);
        let old = &self.0;
        let key = old.spawn_key().to_vec();
        Ok(SeedSequence(build(
            old,
            key,
            pool_size,
            old.n_children_spawned(),
        )?))
    }

    /// `n_children_spawned=`: as if [`spawn`](Self::spawn) had been called for as many children.
    /// Together with the other attributes, this restores a sequence that was stored.
    ///
    /// # Errors
    /// If the number is negative, or does not fit into 32 bits.
    #[track_caller]
    pub fn with_n_children_spawned(&self, n: impl Integer) -> Result<SeedSequence> {
        let n = u32::try_from(n.to_isize())
            .map_err(|_| engine::Error::overflow("value too large to convert to uint32_t"))?;
        let old = &self.0;
        Ok(SeedSequence(build(
            old,
            old.spawn_key().to_vec(),
            old.pool_size(),
            n,
        )?))
    }

    /// `sequence.spawn(n_children)`: new sequences that are independent of this one and of each
    /// other. This one remembers how many there were, so that the next call makes different
    /// ones.
    ///
    /// # Errors
    /// If the number is negative, or there are too many of them.
    #[track_caller]
    pub fn spawn(&mut self, n_children: impl Integer) -> Result<Vec<SeedSequence>> {
        Ok(self.children(n_children.to_isize())?)
    }

    pub(super) fn fresh() -> SeedSequence {
        SeedSequence(Sequence::from_os_entropy())
    }

    pub(super) fn children(&mut self, n_children: isize) -> engine::Result<Vec<SeedSequence>> {
        let n = usize::try_from(n_children)
            .map_err(|_| engine::Error::value("n_children must be non-negative"))?;
        let children = self.0.spawn(n)?;
        Ok(children.into_iter().map(SeedSequence).collect())
    }

    /// `sequence.generate_state(n_words, dtype)`: numbers that depend on all of the entropy, for
    /// the state of a bit generator. The dtype is `np::uint32` or `np::uint64`, and `()` stands for
    /// the former.
    ///
    /// # Errors
    /// If the number is negative, or the dtype is another one.
    #[track_caller]
    pub fn generate_state(&self, n_words: impl Integer, dtype: impl IntoDType) -> Result<Array> {
        let dtype = dtype.into_dtype()?.unwrap_or(uint32);
        let n = usize::try_from(n_words.to_isize())
            .map_err(|_| engine::Error::value("negative dimensions are not allowed"))?;
        if dtype == uint32 {
            Ok(Array::of_vec(self.0.generate_state_u32(n)))
        } else if dtype == uint64 {
            Ok(Array::of_vec(self.0.generate_state_u64(n)))
        } else {
            Err(engine::Error::value("only support uint32 or uint64"))?
        }
    }

    /// `sequence.entropy` in pieces of 32 bits, the lowest first. A sequence can be made from it.
    pub fn entropy(&self) -> &[u32] {
        self.0.entropy()
    }

    /// `sequence.spawn_key`: the position in the tree of sequences.
    pub fn spawn_key(&self) -> &[u32] {
        self.0.spawn_key()
    }

    /// `sequence.pool_size`
    pub fn pool_size(&self) -> usize {
        self.0.pool_size()
    }

    /// `sequence.pool`: the mixed entropy.
    pub fn pool(&self) -> &[u32] {
        self.0.pool()
    }

    /// `sequence.n_children_spawned`
    pub fn n_children_spawned(&self) -> usize {
        self.0.n_children_spawned() as usize
    }
}

/// The same entropy with other parameters.
fn build(
    old: &Sequence,
    spawn_key: Vec<u32>,
    pool_size: usize,
    n_children_spawned: u32,
) -> engine::Result<Sequence> {
    let entropy = old.entropy().to_vec();
    Ok(Sequence::with_options(
        entropy,
        spawn_key,
        pool_size,
        n_children_spawned,
    )?)
}

impl fmt::Debug for SeedSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeedSequence")
            .field("entropy", &self.entropy())
            .field("spawn_key", &self.spawn_key())
            .field("pool_size", &self.pool_size())
            .field("n_children_spawned", &self.n_children_spawned())
            .finish()
    }
}

/// `_coerce_to_uint32_array`
fn words(seed: &ArrayView<'_>) -> engine::Result<Vec<u32>> {
    if seed.ndim() > 1 {
        return Err(engine::Error::type_(
            "SeedSequence does not accept nested sequences.",
        ));
    }
    let mut words = Vec::new();
    match seed.dtype().kind() {
        _ if seed.size() == 0 => {}
        Kind::SignedInteger => {
            for number in seed.to_vec::<i64>()? {
                let number = u64::try_from(number)
                    .map_err(|_| engine::Error::value("expected non-negative integer"))?;
                number.append_words(&mut words);
            }
        }
        Kind::UnsignedInteger => seed.to_vec::<u64>()?.append_words(&mut words),
        Kind::Str | Kind::String => {
            for text in seed.to_vec::<String>()? {
                words.extend(entropy_from_str(&text)?);
            }
        }
        _ if seed.ndim() == 0 => {
            return Err(engine::Error::type_(format!(
                "SeedSequence expects int or sequence of ints for entropy not {seed}"
            )));
        }
        _ => return Err(engine::Error::type_("seed must be integer")),
    }
    Ok(words)
}

/// Different every time.
impl Seed for () {
    fn into_seed_sequence(self) -> engine::Result<SeedSequence> {
        Ok(SeedSequence::fresh())
    }
}

#[diagnostic::do_not_recommend]
impl<T: ArrayLike> Seed for T {
    fn into_seed_sequence(self) -> engine::Result<SeedSequence> {
        Ok(SeedSequence(IntoSeedSequence::into_seed_sequence(words(
            &self.asarray(),
        )?)))
    }
}

impl Seed for u128 {
    fn into_seed_sequence(self) -> engine::Result<SeedSequence> {
        Ok(SeedSequence(IntoSeedSequence::into_seed_sequence(self)))
    }
}

impl Seed for SeedSequence {
    fn into_seed_sequence(self) -> engine::Result<SeedSequence> {
        Ok(self)
    }
}

impl Seed for &SeedSequence {
    fn into_seed_sequence(self) -> engine::Result<SeedSequence> {
        Ok(self.clone())
    }
}

/// Different every time.
impl LegacySeed for () {
    fn into_legacy_seed(self) -> engine::Result<LegacySeedKind> {
        Ok(LegacySeedKind::Fresh)
    }
}

/// `MT19937._legacy_seeding`
#[diagnostic::do_not_recommend]
impl<T: ArrayLike> LegacySeed for T {
    fn into_legacy_seed(self) -> engine::Result<LegacySeedKind> {
        const OUT_OF_RANGE: &str = "Seed must be between 0 and 2**32 - 1";
        let operand = self.operand();
        // An array with one number is the same as the number, but a list is not.
        let is_array = matches!(operand, Operand::Borrowed(_) | Operand::Owned(_));
        let seed = operand.into_view();
        let is_number = seed.ndim() == 0 || (is_array && seed.size() == 1);
        if is_number && seed.dtype().kind().is_integer() {
            let number = seed.only_item::<u32>();
            let number = number.map_err(|_| engine::Error::value(OUT_OF_RANGE))?;
            return Ok(LegacySeedKind::Number(number));
        }
        if seed.size() == 0 {
            return Err(engine::Error::value("Seed must be non-empty"));
        }
        check_safe_cast(seed.raw(), DType::of::<i64>().engine())?;
        let seed = if is_array { seed.squeeze(None)? } else { seed };
        if seed.ndim() != 1 {
            return Err(engine::Error::value("Seed array must be 1-d"));
        }
        let numbers = seed.to_vec::<i64>()?.into_iter().map(u32::try_from);
        match numbers.collect() {
            Ok(numbers) => Ok(LegacySeedKind::List(numbers)),
            Err(_) => Err(engine::Error::value(OUT_OF_RANGE)),
        }
    }
}
