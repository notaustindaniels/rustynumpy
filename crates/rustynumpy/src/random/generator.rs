//! `np.random.Generator`, without the distributions.

use super::bit_generators::Bits;
use super::draw::{IntoDraw, Outcome};
use super::integers::{IntegerRange, integers};
use super::kernel::bounded::random_bytes;
use super::kernel::distributions::BinomialCache;
use super::sampling::{self, Choice, Shuffle};
use super::{BitGenerator, PCG64, Seed};
use crate::args::{Integer, IntoAxes};
use crate::error::Result;
use crate::{Array, ArrayLike};
use rustynumpy_core as engine;

/// `np.random.Generator`: makes random numbers of all kinds out of the bits of a [`BitGenerator`].
///
/// [`np::random::default_rng`](default_rng) is the usual way to get one:
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::default_rng(42)?;
/// let die: i64 = rng.integers(1..=6, ())?;
/// let dice: np::Array = rng.integers(1..=6, (100, 2))?;
/// let noise = rng.normal(0.0, 0.1, 50)?;
/// let mut names = vec!["Ada", "Grace", "Emmy"];
/// rng.shuffle(&mut names, ())?;
/// # assert!(die <= 6 && dice.size() == 200 && noise.size() == 50 && names.len() == 3);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Each thread needs its own generator, since it changes with every number:
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::default_rng(42)?;
/// let mut sums = Vec::new();
/// std::thread::scope(|scope| {
///     let mut threads = Vec::new();
///     for mut rng in rng.spawn(4)? {
///         threads.push(scope.spawn(move || rng.random(1000)?.sum(())));
///     }
///     for thread in threads {
///         sums.push(thread.join().unwrap()?);
///     }
///     Ok::<(), np::Error>(())
/// })?;
/// assert_ne!(sums[0], sums[1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// A clone makes the same numbers as the original.
#[derive(Clone, Debug)]
pub struct Generator {
    pub(super) bits: Bits,
    pub(super) binomial: BinomialCache,
}

/// `np.random.default_rng(seed)`: a new generator with [`PCG64`], the usual start for random
/// numbers.
///
/// ```
/// # use rustynumpy as np;
/// // The same numbers every time:
/// let mut rng = np::random::default_rng(42)?;
/// assert_eq!(rng.random(2)?.round(4)?, [0.774, 0.4389]);
/// // Other ones every time:
/// let mut rng = np::random::default_rng(())?;
/// assert!(rng.random(())? < 1.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// See [`Seed`] for what the seed can be. For another bit generator, there is [`Generator::new`].
///
/// # Errors
/// If the seed is negative, or no integer.
#[track_caller]
pub fn default_rng(seed: impl Seed) -> Result<Generator> {
    Ok(Generator::new(PCG64::from_sequence(
        seed.into_seed_sequence()?,
    )))
}

impl Generator {
    /// `np.random.Generator(bit_generator)`
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::{Generator, MT19937};
    /// let mut rng = Generator::new(MT19937::new(12345)?);
    /// assert_eq!(rng.integers(0..100, 4)?.shape(), [4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn new(bit_generator: impl Into<BitGenerator>) -> Generator {
        Generator {
            bits: Bits(bit_generator.into()),
            binomial: BinomialCache::default(),
        }
    }

    /// `rng.bit_generator`: where the bits come from.
    pub fn bit_generator(&self) -> &BitGenerator {
        &self.bits.0
    }

    /// `rng.bit_generator`, to change its state.
    pub fn bit_generator_mut(&mut self) -> &mut BitGenerator {
        &mut self.bits.0
    }

    /// `rng.spawn(n_children)`: new generators that are independent of this one and of each other,
    /// for threads, for example.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let mut children = rng.spawn(2)?;
    /// assert_ne!(children[0].random(())?, children[1].random(())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the number is negative, or the bit generator was not made from a seed.
    #[track_caller]
    pub fn spawn(&mut self, n_children: impl Integer) -> Result<Vec<Generator>> {
        let children = self.bits.0.spawn(n_children)?;
        Ok(children.into_iter().map(Generator::new).collect())
    }

    /// `rng.integers(low, high, size, dtype, endpoint)`: integers from a range, which all have the
    /// same probability.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Draw;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.integers(0..10, 10)?, [4, 5, 7, 9, 0, 1, 8, 9, 2, 3]);
    /// let die = rng.integers(1..=6, ())?;
    /// assert!((1..=6).contains(&die));
    ///
    /// // Another range for each number:
    /// let each = rng.integers(([0, 100], [10, 200]), ())?;
    /// assert_eq!(each.shape(), [2]);
    ///
    /// let image = rng.integers(0..256, Draw::new().size((4, 4)).dtype(np::uint8))?;
    /// assert_eq!(image.dtype(), np::uint8);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// See [`IntegerRange`] for the ways to write the range. The numbers are of the type `int64`
    /// if there is no dtype.
    ///
    /// # Errors
    /// If the range is empty, or does not fit into the dtype, or if the shapes do not fit together.
    #[track_caller]
    pub fn integers<R: IntegerRange, S: IntoDraw>(
        &mut self,
        range: R,
        size: S,
    ) -> Result<R::Drawn<S::Drawn<i64>>> {
        let values = integers(&mut self.bits, &range, size.into_draw(), false)?;
        Ok(Outcome::of(values))
    }

    /// `rng.bytes(length)`: random bytes.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.bytes(5)?, b"\xff\xe4\"y\xf3");
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the length is negative.
    #[track_caller]
    pub fn bytes(&mut self, length: impl Integer) -> Result<Vec<u8>> {
        Ok(bytes(&mut self.bits, length)?)
    }

    /// `rng.choice(a, size, replace, p, axis, shuffle)`: elements of an array or list, or for a
    /// number `n` of the integers from 0 up to it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Choice;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.choice(5, 3)?, [2, 2, 3]);
    /// let colors = rng.choice(["red", "green", "blue"], (2, 4))?;
    /// assert_eq!(colors.shape(), [2, 4]);
    /// let one: i64 = rng.choice([10, 20, 30], ())?.item()?;
    /// assert!(one % 10 == 0);
    ///
    /// // Three different rows of a matrix:
    /// let rows = np::arange(20)?.reshape((10, 2))?;
    /// let sample = rng.choice(&rows, Choice::new().size(3).replace(false))?;
    /// assert_eq!(sample.shape(), [3, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The result is always an array, one without dimensions if there is no size.
    ///
    /// # Errors
    /// If there is nothing to choose from, there are not enough elements without `replace`, or `p`
    /// has another length than the axis or does not add up to 1.
    #[track_caller]
    pub fn choice(&mut self, a: impl ArrayLike, options: impl Into<Choice>) -> Result<Array> {
        let (a, options) = (a.asarray(), options.into());
        Ok(sampling::choice(&mut self.bits, &a, &options, false)?)
    }

    /// `rng.shuffle(x, axis)`: changes the order of the parts of an array along an axis, the first
    /// one by default, or of the elements of a slice or `Vec` of any type.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let mut a = np::arange(10)?;
    /// rng.shuffle(&mut a, ())?;
    /// assert_eq!(a, [8, 4, 7, 0, 1, 2, 5, 9, 6, 3]);
    ///
    /// let mut table = np::zeros((4, 3), ())?;
    /// rng.shuffle(&mut table, ())?; // the rows
    /// rng.shuffle(&mut table, 1)?; // the columns
    ///
    /// let mut words = vec![String::from("a"), String::from("b")];
    /// rng.shuffle(&mut words, ())?;
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// [`permutation`](Generator::permutation) makes a new array instead, and
    /// [`permuted`](Generator::permuted) gives each row an order of its own.
    ///
    /// # Errors
    /// If there is no such axis. A slice only has the axis 0.
    #[track_caller]
    pub fn shuffle(&mut self, x: &mut (impl Shuffle + ?Sized), axis: impl IntoAxes) -> Result<()> {
        let axis = axis.into_axes().one(Some(0))?.unwrap_or(0);
        Ok(x.shuffle(&mut self.bits, axis)?)
    }

    /// `rng.permutation(x, axis)`: a copy of an array with the parts along an axis in another
    /// order, or for a number `n` the integers from 0 up to it in a random order.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.permutation(10, ())?, [8, 4, 7, 0, 1, 2, 5, 9, 6, 3]);
    /// let words = rng.permutation(["one", "two", "three"], ())?;
    /// assert_eq!(words.shape(), [3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The numbers from 0 to `n` are good to bring several arrays in the same new order:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// # let mut rng = np::random::default_rng(1)?;
    /// let (x, y) = (np::arange(5)?, np::arange(5)? * 10);
    /// let order = rng.permutation(5, ())?;
    /// assert_eq!(np::take(&x, &order, ())? * 10, np::take(&y, &order, ())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis.
    #[track_caller]
    pub fn permutation(&mut self, x: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
        let axis = axis.into_axes().one(Some(0))?.unwrap_or(0);
        Ok(sampling::permutation(
            &mut self.bits,
            &x.asarray(),
            axis,
            false,
        )?)
    }

    /// `rng.permuted(x, axis)`: a copy of an array in which each row, or whatever goes along the
    /// axis, has another order. Without an axis, all elements change their places.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let x = np::arange(24)?.reshape((3, 8))?;
    /// let y = rng.permuted(&x, 1)?;
    /// assert_eq!(y, [
    ///     [5, 0, 1, 4, 2, 6, 3, 7],
    ///     [9, 14, 15, 10, 11, 12, 13, 8],
    ///     [17, 19, 16, 21, 20, 22, 23, 18],
    /// ]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis.
    #[track_caller]
    pub fn permuted(&mut self, x: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
        let axis = axis.into_axes().one(None)?;
        Ok(sampling::permuted(&mut self.bits, &x.asarray(), axis)?)
    }
}

/// `bytes`
pub(super) fn bytes(rng: &mut Bits, length: impl Integer) -> engine::Result<Vec<u8>> {
    let Ok(length) = usize::try_from(length.to_isize()) else {
        return Err(engine::Error::value("negative dimensions are not allowed"));
    };
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| engine::Error::memory("not enough memory"))?;
    bytes.resize(length, 0);
    random_bytes(rng, &mut bytes);
    Ok(bytes)
}
