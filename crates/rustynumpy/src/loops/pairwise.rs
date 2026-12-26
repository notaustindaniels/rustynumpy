//! Sums of floating point numbers, ported from `loops_utils.h.src`.
//!
//! They are pairwise: the sums of both halves of the elements are added, and so on down
//! to small blocks. That is more accurate than adding one element after the other. The
//! order is part of the result, but does not depend on the instruction set, so NumPy's
//! sums can be reproduced exactly.

use crate::math::{Complex, Float, fpstatus};
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::ops::Add;

/// Sums of up to this many numbers use eight accumulators, larger ones are split
/// (`PW_BLOCKSIZE`).
const BLOCK: usize = 128;

/// How many of `n` numbers belong to the first half: a multiple of the number of
/// accumulators.
#[inline(always)]
fn half(n: usize) -> usize {
    n / 2 - n / 2 % 8
}

/// Numbers to add up.
///
/// This is a trait and not a closure, because the code must be inlined into the loops for
/// every instruction set, and closures need not be.
trait Addends<S> {
    /// The sum of the `n` numbers from `start` on, or `None` if NumPy splits that many.
    fn sum(&self, start: usize, n: usize) -> Option<S>;
}

/// Adds the sums of the two halves of `len` addends, which are split as well if there are
/// too many.
///
/// A recursive function could not be inlined, hence the explicit stack.
#[inline(always)]
fn total<S: Copy + Add<Output = S>>(addends: &impl Addends<S>, len: usize) -> S {
    /// A sum that waits for its operands.
    #[derive(Clone, Copy)]
    struct Pending<S> {
        /// The size of the second half.
        second: usize,
        /// The sum of the first half, once that is known.
        first: Option<S>,
    }
    // Every level at least halves the length, up to rounding.
    let mut stack = [const { MaybeUninit::<Pending<S>>::uninit() }; usize::BITS as usize];
    let mut depth = 0;
    let (mut start, mut n) = (0, len);
    loop {
        let mut total = loop {
            if let Some(sum) = addends.sum(start, n) {
                break sum;
            }
            let first = half(n);
            stack[depth].write(Pending {
                second: n - first,
                first: None,
            });
            depth += 1;
            n = first;
        };
        start += n;
        loop {
            if depth == 0 {
                return total;
            }
            // SAFETY: the entries below `depth` have been written.
            let pending = unsafe { stack[depth - 1].assume_init_mut() };
            match pending.first {
                Some(first) => {
                    total = first + total;
                    depth -= 1;
                }
                None => {
                    pending.first = Some(total);
                    n = pending.second;
                    break;
                }
            }
        }
    }
}

/// What sums need to know about numbers.
pub(super) trait Number: Copy + Add<Output = Self> {
    /// The sum of no numbers. It is negative, so that the sum of nothing but negative zeros
    /// is one as well.
    fn zero() -> Self;
}

impl<T: Float> Number for T {
    #[inline(always)]
    fn zero() -> T {
        -T::ZERO
    }
}

/// The parts of a complex number.
#[derive(Clone, Copy)]
pub(super) struct Pair<T>(pub(super) T, pub(super) T);

impl<T: Add<Output = T>> Add for Pair<T> {
    type Output = Pair<T>;

    #[inline(always)]
    fn add(self, other: Pair<T>) -> Pair<T> {
        Pair(self.0 + other.0, self.1 + other.1)
    }
}

impl<T: Number> Number for Pair<T> {
    #[inline(always)]
    fn zero() -> Pair<T> {
        Pair(T::zero(), T::zero())
    }
}

/// A number whose additions the compiler cannot compute together with others.
#[derive(Clone, Copy)]
struct Single<T>(T);

impl<T: Float> Add for Single<T> {
    type Output = Single<T>;

    #[inline(always)]
    fn add(self, other: Single<T>) -> Single<T> {
        Single((self.0.opaque() + other.0.opaque()).opaque())
    }
}

impl<T: Float> Number for Single<T> {
    #[inline(always)]
    fn zero() -> Single<T> {
        Single(-T::ZERO)
    }
}

/// Evaluates the first expression, and if that raises floating point flags, the second one
/// instead. Both must have the same value.
///
/// The first one may be vectorised. If a register is half empty, the compiler adds whatever
/// is in the other half, and that may raise flags, too.
macro_rules! with_exact_flags {
    ($fast:expr, $exact:expr) => {{
        let before = fpstatus::get();
        let sum = $fast;
        // Or the compiler might move a part of the computation behind the next line.
        black_box(&sum);
        if fpstatus::get() == before {
            sum
        } else {
            fpstatus::restore(before);
            $exact
        }
    }};
}

/// `@TYPE@_pairwise_sum` for the elements `get(0)` to `get(len - 1)`.
#[inline(always)]
pub(super) fn sum<T: Float>(len: usize, get: impl Fn(usize) -> T) -> T {
    if len < 8 {
        return block_sum(len, get);
    }
    with_exact_flags!(total(&Numbers(&get), len), one_by_one(len, get))
}

/// The complex `@TYPE@_pairwise_sum` for the numbers `get(0)` to `get(len - 1)`.
#[inline(always)]
pub(super) fn complex_sum<T: Float>(len: usize, get: impl Fn(usize) -> Complex<T>) -> Complex<T> {
    let pair = |i| {
        let z = get(i);
        Pair(z.re, z.im)
    };
    // NumPy counts the parts, so that the blocks are the same as for real numbers.
    let Pair(re, im) = with_exact_flags!(
        total(&ComplexNumbers(&pair), 2 * len),
        pairs_one_by_one(len, pair)
    );
    Complex::new(re, im)
}

/// [`sum`] for contiguous elements.
#[inline(always)]
pub(super) fn sum_slice<T: Float>(items: &[T]) -> T {
    let len = items.len();
    if len < 8 {
        return block_sum(len, |i| items[i]);
    }
    with_exact_flags!(total(&Slice(items), len), one_by_one(len, |i| items[i]))
}

/// [`complex_sum`] for contiguous elements.
#[inline(always)]
pub(super) fn complex_sum_slice<T: Float>(items: &[Complex<T>]) -> Complex<T> {
    let len = items.len();
    // SAFETY: a complex number is laid out like an array of its two parts.
    let parts = unsafe { std::slice::from_raw_parts(items.as_ptr().cast::<T>(), 2 * len) };
    let Pair(re, im) = with_exact_flags!(
        total(&Slice(parts), 2 * len),
        pairs_one_by_one(len, |i| Pair(items[i].re, items[i].im))
    );
    Complex::new(re, im)
}

/// [`sum`] without vectorisation.
#[inline(never)]
fn one_by_one<T: Float>(len: usize, get: impl Fn(usize) -> T) -> T {
    total(&Numbers(|i| Single(get(i))), len).0
}

/// [`complex_sum`] without vectorisation.
#[inline(never)]
fn pairs_one_by_one<T: Float>(len: usize, get: impl Fn(usize) -> Pair<T>) -> Pair<T> {
    let pair = |i| {
        let Pair(re, im) = get(i);
        Pair(Single(re), Single(im))
    };
    let Pair(re, im) = total(&ComplexNumbers(pair), 2 * len);
    Pair(re.0, im.0)
}

/// Real numbers given by a function of the index.
struct Numbers<F>(F);

impl<N: Number, F: Fn(usize) -> N> Addends<N> for Numbers<F> {
    #[inline(always)]
    fn sum(&self, start: usize, n: usize) -> Option<N> {
        if n > BLOCK {
            return None;
        }
        Some(block_sum(n, |i| self.0(start + i)))
    }
}

/// The sum of up to [`BLOCK`] numbers.
#[inline(always)]
fn block_sum<N: Number>(len: usize, get: impl Fn(usize) -> N) -> N {
    if len < 8 {
        return (0..len).fold(N::zero(), |sum, i| sum + get(i));
    }
    let mut r: [N; 8] = std::array::from_fn(&get);
    let whole = len - len % 8;
    for i in (8..whole).step_by(8) {
        for k in 0..8 {
            r[k] = r[k] + get(i + k);
        }
    }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    (whole..len).fold(sum, |sum, i| sum + get(i))
}

/// Complex numbers given by a function of the index. Each counts as two addends.
struct ComplexNumbers<F>(F);

impl<N: Number, F: Fn(usize) -> Pair<N>> Addends<Pair<N>> for ComplexNumbers<F> {
    #[inline(always)]
    fn sum(&self, start: usize, n: usize) -> Option<Pair<N>> {
        if n > BLOCK {
            return None;
        }
        let n = n / 2;
        let get = |i: usize| self.0(start / 2 + i);
        if n < 4 {
            return Some((0..n).fold(Pair::zero(), |sum, i| sum + get(i)));
        }
        let mut r: [Pair<N>; 4] = std::array::from_fn(get);
        let whole = n - n % 4;
        for i in (4..whole).step_by(4) {
            for k in 0..4 {
                r[k] = r[k] + get(i + k);
            }
        }
        let sum = (r[0] + r[1]) + (r[2] + r[3]);
        Some((whole..n).fold(sum, |sum, i| sum + get(i)))
    }
}

/// What to do with accumulators: the sum of real numbers, or of complex numbers whose parts
/// are given in turn.
trait Accumulated<T>: Number {
    /// The sum of the accumulators. Number `i` has the elements `i`, `i + 8` and so on.
    fn of(r: [T; 8]) -> Self;

    /// Adds one element after the other.
    fn plus_each(self, rest: &[T]) -> Self;
}

impl<T: Float> Accumulated<T> for T {
    #[inline(always)]
    fn of(r: [T; 8]) -> T {
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    }

    #[inline(always)]
    fn plus_each(self, rest: &[T]) -> T {
        rest.iter().fold(self, |sum, &x| sum + x)
    }
}

impl<T: Float> Accumulated<T> for Pair<T> {
    #[inline(always)]
    fn of(r: [T; 8]) -> Pair<T> {
        Pair((r[0] + r[2]) + (r[4] + r[6]), (r[1] + r[3]) + (r[5] + r[7]))
    }

    #[inline(always)]
    fn plus_each(self, rest: &[T]) -> Pair<T> {
        let (pairs, _) = rest.as_chunks::<2>();
        pairs.iter().fold(self, |sum, &[re, im]| sum + Pair(re, im))
    }
}

/// Contiguous numbers, or the parts of contiguous complex numbers.
///
/// NumPy sums one block after the other, and there each step waits for the one before. But
/// blocks do not depend on each other, so this works on up to four at a time.
struct Slice<'a, T>(&'a [T]);

impl<T: Float, S: Accumulated<T>> Addends<S> for Slice<'_, T> {
    #[inline(always)]
    fn sum(&self, start: usize, n: usize) -> Option<S> {
        let items = &self.0[start..start + n];
        if n <= BLOCK {
            return Some(match items.split_first_chunk() {
                Some((accumulators, rest)) => finish(*accumulators, rest),
                None => S::zero().plus_each(items),
            });
        }
        let first = half(n);
        let second = n - first;
        if second <= BLOCK {
            let [a, b] = sum_blocks::<T, S, 2>(items, [first, second]);
            return Some(a + b);
        }
        let (a, c) = (half(first), half(second));
        let (b, d) = (first - a, second - c);
        if first <= BLOCK || b > BLOCK || d > BLOCK {
            return None;
        }
        let [a, b, c, d] = sum_blocks::<T, S, 4>(items, [a, b, c, d]);
        Some((a + b) + (c + d))
    }
}

/// The sums of `N` blocks of the given lengths, which must be at least 8, one after the
/// other in `items`.
#[inline(always)]
fn sum_blocks<T: Float, S: Accumulated<T>, const N: usize>(
    items: &[T],
    lens: [usize; N],
) -> [S; N] {
    // Loops instead of `array::map`, which is not always inlined.
    let mut remaining = items;
    let mut blocks = [items; N];
    let mut rows = BLOCK;
    for i in 0..N {
        (blocks[i], remaining) = remaining.split_at(lens[i]);
        rows = rows.min(lens[i] / 8);
    }
    let mut whole: [&[[T; 8]]; N] = [&[]; N];
    let mut accumulators = [[T::ZERO; 8]; N];
    for i in 0..N {
        whole[i] = &blocks[i].as_chunks::<8>().0[..rows];
        accumulators[i] = whole[i][0];
    }
    for row in 1..rows {
        for (r, block) in accumulators.iter_mut().zip(&whole) {
            for k in 0..8 {
                r[k] += block[row][k];
            }
        }
    }
    let mut sums = [S::zero(); N];
    for i in 0..N {
        sums[i] = finish(accumulators[i], &blocks[i][8 * rows..]);
    }
    sums
}

/// The sum of a block, given the accumulators for its beginning and all other elements.
#[inline(always)]
fn finish<T: Float, S: Accumulated<T>>(mut r: [T; 8], rest: &[T]) -> S {
    let (rows, rest) = rest.as_chunks::<8>();
    for row in rows {
        for k in 0..8 {
            r[k] += row[k];
        }
    }
    S::of(r).plus_each(rest)
}
