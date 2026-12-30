//! Sorting and partitioning typed arrays.
//!
//! Ported from the dispatch code in `npysort/quicksort.hpp`,
//! `npysort/quicksort.cpp`, `npysort/selection.cpp` and
//! `npysort/npysort_methods.cpp`, and from the way `multiarray/item_selection.c`
//! calls it.
//!
//! NumPy's own algorithm for each case is in another module. This one decides
//! where a faster algorithm is certain to give the same result, namely when
//!
//! * all elements that compare equal have the same bits, as is the case for
//!   integers, so that a sorted array can look only one way, or
//! * the sort is stable, which also determines the result completely.

use crate::cpu::{SimdLevel, level};
use crate::error::{NoMemory, SortKind};
use crate::introsort::{heapsort, introsort};
use crate::key::{Datetime64, Kind, Rank, SortKey, before};
use crate::radix::{argradixsort, sort_bytes, sort_words};
use crate::select::{PivotStack, inexact, select};
use crate::seq::{Buffer, Indices, MergeSeq, RankedIndices, Values, infallible};
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use crate::simd;
use crate::timsort::{MergePolicy, timsort};
use core::cmp::Ordering;
use core::convert::Infallible;
use core::slice::from_raw_parts_mut;
use rnp_math::{c64, c128, f16};

/// Stands in for the vector sorts on targets that have none.
#[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
mod simd {
    pub(super) unsafe fn qsort<T>(_: *mut T, _: usize) -> bool {
        false
    }
    pub(super) unsafe fn qselect<T>(_: *mut T, _: usize, _: usize) -> bool {
        false
    }
    pub(super) unsafe fn argsort<T>(_: *const T, _: *mut isize, _: usize) -> bool {
        false
    }
    pub(super) unsafe fn argselect<T>(_: *const T, _: *mut isize, _: usize, _: usize) -> bool {
        false
    }
}

/// Up to this length the comparison sorts are fast enough. Most of them switch to
/// insertion sort at or below it.
pub(crate) const SMALL: usize = 24;

/// Runs NumPy's algorithm.
///
/// # Safety
/// `num` must not exceed the length of the sequence.
pub(crate) unsafe fn comparison_sort<S: MergeSeq<Err = Infallible>>(
    seq: &mut S,
    num: usize,
    kind: SortKind,
) -> Result<(), NoMemory> {
    unsafe {
        match kind {
            SortKind::Quick => infallible(introsort(seq, num)),
            SortKind::Heap => infallible(heapsort(seq, 0, num)),
            SortKind::Stable => {
                return timsort(seq, num, MergePolicy::Power).map_err(|_| NoMemory);
            }
        }
    }
    Ok(())
}

/// Whether the sequence consists of a few ascending and descending runs, which
/// timsort finds and merges faster than any other algorithm sorts the elements. Gives
/// up early if there are more than `limit` changes of direction.
///
/// # Safety
/// `num` must be at least 2 and not exceed the length of the sequence.
pub(crate) unsafe fn has_few_runs<S: MergeSeq<Err = Infallible>>(
    seq: &mut S,
    num: usize,
    limit: usize,
) -> bool {
    // SAFETY: all positions are less than `num`.
    let mut falls = |i: usize| infallible(unsafe { seq.lt(i, i - 1) });
    let mut falling = falls(1);
    let mut changes = 0;
    let mut start = 2;
    while start < num {
        let end = num.min(start + 128);
        for i in start..end {
            let next = falls(i);
            changes += (next != falling) as usize;
            falling = next;
        }
        if changes > limit {
            return false;
        }
        start = end;
    }
    true
}

/// Sorts `v` in place, from the largest to the smallest element if `descending`.
/// NaN and NaT go to the end in either case.
///
/// The result is bit for bit that of `v.sort(stable=..., descending=...)`. If the
/// sort is not stable that includes the order of negative and positive zeros and of
/// different NaN. On machines with AVX2 a quicksort of floats may even change the
/// number of negative zeros, because NumPy's does; see [`cpu`](crate::cpu).
///
/// Only a stable sort can fail.
pub fn sort<T: SortKey>(v: &mut [T], kind: SortKind, descending: bool) -> Result<(), NoMemory> {
    if descending {
        sort_in::<T, true>(v, kind)
    } else {
        sort_in::<T, false>(v, kind)
    }
}

fn sort_in<T: SortKey, const DESC: bool>(v: &mut [T], kind: SortKind) -> Result<(), NoMemory> {
    let n = v.len();
    // SAFETY: the pointers and the length belong to the slice.
    unsafe {
        if !DESC && kind == SortKind::Quick && simd::qsort(v.as_mut_ptr(), n) {
            return Ok(());
        }
        let mut seq = Values::<T, DESC>::new(v.as_mut_ptr());
        let small = if size_of::<T>() > 8 { 4 * SMALL } else { SMALL };
        let compare = n <= small
            || kind == SortKind::Stable
                && size_of::<T>() > 1
                && has_few_runs(&mut seq, n, 2 * size_of::<T>());
        if !compare && fast_sort::<T, DESC>(v, kind) {
            return Ok(());
        }
        comparison_sort(&mut Values::<T, DESC>::new(v.as_mut_ptr()), n, kind)
    }
}

/// Sorts with an algorithm that is faster than NumPy's if it is certain to give the
/// same result. Otherwise, or if there is not enough memory, returns false and leaves
/// `v` alone.
fn fast_sort<T: SortKey, const DESC: bool>(v: &mut [T], kind: SortKind) -> bool {
    let (p, n) = (v.as_mut_ptr(), v.len());
    // SAFETY: the kind identifies the type. The elements are treated either as what they
    // are or as integers of the same size and alignment. The sorts of integers only write
    // values that they have read, so booleans remain valid.
    let sorted = unsafe {
        match T::KIND {
            Kind::Bool | Kind::U8 => sort_bytes(from_raw_parts_mut(p.cast(), n), 0),
            Kind::I8 => sort_bytes(from_raw_parts_mut(p.cast(), n), 0x80),
            Kind::I16 => {
                simd::qsort(p, n) || sort_words(from_raw_parts_mut(p.cast(), n), 0x8000).is_ok()
            }
            Kind::U16 => {
                simd::qsort(p, n) || sort_words(from_raw_parts_mut(p.cast(), n), 0).is_ok()
            }
            // Another Python thread may change the array during a
            // detached sort. The standard library assumes a total order
            // and can panic if a key changes underneath it. Sort private
            // ranks on the scalar path, falling back to comparison_sort
            // if the temporary allocation fails.
            Kind::I32 | Kind::U32 | Kind::I64 | Kind::U64 => simd::qsort(p, n) || sort_by_rank(v),
            Kind::Datetime => {
                let counts = from_raw_parts_mut(p.cast::<i64>(), n);
                if !simd::qsort(counts.as_mut_ptr(), n) && !sort_by_rank(counts) {
                    return false;
                }
                if !DESC {
                    // NaT is the smallest integer, but belongs at the end.
                    let nats = counts.partition_point(|&x| x == Datetime64::NAT.0);
                    counts.rotate_left(nats);
                }
                true
            }
            Kind::C64 => sort_complex::<c64, f32>(from_raw_parts_mut(p.cast(), n)),
            Kind::Extended | Kind::ComplexExtended => false,
            Kind::C128 => sort_complex::<c128, f64>(from_raw_parts_mut(p.cast(), n)),
            // These take care of the direction themselves because of NaN.
            Kind::F16 => {
                return sort_floats::<f16, DESC>(from_raw_parts_mut(p.cast(), n), kind);
            }
            Kind::F32 => {
                return sort_floats::<f32, DESC>(from_raw_parts_mut(p.cast(), n), kind);
            }
            Kind::F64 => {
                return sort_floats::<f64, DESC>(from_raw_parts_mut(p.cast(), n), kind);
            }
        }
    };
    if sorted && DESC {
        v.reverse();
    }
    sorted
}

/// Sort integers in a private work buffer. Never pass a caller's array
/// directly to the standard library sort.
pub(crate) fn sort_private_integers<T: SortKey + Ord>(v: &mut [T]) {
    // SAFETY: the pointer and the length belong to the slice.
    if !unsafe { simd::qsort(v.as_mut_ptr(), v.len()) } {
        v.sort_unstable();
    }
}

/// The floating point types.
trait Float: SortKey {
    const ZERO: Self;
    const NEG_ZERO: Self;
    fn bits(self) -> u64;
    fn is_nan(self) -> bool;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.bits() & !Self::NEG_ZERO.bits() == 0
    }
}

macro_rules! float {
    ($($t:ty)*) => {$(
        impl Float for $t {
            const ZERO: $t = <$t>::from_bits(0);
            const NEG_ZERO: $t = <$t>::from_bits(1 << (8 * size_of::<$t>() - 1));
            #[inline(always)]
            fn bits(self) -> u64 {
                self.to_bits() as u64
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
        }
    )*};
}

float!(f16 f32 f64);

/// Which of the values that have several representations occur in an array.
#[derive(Clone, Copy)]
struct Special {
    zero: bool,
    neg_zero: bool,
    nan: bool,
}

fn find_special<T: Float>(v: &[T]) -> Special {
    let mut found = Special {
        zero: false,
        neg_zero: false,
        nan: false,
    };
    for &x in v {
        found.zero |= x.bits() == 0;
        found.neg_zero |= x.bits() == T::NEG_ZERO.bits();
        found.nan |= x.is_nan();
    }
    found
}

/// [`fast_sort`] for floats. An unstable algorithm sorts the numbers. Then this
/// function restores what a stable one would have preserved: the order of NaN and that
/// of zeros of different sign.
///
/// Another thread may change the array meanwhile. Then the numbers of NaN and zeros are
/// wrong, but nothing is accessed outside of the array and the buffers.
fn sort_floats<T: Float, const DESC: bool>(v: &mut [T], kind: SortKind) -> bool {
    let special = find_special(v);
    let mixed_zeros = special.zero && special.neg_zero;
    if kind != SortKind::Stable {
        // The algorithm matters if any elements are equal but not the same.
        let mut nans = v.iter().filter(|x| x.is_nan()).map(|x| x.bits());
        let mixed_nans = special.nan && nans.next().is_some_and(|nan| nans.any(|x| x != nan));
        if mixed_zeros || mixed_nans {
            return false;
        }
    }

    let nans = v.iter().filter(|x| special.nan && x.is_nan()).count();
    let zeros = v.iter().filter(|x| special.neg_zero && x.is_zero()).count();
    let Ok(saved_nans) = Buffer::<T>::with_len(nans) else {
        return false;
    };
    let Ok(signs) = Buffer::<bool>::with_len(if mixed_zeros { zeros } else { 0 }) else {
        return false;
    };

    let (numbers, tail) = if nans != 0 {
        let (mut kept, mut moved) = (0, 0);
        for i in 0..v.len() {
            let x = v[i];
            if x.is_nan() && moved < nans {
                // SAFETY: the buffer has room for `nans` elements.
                unsafe { *saved_nans.ptr().add(moved) = x };
                moved += 1;
            } else {
                v[kept] = x;
                kept += 1;
            }
        }
        v.split_at_mut(kept)
    } else {
        (v, &mut [][..])
    };
    let mut known_signs = 0;
    if mixed_zeros {
        for x in numbers.iter().filter(|x| x.is_zero()).take(zeros) {
            // SAFETY: the buffer has room for `zeros` elements.
            unsafe { *signs.ptr().add(known_signs) = x.bits() != 0 };
            known_signs += 1;
        }
    }

    // SAFETY: the pointer and the length belong to the slice.
    if !unsafe { simd::qsort(numbers.as_mut_ptr(), numbers.len()) } && !sort_by_rank(numbers) {
        let (p, n) = (numbers.as_mut_ptr(), numbers.len());
        // SAFETY: as above.
        unsafe { infallible(introsort(&mut Values::<T, false>::new(p), n)) };
    }
    if DESC {
        numbers.reverse();
    }

    if special.neg_zero {
        // Sorting has lost the signs.
        let start = numbers.partition_point(|x| before::<T, DESC>(x, &T::ZERO));
        for (i, x) in numbers[start..].iter_mut().take(zeros).enumerate() {
            // SAFETY: written above.
            let negative = !mixed_zeros || i < known_signs && unsafe { *signs.ptr().add(i) };
            *x = if negative { T::NEG_ZERO } else { T::ZERO };
        }
    }
    for (i, x) in tail.iter_mut().enumerate() {
        // SAFETY: written above. There are as many NaN as elements after the numbers.
        *x = unsafe { *saved_nans.ptr().add(i) };
    }
    true
}

/// Sorts keys in ascending order by turning them into integers and back. The signs of
/// zeros and the bits of NaN get lost. Returns false if there is not enough memory.
fn sort_by_rank<T: SortKey>(v: &mut [T]) -> bool {
    let Ok(buffer) = Buffer::<T::Rank>::with_len(v.len()) else {
        return false;
    };
    // SAFETY: the buffer has room for all ranks, which are written before the slice is created.
    let ranks = unsafe {
        for (i, key) in v.iter().enumerate() {
            *buffer.ptr().add(i) = key.rank::<false>();
        }
        from_raw_parts_mut(buffer.ptr(), v.len())
    };
    // SAFETY: the pointer and the length belong to the slice.
    if size_of::<T>() != 8 || !unsafe { simd::qsort(ranks.as_mut_ptr().cast::<u64>(), v.len()) } {
        ranks.sort_unstable();
    }
    for (key, &rank) in v.iter_mut().zip(&*ranks) {
        *key = T::from_rank(rank);
    }
    true
}

/// Sorts complex numbers in ascending order unless there are NaN or negative zeros,
/// which [`sort_by_rank`] does not preserve. Returns whether it did.
fn sort_complex<T: SortKey, F: Float>(v: &mut [T]) -> bool {
    const { assert!(size_of::<T>() == 2 * size_of::<F>() && align_of::<T>() == align_of::<F>()) };
    // SAFETY: complex numbers are pairs of floats.
    let parts = unsafe { from_raw_parts_mut(v.as_mut_ptr().cast::<F>(), 2 * v.len()) };
    let special = find_special(parts);
    !special.nan && !special.neg_zero && sort_by_rank(v)
}

/// Try NumPy's vector quicksort on an existing index array. Unlike
/// [`argsort`], the legacy dtype callbacks do not initialise the indices.
/// Returns false without writing if there is no vector kernel.
///
/// # Safety
/// The keys must be readable for `n` native values and the indices must
/// point to a writable, disjoint permutation of `0..n`.
pub unsafe fn try_argquicksort<T: SortKey>(keys: *const T, indices: *mut isize, n: usize) -> bool {
    // SAFETY: the index kernels gather from the supplied permutation.
    unsafe { simd::argsort(keys, indices, n) }
}

/// Fills `perm` with the indices that sort `keys`, NaN and NaT last.
///
/// The result is that of `keys.argsort(stable=..., descending=...)`, including the
/// order of equal keys if the sort is not stable. A stable sort leaves them in
/// their original order in both directions.
///
/// To sort by several keys see [`lexsort`](crate::lexsort).
///
/// # Panics
/// If the slices differ in length.
pub fn argsort<T: SortKey>(
    keys: &[T],
    perm: &mut [isize],
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    fill_identity(keys.len(), perm);
    if descending {
        argsort_in::<T, true>(keys, perm, kind)
    } else {
        argsort_in::<T, false>(keys, perm, kind)
    }
}

fn fill_identity(len: usize, perm: &mut [isize]) {
    assert_eq!(
        len,
        perm.len(),
        "the permutation must be as long as the keys"
    );
    for (i, p) in perm.iter_mut().enumerate() {
        *p = i as isize;
    }
}

/// `perm` must be the identity.
fn argsort_in<T: SortKey, const DESC: bool>(
    keys: &[T],
    perm: &mut [isize],
    kind: SortKind,
) -> Result<(), NoMemory> {
    let (k, p, n) = (keys.as_ptr(), perm.as_mut_ptr(), perm.len());
    // SAFETY: `k` points to `n` keys and `perm` contains their indices.
    unsafe {
        if kind == SortKind::Stable {
            return stable_argsort::<T, DESC>(k, perm);
        }
        if !DESC && kind == SortKind::Quick && simd::argsort(k, p, n) {
            return Ok(());
        }
        if n > SMALL
            && let Ok(ranks) = Buffer::<T::Rank>::with_len(n)
        {
            for (i, key) in keys.iter().enumerate() {
                *ranks.ptr().add(i) = key.rank::<DESC>();
            }
            unstable_argsort_ranks(ranks.ptr(), p, n, kind);
            return Ok(());
        }
        comparison_sort(&mut Indices::<T, DESC>::new(p, k), n, kind)
    }
}

/// Quicksort or heapsort of indices along with the ranks of their keys. The order of
/// equal keys is that of NumPy.
///
/// # Safety
/// Both pointers must be valid for `n` elements.
pub(crate) unsafe fn unstable_argsort_ranks<R: Rank>(
    ranks: *mut R,
    perm: *mut isize,
    n: usize,
    kind: SortKind,
) {
    debug_assert_ne!(kind, SortKind::Stable);
    let mut seq = RankedIndices::new(ranks, perm);
    // SAFETY: guaranteed by the caller.
    unsafe {
        match kind {
            SortKind::Heap => infallible(heapsort(&mut seq, 0, n)),
            _ => infallible(introsort(&mut seq, n)),
        }
    }
}

/// Stable sort of an existing permutation by the keys it refers to.
///
/// # Safety
/// Every element of `perm` must be a valid index into `keys`.
pub(crate) unsafe fn stable_argsort<T: SortKey, const DESC: bool>(
    keys: *const T,
    perm: &mut [isize],
) -> Result<(), NoMemory> {
    let (p, n) = (perm.as_mut_ptr(), perm.len());
    let mut seq = Indices::<T, DESC>::new(p, keys);
    // SAFETY: guaranteed by the caller.
    unsafe {
        if n > SMALL {
            if size_of::<T::Rank>() <= 2 {
                return argradixsort::<T, DESC>(keys, p, n);
            }
            if !has_few_runs(&mut seq, n, 2 * size_of::<T::Rank>())
                && stable_argsort_ranks(p, n, |index| (*keys.offset(index)).rank::<DESC>())
            {
                return Ok(());
            }
        }
        comparison_sort(&mut seq, n, SortKind::Stable)
    }
}

/// Stable sort of the `n` indices in `perm` by the rank of the key that each refers to.
/// Returns false and leaves them alone if there is not enough memory.
///
/// # Safety
/// `perm` must be valid for `n` elements.
pub(crate) unsafe fn stable_argsort_ranks<R: Rank>(
    perm: *mut isize,
    n: usize,
    rank: impl Fn(isize) -> R,
) -> bool {
    unsafe {
        match size_of::<R>() {
            4 if size_of::<isize>() == 8 && n as u64 <= POSITION => sort_packed(perm, n, rank),
            8 if level() != SimdLevel::Scalar => sort_positions(perm, n, rank),
            _ => sort_pairs(perm, n, rank),
        }
    }
}

/// Mask of the position in a [packed](sort_packed) integer.
const POSITION: u64 = u32::MAX as u64;

/// [`stable_argsort_ranks`] for ranks of 32 bits. Such a rank and its position together
/// fit into one integer. No two of these are the same, so it does not matter how they
/// are sorted.
unsafe fn sort_packed<R: Rank>(perm: *mut isize, n: usize, rank: impl Fn(isize) -> R) -> bool {
    // SAFETY: the pointers are valid for `n` elements, and so are all positions.
    unsafe {
        // The positions in the identity are the indices themselves, which makes another
        // array unnecessary.
        let identity = is_identity(perm, n);
        let Ok(buffer) = Buffer::<u64>::with_len(if identity { 0 } else { n }) else {
            return false;
        };
        let packed = if identity {
            perm.cast::<u64>()
        } else {
            buffer.ptr()
        };
        for i in 0..n {
            *packed.add(i) = rank(*perm.add(i)).low_bits() << 32 | i as u64;
        }
        sort_private_integers(from_raw_parts_mut(packed, n));
        if identity {
            for i in 0..n {
                *packed.add(i) &= POSITION;
            }
        } else {
            for i in 0..n {
                *packed.add(i) = *perm.add((*packed.add(i) & POSITION) as usize) as u64;
            }
            perm.copy_from_nonoverlapping(packed.cast(), n);
        }
    }
    true
}

unsafe fn is_identity(perm: *const isize, n: usize) -> bool {
    (0..n).all(|i| unsafe { *perm.add(i) } == i as isize)
}

/// [`stable_argsort_ranks`] for ranks of 64 bits, using vector instructions.
unsafe fn sort_positions<R: Rank>(perm: *mut isize, n: usize, rank: impl Fn(isize) -> R) -> bool {
    // SAFETY: the pointers are valid for `n` elements, which are initialised before they
    // are read. All positions are less than `n`.
    unsafe {
        let identity = is_identity(perm, n);
        let (Ok(ranks), Ok(buffer)) = (
            Buffer::<u64>::with_len(n),
            Buffer::<isize>::with_len(if identity { 0 } else { n }),
        ) else {
            return false;
        };
        let ranks = ranks.ptr();
        for i in 0..n {
            *ranks.add(i) = rank(*perm.add(i)).low_bits();
        }
        let positions = if identity { perm } else { buffer.ptr() };
        if !identity {
            for i in 0..n {
                *positions.add(i) = i as isize;
            }
        }
        if !simd::argsort(ranks, positions, n) {
            return false;
        }

        // That was not stable. Put the positions of equal keys in order.
        let rank_at = |i: usize| *ranks.offset(*positions.add(i));
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && rank_at(end) == rank_at(start) {
                end += 1;
            }
            if end - start > 1 {
                sort_private_integers(from_raw_parts_mut(positions.add(start), end - start));
            }
            start = end;
        }

        if !identity {
            // The ranks are not needed any more.
            let sorted = ranks.cast::<isize>();
            for i in 0..n {
                *sorted.add(i) = *perm.offset(*positions.add(i));
            }
            perm.copy_from_nonoverlapping(sorted, n);
        }
    }
    true
}

/// A rank and its position.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Pair<R> {
    rank: R,
    position: usize,
}

impl<R: Rank> Ord for Pair<R> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank
            .cmp(&other.rank)
            .then(self.position.cmp(&other.position))
    }
}

impl<R: Rank> PartialOrd for Pair<R> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
    /// Without a branch, for the sake of speed.
    #[inline(always)]
    fn lt(&self, other: &Self) -> bool {
        (self.rank < other.rank) | ((self.rank == other.rank) & (self.position < other.position))
    }
}

/// [`stable_argsort_ranks`] for all ranks. No two pairs are the same.
unsafe fn sort_pairs<R: Rank>(perm: *mut isize, n: usize, rank: impl Fn(isize) -> R) -> bool {
    let Ok(buffer) = Buffer::<Pair<R>>::with_len(n) else {
        return false;
    };
    // SAFETY: the buffer has room for `n` pairs, which are initialised before the slice
    // is created. All positions are less than `n`.
    unsafe {
        for i in 0..n {
            *buffer.ptr().add(i) = Pair {
                rank: rank(*perm.add(i)),
                position: i,
            };
        }
        let pairs = from_raw_parts_mut(buffer.ptr(), n);
        pairs.sort_unstable();
        for pair in pairs.iter_mut() {
            pair.position = *perm.add(pair.position) as usize;
        }
        for (i, pair) in pairs.iter().enumerate() {
            *perm.add(i) = pair.position as isize;
        }
    }
    true
}

/// Sorts everything if NumPy has no partial sort for the type, as is the case for
/// `datetime64` and `timedelta64`. Every `kth` is in place then.
fn sorts_instead(kind: Kind) -> bool {
    kind == Kind::Datetime
}

/// Partitions `v` around the positions in `kth`: the element that belongs at each of
/// them in ascending order gets there, with nothing larger before and nothing
/// smaller after it.
///
/// The result is that of `v.partition(kth)`, including the arrangement of the other
/// elements. `kth` need not be sorted. See [`prepare_kth`](crate::prepare_kth) for
/// NumPy's treatment of negative values.
///
/// # Panics
/// If any `kth` is out of bounds.
pub fn partition<T: SortKey>(v: &mut [T], kth: &[usize]) {
    check_kth(v.len(), kth);
    if sorts_instead(T::KIND) {
        // Quicksort does not allocate.
        let _ = sort(v, SortKind::Quick, false);
        return;
    }
    let mut pivots = PivotStack::new();
    each_in_order(kth, |k| {
        introselect(v, k, kth.len() == 1, Some(&mut pivots))
    });
}

/// Fills `perm` with indices that partition `keys` around the positions in `kth`.
///
/// The result is that of `keys.argpartition(kth)`. See [`partition`].
///
/// # Panics
/// If any `kth` is out of bounds or the slices differ in length.
pub fn argpartition<T: SortKey>(keys: &[T], perm: &mut [isize], kth: &[usize]) {
    fill_identity(keys.len(), perm);
    check_kth(keys.len(), kth);
    if sorts_instead(T::KIND) {
        let _ = argsort_in::<T, false>(keys, perm, SortKind::Quick);
        return;
    }
    let (k, p, n) = (keys.as_ptr(), perm.as_mut_ptr(), perm.len());
    let mut pivots = PivotStack::new();
    // SAFETY: `perm` contains the indices of `keys`, and every `kth` is less than `n`.
    unsafe {
        if let [kth] = *kth
            && simd::argselect(k, p, n, kth)
        {
            return;
        }
        if n > SMALL
            && !kth.is_empty()
            && let Ok(ranks) = Buffer::<T::Rank>::with_len(n)
        {
            for (i, key) in keys.iter().enumerate() {
                *ranks.ptr().add(i) = key.rank::<false>();
            }
            let mut seq = RankedIndices::new(ranks.ptr(), p);
            each_in_order(kth, |kth| {
                let (n, kth) = (n as isize, kth as isize);
                select(&mut seq, 0, n, kth, Some(&mut pivots), inexact(T::KIND));
            });
        } else {
            each_in_order(kth, |kth| {
                argintroselect(keys, perm, kth, false, Some(&mut pivots))
            });
        }
    }
}

fn check_kth(len: usize, kth: &[usize]) {
    for &k in kth {
        assert!(k < len, "kth(={k}) out of bounds ({len})");
    }
}

/// Calls `f` for every `kth` in ascending order.
fn each_in_order(kth: &[usize], f: impl FnMut(usize)) {
    if kth.is_sorted() {
        kth.iter().copied().for_each(f);
    } else {
        let mut kth = kth.to_vec();
        kth.sort_unstable();
        kth.into_iter().for_each(f);
    }
}

/// Moves the element that belongs at `kth` there, like
/// [`partition`] does for a single position (`introselect_`).
///
/// This is the counterpart of `PyArray_PartitionFunc`. To partition around several
/// positions, call it for them in ascending order with the same, initially empty
/// `pivots`. `only` tells whether this is the only selection from the array
/// (`nkth == 1`). NumPy uses vector instructions in this case, which arrange the
/// other elements differently and record no pivots.
///
/// # Panics
/// If `kth` or a pivot is out of bounds.
pub fn introselect<T: SortKey>(
    v: &mut [T],
    kth: usize,
    only: bool,
    pivots: Option<&mut PivotStack>,
) {
    let (p, n) = (v.as_mut_ptr(), v.len());
    check_selection(n, kth, pivots.as_deref());
    if sorts_instead(T::KIND) {
        let _ = sort(v, SortKind::Quick, false);
        return;
    }
    // SAFETY: `p` points to `n` elements, `kth` and all pivots are less than `n`.
    unsafe {
        if !only || !simd::qselect(p, n, kth) {
            let mut seq = Values::<T, false>::new(p);
            select(
                &mut seq,
                0,
                n as isize,
                kth as isize,
                pivots,
                inexact(T::KIND),
            );
        }
    }
}

/// Moves the index of the key that belongs at `kth` there (`aintroselect_`), see
/// [`introselect`].
///
/// `perm` must be a permutation of the indices of `keys`, `0..keys.len()` to begin with.
///
/// # Panics
/// If `kth` or a pivot is out of bounds or the slices differ in length.
///
/// # Safety
/// Every element of `perm` must be a valid index into `keys`.
pub unsafe fn argintroselect<T: SortKey>(
    keys: &[T],
    perm: &mut [isize],
    kth: usize,
    only: bool,
    pivots: Option<&mut PivotStack>,
) {
    let (k, p, n) = (keys.as_ptr(), perm.as_mut_ptr(), perm.len());
    assert_eq!(keys.len(), n, "the permutation must be as long as the keys");
    check_selection(n, kth, pivots.as_deref());
    // SAFETY: as in `introselect`. The indices are valid.
    unsafe {
        let mut seq = Indices::<T, false>::new(p, k);
        if sorts_instead(T::KIND) {
            infallible(introsort(&mut seq, n));
        } else if !only || !simd::argselect(k, p, n, kth) {
            select(
                &mut seq,
                0,
                n as isize,
                kth as isize,
                pivots,
                inexact(T::KIND),
            );
        }
    }
}

fn check_selection(len: usize, kth: usize, pivots: Option<&PivotStack>) {
    check_kth(len, &[kth]);
    // The largest pivot is at the bottom of the stack.
    let largest = pivots.and_then(|stack| stack.as_slice().first());
    assert!(
        largest.is_none_or(|&p| (p as usize) < len),
        "the pivots belong to a longer array"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::at_every_level;
    use core::fmt::Debug;

    /// xorshift64*
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 32) as usize % n
        }

        /// A mixture of random keys, few different ones and ones that are special.
        fn keys<T: TestKey>(&mut self, n: usize) -> Vec<T> {
            let special = T::special();
            let mode = self.below(6);
            let mut v: Vec<T> = (0..n)
                .map(|_| match mode {
                    0 => T::from_random(self.next()),
                    1 => special[self.below(special.len())],
                    2 => special[self.below(2)],
                    3 if self.below(10) > 0 => T::from_random(self.next()),
                    4 => T::from_random(self.next() % 5),
                    _ => special[self.below(special.len())],
                })
                .collect();
            match self.below(5) {
                0 => v.sort_by(order::<T, false>),
                1 => v.sort_by(order::<T, true>),
                2 => v
                    .chunks_mut(n / 3 + 1)
                    .for_each(|run| run.sort_by(order::<T, false>)),
                _ => {}
            }
            v
        }
    }

    trait TestKey: SortKey + Debug {
        /// Keys with ties that can be told apart, if there are any. The first two
        /// compare equal in this case.
        fn special() -> Vec<Self>;
        fn from_random(x: u64) -> Self;
        /// All bits, to tell apart keys that compare equal.
        fn all_bits(self) -> (u64, u64);
    }

    macro_rules! integer {
        ($($t:ty)*) => {$(
            impl TestKey for $t {
                fn special() -> Vec<$t> {
                    vec![1, 0, <$t>::MIN, <$t>::MAX, <$t>::MAX - 1, 2]
                }
                fn from_random(x: u64) -> $t {
                    x as $t
                }
                fn all_bits(self) -> (u64, u64) {
                    (self as u64, 0)
                }
            }
        )*};
    }
    integer!(i8 u8 i16 u16 i32 u32 i64 u64 isize usize);

    impl TestKey for bool {
        fn special() -> Vec<bool> {
            vec![true, false]
        }
        fn from_random(x: u64) -> bool {
            x & 1 == 1
        }
        fn all_bits(self) -> (u64, u64) {
            (self as u64, 0)
        }
    }

    impl TestKey for Datetime64 {
        fn special() -> Vec<Datetime64> {
            [0, 1, i64::MIN, i64::MIN + 1, i64::MAX]
                .map(Datetime64)
                .to_vec()
        }
        fn from_random(x: u64) -> Datetime64 {
            Datetime64(x as i64)
        }
        fn all_bits(self) -> (u64, u64) {
            (self.0 as u64, 0)
        }
    }

    macro_rules! float {
        ($($t:ty, $bits:ty);*) => {$(
            impl TestKey for $t {
                fn special() -> Vec<$t> {
                    let infinity = <$t>::INFINITY.to_bits();
                    let sign = <$t as Float>::NEG_ZERO.to_bits();
                    let positive = [0, 1, infinity - 1, infinity, infinity + 1, sign - 1];
                    let mut v = vec![0, sign];
                    v.extend(positive);
                    v.extend(positive.map(|x| x | sign));
                    v.into_iter().map(<$t>::from_bits).collect()
                }
                fn from_random(x: u64) -> $t {
                    <$t>::from_bits(x as $bits)
                }
                fn all_bits(self) -> (u64, u64) {
                    (self.to_bits() as u64, 0)
                }
            }
        )*};
    }
    float!(f16, u16; f32, u32; f64, u64);

    macro_rules! complex {
        ($($t:ty, $part:ty);*) => {$(
            impl TestKey for $t {
                fn special() -> Vec<$t> {
                    let parts = <$part>::special();
                    let pick = |i: usize| parts[i % parts.len()];
                    (0..40).map(|i| <$t>::new(pick(i), pick(i * i / 3))).collect()
                }
                fn from_random(x: u64) -> $t {
                    <$t>::new(<$part>::from_random(x), <$part>::from_random(x.rotate_left(32)))
                }
                fn all_bits(self) -> (u64, u64) {
                    (self.re.to_bits() as u64, self.im.to_bits() as u64)
                }
            }
        )*};
    }
    complex!(c64, f32; c128, f64);

    fn order<T: SortKey, const DESC: bool>(a: &T, b: &T) -> Ordering {
        if before::<T, DESC>(a, b) {
            Ordering::Less
        } else if before::<T, DESC>(b, a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    fn all_bits<T: TestKey>(v: &[T]) -> Vec<(u64, u64)> {
        v.iter().map(|x| x.all_bits()).collect()
    }

    /// Checks sorts of `v` against those of the standard library.
    fn check_sorts<T: TestKey, const DESC: bool>(v: &[T]) {
        let mut stable = v.to_vec();
        stable.sort_by(order::<T, DESC>);
        let mut order_of_stable: Vec<isize> = (0..v.len() as isize).collect();
        order_of_stable.sort_by(|&a, &b| order::<T, DESC>(&v[a as usize], &v[b as usize]));

        for kind in [SortKind::Quick, SortKind::Heap, SortKind::Stable] {
            let mut a = v.to_vec();
            sort(&mut a, kind, DESC).unwrap();
            let mut perm = vec![-1; v.len()];
            argsort(v, &mut perm, kind, DESC).unwrap();
            if kind == SortKind::Stable {
                assert_eq!(all_bits(&a), all_bits(&stable));
                assert_eq!(perm, order_of_stable);
                continue;
            }
            // Equal elements can be in any order, but none may get lost. Vector sorts are
            // allowed to change the signs of zeros.
            let unsigned = |x: &T| {
                if x.rank::<false>() == T::special()[0].rank::<false>() {
                    (0, 0)
                } else {
                    x.all_bits()
                }
            };
            for (x, y) in a.iter().zip(&stable) {
                assert_eq!(
                    order::<T, DESC>(x, y),
                    Ordering::Equal,
                    "{kind:?} {DESC} {a:?}"
                );
            }
            let mut all: Vec<_> = a.iter().map(unsigned).collect();
            let mut expected: Vec<_> = v.iter().map(unsigned).collect();
            all.sort();
            expected.sort();
            assert_eq!(all, expected);
            assert_order::<T, DESC>(v, &perm, &stable);
        }
    }

    /// `perm` must be a permutation that sorts `v`.
    fn assert_order<T: TestKey, const DESC: bool>(v: &[T], perm: &[isize], sorted: &[T]) {
        let mut seen = vec![false; v.len()];
        for (&i, y) in perm.iter().zip(sorted) {
            assert_eq!(order::<T, DESC>(&v[i as usize], y), Ordering::Equal);
            assert!(!core::mem::replace(&mut seen[i as usize], true));
        }
    }

    fn check_partitions<T: TestKey>(v: &[T], kth: &[usize]) {
        let mut sorted = v.to_vec();
        sorted.sort_by(order::<T, false>);
        let mut a = v.to_vec();
        partition(&mut a, kth);
        let mut perm = vec![-1; v.len()];
        argpartition(v, &mut perm, kth);
        let mut seen = vec![false; v.len()];
        for &i in &perm {
            assert!(!core::mem::replace(&mut seen[i as usize], true));
        }
        let by_index: Vec<T> = perm.iter().map(|&i| v[i as usize]).collect();
        for a in [&a, &by_index] {
            let mut again = a.clone();
            again.sort_by(order::<T, false>);
            for (x, y) in again.iter().zip(&sorted) {
                assert_eq!(order::<T, false>(x, y), Ordering::Equal);
            }
            for &k in kth {
                assert_eq!(order::<T, false>(&a[k], &sorted[k]), Ordering::Equal);
                assert!(a[..k].iter().all(|x| !x.greater(&a[k]) || x.less(&a[k])));
                assert!(a[..k].iter().all(|x| !a[k].less(x)));
                assert!(a[k..].iter().all(|x| !x.less(&a[k])));
            }
        }
    }

    fn check_type<T: TestKey>(seed: u64) {
        at_every_level(|_| {
            let mut random = Random(seed);
            for n in (0..40).chain([63, 64, 65, 95, 100, 200, 257, 400, 1500]) {
                for _ in 0..4 {
                    let v = random.keys::<T>(n);
                    check_sorts::<T, false>(&v);
                    check_sorts::<T, true>(&v);
                    if n > 0 {
                        check_partitions(&v, &[random.below(n)]);
                        check_partitions(&v, &[n - 1, random.below(n), random.below(n)]);
                    }
                }
            }
        });
    }

    macro_rules! check_types {
        ($($name:ident: $($t:ty)*;)*) => {$(
            #[test]
            fn $name() {
                $(check_type::<$t>(1 + size_of::<$t>() as u64);)*
            }
        )*};
    }

    check_types! {
        bytes: bool i8 u8;
        words: i16 u16 f16;
        integers_of_32_bits: i32 u32;
        integers_of_64_bits: i64 u64 isize usize;
        floats: f32 f64;
        complex_numbers: c64 c128;
        datetimes: Datetime64;
    }

    /// Existing permutations are sorted by [`stable_argsort`] in lexsort.
    #[test]
    fn stable_argsort_starts_from_any_order() {
        fn check<T: TestKey>(random: &mut Random) {
            for n in [0, 1, 2, 30, 100, 700] {
                let v = random.keys::<T>(n);
                let mut perm: Vec<isize> = (0..n as isize).collect();
                for i in 1..n {
                    perm.swap(i, random.below(i + 1));
                }
                let mut expected = perm.clone();
                expected.sort_by(|&a, &b| order::<T, true>(&v[a as usize], &v[b as usize]));
                unsafe { stable_argsort::<T, true>(v.as_ptr(), &mut perm) }.unwrap();
                assert_eq!(perm, expected);
            }
        }
        at_every_level(|_| {
            let mut random = Random(3);
            for _ in 0..10 {
                check::<bool>(&mut random);
                check::<i8>(&mut random);
                check::<f16>(&mut random);
                check::<i32>(&mut random);
                check::<f32>(&mut random);
                check::<f64>(&mut random);
                check::<Datetime64>(&mut random);
                check::<c64>(&mut random);
                check::<c128>(&mut random);
            }
        });
    }

    #[test]
    fn runs_are_counted() {
        let few = |v: &[i32], limit| {
            let mut v = v.to_vec();
            let mut seq = Values::<i32, false>::new(v.as_mut_ptr());
            unsafe { has_few_runs(&mut seq, v.len(), limit) }
        };
        let up: Vec<i32> = (0..1000).collect();
        let down: Vec<i32> = (0..1000).rev().collect();
        assert!(few(&up, 0) && few(&down, 0) && few(&[5; 1000], 0) && few(&[2, 1], 0));
        let organ_pipe = [&up[..], &down[..]].concat();
        assert!(few(&organ_pipe, 1) && !few(&organ_pipe, 0));
        let saw = [&up[..], &up[..], &up[..]].concat();
        assert!(few(&saw, 4) && !few(&saw, 3));
    }

    /// A stable sort knows several shortcuts for floats, all of which have to preserve the
    /// signs of zeros and the bits of NaN.
    #[test]
    fn stable_sorts_preserve_special_floats() {
        let nan = |x: u64| f64::from_bits(f64::NAN.to_bits() | x);
        let tail: Vec<f64> = (0..100).rev().map(f64::from).collect();
        let cases: [&[f64]; 7] = [
            &[],
            &[-0.0],
            &[0.0, -0.0, -0.0, 0.0],
            &[nan(3), nan(1), nan(2)],
            &[-0.0, nan(2), nan(1), -0.0],
            &[nan(7), -0.0, 0.0, nan(1), 0.0, -0.0],
            &[f64::INFINITY, nan(9), f64::NEG_INFINITY],
        ];
        at_every_level(|_| {
            for head in cases {
                let mut v = head.to_vec();
                for (i, x) in tail.iter().enumerate() {
                    v.push(if i % 3 == 0 { -x } else { *x });
                    v.extend(head.get(i));
                }
                check_sorts::<f64, false>(&v);
                check_sorts::<f64, true>(&v);
            }
        });
    }

    #[test]
    fn selections_share_pivots() {
        at_every_level(|_| {
            let mut random = Random(9);
            let v = random.keys::<f32>(3000);
            let kth = [5, 5, 100, 1500, 1501, 2999];
            let mut expected = v.clone();
            partition(&mut expected, &kth);
            let mut a = v.clone();
            let mut pivots = PivotStack::new();
            for k in kth {
                introselect(&mut a, k, false, Some(&mut pivots));
            }
            assert_eq!(all_bits(&a), all_bits(&expected));

            let mut expected = vec![0; v.len()];
            argpartition(&v, &mut expected, &kth);
            let mut perm: Vec<isize> = (0..v.len() as isize).collect();
            pivots.clear();
            for k in kth {
                unsafe { argintroselect(&v, &mut perm, k, false, Some(&mut pivots)) };
            }
            assert_eq!(perm, expected);
        });
    }

    #[test]
    #[should_panic(expected = "kth(=3) out of bounds (3)")]
    fn kth_must_exist() {
        partition(&mut [1, 2, 3], &[3]);
    }

    #[test]
    #[should_panic(expected = "the pivots belong to a longer array")]
    fn pivots_must_exist() {
        let mut pivots = PivotStack::new();
        let mut v: Vec<u8> = (0..100).collect();
        introselect(&mut v, 50, false, Some(&mut pivots));
        introselect(&mut v[..20], 10, false, Some(&mut pivots));
    }

    #[test]
    #[should_panic(expected = "as long as the keys")]
    fn lengths_must_agree() {
        let _ = argsort(&[1, 2, 3], &mut [0; 2], SortKind::Quick, false);
    }
}
