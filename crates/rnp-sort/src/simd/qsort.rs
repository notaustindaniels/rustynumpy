//! The building blocks of the vector quicksort and quickselect of values.
//!
//! Ported from `xss-common-qsort.h`, `xss-pivot-selection.hpp` and
//! `xss-common-comparators.hpp`. The recursive drivers are in the `value_drivers!`
//! macro of the parent module.
//!
//! The partitioning follows Bramas, "A Novel Hybrid Quicksort Algorithm Vectorized
//! using AVX-512 on Intel Skylake", and Blacher et al., "Fast and Robust Vectorized
//! In-Place Sorting of Primitive Types".

use super::network::{sort_lanes, sort_registers};
use super::vector::Vector;
use crate::key::SortKey;
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use core::ptr;

/// What is known about an array after looking for a pivot (`pivot_results`).
pub(super) enum Pivot<K> {
    /// Partition by this key and recurse.
    Normal(K),
    /// All keys are equal.
    Sorted,
    /// There are two distinct keys, of which this is the larger one. The array is
    /// sorted once it is partitioned.
    Only2Values(K),
}

/// The result of a partition.
pub(super) struct Split<K> {
    /// Number of keys in the lower part.
    pub(super) mid: usize,
    /// Smallest and largest key of the array.
    pub(super) smallest: K,
    pub(super) biggest: K,
}

/// Moves NaN to the end of the array and returns the number of other keys
/// (`move_nans_to_end_of_array`).
///
/// # Safety
/// `v` must point to `n > 0` keys.
#[inline(always)]
pub(super) unsafe fn move_nans_to_end<V: Vector>(v: *mut V::Key, n: usize) -> usize {
    let (mut i, mut j) = (0, n - 1);
    unsafe {
        while i < j {
            if V::is_nan(*v.add(i)) {
                ptr::swap(v.add(i), v.add(j));
                j -= 1;
            } else {
                i += 1;
                // Nothing happens to registers without NaN.
                while i + V::LANES <= j && !V::any_nan(V::load(v.add(i))) {
                    i += V::LANES;
                }
            }
        }
        // The key where both indices meet has not been checked yet.
        i + !V::is_nan(*v.add(i)) as usize
    }
}

/// The median of `LANES` evenly spaced keys (`get_pivot`).
#[inline(always)]
pub(super) unsafe fn median_of_register<V: Vector>(v: *const V::Key, n: usize) -> V::Key {
    let step = (n - 1) / V::LANES;
    let mut sample = [V::MAX; 32];
    unsafe {
        for i in 0..V::LANES {
            sample[i] = *v.add(i * step);
        }
        let sorted = sort_lanes::<V>(V::load(sample.as_ptr()));
        V::store(sample.as_mut_ptr(), sorted);
    }
    sample[V::LANES / 2]
}

/// Chooses a pivot and detects arrays with very few distinct keys
/// (`get_pivot_smart`).
#[inline(always)]
pub(super) unsafe fn choose_pivot<V: Vector>(v: *const V::Key, n: usize) -> Pivot<V::Key> {
    if n <= 16 * V::LANES {
        return Pivot::Normal(unsafe { median_of_register::<V>(v, n) });
    }
    let step = (n - 1 - V::LANES) / 4;
    let mut sample = [V::MAX; 4 * 32];
    unsafe {
        let mut regs = [V::splat(V::MAX); 4];
        for i in 0..4 {
            regs[i] = V::load(v.add(i * step));
        }
        sort_registers::<V, 4>(&mut regs);
        for i in 0..4 {
            V::store(sample.as_mut_ptr().add(i * V::LANES), regs[i]);
        }
    }
    let smallest = sample[0];
    let median = sample[2 * V::LANES];
    let largest = sample[4 * V::LANES - 1];
    if smallest == largest {
        // Either a very unlucky sample or a nearly constant array.
        unsafe { pivot_near_constant::<V>(v, n, median) }
    } else if median == smallest {
        // About half of the array is equal to its smallest key. The next larger
        // key moves all of those into a partition of their own.
        Pivot::Normal(V::next_above(median))
    } else {
        Pivot::Normal(median)
    }
}

/// Chooses a pivot for an array that seems to consist of `common` only
/// (`get_pivot_near_constant`).
#[inline(always)]
unsafe fn pivot_near_constant<V: Vector>(
    v: *const V::Key,
    n: usize,
    common: V::Key,
) -> Pivot<V::Key> {
    // The last position that the loops below may load a register from.
    let last = n - 1 - V::LANES;
    let mut i = 0;
    unsafe {
        let commons = V::splat(common);
        while i <= last && V::is_full(V::eq(V::load(v.add(i)), commons)) {
            i += V::LANES;
        }
        while i < n && *v.add(i) == common {
            i += 1;
        }
        if i == n {
            return Pivot::Sorted;
        }
        let first = *v.add(i);

        let firsts = V::splat(first);
        while i <= last {
            let r = V::load(v.add(i));
            if !V::is_full(V::eq(r, commons)) && !V::is_full(V::eq(r, firsts)) {
                break;
            }
            i += V::LANES;
        }
        while i < n && (*v.add(i) == common || *v.add(i) == first) {
            i += 1;
        }
        if i == n {
            // With the smaller key as pivot the lower part would be empty.
            return Pivot::Only2Values(max(first, common));
        }
        let second = *v.add(i);
        // The median of the three values.
        Pivot::Normal(max(min(first, second), min(max(first, second), common)))
    }
}

/// `std::min`, which returns the first of two equal keys.
#[inline(always)]
pub(super) fn min<K: SortKey>(a: K, b: K) -> K {
    if b.less(&a) { b } else { a }
}

/// `std::max`, which returns the first of two equal keys.
#[inline(always)]
pub(super) fn max<K: SortKey>(a: K, b: K) -> K {
    if a.less(&b) { b } else { a }
}

/// Most registers that are held aside or processed at once.
const MAX_UNROLL: usize = 8;

/// Expands to `$body` for each `$i` in `0..$n`, where `$n` is a constant of at most
/// 8. Leaving this to the compiler ends with registers being spilled to the stack.
macro_rules! unroll {
    ($n:expr, |$i:ident| $body:expr) => {
        unroll!(@ $n, $i, $body, 0 1 2 3 4 5 6 7)
    };
    (@ $n:expr, $i:ident, $body:expr, $($k:literal)*) => {{
        $(if const { $k < $n } {
            #[allow(non_upper_case_globals)]
            const $i: usize = $k;
            $body;
        })*
    }};
}
pub(super) use unroll;

/// Moves the keys below `pivot` to the front (`partition_unrolled` and
/// `partition`).
///
/// # Safety
/// `v` must point to `n > 0` keys, none of them NaN.
#[inline(always)]
pub(super) unsafe fn partition<V: Vector>(
    v: *mut V::Key,
    n: usize,
    pivot: V::Key,
) -> Split<V::Key> {
    let mut left = 0;
    let mut right = n;
    let (mut smallest, mut biggest) = (V::MAX, V::MIN);

    // Make the length divisible by the number of lanes.
    for _ in 0..n % V::LANES {
        unsafe {
            let key = *v.add(left);
            smallest = min(smallest, key);
            biggest = max(biggest, key);
            if key.less(&pivot) {
                left += 1;
            } else {
                right -= 1;
                ptr::swap(v.add(left), v.add(right));
            }
        }
    }
    if left == right {
        return Split {
            mid: left,
            smallest,
            biggest,
        };
    }

    unsafe {
        let mut state = Partition::<V> {
            v,
            pivot: V::pivot(pivot),
            min: V::splat(smallest),
            max: V::splat(biggest),
            low: left,
            high: right,
        };
        if n < 3 * V::UNROLL * V::LANES {
            state.run::<false>(left, right);
        } else {
            state.run::<true>(left, right);
        }
        Split {
            mid: state.low,
            smallest: V::reduce_min(state.min),
            biggest: V::reduce_max(state.max),
        }
    }
}

/// The state of a partition. `v[low..high]` is the range that still has to be
/// written to.
struct Partition<V: Vector> {
    v: *mut V::Key,
    pivot: V::Reg,
    min: V::Reg,
    max: V::Reg,
    low: usize,
    high: usize,
}

impl<V: Vector> Partition<V> {
    /// Writes the lanes below the pivot to the lower end of the free range and the
    /// others to its upper end (`partition_vec`).
    #[inline(always)]
    unsafe fn put(&mut self, r: V::Reg) {
        unsafe {
            let above = V::split_store(
                self.v.add(self.low),
                self.v.add(self.high - V::LANES),
                V::ge(r, self.pivot),
                r,
            );
            self.min = V::min(r, self.min);
            self.max = V::max(r, self.max);
            self.low += V::LANES - above;
            self.high -= above;
        }
    }

    /// Partitions `v[left..right]`, a positive multiple of `LANES` keys. If `WIDE`
    /// it handles `UNROLL` registers at a time, which there have to be two of.
    #[inline(always)]
    unsafe fn run<const WIDE: bool>(&mut self, mut left: usize, mut right: usize) {
        let v = self.v;
        let unroll = if WIDE { V::UNROLL } else { 1 };
        let block = unroll * V::LANES;
        unsafe {
            if right - left == V::LANES {
                self.put(V::load(v.add(left)));
                return;
            }
            // Registers that do not fit into blocks are partitioned at the very end.
            let odd = (right - left) / V::LANES % unroll;
            let mut held_odd = [self.pivot; MAX_UNROLL];
            for i in 0..odd {
                held_odd[i] = V::load(v.add(left + i * V::LANES));
            }
            left += odd * V::LANES;

            // Hold the first and the last block aside. That leaves a gap of a block
            // on either side to write to.
            let mut held_left = [self.pivot; MAX_UNROLL];
            let mut held_right = [self.pivot; MAX_UNROLL];
            for i in 0..unroll {
                held_left[i] = V::load(v.add(left + i * V::LANES));
                held_right[i] = V::load(v.add(right - block + i * V::LANES));
            }
            left += block;
            right -= block;
            while left != right {
                // Read from the side with less free space, so that the next
                // writes cannot reach keys that have not been read.
                if self.high - right < left - self.low {
                    right -= block;
                    let ahead = v.wrapping_add(right).wrapping_sub(block);
                    self.put_block::<WIDE>(right, ahead);
                } else {
                    left += block;
                    self.put_block::<WIDE>(left - block, v.wrapping_add(left));
                }
            }
            for i in 0..unroll {
                self.put(held_left[i]);
            }
            for i in 0..unroll {
                self.put(held_right[i]);
            }
            for i in 0..odd {
                self.put(held_odd[i]);
            }
        }
    }

    /// Partitions the block at `from`, and prefetches the one at `ahead`.
    #[inline(always)]
    unsafe fn put_block<const WIDE: bool>(&mut self, from: usize, ahead: *mut V::Key) {
        unsafe {
            unroll!(if WIDE { V::UNROLL } else { 1 }, |i| {
                _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(i * V::LANES).cast())
            });
            let mut regs = [self.pivot; MAX_UNROLL];
            unroll!(if WIDE { V::UNROLL } else { 1 }, |i| {
                regs[i] = V::load(self.v.add(from + i * V::LANES))
            });
            unroll!(if WIDE { V::UNROLL } else { 1 }, |i| self.put(regs[i]));
        }
    }
}
