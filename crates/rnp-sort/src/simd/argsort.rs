//! The building blocks of the vector argsort and argselect.
//!
//! Ported from `xss-common-argsort.h`. The recursive drivers are in the
//! `index_drivers!` macro of the parent module.

use super::network::{IndexReg, sort_lanes};
use super::qsort::{Split, max, min, unroll};
use super::vector::{KeyVector, Vector};
use crate::key::SortKey;
use core::ptr;

/// Whether any key is NaN (`array_has_nan`).
#[inline(always)]
pub(super) unsafe fn has_nan<V: Vector>(keys: *const V::Key, n: usize) -> bool {
    let mut i = 0;
    unsafe {
        while i + V::LANES <= n {
            if V::any_nan(V::load(keys.add(i))) {
                return true;
            }
            i += V::LANES;
        }
        (i..n).any(|i| V::is_nan(*keys.add(i)))
    }
}

/// `std::is_sorted`.
#[inline(always)]
pub(super) unsafe fn is_sorted<V: Vector>(keys: *const V::Key, n: usize) -> bool {
    unsafe { (1..n).all(|i| !(*keys.add(i)).less(&*keys.add(i - 1))) }
}

/// The median of a few evenly spaced keys (`get_pivot_64bit`).
#[inline(always)]
pub(super) unsafe fn median_of_register<V: KeyVector>(
    keys: *const V::Key,
    index: *const u64,
    n: usize,
) -> V::Key {
    let step = (n - 1) / V::LANES;
    let mut sample = [V::MAX; 8];
    unsafe {
        for i in 1..=V::LANES {
            // The original fills the register from the top.
            sample[V::LANES - i] = *keys.add(*index.add(i * step) as usize);
        }
        let sorted = sort_lanes::<V>(V::load(sample.as_ptr()));
        V::store(sample.as_mut_ptr(), sorted);
    }
    sample[V::LANES / 2]
}

/// `num_unroll` of `argpartition_unrolled`.
const UNROLL: usize = 4;

/// Moves the indices of keys below `pivot` to the front (`argpartition_unrolled`
/// and `argpartition`).
///
/// # Safety
/// `index` must point to `n > 0` valid indices into `keys`, and none of the keys
/// may be NaN.
#[inline(always)]
pub(super) unsafe fn partition<V: KeyVector>(
    keys: *const V::Key,
    index: *mut u64,
    n: usize,
    pivot: V::Key,
) -> Split<V::Key> {
    let unroll = if n <= 8 * UNROLL * V::LANES {
        1
    } else {
        UNROLL
    };
    let mut left = 0;
    let mut right = n;
    let (mut smallest, mut biggest) = (V::MAX, V::MIN);

    // Make the length divisible by the size of a block.
    for _ in 0..n % (unroll * V::LANES) {
        unsafe {
            let key = *keys.add(*index.add(left) as usize);
            smallest = min(smallest, key);
            biggest = max(biggest, key);
            if key.less(&pivot) {
                left += 1;
            } else {
                right -= 1;
                ptr::swap(index.add(left), index.add(right));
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
            keys,
            index,
            pivot: V::splat(pivot),
            min: V::splat(smallest),
            max: V::splat(biggest),
            low: left,
            high: right,
        };
        if unroll == 1 {
            state.run::<1>(left, right)
        } else {
            state.run::<UNROLL>(left, right)
        }
        Split {
            mid: state.low,
            smallest: V::reduce_min(state.min),
            biggest: V::reduce_max(state.max),
        }
    }
}

/// The state of a partition. `index[low..high]` is the range that still has to be
/// written to.
struct Partition<V: KeyVector> {
    keys: *const V::Key,
    index: *mut u64,
    pivot: V::Reg,
    min: V::Reg,
    max: V::Reg,
    low: usize,
    high: usize,
}

impl<V: KeyVector> Partition<V> {
    /// Loads the indices at `at` and the keys they refer to.
    #[inline(always)]
    unsafe fn get(&self, at: usize) -> (V::Reg, IndexReg<V>) {
        unsafe {
            let index = self.index.add(at);
            (V::gather(self.keys, index), V::Index::load(index))
        }
    }

    /// `partition_vec`
    #[inline(always)]
    unsafe fn put(&mut self, (k, i): (V::Reg, IndexReg<V>)) {
        unsafe {
            let above = V::Index::split_store(
                self.index.add(self.low),
                self.index.add(self.high - V::LANES),
                V::index_mask(V::ge(k, self.pivot)),
                i,
            );
            self.min = V::min(k, self.min);
            self.max = V::max(k, self.max);
            self.low += V::LANES - above;
            self.high -= above;
        }
    }

    /// Partitions `index[left..right]`, a positive multiple of `BLOCK * LANES`
    /// indices. The scheme is explained in the partition of values.
    #[inline(always)]
    unsafe fn run<const BLOCK: usize>(&mut self, mut left: usize, mut right: usize) {
        let block = BLOCK * V::LANES;
        unsafe {
            if right - left == block {
                // A single block has no room on the other side. This happens only
                // with blocks of one register.
                debug_assert_eq!(BLOCK, 1);
                self.put(self.get(left));
                return;
            }
            let held_left = self.get_block::<BLOCK>(left);
            let held_right = self.get_block::<BLOCK>(right - block);
            left += block;
            right -= block;
            while left != right {
                if self.high - right < left - self.low {
                    right -= block;
                    let regs = self.get_block::<BLOCK>(right);
                    self.put_block(regs);
                } else {
                    left += block;
                    let regs = self.get_block::<BLOCK>(left - block);
                    self.put_block(regs);
                }
            }
            self.put_block(held_left);
            self.put_block(held_right);
        }
    }

    #[inline(always)]
    unsafe fn get_block<const BLOCK: usize>(&self, from: usize) -> [(V::Reg, IndexReg<V>); BLOCK] {
        unsafe {
            let mut regs = [self.get(from); BLOCK];
            unroll!(BLOCK, |i| if i != 0 {
                regs[i] = self.get(from + i * V::LANES)
            });
            regs
        }
    }

    #[inline(always)]
    unsafe fn put_block<const BLOCK: usize>(&mut self, regs: [(V::Reg, IndexReg<V>); BLOCK]) {
        unsafe { unroll!(BLOCK, |i| self.put(regs[i])) }
    }
}
