//! Radix sorts for keys of 8 and 16 bits.
//!
//! Ported from `npysort/radixsort.hpp`. Bytes are sorted by counting instead,
//! which needs no work buffer: equal integers cannot be told apart, so there is
//! only one possible result.

use crate::error::NoMemory;
use crate::key::{Rank, SortKey};
use crate::seq::Buffer;
use core::mem::MaybeUninit;
use core::ptr;
use core::slice;

/// How often each value of the lower and the upper byte occurs.
type Counts = [[usize; 256]; 2];

#[inline(always)]
fn byte(rank: u64, column: usize) -> usize {
    (rank >> (8 * column)) as usize & 0xff
}

/// Distributes `src` to `dst` by one byte of the rank, for which `count` has the numbers.
///
/// If another thread changes the keys, these are no longer right. Then some elements end up
/// in the last slot, and some slots keep what they had.
///
/// # Safety
/// Both arrays have `num > 0` elements.
#[inline(always)]
unsafe fn distribute<E: Copy>(
    src: *const E,
    dst: *mut E,
    num: usize,
    count: &mut [usize; 256],
    column: usize,
    rank: impl Fn(E) -> u64,
) {
    let mut total = 0;
    for c in count.iter_mut() {
        total += core::mem::replace(c, total);
    }
    for i in 0..num {
        // SAFETY: the slot is less than `num`. The counts add up to that, so every slot is
        // written exactly once if they are right.
        unsafe {
            let x = *src.add(i);
            let slot = &mut count[byte(rank(x), column)];
            *dst.add((*slot).min(num - 1)) = x;
            *slot += 1;
        }
    }
}

/// Stable sort of the existing permutation `perm` by the keys it refers to, whose
/// rank must have 8 or 16 bits (`aradixsort`).
///
/// # Safety
/// `perm` must point to `num` valid indices into `keys`.
pub(crate) unsafe fn argradixsort<T: SortKey, const DESC: bool>(
    keys: *const T,
    perm: *mut isize,
    num: usize,
) -> Result<(), NoMemory> {
    if num < 2 {
        return Ok(());
    }
    let columns = size_of::<T::Rank>();
    debug_assert!(columns <= 2);
    let rank = |index: isize| unsafe { (*keys.offset(index)).rank::<DESC>().low_bits() };
    // SAFETY: guaranteed by the caller; `perm` is not accessed through the slice
    // after it has been modified.
    let order = unsafe { slice::from_raw_parts(perm, num) };

    let mut counts: Counts = [[0; 256]; 2];
    let first = rank(order[0]);
    let mut previous = first;
    let mut sorted = true;
    for &index in order {
        let r = rank(index);
        sorted &= previous <= r;
        previous = r;
        for column in 0..columns {
            counts[column][byte(r, column)] += 1;
        }
    }
    if sorted {
        return Ok(());
    }

    let aux = Buffer::<isize>::with_len(num)?;
    // SAFETY: both have `num` elements.
    unsafe { ptr::copy_nonoverlapping(perm, aux.ptr(), num) };
    let (mut src, mut dst) = (perm, aux.ptr());
    for column in 0..columns {
        // Nothing to do if all keys agree in this byte.
        if counts[column][byte(first, column)] != num {
            unsafe { distribute(src, dst, num, &mut counts[column], column, rank) };
            core::mem::swap(&mut src, &mut dst);
        }
    }
    if src != perm {
        unsafe { ptr::copy_nonoverlapping(src, perm, num) };
    }
    Ok(())
}

/// Sorts bytes. `flip` is xored to get a number that orders like the value. Always
/// returns true.
pub(crate) fn sort_bytes(v: &mut [u8], flip: u8) -> bool {
    /// Up to here it takes less time to clear and sum up a single table of counts and
    /// to move every byte twice.
    const FEW: usize = 1024;
    let num = v.len();
    if num <= FEW {
        let mut copy = [MaybeUninit::<u8>::uninit(); FEW];
        let copy = copy.as_mut_ptr().cast::<u8>();
        let mut counts = [0; 256];
        // SAFETY: there is room for `num` bytes, and all of them are copied.
        unsafe {
            copy.copy_from_nonoverlapping(v.as_ptr(), num);
            let rank = |x: u8| (x ^ flip) as u64;
            for i in 0..num {
                counts[rank(*copy.add(i)) as usize] += 1;
            }
            distribute(copy, v.as_mut_ptr(), num, &mut counts, 0, rank);
        }
        return true;
    }

    // Counting in several tables avoids a dependency between increments of the
    // same counter when neighbouring values are equal.
    let mut counts = [[0usize; 256]; 4];
    let (chunks, remainder) = v.as_chunks::<4>();
    for chunk in chunks {
        for (table, &x) in counts.iter_mut().zip(chunk) {
            table[x as usize] += 1;
        }
    }
    for &x in remainder {
        counts[0][x as usize] += 1;
    }
    let mut rest = v;
    for rank in 0..=255u8 {
        let value = rank ^ flip;
        let n = counts.iter().map(|table| table[value as usize]).sum();
        if n != 0 {
            let (run, tail) = rest.split_at_mut(n);
            run.fill(value);
            rest = tail;
        }
    }
    true
}

/// Sorts 16-bit integers (`radixsort`). `flip` is xored to get a number that orders
/// like the value.
pub(crate) fn sort_words(v: &mut [u16], flip: u16) -> Result<(), NoMemory> {
    let num = v.len();
    if num < 2 {
        return Ok(());
    }
    let rank = |x: u16| (x ^ flip) as u64;
    let mut counts: Counts = [[0; 256]; 2];
    for &x in v.iter() {
        counts[0][byte(rank(x), 0)] += 1;
        counts[1][byte(rank(x), 1)] += 1;
    }
    let aux = Buffer::<u16>::with_len(num)?;
    let first = rank(v[0]);
    let start = v.as_mut_ptr();
    // SAFETY: both have `num` elements.
    unsafe { ptr::copy_nonoverlapping(start, aux.ptr(), num) };
    let (mut src, mut dst) = (start, aux.ptr());
    for column in 0..2 {
        if counts[column][byte(first, column)] != num {
            unsafe { distribute(src, dst, num, &mut counts[column], column, rank) };
            core::mem::swap(&mut src, &mut dst);
        }
    }
    if src != start {
        unsafe { ptr::copy_nonoverlapping(src, start, num) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rnp_math::f16;

    fn random_words(n: usize) -> Vec<u16> {
        let mut x = 12345u32;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 13) as u16
            })
            .collect()
    }

    fn check_arg<T: SortKey, const DESC: bool>(v: &[T]) {
        let mut perm: Vec<isize> = (0..v.len() as isize).rev().collect();
        let mut expected = perm.clone();
        expected.sort_by_key(|&i| v[i as usize].rank::<DESC>());
        unsafe { argradixsort::<T, DESC>(v.as_ptr(), perm.as_mut_ptr(), v.len()).unwrap() };
        assert_eq!(perm, expected);
    }

    #[test]
    fn argsort_is_stable_on_an_existing_permutation() {
        for n in [0, 1, 2, 3, 100, 3000] {
            let w = random_words(n);
            check_arg::<u16, false>(&w);
            check_arg::<u16, true>(&w);
            let s: Vec<i16> = w.iter().map(|&x| x as i16).collect();
            check_arg::<i16, false>(&s);
            check_arg::<i16, true>(&s);
            // Constant high byte, constant low byte.
            check_arg::<u16, false>(&w.iter().map(|&x| x & 0xff).collect::<Vec<_>>());
            check_arg::<u16, false>(&w.iter().map(|&x| x & 0xff00).collect::<Vec<_>>());
            check_arg::<u8, false>(&w.iter().map(|&x| x as u8).collect::<Vec<_>>());
            check_arg::<i8, true>(&w.iter().map(|&x| x as i8).collect::<Vec<_>>());
            check_arg::<bool, false>(&w.iter().map(|&x| x & 1 == 1).collect::<Vec<_>>());
            check_arg::<bool, true>(&w.iter().map(|&x| x & 1 == 1).collect::<Vec<_>>());
            let h: Vec<f16> = w.iter().map(|&x| f16::from_bits(x)).collect();
            check_arg::<f16, false>(&h);
            check_arg::<f16, true>(&h);
        }
    }

    #[test]
    fn value_sorts() {
        for n in [0, 1, 5, 6, 7, 1000] {
            let mut w = random_words(n);
            let mut b: Vec<u8> = w.iter().map(|&x| x as u8).collect();
            let mut expected = b.clone();
            expected.sort();
            sort_bytes(&mut b, 0);
            assert_eq!(b, expected);
            expected.sort_by_key(|&x| x as i8);
            sort_bytes(&mut b, 0x80);
            assert_eq!(b, expected);

            let mut expected = w.clone();
            expected.sort();
            sort_words(&mut w, 0).unwrap();
            assert_eq!(w, expected);
            expected.sort_by_key(|&x| x as i16);
            sort_words(&mut w, 0x8000).unwrap();
            assert_eq!(w, expected);
        }
    }
}
