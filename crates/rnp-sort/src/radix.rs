//! Distribution sorts for 8 and 16-bit keys.
//!
//! Ported from `npysort/radixsort.hpp`. The index sort is NumPy's LSD radix
//! sort. Values are sorted by counting instead: equal integers cannot be told
//! apart, so there is only one possible result.

use crate::error::NoMemory;
use crate::key::SortKey;
use crate::seq::Buffer;
use core::ptr;
use core::slice;

/// Integers of at most 16 bits.
pub(crate) trait SmallInt: SortKey {
    const BYTES: usize;
    /// `KEY_OF`: an unsigned number that orders like the key, or in reverse for
    /// descending sorts.
    fn bits<const DESC: bool>(self) -> u16;
}

macro_rules! small_int {
    ($($t:ty, $u:ty, $flip:expr;)*) => {$(
        impl SmallInt for $t {
            const BYTES: usize = size_of::<$t>();
            #[inline(always)]
            fn bits<const DESC: bool>(self) -> u16 {
                // Flipping the sign bit moves negative numbers below positive ones.
                let key = self as $u ^ $flip;
                (if DESC { !key } else { key }) as u16
            }
        }
    )*};
}

small_int! {
    bool, u8, 0;
    u8, u8, 0;
    i8, u8, 0x80;
    u16, u16, 0;
    i16, u16, 0x8000;
}

/// Stable sort of the existing permutation `perm` by the keys it refers to
/// (`aradixsort`).
///
/// # Safety
/// `perm` must point to `num` valid indices into `keys`.
pub(crate) unsafe fn argradixsort<T: SmallInt, const DESC: bool>(
    keys: *const T,
    perm: *mut isize,
    num: usize,
) -> Result<(), NoMemory> {
    if num < 2 {
        return Ok(());
    }
    let key = |index: isize| unsafe { (*keys.offset(index)).bits::<DESC>() };
    // SAFETY: guaranteed by the caller; `perm` is not accessed through the slice
    // after it has been modified.
    let order = unsafe { slice::from_raw_parts(perm, num) };

    let mut count = [[0usize; 256]; 2];
    let first = key(order[0]);
    let mut previous = first;
    let mut sorted = true;
    for &index in order {
        let k = key(index);
        sorted &= previous <= k;
        previous = k;
        count[0][k as usize & 0xff] += 1;
        if T::BYTES == 2 {
            count[1][k as usize >> 8] += 1;
        }
    }
    if sorted {
        return Ok(());
    }

    let aux = Buffer::<isize>::with_len(num)?;
    let (mut src, mut dst) = (perm, aux.ptr());
    for column in 0..T::BYTES {
        let byte = |k: u16| (k >> (8 * column)) as usize & 0xff;
        let count = &mut count[column];
        if count[byte(first)] == num {
            // All keys agree in this byte.
            continue;
        }
        let mut total = 0;
        for c in count.iter_mut() {
            total += core::mem::replace(c, total);
        }
        for i in 0..num {
            // SAFETY: the counts add up to `num`, so every slot below it is
            // written exactly once.
            unsafe {
                let index = *src.add(i);
                let slot = &mut count[byte(key(index))];
                *dst.add(*slot) = index;
                *slot += 1;
            }
        }
        core::mem::swap(&mut src, &mut dst);
    }
    if src != perm {
        unsafe { ptr::copy_nonoverlapping(src, perm, num) };
    }
    Ok(())
}

/// Sorts bytes by counting. `flip` is xored to get a key that orders as an
/// unsigned number.
pub(crate) fn sort_bytes(v: &mut [u8], flip: u8) {
    // Counting in several tables avoids a dependency between increments of the
    // same counter when neighbouring values are equal.
    let mut count = [[0usize; 256]; 4];
    let mut chunks = v.chunks_exact(4);
    for chunk in &mut chunks {
        for (table, &x) in count.iter_mut().zip(chunk) {
            table[x as usize] += 1;
        }
    }
    for &x in chunks.remainder() {
        count[0][x as usize] += 1;
    }
    let mut rest = v;
    for key in 0..=255u8 {
        let value = key ^ flip;
        let n = count.iter().map(|table| table[value as usize]).sum();
        let (run, tail) = rest.split_at_mut(n);
        run.fill(value);
        rest = tail;
    }
}

/// Sorts 16-bit integers by counting. `flip` is xored to get a key that orders
/// as an unsigned number.
pub(crate) fn sort_words(v: &mut [u16], flip: u16) -> Result<(), NoMemory> {
    let mut count = Vec::new();
    count.try_reserve_exact(1 << 16).map_err(|_| NoMemory)?;
    count.resize(1 << 16, 0usize);
    for &x in v.iter() {
        count[x as usize] += 1;
    }
    let mut rest = v;
    for key in 0..=u16::MAX {
        let value = key ^ flip;
        let n = count[value as usize];
        if n != 0 {
            let (run, tail) = rest.split_at_mut(n);
            run.fill(value);
            rest = tail;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_words(n: usize) -> Vec<u16> {
        let mut x = 12345u32;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 13) as u16
            })
            .collect()
    }

    fn check_arg<T: SmallInt, const DESC: bool>(v: &[T]) {
        let mut perm: Vec<isize> = (0..v.len() as isize).rev().collect();
        let mut expected = perm.clone();
        expected.sort_by_key(|&i| v[i as usize].bits::<DESC>());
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
        }
    }

    #[test]
    fn counting_sorts() {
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
