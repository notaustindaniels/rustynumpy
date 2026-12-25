//! Radix sort of integers, least significant byte first (`npysort/radixsort.hpp`).

use super::OutOfMemory;

/// An integer whose bytes can be sorted one after the other.
///
/// # Safety
/// `radix_key` must give the same result every time and never panic: the sorts
/// count the keys first and rely on finding the same ones again.
pub unsafe trait RadixKey: Copy + 'static {
    /// Bits that sort in ascending order as an unsigned number.
    fn radix_key(self) -> u64;
}
macro_rules! radix_keys {
    ($($t:ty, $unsigned:ty);*) => {$(
        // SAFETY: depends on the number only.
        unsafe impl RadixKey for $t {
            #[inline(always)]
            fn radix_key(self) -> u64 {
                // The smallest value of a signed type is its sign bit alone.
                (self ^ <$t>::MIN) as $unsigned as u64
            }
        }
    )*};
}
radix_keys!(u8, u8; i8, u8; u16, u16; i16, u16; u32, u32; i32, u32; u64, u64; i64, u64);

#[inline(always)]
fn key_of<T: RadixKey>(x: T, descending: bool) -> u64 {
    if descending { !x.radix_key() } else { x.radix_key() }
}

/// Sort stably in time proportional to the length times the size of a number.
/// Returns at once if the numbers are in order.
pub fn radixsort<T: RadixKey>(v: &mut [T], descending: bool) -> Result<(), OutOfMemory> {
    let key = |x: &T| key_of(*x, descending);
    if v.is_sorted_by_key(key) {
        return Ok(());
    }
    let mut spare = Vec::new();
    spare.try_reserve_exact(v.len()).map_err(|_| OutOfMemory)?;
    spare.extend_from_slice(v);
    sort_columns::<T, T>(v, &mut spare, key);
    Ok(())
}

/// Like [`radixsort`] for the indices `idx` into `v`.
///
/// # Panics
/// If an index is out of bounds.
pub fn aradixsort<T: RadixKey>(
    v: &[T],
    idx: &mut [i64],
    descending: bool,
) -> Result<(), OutOfMemory> {
    super::check_indices(idx, v.len());
    // SAFETY: the indices are valid.
    let key = |i: &i64| key_of(unsafe { *v.get_unchecked(*i as usize) }, descending);
    if idx.is_sorted_by_key(key) {
        return Ok(());
    }
    let mut spare = Vec::new();
    spare.try_reserve_exact(idx.len()).map_err(|_| OutOfMemory)?;
    spare.extend_from_slice(idx);
    sort_columns::<T, i64>(idx, &mut spare, key);
    Ok(())
}

/// Sort `items` by the bytes of their keys, which have the size of `T`. `spare`
/// has the same length; its contents do not matter.
fn sort_columns<T, I: Copy>(items: &mut [I], spare: &mut [I], key: impl Fn(&I) -> u64) {
    match size_of::<T>() {
        1 => sort_bytes::<1, I>(items, spare, key),
        2 => sort_bytes::<2, I>(items, spare, key),
        4 => sort_bytes::<4, I>(items, spare, key),
        _ => sort_bytes::<8, I>(items, spare, key),
    }
}

fn sort_bytes<const BYTES: usize, I: Copy>(
    items: &mut [I],
    spare: &mut [I],
    key: impl Fn(&I) -> u64,
) {
    let byte = |key: u64, column: usize| (key >> (8 * column)) as u8 as usize;
    let mut counts = [[0usize; 256]; BYTES];
    for item in items.iter() {
        let key = key(item);
        for (column, counts) in counts.iter_mut().enumerate() {
            counts[byte(key, column)] += 1;
        }
    }
    let first = key(&items[0]);
    let (mut source, mut target) = (items, spare);
    let mut swapped = false;
    for (column, places) in counts.iter_mut().enumerate() {
        if places[byte(first, column)] == source.len() {
            // All items have the same byte here.
            continue;
        }
        let mut place = 0;
        for count in places.iter_mut() {
            place += std::mem::replace(count, place);
        }
        for item in source.iter() {
            let place = &mut places[byte(key(item), column)];
            // SAFETY: the counts add up to the length, so every place is inside.
            unsafe { *target.get_unchecked_mut(*place) = *item };
            *place += 1;
        }
        std::mem::swap(&mut source, &mut target);
        swapped = !swapped;
    }
    if swapped {
        // The result is in the spare memory, which is `source` by now.
        target.copy_from_slice(source);
    }
}
