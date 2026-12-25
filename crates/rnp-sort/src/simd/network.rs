//! Bitonic sorting networks on vector registers.
//!
//! Ported from `xss-network-qsort.hpp`, `xss-optimal-networks.hpp`,
//! `xss-network-keyvaluesort.hpp` and `xss-reg-networks.hpp`.
//!
//! The order of the operands of every minimum and maximum matters: these
//! instructions return the second operand when comparing zeros of different sign.

use super::vector::{KeyVector, Vector};

/// Sorts lanes `i` and `j` of the columns (`COEX`).
#[inline(always)]
unsafe fn exchange<V: Vector>(regs: *mut V::Reg, i: usize, j: usize) {
    unsafe {
        let (a, b) = (*regs.add(i), *regs.add(j));
        *regs.add(i) = V::min(a, b);
        *regs.add(j) = V::max(a, b);
    }
}

/// Expands a list of comparators into straight-line code.
macro_rules! network {
    ($v:ident, $regs:ident: $($i:literal $j:literal),*) => {
        $( exchange::<$v>($regs, $i, $j); )*
    };
}

/// Sorts each column of the matrix whose rows are the registers
/// (`bitonic_sort_n_vec`).
///
/// The networks are the optimal ones collected at
/// <https://bertdobbelaere.github.io/sorting_networks.html>.
#[inline(always)]
unsafe fn sort_columns<V: Vector, const VECS: usize>(r: *mut V::Reg) {
    unsafe {
        match VECS {
            1 => {}
            2 => {
                network!(V, r: 0 1);
            }
            4 => {
                network!(V, r: 0 2, 1 3, 0 1, 2 3, 1 2);
            }
            8 => {
                network!(V, r:
                    0 2, 1 3, 4 6, 5 7,
                    0 4, 1 5, 2 6, 3 7,
                    0 1, 2 3, 4 5, 6 7,
                    2 4, 3 5,
                    1 4, 3 6,
                    1 2, 3 4, 5 6);
            }
            16 => {
                network!(V, r:
                    0 13, 1 12, 2 15, 3 14, 4 8, 5 6, 7 11, 9 10,
                    0 5, 1 7, 2 9, 3 4, 6 13, 8 14, 10 15, 11 12,
                    0 1, 2 3, 4 5, 6 8, 7 9, 10 11, 12 13, 14 15,
                    0 2, 1 3, 4 10, 5 11, 6 7, 8 9, 12 14, 13 15,
                    1 2, 3 12, 4 6, 5 7, 8 10, 9 11, 13 14,
                    1 4, 2 6, 5 8, 7 10, 9 13, 11 14,
                    2 4, 3 6, 9 12, 11 13,
                    3 5, 6 8, 7 9, 10 12,
                    3 4, 5 6, 7 8, 9 10, 11 12,
                    6 7, 8 9);
            }
            32 => {
                network!(V, r:
                    0 1, 2 3, 4 5, 6 7, 8 9, 10 11, 12 13, 14 15,
                    16 17, 18 19, 20 21, 22 23, 24 25, 26 27, 28 29, 30 31,
                    0 2, 1 3, 4 6, 5 7, 8 10, 9 11, 12 14, 13 15,
                    16 18, 17 19, 20 22, 21 23, 24 26, 25 27, 28 30, 29 31,
                    0 4, 1 5, 2 6, 3 7, 8 12, 9 13, 10 14, 11 15,
                    16 20, 17 21, 18 22, 19 23, 24 28, 25 29, 26 30, 27 31,
                    0 8, 1 9, 2 10, 3 11, 4 12, 5 13, 6 14, 7 15,
                    16 24, 17 25, 18 26, 19 27, 20 28, 21 29, 22 30, 23 31,
                    0 16, 1 8, 2 4, 3 12, 5 10, 6 9, 7 14, 11 13,
                    15 31, 17 24, 18 20, 19 28, 21 26, 22 25, 23 30, 27 29,
                    1 2, 3 5, 4 8, 6 22, 7 11, 9 25, 10 12, 13 14,
                    17 18, 19 21, 20 24, 23 27, 26 28, 29 30,
                    1 17, 2 18, 3 19, 4 20, 5 10, 7 23, 8 24, 11 27,
                    12 28, 13 29, 14 30, 21 26,
                    3 17, 4 16, 5 21, 6 18, 7 9, 8 20, 10 26, 11 23,
                    13 25, 14 28, 15 27, 22 24,
                    1 4, 3 8, 5 16, 7 17, 9 21, 10 22, 11 19, 12 20,
                    14 24, 15 26, 23 28, 27 30,
                    2 5, 7 8, 9 18, 11 17, 12 16, 13 22, 14 20, 15 19,
                    23 24, 26 29,
                    2 4, 6 12, 9 16, 10 11, 13 17, 14 18, 15 22, 19 25,
                    20 21, 27 29,
                    5 6, 8 12, 9 10, 11 13, 14 16, 15 17, 18 20, 19 23,
                    21 22, 25 26,
                    3 5, 6 7, 8 9, 10 12, 11 14, 13 16, 15 18, 17 20,
                    19 21, 22 23, 24 25, 26 28,
                    3 4, 5 6, 7 8, 9 10, 11 12, 13 14, 15 16, 17 18,
                    19 20, 21 22, 23 24, 25 26, 27 28);
            }
            _ => unreachable!(),
        }
    }
}

/// One round of `merge_substep_n_vec`: merges pairs of neighbouring groups of
/// `SIZE / 2` registers, comparing blocks of `N` lanes.
#[inline(always)]
unsafe fn merge_groups<V: Vector, const VECS: usize, const N: usize, const SIZE: usize>(
    regs: *mut V::Reg,
) {
    if SIZE > VECS {
        return;
    }
    let mut group = 0;
    while group < VECS {
        unsafe {
            let r = regs.add(group);
            for i in SIZE / 2..SIZE {
                *r.add(i) = V::reverse::<N>(*r.add(i));
            }
            for i in 0..SIZE / 2 {
                exchange::<V>(r, i, SIZE - 1 - i);
            }
        }
        group += SIZE;
    }
}

/// Merges the halves of each block of `N` lanes, both of which are sorted
/// (`internal_merge_n_vec`).
#[inline(always)]
unsafe fn merge_lanes<V: Vector, const N: usize>(mut v: V::Reg) -> V::Reg {
    #[inline(always)]
    unsafe fn clean<V: Vector, const N: usize>(v: V::Reg) -> V::Reg {
        unsafe {
            let swapped = V::swap::<N>(v);
            V::blend::<N>(V::min(swapped, v), V::max(swapped, v))
        }
    }
    unsafe {
        let reversed = V::reverse::<N>(v);
        v = V::blend::<N>(V::min(reversed, v), V::max(reversed, v));
        if const { N > 16 } {
            v = clean::<V, 16>(v);
        }
        if const { N > 8 } {
            v = clean::<V, 8>(v);
        }
        if const { N > 4 } {
            v = clean::<V, 4>(v);
        }
        if const { N > 2 } {
            v = clean::<V, 2>(v);
        }
        v
    }
}

/// Doubles the length of the sorted runs, which are blocks of `N / 2` lanes spread
/// over all registers (`merge_step_n_vec`).
#[inline(always)]
unsafe fn merge_step<V: Vector, const VECS: usize, const N: usize>(regs: *mut V::Reg) {
    unsafe {
        merge_groups::<V, VECS, N, 32>(regs);
        merge_groups::<V, VECS, N, 16>(regs);
        merge_groups::<V, VECS, N, 8>(regs);
        merge_groups::<V, VECS, N, 4>(regs);
        merge_groups::<V, VECS, N, 2>(regs);
        for i in 0..VECS {
            *regs.add(i) = merge_lanes::<V, N>(*regs.add(i));
        }
    }
}

/// Sorts `VECS * LANES` keys (`sort_vectors`).
#[inline(always)]
pub(super) unsafe fn sort_registers<V: Vector, const VECS: usize>(regs: &mut [V::Reg; VECS]) {
    let regs = regs.as_mut_ptr();
    unsafe {
        sort_columns::<V, VECS>(regs);
        merge_step::<V, VECS, 2>(regs);
        if const { V::LANES >= 4 } {
            merge_step::<V, VECS, 4>(regs);
        }
        if const { V::LANES >= 8 } {
            merge_step::<V, VECS, 8>(regs);
        }
        if const { V::LANES >= 16 } {
            merge_step::<V, VECS, 16>(regs);
        }
        if const { V::LANES >= 32 } {
            merge_step::<V, VECS, 32>(regs);
        }
    }
}

/// Sorts an array of more than half as many and at most as many keys as fit into
/// `VECS` registers, or any smaller number if `VECS` is 1 (`sort_n_vec`).
#[inline(always)]
pub(super) unsafe fn sort_array<V: Vector, const VECS: usize>(keys: *mut V::Key, n: usize) {
    unsafe {
        // Only the upper half of the registers can be partly filled.
        let mut masks = [V::first(0); VECS];
        let mut regs = [V::splat(V::MAX); VECS];
        for i in 0..VECS / 2 {
            regs[i] = V::load(keys.add(i * V::LANES));
        }
        for i in VECS / 2..VECS {
            masks[i] = V::first(n.saturating_sub(i * V::LANES).min(V::LANES));
            regs[i] = V::load_masked(masks[i], keys.wrapping_add(i * V::LANES));
        }
        sort_registers::<V, VECS>(&mut regs);
        for i in 0..VECS / 2 {
            V::store(keys.add(i * V::LANES), regs[i]);
        }
        for i in VECS / 2..VECS {
            V::store_masked(masks[i], keys.wrapping_add(i * V::LANES), regs[i]);
        }
    }
}

/// Sorts the lanes of one register (`sort_reg_4lanes` to `sort_reg_32lanes`).
#[inline(always)]
pub(super) unsafe fn sort_lanes<V: Vector>(mut v: V::Reg) -> V::Reg {
    /// `cmp_merge`
    #[inline(always)]
    unsafe fn step<V: Vector, const N: usize>(v: V::Reg, other: V::Reg) -> V::Reg {
        unsafe { V::blend::<N>(V::min(other, v), V::max(other, v)) }
    }
    macro_rules! level {
        ($n:literal: $($swap:literal)*) => {
            v = step::<V, $n>(v, V::reverse::<$n>(v));
            $( v = step::<V, $swap>(v, V::swap::<$swap>(v)); )*
        };
    }
    unsafe {
        level!(2:);
        level!(4: 2);
        if const { V::LANES >= 8 } {
            level!(8: 4 2);
        }
        if const { V::LANES >= 16 } {
            level!(16: 8 4 2);
        }
        if const { V::LANES >= 32 } {
            level!(32: 16 8 4 2);
        }
        v
    }
}

/// The index register that accompanies the keys of `V`.
pub(super) type IndexReg<V> = <<V as KeyVector>::Index as Vector>::Reg;

/// Sorts lanes `i` and `j` of the columns by key (key-value `COEX`).
#[inline(always)]
unsafe fn exchange_pairs<V: KeyVector>(
    keys: *mut V::Reg,
    index: *mut IndexReg<V>,
    i: usize,
    j: usize,
) {
    unsafe {
        let (k1, k2) = (*keys.add(i), *keys.add(j));
        let (i1, i2) = (*index.add(i), *index.add(j));
        let low = V::min(k1, k2);
        *keys.add(i) = low;
        *keys.add(j) = V::max(k1, k2);
        let keep = V::index_mask(V::eq(low, k1));
        *index.add(i) = V::Index::select(keep, i1, i2);
        *index.add(j) = V::Index::select(keep, i2, i1);
    }
}

/// Key-value `cmp_merge`.
#[inline(always)]
unsafe fn merge_pairs<V: KeyVector, const N: usize>(
    keys: V::Reg,
    index: IndexReg<V>,
    other_keys: V::Reg,
    other_index: IndexReg<V>,
) -> (V::Reg, IndexReg<V>) {
    unsafe {
        let merged = V::blend::<N>(V::min(other_keys, keys), V::max(other_keys, keys));
        let keep = V::index_mask(V::eq(merged, keys));
        (merged, V::Index::select(keep, index, other_index))
    }
}

/// Compares each block of `N` lanes with its mirror image.
#[inline(always)]
unsafe fn merge_reversed_pairs<V: KeyVector, const N: usize>(
    k: V::Reg,
    i: IndexReg<V>,
) -> (V::Reg, IndexReg<V>) {
    unsafe { merge_pairs::<V, N>(k, i, V::reverse::<N>(k), V::Index::reverse::<N>(i)) }
}

/// Compares the halves of each block of `N` lanes.
#[inline(always)]
unsafe fn merge_swapped_pairs<V: KeyVector, const N: usize>(
    k: V::Reg,
    i: IndexReg<V>,
) -> (V::Reg, IndexReg<V>) {
    unsafe { merge_pairs::<V, N>(k, i, V::swap::<N>(k), V::Index::swap::<N>(i)) }
}

/// Sorts the lanes of a register pair by key (`sort_vec_dispatch`).
#[inline(always)]
unsafe fn sort_pair_lanes<V: KeyVector>(
    mut k: V::Reg,
    mut i: IndexReg<V>,
) -> (V::Reg, IndexReg<V>) {
    unsafe {
        (k, i) = merge_reversed_pairs::<V, 2>(k, i);
        (k, i) = merge_reversed_pairs::<V, 4>(k, i);
        (k, i) = merge_swapped_pairs::<V, 2>(k, i);
        if const { V::LANES >= 8 } {
            (k, i) = merge_reversed_pairs::<V, 8>(k, i);
            (k, i) = merge_swapped_pairs::<V, 4>(k, i);
            (k, i) = merge_swapped_pairs::<V, 2>(k, i);
        }
        (k, i)
    }
}

/// Merges sorted groups of `SIZE / 2` register pairs into groups of `SIZE`
/// (`bitonic_merge_n_vec`).
#[inline(always)]
unsafe fn merge_pair_groups<V: KeyVector, const VECS: usize, const SIZE: usize>(
    keys: *mut V::Reg,
    index: *mut IndexReg<V>,
) {
    /// Reverses all lanes of a register pair.
    #[inline(always)]
    unsafe fn reverse<V: KeyVector>(k: *mut V::Reg, i: *mut IndexReg<V>) {
        unsafe {
            if const { V::LANES == 8 } {
                *k = V::reverse::<8>(*k);
                *i = V::Index::reverse::<8>(*i);
            } else {
                *k = V::reverse::<4>(*k);
                *i = V::Index::reverse::<4>(*i);
            }
        }
    }
    if SIZE > VECS {
        return;
    }
    let mut group = 0;
    while group < VECS {
        unsafe {
            let (k, i) = (keys.add(group), index.add(group));
            // Compare the lower half with the mirror image of the upper half.
            for low in 0..SIZE / 2 {
                let high = SIZE - 1 - low;
                reverse::<V>(k.add(high), i.add(high));
                exchange_pairs::<V>(k, i, low, high);
                reverse::<V>(k.add(high), i.add(high));
            }
            // `bitonic_clean_n_vec`
            let mut size = SIZE / 2;
            while size >= 2 {
                let mut start = 0;
                while start < SIZE {
                    for low in start..start + size / 2 {
                        exchange_pairs::<V>(k, i, low, low + size / 2);
                    }
                    start += size;
                }
                size /= 2;
            }
            // `bitonic_merge_dispatch`
            for v in 0..SIZE {
                let (mut kv, mut iv) = (*k.add(v), *i.add(v));
                if const { V::LANES >= 8 } {
                    (kv, iv) = merge_swapped_pairs::<V, 8>(kv, iv);
                }
                (kv, iv) = merge_swapped_pairs::<V, 4>(kv, iv);
                (kv, iv) = merge_swapped_pairs::<V, 2>(kv, iv);
                *k.add(v) = kv;
                *i.add(v) = iv;
            }
        }
        group += SIZE;
    }
}

/// Sorts an array of indices by the keys they refer to. The array has more than
/// half as many and at most as many elements as fit into `VECS` registers, or any
/// smaller number if `VECS` is 1 (`argsort_n_vec`).
#[inline(always)]
pub(super) unsafe fn argsort_array<V: KeyVector, const VECS: usize>(
    keys: *const V::Key,
    index: *mut u64,
    n: usize,
) {
    unsafe {
        let mut masks = [V::first(0); VECS];
        let mut k = [V::splat(V::MAX); VECS];
        let mut i = [V::Index::splat(u64::MAX); VECS];
        for v in 0..VECS / 2 {
            i[v] = V::Index::load(index.add(v * V::LANES));
            k[v] = V::gather(keys, index.add(v * V::LANES));
        }
        for v in VECS / 2..VECS {
            masks[v] = V::first(n.saturating_sub(v * V::LANES).min(V::LANES));
            i[v] = V::Index::load_masked(
                V::index_mask(masks[v]),
                index.wrapping_add(v * V::LANES),
            );
            k[v] = V::gather_masked(masks[v], keys, i[v]);
        }
        for v in 0..VECS {
            (k[v], i[v]) = sort_pair_lanes::<V>(k[v], i[v]);
        }
        let (kp, ip) = (k.as_mut_ptr(), i.as_mut_ptr());
        merge_pair_groups::<V, VECS, 2>(kp, ip);
        merge_pair_groups::<V, VECS, 4>(kp, ip);
        merge_pair_groups::<V, VECS, 8>(kp, ip);
        merge_pair_groups::<V, VECS, 16>(kp, ip);
        merge_pair_groups::<V, VECS, 32>(kp, ip);
        merge_pair_groups::<V, VECS, 64>(kp, ip);
        for v in 0..VECS / 2 {
            V::Index::store(index.add(v * V::LANES), i[v]);
        }
        for v in VECS / 2..VECS {
            V::Index::store_masked(
                V::index_mask(masks[v]),
                index.wrapping_add(v * V::LANES),
                i[v],
            );
        }
    }
}
