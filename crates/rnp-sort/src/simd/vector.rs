//! What the vector sorts need to know about an instruction set.
//!
//! The implementations take the place of the `zmm_vector`, `ymm_vector`,
//! `avx2_vector` and `avx2_half_vector` classes of `x86-simd-sort`.

use crate::key::SortKey;

/// A register holding [`LANES`](Self::LANES) keys.
///
/// Swizzles take the size `N` of the blocks they work on, a power of two between 2
/// and `LANES`.
///
/// # Safety
///
/// Every method requires the instruction set of the implementation. Pointers need
/// not be aligned.
pub(super) trait Vector: Copy + 'static {
    /// `type_t`
    type Key: SortKey + PartialEq;
    /// `reg_t`
    type Reg: Copy;
    /// `opmask_t`: one flag per lane.
    type Mask: Copy;

    /// `numlanes`
    const LANES: usize;
    /// How many registers the largest sorting network of the quicksort has
    /// (`network_sort_threshold / numlanes`).
    const NETWORK: usize;
    /// `partition_unroll_factor`, at most 8.
    const UNROLL: usize;
    /// `type_max()`
    const MAX: Self::Key;
    /// `type_min()`
    const MIN: Self::Key;

    /// `next_value`: a pivot that separates `key` from everything above it.
    fn next_above(key: Self::Key) -> Self::Key;
    /// `is_a_nan`. NaN sorts last, so it is the only value above the largest key.
    #[inline(always)]
    fn is_nan(key: Self::Key) -> bool {
        Self::MAX.less(&key)
    }
    /// Whether any lane is NaN.
    #[inline(always)]
    unsafe fn any_nan(r: Self::Reg) -> bool {
        unsafe { !Self::is_full(Self::eq(r, r)) }
    }

    unsafe fn load(p: *const Self::Key) -> Self::Reg;
    unsafe fn store(p: *mut Self::Key, r: Self::Reg);
    /// All lanes set to `key`.
    unsafe fn splat(key: Self::Key) -> Self::Reg;
    /// The register that [`ge`](Self::ge) compares with to partition by `pivot`.
    #[inline(always)]
    unsafe fn pivot(pivot: Self::Key) -> Self::Reg {
        unsafe { Self::splat(pivot) }
    }

    /// `get_partial_loadmask`: the first `n <= LANES` lanes.
    unsafe fn first(n: usize) -> Self::Mask;
    /// Loads the lanes in `mask`, which is all that has to be readable, and fills
    /// the others with the largest key.
    unsafe fn load_masked(mask: Self::Mask, p: *const Self::Key) -> Self::Reg;
    unsafe fn store_masked(mask: Self::Mask, p: *mut Self::Key, r: Self::Reg);

    /// `a < b ? a : b`. With two zeros or a NaN the result is `b`.
    unsafe fn min(a: Self::Reg, b: Self::Reg) -> Self::Reg;
    /// `a > b ? a : b`. With two zeros or a NaN the result is `b`.
    unsafe fn max(a: Self::Reg, b: Self::Reg) -> Self::Reg;
    unsafe fn ge(a: Self::Reg, b: Self::Reg) -> Self::Mask;
    unsafe fn eq(a: Self::Reg, b: Self::Reg) -> Self::Mask;
    /// Whether every lane is in the mask.
    unsafe fn is_full(mask: Self::Mask) -> bool;
    /// `mask ? a : b`
    unsafe fn select(mask: Self::Mask, a: Self::Reg, b: Self::Reg) -> Self::Reg;
    /// The smallest key of the register.
    unsafe fn reduce_min(r: Self::Reg) -> Self::Key;
    /// The largest key of the register.
    unsafe fn reduce_max(r: Self::Reg) -> Self::Key;

    /// `double_compressstore`: writes the lanes outside `ge` to the start of `left`
    /// and those inside to the end of `right`, both of which have room for a whole
    /// register. Returns the number of lanes inside.
    unsafe fn split_store(
        left: *mut Self::Key,
        right: *mut Self::Key,
        ge: Self::Mask,
        r: Self::Reg,
    ) -> usize;

    /// `swap_n`: exchanges the halves of each block.
    unsafe fn swap<const N: usize>(r: Self::Reg) -> Self::Reg;
    /// `reverse_n`: reverses each block.
    unsafe fn reverse<const N: usize>(r: Self::Reg) -> Self::Reg;
    /// `merge_n`: takes the lower half of each block from `low` and the upper half
    /// from `high`.
    unsafe fn blend<const N: usize>(low: Self::Reg, high: Self::Reg) -> Self::Reg;
}

/// A key register that can be sorted together with a register of 64-bit indices.
pub(super) trait KeyVector: Vector {
    /// The index register. It has as many lanes as the key register.
    type Index: Vector<Key = u64>;

    /// `resize_mask`
    unsafe fn index_mask(mask: Self::Mask) -> <Self::Index as Vector>::Mask;
    /// `i64gather`: loads the keys that `LANES` consecutive indices refer to.
    unsafe fn gather(keys: *const Self::Key, index: *const u64) -> Self::Reg;
    /// Loads the keys that the lanes of `index` in `mask` refer to and fills the
    /// other lanes with the largest key.
    unsafe fn gather_masked(
        mask: Self::Mask,
        keys: *const Self::Key,
        index: <Self::Index as Vector>::Reg,
    ) -> Self::Reg;
}
