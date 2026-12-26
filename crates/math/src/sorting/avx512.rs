//! Quicksort of integers with AVX-512 instructions, written for this crate; it
//! takes the place of the x86-simd-sort library NumPy uses. The result of
//! sorting integers does not depend on the algorithm.

use std::arch::x86_64::*;

/// Whether the functions of this module may be called.
#[inline]
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("popcnt")
}

/// Vectors in the largest sorting network.
const NETWORK: usize = 16;

macro_rules! quicksort {
    ($module:ident, $t:ty, $mask:ty, $lanes:literal, step: $step:literal,
     sort: [$($sort:literal),*], merge: [$($merge:literal),*],
     $set1:ident, $mask_loadu:ident, $mask_storeu:ident, $min:ident, $max:ident,
     $cmpgt:ident, $cmpge:ident, $part:ident, $permute:ident, $exchange:ident) => {
        pub(super) mod $module {
            use super::*;

            const LANES: usize = $lanes;
            const SHORT: usize = NETWORK * LANES;
            /// Longer ranges are partitioned in larger steps, which has fewer branches
            /// to predict.
            const LONG: usize = 1024;

            /// Sort in ascending order. The CPU must have AVX-512F and `popcnt`.
            #[target_feature(enable = "avx512f,popcnt")]
            pub fn sort(v: &mut [$t]) {
                let depth = 2 * v.len().max(1).ilog2();
                sort_range(v, depth);
            }

            #[target_feature(enable = "avx512f,popcnt")]
            fn sort_range(mut v: &mut [$t], mut depth: u32) {
                while v.len() > SHORT {
                    if depth == 0 {
                        return v.sort_unstable();
                    }
                    depth -= 1;
                    let pivot = choose_pivot(v);
                    let middle = if v.len() >= LONG {
                        partition::<false, $step>(v, pivot)
                    } else {
                        partition::<false, 4>(v, pivot)
                    };
                    if middle == v.len() {
                        // The pivot is the maximum: everything equal to it is done
                        // once it is at the end.
                        let middle = partition::<true, 4>(v, pivot);
                        v = &mut v[..middle];
                        continue;
                    }
                    let (left, right) = v.split_at_mut(middle);
                    let (short, long) =
                        if left.len() < right.len() { (left, right) } else { (right, left) };
                    sort_range(short, depth);
                    v = long;
                }
                sort_short(v);
            }

            /// The median of some numbers from all over the range.
            #[target_feature(enable = "avx512f,popcnt")]
            fn choose_pivot(v: &[$t]) -> $t {
                let count = if v.len() < 4096 { 2 * LANES } else { SHORT };
                let mut sample = [0; SHORT];
                let step = v.len() / count;
                // Vary the place inside each step, so that periodic data does not
                // give a sample of equal numbers.
                for (i, x) in sample[..count].iter_mut().enumerate() {
                    *x = v[i * step + (i * 7) % step];
                }
                sort_short(&mut sample[..count]);
                sample[count / 2 - 1]
            }

            /// Move numbers greater than the pivot to the end, or with `OR_EQUAL`
            /// also those equal to it. Returns how many stay in front. Reads `STEP`
            /// vectors at a time.
            #[target_feature(enable = "avx512f,popcnt")]
            fn partition<const OR_EQUAL: bool, const STEP: usize>(v: &mut [$t], pivot: $t) -> usize {
                let block_len = STEP * LANES;
                assert!(v.len() >= 2 * block_len + LANES);
                let base = v.as_mut_ptr();
                let pivots = $set1(pivot);
                let (mut low, mut high) = (0, v.len());
                // SAFETY: `low <= high` are inside the slice. Whole vectors are only
                // written where at least a vector has been read: see below.
                unsafe {
                    for _ in 0..v.len() % LANES {
                        let (x, y) = (*base.add(low), *base.add(high - 1));
                        let big = if OR_EQUAL { x >= pivot } else { x > pivot };
                        *base.add(low) = if big { y } else { x };
                        *base.add(high - 1) = if big { x } else { y };
                        low += !big as usize;
                        high -= big as usize;
                    }
                    let load = |at: usize| _mm512_loadu_si512(base.add(at).cast());
                    // Put the numbers of one vector on their sides. The distance of `low`
                    // and `high` is known, so there is only one count to wait for.
                    let mut room = high - low;
                    macro_rules! place {
                        ($x:expr) => {
                            let x = $x;
                            let big: $mask =
                                if OR_EQUAL { $cmpge(x, pivots) } else { $cmpgt(x, pivots) };
                            let count = big.count_ones() as usize;
                            // The small numbers followed by the big ones, stored at
                            // both ends of the room.
                            let parted = $part(x, big);
                            room -= LANES;
                            _mm512_storeu_si512(base.add(low).cast(), parted);
                            _mm512_storeu_si512(base.add(low + room).cast(), parted);
                            low += LANES - count;
                        };
                    }
                    // Holding the first and the last block makes room in the slice:
                    // `low..read_low` and `read_high..high` are free, two blocks
                    // together. Reading on the side with less room leaves at least
                    // one block on either side.
                    let mut held = [[_mm512_setzero_si512(); STEP]; 2];
                    for k in 0..STEP {
                        held[0][k] = load(low + k * LANES);
                        held[1][k] = load(high - (k + 1) * LANES);
                    }
                    let (mut read_low, mut read_high) = (low + block_len, high - block_len);
                    while read_high - read_low >= block_len {
                        let from_low = read_low - low <= low + room - read_high;
                        let at = if from_low { read_low } else { read_high - block_len };
                        read_low += if from_low { block_len } else { 0 };
                        read_high -= if from_low { 0 } else { block_len };
                        let mut block = [_mm512_setzero_si512(); STEP];
                        for k in 0..STEP {
                            block[k] = load(at + k * LANES);
                        }
                        for x in block {
                            place!(x);
                        }
                    }
                    while read_low < read_high {
                        let x;
                        if read_low - low <= low + room - read_high {
                            x = load(read_low);
                            read_low += LANES;
                        } else {
                            read_high -= LANES;
                            x = load(read_high);
                        }
                        place!(x);
                    }
                    for x in held.into_iter().flatten() {
                        place!(x);
                    }
                }
                low
            }

            /// Sort up to `SHORT` numbers.
            #[target_feature(enable = "avx512f,popcnt")]
            fn sort_short(v: &mut [$t]) {
                match v.len().div_ceil(LANES) {
                    0 => {}
                    1 => network::<1>(v),
                    2 => network::<2>(v),
                    3..=4 => network::<4>(v),
                    5..=8 => network::<8>(v),
                    _ => network::<16>(v),
                }
            }

            /// Compare lanes whose numbers differ by the bits of `distance` and put
            /// the smaller number into the lower lane.
            #[inline]
            #[target_feature(enable = "avx512f,popcnt")]
            fn exchange_lanes(x: __m512i, distance: usize) -> __m512i {
                let mut partner = [0; LANES];
                let mut upper: $mask = 0;
                for (i, partner) in partner.iter_mut().enumerate() {
                    *partner = (i ^ distance) as $t;
                    if i > i ^ distance {
                        upper |= 1 << i;
                    }
                }
                // SAFETY: the array has the size of a vector.
                let partner = unsafe { _mm512_loadu_si512(partner.as_ptr().cast()) };
                $exchange(x, $permute(partner, x), upper)
            }

            /// Bitonic sorting network over `N` vectors.
            #[target_feature(enable = "avx512f,popcnt")]
            fn network<const N: usize>(v: &mut [$t]) {
                let len = v.len();
                assert!(len <= N * LANES);
                // Which lanes of vector `i` exist; the others hold the maximum.
                let lanes = |i: usize| -> $mask {
                    match len.saturating_sub(i * LANES) {
                        n if n >= LANES => <$mask>::MAX,
                        n => (1 << n) - 1,
                    }
                };
                let base = v.as_mut_ptr();
                let fill = $set1(<$t>::MAX);
                let mut x = [fill; N];
                for i in 0..N {
                    // SAFETY: only lanes inside the slice are read.
                    x[i] = unsafe {
                        $mask_loadu(fill, lanes(i), base.wrapping_add(i * LANES).cast())
                    };
                    $(x[i] = exchange_lanes(x[i], $sort);)*
                }
                let mut sorted = 1;
                while sorted < N {
                    // Merge pairs of `sorted` vectors: an ascending range followed by
                    // a descending one is sorted by halving the distance each time.
                    for pair in x.chunks_exact_mut(2 * sorted) {
                        pair[sorted..].reverse();
                        for x in &mut pair[sorted..] {
                            let mut reversed = [0; LANES];
                            for (i, lane) in reversed.iter_mut().enumerate() {
                                *lane = (LANES - 1 - i) as $t;
                            }
                            // SAFETY: the array has the size of a vector.
                            let reversed =
                                unsafe { _mm512_loadu_si512(reversed.as_ptr().cast()) };
                            *x = $permute(reversed, *x);
                        }
                        let mut distance = sorted;
                        while distance > 0 {
                            for part in pair.chunks_exact_mut(2 * distance) {
                                let (a, b) = part.split_at_mut(distance);
                                for (a, b) in a.iter_mut().zip(b) {
                                    (*a, *b) = ($min(*a, *b), $max(*a, *b));
                                }
                            }
                            distance /= 2;
                        }
                        for x in pair {
                            $(*x = exchange_lanes(*x, $merge);)*
                        }
                    }
                    sorted *= 2;
                }
                for i in 0..N {
                    // SAFETY: only lanes inside the slice are written.
                    unsafe {
                        $mask_storeu(base.wrapping_add(i * LANES).cast(), lanes(i), x[i]);
                    }
                }
            }
        }
    };
}

/// Orders of the lanes for `part_epi64`: for each mask the numbers of the lanes
/// that are not in it, then those of the others, one per byte.
static PART_ORDERS: [[u8; 8]; 256] = {
    let mut orders = [[0; 8]; 256];
    let mut mask = 0u32;
    while mask < 256 {
        let (mut small, mut big, mut lane) = (0, 8 - mask.count_ones() as usize, 0);
        while lane < 8 {
            let place = if mask >> lane & 1 == 0 { &mut small } else { &mut big };
            orders[mask as usize][*place] = lane as u8;
            *place += 1;
            lane += 1;
        }
        mask += 1;
    }
    orders
};

/// Move the lanes in `big` behind the others, keeping the order inside both parts.
#[inline]
#[target_feature(enable = "avx512f,popcnt")]
fn part_epi64(x: __m512i, big: __mmask8) -> __m512i {
    let order = u64::from_le_bytes(PART_ORDERS[big as usize]);
    _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(_mm_cvtsi64_si128(order as i64)), x)
}

/// See [`part_epi64`].
#[inline]
#[target_feature(enable = "avx512f,popcnt")]
fn part_epi32(x: __m512i, big: __mmask16) -> __m512i {
    static LANES: [i32; 32] = {
        let mut lanes = [0; 32];
        let mut i = 0;
        while i < 32 {
            lanes[i] = i as i32 % 16;
            i += 1;
        }
        lanes
    };
    // Both parts are at the start of a vector of zeros. Turn one to the other end.
    let small = _mm512_maskz_compress_epi32(!big, x);
    let large = _mm512_maskz_compress_epi32(big, x);
    // SAFETY: the count is at most 16.
    let turn = unsafe { _mm512_loadu_si512(LANES.as_ptr().add(big.count_ones() as usize).cast()) };
    _mm512_or_si512(small, _mm512_permutexvar_epi32(turn, large))
}

/// The smaller of each pair of lanes, or the larger one for lanes in `upper`. The
/// pairs are the same number in `x` and another lane of `x`.
#[inline]
#[target_feature(enable = "avx512f,popcnt")]
fn exchange_epi64(x: __m512i, other: __m512i, upper: __mmask8) -> __m512i {
    // A comparison is cheaper than a minimum of 64-bit integers. Which of two equal
    // numbers is taken does not matter.
    _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask(x, other) ^ upper, x, other)
}

/// See [`exchange_epi64`].
#[inline]
#[target_feature(enable = "avx512f,popcnt")]
fn exchange_epi32(x: __m512i, other: __m512i, upper: __mmask16) -> __m512i {
    _mm512_mask_blend_epi32(upper, _mm512_min_epi32(x, other), _mm512_max_epi32(x, other))
}

quicksort!(int64, i64, __mmask8, 8, step: 8, sort: [1, 3, 1, 7, 2, 1], merge: [4, 2, 1],
    _mm512_set1_epi64, _mm512_mask_loadu_epi64, _mm512_mask_storeu_epi64,
    _mm512_min_epi64, _mm512_max_epi64, _mm512_cmpgt_epi64_mask, _mm512_cmpge_epi64_mask,
    part_epi64, _mm512_permutexvar_epi64, exchange_epi64);
quicksort!(int32, i32, __mmask16, 16, step: 4, sort: [1, 3, 1, 7, 2, 1, 15, 4, 2, 1], merge: [8, 4, 2, 1],
    _mm512_set1_epi32, _mm512_mask_loadu_epi32, _mm512_mask_storeu_epi32,
    _mm512_min_epi32, _mm512_max_epi32, _mm512_cmpgt_epi32_mask, _mm512_cmpge_epi32_mask,
    part_epi32, _mm512_permutexvar_epi32, exchange_epi32);
