//! Fixed-width strings: the `S` and `U` dtypes, and `V` without fields.
//!
//! Ported from `string_like_type` in `common/numpy_tag.h`, `STRING_compare` and
//! `UNICODE_compare` in `multiarray/arraytypes.c.src` and the string versions of the
//! algorithms in `npysort`. Characters compare as unsigned numbers, and all characters
//! count: a shorter string is padded with zeros, which sort first.
//!
//! Strings that compare equal consist of the same bytes, so a sorted array can look only
//! one way, whichever algorithm produced it. Strings of up to 16 bytes are sorted as
//! integers for that reason. The [`argsort`] that is not stable performs the same
//! comparisons as NumPy's, on integers if possible.
//!
//! None of the functions require strings to be aligned.

use crate::error::{IndexOutOfRange, NoMemory, Side, SortError, SortKind};
use crate::introsort::{heapsort, introsort};
use crate::key::{Rank, Wide};
use crate::search::SearchError;
use crate::seq::{Buffer, ItemIndices, Items, MergeSeq, infallible};
use crate::sort::{
    SMALL, has_few_runs, sort_private_integers, stable_argsort_ranks, unstable_argsort_ranks,
};
use crate::timsort::{MergePolicy, timsort};
use core::cmp::Ordering;
use core::convert::Infallible;
use core::slice::from_raw_parts_mut;

/// How the characters of a string are stored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chars {
    /// Single bytes, as in the `S` dtype. Also right for `V` dtypes without fields.
    Bytes,
    /// UCS4 in the byte order of the machine, as in the `U` dtype. The size of a string
    /// must be a multiple of 4.
    Ucs4,
    /// UCS4 in the opposite byte order.
    Ucs4Swapped,
}

impl Chars {
    /// Whether the order is that of `memcmp`, as for bytes and big-endian numbers.
    #[inline(always)]
    fn bytewise(self) -> bool {
        match self {
            Chars::Bytes => true,
            Chars::Ucs4 => cfg!(target_endian = "big"),
            Chars::Ucs4Swapped => cfg!(target_endian = "little"),
        }
    }
}

/// Eight bytes as a number that orders like them. If they are not `BYTEWISE` they
/// consist of two little-endian characters.
#[inline(always)]
fn word<const BYTEWISE: bool>(bytes: [u8; 8]) -> u64 {
    if BYTEWISE {
        u64::from_be_bytes(bytes)
    } else {
        u64::from_le_bytes(bytes).rotate_left(32)
    }
}

/// The inverse of [`word`].
#[inline(always)]
fn from_word<const BYTEWISE: bool>(word: u64) -> [u8; 8] {
    if BYTEWISE {
        word.to_be_bytes()
    } else {
        word.rotate_left(32).to_le_bytes()
    }
}

#[inline(always)]
unsafe fn compare_impl<const BYTEWISE: bool>(a: *const u8, b: *const u8, size: usize) -> Ordering {
    // SAFETY: only offsets below `size` are read.
    unsafe {
        let words = |i: usize| {
            let at = |p: *const u8| word::<BYTEWISE>(p.add(i).cast::<[u8; 8]>().read());
            (at(a), at(b))
        };
        let mut i = 0;
        while i + 8 <= size {
            let (x, y) = words(i);
            if x != y {
                return x.cmp(&y);
            }
            i += 8;
        }
        if BYTEWISE && size >= 8 {
            // Read the rest along with bytes that are known to be equal.
            let (x, y) = words(size - 8);
            return x.cmp(&y);
        }
        if !BYTEWISE && i + 4 <= size {
            let at = |p: *const u8| u32::from_le_bytes(p.add(i).cast::<[u8; 4]>().read());
            return at(a).cmp(&at(b));
        }
        while BYTEWISE && i < size {
            let (x, y) = (*a.add(i), *b.add(i));
            if x != y {
                return x.cmp(&y);
            }
            i += 1;
        }
    }
    Ordering::Equal
}

/// Compares two strings of `size` bytes (`STRING_compare`, `UNICODE_compare`).
///
/// # Safety
/// `a` and `b` must be valid for reads of `size` bytes.
#[inline]
pub unsafe fn compare(a: *const u8, b: *const u8, size: usize, chars: Chars) -> Ordering {
    unsafe {
        if chars.bytewise() {
            compare_impl::<true>(a, b, size)
        } else {
            compare_impl::<false>(a, b, size)
        }
    }
}

/// Evaluates `$body` with `$cmp` as the comparison function for strings in the given
/// direction.
macro_rules! with_compare {
    ($chars:expr, $size:expr, $descending:expr, $cmp:ident => $body:expr) => {{
        let (size, descending) = ($size, $descending);
        macro_rules! run {
            ($bytewise:literal) => {{
                let $cmp = move |a: *const u8, b: *const u8| {
                    let (a, b) = if descending { (b, a) } else { (a, b) };
                    // SAFETY: only called with pointers to strings.
                    Ok::<_, Infallible>(unsafe { compare_impl::<$bytewise>(a, b, size) })
                };
                $body
            }};
        }
        if $chars.bytewise() {
            run!(true)
        } else {
            run!(false)
        }
    }};
}

/// Converts strings of a certain size to numbers that order like them, and back.
#[derive(Clone, Copy)]
struct Codec<R> {
    load: unsafe fn(*const u8) -> R,
    store: unsafe fn(*mut u8, R),
}

unsafe fn load<const N: usize, const BYTEWISE: bool>(p: *const u8) -> u64 {
    let mut bytes = [0; 8];
    bytes[..N].copy_from_slice(&unsafe { p.cast::<[u8; N]>().read() });
    word::<BYTEWISE>(bytes)
}

unsafe fn store<const N: usize, const BYTEWISE: bool>(p: *mut u8, x: u64) {
    unsafe { p.copy_from_nonoverlapping(from_word::<BYTEWISE>(x).as_ptr(), N) }
}

/// `REST` is how many bytes there are after the first eight.
unsafe fn load_wide<const REST: usize, const BYTEWISE: bool>(p: *const u8) -> Wide {
    unsafe {
        Wide {
            high: load::<8, BYTEWISE>(p),
            low: load::<REST, BYTEWISE>(p.add(8)),
        }
    }
}

unsafe fn store_wide<const REST: usize, const BYTEWISE: bool>(p: *mut u8, x: Wide) {
    unsafe {
        store::<8, BYTEWISE>(p, x.high);
        store::<REST, BYTEWISE>(p.add(8), x.low);
    }
}

/// The functions `$load` and `$store` for `$size` from 1 to 8.
macro_rules! codec {
    ($chars:expr, $size:expr, $load:ident, $store:ident) => {
        codec!(@ $chars, $size, $load, $store, 1 2 3 4 5 6 7 8)
    };
    (@ $chars:expr, $size:expr, $load:ident, $store:ident, $($n:literal)*) => {
        match ($size, $chars.bytewise()) {
            $(
                ($n, true) => Codec { load: $load::<$n, true>, store: $store::<$n, true> },
                ($n, false) => Codec { load: $load::<$n, false>, store: $store::<$n, false> },
            )*
            _ => unreachable!(),
        }
    };
}

/// Runs NumPy's algorithm.
unsafe fn comparison_sort<S: MergeSeq<Err = Infallible>>(
    seq: &mut S,
    num: usize,
    kind: SortKind,
) -> Result<(), NoMemory> {
    unsafe {
        match kind {
            SortKind::Quick => infallible(introsort(seq, num)),
            SortKind::Heap => infallible(heapsort(seq, 0, num)),
            SortKind::Stable => {
                return timsort(seq, num, MergePolicy::Classic).map_err(|e| match e {
                    SortError::NoMemory => NoMemory,
                    SortError::Compare(never) => match never {},
                });
            }
        }
    }
    Ok(())
}

/// Sorts `num` contiguous strings of `size` bytes (`string_quicksort_`,
/// `string_timsort_`).
///
/// # Safety
/// `base` must be valid for reads and writes of `num * size` bytes.
pub unsafe fn sort(
    base: *mut u8,
    num: usize,
    size: usize,
    chars: Chars,
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    if num < 2 || size == 0 {
        return Ok(());
    }
    with_compare!(chars, size, descending, cmp => {
        // SAFETY: guaranteed by the caller. The numbers have the size of the strings.
        unsafe {
            let mut seq = Items::new(base, size, cmp)?;
            if num > SMALL && !(kind == SortKind::Stable && has_few_runs(&mut seq, num, 8)) {
                let sorted = match size {
                    1..=8 => {
                        let codec = codec!(chars, size, load, store);
                        sort_numbers(base, num, size, codec, descending, |x| {
                            sort_private_integers(x);
                        })
                    }
                    9..=16 => {
                        let codec = codec!(chars, size - 8, load_wide, store_wide);
                        sort_numbers(base, num, size, codec, descending, |x| x.sort_unstable())
                    }
                    _ => false,
                };
                if sorted {
                    return Ok(());
                }
            }
            comparison_sort(&mut seq, num, kind)
        }
    })
}

/// Sorts strings as numbers. Returns false and does nothing if there is not enough
/// memory.
unsafe fn sort_numbers<R: Rank>(
    base: *mut u8,
    num: usize,
    size: usize,
    codec: Codec<R>,
    descending: bool,
    sort: impl Fn(&mut [R]),
) -> bool {
    let Ok(buffer) = Buffer::<R>::with_len(num) else {
        return false;
    };
    // SAFETY: the buffer has room for `num` numbers, which are initialised before the
    // slice is created.
    unsafe {
        for i in 0..num {
            *buffer.ptr().add(i) = (codec.load)(base.add(i * size));
        }
        let numbers = from_raw_parts_mut(buffer.ptr(), num);
        sort(numbers);
        if descending {
            numbers.reverse();
        }
        for (i, x) in numbers.iter().enumerate() {
            (codec.store)(base.add(i * size), *x);
        }
    }
    true
}

/// Rearranges the indices in `perm` so that they list the strings in sorted order
/// (`string_aquicksort_`, `string_atimsort_`).
///
/// The sort starts from the order that `perm` already describes, which should be
/// `0..num` to get NumPy's result. A stable sort leaves equal strings in that order, also
/// if `descending`.
///
/// # Safety
/// `perm` must be valid for reads and writes of `num` values, each of which must be the
/// index of a string of `size` bytes that is readable through `keys`.
pub unsafe fn argsort(
    keys: *const u8,
    perm: *mut isize,
    num: usize,
    size: usize,
    chars: Chars,
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    unsafe {
        argsort_strided(
            keys,
            size as isize,
            perm,
            num,
            size,
            chars,
            kind,
            descending,
        )
    }
}

/// [`argsort`] for strings that are `stride` bytes apart.
///
/// # Safety
/// As for [`argsort`], with string `i` at `keys + i * stride`.
pub unsafe fn argsort_strided(
    keys: *const u8,
    stride: isize,
    perm: *mut isize,
    num: usize,
    size: usize,
    chars: Chars,
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    if num < 2 || size == 0 {
        return Ok(());
    }
    with_compare!(chars, size, descending, cmp => {
        // SAFETY: as in `sort`.
        unsafe {
            let mut seq = ItemIndices::new(perm, keys, stride, cmp);
            if num > SMALL && !(kind == SortKind::Stable && has_few_runs(&mut seq, num, 16)) {
                let flip = if descending { u64::MAX } else { 0 };
                let sorted = match size {
                    1..=8 => {
                        let codec: Codec<u64> = codec!(chars, size, load, store);
                        let rank = |i: isize| (codec.load)(keys.offset(i * stride)) ^ flip;
                        argsort_numbers(perm, num, kind, rank)
                    }
                    9..=16 => {
                        let codec: Codec<Wide> = codec!(chars, size - 8, load_wide, store_wide);
                        let rank = |i: isize| {
                            let Wide { high, low } = (codec.load)(keys.offset(i * stride));
                            Wide { high: high ^ flip, low: low ^ flip }
                        };
                        argsort_numbers(perm, num, kind, rank)
                    }
                    _ => false,
                };
                if sorted {
                    return Ok(());
                }
            }
            comparison_sort(&mut seq, num, kind)
        }
    })
}

/// Sorts indices by numbers. Returns false and does nothing if there is not enough
/// memory.
unsafe fn argsort_numbers<R: Rank>(
    perm: *mut isize,
    num: usize,
    kind: SortKind,
    rank: impl Fn(isize) -> R,
) -> bool {
    unsafe {
        if kind == SortKind::Stable {
            return stable_argsort_ranks(perm, num, rank);
        }
        let Ok(ranks) = Buffer::<R>::with_len(num) else {
            return false;
        };
        for i in 0..num {
            *ranks.ptr().add(i) = rank(*perm.add(i));
        }
        unstable_argsort_ranks(ranks.ptr(), perm, num, kind);
    }
    true
}

/// Partitions `num` strings around any set of positions. NumPy has no partial sort for
/// strings and sorts them all instead, and so does this function.
///
/// # Safety
/// As for [`sort`].
pub unsafe fn partition(
    base: *mut u8,
    num: usize,
    size: usize,
    chars: Chars,
) -> Result<(), NoMemory> {
    unsafe { sort(base, num, size, chars, SortKind::Quick, false) }
}

/// The index version of [`partition`], a full quicksort as well.
///
/// # Safety
/// As for [`argsort`].
pub unsafe fn argpartition(
    keys: *const u8,
    perm: *mut isize,
    num: usize,
    size: usize,
    chars: Chars,
) -> Result<(), NoMemory> {
    unsafe { argsort(keys, perm, num, size, chars, SortKind::Quick, false) }
}

/// Finds where to insert each of `key_len` strings into the sorted array `arr`. Both
/// consist of strings of `size` bytes.
///
/// # Safety
/// `arr` and `key` must be valid for reads of `arr_len` and `key_len` strings, and `ret`
/// for writes of `key_len` values of type `isize`, all at the given strides in bytes.
/// `ret` must not overlap the inputs.
pub unsafe fn searchsorted(
    arr: *const u8,
    key: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    arr_str: isize,
    key_str: isize,
    ret_str: isize,
    size: usize,
    chars: Chars,
    side: Side,
) {
    let found = with_compare!(chars, size, false, cmp => unsafe {
        crate::generic::searchsorted(
            arr, key, ret, arr_len, key_len, arr_str, key_str, ret_str, side,
            |_, a, b| cmp(a, b),
        )
    });
    infallible(found);
}

/// Like [`searchsorted`] for an array that is sorted by the indices in `sort`.
///
/// # Safety
/// As for [`searchsorted`]. In addition `sort` must be valid for reads of `arr_len`
/// values of type `isize` at stride `sort_str`. The values are checked before they are
/// used.
pub unsafe fn argsearchsorted(
    arr: *const u8,
    key: *const u8,
    sort: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    arr_str: isize,
    key_str: isize,
    sort_str: isize,
    ret_str: isize,
    size: usize,
    chars: Chars,
    side: Side,
) -> Result<(), IndexOutOfRange> {
    let found = with_compare!(chars, size, false, cmp => unsafe {
        crate::generic::argsearchsorted(
            arr, key, sort, ret, arr_len, key_len, arr_str, key_str, sort_str, ret_str, side,
            |_, a, b| cmp(a, b),
        )
    });
    found.map_err(|e| match e {
        SearchError::IndexOutOfRange => IndexOutOfRange,
        SearchError::Compare(never) => match never {},
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generic;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            (self.0 >> 33) as usize % n
        }
    }

    const ALL: [Chars; 3] = [Chars::Bytes, Chars::Ucs4, Chars::Ucs4Swapped];
    const KINDS: [SortKind; 3] = [SortKind::Quick, SortKind::Heap, SortKind::Stable];
    const INDEX: isize = size_of::<isize>() as isize;

    /// The characters of a string, whose order defines the expected results.
    fn decode(bytes: &[u8], chars: Chars) -> Vec<u32> {
        match chars {
            Chars::Bytes => bytes.iter().map(|&x| x.into()).collect(),
            _ => bytes
                .chunks(4)
                .map(|x| {
                    let x = u32::from_ne_bytes(x.try_into().unwrap());
                    if chars == Chars::Ucs4 {
                        x
                    } else {
                        x.swap_bytes()
                    }
                })
                .collect(),
        }
    }

    /// Strings at a stride, starting at an odd address.
    struct Array {
        bytes: Vec<u8>,
        first: usize,
        size: usize,
        stride: isize,
        chars: Chars,
    }

    impl Array {
        fn random(r: &mut Random, num: usize, size: usize, stride: isize, chars: Chars) -> Array {
            let gap = stride.unsigned_abs();
            assert!(gap >= size);
            // Long equal prefixes, a tail that differs, and large bytes.
            let letters = [2, 3, 256][r.below(3)];
            let same = if size > 0 { r.below(size + 1) } else { 0 };
            let mut bytes = vec![0x5a; gap * num + 2];
            let first = (bytes.as_ptr().addr() + 1) % 2
                + if stride < 0 {
                    gap * num.saturating_sub(1)
                } else {
                    0
                };
            for i in 0..num {
                let at = first.wrapping_add_signed(stride * i as isize);
                for (j, x) in bytes[at..at + size].iter_mut().enumerate() {
                    let random = r.below(letters) as u8;
                    let random = if letters == 256 {
                        random
                    } else {
                        random.wrapping_sub(1)
                    };
                    *x = if j < same && r.below(8 * num) > 0 {
                        77
                    } else {
                        random
                    };
                }
            }
            Array {
                bytes,
                first,
                size,
                stride,
                chars,
            }
        }

        fn ptr(&self) -> *const u8 {
            self.bytes[self.first..].as_ptr()
        }

        fn get(&self, i: isize) -> &[u8] {
            &self.bytes[self.first.wrapping_add_signed(self.stride * i)..][..self.size]
        }

        fn order(&self, a: isize, b: isize, descending: bool) -> Ordering {
            let order = decode(self.get(a), self.chars).cmp(&decode(self.get(b), self.chars));
            if descending { order.reverse() } else { order }
        }

        /// The strings in the order given by `perm`.
        fn take(&self, perm: &[isize]) -> Vec<u8> {
            perm.iter()
                .flat_map(|&i| self.get(i).iter().copied())
                .collect()
        }
    }

    fn identity(n: usize) -> Vec<isize> {
        (0..n as isize).collect()
    }

    fn sizes(chars: Chars) -> impl Iterator<Item = usize> {
        let step = if chars == Chars::Bytes { 1 } else { 4 };
        (0..=36).step_by(step).chain([64, 100])
    }

    #[test]
    fn compares_like_the_characters() {
        let mut r = Random(1);
        for chars in ALL {
            for size in sizes(chars) {
                let v = Array::random(&mut r, 40, size, size as isize + 1, chars);
                for a in 0..40 {
                    for b in 0..40 {
                        // SAFETY: these are strings of that size.
                        let order =
                            unsafe { compare(v.get(a).as_ptr(), v.get(b).as_ptr(), size, chars) };
                        assert_eq!(order, v.order(a, b, false), "{chars:?} {size}");
                    }
                }
            }
        }
    }

    /// Strings differ in one place only, which can be anywhere.
    #[test]
    fn every_byte_counts() {
        for chars in ALL {
            for size in sizes(chars).skip(1) {
                let zeros = vec![0u8; size];
                for i in 0..size {
                    let mut other = zeros.clone();
                    other[i] = 0x80;
                    // SAFETY: both are strings of that size.
                    unsafe {
                        let (a, b) = (zeros.as_ptr(), other.as_ptr());
                        assert_eq!(compare(a, b, size, chars), Ordering::Less);
                        assert_eq!(compare(b, a, size, chars), Ordering::Greater);
                        assert_eq!(compare(b, b, size, chars), Ordering::Equal);
                    }
                }
            }
        }
    }

    #[test]
    fn sorts_like_the_standard_library() {
        let mut r = Random(2);
        for chars in ALL {
            for size in sizes(chars) {
                for num in [0, 1, 2, 3, 20, 25, 60, 300] {
                    let v = Array::random(&mut r, num, size, size as isize, chars);
                    for descending in [false, true] {
                        let mut perm = identity(num);
                        perm.sort_by(|&a, &b| v.order(a, b, descending));
                        let expected = v.take(&perm);
                        for kind in KINDS {
                            let mut a = v.bytes.clone();
                            let first = (a.as_ptr().addr() + 1) % 2;
                            a.copy_within(v.first..v.first + num * size, first);
                            // SAFETY: that is where the strings are.
                            unsafe {
                                let base = a.as_mut_ptr().add(first);
                                sort(base, num, size, chars, kind, descending).unwrap();
                            }
                            assert_eq!(a[first..][..num * size], expected);
                        }
                    }
                    let mut a = v.take(&identity(num));
                    let mut perm = identity(num);
                    perm.sort_by(|&a, &b| v.order(a, b, false));
                    // SAFETY: as above.
                    unsafe { partition(a.as_mut_ptr(), num, size, chars) }.unwrap();
                    assert_eq!(a, v.take(&perm));
                }
            }
        }
    }

    #[test]
    fn argsorts_like_the_generic_version() {
        let mut r = Random(3);
        for chars in ALL {
            for size in sizes(chars) {
                for num in [0, 1, 2, 20, 25, 60, 300] {
                    let gap = size as isize;
                    for stride in [gap, -gap, gap + 5, -2 * gap - 1] {
                        let v = Array::random(&mut r, num, size, stride, chars);
                        // Start with some other order than 0, 1, 2...
                        let mut start = identity(num);
                        for i in 1..num {
                            start.swap(i, r.below(i + 1));
                        }
                        for (descending, kind) in KINDS.iter().flat_map(|k| [(false, k), (true, k)])
                        {
                            let mut expected = start.clone();
                            let mut perm = start.clone();
                            // SAFETY: the strings are at `v.ptr()` and `v.stride`.
                            unsafe {
                                let cmp = |a, b| {
                                    let (a, b) = if descending { (b, a) } else { (a, b) };
                                    Ok::<_, Infallible>(compare(a, b, size, chars))
                                };
                                let p = expected.as_mut_ptr();
                                generic::argsort_strided(v.ptr(), stride, p, num, size, *kind, cmp)
                                    .unwrap();
                                let p = perm.as_mut_ptr();
                                let keys = v.ptr();
                                argsort_strided(
                                    keys, stride, p, num, size, chars, *kind, descending,
                                )
                                .unwrap();
                            }
                            assert_eq!(perm, expected, "{chars:?} {size} {num} {stride} {kind:?}");
                            if *kind == SortKind::Stable {
                                let mut expected = start.clone();
                                expected.sort_by(|&a, &b| v.order(a, b, descending));
                                assert_eq!(perm, expected);
                            }
                        }
                    }
                    let v = Array::random(&mut r, num, size, gap, chars);
                    let (mut a, mut b) = (identity(num), identity(num));
                    // SAFETY: as above.
                    unsafe {
                        let kind = SortKind::Quick;
                        argsort(v.ptr(), a.as_mut_ptr(), num, size, chars, kind, false).unwrap();
                        argpartition(v.ptr(), b.as_mut_ptr(), num, size, chars).unwrap();
                    }
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn searches() {
        let mut r = Random(4);
        for chars in ALL {
            for size in sizes(chars) {
                for num in [0usize, 1, 2, 60] {
                    let stride = size as isize + 3;
                    let v = Array::random(&mut r, num, size, stride, chars);
                    let keys = Array::random(&mut r, 50, size, -stride, chars);
                    let mut perm = identity(num);
                    perm.sort_by(|&a, &b| v.order(a, b, false));
                    let sorted = v.take(&perm);
                    for side in [Side::Left, Side::Right] {
                        let expected: Vec<isize> = (0..50)
                            .map(|k| {
                                let key = decode(keys.get(k), chars);
                                perm.partition_point(|&i| {
                                    let x = decode(v.get(i), chars);
                                    x < key || side == Side::Right && x == key
                                }) as isize
                            })
                            .collect();
                        let (n, gap) = (num as isize, size as isize);
                        let mut found = [-1isize; 50];
                        let ret = found.as_mut_ptr().cast::<u8>();
                        // SAFETY: the pointers, lengths and strides describe the arrays.
                        unsafe {
                            searchsorted(
                                sorted.as_ptr(),
                                keys.ptr(),
                                ret,
                                n,
                                50,
                                gap,
                                -stride,
                                INDEX,
                                size,
                                chars,
                                side,
                            );
                            assert_eq!(found, expected[..]);
                            found.fill(-1);
                            argsearchsorted(
                                v.ptr(),
                                keys.ptr(),
                                perm.as_ptr().cast(),
                                ret,
                                n,
                                50,
                                stride,
                                -stride,
                                INDEX,
                                INDEX,
                                size,
                                chars,
                                side,
                            )
                            .unwrap();
                            assert_eq!(found, expected[..]);
                            for bad in [-1, n] {
                                let sorter = vec![bad; num];
                                let error = argsearchsorted(
                                    v.ptr(),
                                    keys.ptr(),
                                    sorter.as_ptr().cast(),
                                    ret,
                                    n,
                                    50,
                                    stride,
                                    -stride,
                                    INDEX,
                                    INDEX,
                                    size,
                                    chars,
                                    side,
                                );
                                let expected = if num > 0 {
                                    Err(IndexOutOfRange)
                                } else {
                                    Ok(())
                                };
                                assert_eq!(error, expected);
                            }
                        }
                    }
                }
            }
        }
    }
}
