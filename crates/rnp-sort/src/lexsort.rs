//! Indirect sorting by several keys.
//!
//! Ported from `PyArray_LexSort` in `multiarray/item_selection.c`.
//!
//! The last key is the most significant one. NumPy starts with the permutation
//! `0..n` and sorts it by one key after the other, from the first to the last. As
//! every sort is stable, it preserves the order by the earlier keys among equal
//! elements. The functions of this module perform one such step each, so that every
//! key can have a type of its own:
//!
//! ```
//! use rnp_sort::lexsort;
//!
//! let first_names = [3u8, 1, 2, 1];
//! let last_names = [0.5f64, 0.1, 0.5, 0.5];
//! let mut perm = [0; 4];
//! lexsort::start(&mut perm);
//! lexsort::by_key(&first_names, &mut perm)?;
//! lexsort::by_key(&last_names, &mut perm)?;
//! assert_eq!(perm, [1, 3, 2, 0]);
//! # Ok::<(), rnp_sort::NoMemory>(())
//! ```

use crate::error::{NoMemory, SortError, SortKind};
use crate::generic;
use crate::key::SortKey;
use crate::seq::Buffer;
use crate::sort::stable_argsort;
use crate::strings::{self, Chars};
use core::cmp::Ordering;
use core::slice::from_raw_parts_mut;

/// How a key is stored in memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ByteOrder {
    /// The byte order of the machine.
    #[default]
    Native,
    /// The opposite byte order, in which each half of a complex number and each
    /// character of a UCS4 string is reversed.
    Swapped,
    /// The opposite byte order as NumPy 2.5 misunderstands it here.
    ///
    /// `np.lexsort` reverses whole elements. That is the same as
    /// [`Swapped`](Self::Swapped) for all types but complex numbers and UCS4
    /// strings: these are sorted by their imaginary part first and by their last
    /// character first.
    SwappedAsInNumPy,
}

/// Fills `perm` with `0..perm.len()`.
pub fn start(perm: &mut [isize]) {
    for (i, p) in perm.iter_mut().enumerate() {
        *p = i as isize;
    }
}

/// Stable sort of the permutation `perm` by the elements of `key` it refers to, with
/// NaN and NaT last.
///
/// # Panics
/// If an element of `perm` is not a valid index into `key`.
pub fn by_key<T: SortKey>(key: &[T], perm: &mut [isize]) -> Result<(), NoMemory> {
    let valid = perm.iter().all(|&i| (i as usize) < key.len());
    assert!(
        valid,
        "the permutation refers to elements that do not exist"
    );
    // SAFETY: just checked.
    unsafe { stable_argsort::<T, false>(key.as_ptr(), perm) }
}

/// [`by_key`] for elements that are `stride` bytes apart and may be byte-swapped or
/// not aligned.
///
/// # Safety
/// `key` must be valid for reads of `perm.len()` elements at that stride, and `perm`
/// must consist of indices below its length. The elements must be valid values of type
/// `T`, which matters for `bool`: use `u8` if there can be bytes other than 0 and 1.
pub unsafe fn by_strided_key<T: SortKey>(
    key: *const u8,
    stride: isize,
    order: ByteOrder,
    perm: &mut [isize],
) -> Result<(), NoMemory> {
    let n = perm.len();
    let contiguous = stride == size_of::<T>() as isize && key.cast::<T>().is_aligned();
    // SAFETY: guaranteed by the caller.
    unsafe {
        if contiguous && order == ByteOrder::Native {
            return stable_argsort::<T, false>(key.cast(), perm);
        }
        let buffer = Buffer::<T>::with_len(n)?;
        for i in 0..n {
            let x = key.offset(i as isize * stride).cast::<T>().read_unaligned();
            *buffer.ptr().add(i) = match order {
                ByteOrder::Native => x,
                ByteOrder::Swapped => x.swap_bytes(),
                ByteOrder::SwappedAsInNumPy => x.reverse_bytes(),
            };
        }
        stable_argsort::<T, false>(buffer.ptr(), perm)
    }
}

/// Stable sort of the permutation `perm` by strings of `size` bytes.
///
/// # Safety
/// `key` must be valid for reads of `perm.len()` strings that are `stride` bytes
/// apart, and `perm` must consist of indices below its length.
pub unsafe fn by_string(
    key: *const u8,
    stride: isize,
    size: usize,
    unicode: bool,
    order: ByteOrder,
    perm: &mut [isize],
) -> Result<(), NoMemory> {
    let chars = match (unicode, order) {
        (false, _) => Chars::Bytes,
        (true, ByteOrder::Swapped) => Chars::Ucs4Swapped,
        (true, _) => Chars::Ucs4,
    };
    let (p, n) = (perm.as_mut_ptr(), perm.len());
    // SAFETY: guaranteed by the caller.
    unsafe {
        if unicode && order == ByteOrder::SwappedAsInNumPy {
            let bytes = n.checked_mul(size).ok_or(NoMemory)?;
            let buffer = Buffer::<u8>::with_len(bytes)?;
            for i in 0..n {
                let x = buffer.ptr().add(i * size);
                x.copy_from_nonoverlapping(key.offset(i as isize * stride), size);
                from_raw_parts_mut(x, size).reverse();
            }
            return strings::argsort(buffer.ptr(), p, n, size, chars, SortKind::Stable, false);
        }
        strings::argsort_strided(key, stride, p, n, size, chars, SortKind::Stable, false)
    }
}

/// Stable sort of the permutation `perm` by elements with a comparison function, see
/// [`generic`].
///
/// # Safety
/// The elements at `key + i * stride` for all `i` below `perm.len()` must be valid
/// arguments for `cmp`, and `perm` must consist of such `i`.
pub unsafe fn by_compare<E, F>(
    key: *const u8,
    stride: isize,
    size: usize,
    perm: &mut [isize],
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    let (p, n) = (perm.as_mut_ptr(), perm.len());
    // SAFETY: guaranteed by the caller.
    unsafe { generic::argsort_strided(key, stride, p, n, size, SortKind::Stable, cmp) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::Datetime64;
    use rnp_math::{c64, c128, f16};

    /// Writes elements to memory at a stride, starting at an odd address.
    struct Memory {
        bytes: Vec<u8>,
        stride: isize,
        first: usize,
    }

    impl Memory {
        fn new<const N: usize>(elements: &[[u8; N]], stride: isize) -> Memory {
            let gap = stride.unsigned_abs();
            assert!(gap >= N);
            let n = elements.len();
            let mut bytes = vec![0xa5; gap * n + 2];
            let odd = (bytes.as_ptr().addr() + 1) % 2;
            let first = odd
                + if stride < 0 {
                    gap * n.saturating_sub(1)
                } else {
                    0
                };
            for (i, x) in elements.iter().enumerate() {
                let at = first.wrapping_add_signed(stride * i as isize);
                bytes[at..at + N].copy_from_slice(x);
            }
            Memory {
                bytes,
                stride,
                first,
            }
        }

        fn ptr(&self) -> *const u8 {
            self.bytes[self.first..].as_ptr()
        }
    }

    fn identity(n: usize) -> Vec<isize> {
        let mut perm = vec![-1; n];
        start(&mut perm);
        perm
    }

    /// The permutation that a stable sort of the standard library produces.
    fn expected<K>(keys: &[K], less: impl Fn(&K, &K) -> bool) -> Vec<isize> {
        let mut perm = identity(keys.len());
        perm.sort_by(|&a, &b| {
            let (a, b) = (&keys[a as usize], &keys[b as usize]);
            less(b, a).cmp(&less(a, b))
        });
        perm
    }

    macro_rules! check_orders {
        ($($t:ty: $size:literal, $values:expr;)*) => {$({
            let values: Vec<$t> = $values;
            let plain = expected(&values, |a, b| a.less(b));
            let mut perm = identity(values.len());
            by_key(&values, &mut perm).unwrap();
            assert_eq!(perm, plain);
            for stride in [$size, -$size, $size + 1, -3 * $size, 40] {
                for order in [ByteOrder::Native, ByteOrder::Swapped, ByteOrder::SwappedAsInNumPy] {
                    let elements: Vec<[u8; $size]> = values
                        .iter()
                        .map(|x| {
                            let x = match order {
                                ByteOrder::Native => *x,
                                ByteOrder::Swapped => x.swap_bytes(),
                                ByteOrder::SwappedAsInNumPy => x.reverse_bytes(),
                            };
                            // SAFETY: these types have no padding.
                            unsafe { core::ptr::from_ref(&x).cast::<[u8; $size]>().read() }
                        })
                        .collect();
                    let memory = Memory::new(&elements, stride);
                    let mut perm = identity(values.len());
                    // SAFETY: that is where the elements are.
                    unsafe {
                        by_strided_key::<$t>(memory.ptr(), memory.stride, order, &mut perm)
                    }
                    .unwrap();
                    assert_eq!(perm, plain, "{} {stride} {order:?}", stringify!($t));
                }
            }
        })*};
    }

    #[test]
    fn strided_and_swapped_keys() {
        let numbers = |n: i64| (0..n).map(|i| (i * 7919) % 101 - 50);
        let part = |i: i64| {
            if i % 17 == 0 {
                f64::NAN
            } else {
                (i % 5) as f64 - 2.0
            }
        };
        check_orders! {
            i8: 1, numbers(90).map(|x| x as i8).collect();
            u16: 2, numbers(90).map(|x| x as u16).collect();
            f16: 2, numbers(90).map(|x| f16::from_f64(part(x))).collect();
            i32: 4, numbers(300).map(|x| (x * 1000) as i32).collect();
            f32: 4, numbers(300).map(|x| part(x) as f32).collect();
            u64: 8, numbers(90).map(|x| x as u64).collect();
            f64: 8, numbers(300).map(part).collect();
            Datetime64: 8, numbers(300)
                .map(|x| if x % 9 == 0 { Datetime64::NAT } else { Datetime64(x << 30) })
                .collect();
            c64: 8, numbers(300).map(|x| c64::new(part(x) as f32, part(x / 5) as f32)).collect();
            c128: 16, numbers(300).map(|x| c128::new(part(x), part(x / 5))).collect();
        }
    }

    #[test]
    fn numpy_sorts_swapped_complex_numbers_by_their_imaginary_part() {
        let z = [
            c128::new(1.0, 2.0),
            c128::new(2.0, 1.0),
            c128::new(1.0, 1.0),
        ];
        let swapped = z.map(SortKey::swap_bytes);
        let order_by = |order| {
            let mut perm = identity(3);
            // SAFETY: the array has three elements.
            unsafe { by_strided_key::<c128>(swapped.as_ptr().cast(), 16, order, &mut perm) }
                .unwrap();
            perm
        };
        assert_eq!(order_by(ByteOrder::Swapped), [2, 0, 1]);
        // np.lexsort((np.array([1+2j, 2+1j, 1+1j], '>c16'),))
        assert_eq!(order_by(ByteOrder::SwappedAsInNumPy), [2, 1, 0]);
    }

    #[test]
    fn strings_in_all_byte_orders() {
        let text = |swapped: bool| -> Vec<[u8; 8]> {
            ["ab", "ba", "aa"]
                .iter()
                .map(|s| {
                    let mut item = [0; 8];
                    for (to, c) in item.chunks_mut(4).zip(s.chars()) {
                        let c = c as u32;
                        let c = if swapped { c.swap_bytes() } else { c };
                        to.copy_from_slice(&c.to_ne_bytes());
                    }
                    item
                })
                .collect()
        };
        let order_by = |memory: &Memory, size, unicode, order| {
            let mut perm = identity(3);
            // SAFETY: the memory consists of three strings of eight bytes.
            unsafe { by_string(memory.ptr(), memory.stride, size, unicode, order, &mut perm) }
                .unwrap();
            perm
        };
        for stride in [8, -8, 11] {
            let native = Memory::new(&text(false), stride);
            assert_eq!(order_by(&native, 8, true, ByteOrder::Native), [2, 0, 1]);
            let swapped = Memory::new(&text(true), stride);
            assert_eq!(order_by(&swapped, 8, true, ByteOrder::Swapped), [2, 0, 1]);
            // np.lexsort((np.array(['ab', 'ba', 'aa'], '>U2'),))
            assert_eq!(
                order_by(&swapped, 8, true, ByteOrder::SwappedAsInNumPy),
                [2, 1, 0]
            );

            // The byte order means nothing for bytes, nor for empty strings.
            let bytes = Memory::new(&[*b"bx", *b"ay", *b"ax"], stride);
            for order in [
                ByteOrder::Native,
                ByteOrder::Swapped,
                ByteOrder::SwappedAsInNumPy,
            ] {
                assert_eq!(order_by(&bytes, 2, false, order), [2, 1, 0]);
                assert_eq!(order_by(&bytes, 0, true, order), [0, 1, 2]);
            }
        }
    }

    #[test]
    fn several_keys() {
        // The last key is the most significant, and earlier ones break ties.
        let n = 2000usize;
        let a: Vec<i8> = (0..n).map(|i| (i * i % 7) as i8).collect();
        let b: Vec<f64> = (0..n).map(|i| (i * 31 % 11) as f64).collect();
        let c: Vec<[u8; 3]> = (0..n).map(|i| [b'a' + (i / 9 % 3) as u8, 0, 0]).collect();
        let mut perm = identity(n);
        by_key(&a, &mut perm).unwrap();
        by_key(&b, &mut perm).unwrap();
        // SAFETY: there are as many keys as indices.
        unsafe {
            let order = ByteOrder::Native;
            by_string(c.as_ptr().cast(), 3, 3, false, order, &mut perm).unwrap();
        }
        let mut expected = identity(n);
        let key = |i: isize| (c[i as usize], b[i as usize] as i64, a[i as usize], i);
        expected.sort_by_key(|&i| key(i));
        assert_eq!(perm, expected);
    }

    #[test]
    fn comparison_functions() {
        let v = [5i32, 3, 5, 1, 3];
        let mut perm = identity(5);
        let cmp = |a: *const u8, b: *const u8| {
            // SAFETY: called with pointers to elements of `v`.
            let (a, b) = unsafe { (a.cast::<i32>().read(), b.cast::<i32>().read()) };
            if a == 1 || b == 1 {
                Err("one")
            } else {
                Ok(a.cmp(&b))
            }
        };
        // SAFETY: `v` has as many elements as `perm`.
        unsafe {
            by_compare(v.as_ptr().cast(), 4, 4, &mut perm[..3], cmp).unwrap();
            assert_eq!(perm, [1, 0, 2, 3, 4]);
            start(&mut perm);
            let error = by_compare(v.as_ptr().cast(), 4, 4, &mut perm, cmp);
            assert_eq!(error, Err(SortError::Compare("one")));
        }
        perm.sort();
        assert_eq!(perm, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn short_arrays() {
        let mut none: [isize; 0] = [];
        start(&mut none);
        by_key::<f64>(&[], &mut none).unwrap();
        let mut one = [7];
        start(&mut one);
        by_key(&[f64::NAN], &mut one).unwrap();
        assert_eq!(one, [0]);
        // SAFETY: nothing is read.
        unsafe {
            let null = core::ptr::null();
            by_strided_key::<c64>(null, 8, ByteOrder::Swapped, &mut none).unwrap();
            by_string(null, 8, 8, true, ByteOrder::SwappedAsInNumPy, &mut none).unwrap();
        }
    }

    #[test]
    #[should_panic(expected = "elements that do not exist")]
    fn indices_must_be_valid() {
        let _ = by_key(&[1, 2, 3], &mut [0, 1, -1]);
    }
}
