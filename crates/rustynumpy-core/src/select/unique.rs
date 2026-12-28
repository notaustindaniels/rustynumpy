//! The distinct elements of an array, found by hashing.
//!
//! Ported from `multiarray/unique.cpp` and `multiarray/fnv.c`. NumPy collects the
//! elements in a `std::unordered_set` and returns them in its iteration order.
//! [`HashSet`] therefore arranges them like the one in GNU's libstdc++
//! (`bits/hashtable.h`), including the numbers of buckets it goes through.

use super::lanes::no_memory;
use crate::alloc::Allocated;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::flags::Order;
use crate::math::{c64, c128};
use crate::raw::{RawArray, StridedLoop};
use crate::vstring::{self, VString};

/// Sets start with the smallest of these that is not less than the number of
/// elements in the array, or [`MAX_INITIAL`] if there are more.
const INITIAL_BUCKETS: [u16; 61] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    103, 109, 113, 127, 137, 139, 149, 157, 167, 179, 193, 199, 211, 227, 241, 257, 277, 293, 313,
    337, 359, 383, 409, 439, 467, 503, 541, 577, 619, 661, 709, 761, 823, 887, 953, 1031,
];
const MAX_INITIAL: usize = 1024;

/// When there are as many distinct elements as buckets, the set grows to the next of
/// these.
const MORE_BUCKETS: [u64; 43] = [
    2_179,
    4_703,
    9_497,
    19_183,
    38_873,
    78_779,
    159_871,
    324_503,
    658_753,
    1_337_629,
    2_716_249,
    5_515_729,
    11_200_489,
    22_744_717,
    46_187_573,
    93_793_069,
    190_465_427,
    386_778_277,
    785_430_967,
    1_594_975_441,
    3_238_918_481,
    8_589_934_583,
    25_769_803_693,
    68_719_476_731,
    206_158_430_123,
    412_316_860_387,
    1_099_511_627_689,
    2_199_023_255_531,
    4_398_046_511_093,
    13_194_139_533_241,
    26_388_279_066_581,
    52_776_558_133_177,
    105_553_116_266_399,
    211_106_232_532_861,
    562_949_953_421_231,
    1_125_899_906_842_597,
    4_503_599_627_370_449,
    18_014_398_509_481_951,
    36_028_797_018_963_913,
    72_057_594_037_927_931,
    288_230_376_151_711_717,
    1_152_921_504_606_846_883,
    2_305_843_009_213_693_951,
];

/// Stands for a missing node.
const NONE: usize = usize::MAX;

struct Node<T> {
    value: T,
    hash: u64,
    /// The next node in the order of iteration.
    next: usize,
}

struct HashSet<T> {
    /// The nodes in the order of insertion, after one that is not an element and marks
    /// the beginning of the list.
    nodes: Vec<Node<T>>,
    /// For each bucket the node in front of its first one. The nodes of a bucket follow
    /// each other in the list.
    buckets: Vec<usize>,
    /// How often the set has grown.
    grown: usize,
}

fn empty_buckets(count: usize) -> Result<Vec<usize>> {
    let mut buckets = Vec::new();
    buckets.try_reserve_exact(count).map_err(|_| no_memory())?;
    buckets.resize(count, NONE);
    Ok(buckets)
}

impl<T: Copy + Default> HashSet<T> {
    /// A set for the elements of an array with `size` elements.
    fn new(size: usize) -> Result<HashSet<T>> {
        let size = size.min(MAX_INITIAL);
        let i = INITIAL_BUCKETS.partition_point(|&count| usize::from(count) < size);
        let buckets = empty_buckets(INITIAL_BUCKETS[i].into())?;
        let mut nodes = Vec::new();
        nodes.try_reserve(size + 1).map_err(|_| no_memory())?;
        nodes.push(Node {
            value: T::default(),
            hash: 0,
            next: NONE,
        });
        Ok(HashSet {
            nodes,
            buckets,
            grown: 0,
        })
    }

    fn len(&self) -> usize {
        self.nodes.len() - 1
    }

    #[inline]
    fn bucket(&self, hash: u64) -> usize {
        (hash % self.buckets.len() as u64) as usize
    }

    /// Adds a value unless the set has one that is equal.
    #[inline]
    fn insert(&mut self, value: T, hash: u64, equal: impl Fn(&T, &T) -> bool) -> Result<()> {
        let bucket = self.bucket(hash);
        let before = self.buckets[bucket];
        if before != NONE {
            let mut node = &self.nodes[self.nodes[before].next];
            loop {
                if node.hash == hash && equal(&node.value, &value) {
                    return Ok(());
                }
                if node.next == NONE {
                    break;
                }
                node = &self.nodes[node.next];
                if self.bucket(node.hash) != bucket {
                    break;
                }
            }
        }
        self.insert_new(value, hash, bucket)
    }

    fn insert_new(&mut self, value: T, hash: u64, mut bucket: usize) -> Result<()> {
        if self.len() == self.buckets.len() {
            self.grow()?;
            bucket = self.bucket(hash);
        }
        self.nodes.try_reserve(1).map_err(|_| no_memory())?;
        let new = self.nodes.len();
        let before = self.buckets[bucket];
        // The first node of a bucket goes to the beginning of the list, others to the
        // beginning of the bucket.
        let is_first = before == NONE;
        let before = if is_first { 0 } else { before };
        let next = std::mem::replace(&mut self.nodes[before].next, new);
        if is_first {
            if next != NONE {
                let moved = self.bucket(self.nodes[next].hash);
                self.buckets[moved] = new;
            }
            self.buckets[bucket] = 0;
        }
        self.nodes.push(Node { value, hash, next });
        Ok(())
    }

    /// Distributes the nodes over more buckets.
    #[cold]
    fn grow(&mut self) -> Result<()> {
        let count = MORE_BUCKETS.get(self.grown).ok_or_else(no_memory)?;
        self.buckets = empty_buckets(usize::try_from(*count).map_err(|_| no_memory())?)?;
        self.grown += 1;
        let mut node = std::mem::replace(&mut self.nodes[0].next, NONE);
        let mut first_bucket = 0;
        while node != NONE {
            let bucket = self.bucket(self.nodes[node].hash);
            let before = self.buckets[bucket];
            let is_first = before == NONE;
            let before = if is_first { 0 } else { before };
            let next = std::mem::replace(&mut self.nodes[before].next, node);
            if is_first {
                if next != NONE {
                    self.buckets[first_bucket] = node;
                }
                self.buckets[bucket] = 0;
                first_bucket = bucket;
            }
            node = std::mem::replace(&mut self.nodes[node].next, next);
        }
        Ok(())
    }

    fn iter(&self) -> impl Iterator<Item = &T> {
        std::iter::successors(self.nodes.get(self.nodes[0].next), |node| {
            self.nodes.get(node.next)
        })
        .map(|node| &node.value)
    }
}

/// The 64-bit FNV-1a hash.
#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

trait Number: Copy + Default {
    fn hash(self, equal_nan: bool) -> u64;
    fn equal(self, other: Self, equal_nan: bool) -> bool;
}

macro_rules! integers {
    ($($t:ty)*) => {$(
        impl Number for $t {
            #[inline]
            fn hash(self, _: bool) -> u64 {
                fnv1a(&self.to_ne_bytes())
            }
            #[inline]
            fn equal(self, other: $t, _: bool) -> bool {
                self == other
            }
        }
    )*};
}

integers!(u8 u16 u32 u64);

macro_rules! complex {
    ($($t:ident: $size:literal)*) => {$(
        impl Number for $t {
            #[inline]
            fn hash(self, equal_nan: bool) -> u64 {
                if equal_nan && (self.re.is_nan() || self.im.is_nan()) {
                    return 0;
                }
                // Zeros of both signs are equal.
                let positive = |x| if x == 0.0 { 0.0 } else { x };
                let mut bytes = [0; $size];
                let (re, im) = bytes.split_at_mut($size / 2);
                re.copy_from_slice(&positive(self.re).to_ne_bytes());
                im.copy_from_slice(&positive(self.im).to_ne_bytes());
                fnv1a(&bytes)
            }
            #[inline]
            fn equal(self, other: $t, equal_nan: bool) -> bool {
                let is_nan = |z: $t| z.re.is_nan() || z.im.is_nan();
                match (is_nan(self), is_nan(other)) {
                    (false, false) => self.re == other.re && self.im == other.im,
                    (a, b) => a && b && equal_nan,
                }
            }
        }
    )*};
}

complex!(c64: 8 c128: 16);

rnp_math::extended_only! {
    use rnp_math::{CLongDouble, Float, LongDouble};

    // Match hash_complex_clongdouble in unique.cpp so the set visits
    // its buckets in the same order, even on x87 with six padding bytes.
    fn component_bytes(x: LongDouble) -> [u8; 16] {
        let x = if x == LongDouble::ZERO { LongDouble::ZERO } else { x };
        #[cfg(target_arch = "aarch64")]
        {
            x.to_ne_bytes()
        }
        #[cfg(target_arch = "x86_64")]
        {
            // Four u32 fields: high and low mantissa (including the
            // explicit integer bit), biased exponent, sign.
            let mut bytes = x.to_ne_bytes();
            bytes[..8].rotate_left(4);
            let high = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            bytes[8..12].copy_from_slice(&(high & 0x7fff).to_le_bytes());
            bytes[12..].copy_from_slice(&(high >> 15).to_le_bytes());
            bytes
        }
    }

    impl Number for CLongDouble {
        fn hash(self, equal_nan: bool) -> u64 {
            if equal_nan && (self.re.is_nan() || self.im.is_nan()) {
                return 0;
            }
            let mut bytes = [0; 32];
            bytes[..16].copy_from_slice(&component_bytes(self.re));
            bytes[16..].copy_from_slice(&component_bytes(self.im));
            fnv1a(&bytes)
        }
        fn equal(self, other: Self, equal_nan: bool) -> bool {
            let nan = |z: Self| z.re.is_nan() || z.im.is_nan();
            self == other || equal_nan && nan(self) && nan(other)
        }
    }
}

/// Calls `insert` with all elements in C order until it fails.
///
/// # Safety
/// The array must be readable.
unsafe fn collect<T>(
    array: &RawArray,
    mut insert: impl FnMut(&mut HashSet<T>, *const u8) -> Result<()>,
) -> Result<HashSet<T>>
where
    T: Copy + Default,
{
    let mut set = HashSet::new(array.size())?;
    let items = StridedLoop::new_c_order(&array.shape, [(array.data, &array.strides)]);
    items.for_each(|[mut item], [stride], n| {
        for _ in 0..n {
            insert(&mut set, item)?;
            item = item.wrapping_offset(stride);
        }
        Ok(())
    })?;
    Ok(set)
}

/// A new array of the values. `store` writes one of them to uninitialised memory, which
/// is zeroed if elements hold references.
fn to_array<T>(
    array: &RawArray,
    set: &HashSet<T>,
    mut store: impl FnMut(*mut u8, &T) -> Result<()>,
) -> Result<Allocated>
where
    T: Copy + Default,
{
    let out = Allocated::uninit(&[set.len() as isize], array.dtype.clone(), Order::C)?;
    for (i, value) in set.iter().enumerate() {
        store(out.data.wrapping_add(i * out.itemsize()), value)?;
    }
    Ok(out)
}

/// # Safety
/// The array must be readable, with elements that are as large as `T`.
unsafe fn unique_numbers<T: Number>(array: &RawArray, equal_nan: bool) -> Result<Allocated> {
    // SAFETY: guaranteed by the caller.
    let set = unsafe {
        collect(array, |set, item| {
            let value = item.cast::<T>().read_unaligned();
            set.insert(value, value.hash(equal_nan), |a, b| a.equal(*b, equal_nan))
        })
    }?;
    to_array(array, &set, |out, value| {
        // SAFETY: the result has room for all values.
        unsafe { out.cast::<T>().write_unaligned(*value) };
        Ok(())
    })
}

/// # Safety
/// The array must be readable.
unsafe fn unique_bytes(array: &RawArray) -> Result<Allocated> {
    let size = array.itemsize();
    // SAFETY: guaranteed by the caller. The slices are not used after returning.
    let set = unsafe {
        collect(array, |set, item| {
            let bytes: &[u8] = std::slice::from_raw_parts(item, size);
            set.insert(bytes, fnv1a(bytes), |a, b| a == b)
        })
    }?;
    to_array(array, &set, |out, bytes| {
        // SAFETY: the result has room for all values.
        unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), size) };
        Ok(())
    })
}

/// # Safety
/// The array must be readable and have elements of variable length.
unsafe fn unique_strings(array: &RawArray, equal_nan: bool) -> Result<Allocated> {
    let mut address = 0;
    // SAFETY: guaranteed by the caller. The slices are not used after returning.
    let set = unsafe {
        collect(array, |set, item| {
            address += size_of::<&[u8]>() as u64;
            let text = vstring::text(item);
            let hash = match text {
                Some(text) => fnv1a(text),
                None if equal_nan => 0,
                // NumPy uses the address in a temporary array here.
                None => address,
            };
            set.insert(text, hash, |a, b| match (a, b) {
                (None, None) => equal_nan,
                (a, b) => a == b,
            })
        })
    }?;
    to_array(array, &set, |out, text| {
        let string = match text {
            // SAFETY: the text of an element.
            Some(text) => unsafe { VString::from_utf8_unchecked(text)? },
            None => VString::MISSING,
        };
        // SAFETY: the result has room for all values and starts out zeroed.
        unsafe { vstring::store(out, string) };
        Ok(())
    })
}

/// The distinct elements of an array in the order in which NumPy finds them
/// (`_unique_hash`), or `None` if it does not support the dtype.
///
/// It supports integers, complex numbers, `datetime64` and strings. The result has one
/// dimension and the dtype of the array. Elements in the other byte order are compared
/// as if they were native ones. With `equal_nan` one complex number of those with NaN
/// remains, and one missing string; otherwise all of them do. The position of missing
/// strings is not specified in the latter case.
///
/// # Safety
/// The array must be readable.
pub unsafe fn unique_hash(array: &RawArray, equal_nan: bool) -> Result<Option<Allocated>> {
    let num = array.dtype.num();
    // SAFETY: guaranteed by the caller; the types have the size of the elements.
    let result = unsafe {
        match num {
            _ if num.is_integer() || num == TypeNum::Datetime => match array.itemsize() {
                1 => unique_numbers::<u8>(array, equal_nan),
                2 => unique_numbers::<u16>(array, equal_nan),
                4 => unique_numbers::<u32>(array, equal_nan),
                _ => unique_numbers::<u64>(array, equal_nan),
            },
            TypeNum::CFloat => unique_numbers::<c64>(array, equal_nan),
            TypeNum::CDouble => unique_numbers::<c128>(array, equal_nan),
            TypeNum::CLongDouble => unique_numbers::<rnp_math::CLongDouble>(array, equal_nan),
            TypeNum::String | TypeNum::Unicode => unique_bytes(array),
            TypeNum::VString => unique_strings(array, equal_nan),
            _ => return Ok(None),
        }
    };
    result.map(Some)
}
