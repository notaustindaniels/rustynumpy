//! Distinct elements of an array by hashing (`_core/src/multiarray/unique.cpp`).
//!
//! NumPy returns them in the order in which `std::unordered_set` of libstdc++ happens to keep
//! them, which everybody can see with `sorted=False`. That order follows from the hash
//! (FNV-1a), the numbers of buckets and the places where nodes are linked in, all of which
//! are the same here.

use rustynumpy_core::args::{Dims, Order};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::strings::vstring;
use rustynumpy_core::{Element, NdArray, Result, c64, c128};

/// Numbers of buckets of libstdc++ for small tables, those a table can start with.
const FIRST_BUCKETS: [usize; 61] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    103, 109, 113, 127, 137, 139, 149, 157, 167, 179, 193, 199, 211, 227, 241, 257, 277, 293, 313,
    337, 359, 383, 409, 439, 467, 503, 541, 577, 619, 661, 709, 761, 823, 887, 953, 1031,
];
/// The sizes that follow 1031, each at least twice the one before.
const NEXT_BUCKETS: [usize; 30] = [
    2179,
    4703,
    9497,
    19183,
    38873,
    78779,
    159871,
    324503,
    658753,
    1337629,
    2716249,
    5515729,
    11200489,
    22744717,
    46187573,
    93793069,
    190465427,
    386778277,
    785430967,
    1594975441,
    3238918481,
    8589934583,
    25769803693,
    68719476731,
    206158430123,
    412316860387,
    1099511627689,
    2199023255531,
    4398046511093,
    13194139533241,
];
/// `HASH_TABLE_INITIAL_BUCKETS`
const INITIAL_BUCKETS: usize = 1024;

fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// A distinct element. All nodes form one list, in which those of a bucket are neighbours.
struct Node {
    next: usize,
    bucket: usize,
    hash: u64,
    /// Position of the element in the array.
    position: usize,
}

/// `std::unordered_set` with nodes in a vector. Node 0 is `_M_before_begin`, whose number
/// also ends the list.
struct HashSet {
    nodes: Vec<Node>,
    /// The node *before* the first one of each bucket.
    buckets: Vec<usize>,
}

/// An empty bucket.
const EMPTY: usize = usize::MAX;

impl HashSet {
    fn new(elements: usize) -> HashSet {
        let wanted = elements.min(INITIAL_BUCKETS);
        // Tables for 14 elements and more start at 17.
        let count = FIRST_BUCKETS.iter().copied().find(|&n| n >= wanted).unwrap_or(1031);
        let head = Node { next: 0, bucket: 0, hash: 0, position: 0 };
        HashSet { nodes: vec![head], buckets: vec![EMPTY; count] }
    }

    /// Add the element at `position` unless there is an equal one: `equal` compares it with
    /// the element at another position.
    #[inline]
    fn insert(&mut self, hash: u64, position: usize, equal: impl Fn(usize) -> bool) {
        let bucket = (hash % self.buckets.len() as u64) as usize;
        let before = self.buckets[bucket];
        if before != EMPTY {
            let mut node = &self.nodes[self.nodes[before].next];
            loop {
                if node.hash == hash && equal(node.position) {
                    return;
                }
                if node.next == 0 {
                    break;
                }
                node = &self.nodes[node.next];
                if node.bucket != bucket {
                    break;
                }
            }
        }
        self.insert_new(hash, position);
    }

    /// Add an element that is known to differ from all others.
    #[inline]
    fn insert_new(&mut self, hash: u64, position: usize) {
        if self.nodes.len() > self.buckets.len() {
            self.grow();
        }
        let bucket = (hash % self.buckets.len() as u64) as usize;
        self.nodes.push(Node { next: 0, bucket, hash, position });
        self.link(self.nodes.len() - 1);
    }

    /// `_M_insert_bucket_begin`
    #[inline]
    fn link(&mut self, new: usize) {
        let bucket = self.nodes[new].bucket;
        let before = self.buckets[bucket];
        if before != EMPTY {
            self.nodes[new].next = self.nodes[before].next;
            self.nodes[before].next = new;
            return;
        }
        let first = self.nodes[0].next;
        self.nodes[new].next = first;
        self.nodes[0].next = new;
        if first != 0 {
            let moved = self.nodes[first].bucket;
            self.buckets[moved] = new;
        }
        self.buckets[bucket] = 0;
    }

    /// `_M_rehash_aux`: link all nodes again, in the order of the list.
    #[cold]
    fn grow(&mut self) {
        let old = self.buckets.len();
        let count = (FIRST_BUCKETS.iter().chain(&NEXT_BUCKETS))
            .copied()
            .find(|&n| n >= 2 * old)
            .expect("more elements than fit into memory");
        self.buckets.clear();
        self.buckets.resize(count, EMPTY);
        let mut node = std::mem::take(&mut self.nodes[0].next);
        while node != 0 {
            let next = self.nodes[node].next;
            self.nodes[node].bucket = (self.nodes[node].hash % count as u64) as usize;
            self.link(node);
            node = next;
        }
    }

    /// Positions of the elements in the order of the list.
    fn positions(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.nodes.len() - 1);
        let mut node = self.nodes[0].next;
        while node != 0 {
            out.push(self.nodes[node].position as i64);
            node = self.nodes[node].next;
        }
        out
    }
}

/// Elements whose bytes decide whether they are equal.
unsafe fn distinct_bytes<const N: usize>(base: *const u8, step: isize, n: usize) -> Vec<i64> {
    let read = |i: usize| unsafe { (base.offset(i as isize * step) as *const [u8; N]).read() };
    let mut set = HashSet::new(n);
    for i in 0..n {
        let item = read(i);
        set.insert(fnv1a(item), i, |k| read(k) == item);
    }
    set.positions()
}

/// Strings of any length.
unsafe fn distinct_text(base: *const u8, step: isize, n: usize, size: usize) -> Vec<i64> {
    // SAFETY: the bytes are only read, and nothing else runs meanwhile.
    let read =
        |i: usize| unsafe { std::slice::from_raw_parts(base.offset(i as isize * step), size) };
    let mut set = HashSet::new(n);
    for i in 0..n {
        let item = read(i);
        set.insert(fnv1a(item.iter().copied()), i, |k| read(k) == item);
    }
    set.positions()
}

/// The upper and lower half of the mantissa, the exponent and the sign of an x87 number with
/// this value, each in four bytes.
fn extended(v: f64) -> impl Iterator<Item = u8> {
    let bits = (v + 0.0).to_bits();
    let (sign, exponent, fraction) = (bits >> 63, bits >> 52 & 0x7ff, bits << 12);
    let (exponent, mantissa) = match exponent {
        0 if fraction == 0 => (0, 0),
        // Subnormal numbers are normal ones there.
        0 => {
            let shift = fraction.leading_zeros();
            (16383 - 1023 - shift, fraction << shift)
        }
        0x7ff if fraction == 0 => (0x7fff, 1 << 63),
        0x7ff => (0x7fff, 3 << 62 | fraction >> 1),
        e => (e as u32 + 16383 - 1023, 1 << 63 | fraction >> 1),
    };
    let words = [(mantissa >> 32) as u32, mantissa as u32, exponent, sign as u32];
    words.into_iter().flat_map(u32::to_ne_bytes)
}

/// The parts of a complex number: `bytes` are those in memory after -0.0 became 0.0.
trait Parts: Element {
    fn is_nan(self) -> bool;
    fn bytes(self, swapped: bool) -> impl Iterator<Item = u8>;
    /// The bytes that NumPy hashes for `clongdouble`.
    fn extended(self) -> impl Iterator<Item = u8>;
    fn swap(self) -> Self;
}
macro_rules! parts {
    ($($t:ident $bits:ident;)*) => {$(
        impl Parts for $t {
            #[inline]
            fn is_nan(self) -> bool {
                self.re.is_nan() || self.im.is_nan()
            }
            #[inline]
            fn bytes(self, swapped: bool) -> impl Iterator<Item = u8> {
                [self.re, self.im].into_iter().flat_map(move |v| {
                    // Adding 0.0 leaves everything as it is but -0.0.
                    let bits = (v + 0.0).to_bits();
                    if swapped { bits.swap_bytes().to_ne_bytes() } else { bits.to_ne_bytes() }
                })
            }
            fn extended(self) -> impl Iterator<Item = u8> {
                [self.re as f64, self.im as f64].into_iter().flat_map(extended)
            }
            #[inline]
            fn swap(self) -> Self {
                let swap = |v: $bits| $bits::from_bits(v.to_bits().swap_bytes());
                $t::new(swap(self.re), swap(self.im))
            }
        }
    )*};
}
parts! { c64 f32; c128 f64; }

/// NumPy looks at byte-swapped numbers as if they were not, and so takes different ones for
/// the same NaN. Here only the order is that of the bytes in memory.
unsafe fn distinct_complex<T: Parts>(
    base: *const u8,
    step: isize,
    n: usize,
    swapped: bool,
    equal_nan: bool,
    longdouble: bool,
) -> Vec<i64> {
    let hash = |v: T| if longdouble { fnv1a(v.extended()) } else { fnv1a(v.bytes(swapped)) };
    let read = |i: usize| {
        let v = unsafe { T::read(base.offset(i as isize * step)) };
        if swapped { v.swap() } else { v }
    };
    let mut set = HashSet::new(n);
    for i in 0..n {
        let item = read(i);
        if item.is_nan() {
            if equal_nan {
                set.insert(0, i, |k| read(k).is_nan());
            } else {
                // All of them can have one hash: do not look for equal ones.
                set.insert_new(hash(item), i);
            }
        } else {
            set.insert(hash(item), i, |k| read(k) == item);
        }
    }
    set.positions()
}

unsafe fn distinct_vstrings(base: *const u8, step: isize, n: usize, equal_nan: bool) -> Vec<i64> {
    let read = |i: usize| unsafe { vstring::get(base.offset(i as isize * step)) };
    let mut set = HashSet::new(n);
    for i in 0..n {
        match read(i) {
            Some(text) => set.insert(fnv1a(text.bytes()), i, |k| read(k) == Some(text)),
            None if equal_nan => set.insert(0, i, |k| read(k).is_none()),
            // NumPy hashes an address here, so that the order is a different one each time.
            None => set.insert_new(i as u64, i),
        }
    }
    set.positions()
}

/// `_unique_hash`: the distinct elements of a 1-D array in the order of NumPy's hash table, or
/// `None` for dtypes that have to be sorted. Of equal elements the first is taken.
///
/// As in NumPy, NaT is one value whatever `equal_nan` says, and `timedelta64` is not
/// supported.
pub(super) fn unique_hash(a: &NdArray, equal_nan: bool) -> Result<Option<NdArray>> {
    let dtype = a.dtype();
    let (base, step, n) = (a.data_ptr() as *const u8, a.strides()[0], a.size());
    let swapped = dtype.is_swapped();
    // SAFETY: all of these read the `n` elements of the array, none calls foreign code.
    let positions = unsafe {
        match dtype.num() {
            TypeNum::Byte | TypeNum::UByte => distinct_bytes::<1>(base, step, n),
            TypeNum::Short | TypeNum::UShort => distinct_bytes::<2>(base, step, n),
            TypeNum::Int | TypeNum::UInt => distinct_bytes::<4>(base, step, n),
            TypeNum::Long | TypeNum::ULong | TypeNum::LongLong | TypeNum::ULongLong => {
                distinct_bytes::<8>(base, step, n)
            }
            TypeNum::DateTime => distinct_bytes::<8>(base, step, n),
            TypeNum::CFloat => distinct_complex::<c64>(base, step, n, swapped, equal_nan, false),
            TypeNum::CDouble => distinct_complex::<c128>(base, step, n, swapped, equal_nan, false),
            TypeNum::CLongDouble => {
                distinct_complex::<c128>(base, step, n, swapped, equal_nan, true)
            }
            TypeNum::String | TypeNum::Unicode => distinct_text(base, step, n, dtype.itemsize()),
            TypeNum::VString => distinct_vstrings(base, step, n, equal_nan),
            _ => return Ok(None),
        }
    };
    gather(a, dtype, positions).map(Some)
}

/// `a[positions]`
fn gather(a: &NdArray, dtype: &DType, positions: Vec<i64>) -> Result<NdArray> {
    if dtype.is_refcounted() {
        return a.take(NdArray::from_vec(positions), 0);
    }
    let (size, step) = (dtype.itemsize(), a.strides()[0]);
    // SAFETY: plain memory; every element is written, and all positions come from the array.
    unsafe {
        let out = NdArray::uninit(Dims::from_slice(&[positions.len()]), dtype, Order::C)?;
        for (i, &k) in positions.iter().enumerate() {
            let from = a.data_ptr().offset(k as isize * step);
            std::ptr::copy_nonoverlapping(from, out.data_ptr().add(i * size), size);
        }
        Ok(out)
    }
}
