//! The different elements of an array, found with a hash table (`multiarray/unique.cpp`).

use num_complex::Complex;
use num_traits::Float;

use crate::array::NdArray;
use crate::dtype::TypeNum;
use crate::element::{Element, c64, c128};
use crate::error::Result;
use crate::strings::vstring;

/// Sizes of a table that has more than 16 buckets.
#[rustfmt::skip]
static PRIMES: [u64; 298] = [
    17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 103, 109,
    113, 127, 137, 139, 149, 157, 167, 179, 193, 199, 211, 227, 241, 257, 277, 293, 313,
    337, 359, 383, 409, 439, 467, 503, 541, 577, 619, 661, 709, 761, 823, 887, 953, 1031,
    1109, 1193, 1289, 1381, 1493, 1613, 1741, 1879, 2029, 2179, 2357, 2549, 2753, 2971,
    3209, 3469, 3739, 4027, 4349, 4703, 5087, 5503, 5953, 6427, 6949, 7517, 8123, 8783,
    9497, 10273, 11113, 12011, 12983, 14033, 15173, 16411, 17749, 19183, 20753, 22447,
    24281, 26267, 28411, 30727, 33223, 35933, 38873, 42043, 45481, 49201, 53201, 57557,
    62233, 67307, 72817, 78779, 85229, 92203, 99733, 107897, 116731, 126271, 136607, 147793,
    159871, 172933, 187091, 202409, 218971, 236897, 256279, 277261, 299951, 324503, 351061,
    379787, 410857, 444487, 480881, 520241, 562841, 608903, 658753, 712697, 771049, 834181,
    902483, 976369, 1056323, 1142821, 1236397, 1337629, 1447153, 1565659, 1693859, 1832561,
    1982627, 2144977, 2320627, 2510653, 2716249, 2938679, 3179303, 3439651, 3721303,
    4026031, 4355707, 4712381, 5098259, 5515729, 5967347, 6456007, 6984629, 7556579,
    8175383, 8844859, 9569143, 10352717, 11200489, 12117689, 13109983, 14183539, 15345007,
    16601593, 17961079, 19431899, 21023161, 22744717, 24607243, 26622317, 28802401,
    31160981, 33712729, 36473443, 39460231, 42691603, 46187573, 49969847, 54061849,
    58488943, 63278561, 68460391, 74066549, 80131819, 86693767, 93793069, 101473717,
    109783337, 118773397, 128499677, 139022417, 150406843, 162723577, 176048909, 190465427,
    206062531, 222936881, 241193053, 260944219, 282312799, 305431229, 330442829, 357502601,
    386778277, 418451333, 452718089, 489790921, 529899637, 573292817, 620239453, 671030513,
    725980837, 785430967, 849749479, 919334987, 994618837, 1076067617, 1164186217,
    1259520799, 1362662261, 1474249943, 1594975441, 1725587117, 1866894511, 2019773507,
    2185171673, 2364114217, 2557710269, 2767159799, 2993761039, 3238918481, 3504151727,
    3791104843, 4101556399, 4294967291, 6442450933, 8589934583, 12884901857, 17179869143,
    25769803693, 34359738337, 51539607367, 68719476731, 103079215087, 137438953447,
    206158430123, 274877906899, 412316860387, 549755813881, 824633720731, 1099511627689,
    1649267441579, 2199023255531, 3298534883309, 4398046511093, 6597069766607,
    8796093022151, 13194139533241, 17592186044399, 26388279066581, 35184372088777,
    52776558133177, 70368744177643, 105553116266399, 140737488355213, 211106232532861,
    281474976710597, 562949953421231, 1125899906842597, 2251799813685119, 4503599627370449,
    9007199254740881, 18014398509481951, 36028797018963913, 72057594037927931,
    144115188075855859, 288230376151711717, 576460752303423433, 1152921504606846883,
    2305843009213693951, 4611686018427387847, 9223372036854775783, 18446744073709551557,
];
/// The sizes for up to 16 buckets.
static SMALL: [u8; 17] = [1, 2, 2, 3, 5, 5, 7, 7, 11, 11, 11, 11, 13, 13, 17, 17, 17];

/// Buckets that a table starts with at most.
const INITIAL_BUCKETS: usize = 1024;
const NONE: usize = usize::MAX;
/// Stands in front of the first node.
const HEAD: usize = usize::MAX - 1;

/// `std::unordered_set` of the C++ library that NumPy is built with on Linux, because its
/// order is the order of the result.
///
/// All nodes are in a single list in which those of a bucket follow each other.
struct Table {
    nodes: Vec<Node>,
    first: usize,
    /// The node in front of the first one of each bucket.
    buckets: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Node {
    /// Position of the element in the array.
    item: usize,
    hash: u64,
    next: usize,
}

/// The number of buckets for at least `n` of them.
fn bucket_count(n: usize) -> usize {
    match SMALL.get(n) {
        Some(&count) => count.into(),
        None => {
            let i = PRIMES.partition_point(|&prime| prime < n as u64);
            PRIMES[i.min(PRIMES.len() - 1)] as usize
        }
    }
}

impl Table {
    /// Add the elements 0 to `n - 1` and return those that are different.
    fn fill(
        n: usize,
        hash: impl Fn(usize) -> u64,
        same: impl Fn(usize, usize) -> bool,
    ) -> Vec<i64> {
        let buckets = vec![NONE; bucket_count(n.min(INITIAL_BUCKETS))];
        let mut table = Table { nodes: Vec::new(), first: NONE, buckets };
        for i in 0..n {
            table.insert(i, hash(i), |j| same(i, j));
        }
        table.items()
    }

    #[inline]
    fn bucket(&self, hash: u64) -> usize {
        (hash % self.buckets.len() as u64) as usize
    }

    #[inline]
    fn next(&mut self, node: usize) -> &mut usize {
        if node == HEAD { &mut self.first } else { &mut self.nodes[node].next }
    }

    /// Add an element unless `same` finds that it equals the one at another position.
    #[inline]
    fn insert(&mut self, item: usize, hash: u64, mut same: impl FnMut(usize) -> bool) {
        let mut bucket = self.bucket(hash);
        if self.buckets[bucket] != NONE {
            let mut at = *self.next(self.buckets[bucket]);
            while let Some(node) = self.nodes.get(at) {
                if node.hash == hash {
                    if same(node.item) {
                        return;
                    }
                } else if self.bucket(node.hash) != bucket {
                    break;
                }
                at = node.next;
            }
        }
        let used = self.nodes.len() + 1;
        if used > self.buckets.len() {
            self.grow(bucket_count((used + 1).max(2 * self.buckets.len())));
            bucket = self.bucket(hash);
        }
        let node = self.nodes.len();
        self.nodes.push(Node { item, hash, next: NONE });
        let before = self.buckets[bucket];
        if before != NONE {
            self.nodes[node].next = std::mem::replace(self.next(before), node);
        } else {
            // A new bucket goes to the front of the list.
            let next = std::mem::replace(&mut self.first, node);
            self.nodes[node].next = next;
            if let Some(next) = self.nodes.get(next) {
                let moved = self.bucket(next.hash);
                self.buckets[moved] = node;
            }
            self.buckets[bucket] = HEAD;
        }
    }

    #[cold]
    fn grow(&mut self, count: usize) {
        self.buckets = vec![NONE; count];
        let mut node = std::mem::replace(&mut self.first, NONE);
        let mut first_bucket = 0;
        while node != NONE {
            let Node { hash, next, .. } = self.nodes[node];
            let bucket = self.bucket(hash);
            let before = self.buckets[bucket];
            if before != NONE {
                self.nodes[node].next = std::mem::replace(self.next(before), node);
            } else {
                self.nodes[node].next = std::mem::replace(&mut self.first, node);
                self.buckets[bucket] = HEAD;
                if self.nodes[node].next != NONE {
                    self.buckets[first_bucket] = node;
                }
                first_bucket = bucket;
            }
            node = next;
        }
    }

    /// Positions of the elements in the order of the list.
    fn items(&self) -> Vec<i64> {
        let mut items = Vec::with_capacity(self.nodes.len());
        let mut at = self.first;
        while let Some(node) = self.nodes.get(at) {
            items.push(node.item as i64);
            at = node.next;
        }
        items
    }
}

/// FNV-1a (`npy_fnv1a`)
#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let step = |hash: u64, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    bytes.iter().fold(0xcbf29ce484222325, step)
}

/// The elements that differ from all before them, in the order of the hash table that finds
/// them: `np._core._multiarray_umath._unique_hash(a, equal_nan)`, without the sorting that
/// `np.unique` does afterwards.
///
/// The result has one dimension. It is `None` for dtypes that NumPy has no hash function for:
/// all but integers, complex numbers, dates and strings.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::raw::unique_hash;
/// let a = NdArray::from_vec(vec![1i64, 2, 3, 1, 10, 20]);
/// assert_eq!(unique_hash(&a, true)?.unwrap().to_vec::<i64>()?, [20, 3, 2, 10, 1]);
/// assert!(unique_hash(&NdArray::from_vec(vec![1.5, 2.5]), true)?.is_none());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unique_hash(a: &NdArray, equal_nan: bool) -> Result<Option<NdArray>> {
    // NumPy reads beyond the end of arrays that do not have one dimension.
    let a = if a.ndim() == 1 { a.clone() } else { a.ravel()? };
    let (n, step, itemsize) = (a.size(), a.strides()[0], a.itemsize());
    let at = |i: usize| a.data_ptr().cast_const().wrapping_offset(i as isize * step);
    // SAFETY: `at` points to elements of `a`.
    let bytes = |i| unsafe { std::slice::from_raw_parts(at(i), itemsize) };
    let items = match a.dtype().num() {
        TypeNum::CFloat => {
            // SAFETY: as above. The two numbers are in memory without a gap.
            let read = |i| unsafe { c64::read(at(i)) };
            let hash = |z: c64| {
                let [re, im] = [z.re, z.im].map(|x| positive_zero(x).to_ne_bytes());
                fnv1a(&[re, im].concat())
            };
            complex(n, equal_nan, read, hash)
        }
        TypeNum::CDouble | TypeNum::CLongDouble => {
            // SAFETY: as above.
            let read = |i| unsafe { c128::read(at(i)) };
            let hash = |z: c128| {
                let [re, im] = [z.re, z.im].map(|x| positive_zero(x).to_ne_bytes());
                fnv1a(&[re, im].concat())
            };
            complex(n, equal_nan, read, hash)
        }
        TypeNum::VString => {
            // SAFETY: as above, and nothing writes to `a` meanwhile.
            let text = |i| unsafe { vstring::get(at(i)) };
            // Missing strings that differ are hashed by their address in NumPy, so that their
            // order is different each time.
            let hash = |i: usize| match text(i) {
                Some(text) => fnv1a(text.as_bytes()),
                None if equal_nan => 0,
                None => i as u64,
            };
            Table::fill(n, hash, |i, j| match (text(i), text(j)) {
                (None, None) => equal_nan,
                (a, b) => a == b,
            })
        }
        num if num.is_integer()
            || matches!(num, TypeNum::DateTime | TypeNum::String | TypeNum::Unicode) =>
        {
            match itemsize {
                1 => same_bytes::<1>(n, at),
                2 => same_bytes::<2>(n, at),
                4 => same_bytes::<4>(n, at),
                8 => same_bytes::<8>(n, at),
                _ => Table::fill(n, |i| fnv1a(bytes(i)), |i, j| bytes(i) == bytes(j)),
            }
        }
        _ => return Ok(None),
    };
    a.take(NdArray::from_vec(items), None).map(Some)
}

/// Zeros of both signs are equal and need the same hash.
fn positive_zero<T: Float>(x: T) -> T {
    if x.is_zero() { T::zero() } else { x }
}

/// Elements of `N` bytes. The compiler makes better code if it knows how many.
fn same_bytes<const N: usize>(n: usize, at: impl Fn(usize) -> *const u8) -> Vec<i64> {
    // SAFETY: `at` points to an element.
    let read = |i| unsafe { at(i).cast::<[u8; N]>().read() };
    Table::fill(n, |i| fnv1a(&read(i)), |i, j| read(i) == read(j))
}

/// Complex numbers are NaN if one part is. Numbers in the other byte order are not converted,
/// as in NumPy: their zeros and NaNs are not recognised.
fn complex<T: Float>(
    n: usize,
    equal_nan: bool,
    read: impl Fn(usize) -> Complex<T>,
    hash: impl Fn(Complex<T>) -> u64,
) -> Vec<i64> {
    let is_nan = |z: Complex<T>| z.re.is_nan() || z.im.is_nan();
    Table::fill(
        n,
        |i| match read(i) {
            z if equal_nan && is_nan(z) => 0,
            z => hash(z),
        },
        |i, j| match (read(i), read(j)) {
            (a, b) if is_nan(a) && is_nan(b) => equal_nan,
            (a, b) => a == b,
        },
    )
}
