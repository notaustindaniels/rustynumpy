//! Compares the results for many pseudo-random arrays with those of NumPy 2.5.3.
//!
//! The files in `data` have digests of NumPy's results, which `data/generate.py` recorded.
//! Every line names a type of element, the pattern of the numbers or the size of the
//! strings, and an operation, which is applied to arrays of several lengths. This file has
//! to generate the same inputs as that script and digest the results in the same way.

use core::cmp::Ordering;
use core::convert::Infallible;
use rnp_math::{c64, c128, f16};
use rnp_sort::cpu::{SimdLevel, set_max_level};
use rnp_sort::lexsort::{self, ByteOrder};
use rnp_sort::strings::{self, Chars};
use rnp_sort::{
    Datetime64, Side, SortKey, SortKind, argpartition, argsearchsorted, argsort, generic,
    partition, searchsorted, sort,
};
use std::collections::BTreeMap;

// --- Inputs ------------------------------------------------------------------------------

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The output function of splitmix64.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n` random numbers that depend on all numbers in `seed`.
fn stream(seed: &[usize], n: usize) -> impl Iterator<Item = u64> + use<> {
    let next = |state: u64, part: &usize| mix((state ^ *part as u64).wrapping_add(GOLDEN));
    let state = seed.iter().fold(0, next);
    (1..=n as u64).map(move |i| mix(i.wrapping_mul(GOLDEN).wrapping_add(state)))
}

/// What a number consists of, with the size in bits.
#[derive(Clone, Copy)]
enum Part {
    Bool,
    Integer(u32),
    Float(u32),
}

impl Part {
    /// The numbers that a pattern consists of, unless it computes them.
    fn table(self, pattern: &str) -> Vec<u64> {
        let (Part::Integer(bits) | Part::Float(bits)) = self else {
            return vec![];
        };
        let top = 1u64 << (bits - 1);
        let (inf, one) = match bits {
            16 => (f16::INFINITY.to_bits().into(), f16::ONE.to_bits().into()),
            32 => (f32::INFINITY.to_bits().into(), 1f32.to_bits().into()),
            _ => (f64::INFINITY.to_bits(), 1f64.to_bits()),
        };
        match (self, pattern) {
            (Part::Integer(_), "special") => vec![0, 1, 2, top - 1, top, top + 1, top - 1 + top],
            // Zeros of both signs, the ends of the range and several NaN.
            (_, "special") => {
                let positive = [0, 1, inf - 1, inf, inf + 1, top - 1];
                positive
                    .into_iter()
                    .chain(positive.map(|x| x | top))
                    .collect()
            }
            (_, "zeros") => vec![0, top, one, one | top],
            (_, "nans") => vec![inf + 1, inf + 2, (inf + 1) | top, 0, one, one | top],
            _ => vec![],
        }
    }

    /// The bits of element `i` of an array, made from the random number `x`.
    fn random(self, pattern: &str, table: &[u64], x: u64, i: u64) -> u64 {
        let value = match (self, pattern) {
            (Part::Bool, _) => return x & 1,
            (Part::Integer(bits) | Part::Float(bits), "bits") => {
                return x & (u64::MAX >> (64 - bits));
            }
            _ if !table.is_empty() => return table[(x % table.len() as u64) as usize],
            (_, "few") => (x % 5) as i64 - 2,
            (_, "runs") => {
                let up = i % 97;
                ((if i / 97 % 2 == 1 { 96 - up } else { up }) * 3 + x % 2) as i64
            }
            (_, "many") => (x % 2049) as i64 - 1024,
            _ => panic!("unknown pattern {pattern}"),
        };
        match self {
            Part::Float(16) => f16::from_f64(value as f64 / 8.0).to_bits().into(),
            Part::Float(32) => (value as f32 / 8.0).to_bits().into(),
            Part::Float(_) => (value as f64 / 8.0).to_bits(),
            Part::Integer(bits) => value as u64 & (u64::MAX >> (64 - bits)),
            Part::Bool => unreachable!(),
        }
    }
}

trait Number: SortKey {
    const PART: Part;
    /// How many parts it has, two for a complex number.
    const PARTS: usize = 1;
    fn from_bits(parts: &[u64]) -> Self;
    fn bits(&self) -> [u64; 2];
}

macro_rules! numbers {
    ($($t:ty: $part:ident($size:literal);)*) => {$(
        impl Number for $t {
            const PART: Part = Part::$part($size);
            fn from_bits(parts: &[u64]) -> $t {
                numbers!(@from $part, $t, parts[0])
            }
            fn bits(&self) -> [u64; 2] {
                [numbers!(@to $part, $t, *self), 0]
            }
        }
    )*};
    (@from Integer, $t:ty, $x:expr) => { $x as $t };
    (@to Integer, $t:ty, $x:expr) => { $x as u64 & (u64::MAX >> (64 - 8 * size_of::<$t>())) };
    (@from Float, $t:ty, $x:expr) => { <$t>::from_bits($x.try_into().unwrap()) };
    (@to Float, $t:ty, $x:expr) => { $x.to_bits().into() };
}

numbers! {
    i8: Integer(8);
    u8: Integer(8);
    i16: Integer(16);
    u16: Integer(16);
    i32: Integer(32);
    u32: Integer(32);
    i64: Integer(64);
    u64: Integer(64);
    f16: Float(16);
    f32: Float(32);
    f64: Float(64);
}

impl Number for bool {
    const PART: Part = Part::Bool;
    fn from_bits(parts: &[u64]) -> bool {
        parts[0] != 0
    }
    fn bits(&self) -> [u64; 2] {
        [(*self).into(), 0]
    }
}

impl Number for Datetime64 {
    const PART: Part = Part::Integer(64);
    fn from_bits(parts: &[u64]) -> Datetime64 {
        Datetime64(parts[0] as i64)
    }
    fn bits(&self) -> [u64; 2] {
        [self.0 as u64, 0]
    }
}

macro_rules! complex {
    ($($t:ty: $part:ty, $size:literal;)*) => {$(
        impl Number for $t {
            const PART: Part = Part::Float($size);
            const PARTS: usize = 2;
            fn from_bits(parts: &[u64]) -> $t {
                let part = |i: usize| <$part>::from_bits(parts[i].try_into().unwrap());
                <$t>::new(part(0), part(1))
            }
            fn bits(&self) -> [u64; 2] {
                [self.re.to_bits().into(), self.im.to_bits().into()]
            }
        }
    )*};
}

complex! {
    c64: f32, 32;
    c128: f64, 64;
}

/// The names of the types in NumPy. Their positions are part of the seeds.
const TYPES: [&str; 15] = [
    "?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "M8[s]",
];
/// The last two are for floats only.
const PATTERNS: [&str; 7] = ["bits", "special", "few", "runs", "many", "zeros", "nans"];

/// Evaluates `$body` with `$t` as the type of that name.
macro_rules! with_type {
    ($name:expr, $t:ident => $body:expr) => {
        with_type!(@ $name, $t => $body, "?" bool, "i1" i8, "u1" u8, "i2" i16, "u2" u16,
            "i4" i32, "u4" u32, "i8" i64, "u8" u64, "f2" f16, "f4" f32, "f8" f64, "c8" c64,
            "c16" c128, "M8[s]" Datetime64)
    };
    (@ $name:expr, $t:ident => $body:expr, $($code:literal $type:ty),*) => {
        match $name {
            $($code => {
                type $t = $type;
                $body
            })*
            name => panic!("unknown type {name}"),
        }
    };
}

fn position(names: &[&str], name: &str) -> usize {
    names.iter().position(|x| *x == name).unwrap()
}

fn random_numbers<T: Number>(name: &str, pattern: &str, n: usize, salt: usize) -> Vec<T> {
    let seed = [
        position(&TYPES, name),
        position(&PATTERNS, pattern),
        n,
        salt,
    ];
    let table = T::PART.table(pattern);
    let parts: Vec<u64> = stream(&seed, n * T::PARTS)
        .zip(0..)
        .map(|(x, i)| T::PART.random(pattern, &table, x, i))
        .collect();
    parts.chunks(T::PARTS).map(T::from_bits).collect()
}

const STRINGS: [&str; 3] = ["S", "U", ">U"];

fn chars(kind: &str) -> Chars {
    [Chars::Bytes, Chars::Ucs4, Chars::Ucs4Swapped][position(&STRINGS, kind)]
}

/// Strings of `size` bytes with a prefix that most of them share.
fn random_strings(kind: &str, size: usize, n: usize, salt: usize) -> Vec<u8> {
    let length = if kind == "S" { size } else { size / 4 };
    let seed = [100 + position(&STRINGS, kind), size, n, salt];
    let mut bytes = Vec::with_capacity(n * size);
    for (i, x) in stream(&seed, n * length).enumerate() {
        let c = if i % length < length / 2 && (x >> 40) % 64 > 0 {
            97
        } else if (x >> 32) % 8 > 0 {
            97 + x % 3
        } else {
            x >> 16 & if kind == "S" { 0xff } else { 0x10_ffff }
        } as u32;
        match kind {
            "S" => bytes.push(c as u8),
            "U" => bytes.extend(c.to_ne_bytes()),
            _ => bytes.extend(c.swap_bytes().to_ne_bytes()),
        }
    }
    bytes
}

/// A structured type: `a` is an `i16` at offset 0, `b` an `f64` at 3 and `c` consists of the
/// three bytes at 11. The other bytes are not used.
type Record = [u8; 16];

fn fields(r: &Record) -> (i16, f64, [u8; 3]) {
    let a = i16::from_le_bytes(r[..2].try_into().unwrap());
    let b = f64::from_le_bytes(r[3..11].try_into().unwrap());
    (a, b, r[11..14].try_into().unwrap())
}

fn compare_records(x: *const u8, y: *const u8) -> Result<Ordering, Infallible> {
    // SAFETY: only used for records.
    let (x, y) = unsafe { (fields(&*x.cast()), fields(&*y.cast())) };
    Ok(x.0.cmp(&y.0).then(x.1.compare(&y.1)).then(x.2.cmp(&y.2)))
}

fn random_records(n: usize, salt: usize) -> Vec<Record> {
    stream(&[200, n, salt], n)
        .map(|x| {
            let mut r = [0; 16];
            r[..2].copy_from_slice(&((x % 4) as i16 - 2).to_le_bytes());
            let b = (x >> 8) % 6;
            let b = if b == 5 { f64::NAN } else { b as f64 };
            r[3..11].copy_from_slice(&b.to_le_bytes());
            r[11..14].copy_from_slice(
                [b"\0\0\0", b"a\0\0", b"ab\0", b"\xff\0\0"][(x >> 16 & 3) as usize],
            );
            r
        })
        .collect()
}

// --- Digests -----------------------------------------------------------------------------

#[derive(Default)]
struct Digest {
    sum: u64,
    position: u64,
}

impl Digest {
    fn push(&mut self, word: u64) {
        self.position += 1;
        self.sum = self
            .sum
            .wrapping_add(mix(word.wrapping_add(self.position.wrapping_mul(GOLDEN))));
    }

    fn numbers<T: Number>(&mut self, a: &[T]) {
        for x in a {
            x.bits()[..T::PARTS]
                .iter()
                .for_each(|&word| self.push(word));
        }
    }

    fn indices(&mut self, a: &[isize]) {
        a.iter().for_each(|&i| self.push(i as u64));
    }

    fn bytes(&mut self, a: &[u8]) {
        a.iter().for_each(|&x| self.push(x.into()));
    }

    fn records(&mut self, a: &[Record]) {
        a.iter().for_each(|r| self.push(fields(r).0 as u16 as u64));
        a.iter().for_each(|r| self.push(fields(r).1.to_bits()));
        a.iter().for_each(|r| self.bytes(&fields(r).2));
    }
}

// --- Operations --------------------------------------------------------------------------

enum Operation {
    Sort {
        indirect: bool,
        kind: SortKind,
        descending: bool,
    },
    Partition {
        indirect: bool,
        several: bool,
    },
    Search,
}

impl Operation {
    fn new(name: &str) -> Operation {
        let (ascending, descending) = match name.strip_suffix("_descending") {
            Some(name) => (name, true),
            None => (name, false),
        };
        let sort = |indirect, kind| Operation::Sort {
            indirect,
            kind,
            descending,
        };
        match ascending {
            "sort" => sort(false, SortKind::Quick),
            "stable_sort" => sort(false, SortKind::Stable),
            "heapsort" => sort(false, SortKind::Heap),
            "argsort" => sort(true, SortKind::Quick),
            "stable_argsort" => sort(true, SortKind::Stable),
            "aheapsort" => sort(true, SortKind::Heap),
            "partition_one" => Operation::Partition {
                indirect: false,
                several: false,
            },
            "partition_several" => Operation::Partition {
                indirect: false,
                several: true,
            },
            "argpartition_one" => Operation::Partition {
                indirect: true,
                several: false,
            },
            "argpartition_several" => Operation::Partition {
                indirect: true,
                several: true,
            },
            "searchsorted" => Operation::Search,
            _ => panic!("unknown operation {name}"),
        }
    }
}

fn identity(n: usize) -> Vec<isize> {
    (0..n as isize).collect()
}

fn kth(n: usize, several: bool) -> Vec<usize> {
    if several {
        vec![0, n / 7, n / 2, n / 2, n - 1]
    } else {
        vec![n / 3]
    }
}

fn number_of_keys(n: usize) -> usize {
    40 + n / 8
}

const SIDES: [Side; 2] = [Side::Left, Side::Right];
const INDEX: isize = size_of::<isize>() as isize;

fn digest_numbers<T: Number>(operation: &str, arrays: &[Vec<T>], keys: &[Vec<T>]) -> u64 {
    let mut digest = Digest::default();
    let operation = Operation::new(operation);
    for (a, keys) in arrays.iter().zip(keys) {
        let n = a.len();
        match operation {
            Operation::Sort {
                indirect: false,
                kind,
                descending,
            } => {
                let mut a = a.clone();
                sort(&mut a, kind, descending).unwrap();
                digest.numbers(&a);
            }
            Operation::Sort {
                indirect: true,
                kind,
                descending,
            } => {
                let mut perm = vec![-1; n];
                argsort(a, &mut perm, kind, descending).unwrap();
                digest.indices(&perm);
            }
            Operation::Partition { .. } if n == 0 => {}
            Operation::Partition {
                indirect: false,
                several,
            } => {
                let mut a = a.clone();
                partition(&mut a, &kth(n, several));
                digest.numbers(&a);
            }
            Operation::Partition {
                indirect: true,
                several,
            } => {
                let mut perm = vec![-1; n];
                argpartition(a, &mut perm, &kth(n, several));
                digest.indices(&perm);
            }
            Operation::Search => {
                let mut order = vec![-1; n];
                argsort(a, &mut order, SortKind::Stable, false).unwrap();
                let sorted: Vec<T> = order.iter().map(|&i| a[i as usize]).collect();
                let (len, num, size) = (n as isize, keys.len() as isize, size_of::<T>() as isize);
                let (a, keys, order) = (a.as_ptr().cast(), keys.as_ptr().cast(), order.as_ptr());
                for side in SIDES {
                    let mut found = vec![-1isize; num as usize];
                    let ret = found.as_mut_ptr().cast();
                    // SAFETY: the pointers, lengths and strides describe the vectors.
                    unsafe {
                        let sorted = sorted.as_ptr().cast();
                        searchsorted::<T>(sorted, keys, ret, len, num, size, size, INDEX, side);
                        digest.indices(&found);
                        argsearchsorted::<T>(
                            a,
                            keys,
                            order.cast(),
                            ret,
                            len,
                            num,
                            size,
                            size,
                            INDEX,
                            INDEX,
                            side,
                        )
                        .unwrap();
                        digest.indices(&found);
                    }
                }
            }
        }
    }
    digest.sum
}

/// Arrays of elements of any size, in contiguous memory, and how to sort them.
struct Bytes<'a> {
    size: usize,
    functions: &'a dyn Functions,
    digest: fn(&mut Digest, &[u8]),
}

/// The operations on strings or on records.
trait Functions {
    fn sort(&self, a: &mut [u8], n: usize, kind: SortKind, descending: bool);
    fn argsort(&self, a: &[u8], perm: &mut [isize], kind: SortKind, descending: bool);
    fn partition(&self, a: &mut [u8], n: usize);
    fn argpartition(&self, a: &[u8], perm: &mut [isize]);
    /// Without `order` the array must be sorted.
    fn search(
        &self,
        a: &[u8],
        order: Option<&[isize]>,
        keys: &[u8],
        found: &mut [isize],
        side: Side,
    );
}

impl Bytes<'_> {
    fn digest(&self, operation: &str, arrays: &[Vec<u8>], keys: &[Vec<u8>]) -> u64 {
        let mut digest = Digest::default();
        let (operation, f) = (Operation::new(operation), self.functions);
        for (a, keys) in arrays.iter().zip(keys) {
            let n = a.len() / self.size;
            match operation {
                Operation::Sort {
                    indirect: false,
                    kind,
                    descending,
                } => {
                    let mut a = a.clone();
                    f.sort(&mut a, n, kind, descending);
                    (self.digest)(&mut digest, &a);
                }
                Operation::Sort {
                    indirect: true,
                    kind,
                    descending,
                } => {
                    let mut perm = identity(n);
                    f.argsort(a, &mut perm, kind, descending);
                    digest.indices(&perm);
                }
                Operation::Partition { .. } if n == 0 => {}
                Operation::Partition {
                    indirect: false, ..
                } => {
                    let mut a = a.clone();
                    f.partition(&mut a, n);
                    (self.digest)(&mut digest, &a);
                }
                Operation::Partition { indirect: true, .. } => {
                    let mut perm = identity(n);
                    f.argpartition(a, &mut perm);
                    digest.indices(&perm);
                }
                Operation::Search => {
                    let mut order = identity(n);
                    f.argsort(a, &mut order, SortKind::Stable, false);
                    let element = |i: &isize| &a[*i as usize * self.size..][..self.size];
                    let sorted: Vec<u8> = order.iter().flat_map(element).copied().collect();
                    for side in SIDES {
                        let mut found = vec![-1; keys.len() / self.size];
                        f.search(&sorted, None, keys, &mut found, side);
                        digest.indices(&found);
                        f.search(a, Some(&order), keys, &mut found, side);
                        digest.indices(&found);
                    }
                }
            }
        }
        digest.sum
    }
}

struct Strings {
    size: usize,
    chars: Chars,
}

// SAFETY of all calls below: the pointers, lengths and strides describe the slices, and all
// permutations are valid.
impl Functions for Strings {
    fn sort(&self, a: &mut [u8], n: usize, kind: SortKind, descending: bool) {
        unsafe { strings::sort(a.as_mut_ptr(), n, self.size, self.chars, kind, descending) }
            .unwrap();
    }

    fn argsort(&self, a: &[u8], perm: &mut [isize], kind: SortKind, descending: bool) {
        let (p, n) = (perm.as_mut_ptr(), perm.len());
        unsafe { strings::argsort(a.as_ptr(), p, n, self.size, self.chars, kind, descending) }
            .unwrap();
    }

    fn partition(&self, a: &mut [u8], n: usize) {
        unsafe { strings::partition(a.as_mut_ptr(), n, self.size, self.chars) }.unwrap();
    }

    fn argpartition(&self, a: &[u8], perm: &mut [isize]) {
        let (p, n) = (perm.as_mut_ptr(), perm.len());
        unsafe { strings::argpartition(a.as_ptr(), p, n, self.size, self.chars) }.unwrap();
    }

    fn search(
        &self,
        a: &[u8],
        order: Option<&[isize]>,
        keys: &[u8],
        found: &mut [isize],
        side: Side,
    ) {
        let (len, num) = ((a.len() / self.size) as isize, found.len() as isize);
        let (size, stride, chars) = (self.size, self.size as isize, self.chars);
        let (a, keys, ret) = (a.as_ptr(), keys.as_ptr(), found.as_mut_ptr().cast());
        unsafe {
            match order {
                None => strings::searchsorted(
                    a, keys, ret, len, num, stride, stride, INDEX, size, chars, side,
                ),
                Some(order) => strings::argsearchsorted(
                    a,
                    keys,
                    order.as_ptr().cast(),
                    ret,
                    len,
                    num,
                    stride,
                    stride,
                    INDEX,
                    INDEX,
                    size,
                    chars,
                    side,
                )
                .unwrap(),
            }
        }
    }
}

struct Records;

// SAFETY: as above.
impl Functions for Records {
    fn sort(&self, a: &mut [u8], n: usize, kind: SortKind, descending: bool) {
        assert!(!descending);
        unsafe { generic::sort(a.as_mut_ptr(), n, 16, kind, compare_records) }.unwrap();
    }

    fn argsort(&self, a: &[u8], perm: &mut [isize], kind: SortKind, descending: bool) {
        assert!(!descending);
        let (p, n) = (perm.as_mut_ptr(), perm.len());
        unsafe { generic::argsort(a.as_ptr(), p, n, 16, kind, compare_records) }.unwrap();
    }

    fn partition(&self, a: &mut [u8], n: usize) {
        unsafe { generic::partition(a.as_mut_ptr(), n, 16, compare_records) }.unwrap();
    }

    fn argpartition(&self, a: &[u8], perm: &mut [isize]) {
        let (p, n) = (perm.as_mut_ptr(), perm.len());
        unsafe { generic::argpartition(a.as_ptr(), p, n, 16, compare_records) }.unwrap();
    }

    fn search(
        &self,
        a: &[u8],
        order: Option<&[isize]>,
        keys: &[u8],
        found: &mut [isize],
        side: Side,
    ) {
        let (len, num) = ((a.len() / 16) as isize, found.len() as isize);
        let (a, keys, ret) = (a.as_ptr(), keys.as_ptr(), found.as_mut_ptr().cast());
        let compare = |_, x, y| compare_records(x, y);
        unsafe {
            match order {
                None => generic::searchsorted(a, keys, ret, len, num, 16, 16, INDEX, side, compare)
                    .unwrap(),
                Some(order) => generic::argsearchsorted(
                    a,
                    keys,
                    order.as_ptr().cast(),
                    ret,
                    len,
                    num,
                    16,
                    16,
                    INDEX,
                    INDEX,
                    side,
                    compare,
                )
                .unwrap(),
            }
        }
    }
}

// --- Tests -------------------------------------------------------------------------------

/// Splits lines into `N` words and the rest, and groups them by all words but the last.
fn parse<const N: usize>(
    text: &'static str,
) -> BTreeMap<[&'static str; N], Vec<(&'static str, &'static str)>> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for line in text.lines() {
        let mut words = line.splitn(N + 2, ' ');
        let group = core::array::from_fn(|_| words.next().unwrap());
        groups
            .entry(group)
            .or_default()
            .push((words.next().unwrap(), words.next().unwrap()));
    }
    groups
}

fn number(digest: &str) -> u64 {
    u64::from_str_radix(digest, 16).unwrap()
}

/// Every level that this machine supports has to give the results of NumPy for that level.
/// The other tests of this file do not depend on the level.
#[test]
fn numbers() {
    const SIZES: [usize; 22] = [
        0, 1, 2, 3, 5, 8, 15, 16, 17, 20, 31, 33, 64, 100, 129, 200, 257, 500, 513, 1000, 1025,
        3000,
    ];
    let groups = parse::<2>(include_str!("data/numbers.txt"));
    assert_eq!(groups.len(), 5 * TYPES.len() + 2 * 5);
    let levels: Vec<SimdLevel> = SimdLevel::ALL
        .into_iter()
        .filter(|&level| set_max_level(level) == level)
        .collect();
    let mut failures = Vec::new();
    for ([name, pattern], operations) in &groups {
        with_type!(*name, T => {
            let arrays: Vec<Vec<T>> =
                SIZES.iter().map(|&n| random_numbers(name, pattern, n, 0)).collect();
            let keys: Vec<Vec<T>> = SIZES
                .iter()
                .map(|&n| random_numbers(name, pattern, number_of_keys(n), 1))
                .collect();
            for &level in &levels {
                set_max_level(level);
                for (operation, digests) in operations {
                    // A digest is only given if it differs from that of the previous level.
                    let expected =
                        digests.split(' ').take(level as usize + 1).filter(|x| *x != "=").last();
                    let digest = digest_numbers::<T>(operation, &arrays, &keys);
                    if digest != number(expected.unwrap()) {
                        failures.push(format!("{name} {pattern} {operation} with {level:?}"));
                    }
                }
            }
        });
    }
    assert!(
        failures.is_empty(),
        "{} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

const STRING_SIZES: [usize; 9] = [0, 1, 2, 17, 24, 25, 60, 300, 1200];

#[test]
fn strings() {
    let groups = parse::<2>(include_str!("data/strings.txt"));
    assert_eq!(groups.len(), 26);
    for ([kind, size], operations) in groups {
        let size = size.parse().unwrap();
        let functions = &Strings {
            size,
            chars: chars(kind),
        };
        let arrays = STRING_SIZES.map(|n| random_strings(kind, size, n, 0));
        let keys = STRING_SIZES.map(|n| random_strings(kind, size, number_of_keys(n), 1));
        let bytes = Bytes {
            size,
            functions,
            digest: Digest::bytes,
        };
        for (operation, digest) in operations {
            let found = bytes.digest(operation, &arrays, &keys);
            assert_eq!(found, number(digest), "{kind} of {size} bytes, {operation}");
        }
    }
}

#[test]
fn records() {
    let groups = parse::<1>(include_str!("data/records.txt"));
    let arrays = STRING_SIZES.map(|n| random_records(n, 0).concat());
    let keys = STRING_SIZES.map(|n| random_records(number_of_keys(n), 1).concat());
    let digest = |digest: &mut Digest, a: &[u8]| digest.records(a.as_chunks().0);
    let bytes = Bytes {
        size: 16,
        functions: &Records,
        digest,
    };
    assert_eq!(groups[&["record"]].len(), 9);
    for (operation, digest) in &groups[&["record"]] {
        assert_eq!(
            bytes.digest(operation, &arrays, &keys),
            number(digest),
            "{operation}"
        );
    }
}

/// A sort key in memory at some stride, which can be negative.
struct Key {
    bytes: Vec<u8>,
    first: usize,
    stride: isize,
}

impl Key {
    /// The stride is `step` times the size of the elements.
    fn new(elements: &[Vec<u8>], step: isize) -> Key {
        let size = elements[0].len();
        let stride = step * size as isize;
        let gap = stride.unsigned_abs();
        let first = if step < 0 {
            (elements.len() - 1) * gap
        } else {
            0
        };
        let mut bytes = vec![0xcc; elements.len() * gap];
        for (i, x) in elements.iter().enumerate() {
            let at = first.wrapping_add_signed(i as isize * stride);
            bytes[at..at + size].copy_from_slice(x);
        }
        Key {
            bytes,
            first,
            stride,
        }
    }

    fn ptr(&self) -> *const u8 {
        self.bytes[self.first..].as_ptr()
    }
}

/// `np.lexsort` with keys of all kinds. NumPy sorts some byte-swapped ones incorrectly, so
/// there are two results, NumPy's and the one for the same keys in native byte order.
#[test]
fn lexsort_with_mixed_keys() {
    let cases = include_str!("data/lexsort.txt");
    assert_eq!(cases.lines().count(), 60);
    let mut bugs = 0;
    for case in cases.lines() {
        let [_, n, keys, numpy, correct] = case.split(' ').collect::<Vec<_>>().try_into().unwrap();
        let n: usize = n.parse().unwrap();
        bugs += (numpy != correct) as usize;
        for (order, expected) in [
            (ByteOrder::SwappedAsInNumPy, numpy),
            (ByteOrder::Swapped, correct),
        ] {
            let mut perm = vec![-1; n];
            lexsort::start(&mut perm);
            for (salt, key) in keys.split(',').enumerate() {
                let [name, pattern, step, swapped] =
                    key.split(':').collect::<Vec<_>>().try_into().unwrap();
                let step = step.parse().unwrap();
                let swapped = swapped == "1";
                let order = if swapped { order } else { ByteOrder::Native };
                if let Ok(size) = pattern.parse::<usize>() {
                    let text = random_strings(name, size, n, salt);
                    let elements: Vec<Vec<u8>> = text
                        .chunks(size)
                        .map(|x| match (name, swapped) {
                            ("U", true) => {
                                x.chunks(4).flat_map(|c| c.iter().rev()).copied().collect()
                            }
                            _ => x.to_vec(),
                        })
                        .collect();
                    let key = Key::new(&elements, step);
                    // SAFETY: there are `n` strings.
                    unsafe {
                        lexsort::by_string(
                            key.ptr(),
                            key.stride,
                            size,
                            name == "U",
                            order,
                            &mut perm,
                        )
                    }
                    .unwrap();
                } else {
                    with_type!(name, T => {
                        let elements: Vec<Vec<u8>> = random_numbers::<T>(name, pattern, n, salt)
                            .into_iter()
                            .map(|x| {
                                let x = if swapped { x.swap_bytes() } else { x };
                                // SAFETY: the types have no padding.
                                unsafe {
                                    let p = core::ptr::from_ref(&x).cast::<u8>();
                                    core::slice::from_raw_parts(p, size_of::<T>()).to_vec()
                                }
                            })
                            .collect();
                        let key = Key::new(&elements, step);
                        // SAFETY: there are `n` elements.
                        unsafe {
                            lexsort::by_strided_key::<T>(key.ptr(), key.stride, order, &mut perm)
                        }
                        .unwrap();
                    });
                }
            }
            let mut digest = Digest::default();
            digest.indices(&perm);
            assert_eq!(digest.sum, number(expected), "{case} {order:?}");
        }
    }
    assert!(bugs > 0, "none of the cases shows the difference");
}
