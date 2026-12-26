//! NumPy's own tests of its sorting functions, as far as they are about the algorithms and
//! not about arrays or arguments.
//!
//! Translated from `numpy/_core/tests/test_multiarray.py`, `test_item_selection.py` and
//! `test_datetime.py`. The tests have the same names. Random numbers differ from those of
//! the originals, whose expectations do not depend on them.

use core::cmp::Ordering;
use core::fmt::Debug;
use rnp_math::{c64, c128, f16};
use rnp_sort::strings::{self, Chars};
use rnp_sort::{
    Datetime64, IndexOutOfRange, Side, SortError, SortKey, SortKind, argpartition, argsearchsorted,
    argsort, generic, lexsort, partition, prepare_kth, searchsorted, sort,
};

const KINDS: [SortKind; 3] = [SortKind::Quick, SortKind::Heap, SortKind::Stable];
const DIRECTIONS: [bool; 2] = [false, true];
/// The stride of an array of indices.
const INDEX: isize = size_of::<isize>() as isize;

// --- Helpers -----------------------------------------------------------------------------

/// splitmix64
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }

    /// From -0.5 to 0.5.
    fn centered(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in 1..v.len() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// Conversions from small numbers, like those of `np.arange`.
trait Small: SortKey + Debug {
    fn small(x: i32) -> Self;
}

macro_rules! small {
    ($($t:ty: $x:ident => $value:expr;)*) => {$(
        impl Small for $t {
            fn small($x: i32) -> $t {
                $value
            }
        }
    )*};
}

small! {
    bool: x => x != 0;
    i8: x => x as i8;
    u8: x => x as u8;
    i16: x => x as i16;
    u16: x => x as u16;
    i32: x => x;
    u32: x => x as u32;
    i64: x => x.into();
    u64: x => x as u64;
    f16: x => f16::from_f64(x.into());
    f32: x => x as f32;
    f64: x => x.into();
    c64: x => c64::new(x as f32, x as f32);
    c128: x => c128::new(x.into(), x.into());
    Datetime64: x => Datetime64(x.into());
}

/// Runs `$test::<T> $args` for all of the types.
macro_rules! for_types {
    ($test:ident $args:tt: $($t:ty)*) => {
        $($test::<$t> $args;)*
    };
}

fn arange<T: Small>(range: core::ops::Range<i32>) -> Vec<T> {
    range.map(T::small).collect()
}

fn reversed<T: Clone>(v: &[T]) -> Vec<T> {
    v.iter().rev().cloned().collect()
}

fn identity(n: usize) -> Vec<isize> {
    (0..n as isize).collect()
}

fn take<T: Copy>(v: &[T], perm: &[isize]) -> Vec<T> {
    perm.iter().map(|&i| v[i as usize]).collect()
}

fn np_sort<T: SortKey>(v: &[T], kind: SortKind, descending: bool) -> Vec<T> {
    let mut v = v.to_vec();
    sort(&mut v, kind, descending).unwrap();
    v
}

fn np_argsort<T: SortKey>(v: &[T], kind: SortKind, descending: bool) -> Vec<isize> {
    let mut perm = vec![-1; v.len()];
    argsort(v, &mut perm, kind, descending).unwrap();
    perm
}

fn np_partition<T: SortKey>(v: &[T], kth: &[isize]) -> Vec<T> {
    let kth = prepare_kth(kth, v.len()).unwrap();
    let mut v = v.to_vec();
    partition(&mut v, &kth);
    v
}

fn np_argpartition<T: SortKey>(v: &[T], kth: &[isize]) -> Vec<isize> {
    let mut perm = vec![-1; v.len()];
    argpartition(v, &mut perm, &prepare_kth(kth, v.len()).unwrap());
    perm
}

/// An array in the memory of another one.
#[derive(Clone, Copy)]
struct View {
    ptr: *const u8,
    len: usize,
    stride: isize,
}

impl View {
    fn new<T>(v: &[T]) -> View {
        View {
            ptr: v.as_ptr().cast(),
            len: v.len(),
            stride: size_of::<T>() as isize,
        }
    }
}

/// # Safety
/// The views must be of elements of type `T`, and that of `sorter` of `isize`.
unsafe fn search_view<T: SortKey>(
    a: View,
    keys: View,
    side: Side,
    sorter: Option<View>,
) -> Result<Vec<isize>, IndexOutOfRange> {
    let mut found = vec![-1isize; keys.len];
    let (len, num) = (a.len as isize, keys.len as isize);
    let ret = found.as_mut_ptr().cast();
    unsafe {
        match sorter {
            None => {
                searchsorted::<T>(
                    a.ptr,
                    keys.ptr,
                    ret,
                    len,
                    num,
                    a.stride,
                    keys.stride,
                    INDEX,
                    side,
                );
            }
            Some(s) => {
                assert_eq!(s.len, a.len);
                argsearchsorted::<T>(
                    a.ptr,
                    keys.ptr,
                    s.ptr,
                    ret,
                    len,
                    num,
                    a.stride,
                    keys.stride,
                    s.stride,
                    INDEX,
                    side,
                )?;
            }
        }
    }
    Ok(found)
}

fn np_searchsorted<T: SortKey>(a: &[T], keys: &[T], side: Side) -> Vec<isize> {
    // SAFETY: the views are those of slices.
    unsafe { search_view::<T>(View::new(a), View::new(keys), side, None) }.unwrap()
}

fn np_searchsorted_with_sorter<T: SortKey>(
    a: &[T],
    keys: &[T],
    side: Side,
    sorter: &[isize],
) -> Result<Vec<isize>, IndexOutOfRange> {
    // SAFETY: the views are those of slices.
    unsafe { search_view::<T>(View::new(a), View::new(keys), side, Some(View::new(sorter))) }
}

/// Compares like `assert_equal`, for which all NaN are the same.
#[track_caller]
fn assert_same<T: Debug>(a: &[T], b: &[T], message: impl Debug) {
    assert_eq!(format!("{a:?}"), format!("{b:?}"), "{message:?}");
}

/// Strings, or other elements of any size, in contiguous memory.
#[derive(Clone, PartialEq, Debug)]
struct Elements {
    bytes: Vec<u8>,
    size: usize,
}

impl Elements {
    fn new<const N: usize>(elements: &[[u8; N]]) -> Elements {
        Elements {
            bytes: elements.concat(),
            size: N,
        }
    }

    /// Encodes strings like `np.array(strings, dtype='S')` or `'U'`.
    fn strings(strings: &[String], chars: Chars) -> Elements {
        let length = strings.iter().map(|s| s.chars().count()).max().unwrap();
        let mut bytes = Vec::new();
        for s in strings {
            for c in s.chars().chain(core::iter::repeat('\0')).take(length) {
                match chars {
                    Chars::Bytes => bytes.push(c as u8),
                    Chars::Ucs4 => bytes.extend((c as u32).to_ne_bytes()),
                    Chars::Ucs4Swapped => bytes.extend((c as u32).swap_bytes().to_ne_bytes()),
                }
            }
        }
        Elements {
            bytes,
            size: if chars == Chars::Bytes {
                length
            } else {
                4 * length
            },
        }
    }

    fn len(&self) -> usize {
        self.bytes.len() / self.size
    }

    fn take(&self, perm: &[isize]) -> Elements {
        let element = |&i: &isize| &self.bytes[i as usize * self.size..][..self.size];
        let bytes = perm.iter().flat_map(element).copied().collect();
        Elements {
            bytes,
            size: self.size,
        }
    }

    fn reversed(&self) -> Elements {
        self.take(&reversed(&identity(self.len())))
    }

    fn sort_strings(&self, chars: Chars, kind: SortKind, descending: bool) -> Elements {
        let mut a = self.clone();
        // SAFETY: the vector has that many strings of that size.
        unsafe {
            strings::sort(
                a.bytes.as_mut_ptr(),
                self.len(),
                a.size,
                chars,
                kind,
                descending,
            )
        }
        .unwrap();
        a
    }

    fn argsort_strings(&self, chars: Chars, kind: SortKind, descending: bool) -> Vec<isize> {
        let (mut perm, n) = (identity(self.len()), self.len());
        let (keys, p) = (self.bytes.as_ptr(), perm.as_mut_ptr());
        // SAFETY: as above.
        unsafe { strings::argsort(keys, p, n, self.size, chars, kind, descending) }.unwrap();
        perm
    }

    /// Sorts with a comparison function for elements of type `T`.
    fn sort_by<T, E: Debug>(
        &self,
        kind: SortKind,
        mut cmp: impl FnMut(T, T) -> Result<Ordering, E>,
    ) -> Result<(Elements, Vec<isize>), SortError<E>> {
        assert_eq!(self.size, size_of::<T>());
        let (mut a, n) = (self.clone(), self.len());
        let mut perm = identity(n);
        // SAFETY: the comparison only gets pointers to elements.
        unsafe {
            let mut cmp = |x: *const u8, y: *const u8| {
                cmp(
                    x.cast::<T>().read_unaligned(),
                    y.cast::<T>().read_unaligned(),
                )
            };
            generic::sort(a.bytes.as_mut_ptr(), n, self.size, kind, &mut cmp)?;
            let (keys, p) = (self.bytes.as_ptr(), perm.as_mut_ptr());
            generic::argsort(keys, p, n, self.size, kind, &mut cmp)?;
        }
        Ok((a, perm))
    }
}

/// `chr(i)` appended to a common prefix.
fn strings_with_prefix() -> Vec<String> {
    (0..101u8)
        .map(|i| format!("aaaaaaaa{}", i as char))
        .collect()
}

// --- Sorting -----------------------------------------------------------------------------

#[test]
fn test_sort() {
    let nan = f64::NAN;
    let a = [nan, 1.0, 0.0];
    let re = [nan, nan, nan, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    let im = [nan, 1.0, 0.0, nan, nan, 1.0, 0.0, 1.0, 0.0];
    let z: Vec<c128> = re
        .iter()
        .zip(im)
        .map(|(&re, im)| c128::new(re, im))
        .collect();
    for kind in KINDS {
        assert_same(&np_sort(&a, kind, false), &reversed(&a), kind);
        assert_same(&np_sort(&z, kind, false), &reversed(&z), kind);
    }
}

fn check_range<T: Small>(range: core::ops::Range<i32>) {
    let a: Vec<T> = arange(range);
    let b = reversed(&a);
    for kind in KINDS {
        assert_same(&np_sort(&a, kind, false), &a, kind);
        assert_same(&np_sort(&b, kind, false), &a, kind);
    }
}

#[test]
fn test_sort_unsigned() {
    for_types!(check_range(0..101): u8 u16 u32 u64 f16 f32 f64);
}

#[test]
fn test_sort_signed() {
    for_types!(check_range(-50..51): i8 i16 i32 i64 f16 f32 f64);
}

#[test]
fn test_sort_complex() {
    fn check<T: SortKey + Debug>(new: impl Fn(i32, i32) -> T) {
        for real in [false, true] {
            let a: Vec<T> = (-50..51)
                .map(|x| if real { new(1, x) } else { new(x, 1) })
                .collect();
            for kind in KINDS {
                assert_same(&np_sort(&a, kind, false), &a, kind);
                assert_same(&np_sort(&reversed(&a), kind, false), &a, kind);
            }
        }
    }
    check(|re, im| c64::new(re as f32, im as f32));
    check(|re, im| c128::new(re.into(), im.into()));
}

#[test]
fn test_sort_string() {
    for chars in [Chars::Bytes, Chars::Ucs4, Chars::Ucs4Swapped] {
        let a = Elements::strings(&strings_with_prefix(), chars);
        for kind in KINDS {
            assert_eq!(a.sort_strings(chars, kind, false), a);
            assert_eq!(a.reversed().sort_strings(chars, kind, false), a);
        }
    }
}

/// Objects are pointers, which are sorted with a comparison function.
#[test]
fn test_sort_object() {
    let objects: Vec<Box<i32>> = (0..101).map(Box::new).collect();
    let pointers: Vec<[u8; size_of::<usize>()]> = objects
        .iter()
        .map(|x| core::ptr::from_ref::<i32>(x).addr().to_ne_bytes())
        .collect();
    let a = Elements::new(&pointers);
    let value = |p: usize| {
        objects
            .iter()
            .find(|x| core::ptr::from_ref::<i32>(x).addr() == p)
    };
    let cmp = |x: usize, y: usize| Ok::<_, ()>(value(x).cmp(&value(y)));
    for kind in KINDS {
        assert_eq!(a.sort_by(kind, cmp), Ok((a.clone(), identity(101))));
        let expected = (a.clone(), reversed(&identity(101)));
        assert_eq!(a.reversed().sort_by(kind, cmp), Ok(expected));
    }
}

#[test]
fn test_sort_structured() {
    let elements: Vec<[u8; 16]> = (0..101i64)
        .map(|i| {
            let mut x = [0; 16];
            x[..8].copy_from_slice(&(i as f64).to_ne_bytes());
            x[8..].copy_from_slice(&i.to_ne_bytes());
            x
        })
        .collect();
    let a = Elements::new(&elements);
    let cmp = |x: (f64, i64), y: (f64, i64)| Ok::<_, ()>(x.0.compare(&y.0).then(x.1.cmp(&y.1)));
    for kind in KINDS {
        assert_eq!(a.sort_by(kind, cmp), Ok((a.clone(), identity(101))));
        let expected = (a.clone(), reversed(&identity(101)));
        assert_eq!(a.reversed().sort_by(kind, cmp), Ok(expected));
    }
}

#[test]
fn test_sort_time() {
    check_range::<Datetime64>(0..101);
}

#[test]
fn test_sort_size_0() {
    for kind in KINDS {
        assert_eq!(np_sort::<f64>(&[], kind, false), []);
        assert_eq!(np_argsort::<f64>(&[], kind, false), []);
    }
}

/// Everything is less than everything else, which must not end in a crash.
#[test]
fn test_sort_bad_ordering() {
    let a = Elements::new(&[[0u8; 8]; 100]);
    for kind in KINDS {
        let (sorted, mut perm) = a
            .sort_by(kind, |_: u64, _: u64| Ok::<_, ()>(Ordering::Less))
            .unwrap();
        assert_eq!(sorted, a);
        perm.sort();
        assert_eq!(perm, identity(100));
    }
}

#[test]
fn test_void_sort() {
    let mut random = Random(0);
    for _ in 0..4 {
        let v: Vec<[u8; 4]> = (0..1000)
            .map(|_| (random.next() as u32).to_ne_bytes())
            .collect();
        let mut expected = v.clone();
        expected.sort();
        let sorted = Elements::new(&v).sort_strings(Chars::Bytes, SortKind::Quick, false);
        assert_eq!(sorted, Elements::new(&expected));
    }
}

#[test]
fn test_sort_raises() {
    let numbers: Vec<[u8; 8]> = [0u64, 77, 1].map(u64::to_ne_bytes).to_vec();
    let cmp = |x: u64, y: u64| {
        if x == 77 || y == 77 {
            Err("not comparable")
        } else {
            Ok(x.cmp(&y))
        }
    };
    for kind in KINDS {
        let error = SortError::Compare("not comparable");
        assert_eq!(Elements::new(&numbers).sort_by(kind, cmp), Err(error));
    }
}

/// Would take minutes with a plain quicksort.
#[test]
fn test_sort_degraded() {
    let mut d: Vec<i64> = (0..1_000_000).collect();
    let mut size = d.len();
    while size > 3 {
        d.swap(size / 2, size - 2);
        size -= 2;
    }
    let sorted: Vec<i64> = (0..1_000_000).collect();
    for kind in KINDS {
        assert!(np_sort(&d, kind, false) == sorted);
        assert!(take(&d, &np_argsort(&d, kind, false)) == sorted);
    }
}

fn check_argsort_of_range<T: Small>() {
    let a: Vec<T> = arange(0..101);
    for kind in KINDS {
        assert_eq!(np_argsort(&a, kind, false), identity(101));
        assert_eq!(
            np_argsort(&reversed(&a), kind, false),
            reversed(&identity(101))
        );
    }
}

#[test]
fn test_argsort() {
    for_types!(check_argsort_of_range(): i32 u32 f32 Datetime64);
    for real in [false, true] {
        let new = |x: i32| {
            if real {
                c128::new(x.into(), 1.0)
            } else {
                c128::new(1.0, x.into())
            }
        };
        let a: Vec<c128> = (0..101).map(new).collect();
        for kind in KINDS {
            assert_eq!(np_argsort(&a, kind, false), identity(101));
            assert_eq!(
                np_argsort(&reversed(&a), kind, false),
                reversed(&identity(101))
            );
        }
    }
    for chars in [Chars::Bytes, Chars::Ucs4] {
        let a = Elements::strings(&strings_with_prefix(), chars);
        for kind in KINDS {
            assert_eq!(a.argsort_strings(chars, kind, false), identity(101));
            assert_eq!(
                a.reversed().argsort_strings(chars, kind, false),
                reversed(&identity(101))
            );
        }
    }

    // check that stable argsorts are stable
    let r = identity(100);
    assert_eq!(np_argsort(&[0.0f64; 100], SortKind::Stable, false), r);
    assert_eq!(
        np_argsort(&[c128::new(0.0, 0.0); 100], SortKind::Stable, false),
        r
    );
    for chars in [Chars::Bytes, Chars::Ucs4] {
        let a = Elements::strings(&vec!["aaaaaaaaa".to_string(); 100], chars);
        assert_eq!(a.argsort_strings(chars, SortKind::Stable, false), r);
    }
}

// --- Descending sorts --------------------------------------------------------------------

/// Checks sorts of `a`, whose elements are distinct and in ascending order.
fn check_directions<T: SortKey + Debug>(a: &[T]) {
    let mut random = Random(0);
    let mut perm = identity(a.len());
    random.shuffle(&mut perm);
    let shuffled = take(a, &perm);
    let mut inverse = vec![0; a.len()];
    for (i, &p) in perm.iter().enumerate() {
        inverse[p as usize] = i as isize;
    }
    for kind in KINDS {
        for descending in DIRECTIONS {
            let order = if descending {
                reversed(&identity(a.len()))
            } else {
                identity(a.len())
            };
            let sorted = take(a, &order);
            assert_same(&np_sort(a, kind, descending), &sorted, kind);
            assert_same(&np_sort(&shuffled, kind, descending), &sorted, kind);
            assert_eq!(np_argsort(a, kind, descending), order);
            assert_eq!(
                np_argsort(&shuffled, kind, descending),
                take(&inverse, &order)
            );
        }
    }
}

/// Checks that every tenth element of `a`, which is replaced by `nan`, ends up at the end.
fn check_directions_with_nan<T: SortKey + Debug>(a: &[T], nan: T) {
    let mut a = a.to_vec();
    let numbers: Vec<T> = a
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 10 != 0)
        .map(|x| *x.1)
        .collect();
    a.iter_mut().step_by(10).for_each(|x| *x = nan);
    let nans = vec![nan; a.len() - numbers.len()];
    let mut shuffled = a.clone();
    Random(0).shuffle(&mut shuffled);
    for kind in KINDS {
        for descending in DIRECTIONS {
            let numbers = if descending {
                reversed(&numbers)
            } else {
                numbers.clone()
            };
            let expected = [numbers, nans.clone()].concat();
            for v in [&a, &shuffled] {
                assert_same(&np_sort(v, kind, descending), &expected, kind);
                assert_same(&take(v, &np_argsort(v, kind, descending)), &expected, kind);
            }
        }
    }
}

fn check_descending<T: Small>(range: core::ops::Range<i32>) {
    check_directions::<T>(&arange(range));
}

/// `test_argsort_descending_signed` as well, and likewise below.
#[test]
fn test_sort_descending_signed() {
    for_types!(check_descending(-51..50): i8 i16 i32 i64);
}

#[test]
fn test_sort_descending_unsigned() {
    for_types!(check_descending(0..101): u8 u16 u32 u64);
}

#[test]
fn test_sort_descending_floats() {
    for_types!(check_descending(-50..51): f16 f32 f64);
    check_directions_with_nan::<f16>(&arange(-50..51), f16::NAN);
    check_directions_with_nan::<f32>(&arange(-50..51), f32::NAN);
    check_directions_with_nan::<f64>(&arange(-50..51), f64::NAN);
}

#[test]
fn test_sort_descending_complex() {
    for_types!(check_descending(-50..51): c64 c128);
    check_directions_with_nan::<c64>(&arange(-50..51), c64::new(f32::NAN, f32::NAN));
    check_directions_with_nan::<c128>(&arange(-50..51), c128::new(f64::NAN, f64::NAN));
}

/// NaN are sorted to the end in lexicographic order: no NaN, then those with only the
/// imaginary part NaN, those with only the real part NaN, and at last both.
#[test]
fn test_sort_descending_complex_lexorder() {
    fn check<T: SortKey + Debug>(new: impl Fn(f64, f64) -> T, parts: impl Fn(T) -> (f64, f64)) {
        let x = |i: i32| f64::from(i % 25);
        let mut a: Vec<T> = Vec::new();
        a.extend((0..100).map(|i| new(x(i), x(i))));
        a.extend((0..100).map(|i| new(x(i), f64::NAN)));
        a.extend((0..100).map(|i| new(f64::NAN, x(i))));
        a.extend((0..100).map(|_| new(f64::NAN, f64::NAN)));
        for seed in [0, 1] {
            Random(seed).shuffle(&mut a);
            for kind in KINDS {
                for descending in DIRECTIONS {
                    let b: Vec<(f64, f64)> = np_sort(&a, kind, descending)
                        .into_iter()
                        .map(&parts)
                        .collect();
                    for (i, (re, im)) in b.iter().enumerate() {
                        assert_eq!(re.is_nan(), i >= 200);
                        assert_eq!(im.is_nan(), (100..200).contains(&i) || i >= 300);
                    }
                    let in_order = |x: f64, y: f64| if descending { x >= y } else { x <= y };
                    assert!(b[..100].windows(2).all(|w| {
                        in_order(w[0].0, w[1].0) && (w[0].0 != w[1].0 || in_order(w[0].1, w[1].1))
                    }));
                }
            }
        }
    }
    check(
        |re, im| c64::new(re as f32, im as f32),
        |z| (z.re.into(), z.im.into()),
    );
    check(c128::new, |z| (z.re, z.im));
}

#[test]
fn test_sort_descending_datetime() {
    check_descending::<Datetime64>(0..101);
    check_directions_with_nan::<Datetime64>(&arange(0..101), Datetime64::NAT);
}

#[test]
fn test_sort_descending_string() {
    let text: Vec<String> = (0..101).map(|i| format!("{i:03}")).collect();
    let mut perm = identity(101);
    Random(0).shuffle(&mut perm);
    let mut inverse = vec![0; 101];
    for (i, &p) in perm.iter().enumerate() {
        inverse[p as usize] = i as isize;
    }
    for chars in [Chars::Bytes, Chars::Ucs4, Chars::Ucs4Swapped] {
        let a = Elements::strings(&text, chars);
        for kind in KINDS {
            for descending in DIRECTIONS {
                let sorted = if descending { a.reversed() } else { a.clone() };
                let order = if descending {
                    reversed(&identity(101))
                } else {
                    identity(101)
                };
                assert_eq!(a.sort_strings(chars, kind, descending), sorted);
                assert_eq!(a.take(&perm).sort_strings(chars, kind, descending), sorted);
                assert_eq!(a.argsort_strings(chars, kind, descending), order);
                let found = a.take(&perm).argsort_strings(chars, kind, descending);
                assert_eq!(found, take(&inverse, &order));
            }
        }
    }
}

#[test]
fn test_argsort_stable_bool_int_duplicates() {
    fn check<T: SortKey + Debug>(values: &[T]) {
        let a = [values, values].concat();
        let n = values.len() as isize;
        for descending in DIRECTIONS {
            let one = if descending {
                reversed(&identity(values.len()))
            } else {
                identity(values.len())
            };
            let expected: Vec<isize> = one.iter().flat_map(|&i| [i, i + n]).collect();
            assert_eq!(np_argsort(&a, SortKind::Stable, descending), expected);
            assert_same(
                &np_sort(&a, SortKind::Stable, descending),
                &take(&a, &expected),
                values,
            );
        }
    }
    check(&[false, true]);
    check(&[i8::MIN, 1, i8::MAX]);
    check(&[u8::MIN, 1, u8::MAX]);
    check(&[i16::MIN, 1, i16::MAX]);
    check(&[u16::MIN, 1, u16::MAX]);
    check(&[i32::MIN, 1, i32::MAX]);
    check(&[u32::MIN, 1, u32::MAX]);
    check(&[i64::MIN, 1, i64::MAX]);
    check(&[u64::MIN, 1, u64::MAX]);
}

// --- Searching ---------------------------------------------------------------------------

#[test]
fn test_searchsorted_floats() {
    fn check<T: SortKey>(a: &[T]) {
        assert_eq!(np_searchsorted(a, a, Side::Left), [0, 1, 2]);
        assert_eq!(np_searchsorted(a, a, Side::Right), [1, 2, 3]);
        assert_eq!(np_searchsorted(a, &a[2..], Side::Left), [2]);
    }
    check(&[f16::ZERO, f16::ONE, f16::NAN]);
    check(&[0.0, 1.0, f32::NAN]);
    check(&[0.0, 1.0, f64::NAN]);
}

#[test]
fn test_searchsorted_complex() {
    let nan = f64::NAN;
    let re = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, nan, nan, nan];
    let im = [0.0, 1.0, 0.0, 1.0, nan, nan, 0.0, 1.0, nan];
    let a: Vec<c128> = re
        .iter()
        .zip(im)
        .map(|(&re, im)| c128::new(re, im))
        .collect();
    assert_eq!(np_searchsorted(&a, &a, Side::Left), identity(9));
    assert_eq!(
        np_searchsorted(&a, &a, Side::Right),
        [1, 2, 3, 4, 5, 6, 7, 8, 9]
    );
    assert_eq!(np_searchsorted(&[0i32, 128], &[128], Side::Left), [1]);
}

#[test]
fn test_searchsorted_n_elements() {
    let keys = [0.0, 1.0, 2.0];
    for (n, left, right) in [
        (0, [0, 0, 0], [0, 0, 0]),
        (1, [0, 0, 1], [0, 1, 1]),
        (2, [0, 0, 2], [0, 2, 2]),
    ] {
        let a = vec![1.0f64; n];
        assert_eq!(np_searchsorted(&a, &keys, Side::Left), left);
        assert_eq!(np_searchsorted(&a, &keys, Side::Right), right);
    }
}

/// `n` numbers at an odd address. Returns the memory and the view.
fn unaligned(v: &[i64]) -> (Vec<u8>, View) {
    let mut memory = vec![0u8; 8 * v.len() + 1];
    let offset = (memory.as_ptr().addr() + 1) % 2;
    for (to, x) in memory[offset..].chunks_mut(8).zip(v) {
        to.copy_from_slice(&x.to_ne_bytes());
    }
    let ptr = memory[offset..].as_ptr();
    (
        memory,
        View {
            ptr,
            len: v.len(),
            stride: 8,
        },
    )
}

#[test]
fn test_searchsorted_unaligned_array() {
    let a: Vec<i64> = arange(0..10);
    let (_memory, odd) = unaligned(&a);
    let next: Vec<isize> = (1..11).collect();
    for (array, keys) in [(odd, View::new(&a)), (View::new(&a), odd), (odd, odd)] {
        // SAFETY: these are views of numbers of that type.
        unsafe {
            assert_eq!(
                search_view::<i64>(array, keys, Side::Left, None).unwrap(),
                identity(10)
            );
            assert_eq!(
                search_view::<i64>(array, keys, Side::Right, None).unwrap(),
                next
            );
        }
    }
}

#[test]
fn test_searchsorted_resetting() {
    let a = [0i64, 1, 2, 3, 4];
    assert_eq!(np_searchsorted(&a, &[6, 5, 4], Side::Left), [5, 5, 4]);
    assert_eq!(np_searchsorted(&a, &[6, 5, 4], Side::Right), [5, 5, 5]);
}

fn check_search<T: Small>(n: i32) {
    let a: Vec<T> = arange(0..n);
    let next: Vec<isize> = (1..=n as isize).collect();
    assert_eq!(np_searchsorted(&a, &a, Side::Left), identity(n as usize));
    assert_eq!(np_searchsorted(&a, &a, Side::Right), next);
    assert_eq!(np_searchsorted(&[], &a, Side::Left), vec![0; n as usize]);
    assert_eq!(np_searchsorted(&a, &[], Side::Left), []);
}

#[test]
fn test_searchsorted_type_specific() {
    for_types!(check_search(5): i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64 c64 c128 Datetime64);
    check_search::<bool>(2);
}

/// Long strings that differ near the end.
#[test]
fn test_searchsorted_unicode() {
    let text: Vec<String> = [
        185, 186, 187, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199,
    ]
    .iter()
    .map(|i| format!("P:\\20x_dapi_cy3\\20x_dapi_cy3_20100{i}_1"))
    .collect();
    for chars in [Chars::Bytes, Chars::Ucs4, Chars::Ucs4Swapped] {
        let a = Elements::strings(&text, chars);
        let (n, size, stride) = (a.len() as isize, a.size, a.size as isize);
        for (side, first) in [(Side::Left, 0), (Side::Right, 1)] {
            let mut found = vec![-1isize; text.len()];
            let (p, ret) = (a.bytes.as_ptr(), found.as_mut_ptr().cast());
            // SAFETY: the lengths and strides are those of the vectors.
            unsafe {
                strings::searchsorted(p, p, ret, n, n, stride, stride, INDEX, size, chars, side)
            };
            assert_eq!(found, (first..first + n).collect::<Vec<_>>());
        }
    }
}

#[test]
fn test_searchsorted_with_invalid_sorter() {
    let a = [5i64, 2, 1, 3, 4];
    for (key, sorter) in [
        (4, [0, 1, 2, 3, 5]),
        (0, [-1, 0, 1, 2, 3]),
        (0, [4, 0, -1, 2, 3]),
    ] {
        let found = np_searchsorted_with_sorter(&a, &[key], Side::Left, &sorter);
        assert_eq!(found, Err(IndexOutOfRange));
    }
    assert_eq!(IndexOutOfRange.to_string(), "Sorter index out of range.");
}

#[test]
fn test_searchsorted_with_sorter() {
    let mut random = Random(0);
    let a: Vec<f64> = (0..300).map(|_| random.centered() + 0.5).collect();
    let s = np_argsort(&a, SortKind::Quick, false);
    let k: Vec<f64> = (0..20).map(|i| f64::from(i) / 19.0).collect();
    let found = np_searchsorted(&np_sort(&a, SortKind::Quick, false), &k, Side::Left);
    assert_eq!(
        np_searchsorted_with_sorter(&a, &k, Side::Left, &s),
        Ok(found)
    );

    let a = [0i64, 1, 2, 3, 5].repeat(20);
    let s = np_argsort(&a, SortKind::Quick, false);
    let found = |side| np_searchsorted_with_sorter(&a, &a[..5], side, &s).unwrap();
    assert_eq!(found(Side::Left), [0, 20, 40, 60, 80]);
    assert_eq!(found(Side::Right), [20, 40, 60, 80, 100]);

    // searching an unaligned array, and for unaligned keys
    let mut a: Vec<i64> = arange(0..10);
    let keys = a.clone();
    let (_memory, odd_keys) = unaligned(&keys);
    let next: Vec<isize> = (1..11).collect();
    random.shuffle(&mut a);
    let s = np_argsort(&a, SortKind::Quick, false);
    let (_memory, odd) = unaligned(&a);
    for (array, keys) in [(odd, View::new(&keys)), (View::new(&a), odd_keys)] {
        // SAFETY: these are views of numbers of that type.
        unsafe {
            let search = |side| search_view::<i64>(array, keys, side, Some(View::new(&s)));
            assert_eq!(search(Side::Left).unwrap(), identity(10));
            assert_eq!(search(Side::Right).unwrap(), next);
        }
    }

    fn check<T: Small>() {
        let a = [3, 4, 1, 2, 0].map(T::small);
        let s = [4, 2, 3, 0, 1];
        let found = |keys: &[T], side| np_searchsorted_with_sorter(&a, keys, side, &s).unwrap();
        assert_eq!(found(&a, Side::Left), [3, 4, 1, 2, 0]);
        assert_eq!(found(&a, Side::Right), [4, 5, 2, 3, 1]);
        assert_eq!(found(&[], Side::Left), []);
        assert_eq!(
            np_searchsorted_with_sorter(&[], &a, Side::Left, &[]),
            Ok(vec![0; 5])
        );
    }
    for_types!(check(): i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64 c64 c128 Datetime64);
    let found = |side| np_searchsorted_with_sorter(&[true, false], &[true, false], side, &[1, 0]);
    assert_eq!(found(Side::Left).unwrap(), [1, 0]);
    assert_eq!(found(Side::Right).unwrap(), [2, 1]);

    // a sorter that is not contiguous
    let a = [3i64, 4, 1, 2, 0];
    let s = [4isize, -1, 2, -1, 3, -1, 0, -1, 1, -1];
    let sorter = View {
        ptr: s.as_ptr().cast(),
        len: 5,
        stride: 2 * INDEX,
    };
    // SAFETY: these are views of numbers of that type.
    unsafe {
        let search = |side| search_view::<i64>(View::new(&a), View::new(&a), side, Some(sorter));
        assert_eq!(search(Side::Left).unwrap(), [3, 4, 1, 2, 0]);
        assert_eq!(search(Side::Right).unwrap(), [4, 5, 2, 3, 1]);
    }
}

// --- Partitioning ------------------------------------------------------------------------

/// `assert_partitioned`, for both `partition` and `argpartition`.
#[track_caller]
fn check_partition<T: SortKey + Debug>(d: &[T], kth: &[isize]) {
    let sorted = np_sort(d, SortKind::Stable, false);
    for p in [np_partition(d, kth), take(d, &np_argpartition(d, kth))] {
        assert_same(&np_sort(&p, SortKind::Stable, false), &sorted, kth);
        for k in prepare_kth(kth, d.len()).unwrap() {
            assert!(
                !p[k].less(&sorted[k]) && !sorted[k].less(&p[k]),
                "{kth:?} {p:?}"
            );
            assert!(p[..k].iter().all(|x| !p[k].less(x)), "{kth:?} {p:?}");
            assert!(p[k..].iter().all(|x| !x.less(&p[k])), "{kth:?} {p:?}");
        }
    }
}

#[test]
fn test_partition() {
    assert_eq!(np_partition::<f64>(&[], &[]), []);
    check_partition(&[1.0f64], &[0]);
    let short: [&[i64]; 11] = [
        &[2, 1],
        &[1, 2],
        &[1, 1],
        &[3, 2, 1],
        &[1, 2, 3],
        &[2, 1, 3],
        &[2, 3, 1],
        &[1, 1, 1],
        &[1, 2, 2],
        &[2, 2, 1],
        &[1, 2, 1],
    ];
    for r in short {
        for k in 0..r.len() as isize {
            check_partition(r, &[k]);
        }
        let mut d = r.to_vec();
        for i in 0..d.len() {
            partition(&mut d[i..], &[0]);
        }
        assert_eq!(d, np_sort(r, SortKind::Quick, false));
    }
    check_partition(&[1.0f64; 50], &[0]);

    // sorted
    let d: Vec<i64> = arange(0..49);
    check_partition(&d, &[5]);
    check_partition(&d, &[15]);

    // rsorted
    let d: Vec<i64> = reversed(&arange(0..47));
    check_partition(&d, &[6]);
    check_partition(&d, &[16]);
    assert_eq!(np_partition(&d, &[-6]), np_partition(&d, &[41]));
    assert_eq!(np_partition(&d, &[-16]), np_partition(&d, &[31]));
    check_partition(&d, &[-6]);

    // median of 3 killer, O(n^2) on pure median 3 pivot quickselect
    // exercises the median of median of 5 code used to keep O(n)
    for (n, roll) in [(1_000_000, 500_000), (1_000_001, 500_001)] {
        let mut x: Vec<i64> = (0..n).collect();
        x.rotate_right(roll);
        let mid = n / 2 + 1;
        assert_eq!(np_partition(&x, &[mid as isize])[mid as usize], mid);
    }

    // max
    let mut d = [1.0f64; 10];
    d[1] = 4.0;
    for p in [
        np_partition(&d, &[2, -1]),
        take(&d, &np_argpartition(&d, &[2, -1])),
    ] {
        assert_eq!((p[2], p[9]), (1.0, 4.0));
    }
    d[1] = f64::NAN;
    assert!(np_partition(&d, &[2, -1])[9].is_nan());
    assert!(d[np_argpartition(&d, &[2, -1])[9] as usize].is_nan());

    // equal elements
    let mut d: Vec<i64> = (0..47).map(|x| x % 7).collect();
    Random(0).shuffle(&mut d);
    for i in 0..47 {
        check_partition(&d, &[i]);
    }
    let sorted = np_sort(&d, SortKind::Quick, false);
    for i in 0..47 {
        partition(&mut d[i..], &[0]);
    }
    assert_eq!(d, sorted);

    let mut d = vec![0i64, 1, 2, 3, 4, 5];
    d.extend([7; 16]);
    d.push(9);
    check_partition(&d, &[0, 3, 19, 20]);

    fn check<T: Small>(seed: u64) {
        for s in [9, 16] {
            let mut d: Vec<T> = arange(0..s);
            Random(seed).shuffle(&mut d);
            for i in 0..s {
                check_partition(&d, &[i as isize]);
            }
        }
    }
    for_types!(check(1): i32 f32 c64);
}

#[test]
fn test_partition_iterative() {
    let kth = [0, 1, 2, 429, 231];
    assert_eq!(
        prepare_kth(&kth, 17).unwrap_err().to_string(),
        "kth(=429) out of bounds (17)"
    );

    let d = [3i64, 4, 2, 1];
    check_partition(&d, &[0, 3]);
    let p = np_partition(&d, &[0, 3]);
    assert_eq!(p, np_partition(&d, &[-3, -1]));
    assert_eq!(p, take(&d, &np_argpartition(&d, &[-3, -1])));

    let mut random = Random(0);
    let mut d: Vec<i64> = arange(0..17);
    random.shuffle(&mut d);
    let all: Vec<isize> = identity(17);
    assert_eq!(np_partition(&d, &all), arange::<i64>(0..17));
    assert_eq!(take(&d, &np_argpartition(&d, &all)), arange::<i64>(0..17));

    // test unsorted kth
    let mut keys = [1, 3, 8, -2];
    check_partition(&d, &keys);
    let p = np_partition(&d, &keys);
    random.shuffle(&mut keys);
    assert_eq!(np_partition(&d, &keys), p);
    assert_eq!(take(&d, &np_argpartition(&d, &keys)), p);

    // equal kth
    let d: Vec<i64> = reversed(&arange(0..20));
    check_partition(&d, &[5; 4]);
    check_partition(&d, &[5, 5, 5, 5, 6, 13]);
}

/// Elements with a comparison function, and strings.
#[test]
fn test_partition_cdtype() {
    let people = [
        ("Galahad", 1.7, 38),
        ("Arthur", 1.8, 41),
        ("Lancelot", 1.9, 38),
    ];
    let elements: Vec<[u8; 22]> = people
        .iter()
        .map(|(name, height, age)| {
            let mut x = [0; 22];
            x[..name.len()].copy_from_slice(name.as_bytes());
            x[10..18].copy_from_slice(&f64::to_le_bytes(*height));
            x[18..].copy_from_slice(&i32::to_le_bytes(*age));
            x
        })
        .collect();
    let cmp = |x: *const u8, y: *const u8| {
        // SAFETY: only called with elements of the vector.
        let [x, y] = unsafe { [x.cast::<[u8; 22]>().read(), y.cast::<[u8; 22]>().read()] };
        let age = |x: [u8; 22]| i32::from_le_bytes(x[18..].try_into().unwrap());
        let height = |x: [u8; 22]| f64::from_le_bytes(x[10..18].try_into().unwrap());
        Ok::<_, ()>(age(x).cmp(&age(y)).then(height(x).compare(&height(y))))
    };
    let expected = [elements[0], elements[2], elements[1]];
    let mut d = elements.clone();
    let mut perm = identity(3);
    // SAFETY: the vector has three elements.
    unsafe {
        generic::partition(d.as_mut_ptr().cast(), 3, 22, cmp).unwrap();
        generic::argpartition(elements.as_ptr().cast(), perm.as_mut_ptr(), 3, 22, cmp).unwrap();
    }
    assert_eq!(d, expected);
    assert_eq!(take(&elements, &perm), expected);

    let names = ["Galahad", "Arthur", "zebra", "Lancelot"].map(String::from);
    for chars in [Chars::Bytes, Chars::Ucs4] {
        let d = Elements::strings(&names, chars);
        let mut p = d.clone();
        let mut perm = identity(4);
        // SAFETY: there are four strings.
        unsafe {
            strings::partition(p.bytes.as_mut_ptr(), 4, d.size, chars).unwrap();
            let keys = d.bytes.as_ptr();
            strings::argpartition(keys, perm.as_mut_ptr(), 4, d.size, chars).unwrap();
        }
        assert_eq!(perm, [1, 0, 3, 2]);
        assert_eq!(p, d.take(&perm));
    }
}

#[test]
fn test_partition_fuzz() {
    let mut random = Random(0);
    for j in 10..30 {
        for i in 1..j - 2 {
            let mut d: Vec<i64> = (0..j).collect();
            random.shuffle(&mut d);
            let modulus = 2 + random.below(28) as i64;
            d.iter_mut().for_each(|x| *x %= modulus);
            let index = random.below(d.len()) as isize;
            check_partition(&d, &[0, index, i as isize, i as isize + 1]);
        }
    }
}

#[test]
fn test_argpartition_gh5524() {
    check_partition(&[6i64, 7, 3, 2, 9, 0], &[1]);
}

/// `test_argpartition_out_of_range` too.
#[test]
fn test_partition_out_of_range() {
    for (kth, shown) in [(10, 10), (-11, -1)] {
        let error = prepare_kth(&[kth], 10).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("kth(={shown}) out of bounds (10)")
        );
    }
}

/// `test_empty_argpartition` too.
#[test]
fn test_empty_partition() {
    let a = [0i64, 2, 4, 6, 8, 10];
    assert_eq!(np_partition(&a, &[]), a);
    assert_eq!(np_argpartition(&a, &[]), identity(6));
}

// --- Sorting by several keys -------------------------------------------------------------

/// `np.lexsort((b, a))`
fn lexsort2<B: SortKey, A: SortKey>(b: &[B], a: &[A]) -> Vec<isize> {
    let mut perm = vec![-1; a.len()];
    lexsort::start(&mut perm);
    lexsort::by_key(b, &mut perm).unwrap();
    lexsort::by_key(a, &mut perm).unwrap();
    perm
}

#[test]
fn test_lexsort_basic() {
    fn check<T: Small>() {
        let a = [1, 2, 1, 3, 1, 5].map(T::small);
        let b = [0, 4, 5, 6, 2, 3].map(T::small);
        let expected = [0, 4, 2, 1, 3, 5];
        assert_eq!(lexsort2(&b, &a), expected);
        assert_same(
            &take(&a, &expected),
            &np_sort(&a, SortKind::Quick, false),
            "sorted",
        );
    }
    for_types!(check(): u8 u16 u32 u64 i8 i16 i32 i64 f16 f32 f64);
}

#[test]
fn test_lexsort_mixed() {
    let b = [0, 4, 5, 6, 2, 3].map(Datetime64);
    assert_eq!(lexsort2(&b, &[1i64, 2, 1, 3, 1, 5]), [0, 4, 2, 1, 3, 5]);
}

#[test]
fn test_lexsort_datetime() {
    let (a, b) = ([0, 0, 0].map(Datetime64), [2, 1, 0].map(Datetime64));
    assert_eq!(lexsort2(&b, &a), [2, 1, 0]);
}

#[test]
fn test_lexsort_strings() {
    for chars in [Chars::Bytes, Chars::Ucs4] {
        let surnames = Elements::strings(&["Hertz", "Galilei", "Hertz"].map(String::from), chars);
        let first_names =
            Elements::strings(&["Heinrich", "Galileo", "Gustav"].map(String::from), chars);
        let mut perm = [0; 3];
        lexsort::start(&mut perm);
        for key in [first_names, surnames] {
            let (p, stride) = (key.bytes.as_ptr(), key.size as isize);
            let order = lexsort::ByteOrder::Native;
            // SAFETY: there are three strings.
            unsafe {
                lexsort::by_string(p, stride, key.size, chars != Chars::Bytes, order, &mut perm)
            }
            .unwrap();
        }
        assert_eq!(perm, [1, 2, 0]);
    }
}

// --- Vectorised sorts --------------------------------------------------------------------

/// Quicksort against heapsort for all short lengths, which take different paths through the
/// vector code.
#[test]
fn test_sort_float() {
    fn check<T: SortKey + Debug>(from: impl Fn(f64) -> T) {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let mut random = Random(42);
        for n in 1..512 {
            let mut test = |mut v: Vec<f64>, replacement: f64, count: usize| {
                for _ in 0..count {
                    v[random.below(n)] = replacement;
                }
                let v: Vec<T> = v.into_iter().map(&from).collect();
                let quick = np_sort(&v, SortKind::Quick, false);
                assert_same(&quick, &np_sort(&v, SortKind::Heap, false), n);
            };
            let mut numbers = Random(n as u64);
            test((0..n).map(|_| numbers.centered()).collect(), nan, 3);
            test(vec![inf; n], -1.0, 5);
            test(vec![-inf; n], 1.0, 5);
            test(vec![inf; n], -inf, n / 2);
        }
    }
    check(f16::from_f64);
    check(|x| x as f32);
    check(|x| x);
}

#[test]
fn test_sort_float16() {
    let mut data: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
    Random(0).shuffle(&mut data);
    // Zeros have to be equal, but not to have the same signs.
    let sorted = |kind| -> Vec<f16> {
        let unsigned = |x: f16| if x.is_zero() { f16::ZERO } else { x };
        np_sort(&data, kind, false)
            .into_iter()
            .map(unsigned)
            .collect()
    };
    assert_same(
        &sorted(SortKind::Quick),
        &sorted(SortKind::Heap),
        "all numbers",
    );
}

macro_rules! random_integers {
    ($random:expr, $n:expr, $t:ty) => {
        (0..$n).map(|_| $random.next() as $t).collect::<Vec<$t>>()
    };
}

/// Random data with the largest and smallest numbers sprinkled in. `test_sort_uint` too.
#[test]
fn test_sort_int() {
    macro_rules! check {
        ($($t:ty)*) => {$(
            let mut random = Random(size_of::<$t>() as u64);
            for n in (1..512).chain([2047]) {
                let mut v = random_integers!(random, n, $t);
                for _ in 0..10 {
                    v[random.below(n)] = <$t>::MIN;
                    v[random.below(n)] = <$t>::MAX;
                }
                let quick = np_sort(&v, SortKind::Quick, false);
                assert_eq!(quick, np_sort(&v, SortKind::Heap, false));
            }
        )*};
    }
    check!(i16 u16 i32 u32 i64 u64);
}

#[track_caller]
fn assert_arg_sorted<T: SortKey>(v: &[T]) {
    let perm = np_argsort(v, SortKind::Quick, false);
    assert!(
        perm.windows(2)
            .all(|w| !v[w[1] as usize].less(&v[w[0] as usize]))
    );
    let mut all = perm.clone();
    all.sort();
    assert_eq!(all, identity(v.len()));
}

#[test]
fn test_argsort_float() {
    let mut random = Random(116_112);
    for n in 1..512 {
        // NaN prevent the use of the vector code.
        let mut v: Vec<f64> = (0..n).map(|_| random.centered()).collect();
        for _ in 0..3 {
            v[random.below(n)] = f64::NAN;
        }
        assert_arg_sorted(&v);
        assert_arg_sorted(&v.iter().map(|&x| x as f32).collect::<Vec<_>>());
        // infinity at the end, see https://github.com/intel/x86-simd-sort/pull/39
        let mut v: Vec<f64> = (0..n).map(|_| random.centered()).collect();
        v[n - 1] = f64::INFINITY;
        assert_arg_sorted(&v);
        assert_arg_sorted(&v.iter().map(|&x| x as f32).collect::<Vec<_>>());
    }
}

#[test]
fn test_argsort_int() {
    macro_rules! check {
        ($($t:ty)*) => {$(
            let mut random = Random(1_100_710_816);
            for n in 2..512 {
                let mut v = random_integers!(random, n, $t);
                let i = random.below(n);
                v[i] = <$t>::MIN;
                v[(i + 1 + random.below(n - 1)) % n] = <$t>::MAX;
                assert_arg_sorted(&v);
                let mut v = random_integers!(random, n, $t);
                v[n - 1] = <$t>::MAX;
                assert_arg_sorted(&v);
            }
        )*};
    }
    check!(i32 u32 i64 u64);
}

#[test]
fn test_sort_largearrays() {
    let mut random = Random(1_100_710_816);
    let v: Vec<f64> = (0..1_000_000).map(|_| random.centered()).collect();
    assert!(np_sort(&v, SortKind::Quick, false).is_sorted());
    assert_arg_sorted(&v);
    let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    assert!(np_sort(&v, SortKind::Quick, false).is_sorted());
    assert_arg_sorted(&v);
    let v: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    assert!(np_sort(&v, SortKind::Quick, false).is_sorted());
}

// --- Datetimes ---------------------------------------------------------------------------

#[test]
fn test_datetime_nat_argsort_stability() {
    for size in [3, 21, 217, 1000] {
        let v = vec![Datetime64::NAT; size];
        for descending in DIRECTIONS {
            assert_eq!(np_argsort(&v, SortKind::Stable, descending), identity(size));
        }
    }
}

#[test]
fn test_datetime_timedelta_sort_nat() {
    let nat = i64::MIN;
    let cases: [(&[i64], &[i64]); 5] = [
        (&[nat, 1, 2, 3], &[1, 2, 3, nat]),
        (&[nat, 9, nat, -707], &[-707, 9, nat, nat]),
        (&[1, -2, 3, nat], &[-2, 1, 3, nat]),
        (&[51, -220, nat], &[-220, 51, nat]),
        (&[-17, nat, -90], &[-90, -17, nat]),
    ];
    for (v, expected) in cases {
        let v: Vec<Datetime64> = v.iter().copied().map(Datetime64).collect();
        for kind in KINDS {
            let sorted: Vec<i64> = np_sort(&v, kind, false).iter().map(|x| x.0).collect();
            assert_eq!(sorted, expected);
        }
    }
}
