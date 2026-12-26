//! Numbers, booleans and times (`*_compare`, `*_nonzero`, `*_argmax`, `*_argmin` of
//! `arraytypes.c.src`).

use std::cmp::Ordering;
use std::sync::LazyLock;

use super::vector::{self, Loops};
use crate::dtype::DType;
use crate::element::{Complex, Element, f16};
use crate::error::Result;

/// What makes an element an extremum. The search for a minimum uses keys in
/// reverse order, so that there is only one search.
pub(super) trait Key: Copy + 'static {
    /// Does this key replace `best`, which is not final?
    fn beats(self, best: Self) -> bool;
    /// NaN: the search ends here.
    fn is_final(self) -> bool;
    /// Is this the key that was found, which is not final, up to equivalent ones?
    fn is(self, found: Self) -> bool;
    /// The best key of the `n >= L` keys that `key` returns, computed with vectors of
    /// `L` lanes if the compiler does not find a way by itself.
    fn best<const L: usize>(n: usize, key: impl Fn(usize) -> Self) -> Self;
}

/// Element types with a fixed size and no references.
pub(super) trait Number: Copy + 'static {
    type Key: Key;
    /// Does the vector version of the argmax search pay off?
    const VECTOR: bool = true;

    /// # Safety
    /// `p` must be readable for the size of the type.
    unsafe fn load(p: *const u8) -> Self;
    fn swap(self) -> Self;
    fn truth(self) -> bool;
    /// `==`
    fn equals(self, other: Self) -> bool;
    fn order(self, other: Self) -> Ordering;
    fn max_key(self) -> Self::Key;
    fn min_key(self) -> Self::Key;
    /// The loops for this type, compiled for the CPU in use.
    fn loops() -> &'static Loops;

    #[inline(always)]
    fn key<const MIN: bool>(self) -> Self::Key {
        if MIN { self.min_key() } else { self.max_key() }
    }
}

macro_rules! loops {
    ($t:ty) => {
        fn loops() -> &'static Loops {
            static LOOPS: LazyLock<Loops> = LazyLock::new(Loops::new::<$t>);
            &LOOPS
        }
    };
}

/// The largest of `n >= L` keys.
///
/// The loops over the lanes are kept short and free of branches: only then does the
/// compiler turn each into a few vector instructions.
#[inline(always)]
fn lanes<K: Copy, const L: usize>(
    n: usize,
    lowest: K,
    max: impl Fn(K, K) -> K,
    key: impl Fn(usize) -> K,
) -> K {
    debug_assert!(n >= L);
    let mut lanes = [lowest; L];
    let mut i = 0;
    while i < n {
        // The last lanes may overlap others, which makes no difference.
        i = i.min(n - L);
        for (k, best) in lanes.iter_mut().enumerate() {
            *best = max(*best, key(i + k));
        }
        i += L;
    }
    // Halving stays with vectors; lane by lane would take longer than a block.
    let mut w = L;
    while w > 1 {
        w /= 2;
        let (low, high) = lanes.split_at_mut(w);
        for (best, &x) in low.iter_mut().zip(&*high) {
            *best = max(*best, x);
        }
    }
    lanes[0]
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Key for $t {
            #[inline(always)]
            fn beats(self, best: $t) -> bool { self > best }
            #[inline(always)]
            fn is_final(self) -> bool { false }
            #[inline(always)]
            fn is(self, found: $t) -> bool { self == found }
            #[inline(always)]
            fn best<const L: usize>(n: usize, key: impl Fn(usize) -> $t) -> $t {
                let whole = (0..n / L * L).fold(key(0), |best, i| best.max(key(i)));
                (n - L..n).fold(whole, |best, i| best.max(key(i)))
            }
        }
        impl Number for $t {
            type Key = $t;
            #[inline(always)]
            unsafe fn load(p: *const u8) -> $t { unsafe { <$t>::read(p) } }
            #[inline(always)]
            fn swap(self) -> $t { self.swap_bytes() }
            #[inline(always)]
            fn truth(self) -> bool { self != 0 }
            #[inline(always)]
            fn equals(self, other: $t) -> bool { self == other }
            #[inline(always)]
            fn order(self, other: $t) -> Ordering { self.cmp(&other) }
            #[inline(always)]
            fn max_key(self) -> $t { self }
            #[inline(always)]
            fn min_key(self) -> $t { !self }
            loops!($t);
        }
    )*};
}
integers!(i8, u8, i16, u16, i32, u32, i64, u64);

/// `a < b` with NaN last.
#[inline(always)]
fn less<F: PartialOrd>(a: F, b: F) -> bool {
    #[allow(clippy::eq_op)]
    let nan = |x: &F| x != x;
    a < b || (nan(&b) && !nan(&a))
}
#[inline(always)]
fn float_order<F: PartialOrd + Copy>(a: F, b: F) -> Ordering {
    if less(a, b) {
        Ordering::Less
    } else if less(b, a) {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Order of complex numbers: `[R + Rj, R + nanj, nan + Rj, nan + nanj]`, those with
/// NaN in the same places by the parts that are numbers.
fn complex_order<F: PartialOrd + Copy>(a: Complex<F>, b: Complex<F>) -> Ordering {
    #[allow(clippy::eq_op)]
    let nan = |x: F| x != x;
    if a.re < b.re {
        if nan(a.im) && !nan(b.im) { Ordering::Greater } else { Ordering::Less }
    } else if b.re < a.re {
        if nan(b.im) && !nan(a.im) { Ordering::Less } else { Ordering::Greater }
    } else if a.re == b.re || (nan(a.re) && nan(b.re)) {
        float_order(a.im, b.im)
    } else if !nan(a.re) {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

macro_rules! floats {
    ($($t:ty: $flag:ty),*) => {$(
        impl Key for $t {
            #[inline(always)]
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            fn beats(self, best: $t) -> bool { !(self <= best) }
            #[inline(always)]
            fn is_final(self) -> bool { self.is_nan() }
            #[inline(always)]
            fn is(self, found: $t) -> bool { self == found }
            #[inline(always)]
            fn best<const L: usize>(n: usize, key: impl Fn(usize) -> $t) -> $t {
                // Two passes over a block that stays in the cache. Loops that look for
                // NaN and for maxima at the same time do not become vector loops
                // reliably; each of these does.
                // One comparison finds the NaN of two keys.
                let half = n.div_ceil(2);
                let nan = |i: usize| (key(i).is_nan() | key(n - half + i).is_nan()) as $flag;
                if (0..half).fold(0, |any, i| any | nan(i)) != 0 {
                    return <$t>::NAN;
                }
                lanes::<_, L>(n, <$t>::NEG_INFINITY, |a, b| if b > a { b } else { a }, key)
            }
        }
        impl Number for $t {
            type Key = $t;
            #[inline(always)]
            unsafe fn load(p: *const u8) -> $t { unsafe { <$t>::read(p) } }
            #[inline(always)]
            fn swap(self) -> $t { <$t>::from_bits(self.to_bits().swap_bytes()) }
            #[inline(always)]
            fn truth(self) -> bool { self != 0.0 }
            #[inline(always)]
            fn equals(self, other: $t) -> bool { self == other }
            #[inline(always)]
            fn order(self, other: $t) -> Ordering { float_order(self, other) }
            #[inline(always)]
            fn max_key(self) -> $t { self }
            #[inline(always)]
            fn min_key(self) -> $t { -self }
            loops!($t);
        }

        /// Lexicographic; a NaN in either part ends the search.
        impl Key for Complex<$t> {
            #[inline(always)]
            fn beats(self, best: Self) -> bool {
                self.re > best.re || (self.re == best.re && self.im > best.im) || self.is_final()
            }
            #[inline(always)]
            fn is_final(self) -> bool { self.re.is_nan() || self.im.is_nan() }
            #[inline(always)]
            fn is(self, found: Self) -> bool { self == found }
            #[inline(always)]
            fn best<const L: usize>(n: usize, key: impl Fn(usize) -> Self) -> Self {
                key(vector::arg_scalar(n, &key))
            }
        }
        impl Number for Complex<$t> {
            type Key = Complex<$t>;
            const VECTOR: bool = false;
            #[inline(always)]
            unsafe fn load(p: *const u8) -> Self { unsafe { Self::read(p) } }
            #[inline(always)]
            fn swap(self) -> Self { Complex::new(self.re.swap(), self.im.swap()) }
            #[inline(always)]
            fn truth(self) -> bool { (self.re != 0.0) | (self.im != 0.0) }
            #[inline(always)]
            fn equals(self, other: Self) -> bool { self == other }
            #[inline(always)]
            fn order(self, other: Self) -> Ordering { complex_order(self, other) }
            #[inline(always)]
            fn max_key(self) -> Self { self }
            #[inline(always)]
            fn min_key(self) -> Self { -self }
            loops!(Complex<$t>);
        }
    )*};
}
floats!(f32: u32, f64: u64);

/// Half precision numbers as integers in the same order: zeros are equal and NaN
/// is the largest.
#[derive(Clone, Copy)]
pub(super) struct HalfKey(i16);

/// The key without branches, so that loops over it become vector loops.
#[inline(always)]
fn half_key(x: f16, reverse: bool) -> HalfKey {
    let bits = x.to_bits() as i16;
    let magnitude = bits & 0x7fff;
    let negate = (bits >> 15) ^ -(reverse as i16);
    let nan = -((magnitude > 0x7c00) as i16);
    HalfKey((((magnitude ^ negate) - negate) & !nan) | (i16::MAX & nan))
}

impl Key for HalfKey {
    #[inline(always)]
    fn beats(self, best: HalfKey) -> bool {
        self.0 > best.0
    }
    // Ending the search at NaN would only save time.
    #[inline(always)]
    fn is_final(self) -> bool {
        false
    }
    #[inline(always)]
    fn is(self, found: HalfKey) -> bool {
        self.0 == found.0
    }
    #[inline(always)]
    fn best<const L: usize>(n: usize, key: impl Fn(usize) -> HalfKey) -> HalfKey {
        HalfKey(lanes::<_, L>(n, i16::MIN, i16::max, |i| key(i).0))
    }
}

impl Number for f16 {
    type Key = HalfKey;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> f16 {
        unsafe { f16::read(p) }
    }
    #[inline(always)]
    fn swap(self) -> f16 {
        f16::from_bits(self.to_bits().swap_bytes())
    }
    #[inline(always)]
    fn truth(self) -> bool {
        self.to_bits() & 0x7fff != 0
    }
    #[inline(always)]
    fn equals(self, other: f16) -> bool {
        self == other
    }
    #[inline(always)]
    fn order(self, other: f16) -> Ordering {
        half_key(self, false).0.cmp(&half_key(other, false).0)
    }
    #[inline(always)]
    fn max_key(self) -> HalfKey {
        half_key(self, false)
    }
    #[inline(always)]
    fn min_key(self) -> HalfKey {
        half_key(self, true)
    }
    loops!(f16);
}

impl Number for bool {
    type Key = u8;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> bool {
        unsafe { bool::read(p) }
    }
    #[inline(always)]
    fn swap(self) -> bool {
        self
    }
    #[inline(always)]
    fn truth(self) -> bool {
        self
    }
    #[inline(always)]
    fn equals(self, other: bool) -> bool {
        self == other
    }
    #[inline(always)]
    fn order(self, other: bool) -> Ordering {
        self.cmp(&other)
    }
    #[inline(always)]
    fn max_key(self) -> u8 {
        self as u8
    }
    #[inline(always)]
    fn min_key(self) -> u8 {
        !self as u8
    }
    loops!(bool);
}

/// `datetime64` or `timedelta64`; the smallest integer is NaT.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Time(i64);

const NAT: i64 = i64::MIN;

impl Number for Time {
    type Key = i64;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Time {
        Time(unsafe { i64::read(p) })
    }
    #[inline(always)]
    fn swap(self) -> Time {
        Time(self.0.swap_bytes())
    }
    #[inline(always)]
    fn truth(self) -> bool {
        self.0 != 0
    }
    #[inline(always)]
    fn equals(self, other: Time) -> bool {
        self.0 == other.0 && self.0 != NAT
    }
    #[inline(always)]
    fn order(self, other: Time) -> Ordering {
        self.max_key().cmp(&other.max_key())
    }
    // Wrapping makes NaT the largest number.
    #[inline(always)]
    fn max_key(self) -> i64 {
        self.0.wrapping_sub(1)
    }
    // NaT is the smallest number already.
    #[inline(always)]
    fn min_key(self) -> i64 {
        !self.0
    }
    loops!(Time);
}

/// Read an element that may be byte swapped.
///
/// # Safety
/// `p` must be readable for the size of the type.
#[inline(always)]
pub(super) unsafe fn read<T: Number, const SWAP: bool>(p: *const u8) -> T {
    let x = unsafe { T::load(p) };
    if SWAP { x.swap() } else { x }
}

pub(super) unsafe fn compare<T: Number, const SWAP: bool>(
    _: &DType,
    a: *const u8,
    b: *const u8,
) -> Result<Ordering> {
    unsafe { Ok(read::<T, SWAP>(a).order(read::<T, SWAP>(b))) }
}

pub(super) unsafe fn nonzero<T: Number, const SWAP: bool>(_: &DType, p: *const u8) -> Result<bool> {
    unsafe { Ok(read::<T, SWAP>(p).truth()) }
}

pub(super) unsafe fn arg<T: Number, const SWAP: bool, const MIN: bool>(
    _: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    unsafe {
        if !SWAP && T::VECTOR && vector::worthwhile::<T>(stride, n) {
            let loops = T::loops();
            return vector::call(if MIN { loops.argmin } else { loops.argmax }, p, stride, n);
        }
        Ok(vector::arg_scalar(n, |i| {
            read::<T, SWAP>(p.wrapping_offset(i as isize * stride)).key::<MIN>()
        }))
    }
}

/// The first `true`, or 0.
pub(super) unsafe fn argmax_bool(
    _: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    let i = unsafe { vector::call(bool::loops().find, p, stride, n) }?;
    Ok(if i < n { i } else { 0 })
}

/// The first `false`, or 0.
pub(super) unsafe fn argmin_bool(
    _: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    let i = unsafe { vector::call(vector::find_false(), p, stride, n) }?;
    Ok(if i < n { i } else { 0 })
}
