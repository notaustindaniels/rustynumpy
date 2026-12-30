//! Element types that can be sorted, and NumPy's ordering rules for them.
//!
//! Ported from `common/numpy_tag.h` (`less`, `less_equal`, `greater`) and the
//! numeric `@TYPE@_compare` functions of `multiarray/arraytypes.c.src`.
//!
//! NaN and NaT sort to the end in both directions, which is why `greater` is
//! not simply `less` with its arguments swapped. Signed zeros compare equal.

use core::cmp::Ordering;
use rnp_math::{Complex, f16};

mod sealed {
    pub trait Sealed {}
}

/// Integers that keys can be mapped to, see [`SortKey::rank`].
#[doc(hidden)]
pub trait Rank: Copy + Ord + 'static {
    /// The value, or its lower half if it has 128 bits.
    fn low_bits(self) -> u64;
}

macro_rules! rank {
    ($($t:ty)*) => {$(
        impl Rank for $t {
            #[inline(always)]
            fn low_bits(self) -> u64 {
                self as u64
            }
        }
    )*};
}

rank!(u8 u16 u32 u64);

impl Rank for Wide {
    #[inline(always)]
    fn low_bits(self) -> u64 {
        self.low
    }
}

/// A 128-bit rank. Unlike `u128` it needs no more alignment than a `c128`.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Wide {
    pub(crate) high: u64,
    pub(crate) low: u64,
}

impl Wide {
    #[inline(always)]
    fn value(self) -> u128 {
        (self.high as u128) << 64 | self.low as u128
    }
}

impl Ord for Wide {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.value().cmp(&other.value())
    }
}

impl PartialOrd for Wide {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
    // Two instructions, whereas the default goes through `Ordering`.
    #[inline(always)]
    fn lt(&self, other: &Self) -> bool {
        self.value() < other.value()
    }
}

/// Identifies the concrete type behind a [`SortKey`] so that generic code can
/// pick a specialised algorithm. Matches on it are resolved at compile time.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
    C64,
    C128,
    Extended,
    ComplexExtended,
    Datetime,
}

/// A fixed-size value with one of NumPy's built-in sort orders.
///
/// The trait is sealed. The unguarded partition loops rely on every
/// implementation being a strict weak order, which is checked for the types
/// below and could not be checked for foreign ones.
pub trait SortKey: Copy + Send + Sync + sealed::Sealed + 'static {
    #[doc(hidden)]
    const KIND: Kind;
    #[doc(hidden)]
    type Rank: Rank;

    /// Maps the key to an integer with the same order: `a.rank::<false>()` is less
    /// than `b.rank::<false>()` exactly if `a.less(&b)`, and likewise for
    /// `rank::<true>()` and [`greater`](Self::greater). Keys that compare equal,
    /// like all NaN, have the same rank.
    #[doc(hidden)]
    fn rank<const DESC: bool>(self) -> Self::Rank;

    /// The key with this ascending rank. If several keys share it, the result is
    /// the positive zero or an arbitrary NaN.
    #[doc(hidden)]
    fn from_rank(rank: Self::Rank) -> Self;

    /// Converts between little and big endian. Complex numbers consist of two
    /// numbers that are converted separately.
    fn swap_bytes(self) -> Self;

    /// Reverses all bytes. Differs from [`swap_bytes`](Self::swap_bytes) for complex
    /// numbers, whose parts change places.
    #[doc(hidden)]
    #[inline(always)]
    fn reverse_bytes(self) -> Self {
        self.swap_bytes()
    }

    /// `npy::less`: ascending order with NaN and NaT last.
    fn less(&self, other: &Self) -> bool;

    /// `npy::greater`: descending order, still with NaN and NaT last.
    fn greater(&self, other: &Self) -> bool;

    /// Same as [`less`](Self::less), written so that it compiles to code without
    /// branches where possible. Used where the outcome is unpredictable.
    #[doc(hidden)]
    #[inline(always)]
    fn less_branchless(&self, other: &Self) -> bool {
        self.less(other)
    }

    /// `npy::less_equal`, defined as `!(other < self)`.
    #[inline(always)]
    fn less_equal(&self, other: &Self) -> bool {
        !other.less(self)
    }

    /// The three-way comparison of `PyArray_ArrFuncs.compare`, as used for the
    /// fields of structured dtypes.
    ///
    /// It agrees with [`less`](Self::less) except for [`struct@f16`], where NumPy's
    /// `HALF_compare` places NaN *before* every other value.
    #[inline]
    fn compare(&self, other: &Self) -> Ordering {
        if self.less(other) {
            Ordering::Less
        } else if other.less(self) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

macro_rules! integer_key {
    ($($t:ty, $rank:ty => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl SortKey for $t {
            const KIND: Kind = $kind;
            type Rank = $rank;
            #[inline(always)]
            fn rank<const DESC: bool>(self) -> $rank {
                // Flipping the sign bit moves negative numbers below positive ones.
                let rank = self as $rank ^ <$t>::MIN as $rank;
                if DESC { !rank } else { rank }
            }
            #[inline(always)]
            fn from_rank(rank: $rank) -> $t {
                (rank ^ <$t>::MIN as $rank) as $t
            }
            #[inline(always)]
            fn swap_bytes(self) -> $t {
                <$t>::swap_bytes(self)
            }
            #[inline(always)]
            fn less(&self, other: &Self) -> bool {
                *self < *other
            }
            #[inline(always)]
            fn greater(&self, other: &Self) -> bool {
                *self > *other
            }
        }
    )*};
}

integer_key! {
    i8, u8 => Kind::I8,
    u8, u8 => Kind::U8,
    i16, u16 => Kind::I16,
    u16, u16 => Kind::U16,
    i32, u32 => Kind::I32,
    u32, u32 => Kind::U32,
    i64, u64 => Kind::I64,
    u64, u64 => Kind::U64,
}

#[cfg(target_pointer_width = "64")]
integer_key! { isize, u64 => Kind::I64, usize, u64 => Kind::U64 }
#[cfg(target_pointer_width = "32")]
integer_key! { isize, u32 => Kind::I32, usize, u32 => Kind::U32 }

impl sealed::Sealed for bool {}
impl SortKey for bool {
    const KIND: Kind = Kind::Bool;
    type Rank = u8;
    #[inline(always)]
    fn rank<const DESC: bool>(self) -> u8 {
        (self != DESC) as u8
    }
    #[inline(always)]
    fn from_rank(rank: u8) -> bool {
        rank != 0
    }
    #[inline(always)]
    fn swap_bytes(self) -> bool {
        self
    }
    #[inline(always)]
    fn less(&self, other: &Self) -> bool {
        !*self & *other
    }
    #[inline(always)]
    fn greater(&self, other: &Self) -> bool {
        *self & !*other
    }
}

/// The ranks of floating point numbers count the representable values between
/// negative infinity, whose rank is 0, and the number. Both zeros have the same
/// rank, that of positive infinity is twice the rank of zero, and all NaN have the
/// largest rank of the integer type, which leaves a range of ranks unused.
macro_rules! float_rank {
    ($bits:ident, $signed:ident, $infinity:expr) => {
        /// The rank of the number with the given bits.
        #[inline(always)]
        pub(super) fn rank<const DESC: bool>(bits: $bits) -> $bits {
            let sign = bits >> ($bits::BITS - 1);
            let magnitude = bits & ($bits::MAX >> 1);
            // Subtract the magnitude if the number is below zero.
            let negate = (sign ^ DESC as $bits).wrapping_neg();
            let rank = ZERO.wrapping_add((magnitude ^ negate).wrapping_sub(negate));
            if magnitude > ZERO { $bits::MAX } else { rank }
        }

        /// The bits of the number with the given ascending rank.
        #[inline(always)]
        pub(super) fn from_rank(rank: $bits) -> $bits {
            if rank > INFINITY {
                return $bits::MAX;
            }
            let distance = rank.wrapping_sub(ZERO) as $signed;
            distance.unsigned_abs() | (distance as $bits & (1 << ($bits::BITS - 1)))
        }

        /// Rank of the zeros, and also the bits of infinity.
        const ZERO: $bits = $infinity;
        /// Rank of positive infinity.
        pub(super) const INFINITY: $bits = 2 * ZERO;
    };
}

mod rank16 {
    float_rank!(u16, i16, 0x7c00);
}
mod rank32 {
    float_rank!(u32, i32, 0x7f80_0000);
}
mod rank64 {
    float_rank!(u64, i64, 0x7ff0_0000_0000_0000);
}

macro_rules! float_key {
    ($($t:ty, $rank:ty, $ranks:ident => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        // `x != x` is the NaN test of the original; spelling it out keeps the
        // correspondence with numpy_tag.h visible.
        #[allow(clippy::eq_op)]
        impl SortKey for $t {
            const KIND: Kind = $kind;
            type Rank = $rank;
            #[inline(always)]
            fn rank<const DESC: bool>(self) -> $rank {
                $ranks::rank::<DESC>(self.to_bits())
            }
            #[inline(always)]
            fn from_rank(rank: $rank) -> $t {
                <$t>::from_bits($ranks::from_rank(rank))
            }
            #[inline(always)]
            fn swap_bytes(self) -> $t {
                <$t>::from_bits(self.to_bits().swap_bytes())
            }
            #[inline(always)]
            fn less(&self, other: &Self) -> bool {
                let (a, b) = (*self, *other);
                a < b || (b != b && a == a)
            }
            #[inline(always)]
            fn greater(&self, other: &Self) -> bool {
                let (a, b) = (*self, *other);
                a > b || (b != b && a == a)
            }
            #[inline(always)]
            fn less_branchless(&self, other: &Self) -> bool {
                let (a, b) = (*self, *other);
                (a < b) | ((b != b) & (a == a))
            }
        }
    )*};
}

float_key! {
    f32, u32, rank32 => Kind::F32,
    f64, u64, rank64 => Kind::F64,
}

impl sealed::Sealed for f16 {}
impl SortKey for f16 {
    const KIND: Kind = Kind::F16;
    type Rank = u16;
    #[inline(always)]
    fn rank<const DESC: bool>(self) -> u16 {
        rank16::rank::<DESC>(self.to_bits())
    }
    #[inline(always)]
    fn from_rank(rank: u16) -> f16 {
        f16::from_bits(rank16::from_rank(rank))
    }
    #[inline(always)]
    fn swap_bytes(self) -> f16 {
        f16::from_bits(self.to_bits().swap_bytes())
    }
    #[inline(always)]
    fn less(&self, other: &Self) -> bool {
        self.rank::<false>() < other.rank::<false>()
    }
    #[inline(always)]
    fn greater(&self, other: &Self) -> bool {
        self.rank::<true>() < other.rank::<true>()
    }
    #[inline]
    fn compare(&self, other: &Self) -> Ordering {
        // The NaN that `less` puts last come first here.
        let key = |x: &f16| x.rank::<false>().wrapping_add(1);
        key(self).cmp(&key(other))
    }
}

macro_rules! complex_key {
    ($($t:ty, $rank:ty, $join:expr, $split:expr, $ranks:ident => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for Complex<$t> {}
        #[allow(clippy::eq_op)]
        impl SortKey for Complex<$t> {
            const KIND: Kind = $kind;
            type Rank = $rank;
            #[inline(always)]
            fn rank<const DESC: bool>(self) -> $rank {
                let (re, im) = (self.re.rank::<DESC>(), self.im.rank::<DESC>());
                // The sorted order is [R + Rj, R + nanj, nan + Rj, nan + nanj].
                // Ranks that no real part has separate the groups with NaN, each
                // of which is sorted by its other part.
                const NAN: <$t as SortKey>::Rank = <$t as SortKey>::Rank::MAX;
                if im == NAN {
                    if re == NAN { $join(NAN, 0) } else { $join(NAN - 2, re) }
                } else if re == NAN {
                    $join(NAN - 1, im)
                } else {
                    $join(re, im)
                }
            }
            #[inline(always)]
            fn from_rank(rank: $rank) -> Self {
                let (high, low) = $split(rank);
                let part = <$t as SortKey>::from_rank;
                const NAN: <$t as SortKey>::Rank = <$t as SortKey>::Rank::MAX;
                match high {
                    NAN => Complex { re: part(NAN), im: part(NAN) },
                    _ if high == NAN - 1 => Complex { re: part(NAN), im: part(low) },
                    _ if high == NAN - 2 => Complex { re: part(low), im: part(NAN) },
                    _ => Complex { re: part(high), im: part(low) },
                }
            }
            #[inline(always)]
            fn swap_bytes(self) -> Self {
                Complex { re: self.re.swap_bytes(), im: self.im.swap_bytes() }
            }
            #[inline(always)]
            fn reverse_bytes(self) -> Self {
                Complex { re: self.im.swap_bytes(), im: self.re.swap_bytes() }
            }
            #[inline(always)]
            fn less(&self, other: &Self) -> bool {
                let (ra, rb, ia, ib) = (self.re, other.re, self.im, other.im);
                if ra < rb {
                    ia == ia || ib != ib
                } else if ra > rb {
                    ib != ib && ia == ia
                } else if ra == rb || (ra != ra && rb != rb) {
                    ia < ib || (ib != ib && ia == ia)
                } else {
                    rb != rb
                }
            }
            #[inline(always)]
            fn greater(&self, other: &Self) -> bool {
                let (ra, rb, ia, ib) = (self.re, other.re, self.im, other.im);
                if ra > rb {
                    ia == ia || ib != ib
                } else if ra < rb {
                    ib != ib && ia == ia
                } else if ra == rb || (ra != ra && rb != rb) {
                    ia > ib || (ib != ib && ia == ia)
                } else {
                    rb != rb
                }
            }
        }
    )*};
}

complex_key! {
    f32, u64, |high, low| (high as u64) << 32 | low as u64,
        |rank| ((rank >> 32) as u32, rank as u32), rank32 => Kind::C64,
    f64, Wide, |high, low| Wide { high, low },
        |rank: Wide| (rank.high, rank.low), rank64 => Kind::C128,
}

rnp_math::extended_only! {
    use rnp_math::{Float, LongDouble};
    rank!(u128);

    impl Rank for (u128,u128) {
        fn low_bits(self)->u64 {self.1 as u64}
    }
    impl sealed::Sealed for LongDouble {}
    impl SortKey for LongDouble {
        const KIND:Kind=Kind::Extended;
        type Rank=u128;
        fn rank<const DESC:bool>(self)->u128{
            if self.is_nan(){return u128::MAX;}
            let zero=Self::INFINITY.to_bits();
            let mag=self.abs().to_bits();
            if self.is_sign_negative() ^ DESC {zero-mag}else{zero+mag}
        }
        fn from_rank(rank:u128)->Self{
            let zero=Self::INFINITY.to_bits();
            if rank>2*zero {Self::NAN}
            else if rank<zero {-Self::from_bits(zero-rank)}
            else {Self::from_bits(rank-zero)}
        }
        fn swap_bytes(self)->Self{self.swap_storage()}
        fn less(&self,other:&Self)->bool{self<other || (!self.is_nan() && other.is_nan())}
        fn greater(&self,other:&Self)->bool{self>other || (!self.is_nan() && other.is_nan())}
    }

    complex_key! {
        LongDouble, (u128,u128), |high,low| (high,low),
            |rank|rank, rank128=>Kind::ComplexExtended,
    }
}

/// A `datetime64` or `timedelta64` value: a 64-bit count whose smallest value
/// means NaT ("not a time") and sorts last in both directions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Datetime64(pub i64);

impl Datetime64 {
    /// `NPY_DATETIME_NAT`.
    pub const NAT: Datetime64 = Datetime64(i64::MIN);

    /// Whether this is NaT.
    #[inline(always)]
    pub const fn is_nat(self) -> bool {
        self.0 == i64::MIN
    }
}

impl sealed::Sealed for Datetime64 {}
impl SortKey for Datetime64 {
    const KIND: Kind = Kind::Datetime;
    type Rank = u64;
    #[inline(always)]
    fn rank<const DESC: bool>(self) -> u64 {
        // Subtracting one wraps NaT around to the largest value and keeps the
        // order of all other values. In descending order NaT is last anyway.
        if DESC {
            self.0.rank::<true>()
        } else {
            self.0.wrapping_sub(1).rank::<false>()
        }
    }
    #[inline(always)]
    fn from_rank(rank: u64) -> Datetime64 {
        Datetime64(i64::from_rank(rank).wrapping_add(1))
    }
    #[inline(always)]
    fn swap_bytes(self) -> Datetime64 {
        Datetime64(self.0.swap_bytes())
    }
    #[inline(always)]
    fn less(&self, other: &Self) -> bool {
        // See `rank`.
        self.0.wrapping_sub(1) < other.0.wrapping_sub(1)
    }
    #[inline(always)]
    fn greater(&self, other: &Self) -> bool {
        // NaT is already the smallest value, hence last in descending order.
        self.0 > other.0
    }
}

/// Whether `a` sorts before `b` in the requested direction (`npy::cmp`).
#[inline(always)]
pub(crate) fn before<T: SortKey, const DESC: bool>(a: &T, b: &T) -> bool {
    if DESC { a.greater(b) } else { a.less(b) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rnp_math::{c64, c128};

    /// Straight transcription of `half_tag::less`.
    fn half_less(a: u16, b: u16) -> bool {
        let isnan = |h: u16| (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0;
        let lt_nonan = |a: u16, b: u16| {
            if a & 0x8000 != 0 {
                if b & 0x8000 != 0 {
                    return (a & 0x7fff) > (b & 0x7fff);
                }
                return a != 0x8000 || b != 0;
            }
            if b & 0x8000 != 0 {
                return false;
            }
            (a & 0x7fff) < (b & 0x7fff)
        };
        if isnan(b) {
            !isnan(a)
        } else {
            !isnan(a) && lt_nonan(a, b)
        }
    }

    #[test]
    fn half_order_matches_numpy_tag() {
        let nan = |h: u16| h & 0x7fff > 0x7c00;
        // Every value against a set of boundary values, both ways round.
        let probes = [
            0u16, 1, 2, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0x7c01, 0x7e00, 0x7fff, 0x8000,
            0x8001, 0x8400, 0xbc00, 0xfbff, 0xfc00, 0xfc01, 0xffff,
        ];
        for a in 0..=u16::MAX {
            for b in probes {
                let (x, y) = (f16::from_bits(a), f16::from_bits(b));
                assert_eq!(x.less(&y), half_less(a, b), "{a:#x} < {b:#x}");
                assert_eq!(y.less(&x), half_less(b, a), "{b:#x} < {a:#x}");
                assert_eq!(x.less_equal(&y), !half_less(b, a), "{a:#x} <= {b:#x}");
                let greater = if nan(b) {
                    !nan(a)
                } else {
                    !nan(a) && half_less(b, a)
                };
                assert_eq!(x.greater(&y), greater, "{a:#x} > {b:#x}");
            }
        }
    }

    #[test]
    fn half_compare_puts_nan_first() {
        let (nan, one) = (f16::NAN, f16::ONE);
        assert_eq!(nan.compare(&one), Ordering::Less);
        assert_eq!(one.compare(&nan), Ordering::Greater);
        assert_eq!(nan.compare(&nan), Ordering::Equal);
        assert_eq!(f16::ZERO.compare(&f16::NEG_ZERO), Ordering::Equal);
        assert_eq!(f16::NEG_ONE.compare(&one), Ordering::Less);
        // All other types put it last.
        assert_eq!(f64::NAN.compare(&1.0), Ordering::Greater);
    }

    #[test]
    fn datetime_order_puts_nat_last_both_ways() {
        let v = |x: i64| Datetime64(x);
        let less = |a: i64, b: i64| a != i64::MIN && (b == i64::MIN || a < b);
        let greater = |a: i64, b: i64| a != i64::MIN && (b == i64::MIN || b < a);
        let probes = [
            i64::MIN,
            i64::MIN + 1,
            -5,
            -1,
            0,
            1,
            7,
            i64::MAX - 1,
            i64::MAX,
        ];
        for a in probes {
            for b in probes {
                assert_eq!(v(a).less(&v(b)), less(a, b), "{a} < {b}");
                assert_eq!(v(a).greater(&v(b)), greater(a, b), "{a} > {b}");
                assert_eq!(v(a).less_equal(&v(b)), !less(b, a), "{a} <= {b}");
            }
        }
        assert!(Datetime64::NAT.is_nat());
    }

    /// Ranks must order like the keys.
    fn check_ranks<T: SortKey + core::fmt::Debug>(values: &[T]) {
        for a in values {
            for b in values {
                let (x, y) = (a.rank::<false>(), b.rank::<false>());
                assert_eq!(x < y, a.less(b), "{a:?} < {b:?}");
                assert_eq!(x == y, !a.less(b) && !b.less(a), "{a:?} == {b:?}");
                assert_eq!(
                    a.rank::<true>() < b.rank::<true>(),
                    a.greater(b),
                    "{a:?} > {b:?}"
                );
            }
            // The inverse gives a key that compares equal.
            let back = T::from_rank(a.rank::<false>());
            assert!(!a.less(&back) && !back.less(a), "{a:?} {back:?}");
        }
    }

    #[test]
    fn ranks_order_like_keys() {
        let tiny = f64::from_bits(1);
        let f = [
            0.0,
            -0.0,
            tiny,
            -tiny,
            1e-310,
            1.0,
            -1.0,
            1.5,
            -1.5,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(!0),
            f64::from_bits(0x7ff0_0000_0000_0001),
        ];
        check_ranks(&f);
        let mut g = f.map(|x| x as f32).to_vec();
        g.extend([
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x7f80_0001),
        ]);
        check_ranks(&g);
        let h: Vec<f16> = (0..=u16::MAX).step_by(97).map(f16::from_bits).collect();
        check_ranks(&h);
        let pairs = |v: &[f64]| -> Vec<c128> {
            v.iter()
                .flat_map(|&re| v.iter().map(move |&im| c128::new(re, im)))
                .collect()
        };
        check_ranks(&pairs(&f));
        let z: Vec<c64> = g
            .iter()
            .flat_map(|&a| g.iter().map(move |&b| c64::new(a, b)))
            .collect();
        check_ranks(&z);
        let i = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        check_ranks(&i);
        check_ranks(&i.map(Datetime64));
        check_ranks(&i.map(|x| x as u64));
        check_ranks(&[i32::MIN, -1, 0, 1, i32::MAX]);
        check_ranks(&[0, 1, u32::MAX]);
        check_ranks(&[i16::MIN, -1, 0, 1, i16::MAX]);
        check_ranks(&[0, 1, u16::MAX]);
        check_ranks(&(i8::MIN..=i8::MAX).collect::<Vec<_>>());
        check_ranks(&(0..=u8::MAX).collect::<Vec<_>>());
        check_ranks(&[false, true]);
        check_ranks(&[isize::MIN, 0, isize::MAX]);
        check_ranks(&[0, usize::MAX]);
    }

    /// Every number that shares its rank with no other one is restored exactly.
    #[test]
    fn ranks_are_invertible() {
        for bits in 0..=u16::MAX {
            let x = f16::from_bits(bits);
            let back = f16::from_rank(x.rank::<false>());
            if x.is_nan() {
                assert!(back.is_nan());
            } else if bits != 0x8000 {
                assert_eq!(back.to_bits(), bits);
            }
        }
        for x in [
            f64::MIN,
            -1.0,
            -5e-324,
            0.0,
            5e-324,
            1.0,
            f64::MAX,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(f64::from_rank(x.rank::<false>()).to_bits(), x.to_bits());
            let z = c128::new(x, -2.0 * x + 1.0);
            assert_eq!(c128::from_rank(z.rank::<false>()), z);
        }
    }

    /// The order must be a strict weak order or the unguarded loops could run
    /// off the end of an array.
    fn check_strict_weak<T: SortKey>(values: &[T]) {
        for less in [T::less as fn(&T, &T) -> bool, T::greater] {
            let equiv = |a: &T, b: &T| !less(a, b) && !less(b, a);
            for a in values {
                assert!(!less(a, a));
                for b in values {
                    assert!(!(less(a, b) && less(b, a)));
                    for c in values {
                        assert!(!(less(a, b) && less(b, c)) || less(a, c));
                        assert!(!(equiv(a, b) && equiv(b, c)) || equiv(a, c));
                    }
                }
            }
        }
    }

    #[test]
    fn orders_are_strict_weak() {
        let f = [
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f64::INFINITY,
            f64::NAN,
            -f64::NAN,
        ];
        check_strict_weak(&f);
        check_strict_weak(&f.map(|x| x as f32));
        check_strict_weak(&f.map(f16::from_f64));
        let mut z = Vec::new();
        for re in f {
            for im in f {
                z.push(c128::new(re, im));
            }
        }
        check_strict_weak(&z);
        let z: Vec<c64> = z
            .iter()
            .map(|z| c64::new(z.re as f32, z.im as f32))
            .collect();
        check_strict_weak(&z);
        check_strict_weak(&[i64::MIN, -1, 0, 1, i64::MAX].map(Datetime64));
        check_strict_weak(&[i64::MIN, -1, 0, 1, i64::MAX]);
        check_strict_weak(&[false, true]);
    }

    #[test]
    fn complex_nan_order() {
        // [R + Rj, R + nanj, nan + Rj, nan + nanj]
        let nan = f64::NAN;
        let sorted = [
            c128::new(1.0, 2.0),
            c128::new(1.0, 3.0),
            c128::new(2.0, 1.0),
            c128::new(1.0, nan),
            c128::new(2.0, nan),
            c128::new(nan, 1.0),
            c128::new(nan, 2.0),
            c128::new(nan, nan),
        ];
        for i in 0..sorted.len() {
            for j in 0..sorted.len() {
                assert_eq!(sorted[i].less(&sorted[j]), i < j, "{i} {j}");
                assert_eq!(sorted[i].compare(&sorted[j]), i.cmp(&j));
            }
        }
        // Descending reverses values but not the NaN groups.
        let desc = [
            c128::new(2.0, 1.0),
            c128::new(1.0, 3.0),
            c128::new(1.0, 2.0),
            c128::new(2.0, nan),
            c128::new(1.0, nan),
            c128::new(nan, 2.0),
            c128::new(nan, 1.0),
            c128::new(nan, nan),
        ];
        for i in 0..desc.len() {
            for j in 0..desc.len() {
                assert_eq!(desc[i].greater(&desc[j]), i < j, "{i} {j}");
            }
        }
    }
}

rnp_math::extended_only! {
    #[cfg(test)]
    #[test]
    fn extended_keys(){
        type L=LongDouble;
        type C=Complex<L>;
        let next=L::ONE+L::EPSILON;
        let mut a=[L::NAN,next,-L::ONE,L::ONE,L::MAX,-L::MAX];
        let mut order=[0,1,2,3,4,5];
        crate::argsort(&a,&mut order,crate::SortKind::Quick,false).unwrap();
        assert_eq!(order,[5,2,3,1,4,0]);
        crate::sort(&mut a,crate::SortKind::Stable,true).unwrap();
        assert_eq!(&a[..5],&[L::MAX,next,L::ONE,-L::ONE,-L::MAX]);
        assert!(a[5].is_nan());
        let z=C::new(next,L::MAX);
        assert_eq!(z.swap_bytes().swap_bytes(),z);
        assert_eq!(C::from_rank(z.rank::<false>()),z);
        assert!(z.less(&C::new(L::ZERO,L::NAN)));
    }
}
