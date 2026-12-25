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
    /// It agrees with [`less`](Self::less) except for [`f16`], where NumPy's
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
    ($($t:ty => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl SortKey for $t {
            const KIND: Kind = $kind;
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
    bool => Kind::Bool,
    i8 => Kind::I8,
    u8 => Kind::U8,
    i16 => Kind::I16,
    u16 => Kind::U16,
    i32 => Kind::I32,
    u32 => Kind::U32,
    i64 => Kind::I64,
    u64 => Kind::U64,
}

#[cfg(target_pointer_width = "64")]
integer_key! { isize => Kind::I64, usize => Kind::U64 }
#[cfg(target_pointer_width = "32")]
integer_key! { isize => Kind::I32, usize => Kind::U32 }

macro_rules! float_key {
    ($($t:ty => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        // `x != x` is the NaN test of the original; spelling it out keeps the
        // correspondence with numpy_tag.h visible.
        #[allow(clippy::eq_op)]
        impl SortKey for $t {
            const KIND: Kind = $kind;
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
    f32 => Kind::F32,
    f64 => Kind::F64,
}

/// Maps a half to an integer whose order is `half_tag::less`: both zeros map to
/// 0 and every NaN to the same largest value.
#[inline(always)]
fn half_order(h: u16, descending: bool) -> i32 {
    let magnitude = (h & 0x7fff) as i32;
    let negative = (h & 0x8000 != 0) != descending;
    if magnitude > 0x7c00 {
        i32::MAX
    } else if negative {
        -magnitude
    } else {
        magnitude
    }
}

impl sealed::Sealed for f16 {}
impl SortKey for f16 {
    const KIND: Kind = Kind::F16;
    #[inline(always)]
    fn less(&self, other: &Self) -> bool {
        half_order(self.to_bits(), false) < half_order(other.to_bits(), false)
    }
    #[inline(always)]
    fn greater(&self, other: &Self) -> bool {
        half_order(self.to_bits(), true) < half_order(other.to_bits(), true)
    }
    #[inline]
    fn compare(&self, other: &Self) -> Ordering {
        match (self.is_nan(), other.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => {
                half_order(self.to_bits(), false).cmp(&half_order(other.to_bits(), false))
            }
        }
    }
}

macro_rules! complex_key {
    ($($t:ty => $kind:expr),* $(,)?) => {$(
        impl sealed::Sealed for Complex<$t> {}
        #[allow(clippy::eq_op)]
        impl SortKey for Complex<$t> {
            const KIND: Kind = $kind;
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
    f32 => Kind::C64,
    f64 => Kind::C128,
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
    #[inline(always)]
    fn less(&self, other: &Self) -> bool {
        // Subtracting one wraps NaT around to the largest value and keeps the
        // order of all other values.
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
        if isnan(b) { !isnan(a) } else { !isnan(a) && lt_nonan(a, b) }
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
                let greater = if nan(b) { !nan(a) } else { !nan(a) && half_less(b, a) };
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
        let probes = [i64::MIN, i64::MIN + 1, -5, -1, 0, 1, 7, i64::MAX - 1, i64::MAX];
        for a in probes {
            for b in probes {
                assert_eq!(v(a).less(&v(b)), less(a, b), "{a} < {b}");
                assert_eq!(v(a).greater(&v(b)), greater(a, b), "{a} > {b}");
                assert_eq!(v(a).less_equal(&v(b)), !less(b, a), "{a} <= {b}");
            }
        }
        assert!(Datetime64::NAT.is_nat());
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
        let f = [f64::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f64::INFINITY, f64::NAN, -f64::NAN];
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
        let z: Vec<c64> = z.iter().map(|z| c64::new(z.re as f32, z.im as f32)).collect();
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
