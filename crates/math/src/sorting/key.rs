//! Ordering of the sortable number types (`common/numpy_tag.h`).

use crate::{c64, c128, f16};

/// How `np.partition` works for a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Introselect; the pivot cache makes several `kth` cheap.
    Introselect,
    /// The whole range is sorted with the generic quicksort, whatever `kth` is.
    FullSort,
}

/// A number type with NumPy's sort order.
///
/// Both directions put the "missing" values (NaN and NaT) last: `lt` treats them
/// as the largest values, `gt` as the smallest ones.
///
/// # Safety
/// `lt` and `gt` must be strict weak orders that never panic: the kernels scan
/// without bounds checks and rely on finding an element that stops them. The type
/// must not need an alignment of more than 16 bytes; most sorts refuse to compile
/// otherwise.
pub unsafe trait SortKey: Copy + 'static {
    /// The stable sort is a radix sort instead of timsort.
    const RADIX: bool = false;
    /// Selecting the last element looks for the maximum in one pass, which makes
    /// `partition(x, -1)` a cheap NaN test. NumPy leaves out half precision.
    const SELECTS_MAX: bool = false;
    /// What `np.partition` uses.
    const SELECTION: Selection = Selection::Introselect;

    /// `a` sorts before `b` in ascending order.
    fn lt(a: Self, b: Self) -> bool;
    /// `a` sorts before `b` in descending order.
    fn gt(a: Self, b: Self) -> bool;
    /// The stable argsort of a type with `RADIX`.
    #[doc(hidden)]
    fn argsort_radix(
        v: &[Self],
        idx: &mut [i64],
        descending: bool,
    ) -> Result<(), super::OutOfMemory> {
        super::atimsort(v, idx, descending)
    }
    /// Sort with a method that is faster than NumPy's portable ones but gives the
    /// result of its stable sort, which is also that of its default sort except
    /// for the order of NaNs with different payloads. `vectors` allows
    /// instructions that not all CPUs have. Returns false, with `v` in any order,
    /// if there is no such method for this input.
    #[doc(hidden)]
    fn sort_fast(_v: &mut [Self], _descending: bool, _vectors: bool) -> bool {
        false
    }
}

/// `np.datetime64` as its integer value; `i64::MIN` is NaT and sorts last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Datetime(pub i64);

/// `np.timedelta64` as its integer value; `i64::MIN` is NaT and sorts last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Timedelta(pub i64);

macro_rules! integers {
    ($radix:literal, $argsort_stable:path: $($t:ty => $fast:path),*) => {$(
        // SAFETY: the usual order of integers.
        unsafe impl SortKey for $t {
            const RADIX: bool = $radix;
            #[inline(always)]
            fn lt(a: Self, b: Self) -> bool {
                a < b
            }
            #[inline(always)]
            fn gt(a: Self, b: Self) -> bool {
                a > b
            }
            fn argsort_radix(
                v: &[Self],
                idx: &mut [i64],
                descending: bool,
            ) -> Result<(), super::OutOfMemory> {
                $argsort_stable(v, idx, descending)
            }
            fn sort_fast(v: &mut [Self], descending: bool, vectors: bool) -> bool {
                $fast(v, descending, vectors)
            }
        }
    )*};
}
integers!(true, super::aradixsort: u8 => super::fast::small_integers, i8 => super::fast::small_integers,
          u16 => super::fast::small_integers, i16 => super::fast::small_integers);
integers!(false, super::atimsort: u32 => super::fast::integers, i32 => super::fast::integers,
          u64 => super::fast::integers, i64 => super::fast::integers);

macro_rules! floats {
    ($($t:ty),*) => {$(
        // SAFETY: NaNs are equivalent to each other and after everything else.
        #[allow(clippy::eq_op)] // the self-comparisons test for NaN
        unsafe impl SortKey for $t {
            const SELECTS_MAX: bool = true;
            #[inline(always)]
            fn lt(a: Self, b: Self) -> bool {
                a < b || (b != b && a == a)
            }
            #[inline(always)]
            fn gt(a: Self, b: Self) -> bool {
                a > b || (b != b && a == a)
            }
            fn sort_fast(v: &mut [Self], descending: bool, vectors: bool) -> bool {
                super::fast::floats(v, descending, vectors)
            }
        }
    )*};
}
floats!(f32, f64);

#[inline(always)]
fn half_is_nan(h: u16) -> bool {
    h & 0x7fff > 0x7c00
}

/// Order of two halves that are not NaN, on their bits.
#[inline(always)]
fn half_lt_nonan(a: u16, b: u16) -> bool {
    if a & 0x8000 != 0 {
        if b & 0x8000 != 0 {
            a & 0x7fff > b & 0x7fff
        } else {
            // Signed zeros compare equal.
            a != 0x8000 || b != 0
        }
    } else {
        b & 0x8000 == 0 && a < b
    }
}

// SAFETY: as for the other floating point types.
unsafe impl SortKey for f16 {
    #[inline(always)]
    fn lt(a: Self, b: Self) -> bool {
        let (a, b) = (a.to_bits(), b.to_bits());
        !half_is_nan(a) && (half_is_nan(b) || half_lt_nonan(a, b))
    }
    #[inline(always)]
    fn gt(a: Self, b: Self) -> bool {
        let (a, b) = (a.to_bits(), b.to_bits());
        !half_is_nan(a) && (half_is_nan(b) || half_lt_nonan(b, a))
    }
    fn sort_fast(v: &mut [Self], descending: bool, vectors: bool) -> bool {
        super::fast::floats(v, descending, vectors)
    }
}

/// Lexicographic order: `[R + Rj, R + nanj, nan + Rj, nan + nanj]`, where values
/// with NaNs in the same places are ordered by their other part. `before` is `<`
/// or `>`.
macro_rules! complex_before {
    ($a:ident $before:tt $b:ident) => {{
        let (ra, rb, ia, ib) = ($a.re, $b.re, $a.im, $b.im);
        if ra $before rb {
            ia == ia || ib != ib
        } else if rb $before ra {
            ib != ib && ia == ia
        } else if ra == rb || (ra != ra && rb != rb) {
            ia $before ib || (ib != ib && ia == ia)
        } else {
            rb != rb
        }
    }};
}
macro_rules! complexes {
    ($($t:ty),*) => {$(
        // SAFETY: a lexicographic order on (NaN class, real part, imaginary part).
        #[allow(clippy::eq_op)]
        unsafe impl SortKey for $t {
            const SELECTS_MAX: bool = true;
            #[inline(always)]
            fn lt(a: Self, b: Self) -> bool {
                complex_before!(a < b)
            }
            #[inline(always)]
            fn gt(a: Self, b: Self) -> bool {
                complex_before!(a > b)
            }
        }
    )*};
}
complexes!(c64, c128);

macro_rules! times {
    ($($t:ident),*) => {$(
        impl $t {
            /// "Not a time", the missing value.
            pub const NAT: Self = $t(i64::MIN);
        }
        // SAFETY: the order of integers with one value moved to the end.
        unsafe impl SortKey for $t {
            const SELECTION: Selection = Selection::FullSort;
            #[inline(always)]
            fn lt(a: Self, b: Self) -> bool {
                a != Self::NAT && (b == Self::NAT || a.0 < b.0)
            }
            #[inline(always)]
            fn gt(a: Self, b: Self) -> bool {
                a != Self::NAT && (b == Self::NAT || b.0 < a.0)
            }
            fn sort_fast(v: &mut [Self], descending: bool, vectors: bool) -> bool {
                // SAFETY: the type is a transparent wrapper of i64.
                let v = unsafe { &mut *(v as *mut [Self] as *mut [i64]) };
                super::fast::times(v, descending, vectors)
            }
        }
    )*};
}
times!(Datetime, Timedelta);
