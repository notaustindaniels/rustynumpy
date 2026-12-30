//! Choosing the algorithm that sorts the elements of a dtype.
//!
//! Ported from the sort methods in `npysort/npysort_methods.cpp` and
//! `common/npy_sort.c`, and from the tables of generic functions in
//! `multiarray/item_selection.c`. The algorithms themselves are in
//! [`sort_kernels`](crate::sort_kernels).

use super::compare::{Comparator, Rule, chars};
use super::lanes::{native, no_memory};
use crate::dtype::user::SortMethod;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::SortFlags;
use crate::match_numeric;
use crate::sort_kernels::strings::{self, Chars};
use crate::sort_kernels::{
    self as kernels, Datetime64, NoMemory, SortError, SortKey, SortKind, generic, lexsort,
};
use std::cmp::Ordering;
use std::convert::Infallible;

/// Sorts runs of contiguous elements of one dtype.
pub(super) struct Sorter {
    method: Method,
    itemsize: usize,
    kind: SortKind,
    descending: bool,
}

enum Method {
    /// Numbers and dates.
    Typed {
        sort: unsafe fn(*mut u8, usize, SortKind, bool) -> Result<(), NoMemory>,
        argsort: unsafe fn(*const u8, &mut [isize], SortKind, bool) -> Result<(), NoMemory>,
    },
    Text(Chars),
    /// All others, in ascending order only.
    Generic(Comparator),
    /// What a user-defined class does itself.
    User(&'static dyn SortMethod, DType, SortFlags),
}

/// NumPy's NEON quicksort replaces every NaN with an all-ones payload.
/// Its small sorting networks use min/max, so a negative zero sorts
/// before a positive zero in ascending order. Larger runs are partitioned
/// at random pivots and have no fixed tie order.
#[cfg(target_arch = "aarch64")]
fn finish_float_quicksort<T: SortKey>(values: &mut [T], descending: bool) {
    use kernels::Kind;
    macro_rules! finish {
        ($word:ty, $inf:expr, $lanes:expr) => {{
            const SIGN: $word = 1 << (<$word>::BITS - 1);
            // SAFETY: the key kind fixes the width and alignment, and
            // every bit pattern is valid for both the float and the word.
            let words = unsafe {
                std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<$word>(), values.len())
            };
            for word in words.iter_mut().rev() {
                if *word & !SIGN <= $inf {
                    break;
                }
                *word = SIGN - 1;
            }
            if words.len() <= $lanes
                && let Some(first) = words.iter().position(|&word| word & !SIGN == 0)
            {
                let zeros = words[first..].iter().take_while(|&&word| word & !SIGN == 0);
                let (mut n, mut neg) = (0, 0);
                for &word in zeros {
                    n += 1;
                    neg += usize::from(word == SIGN);
                }
                let run = &mut words[first..first + n];
                let (start, end) = run.split_at_mut(if descending { n - neg } else { neg });
                start.fill(if descending { 0 } else { SIGN });
                end.fill(if descending { SIGN } else { 0 });
            }
        }};
    }
    // For a 128-bit vector Highway uses 16 rows of 4 or 8 lanes,
    // or 8 rows when only two lanes fit.
    match T::KIND {
        Kind::F16 if std::arch::is_aarch64_feature_detected!("fp16") => finish!(u16, 0x7c00, 128),
        Kind::F32 => finish!(u32, 0x7f80_0000, 64),
        Kind::F64 => finish!(u64, 0x7ff0_0000_0000_0000, 16),
        _ => {}
    }
}

/// Try the native quicksort used by legacy dtype sort and argsort
/// callbacks. Return false for the generic comparison path.
///
/// # Safety
/// `data` points to n contiguous native values. For an indirect sort
/// `indices` is a writable permutation of the n indices. Otherwise it
/// is null and the values themselves must be writable.
pub unsafe fn try_quicksort(num: TypeNum, data: *mut u8, indices: *mut isize, n: usize) -> bool {
    if n == 0 || num == TypeNum::LongDouble {
        return false;
    }
    match_numeric!(num, T => {
        let keys = data.cast::<T>();
        if !keys.is_aligned() {
            return false;
        }
        // SAFETY: a native run and optional index array from the caller.
        unsafe {
            if indices.is_null() {
                // A quicksort always has an allocation-free fallback.
                sort_typed::<T>(data, n, SortKind::Quick, false).is_ok()
            } else {
                kernels::generic::try_argquicksort(keys, indices, n)
            }
        }
    }, _ => false)
}

unsafe fn sort_typed<T: SortKey>(
    data: *mut u8,
    n: usize,
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    // SAFETY: the caller passes `n` aligned elements of this type.
    let values = unsafe { std::slice::from_raw_parts_mut(data.cast::<T>(), n) };
    kernels::sort(values, kind, descending)?;
    #[cfg(target_arch = "aarch64")]
    if kind == SortKind::Quick {
        finish_float_quicksort(values, descending);
    }
    Ok(())
}

unsafe fn argsort_typed<T: SortKey>(
    data: *const u8,
    perm: &mut [isize],
    kind: SortKind,
    descending: bool,
) -> Result<(), NoMemory> {
    // SAFETY: the caller passes one aligned element of this type for each index.
    let values = unsafe { std::slice::from_raw_parts(data.cast::<T>(), perm.len()) };
    kernels::argsort(values, perm, kind, descending)
}

/// The order of two long doubles.
///
/// # Safety
/// Both pointers must be valid and aligned.
unsafe fn compare_long_doubles(a: *const u8, b: *const u8) -> Result<Ordering, Infallible> {
    // SAFETY: guaranteed by the caller.
    let (a, b) = unsafe { (&*a.cast::<f64>(), &*b.cast::<f64>()) };
    Ok(if a.less(b) {
        Ordering::Less
    } else if b.less(a) {
        Ordering::Greater
    } else {
        Ordering::Equal
    })
}

fn out_of_memory(error: SortError<Infallible>) -> NoMemory {
    match error {
        SortError::NoMemory => NoMemory,
        SortError::Compare(never) => match never {},
    }
}

/// [`sort_typed`] without vector instructions, in ascending order.
unsafe fn sort_long_doubles(
    data: *mut u8,
    n: usize,
    kind: SortKind,
    _: bool,
) -> Result<(), NoMemory> {
    // SAFETY: the caller passes `n` elements, and the comparisons get pointers to them.
    let result = unsafe {
        generic::sort(data, n, size_of::<f64>(), kind, |a, b| {
            compare_long_doubles(a, b)
        })
    };
    result.map_err(out_of_memory)
}

/// [`argsort_typed`] without vector instructions, in ascending order.
unsafe fn argsort_long_doubles(
    data: *const u8,
    perm: &mut [isize],
    kind: SortKind,
    _: bool,
) -> Result<(), NoMemory> {
    lexsort::start(perm);
    let (perm, n) = (perm.as_mut_ptr(), perm.len());
    // SAFETY: the caller passes `n` elements, and the comparisons get pointers to them.
    let result = unsafe {
        generic::argsort(data, perm, n, size_of::<f64>(), kind, |a, b| {
            compare_long_doubles(a, b)
        })
    };
    result.map_err(out_of_memory)
}

impl Method {
    /// `dtype` must be in native byte order.
    fn new(dtype: &DType, kind: SortKind, descending: bool) -> Result<Method> {
        fn typed<T: SortKey>() -> Method {
            Method::Typed {
                sort: sort_typed::<T>,
                argsort: argsort_typed::<T>,
            }
        }
        Ok(match dtype.num() {
            TypeNum::Datetime | TypeNum::Timedelta => typed::<Datetime64>(),
            // NumPy does not sort long doubles with vector instructions, which leave
            // equal elements in another order.
            TypeNum::LongDouble
                if !rnp_math::NATIVE_EXTENDED && kind == SortKind::Quick && !descending =>
            {
                Method::Typed {
                    sort: sort_long_doubles,
                    argsort: argsort_long_doubles,
                }
            }
            num => match_numeric!(num, T => typed::<T>(), _ => match chars(dtype) {
                Some(chars) => Method::Text(chars),
                None => Method::Generic(Comparator::for_private_copies(dtype)?),
            }),
        })
    }
}

/// Combines the outcome of a generic sort with the error of a comparison during it.
///
/// Comparisons never fail as far as the sort knows, because NumPy's sorts continue
/// after an exception and leave some permutation of the elements behind.
pub(super) fn finish(
    result: Result<(), SortError<Infallible>>,
    error: Option<Error>,
) -> Result<()> {
    match (error, result) {
        (Some(error), _) => Err(error),
        (None, Err(SortError::NoMemory)) => Err(no_memory()),
        (None, Ok(())) => Ok(()),
    }
}

impl Sorter {
    /// Chooses the sort for a dtype. The elements have to be in native byte order when
    /// they are sorted, apart from fields of structs. Those that contain objects must be
    /// private copies.
    pub fn new(dtype: &DType, kind: SortKind, descending: bool) -> Result<Sorter> {
        Ok(Sorter {
            method: Method::new(&native(dtype), kind, descending)?,
            itemsize: dtype.itemsize(),
            kind,
            descending,
        })
    }

    /// Uses the method of a user-defined class.
    pub fn with_method(
        method: &'static dyn SortMethod,
        dtype: &DType,
        flags: SortFlags,
    ) -> Result<Sorter> {
        method.check(flags)?;
        Ok(Sorter {
            method: Method::User(method, native(dtype), flags),
            itemsize: dtype.itemsize(),
            kind: SortKind::Quick,
            descending: false,
        })
    }

    /// Whether to use mergesort instead of timsort, as NumPy does for `StringDType`.
    ///
    /// Although both are stable, the results can differ: a missing string is larger than
    /// all others, even than another missing one.
    fn is_mergesort(&self, cmp: &Comparator) -> bool {
        matches!(cmp.0, Rule::VString(_)) && self.kind == SortKind::Stable
    }

    /// Sorts `n` elements. If a comparison fails, some permutation of them is left.
    ///
    /// # Safety
    /// The elements must be contiguous, aligned, valid and writable.
    pub unsafe fn sort(&self, data: *mut u8, n: usize) -> Result<()> {
        let (size, kind, descending) = (self.itemsize, self.kind, self.descending);
        // SAFETY: guaranteed by the caller; the comparisons get pointers to elements.
        unsafe {
            match &self.method {
                Method::Typed { sort, .. } => {
                    sort(data, n, kind, descending).map_err(|_| no_memory())
                }
                Method::Text(chars) => {
                    strings::sort(data, n, size, *chars, kind, descending).map_err(|_| no_memory())
                }
                Method::User(method, dtype, flags) => method.sort(dtype, *flags, data, n),
                Method::Generic(cmp) => {
                    let mut error = None;
                    let order = |a, b| Ok(cmp.order(a, b, &mut error));
                    let result = if self.is_mergesort(cmp) {
                        generic::mergesort(data, n, size, order)
                    } else {
                        generic::sort(data, n, size, kind, order)
                    };
                    finish(result, error)
                }
            }
        }
    }

    /// Fills `perm` with the indices that sort as many elements.
    ///
    /// # Safety
    /// The elements must be contiguous, aligned and valid.
    pub unsafe fn argsort(&self, data: *const u8, perm: &mut [isize]) -> Result<()> {
        let (size, kind, descending) = (self.itemsize, self.kind, self.descending);
        let n = perm.len();
        // SAFETY: guaranteed by the caller; the permutations contain the indices of the
        // elements, and the comparisons get pointers to them.
        unsafe {
            match &self.method {
                Method::Typed { argsort, .. } => {
                    argsort(data, perm, kind, descending).map_err(|_| no_memory())
                }
                Method::Text(chars) => {
                    lexsort::start(perm);
                    let perm = perm.as_mut_ptr();
                    strings::argsort(data, perm, n, size, *chars, kind, descending)
                        .map_err(|_| no_memory())
                }
                Method::User(method, dtype, flags) => {
                    lexsort::start(perm);
                    method.argsort(dtype, *flags, data, perm)
                }
                Method::Generic(cmp) => {
                    lexsort::start(perm);
                    let perm = perm.as_mut_ptr();
                    let mut error = None;
                    let order = |a, b| Ok(cmp.order(a, b, &mut error));
                    let result = if self.is_mergesort(cmp) {
                        generic::argmergesort(data, perm, n, size, order)
                    } else {
                        generic::argsort(data, perm, n, size, kind, order)
                    };
                    finish(result, error)
                }
            }
        }
    }
}
