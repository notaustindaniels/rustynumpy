//! `np.maximum`, `np.minimum`, `np.fmax` and `np.fmin` for floating point numbers, ported
//! from `loops_minmax.dispatch.c.src`.
//!
//! Zeros of different signs are equal, so which one is the result depends on the order of
//! the operands, and for reductions on the order in which they combine the elements. Both
//! differ between instruction sets, and are as in NumPy's binaries for x86-64.

use super::drive::{
    Column, broadcast_value, independent, is_reduction, quiet, reducing, zip, zip_in_order,
};
use super::isa::{Body, plain};
use super::vector::{self, has_vector_strides, per_vector};
use crate::math::{Float, fpstatus, real};
use crate::ufunc::LoopFn;
use std::hint::black_box;
use std::marker::PhantomData;

/// The loop of `np.maximum` (`MAX`) or `np.minimum`, or, if `IGNORE_NAN`, of `np.fmax` or
/// `np.fmin`.
pub(super) struct Extremum<T, const MAX: bool, const IGNORE_NAN: bool>(PhantomData<T>);

impl<T, const MAX: bool, const IGNORE_NAN: bool> Extremum<T, MAX, IGNORE_NAN> {
    pub(super) const NEW: Self = Extremum(PhantomData);
}

impl<T, const MAX: bool, const IGNORE_NAN: bool> Clone for Extremum<T, MAX, IGNORE_NAN> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const MAX: bool, const IGNORE_NAN: bool> Copy for Extremum<T, MAX, IGNORE_NAN> {}

impl<T: Float, const MAX: bool, const IGNORE_NAN: bool> Body for Extremum<T, MAX, IGNORE_NAN> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe {
            if is_reduction(args, steps) {
                per_vector!(WIDTH, reduction::<T, MAX, IGNORE_NAN>(args, dims, steps));
            } else {
                per_vector!(WIDTH, elementwise::<T, MAX, IGNORE_NAN>(args, dims, steps));
            }
        }
        fpstatus::clear();
    }
}

/// The function for two numbers.
///
/// For x86 this is what `maxps` and `minps` compute, followed by one selection.
/// For Arm, FMAX and FMIN order negative zero before positive zero.
#[inline(always)]
fn extremum<T: Float, const MAX: bool, const IGNORE_NAN: bool>(a: T, b: T) -> T {
    if cfg!(target_arch = "aarch64") && a == b {
        return if MAX != a.is_sign_negative() { a } else { b };
    }
    let greater = if MAX { a > b } else { a < b };
    let unordered = if IGNORE_NAN { b.is_nan() } else { a.is_nan() };
    if greater || unordered { a } else { b }
}

/// NumPy's non-vectorized long double loops use the same eight independent
/// accumulators for contiguous as well as strided reductions.
pub(super) fn extended<const MAX: bool, const IGNORE_NAN: bool>() -> LoopFn {
    use rnp_math::LongDouble as L;
    plain(quiet(reducing(
        zip_in_order(single_extremum::<L, MAX, IGNORE_NAN>),
        reduce_strided::<L, MAX, IGNORE_NAN>,
    )))
}

/// The function for two numbers that NumPy does not put into vectors. It has the C
/// functions for them, which do not ignore signalling NaNs.
#[inline(always)]
pub(super) fn single_extremum<T: Float, const MAX: bool, const IGNORE_NAN: bool>(a: T, b: T) -> T {
    if size_of::<T>() > 8 {
        // scalar_max_l and scalar_min_l keep the left operand for ties.
        // For the NaN-ignoring operations the platform's fmaxl and fminl
        // decide which signed zero survives.
        if IGNORE_NAN {
            return if MAX { a.max(b) } else { a.min(b) };
        }
        let keep = if MAX { a >= b } else { a <= b };
        return if keep || a.is_nan() { a } else { b };
    }
    if cfg!(target_arch = "aarch64") {
        if let Some(nan) = quiet_signal(a, b) {
            return nan;
        }
        return extremum::<T, MAX, IGNORE_NAN>(a, b);
    }
    match (MAX, IGNORE_NAN) {
        (true, false) => real::maximum(a, b),
        (false, false) => real::minimum(a, b),
        (true, true) => real::fmax(a, b),
        (false, true) => real::fmin(a, b),
    }
}

/// Quiet a signalling NaN in either input without losing its sign or payload.
#[inline(always)]
pub(super) fn quiet_signal<T: Float>(a: T, b: T) -> Option<T> {
    let quiet = 1_u128 << (T::SIGNIFICAND_BITS - 1);
    for x in [a, b] {
        if x.is_nan() && x.raw_bits() & quiet == 0 {
            return Some(T::from_raw_bits(x.raw_bits() | quiet));
        }
    }
    None
}

/// [`extremum`] of the elements of two vectors.
///
/// # Safety
/// See [`vector::max`].
#[inline(always)]
unsafe fn vector_extremum<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    a: [T; N],
    b: [T; N],
) -> [T; N] {
    // SAFETY: forwarded from the caller.
    let mut r = unsafe {
        if MAX {
            vector::max(a, b)
        } else {
            vector::min(a, b)
        }
    };
    for i in 0..N {
        let x = if IGNORE_NAN { b[i] } else { a[i] };
        // The compiler makes the first form a mask of the instruction, for which one needs
        // AVX-512. Otherwise the second form is better.
        r[i] = if N * size_of::<T>() == 64 {
            if is_ordered(x) { r[i] } else { a[i] }
        } else {
            if x.is_nan() { a[i] } else { r[i] }
        };
    }
    r
}

/// Whether the number is not NaN. Not the same as `!x.is_nan()` for the compiler, which
/// turns that into a condition for NaN with exchanged consequences.
#[inline(always)]
#[allow(clippy::eq_op)]
fn is_ordered<T: Float>(x: T) -> bool {
    x == x
}

/// For which elements after the last whole vector the operands of [`extremum`] are
/// exchanged, as a mask that starts with the first of them.
///
/// NumPy calls the C functions `fmax` and `fmin` where it does not use vectors. The
/// compiler considers them to be commutative, and chose an order of the operands for each
/// copy of the code.
#[inline(always)]
fn exchanged<T, const N: usize>(strides: [isize; 3]) -> u32 {
    if !cfg!(target_arch = "x86_64") {
        return 0;
    }
    let contiguous = strides == [size_of::<T>() as isize; 3];
    match (size_of::<T>(), N) {
        (4, 4) | (8, 4) => 0b11,
        (4, 8) if contiguous => 0b1111,
        (4, 16) if contiguous => 0b1,
        (8, 8) if contiguous => 0b11_0111,
        (8, 8) if strides.iter().all(|&stride| stride >= 0) => 0b1,
        _ => 0,
    }
}

/// The loop for two inputs, `N` elements at a time.
///
/// # Safety
/// As for [`Body::run`], where `N` elements are as large as a vector.
#[inline(always)]
unsafe fn elementwise<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let n = dims[0] as usize;
    let a = (args[0].cast_const(), steps[0]);
    let b = (args[1].cast_const(), steps[1]);
    let r = (args[2], steps[2]);
    let size = size_of::<T>() as isize;
    let load = |(p, _): (*const u8, isize)| {
        // SAFETY: called with an input that is contiguous.
        move |i: usize| unsafe { p.cast::<T>().add(i).cast::<[T; N]>().read() }
    };
    let exchanged = if IGNORE_NAN {
        exchanged::<T, N>([a.1, b.1, r.1])
    } else {
        0
    };
    // SAFETY: forwarded from the caller. The conditions are those of `overlapping`, and
    // independent elements may be computed in any order.
    unsafe {
        let independent = independent::<T, T>(a, r, n) && independent::<T, T>(b, r, n);
        if n >= N && r.1 == size && independent {
            let to = r.0.cast();
            if a.1 == size && b.1 == size {
                let (x, y) = (load(a), load(b));
                return overlapping::<T, MAX, IGNORE_NAN, N>(x, y, to, n, exchanged);
            }
            if a.1 == size
                && let Some(y) = broadcast_value::<T, T>(b, r, n)
            {
                let (x, y) = (load(a), |_| [y; N]);
                return overlapping::<T, MAX, IGNORE_NAN, N>(x, y, to, n, exchanged);
            }
            if b.1 == size
                && let Some(x) = broadcast_value::<T, T>(a, r, n)
            {
                let (x, y) = (|_| [x; N], load(b));
                return overlapping::<T, MAX, IGNORE_NAN, N>(x, y, to, n, exchanged);
            }
        }
        if !independent || !has_vector_strides::<T>(N * size_of::<T>(), &[a.1, b.1], r.1) {
            return zip(single_extremum::<T, MAX, IGNORE_NAN>).run::<0>(args, dims, steps);
        }
        let whole = n - n % N;
        zip(extremum::<T, MAX, IGNORE_NAN>).run::<0>(args, &[whole as isize], steps);
        for i in whole..n {
            let at = |k: usize| args[k].wrapping_offset(i as isize * steps[k]).cast::<T>();
            let (x, y) = (at(0).read(), at(1).read());
            at(2).write(if exchanged >> (i - whole) & 1 == 1 {
                single_extremum::<T, MAX, IGNORE_NAN>(y, x)
            } else {
                single_extremum::<T, MAX, IGNORE_NAN>(x, y)
            });
        }
    }
}

/// Computes `n` elements of `r`, at least `N`. The functions give the operands for the
/// elements from an index on. For the last argument see [`exchanged`].
///
/// # Safety
/// `r` must be valid for writing them. See also [`vector::max`].
#[inline(always)]
unsafe fn overlapping<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    a: impl Fn(usize) -> [T; N],
    b: impl Fn(usize) -> [T; N],
    r: *mut T,
    n: usize,
    exchanged: u32,
) {
    // `rest` is the number of elements at the end for which NumPy does not use vectors.
    let compute = |i: usize, rest: usize| {
        let (x, y) = (a(i), b(i));
        // SAFETY: forwarded from the caller; `i + N` is at most `n`.
        unsafe {
            let mut extrema = vector_extremum::<T, MAX, IGNORE_NAN, N>(x, y);
            if IGNORE_NAN {
                for k in 0..rest {
                    let at = N - rest + k;
                    extrema[at] = if exchanged >> k & 1 == 1 {
                        single_extremum::<T, MAX, IGNORE_NAN>(y[at], x[at])
                    } else {
                        single_extremum::<T, MAX, IGNORE_NAN>(x[at], y[at])
                    };
                }
            }
            r.add(i).cast::<[T; N]>().write(extrema);
        }
    };
    let whole = n - n % N;
    for i in (0..whole).step_by(N) {
        compute(i, 0);
    }
    if whole != n {
        // The last vector contains some elements for the second time. That is harmless even
        // if the result replaces an input: combining it with the other one again does not
        // change it.
        compute(n - N, n % N);
    }
}

/// The loop for a reduction.
///
/// # Safety
/// As for [`elementwise`].
#[inline(always)]
unsafe fn reduction<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let acc = args[0].cast::<T>();
    // SAFETY: forwarded from the caller. The accumulator is not one of the elements that
    // are combined with it.
    unsafe {
        let items = Column::<T>::new(args[1], steps[1], dims[0] as usize);
        *acc = match items.as_slice() {
            Some(items) => reduce_slice::<T, MAX, IGNORE_NAN, N>(*acc, items),
            None => reduce_strided::<T, MAX, IGNORE_NAN>(*acc, items),
        };
    }
}

/// `simd_reduce_c_@intrin@_@sfx@`, for vectors of `N` numbers.
///
/// # Safety
/// See [`vector::max`].
#[inline(always)]
unsafe fn reduce_slice<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    init: T,
    items: &[T],
) -> T {
    if items.is_empty() {
        return init;
    }
    // SAFETY: forwarded from the caller.
    let op = |a, b| unsafe { vector_extremum::<T, MAX, IGNORE_NAN, N>(a, b) };
    let (vectors, rest) = items.as_chunks::<N>();
    let (groups, vectors) = vectors.as_chunks::<8>();
    let mut acc = [init; N];
    for v in groups {
        let first = op(op(v[0], v[1]), op(v[2], v[3]));
        let second = op(op(v[4], v[5]), op(v[6], v[7]));
        acc = op(acc, op(first, second));
    }
    for v in vectors {
        acc = op(acc, *v);
    }
    // The compiler would keep the elements apart from each other in the loops above, if it
    // knew that this looks at them one by one.
    let acc = black_box(acc);
    // SAFETY: forwarded from the caller.
    let acc = unsafe { across::<T, MAX, IGNORE_NAN, N>(acc) };
    // See `exchanged`.
    let exchanged = IGNORE_NAN && cfg!(target_arch = "x86_64") && N > 2;
    rest.iter().fold(acc, |acc, &x| {
        if exchanged {
            single_extremum::<T, MAX, IGNORE_NAN>(x, acc)
        } else {
            single_extremum::<T, MAX, IGNORE_NAN>(acc, x)
        }
    })
}

/// The extremum of the elements of one vector (`npyv_reduce_max_f32` and relatives).
///
/// # Safety
/// See [`vector::max`].
#[inline(always)]
unsafe fn across<T: Float, const MAX: bool, const IGNORE_NAN: bool, const N: usize>(
    mut v: [T; N],
) -> T {
    let mut nan = [false; N];
    for i in 0..N {
        nan[i] = v[i].is_nan();
    }
    if IGNORE_NAN {
        if nan.iter().fold(true, |all, &nan| all & nan) {
            return v[0];
        }
        let neutral = if MAX { T::NEG_INFINITY } else { T::INFINITY };
        for i in 0..N {
            v[i] = if nan[i] { neutral } else { v[i] };
        }
    } else if nan.iter().fold(false, |any, &nan| any | nan) {
        return T::NAN;
    }
    // SAFETY: forwarded from the caller. An instruction set has the instructions for smaller
    // vectors, too.
    unsafe {
        if N > 8 {
            combine_halves::<T, MAX, N, 8>(&mut v);
        }
        if N > 4 {
            combine_halves::<T, MAX, N, 4>(&mut v);
        }
        if N > 2 {
            combine_halves::<T, MAX, N, 2>(&mut v);
        }
        combine_halves::<T, MAX, N, 1>(&mut v);
    }
    v[0]
}

/// Combines the first `HALF` elements of a vector of `N` numbers with the next ones.
///
/// # Safety
/// See [`vector::max`].
#[inline(always)]
unsafe fn combine_halves<T: Float, const MAX: bool, const N: usize, const HALF: usize>(
    v: &mut [T; N],
) {
    let lower: [T; HALF] = std::array::from_fn(|i| v[i]);
    let upper: [T; HALF] = std::array::from_fn(|i| v[HALF + i]);
    // For AVX-512 NumPy uses a compiler intrinsic that has them the other way round, except
    // within the smallest vector.
    let (a, b) = if N * size_of::<T>() == 64 && HALF * size_of::<T>() >= 16 {
        (upper, lower)
    } else {
        (lower, upper)
    };
    // SAFETY: forwarded from the caller.
    let extrema = unsafe {
        if MAX {
            vector::max(a, b)
        } else {
            vector::min(a, b)
        }
    };
    v[..HALF].copy_from_slice(&extrema);
}

/// The reduction of numbers that are not contiguous, for all instruction sets.
#[inline(always)]
fn reduce_strided<T: Float, const MAX: bool, const IGNORE_NAN: bool>(
    init: T,
    items: Column<T>,
) -> T {
    let op = single_extremum::<T, MAX, IGNORE_NAN>;
    let n = items.len();
    if n < 8 {
        return items.fold(init, op);
    }
    let mut m: [T; 8] = std::array::from_fn(|k| items.get(k));
    let whole = n - n % 8;
    for i in (8..whole).step_by(8) {
        for k in 0..8 {
            let x = items.get(i + k);
            // The x86 compiler also reverses the operands in the
            // eight independent fmaxl/fminl accumulators. The merge
            // and the scalar tail below keep their original order.
            m[k] = if IGNORE_NAN && cfg!(target_arch = "x86_64") {
                op(x, m[k])
            } else {
                op(m[k], x)
            };
        }
    }
    let first = op(op(m[0], m[1]), op(m[2], m[3]));
    let second = op(op(m[4], m[5]), op(m[6], m[7]));
    let acc = op(init, op(first, second));
    items.part(whole, n % 8).fold(acc, op)
}
