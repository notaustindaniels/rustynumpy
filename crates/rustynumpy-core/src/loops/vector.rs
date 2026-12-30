//! Loops that need more than the compiler's own vectorisation.
//!
//! Functions of arrays that are a single instruction, and loops for functions that take so
//! long that computing whole vectors of them pays off even if the operands are not
//! contiguous.

use super::drive::{independent, map, zip};
use super::isa::Body;
use crate::math::Float;
use std::marker::PhantomData;

/// Calls a function whose last generic parameter is the number of elements of type `T`,
/// its first one, in a vector of `$width` bytes.
macro_rules! per_vector {
    ($width:expr, $f:ident::<$t:ident $(, $param:tt)*>($($arg:expr),*)) => {
        match $width / size_of::<$t>() {
            2 => $f::<$t $(, $param)*, 2>($($arg),*),
            4 => $f::<$t $(, $param)*, 4>($($arg),*),
            8 => $f::<$t $(, $param)*, 8>($($arg),*),
            _ => $f::<$t $(, $param)*, 16>($($arg),*),
        }
    };
}
pub(super) use per_vector;

/// Whether NumPy loads and stores vectors of `width` bytes if the elements of type `T` have
/// these distances (`npyv_loadable_stride_f32` and relatives).
///
/// If it needs instructions that gather and scatter, it makes unsigned numbers of the
/// distances to see whether they are too large, and therefore refuses negative ones.
#[inline(always)]
pub(super) fn has_vector_strides<T>(width: usize, inputs: &[isize], output: isize) -> bool {
    match width {
        32 if size_of::<T>() == 4 => inputs.iter().all(|&stride| stride >= 0),
        64 => output >= 0 && inputs.iter().all(|&stride| stride >= 0),
        _ => true,
    }
}

/// Defines a function of two arrays that uses the given instructions if the arrays have the
/// size of a vector, and `$scalar` for every element otherwise.
macro_rules! binary_instruction {
    (
        $(#[$doc:meta])*
        $name:ident = |$x:ident, $y:ident| $scalar:expr;
        $(($size:literal, $n:literal) => $instruction:ident)*
    ) => {
        $(#[$doc])*
        ///
        /// # Safety
        /// If `N` elements fill a vector, the CPU must have instructions for vectors of
        /// this size.
        #[inline(always)]
        pub(super) unsafe fn $name<T: Float, const N: usize>(a: [T; N], b: [T; N]) -> [T; N] {
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::*;
                use std::mem::transmute_copy;
                match (size_of::<T>(), N) {
                    // SAFETY: the caller answers for the instruction. The only types with
                    // the trait are `f32` and `f64`, so the size of the elements tells which
                    // it is, and arrays and vectors have the same layout.
                    $(($size, $n) => return unsafe {
                        transmute_copy(&$instruction(transmute_copy(&a), transmute_copy(&b)))
                    },)*
                    _ => {}
                }
            }
            std::array::from_fn(|i| {
                let ($x, $y) = (a[i], b[i]);
                $scalar
            })
        }
    };
}

binary_instruction! {
    /// Greater operand. Arm prefers positive zero on ties, x86 takes the second operand.
    ///
    /// The compiler would use this instruction by itself, but not if a selection for NaN
    /// follows, because it merges the conditions.
    max = |x, y| if x > y || (cfg!(target_arch = "aarch64") && x == y && !x.is_sign_negative()) { x } else { y };
    (8, 2) => _mm_max_pd
    (4, 4) => _mm_max_ps
    (8, 4) => _mm256_max_pd
    (4, 8) => _mm256_max_ps
    (8, 8) => _mm512_max_pd
    (4, 16) => _mm512_max_ps
}

binary_instruction! {
    /// Lesser operand. Arm prefers negative zero on ties, x86 takes the second operand.
    min = |x, y| if x < y || (cfg!(target_arch = "aarch64") && x == y && x.is_sign_negative()) { x } else { y };
    (8, 2) => _mm_min_pd
    (4, 4) => _mm_min_ps
    (8, 4) => _mm256_min_pd
    (4, 8) => _mm256_min_ps
    (8, 8) => _mm512_min_pd
    (4, 16) => _mm512_min_ps
}

binary_instruction! {
    /// `a / b`
    ///
    /// The compiler hesitates to collect scalars for this instruction.
    divide = |x, y| x / y;
    (8, 2) => _mm_div_pd
    (4, 4) => _mm_div_ps
    (8, 4) => _mm256_div_pd
    (4, 8) => _mm256_div_ps
    (8, 8) => _mm512_div_pd
    (4, 16) => _mm512_div_ps
}

/// A slow function of `ARGS` numbers.
pub(super) trait Function<T, const ARGS: usize>: Copy + 'static {
    fn scalar(x: [T; ARGS]) -> T;

    /// The function for all elements of vectors.
    ///
    /// # Safety
    /// See [`divide`].
    unsafe fn vector<const N: usize>(x: [[T; N]; ARGS]) -> [T; N];
}

/// `a / b`
#[derive(Clone, Copy)]
pub(super) struct Divide;

impl<T: Float> Function<T, 2> for Divide {
    #[inline(always)]
    fn scalar([a, b]: [T; 2]) -> T {
        a / b
    }

    #[inline(always)]
    unsafe fn vector<const N: usize>([a, b]: [[T; N]; 2]) -> [T; N] {
        // SAFETY: forwarded from the caller.
        unsafe { divide(a, b) }
    }
}

/// `1 / x`
#[derive(Clone, Copy)]
pub(super) struct Reciprocal;

impl<T: Float> Function<T, 1> for Reciprocal {
    #[inline(always)]
    fn scalar([x]: [T; 1]) -> T {
        T::ONE / x
    }

    #[inline(always)]
    unsafe fn vector<const N: usize>([x]: [[T; N]; 1]) -> [T; N] {
        // SAFETY: forwarded from the caller.
        unsafe { divide([T::ONE; N], x) }
    }
}

/// The square root.
#[derive(Clone, Copy)]
pub(super) struct SquareRoot;

impl<T: Float> Function<T, 1> for SquareRoot {
    #[inline(always)]
    fn scalar([x]: [T; 1]) -> T {
        x.sqrt()
    }

    #[inline(always)]
    unsafe fn vector<const N: usize>([x]: [[T; N]; 1]) -> [T; N] {
        x.map(T::sqrt)
    }
}

/// The loop of a [`Function`] of `ARGS` numbers. It collects operands with strides in
/// vectors.
pub(super) struct Collected<T, F, const ARGS: usize>(PhantomData<(T, F)>);

impl<T, F, const ARGS: usize> Collected<T, F, ARGS> {
    pub(super) const NEW: Self = Collected(PhantomData);
}

impl<T, F, const ARGS: usize> Clone for Collected<T, F, ARGS> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, F, const ARGS: usize> Copy for Collected<T, F, ARGS> {}

/// Whether all operands are contiguous or a single value, so that the ordinary loops are
/// vectorised.
#[inline(always)]
fn is_simple<T>(steps: &[isize]) -> bool {
    steps
        .iter()
        .all(|&s| s == 0 || s == size_of::<T>() as isize)
}

impl<T: Float, F: Function<T, 1>> Body for Collected<T, F, 1> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe {
            if is_simple::<T>(&steps[..2]) {
                map(|x: T| F::scalar([x])).run::<WIDTH>(args, dims, steps);
            } else {
                per_vector!(WIDTH, strided::<T, F, 1>(args, dims, steps));
            }
        }
    }
}

impl<T: Float, F: Function<T, 2>> Body for Collected<T, F, 2> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe {
            if is_simple::<T>(&steps[..3]) {
                zip(|a: T, b: T| F::scalar([a, b])).run::<WIDTH>(args, dims, steps);
            } else {
                per_vector!(WIDTH, strided::<T, F, 2>(args, dims, steps));
            }
        }
    }
}

/// The loop for operands with any strides, `N` elements at a time if possible.
///
/// # Safety
/// As for [`Body::run`], where `N` elements are as large as a vector.
#[inline(always)]
unsafe fn strided<T: Float, F: Function<T, ARGS>, const ARGS: usize, const N: usize>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let n = dims[0] as usize;
    let inputs: [(*const u8, isize); ARGS] =
        std::array::from_fn(|k| (args[k].cast_const(), steps[k]));
    let (r, sr) = (args[ARGS], steps[ARGS]);
    // SAFETY: the callers pass indices below `n`.
    let load = |(p, s): (*const u8, isize), i: usize| unsafe {
        p.wrapping_offset(i as isize * s).cast::<T>().read()
    };
    // SAFETY: as above.
    let store = |i: usize, y: T| unsafe {
        r.wrapping_offset(i as isize * sr).cast::<T>().write(y);
    };
    let any_order = inputs
        .iter()
        .all(|&input| independent::<T, T>(input, (r, sr), n));
    let whole = if any_order { n - n % N } else { 0 };
    for start in (0..whole).step_by(N) {
        let x = inputs.map(|input| std::array::from_fn(|k| load(input, start + k)));
        // SAFETY: forwarded from the caller.
        let y: [T; N] = unsafe { F::vector(x) };
        for (k, y) in y.into_iter().enumerate() {
            store(start + k, y);
        }
    }
    for i in whole..n {
        store(i, F::scalar(inputs.map(|input| load(input, i))));
    }
}
