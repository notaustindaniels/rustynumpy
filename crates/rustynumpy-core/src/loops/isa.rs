//! Compiles loops for several instruction sets and picks one for this machine.
//!
//! This takes the place of NumPy's `*.dispatch.c.src` files, which are compiled
//! once per CPU baseline. A loop is a [`Body`]: a value without data, usually a
//! wrapper around a closure. Its code is inlined into functions that differ only in
//! their `target_feature` attribute, and one of these becomes the
//! [`Kernel`] that callers see.

use super::dot::DotFn;
use crate::error::Result;
use crate::math::simd::Level;
use crate::ufunc::{Kernel, LoopFn};
use std::ptr::NonNull;

/// The best instruction set that loops may use. This is at most the one that
/// [`crate::math::simd`] uses, so its limit also applies here.
fn level() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        // The level does not promise the other extensions of `X86V3::run`, but every CPU
        // with AVX2 has them.
        let complete = is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("movbe");
        if complete {
            return crate::math::simd::level();
        }
    }
    Level::Baseline
}

/// An inner loop without data. The arguments are those of a [`Kernel`].
///
/// `WIDTH` is the size in bytes of the vectors of the instruction set that the loop
/// is compiled for. Implementations must be `#[inline(always)]`, or they would be
/// compiled for the baseline only.
pub(super) trait Body: Copy + 'static {
    /// # Safety
    /// As for a [`Kernel`]: every element that `args`, `dims` and `steps` describe
    /// must be valid for the access the loop makes.
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]);
}

/// The vector width of the baseline, SSE2 or NEON.
const BASELINE_WIDTH: usize = 16;

/// Makes the value of a type that has only one.
///
/// Function pointers cannot capture anything, so this is how the code behind them
/// gets hold of the closure that [`plain`] and the others were given.
#[inline(always)]
pub(super) fn instance<B: Copy + 'static>() -> B {
    const { assert!(size_of::<B>() == 0, "loops must not capture anything") };
    // SAFETY: reading a value without bytes from an aligned pointer is always
    // allowed, and that the type is inhabited was shown by whoever passed a value of
    // it to one of the functions below. It is Copy, so making another one is fine.
    unsafe { NonNull::<B>::dangling().read() }
}

/// One way to compile a loop. The implementations are the instruction sets.
trait Target {
    /// # Safety
    /// As for [`Body::run`], and the CPU must have the instructions.
    unsafe fn run<B: Body>(args: &[*mut u8], dims: &[isize], steps: &[isize]);
}

struct Baseline;

impl Target for Baseline {
    unsafe fn run<B: Body>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe { instance::<B>().run::<BASELINE_WIDTH>(args, dims, steps) }
    }
}

#[cfg(target_arch = "x86_64")]
struct X86V3;

#[cfg(target_arch = "x86_64")]
impl Target for X86V3 {
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt,popcnt,f16c,movbe")]
    unsafe fn run<B: Body>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe { instance::<B>().run::<32>(args, dims, steps) }
    }
}

#[cfg(target_arch = "x86_64")]
struct X86V4;

#[cfg(target_arch = "x86_64")]
impl Target for X86V4 {
    #[target_feature(
        enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma,bmi1,bmi2,lzcnt,popcnt,f16c,movbe"
    )]
    unsafe fn run<B: Body>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe { instance::<B>().run::<64>(args, dims, steps) }
    }
}

/// Rearranges the arguments of a loop into those of another one, so that both can share
/// the compiled code.
pub(super) trait Adapter: 'static {
    /// Calls `run` with different arguments.
    ///
    /// # Safety
    /// As for a [`Kernel`], where `run` has a contract of its own for the arguments it
    /// gets.
    unsafe fn adapt(args: &[*mut u8], dims: &[isize], steps: &[isize], run: Kernel);
}

/// Calls a binary loop with the inputs in the other order, which makes `greater` out of
/// `less`.
pub(super) struct Exchanged;

impl Adapter for Exchanged {
    #[inline(always)]
    unsafe fn adapt(args: &[*mut u8], dims: &[isize], steps: &[isize], run: Kernel) {
        // SAFETY: forwarded from the caller.
        unsafe {
            run(
                &[args[1], args[0], args[2]],
                dims,
                &[steps[1], steps[0], steps[2]],
            )
        }
    }
}

unsafe fn adapted<A: Adapter, T: Target, B: Body>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    // SAFETY: forwarded from the caller.
    unsafe { A::adapt(args, dims, steps, T::run::<B>) }
}

/// The loop compiled for the baseline only. For loops that spend their time in
/// functions or instructions that a better instruction set does not speed up.
pub(super) fn plain<B: Body>(_: B) -> LoopFn {
    LoopFn::Kernel(Baseline::run::<B>)
}

/// The loop compiled for the baseline and for AVX2.
pub(super) fn avx2<B: Body>(body: B) -> LoopFn {
    LoopFn::Kernel(avx2_kernel(body))
}

fn avx2_kernel<B: Body>(_: B) -> Kernel {
    match level() {
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 | Level::X86V4 => X86V3::run::<B>,
        _ => Baseline::run::<B>,
    }
}

/// The loop compiled for the baseline, AVX2 and AVX-512. For loops that gain from
/// AVX-512's masks or from its instructions for 64-bit integers.
pub(super) fn avx512<B: Body>(_: B) -> LoopFn {
    LoopFn::Kernel(match level() {
        #[cfg(target_arch = "x86_64")]
        Level::X86V4 => X86V4::run::<B>,
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 => X86V3::run::<B>,
        _ => Baseline::run::<B>,
    })
}

/// A loop that gets its arguments through `A`, for the same instruction sets as
/// [`avx512`].
pub(super) fn avx512_adapted<A: Adapter, B: Body>(_: B) -> LoopFn {
    LoopFn::Kernel(match level() {
        #[cfg(target_arch = "x86_64")]
        Level::X86V4 => adapted::<A, X86V4, B>,
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 => adapted::<A, X86V3, B>,
        _ => adapted::<A, Baseline, B>,
    })
}

/// The binary loop that computes `f(b, a)` if `body` computes `f(a, b)`.
pub(super) fn avx512_exchanged<B: Body>(body: B) -> LoopFn {
    avx512_adapted::<Exchanged, B>(body)
}

unsafe fn as_dot<T: Target, B: Body>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe {
        T::run::<B>(
            &[a.cast_mut(), b.cast_mut(), out],
            &[n as isize],
            &[sa, sb, 0],
        )
    };
    Ok(())
}

/// Makes an inner product out of a loop with two vectors and the result as operands, for
/// the same instruction sets as [`avx512`].
pub(super) fn avx512_dot<B: Body>(_: B) -> DotFn {
    match level() {
        #[cfg(target_arch = "x86_64")]
        Level::X86V4 => as_dot::<X86V4, B>,
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 => as_dot::<X86V3, B>,
        _ => as_dot::<Baseline, B>,
    }
}

/// The copies of a loop that this CPU can run, by NumPy's names for their instruction sets.
/// The baseline has none.
pub struct Copies {
    /// The one that callers get.
    pub chosen: Option<&'static str>,
    /// All of them, the best one first.
    pub usable: Vec<Option<&'static str>>,
}

/// Tries out which copies of a loop there are, for tests of the selection.
///
/// The loop is compiled for the baseline and for AVX2, and tells for which one it was.
pub fn probe() -> Copies {
    #[derive(Clone, Copy)]
    struct Width;

    impl Body for Width {
        #[inline(always)]
        unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], _: &[isize], _: &[isize]) {
            // SAFETY: the operand is a usize.
            unsafe { args[0].cast::<usize>().write(WIDTH) }
        }
    }

    fn target(copy: Kernel) -> Option<&'static str> {
        let mut width = 0_usize;
        // SAFETY: the operand is as `Width` expects it, and only copies for this CPU get
        // here.
        unsafe { copy(&[(&raw mut width).cast()], &[], &[]) };
        match width {
            BASELINE_WIDTH => None,
            32 => Some("X86_V3"),
            _ => Some("X86_V4"),
        }
    }

    let baseline = target(Baseline::run::<Width>);
    #[cfg(target_arch = "x86_64")]
    let usable = if level() >= Level::X86V3 {
        vec![target(X86V3::run::<Width>), baseline]
    } else {
        vec![baseline]
    };
    #[cfg(not(target_arch = "x86_64"))]
    let usable = vec![baseline];
    Copies {
        chosen: target(avx2_kernel(Width)),
        usable,
    }
}
