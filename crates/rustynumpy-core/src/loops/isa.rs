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

/// Instruction sets compiled for a built-in loop and the one selected
/// after the caller's CPU masks. The baseline is always last.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Targets {
    /// The choice for this process.
    pub current: Level,
    /// The compiled versions in priority order.
    pub available: &'static [Level],
}

pub(super) const AVX2: &[Level] = &[Level::X86V3, Level::Baseline];
pub(super) const AVX512: &[Level] = &[Level::X86V4, Level::X86V3, Level::Baseline];
pub(super) const AVX512_ONLY: &[Level] = &[Level::X86V4, Level::Baseline];

impl Targets {
    fn select(versions: &'static [Level], limit: Level) -> Self {
        let available = if cfg!(target_arch = "x86_64") {
            versions
        } else {
            &[Level::Baseline]
        };
        let current = available
            .iter()
            .copied()
            .find(|&v| v <= limit)
            .expect("baseline compiled");
        Self { current, available }
    }
}

/// Keep the dispatch decision alongside the function until registration.
/// The registered ufunc and its hot path still use the original LoopFn.
pub(super) struct Selected {
    pub func: LoopFn,
    pub targets: Option<Targets>,
}

impl Selected {
    pub(super) fn plain(func: LoopFn) -> Self {
        Self {
            func,
            targets: None,
        }
    }

    fn kernel(func: Kernel, targets: Targets) -> Self {
        Self {
            func: LoopFn::Kernel(func),
            targets: Some(targets),
        }
    }

    /// Some loops delegate vector selection to the math kernels, or
    /// (for dates) use the same level with their own calling convention.
    pub(super) fn math(mut self, versions: &'static [Level]) -> Self {
        self.targets = Some(Targets::select(versions, crate::math::simd::level()));
        self
    }
}

/// The loop compiled for the baseline only. For loops that spend their time in
/// functions or instructions that a better instruction set does not speed up.
pub(super) fn plain<B: Body>(_: B) -> Selected {
    Selected::plain(LoopFn::Kernel(Baseline::run::<B>))
}

/// The loop compiled for the baseline and for AVX2.
pub(super) fn avx2<B: Body>(body: B) -> Selected {
    let targets = Targets::select(AVX2, level());
    Selected::kernel(avx2_kernel(body, targets.current), targets)
}

fn avx2_kernel<B: Body>(_: B, current: Level) -> Kernel {
    match current {
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 | Level::X86V4 => X86V3::run::<B>,
        _ => Baseline::run::<B>,
    }
}

/// The loop compiled for the baseline, AVX2 and AVX-512. For loops that gain from
/// AVX-512's masks or from its instructions for 64-bit integers.
pub(super) fn avx512<B: Body>(_: B) -> Selected {
    let targets = Targets::select(AVX512, level());
    let func: Kernel = match targets.current {
        #[cfg(target_arch = "x86_64")]
        Level::X86V4 => X86V4::run::<B>,
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 => X86V3::run::<B>,
        _ => Baseline::run::<B>,
    };
    Selected::kernel(func, targets)
}

/// A loop that gets its arguments through `A`, for the same instruction sets as
/// [`avx512`].
pub(super) fn avx512_adapted<A: Adapter, B: Body>(_: B) -> Selected {
    let targets = Targets::select(AVX512, level());
    let func: Kernel = match targets.current {
        #[cfg(target_arch = "x86_64")]
        Level::X86V4 => adapted::<A, X86V4, B>,
        #[cfg(target_arch = "x86_64")]
        Level::X86V3 => adapted::<A, X86V3, B>,
        _ => adapted::<A, Baseline, B>,
    };
    Selected::kernel(func, targets)
}

/// The binary loop that computes `f(b, a)` if `body` computes `f(a, b)`.
pub(super) fn avx512_exchanged<B: Body>(body: B) -> Selected {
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
        chosen: target(avx2_kernel(Width, level())),
        usable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_limits_the_selected_loop_but_preserves_all_compiled_targets() {
        for variants in [AVX2, AVX512, AVX512_ONLY] {
            let masked = Targets::select(variants, Level::Baseline);
            assert_eq!(masked.current, Level::Baseline);
            assert_eq!(masked.available.last(), Some(&Level::Baseline));
            for limit in [Level::X86V3, Level::X86V4] {
                let chosen = Targets::select(variants, limit);
                assert_eq!(masked.available, chosen.available);
                assert!(chosen.current <= limit);
                assert!(chosen.available.contains(&chosen.current));
            }
        }
        let v3 = Targets::select(AVX512_ONLY, Level::X86V3);
        assert_eq!(v3.current, Level::Baseline);
    }

    #[test]
    fn report_matches_the_compiled_add_loop() {
        let rows: Vec<_> = crate::loops::targets().collect();
        let find = |name: &str, sig: &str| {
            rows.iter()
                .find(|(op, types, _)| *op == name && *types == sig)
                .map(|row| row.2)
        };
        let add = find("add", "dd->d").unwrap();
        let chosen = match add.current {
            Level::Baseline => None,
            Level::X86V3 => Some("X86_V3"),
            Level::X86V4 => Some("X86_V4"),
        };
        assert_eq!(chosen, probe().chosen);
        assert_eq!(find("add", "mm->m").unwrap().available, add.available);
        assert_eq!(find("multiply", "FF->F").unwrap().available, add.available);
        let greater = find("greater", "dd->?").unwrap();
        assert_eq!(greater, find("less", "dd->?").unwrap());
        assert_eq!(
            greater.available,
            Targets::select(AVX512, Level::Baseline).available
        );
        assert_eq!(
            find("exp", "d->d"),
            Some(Targets::select(AVX512_ONLY, crate::math::simd::level()))
        );
        assert_eq!(
            find("exp", "f->f"),
            Some(Targets::select(AVX512, crate::math::simd::level()))
        );
        assert!(find("exp", "dd->d").is_none());
        assert!(find("add", "OO->O").is_none());
        assert!(!rows.is_empty());
        for (_, _, target) in rows {
            assert!(target.available.contains(&target.current));
        }
    }
}
