//! `add`, `subtract` and `multiply` on numbers (`loops_arithm_fp.dispatch.c.src`,
//! `loops_autovec.dispatch.c.src`, `loops.c.src`).

use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{Add, Mul, Neg, Sub};

use rustynumpy_math::fpe::{self, FpFlags};

use super::kernel::pairwise::{self, Summand};
use super::kernel::{Binary, CpuLevel, Kernel, binary, cpu_level, reorderable, select};
use crate::dtype::ClassPattern;
use crate::element::{Complex, Element, c64, c128, f16};
use crate::error::Result;
use crate::ufunc::logical_promoter;
use crate::ufunc::{LoopCtx, LoopFn, UFuncBuilder};

/// Value of a half precision number.
#[inline(always)]
pub(crate) fn half_to_f32(x: f16) -> f32 {
    x.to_f32()
}
/// Nearest half precision number. Overflow and underflow are reported as for
/// any other operation (`npy_float_to_half`).
#[inline(always)]
pub(crate) fn half_from_f32(x: f32) -> f16 {
    const SMALLEST_NORMAL: f32 = 6.103_515_6e-5;
    let h = f16::from_f32(x);
    if h.is_infinite() && x.is_finite() {
        fpe::raise(FpFlags::OVERFLOW);
    } else if x.abs() < SMALLEST_NORMAL && h.to_f32() != x {
        fpe::raise(FpFlags::UNDERFLOW);
    }
    h
}

/// Does this call reduce (`IS_BINARY_REDUCE`)?
#[inline(always)]
fn is_reduce(args: &[*mut u8], steps: &[isize]) -> bool {
    args[0] == args[2] && steps[0] == 0 && steps[2] == 0
}

/// `add` of `f32`, `f64` and complex numbers; reductions sum by halves.
struct AddFloat<T>(PhantomData<T>);
impl<T: Summand<Sum = T> + Add<Output = T>> Kernel for AddFloat<T> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        // `Binary` needs the type of the closure, not its value.
        #[inline(always)]
        unsafe fn elementwise<T: Element, F: Fn(T, T) -> T + Copy + 'static>(
            _: F,
            (c, args, dims, steps): (&LoopCtx, &[*mut u8], &[usize], &[isize]),
        ) -> Result<()> {
            unsafe { Binary::<T, T, T, F>::run(c, args, dims, steps) }
        }
        // NumPy sums complex numbers one by one if their distance is odd.
        let splits = T::PARTS == 1 || steps[1] % size_of::<T>() as isize == 0;
        unsafe {
            if is_reduce(args, steps) && splits {
                let start = T::read(args[0]);
                T::write(args[2], start + pairwise::sum::<T>(args[1], steps[1], dims[0]));
                return Ok(());
            }
            elementwise(|x: T, y: T| x + y, (c, args, dims, steps))
        }
    }
}

/// Operations on halves compute in single precision; a reduction rounds to half
/// precision only at its end.
struct Half<F, const SUM: bool>(PhantomData<F>);
impl<F: Fn(f32, f32) -> f32 + Copy + 'static, const SUM: bool> Kernel for Half<F, SUM> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = super::kernel::conjure::<F>();
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        unsafe {
            if is_reduce(args, steps) {
                let mut acc = half_to_f32(f16::read(a));
                if SUM {
                    acc += pairwise::sum::<f16>(b, steps[1], n);
                } else {
                    for i in 0..n as isize {
                        acc = f(acc, half_to_f32(f16::read(b.wrapping_offset(i * steps[1]))));
                    }
                }
                f16::write(o, half_from_f32(acc));
                return Ok(());
            }
            for i in 0..n as isize {
                let x = half_to_f32(f16::read(a.wrapping_offset(i * steps[0])));
                let y = half_to_f32(f16::read(b.wrapping_offset(i * steps[1])));
                f16::write(o.wrapping_offset(i * steps[2]), half_from_f32(f(x, y)));
            }
        }
        Ok(())
    }
}
fn half<F: Fn(f32, f32) -> f32 + Copy + 'static, const SUM: bool>(_: F) -> LoopFn {
    select::<Half<F, SUM>>()
}

/// Component type of a complex number.
trait Float:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    fn mul_add(self, b: Self, c: Self) -> Self;
}
impl Float for f32 {
    #[inline(always)]
    fn mul_add(self, b: f32, c: f32) -> f32 {
        f32::mul_add(self, b, c)
    }
}
impl Float for f64 {
    #[inline(always)]
    fn mul_add(self, b: f64, c: f64) -> f64 {
        f64::mul_add(self, b, c)
    }
}

/// Bytes `[low, high)` that `n` elements of `size` bytes cover.
#[inline(always)]
fn extent(p: *mut u8, step: isize, size: usize, n: usize) -> (usize, usize) {
    let last = (p as isize).wrapping_add(step.wrapping_mul(n as isize - 1)) as usize;
    let p = p as usize;
    (p.min(last), p.max(last).wrapping_add(size))
}

/// Product of complex numbers. NumPy's vector loops fuse one of the two products
/// of each component (`FUSED`) where the CPU can, but not in reductions, on
/// partially overlapping operands, for elements that are not aligned and for some
/// strides of single precision.
struct MulComplex<T, const FUSED: bool>(PhantomData<T>);
impl<T: Float + 'static, const FUSED: bool> Kernel for MulComplex<T, FUSED>
where
    Complex<T>: Element,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        let (sa, sb, so) = (steps[0], steps[1], steps[2]);
        if n == 0 {
            return Ok(());
        }
        let z = size_of::<Complex<T>>();
        let plain = |x: Complex<T>, y: Complex<T>| {
            Complex::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re)
        };
        let fused = |x: Complex<T>, y: Complex<T>| {
            Complex::new(x.re.mul_add(y.re, -(x.im * y.im)), x.re.mul_add(y.im, x.im * y.re))
        };
        let part = size_of::<T>() as isize;
        let (from, to) = extent(o, so, z, n);
        // Operands are in the way of each other unless they are apart or the same.
        let clear = |p: *mut u8, s: isize| {
            let (lo, hi) = extent(p, s, z, n);
            (lo == from && hi == to) || lo >= to || hi <= from
        };
        // `npyv_loadable_stride_f32` for AVX2, where backward strides count as too large.
        let loadable = |s: isize| part != 4 || (0..=i32::MAX as isize / 8).contains(&(s / part));
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if FUSED
                && so != 0
                && clear(a, sa)
                && clear(b, sb)
                && loadable(sa)
                && loadable(sb)
                && [sa, sb, so].iter().all(|s| s % part == 0)
            {
                let c = z as isize;
                if sa == c && sb == c && so == c {
                    each(a, c, b, c, o, c, n, fused);
                } else if sa == 0 && sb == c && so == c && a != o {
                    let x = Complex::<T>::read(a);
                    each(b, c, b, c, o, c, n, move |y, _| fused(x, y));
                } else if sb == 0 && sa == c && so == c && b != o {
                    let y = Complex::<T>::read(b);
                    each(a, c, a, c, o, c, n, move |x, _| fused(x, y));
                } else {
                    each(a, sa, b, sb, o, so, n, fused);
                }
            } else {
                each(a, sa, b, sb, o, so, n, plain);
            }
        }
        Ok(())
    }
}

/// `o[i] = f(a[i], b[i])` for `i < n`, in order.
///
/// # Safety
/// All operands must be valid for `n` elements at their steps.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn each<T: Element>(
    a: *mut u8,
    sa: isize,
    b: *mut u8,
    sb: isize,
    o: *mut u8,
    so: isize,
    n: usize,
    f: impl Fn(T, T) -> T,
) {
    for i in 0..n as isize {
        unsafe {
            let x = T::read(a.wrapping_offset(i * sa));
            let y = T::read(b.wrapping_offset(i * sb));
            T::write(o.wrapping_offset(i * so), f(x, y));
        }
    }
}

fn multiply_complex<T: Float + 'static>() -> LoopFn
where
    Complex<T>: Element,
{
    if cpu_level() >= CpuLevel::V3 {
        select::<MulComplex<T, true>>()
    } else {
        select::<MulComplex<T, false>>()
    }
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    macro_rules! integers {
        ($kernel:ident, $op:ident) => {
            integers!($kernel, $op, i8 "bb->b", u8 "BB->B", i16 "hh->h", u16 "HH->H",
                i32 "ii->i", u32 "II->I", i64 "ll->l", u64 "LL->L", i64 "qq->q", u64 "QQ->Q")
        };
        ($kernel:ident, $op:ident, $($t:ident $row:literal),*) => {{
            $(b.row($row, $kernel(|x: $t, y: $t| x.$op(y)));)*
        }};
    }
    // `longdouble` has the representation of `double`.
    match ufunc {
        "add" => {
            b.row("??->?", reorderable(|x: bool, y: bool| x | y));
            integers!(reorderable, wrapping_add);
            b.row("ee->e", half::<_, true>(|x, y| x + y));
            b.row("ff->f", select::<AddFloat<f32>>());
            b.row("dd->d", select::<AddFloat<f64>>());
            b.row("gg->g", select::<AddFloat<f64>>());
            b.row("FF->F", select::<AddFloat<c64>>());
            b.row("DD->D", select::<AddFloat<c128>>());
            b.row("GG->G", select::<AddFloat<c128>>());
        }
        "subtract" => {
            integers!(binary, wrapping_sub);
            b.row("ee->e", half::<_, false>(|x, y| x - y));
            b.row("ff->f", binary(|x: f32, y: f32| x - y));
            b.row("dd->d", binary(|x: f64, y: f64| x - y));
            b.row("gg->g", binary(|x: f64, y: f64| x - y));
            b.row("FF->F", binary(|x: c64, y: c64| x - y));
            b.row("DD->D", binary(|x: c128, y: c128| x - y));
            b.row("GG->G", binary(|x: c128, y: c128| x - y));
        }
        "multiply" => {
            b.row("??->?", reorderable(|x: bool, y: bool| x & y));
            integers!(reorderable, wrapping_mul);
            b.row("ee->e", half::<_, false>(|x, y| x * y));
            b.row("ff->f", binary(|x: f32, y: f32| x * y));
            b.row("dd->d", binary(|x: f64, y: f64| x * y));
            b.row("gg->g", binary(|x: f64, y: f64| x * y));
            b.row("FF->F", multiply_complex::<f32>());
            b.row("DD->D", multiply_complex::<f64>());
            // NumPy has no vector loop for `clongdouble`.
            b.row("GG->G", select::<MulComplex<f64, false>>());
        }
        "logical_and" | "logical_or" | "logical_xor" => {
            b.promoter([ClassPattern::Any; 3], logical_promoter);
        }
        _ => {}
    }
}
