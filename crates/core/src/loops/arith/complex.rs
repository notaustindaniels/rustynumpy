//! Products, squares and absolute values of complex numbers (`loops_arithm_fp.dispatch.c.src`,
//! `loops_unary_complex.dispatch.c.src`).
//!
//! NumPy's vector loops use fused operations where the CPU has them, its scalar loops do not,
//! and it is the memory layout that decides between them. The results differ in the last
//! bit, so the choice is part of the behaviour.

use std::hint::black_box;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{Add, Div, DivAssign, Mul, Neg};

use rustynumpy_math::fpe::{self, FpFlags, Pin};
use rustynumpy_math::{cmath, real};

use crate::element::{Complex, Element};
use crate::error::Result;
use crate::loops::kernel::lanes::{is_mem_overlap, loadable_stride, storable_stride};
use crate::loops::kernel::{CpuLevel, Kernel, cpu_level, select};
use crate::ufunc::{LoopCtx, LoopFn};

/// Component of a complex number.
pub(in crate::loops) trait Part:
    Element
    + Pin
    + Default
    + PartialOrd
    + Add<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
{
    const ONE: Self;
    const INFINITY: Self;
    fn mul_add(self, b: Self, c: Self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn is_nan(self) -> bool;
}
macro_rules! part {
    ($($t:ident)*) => {$(
        impl Part for $t {
            const ONE: $t = 1.0;
            const INFINITY: $t = $t::INFINITY;
            #[inline(always)]
            fn mul_add(self, b: $t, c: $t) -> $t {
                $t::mul_add(self, b, c)
            }
            #[inline(always)]
            fn sqrt(self) -> $t {
                $t::sqrt(self)
            }
            #[inline(always)]
            fn abs(self) -> $t {
                $t::abs(self)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }
        }
    )*};
}
part!(f32 f64);

/// Elements calculated at a time.
const BLOCK: usize = 32;

/// The real and the imaginary parts of a block of numbers. Arithmetic on whole blocks can
/// be vectorised without unused lanes, whose contents could raise errors.
struct Block<T>([T; BLOCK], [T; BLOCK]);
impl<T: Part> Block<T>
where
    Complex<T>: Element,
{
    /// # Safety
    /// `p` must be readable for a block of numbers at this step.
    #[inline(always)]
    unsafe fn read(p: *const u8, step: isize) -> Block<T> {
        let mut block = Block([T::default(); BLOCK], [T::default(); BLOCK]);
        for k in 0..BLOCK {
            // SAFETY: see above.
            let z = unsafe { Complex::<T>::read(p.wrapping_offset(k as isize * step)) };
            (block.0[k], block.1[k]) = (z.re, z.im);
        }
        block
    }
}

/// `CFLOAT_square`, `CDOUBLE_square`
struct Square<T, const FUSED: bool>(PhantomData<T>);
impl<T: Part + real::Float, const FUSED: bool> Kernel for Square<T, FUSED>
where
    Complex<T>: Element,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        let size = size_of::<Complex<T>>() as isize;
        if n == 0 {
            return Ok(());
        }
        let loadable = match size_of::<T>() {
            4 => loadable_stride::<4>(CpuLevel::V3, sa),
            _ => loadable_stride::<8>(CpuLevel::V3, sa),
        };
        let fused =
            FUSED && loadable && (sa == size || so == size) && !is_mem_overlap(a, sa, o, so, n);
        // SAFETY: the operands are valid for `n` elements at their steps, and the output is
        // the input or does not overlap with it.
        unsafe {
            // Constant steps make a much faster loop.
            match (fused, sa == size && so == size) {
                (true, true) => squares::<T, true>(a, size, o, size, n),
                (true, false) => squares::<T, true>(a, sa, o, so, n),
                (false, true) => squares::<T, false>(a, size, o, size, n),
                (false, false) => squares::<T, false>(a, sa, o, so, n),
            }
        }
        Ok(())
    }
}

/// # Safety
/// As for [`LoopFn`].
#[inline(always)]
unsafe fn squares<T: Part + real::Float, const FUSED: bool>(
    a: *const u8,
    sa: isize,
    o: *mut u8,
    so: isize,
    n: usize,
) where
    Complex<T>: Element,
{
    let mut i = 0;
    unsafe {
        while i + BLOCK <= n {
            let first = i as isize;
            let Block(re, im) = Block::<T>::read(a.wrapping_offset(first * sa), sa);
            let mut r = Block([T::default(); BLOCK], [T::default(); BLOCK]);
            for k in 0..BLOCK {
                let (x, y) = (re[k], im[k]);
                if FUSED {
                    r.0[k] = Part::mul_add(x, x, -(y * y));
                    r.1[k] = Part::mul_add(x, y, y * x);
                } else {
                    r.0[k] = x * x + -(y * y);
                    r.1[k] = x * y + y * x;
                }
            }
            for k in 0..BLOCK {
                let p = o.wrapping_offset((first + k as isize) * so);
                Complex::write(p, Complex::new(r.0[k], r.1[k]));
            }
            i += BLOCK;
        }
        for i in i as isize..n as isize {
            let z = Complex::<T>::read(a.wrapping_offset(i * sa));
            let r = if FUSED {
                // Two instructions, see `cmath::multiply`.
                let y = z.im * z.im;
                let x = z.im.pin_after(y) * z.re;
                let re = Part::mul_add(z.re, z.re, -y);
                Complex::new(re, Part::mul_add(z.re.pin_after(re), z.im, x))
            } else {
                cmath::square(z)
            };
            Complex::write(o.wrapping_offset(i * so), r);
        }
    }
}

/// `CFLOAT_multiply`, `CDOUBLE_multiply`. NumPy's vector loops fuse one of the two products of
/// each part (`FUSED`) where the CPU can, but not in reductions, on partially overlapping
/// operands and for steps that they cannot take.
struct Multiply<T, const FUSED: bool>(PhantomData<T>);
impl<T: Part + real::Float, const FUSED: bool> Kernel for Multiply<T, FUSED>
where
    Complex<T>: Element,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (o, so, n) = (args[2], steps[2], dims[0]);
        let ((a, sa), (b, sb)) =
            ((args[0].cast_const(), steps[0]), (args[1].cast_const(), steps[1]));
        if n == 0 {
            return Ok(());
        }
        let size = size_of::<Complex<T>>() as isize;
        // The operands that NumPy's vector loop accepts.
        let fits = |p: *const u8, s: isize| {
            let loadable = match size_of::<T>() {
                4 => loadable_stride::<4>(CpuLevel::V3, s),
                _ => loadable_stride::<8>(CpuLevel::V3, s),
            };
            loadable && !is_mem_overlap(p.cast_mut(), s, o, so, n)
        };
        // SAFETY: the operands are valid for `n` elements at their steps. Only operands that
        // are the output or do not overlap with it are read in blocks.
        unsafe {
            if so == 0 || !fits(a, sa) || !fits(b, sb) {
                for i in 0..n as isize {
                    let x = Complex::<T>::read(a.wrapping_offset(i * sa));
                    let y = Complex::<T>::read(b.wrapping_offset(i * sb));
                    Complex::write(o.wrapping_offset(i * so), cmath::multiply(x, y));
                }
            } else if so != size {
                products::<T, FUSED>((a, sa), (b, sb), (o, so), n);
            } else if sa == size && sb == size {
                // Constant steps make a much faster loop.
                products::<T, FUSED>((a, size), (b, size), (o, size), n);
            } else if sa == 0 && sb == size {
                products::<T, FUSED>((a, 0), (b, size), (o, size), n);
            } else if sa == size && sb == 0 {
                products::<T, FUSED>((a, size), (b, 0), (o, size), n);
            } else {
                products::<T, FUSED>((a, sa), (b, sb), (o, size), n);
            }
        }
        Ok(())
    }
}

/// The products of the numbers at `a` and `b`, each with its step.
///
/// # Safety
/// As for [`LoopFn`], and `n > 0`. An operand that overlaps with the output has its address
/// and step.
#[inline(always)]
unsafe fn products<T: Part + real::Float, const FUSED: bool>(
    (a, sa): (*const u8, isize),
    (b, sb): (*const u8, isize),
    (o, so): (*mut u8, isize),
    n: usize,
) where
    Complex<T>: Element,
{
    // SAFETY: see above. The output does not change an operand with step 0, which is read once.
    let (x0, y0) = unsafe { (Complex::<T>::read(a), Complex::<T>::read(b)) };
    let read = |i: usize| unsafe {
        let i = i as isize;
        let x = if sa == 0 { x0 } else { Complex::<T>::read(a.wrapping_offset(i * sa)) };
        let y = if sb == 0 { y0 } else { Complex::<T>::read(b.wrapping_offset(i * sb)) };
        (x, y)
    };
    let write = |i: usize, z| unsafe { Complex::<T>::write(o.wrapping_offset(i as isize * so), z) };
    let product = |x: Complex<T>, y: Complex<T>| {
        let (first, second) = (x.im * y.im, x.im * y.re);
        if FUSED {
            Complex::new(Part::mul_add(x.re, y.re, -first), Part::mul_add(x.re, y.im, second))
        } else {
            Complex::new(x.re * y.re + -first, x.re * y.im + second)
        }
    };

    // One number in a vector is safe here: two parts of 8 bytes leave no lane unused, and a
    // fused operation has the sign in its operand. Without it, the compiler may add and
    // subtract in both lanes and drop half of the results, but not their errors.
    if FUSED && size_of::<T>() == 8 {
        for i in 0..n {
            let (x, y) = read(i);
            write(i, product(x, y));
        }
        return;
    }
    let blocks = n - n % BLOCK;
    for first in (0..blocks).step_by(BLOCK) {
        let zero = || Block([T::default(); BLOCK], [T::default(); BLOCK]);
        let (mut p, mut q, mut r) = (zero(), zero(), zero());
        for k in 0..BLOCK {
            let (x, y) = read(first + k);
            (p.0[k], p.1[k], q.0[k], q.1[k]) = (x.re, x.im, y.re, y.im);
        }
        for k in 0..BLOCK {
            let z = product(Complex::new(p.0[k], p.1[k]), Complex::new(q.0[k], q.1[k]));
            (r.0[k], r.1[k]) = (z.re, z.im);
        }
        for k in 0..BLOCK {
            write(first + k, Complex::new(r.0[k], r.1[k]));
        }
    }
    for i in blocks..n {
        let (x, y) = read(i);
        let z = if FUSED {
            // One operation after the other, see `cmath::multiply`.
            let first = x.im * y.im;
            let second = x.im.pin_after(first) * y.re;
            let re = Part::mul_add(x.re, y.re, -first);
            Complex::new(re, Part::mul_add(x.re.pin_after(re), y.im, second))
        } else {
            cmath::multiply(x, y)
        };
        write(i, z);
    }
}

/// The kernel of `multiply`. `extended`: for `clongdouble`, which has no vector loop.
pub(in crate::loops) fn multiply<T: Part + real::Float>(extended: bool) -> LoopFn
where
    Complex<T>: Element,
{
    if !extended && cpu_level() >= CpuLevel::V3 {
        select::<Multiply<T, true>>()
    } else {
        select::<Multiply<T, false>>()
    }
}

/// `CFLOAT_reciprocal`, `CDOUBLE_reciprocal`: [`cmath::reciprocal`] for blocks.
struct Reciprocal<T>(PhantomData<T>);
impl<T: Part + real::Float> Kernel for Reciprocal<T>
where
    Complex<T>: Element,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        let size = size_of::<Complex<T>>() as isize;
        let mut done = 0;
        // SAFETY: the operands are valid for `n` elements at their steps, and the output is
        // the input or does not overlap with it.
        unsafe {
            if sa == size && so == size {
                let mut any_nan = false;
                while done + BLOCK <= n {
                    let first = done as isize * size;
                    let Block(re, im) = Block::<T>::read(a.offset(first), size);
                    let (mut p, mut q, mut d) = ([T::ONE; BLOCK], [T::ONE; BLOCK], re);
                    for k in 0..BLOCK {
                        let (x, y) = (re[k], im[k]);
                        any_nan |= x.is_nan() || y.is_nan();
                        let upright = Part::abs(y) <= Part::abs(x);
                        let (large, small) = if upright { (x, y) } else { (y, x) };
                        let ratio = small / large;
                        d[k] = large + small * ratio;
                        (p[k], q[k]) = if upright { (T::ONE, -ratio) } else { (ratio, -T::ONE) };
                    }
                    // Else the compiler would divide both 1 and `ratio` by `d` and then choose
                    // one quotient; the other one may overflow.
                    black_box((&mut p, &mut q));
                    for k in 0..BLOCK {
                        p[k] /= d[k];
                        q[k] /= d[k];
                    }
                    for k in 0..BLOCK {
                        let z = Complex::new(p[k], q[k]);
                        Complex::write(o.offset(first + k as isize * size), z);
                    }
                    done += BLOCK;
                }
                if any_nan {
                    // From the comparison.
                    fpe::raise(FpFlags::INVALID);
                }
            }
            for i in done as isize..n as isize {
                let z = Complex::<T>::read(a.wrapping_offset(i * sa));
                Complex::write(o.wrapping_offset(i * so), cmath::reciprocal(z));
            }
        }
        Ok(())
    }
}

/// How `absolute` calculates. The levels differ in the steps that their vector loops take.
const PORTABLE: u8 = 0;
const FUSED_V3: u8 = 1;
const FUSED_V4: u8 = 2;
/// `npy_hypot` for all numbers.
const HYPOT: u8 = 3;

/// `CFLOAT_absolute`, `CDOUBLE_absolute`
struct Absolute<T, const METHOD: u8>(PhantomData<T>);
impl<T: Part + real::Real, const METHOD: u8> Kernel for Absolute<T, METHOD>
where
    Complex<T>: Element,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        let level = match METHOD {
            FUSED_V4 => CpuLevel::V4,
            FUSED_V3 => CpuLevel::V3,
            _ => CpuLevel::V2,
        };
        let steps_fit = match size_of::<T>() {
            4 => loadable_stride::<4>(level, sa) && storable_stride::<4>(level, so),
            _ => loadable_stride::<8>(level, sa) && storable_stride::<8>(level, so),
        };
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if METHOD == HYPOT || !steps_fit || n > 0 && is_mem_overlap(a, sa, o, so, n) {
                for i in 0..n as isize {
                    let z = Complex::<T>::read(a.wrapping_offset(i * sa));
                    T::write(o.wrapping_offset(i * so), real::hypot(z.re, z.im));
                }
                return Ok(());
            }
            let (from, to) = (size_of::<Complex<T>>() as isize, size_of::<T>() as isize);
            if sa == from && so == to {
                magnitudes::<T, METHOD>(a, from, o, to, n);
            } else {
                magnitudes::<T, METHOD>(a, sa, o, so, n);
            }
        }
        fpe::clear();
        Ok(())
    }
}

/// # Safety
/// As for [`LoopFn`], and the output must not overlap with the input.
#[inline(always)]
unsafe fn magnitudes<T: Part, const METHOD: u8>(
    a: *const u8,
    sa: isize,
    o: *mut u8,
    so: isize,
    n: usize,
) where
    Complex<T>: Element,
{
    let mut i = 0;
    unsafe {
        while i + BLOCK <= n {
            let first = i as isize;
            let Block(re, im) = Block::<T>::read(a.wrapping_offset(first * sa), sa);
            let mut r = [T::default(); BLOCK];
            for k in 0..BLOCK {
                r[k] = magnitude::<T, METHOD>(re[k], im[k]);
            }
            for (k, r) in r.into_iter().enumerate() {
                T::write(o.wrapping_offset((first + k as isize) * so), r);
            }
            i += BLOCK;
        }
        for i in i as isize..n as isize {
            let z = Complex::<T>::read(a.wrapping_offset(i * sa));
            T::write(o.wrapping_offset(i * so), magnitude::<T, METHOD>(z.re, z.im));
        }
    }
}

/// `simd_cabsolute`: NaN unless a part is infinite. The flags it raises mean nothing.
#[inline(always)]
fn magnitude<T: Part, const METHOD: u8>(re: T, im: T) -> T {
    let (re, im) = (Part::abs(re), Part::abs(im));
    // A NaN ends up in one of the two.
    let (larger, smaller) = if re > im { (re, im) } else { (im, re) };
    let divisor = if larger == T::default() { T::ONE } else { larger };
    let ratio = smaller / divisor;
    let sum = if METHOD == PORTABLE {
        ratio * ratio + T::ONE
    } else {
        Part::mul_add(ratio, ratio, T::ONE)
    };
    let length = Part::sqrt(sum) * larger;
    let infinite = re == T::INFINITY || im == T::INFINITY;
    if infinite { T::INFINITY } else { length }
}

/// `extended`: for `clongdouble`, which has the portable loop only.
pub(super) fn square<T: Part + real::Float>(extended: bool) -> LoopFn
where
    Complex<T>: Element,
{
    if !extended && cpu_level() >= CpuLevel::V3 {
        select::<Square<T, true>>()
    } else {
        select::<Square<T, false>>()
    }
}

pub(super) fn reciprocal<T: Part + real::Float>() -> LoopFn
where
    Complex<T>: Element,
{
    select::<Reciprocal<T>>()
}

/// See [`square`].
pub(super) fn absolute<T: Part + real::Real>(extended: bool) -> LoopFn
where
    Complex<T>: Element,
{
    match cpu_level() {
        _ if extended => select::<Absolute<T, HYPOT>>(),
        CpuLevel::V4 => select::<Absolute<T, FUSED_V4>>(),
        CpuLevel::V3 => select::<Absolute<T, FUSED_V3>>(),
        _ => select::<Absolute<T, PORTABLE>>(),
    }
}
