//! The variance of all elements of an array in a row, without a temporary array.

use std::marker::PhantomData;
use std::ops::Add;
use std::sync::LazyLock;

use super::{FpFlags, fpe, raised_errors};
use crate::array::NdArray;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::loops::kernel::pairwise::{self, Summand};
use crate::loops::kernel::{Kernel, select};
use crate::ufunc::{LoopCtx, LoopData, LoopFn, table};

/// Elements that NumPy sums without splitting them in halves.
const BLOCK: usize = 128;

struct Loops {
    /// Sum of all elements.
    total: LoopFn,
    /// Sum of the squared distances of at most [`BLOCK`] elements from their mean.
    squares: LoopFn,
}

impl Loops {
    fn new<T: Real>() -> Loops {
        Loops { total: select::<Total<T>>(), squares: select::<Squares<T>>() }
    }
}

static SINGLE: LazyLock<Loops> = LazyLock::new(Loops::new::<f32>);
static DOUBLE: LazyLock<Loops> = LazyLock::new(Loops::new::<f64>);

trait Real: Summand<Sum = Self> + Add<Output = Self> + Into<f64> {
    fn round(v: f64) -> Self;
    fn square_of_difference(self, mean: Self) -> Self;
}
macro_rules! real {
    ($($t:ty)*) => {$(
        impl Real for $t {
            #[inline(always)]
            fn round(v: f64) -> $t {
                v as $t
            }
            #[inline(always)]
            fn square_of_difference(self, mean: $t) -> $t {
                let d = self - mean;
                d * d
            }
        }
    )*};
}
real!(f32 f64);

/// Args: elements, and the sum.
struct Total<T>(PhantomData<T>);
impl<T: Real> Kernel for Total<T> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        unsafe { T::write(args[1], pairwise::sum::<T>(args[0], steps[0], dims[0])) };
        Ok(())
    }
}

/// Args: elements, their mean, and the sum.
struct Squares<T>(PhantomData<T>);
impl<T: Real> Kernel for Squares<T> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (p, s, n) = (args[0], steps[0], dims[0]);
        let mut squares = [T::START; BLOCK];
        let squares = &mut squares[..n];
        unsafe {
            let mean = T::read(args[1]);
            if s == size_of::<T>() as isize {
                for (i, x) in squares.iter_mut().enumerate() {
                    *x = T::read(p.add(i * size_of::<T>())).square_of_difference(mean);
                }
            } else {
                for (i, x) in squares.iter_mut().enumerate() {
                    *x = T::read(p.wrapping_offset(i as isize * s)).square_of_difference(mean);
                }
            }
            let sum = pairwise::sum::<T>(squares.as_ptr().cast(), size_of::<T>() as isize, n);
            T::write(args[2], sum);
        }
        Ok(())
    }
}

/// Elements of an array that lie in a row.
pub(super) struct Spread<'a> {
    a: &'a NdArray,
    step: isize,
    n: usize,
}

impl Spread<'_> {
    /// The elements of `a`, if there are some and NumPy adds them up in one go.
    pub fn of(a: &NdArray) -> Option<Spread<'_>> {
        let plain = matches!(a.dtype().num(), TypeNum::Float | TypeNum::Double)
            && !a.dtype().is_swapped()
            && a.is_aligned();
        if !plain || a.size() == 0 {
            return None;
        }
        let step = match a.strides() {
            [step] => *step,
            _ if a.is_c_contiguous() || a.is_f_contiguous() => a.itemsize() as isize,
            _ => return None,
        };
        Some(Spread { a, step, n: a.size() })
    }

    /// The sum of the squared distances from the mean divided by `divisor`. `None` if there
    /// were floating point errors: the separate steps tell which ones.
    pub fn variance(&self, divisor: usize) -> Result<Option<NdArray>> {
        match self.a.dtype().num() {
            TypeNum::Float => self.calculate::<f32>(&SINGLE, divisor),
            _ => self.calculate::<f64>(&DOUBLE, divisor),
        }
    }

    fn calculate<T: Real>(&self, loops: &Loops, divisor: usize) -> Result<Option<NdArray>> {
        // The kernels here do not look at the context.
        let ctx =
            LoopCtx { ufunc: &table::ADD, dtypes: &[], static_data: &LoopData::None, data: None };
        fpe::clear();
        let mut sum = T::START;
        let args = [self.a.data_ptr(), (&raw mut sum).cast()];
        // SAFETY: these are the elements of the array, and the sum has their type.
        unsafe { (loops.total)(&ctx, &args, &[self.n], &[self.step, 0])? };
        // Reductions start with the identity, which matters for negative zeros.
        let zero = T::round(0.0);
        let mean = T::round((zero + sum).into() / self.n as f64);
        let block = |start: usize, n: usize| {
            let (mut mean, mut sum) = (mean, T::START);
            let first = self.a.data_ptr().wrapping_offset(start as isize * self.step);
            let args = [first, (&raw mut mean).cast(), (&raw mut sum).cast()];
            // SAFETY: as above; `start + n` is at most the number of elements.
            unsafe { (loops.squares)(&ctx, &args, &[n], &[self.step, 0, 0])? };
            Ok(sum)
        };
        let squares = zero + sum_by_halves(&block, 0, self.n)?;
        let variance = T::round(squares.into() / divisor as f64);
        let flags: FpFlags = fpe::take();
        if raised_errors(flags)? {
            return Ok(None);
        }
        Ok(Some(NdArray::from_elem(variance)))
    }
}

/// Pairwise sum of `n` elements, given the sums of blocks: see [`pairwise`].
fn sum_by_halves<T: Real>(
    block: &impl Fn(usize, usize) -> Result<T>,
    start: usize,
    n: usize,
) -> Result<T> {
    if n <= BLOCK {
        return block(start, n);
    }
    let half = n / 2;
    let half = half - half % 8;
    Ok(sum_by_halves(block, start, half)? + sum_by_halves(block, start + half, n - half)?)
}
