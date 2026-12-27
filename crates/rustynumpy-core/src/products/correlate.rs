//! Cross-correlation of vectors, which is also what `np.convolve` uses
//! (`_pyarray_correlate` in `multiarraymodule.c`).

use crate::alloc::Allocated;
use crate::dtype::TypeNum;
use crate::dtype::user::Product;
use crate::error::{Error, Result};
use crate::flags::{CorrelateMode, Order};
use crate::math::Float;
use crate::raw::RawArray;
use crate::select::convert::check_one_dimensional;

/// How the shorter one of two vectors moves along the longer one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Correlation {
    /// The length of the result.
    pub len: usize,
    /// Whether the second vector is the longer one. Then the vectors change places, and
    /// the result is the reverse of what was asked for.
    pub is_inverted: bool,
    /// The lengths of the longer and the shorter vector.
    lengths: (usize, usize),
    /// The number of results at either end for which the vectors overlap in part only.
    left: usize,
    right: usize,
}

impl Correlation {
    /// For vectors with these lengths.
    pub fn new(a: usize, v: usize, mode: CorrelateMode) -> Result<Correlation> {
        for (len, name) in [(a, "first"), (v, "second")] {
            if len == 0 {
                return Err(Error::value(format!(
                    "{name} array argument cannot be empty"
                )));
            }
        }
        let (long, short) = (a.max(v), a.min(v));
        let (left, right) = match mode {
            CorrelateMode::Valid => (0, 0),
            CorrelateMode::Same => (short / 2, short - short / 2 - 1),
            CorrelateMode::Full => (short - 1, short - 1),
        };
        Ok(Correlation {
            len: long - short + 1 + left + right,
            is_inverted: a < v,
            lengths: (long, short),
            left,
            right,
        })
    }

    /// Writes the inner products of the overlapping parts to `out`, for all positions from
    /// left to right.
    ///
    /// # Safety
    /// See the [module](super) for what the arrays must be like. They are vectors, the
    /// longer one first, with the lengths that this was made for.
    pub unsafe fn run(&self, long: &RawArray, short: &RawArray, out: &RawArray) -> Result<()> {
        debug_assert!(super::are_operands(long, short) && long.dtype.equiv(&out.dtype));
        debug_assert_eq!((long.size(), short.size()), self.lengths);
        let num = out.dtype.num();
        let Some(dot) = Product::for_type(num, false) else {
            return Err(Error::value("function not available for this data type"));
        };
        let whole = self.lengths.0 - self.lengths.1 + 1;
        // SAFETY: forwarded from the caller. The ranges stay within the vectors.
        unsafe {
            let run = Run {
                dot,
                long,
                short,
                out,
            };
            let n = self.lengths.1;
            for i in 0..self.left {
                let missing = self.left - i;
                run.product(0, missing, i, n - missing)?;
            }
            if !run.few_terms(num, self.left, whole) {
                for i in 0..whole {
                    run.product(i, 0, self.left + i, n)?;
                }
            }
            for i in 0..self.right {
                run.product(whole + i, 0, self.left + whole + i, n - 1 - i)?;
            }
        }
        Ok(())
    }
}

struct Run<'a> {
    dot: Product,
    long: &'a RawArray,
    short: &'a RawArray,
    out: &'a RawArray,
}

impl Run<'_> {
    /// Writes the inner product of `n` elements of both vectors, from these indices on.
    ///
    /// # Safety
    /// The elements must exist.
    unsafe fn product(&self, long: usize, short: usize, out: usize, n: usize) -> Result<()> {
        let (step_long, step_short) = (self.long.strides[0], self.short.strides[0]);
        // SAFETY: forwarded from the caller.
        unsafe {
            self.dot.call(
                self.long.data.offset(long as isize * step_long),
                step_long,
                self.short.data.offset(short as isize * step_short),
                step_short,
                self.out.data.add(out * self.out.itemsize()),
                n,
            )
        }
    }

    /// A faster way for short vectors, which NumPy has too. It rounds differently than BLAS
    /// (`small_correlate`). False if it is not for these arrays.
    ///
    /// # Safety
    /// The output must have `count` elements from index `start` on.
    unsafe fn few_terms(&self, num: TypeNum, start: usize, count: usize) -> bool {
        const MOST: usize = 11;
        let contiguous = self.long.is_c_contiguous() && self.short.is_c_contiguous();
        if self.short.size() > MOST || !contiguous {
            return false;
        }
        // SAFETY: contiguous arrays of this type. The output overlaps none of the others.
        unsafe fn sums<T: Float>(run: &Run<'_>, start: usize, count: usize) {
            unsafe {
                let of = |array: &RawArray| {
                    std::slice::from_raw_parts(array.data.cast::<T>(), array.size())
                };
                let out = run.out.data.cast::<T>().add(start);
                let out = std::slice::from_raw_parts_mut(out, count);
                sums_of_products(of(run.long), of(run.short), out);
            }
        }
        // SAFETY: as above.
        unsafe {
            match num {
                TypeNum::Float => sums::<f32>(self, start, count),
                TypeNum::Double => sums::<f64>(self, start, count),
                _ => return false,
            }
        }
        true
    }
}

/// Sets every `out[i]` to the sum of `weights[k] * data[i + k]`, which are added in the
/// order of `k`.
fn sums_of_products<T: Float>(data: &[T], weights: &[T], out: &mut [T]) {
    /// Results that are computed together. They fit into the L1 cache.
    const BLOCK: usize = 256;
    for (block, out) in out.chunks_mut(BLOCK).enumerate() {
        let data = &data[block * BLOCK..];
        out.fill(T::ZERO);
        for (k, &weight) in weights.iter().enumerate() {
            for (sum, &value) in out.iter_mut().zip(&data[k..]) {
                *sum = *sum + value * weight;
            }
        }
    }
}

/// Reverses a contiguous vector (`_pyarray_revert`).
///
/// # Safety
/// The array must be readable and writable.
pub unsafe fn reverse(array: &RawArray) {
    let (size, n) = (array.itemsize(), array.size());
    for i in 0..n / 2 {
        // SAFETY: guaranteed by the caller. The two elements are different ones.
        unsafe {
            let (a, b) = (array.data.add(i * size), array.data.add((n - 1 - i) * size));
            std::ptr::swap_nonoverlapping(a, b, size);
        }
    }
}

/// The cross-correlation of two vectors as a new array: element `k` is the sum of
/// `a[n + k] * v[n]` over all `n`. For complex numbers, `np.correlate` takes the conjugate
/// of `v` first.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn correlate(a: &RawArray, v: &RawArray, mode: CorrelateMode) -> Result<Allocated> {
    check_one_dimensional(a)?;
    check_one_dimensional(v)?;
    // SAFETY: forwarded from the caller.
    let (a, v) = unsafe { super::operands(a, v, true)? };
    let (a, v) = (&*a, &*v);
    let plan = Correlation::new(a.size(), v.size(), mode)?;
    let out = Allocated::zeros(&[plan.len as isize], a.dtype.clone(), Order::C)?;
    let (long, short) = if plan.is_inverted { (v, a) } else { (a, v) };
    // SAFETY: forwarded from the caller, and the output is new.
    unsafe {
        plan.run(long, short, &out)?;
        if plan.is_inverted {
            reverse(&out);
        }
    }
    Ok(out)
}
