//! `np.repeat` (`PyArray_Repeat` in `multiarray/item_selection.c`).

use std::mem::MaybeUninit;

use super::{along, as_positions, positions};
use crate::args::{Axis, Casting, Dims, Order};
use crate::array::NdArray;
use crate::bail;
use crate::cast::{CastOpts, get_cast};
use crate::create::{ArrayOpts, IntoArray, Nested, array_with};
use crate::dtype::DType;
use crate::error::Result;

/// Repeat each element, or each part along `axis`, as often as `repeats` says: a number,
/// or one number for each. Without an axis the array is flattened.
pub fn repeat(a: &NdArray, repeats: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.repeat(repeats, axis)
}

impl NdArray {
    /// `a.repeat(repeats, axis)`: see [`repeat`]. Fails if there are negative numbers in
    /// `repeats`, or not as many as elements.
    pub fn repeat(&self, repeats: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
        let counts = match repeats.into_nested() {
            Nested::Array(counts) => positions(counts, Casting::Safe)?,
            list => {
                let dtype = Some(DType::INTP);
                array_with(list, &ArrayOpts { dtype, ndmax: 1, ..Default::default() })?
            }
        };
        if counts.ndim() > 1 {
            bail!(Value, "object too deep for desired array");
        }
        let (a, axis) = along(self, axis)?;
        let n = a.shape()[axis];
        // SAFETY: nothing is written to the counts while they are in use.
        let counts = unsafe { as_positions(&counts) };
        let total = match counts {
            &[count] => match (n as isize).checked_mul(count) {
                Some(total) => usize::try_from(total).ok(),
                None => None,
            },
            _ if counts.len() != n => bail!(
                Value,
                "operands could not be broadcast together with shape ({n},) ({},)",
                counts.len()
            ),
            _ => {
                if counts.iter().any(|&c| c < 0) {
                    bail!(Value, "repeats may not contain negative values.");
                }
                let sum = counts.iter().try_fold(0isize, |sum, &c| sum.checked_add(c));
                sum.map(|total| total as usize)
            }
        };
        // Totals that do not fit in an integer are negative ones for NumPy.
        let Some(total) = total else { bail!(Value, "negative dimensions are not allowed") };
        let mut shape = Dims::from_slice(a.shape());
        shape[axis] = total;
        // SAFETY: all elements are written below.
        let out = unsafe { NdArray::uninit(shape, a.dtype(), Order::C)? };
        if out.size() == 0 {
            return Ok(out);
        }
        let outer = a.shape()[..axis].iter().product();
        let elements: usize = a.shape()[axis + 1..].iter().product();
        let job = Job { src: a.data_ptr(), dst: out.data_ptr(), outer, n, counts };
        let chunk = elements * a.itemsize();
        if a.dtype().is_refcounted() || a.dtype().is_structured() {
            let copy = get_cast(a.dtype(), a.dtype(), CastOpts::default())?;
            let step = a.itemsize() as isize;
            // SAFETY: `out` is new and has room for all copies.
            unsafe {
                job.run(chunk, |from, to, count| {
                    for k in 0..count {
                        copy.call(from, step, to.wrapping_add(k * chunk), step, elements)?;
                    }
                    Ok(())
                })?
            };
            return Ok(out);
        }
        // SAFETY: as above.
        unsafe {
            match chunk {
                1 => job.run_plain::<1>()?,
                2 => job.run_plain::<2>()?,
                4 => job.run_plain::<4>()?,
                8 => job.run_plain::<8>()?,
                16 => job.run_plain::<16>()?,
                32 => job.run_plain::<32>()?,
                _ => job.run(chunk, |from, to, count| {
                    for k in 0..count {
                        from.copy_to_nonoverlapping(to.wrapping_add(k * chunk), chunk);
                    }
                    Ok(())
                })?,
            }
        }
        Ok(out)
    }
}

/// `outer` times `n` chunks, each with its number of copies.
struct Job<'a> {
    src: *const u8,
    dst: *mut u8,
    outer: usize,
    n: usize,
    /// One number for all chunks, or one for each.
    counts: &'a [isize],
}

impl Job<'_> {
    /// Call `copy(from, to, count)` for each chunk of `chunk` bytes.
    #[inline(always)]
    unsafe fn run(
        &self,
        chunk: usize,
        mut copy: impl FnMut(*const u8, *mut u8, usize) -> Result<()>,
    ) -> Result<()> {
        let (mut from, mut to) = (self.src, self.dst);
        for _ in 0..self.outer {
            if let &[count] = self.counts {
                for _ in 0..self.n {
                    copy(from, to, count as usize)?;
                    from = from.wrapping_add(chunk);
                    to = to.wrapping_add(chunk * count as usize);
                }
            } else {
                for &count in self.counts {
                    copy(from, to, count as usize)?;
                    from = from.wrapping_add(chunk);
                    to = to.wrapping_add(chunk * count as usize);
                }
            }
        }
        Ok(())
    }

    unsafe fn run_plain<const N: usize>(&self) -> Result<()> {
        type Chunk<const N: usize> = MaybeUninit<[u8; N]>;
        // SAFETY: passed on to the caller; bytes need no alignment.
        unsafe {
            // The same small number of copies for all chunks.
            match self.counts {
                [2] => return self.run_times::<N, 2>(),
                [3] => return self.run_times::<N, 3>(),
                [4] => return self.run_times::<N, 4>(),
                _ => {}
            }
            self.run(N, |from, to, count| {
                let v = (from as *const Chunk<N>).read();
                let to = to as *mut Chunk<N>;
                for k in 0..count {
                    to.add(k).write(v);
                }
                Ok(())
            })
        }
    }

    /// `C` copies of every chunk of `N` bytes.
    unsafe fn run_times<const N: usize, const C: usize>(&self) -> Result<()> {
        type Chunk<const N: usize> = MaybeUninit<[u8; N]>;
        let (src, dst) = (self.src as *const Chunk<N>, self.dst as *mut [Chunk<N>; C]);
        for i in 0..self.outer * self.n {
            // SAFETY: passed on to the caller; bytes need no alignment.
            unsafe { dst.add(i).write([src.add(i).read(); C]) };
        }
        Ok(())
    }
}
