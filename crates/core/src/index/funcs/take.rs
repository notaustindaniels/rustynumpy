//! `np.take`, `np.compress` and `np.extract` (`PyArray_TakeFrom`, `npy_fasttake`,
//! `PyArray_Compress` in `multiarray/item_selection.c`; `numpy/lib/_function_base_impl.py`).

use std::mem::MaybeUninit;

use super::mode::wrap_around;
use super::{ClipMode, along, as_positions, detached, nonzero_positions, overlap, positions};
use crate::args::{Axis, Casting, Dims, Order};
use crate::array::can_cast;
use crate::array::{AstypeOpts, NdArray};
use crate::bail;
use crate::cast::{CastOpts, get_cast};
use crate::create::{IntoArray, asarray};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::index::advanced::kernels::checked;
use crate::index::advanced::out_of_bounds;
use crate::warnings::{Category, warn};

/// Optional arguments of [`take_with`].
#[derive(Clone, Debug, Default)]
pub struct TakeOpts {
    /// Array for the result. It must have the right shape.
    pub out: Option<NdArray>,
    /// What to do with positions that are out of bounds.
    pub mode: ClipMode,
    #[doc(hidden)]
    pub __more: (),
}

/// The elements of `a` at the given positions along `axis`; without an axis `a` is
/// flattened. `indices` is an integer or an array of integers of any shape, which takes
/// the place of the axis in the result.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::index::funcs::take;
/// let a = NdArray::from_vec(vec![10, 20, 30]);
/// assert_eq!(take(&a, [2, 0, -1], None)?.to_vec::<i32>()?, [30, 10, 30]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn take(a: &NdArray, indices: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.take(indices, axis)
}

/// `np.take(a, indices, axis, out, mode)`
pub fn take_with(
    a: &NdArray,
    indices: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &TakeOpts,
) -> Result<NdArray> {
    a.take_with(indices, axis, opts)
}

/// Optional arguments of [`compress_with`].
#[derive(Clone, Debug, Default)]
pub struct CompressOpts {
    /// Array for the result. It must have the right shape.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// The parts of `a` along `axis` for which `condition` is true; without an axis `a` is
/// flattened. The condition is one-dimensional, and may be shorter than the axis.
pub fn compress(condition: impl IntoArray, a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.compress(condition, axis)
}

/// `np.compress(condition, a, axis, out)`
pub fn compress_with(
    condition: impl IntoArray,
    a: &NdArray,
    axis: impl Into<Axis>,
    opts: &CompressOpts,
) -> Result<NdArray> {
    a.compress_with(condition, axis, opts)
}

/// The elements of `arr` for which `condition`, an array of the same size, is true.
pub fn extract(condition: impl IntoArray, arr: &NdArray) -> Result<NdArray> {
    let condition = asarray(condition)?.ravel()?;
    arr.ravel()?.take(&nonzero_positions(&condition)?[0], None)
}

impl NdArray {
    /// `a.take(indices, axis)`: see [`take`].
    pub fn take(&self, indices: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
        self.take_with(indices, axis, &TakeOpts::default())
    }

    /// `a.take(indices, axis, out, mode)`: see [`take`].
    pub fn take_with(
        &self,
        indices: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &TakeOpts,
    ) -> Result<NdArray> {
        let (a, axis) = along(self, axis)?;
        let mut indices = positions(indices, Casting::SameKind)?;
        let (before, rest) = a.shape().split_at(axis);
        let (n, after) = (rest[0], &rest[1..]);
        let shape: Dims = before.iter().chain(indices.shape()).chain(after).copied().collect();
        let block = match &opts.out {
            // SAFETY: all elements are written below.
            None => unsafe { NdArray::uninit(shape, a.dtype(), Order::C)? },
            Some(out) => output(&a, [self, &indices], out, &shape, opts.mode)?,
        };
        if n == 0 && block.size() > 0 {
            bail!(Index, "cannot do a non-empty take from an empty axes.");
        }
        if opts.out.is_some() {
            indices = detached(indices, a.dtype())?;
        }
        let elements = after.iter().product();
        let job = Job {
            src: a.data_ptr(),
            dst: block.data_ptr(),
            outer: before.iter().product(),
            axis,
            n,
            chunk: elements * a.itemsize(),
            elements,
        };
        // SAFETY: the memory of `block` does not overlap with that of the others, and it has
        // the shape of the result.
        unsafe { job.run(as_positions(&indices), opts.mode, a.dtype())? };
        match &opts.out {
            None => Ok(block),
            Some(out) => {
                if block.data_ptr() != out.data_ptr() {
                    out.assign(&block)?;
                }
                Ok(out.clone())
            }
        }
    }

    /// `a.compress(condition, axis)`: see [`compress`].
    pub fn compress(&self, condition: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
        self.compress_with(condition, axis, &CompressOpts::default())
    }

    /// `a.compress(condition, axis, out)`: see [`compress`].
    pub fn compress_with(
        &self,
        condition: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &CompressOpts,
    ) -> Result<NdArray> {
        let condition = asarray(condition)?;
        if condition.ndim() != 1 {
            bail!(Value, "condition must be a 1-d array");
        }
        let indices = &nonzero_positions(&condition)?[0];
        self.take_with(indices, axis, &TakeOpts { out: opts.out.clone(), ..Default::default() })
    }
}

/// The array to write to for a given `out`: that one, if nobody can tell the difference.
/// `a` is what the elements are read from, `inputs` the array it was made from and the
/// positions.
fn output(
    a: &NdArray,
    inputs: [&NdArray; 2],
    out: &NdArray,
    shape: &[usize],
    mode: ClipMode,
) -> Result<NdArray> {
    if out.shape() != shape {
        bail!(Value, "output array does not match result of ndarray.take");
    }
    let same = a.dtype().is_same(out.dtype());
    if !same && !can_cast(a.dtype(), out.dtype(), Casting::SameKind) {
        warn(
            Category::Deprecation,
            "Implicit casting of output to a different kind is deprecated. In a future version, \
             this will result in an error. (Deprecated NumPy 2.5)",
        )?;
    }
    // NumPy converts the old elements. All that remains of that are warnings and errors.
    let converted = if same {
        None
    } else {
        let opts = AstypeOpts { order: Order::C, ..Default::default() };
        Some(out.astype_with(a.dtype(), &opts)?)
    };
    if !out.is_writeable() {
        bail!(Value, "WRITEBACKIFCOPY base is read-only");
    }
    // An error must leave `out` as it was.
    let direct = same
        && mode != ClipMode::Raise
        && out.is_c_contiguous()
        && out.is_aligned()
        && !inputs.iter().any(|input| overlap(out, input));
    out.require_writeable("output array")?;
    if direct {
        return Ok(out.clone());
    }
    if let Some(converted) = converted {
        return Ok(converted);
    }
    // SAFETY: the caller writes all elements.
    unsafe { NdArray::uninit(Dims::from_slice(shape), a.dtype(), Order::C) }
}

/// Copying of chunks from and to contiguous memory.
struct Job {
    src: *const u8,
    dst: *mut u8,
    /// How often there is an axis to take from.
    outer: usize,
    /// Which one it is, and its length in chunks.
    axis: usize,
    n: usize,
    /// Size of a chunk in bytes and in elements.
    chunk: usize,
    elements: usize,
}

impl Job {
    /// # Safety
    /// `dst` must have room for `outer * indices.len()` chunks and not overlap with the
    /// rest. If there is anything to do, `n > 0`.
    unsafe fn run(&self, indices: &[isize], mode: ClipMode, dtype: &DType) -> Result<()> {
        if self.outer == 0 || indices.is_empty() {
            return Ok(());
        }
        if self.chunk == 0 {
            if mode == ClipMode::Raise {
                let n = self.n as isize;
                if let Some(&bad) = indices.iter().find(|&&i| checked(i, n).is_none()) {
                    return Err(self.out_of_bounds(bad));
                }
            }
            return Ok(());
        }
        // SAFETY: the positions are within bounds from here on.
        unsafe {
            if dtype.is_refcounted() || dtype.is_structured() {
                let copy = get_cast(dtype, dtype, CastOpts::default())?;
                let step = dtype.itemsize() as isize;
                return self.each(self.chunk, indices, mode, |from, to| {
                    copy.call(from, step, to, step, self.elements)
                });
            }
            match self.chunk {
                1 => self.plain::<1>(indices, mode),
                2 => self.plain::<2>(indices, mode),
                4 => self.plain::<4>(indices, mode),
                8 => self.plain::<8>(indices, mode),
                16 => self.plain::<16>(indices, mode),
                32 => self.plain::<32>(indices, mode),
                chunk => self.each(chunk, indices, mode, |from, to| {
                    from.copy_to_nonoverlapping(to, chunk);
                    Ok(())
                }),
            }
        }
    }

    #[inline(never)]
    unsafe fn plain<const N: usize>(&self, indices: &[isize], mode: ClipMode) -> Result<()> {
        type Chunk<const N: usize> = MaybeUninit<[u8; N]>;
        // SAFETY: passed on to the caller; bytes need no alignment.
        unsafe {
            self.each(N, indices, mode, |from, to| {
                (to as *mut Chunk<N>).write((from as *const Chunk<N>).read());
                Ok(())
            })
        }
    }

    #[inline(always)]
    unsafe fn each(
        &self,
        chunk: usize,
        indices: &[isize],
        mode: ClipMode,
        copy: impl FnMut(*const u8, *mut u8) -> Result<()>,
    ) -> Result<()> {
        match mode {
            ClipMode::Raise => self.walk(chunk, indices, checked, copy),
            ClipMode::Wrap => self.walk(chunk, indices, |i, n| Some(wrap_around(i, n)), copy),
            ClipMode::Clip => self.walk(chunk, indices, |i, n| Some(i.clamp(0, n - 1)), copy),
        }
    }

    #[cold]
    fn out_of_bounds(&self, index: isize) -> Error {
        out_of_bounds(index, Some(self.axis), self.n)
    }

    #[inline(always)]
    fn walk(
        &self,
        chunk: usize,
        indices: &[isize],
        position: impl Fn(isize, isize) -> Option<isize>,
        mut copy: impl FnMut(*const u8, *mut u8) -> Result<()>,
    ) -> Result<()> {
        let n = self.n as isize;
        let mut to = self.dst;
        for outer in 0..self.outer {
            let from = self.src.wrapping_add(outer * self.n * chunk);
            for &i in indices {
                let Some(at) = position(i, n) else { return Err(self.out_of_bounds(i)) };
                copy(from.wrapping_add(at as usize * chunk), to)?;
                to = to.wrapping_add(chunk);
            }
        }
        Ok(())
    }
}
