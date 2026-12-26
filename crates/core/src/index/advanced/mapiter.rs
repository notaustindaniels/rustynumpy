//! Iteration over index arrays (`mapiter_fill_info`, `PyArray_MapIterNew`,
//! `PyArray_MapIterCheckIndices`, `PyArray_MapIterSwapAxes` in `mapping.c`).

use std::borrow::Cow;

use smallvec::SmallVec;

use super::kernels::{CHUNK, Positions, wrap};
use super::prepare::{Entry, Layout, Prepared, out_of_bounds};
use crate::args::{Dims, MAXDIMS, Strides, c_strides, fmt_shape};
use crate::array::NdArray;
use crate::cast::{CastFlags, equiv_types};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::index::{check_iteration, multiply_list};
use crate::strided::{LoopNest, NestOrder, best_axis_order};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts};
use crate::{bail, err, errstate};

/// One index array.
pub(crate) struct IndexArray<'a> {
    index: Cow<'a, NdArray>,
    /// Steps along the common shape of all index arrays.
    strides: Strides,
    /// Length and stride of the axis that it indexes.
    n: usize,
    stride: isize,
    /// The axis; a boolean without axes has none.
    axis: Option<usize>,
}

/// What is needed to walk over `a[index]`: index arrays that are broadcast against each
/// other, and the part of `a` that each combination of positions selects.
pub(crate) struct MapIter<'a> {
    pub arrays: SmallVec<[IndexArray<'a>; 2]>,
    /// Common shape of the index arrays.
    pub shape: Dims,
    /// Where these dimensions belong in the result, which comes with them in front.
    pub consec: usize,
    /// The elements for position 0 everywhere. `None` if there are index arrays for all
    /// axes.
    pub subspace: Option<Layout>,
    /// First of these elements.
    pub base: *mut u8,
}

/// An array that is walked along with the index arrays.
pub(crate) struct Companion<'a> {
    pub ptr: *mut u8,
    /// Steps along the shape of the index arrays.
    pub strides: &'a [isize],
    pub aligned: bool,
    pub dtype: &'a DType,
    /// Dtype that is wanted.
    pub loop_dtype: &'a DType,
    pub access: Access,
}

/// Elements that follow each other in the walk.
pub(crate) struct Stretch<'a> {
    /// Offsets from [`MapIter::base`].
    pub offsets: &'a [isize],
    /// Element of the companion, and the step to the next one.
    pub ptr: *mut u8,
    pub step: isize,
}

impl<'a> MapIter<'a> {
    pub fn new(a: &NdArray, prepared: Prepared<'a>, subspace: Option<Layout>) -> Result<Self> {
        let base = subspace.as_ref().map_or(a.data_ptr(), |s| s.data);
        let mut map = MapIter {
            arrays: SmallVec::new(),
            shape: Dims::from_elem(1, prepared.fancy_ndim),
            consec: 0,
            subspace,
            base,
        };
        map.fill(a, prepared.entries)?;
        for array in &mut map.arrays {
            let strides = array.index.broadcast_strides(&map.shape);
            array.strides = strides.expect("shapes were broadcast");
        }
        if map.arrays.is_empty() {
            // `ufunc.at` walks over the elements of a view, too.
            map.arrays.push(IndexArray {
                index: Cow::Owned(NdArray::zeros((), DType::INTP)?),
                strides: Strides::new(),
                n: 1,
                stride: 0,
                axis: None,
            });
        }
        Ok(map)
    }

    fn fill(&mut self, a: &NdArray, entries: SmallVec<[Entry<'a>; 4]>) -> Result<()> {
        #[derive(PartialEq)]
        enum Fancy {
            None,
            Running,
            Ended,
            Scattered,
        }
        let mut state = Fancy::None;
        let (mut axis, mut result_axis) = (0, 0);
        let mut failed = false;
        for entry in &entries {
            // Integers move together with index arrays.
            if entry.is_fancy() || matches!(entry, Entry::Int(_)) {
                match state {
                    Fancy::None => (state, self.consec) = (Fancy::Running, result_axis),
                    Fancy::Ended => (state, self.consec) = (Fancy::Scattered, 0),
                    _ => {}
                }
            } else if state == Fancy::Running {
                state = Fancy::Ended;
            }
            if entry.is_fancy() && self.arrays.len() >= MAXDIMS {
                bail!(
                    Index,
                    "too many advanced (array) indices. This probably means you are indexing \
                     with too many booleans. (more than {MAXDIMS} found)"
                );
            }
            let mut push = |index: &Cow<'a, NdArray>, n, stride, axis| {
                let (index, strides) = (index.clone(), Strides::new());
                self.arrays.push(IndexArray { index, strides, n, stride, axis });
            };
            match entry {
                Entry::Fancy { index, .. } => {
                    push(index, a.shape()[axis], a.strides()[axis], Some(axis));
                    axis += 1;
                    let lead = self.shape.len() - index.ndim();
                    for (all, &n) in self.shape[lead..].iter_mut().zip(index.shape()) {
                        if n != 1 && n != *all {
                            failed |= *all != 1;
                            *all = n;
                        }
                    }
                }
                Entry::Flag { index, value } => {
                    push(&Cow::Owned(index.clone()), 1, 0, None);
                    let last = self.shape.last_mut().expect("a flag has a dimension");
                    failed |= !value && *last > 1;
                    *last *= *value as usize;
                }
                Entry::Ellipsis(n) => (axis, result_axis) = (axis + n, result_axis + n),
                Entry::NewAxis => result_axis += 1,
                Entry::Slice(_) | Entry::Int(_) => {
                    (axis, result_axis) = (axis + 1, result_axis + 1)
                }
            }
            if failed {
                return Err(broadcast_error(&entries));
            }
        }
        Ok(())
    }

    /// Does every combination of positions stand for several elements?
    pub fn uses_subspace(&self) -> bool {
        self.subspace.as_ref().is_some_and(|s| s.size() != 1)
    }

    fn subshape(&self) -> &[usize] {
        self.subspace.as_ref().map_or(&[], |s| &s.shape)
    }

    /// Shape of the result with the dimensions of the index arrays in front.
    pub fn full_shape(&self) -> Dims {
        self.shape.iter().chain(self.subshape()).copied().collect()
    }

    /// Errors for a result with more elements than there can be, and for more index
    /// arrays than NumPy can iterate over together with the result.
    pub fn check_size(&self) -> Result<()> {
        let found = self.arrays.len();
        if !self.uses_subspace() && found > MAXDIMS - 1 {
            bail!(
                Index,
                "when no subspace is given, the number of index arrays cannot be above {}, \
                 but {found} index arrays found",
                MAXDIMS - 1
            );
        }
        self.check_total()
    }

    /// The errors for too many combinations of positions, or too many elements.
    pub fn check_total(&self) -> Result<()> {
        check_iteration(&self.shape)?;
        if multiply_list(&self.full_shape()).is_none() {
            bail!(Value, "advanced indexing operation result is too large");
        }
        Ok(())
    }

    /// Axes of a result that has the dimensions of the index arrays in front, in the
    /// order in which NumPy returns them.
    fn result_axes(&self) -> SmallVec<[usize; 4]> {
        let (fancy, front) = (self.shape.len(), self.consec);
        (fancy..fancy + front).chain(0..fancy).chain(fancy + front..self.ndim()).collect()
    }

    fn ndim(&self) -> usize {
        self.shape.len() + self.subshape().len()
    }

    /// Bring the dimensions of a result to their places.
    pub fn to_result(&self, a: NdArray) -> NdArray {
        if self.consec == 0 {
            return a;
        }
        let axes = self.result_axes();
        let shape = axes.iter().map(|&i| a.shape()[i]).collect();
        let strides = axes.iter().map(|&i| a.strides()[i]).collect();
        // SAFETY: the same elements in another order of axes.
        unsafe { a.view_raw(a.data_ptr(), a.dtype().clone(), shape, strides) }
    }

    /// Strides of values that are broadcast to the result, with the dimensions of the
    /// index arrays in front. `None` if they do not fit.
    pub fn value_strides(&self, value: &NdArray) -> Option<Strides> {
        let ndim = self.ndim();
        let (mut shape, mut strides) = (value.shape(), value.strides());
        if shape.len() > ndim {
            // Leading axes of length 1 are ignored.
            let (extra, rest) = shape.split_at(shape.len() - ndim);
            if extra.iter().any(|&n| n != 1) && value.size() != rest.iter().product() {
                return None;
            }
            (shape, strides) = (rest, &strides[extra.len()..]);
        }
        let lead = ndim - shape.len();
        let full = self.full_shape();
        let mut out = Strides::from_elem(0, ndim);
        let axes = self.result_axes();
        for (i, (&n, &s)) in shape.iter().zip(strides).enumerate() {
            let axis = axes[lead + i];
            if n == full[axis] && n != 1 {
                out[axis] = s;
            } else if n != 1 {
                return None;
            }
        }
        Some(out)
    }

    /// The error for values of which [`value_strides`](Self::value_strides) knows none.
    #[cold]
    pub fn value_error(&self, value: &NdArray) -> Error {
        let full = self.full_shape();
        let shape: Dims = self.result_axes().iter().map(|&i| full[i]).collect();
        err!(
            Value,
            "shape mismatch: value array of shape {} could not be broadcast to indexing result \
             of shape {}",
            fmt_shape(value.shape()),
            fmt_shape(&shape)
        )
    }

    /// Fail if a position is out of bounds. If there is nothing to do because the index
    /// arrays have an empty shape together, any position is fine.
    pub fn check(&self) -> Result<()> {
        if self.shape.contains(&0) {
            return Ok(());
        }
        self.arrays.iter().try_for_each(IndexArray::check)
    }

    /// New array for the result, with the dimensions of the index arrays in front.
    pub fn allocate(&self, dtype: &DType) -> Result<NdArray> {
        let like: SmallVec<[&[isize]; 4]> = self.arrays.iter().map(|a| &a.strides[..]).collect();
        let Some(sub) = &self.subspace else {
            // SAFETY: the caller writes all elements.
            return unsafe { NdArray::uninit_k_order(&self.shape, dtype, &like) };
        };
        let shape = self.full_shape();
        let item = dtype.itemsize();
        // SAFETY: as above.
        let block = unsafe { NdArray::uninit(shape.clone(), dtype, crate::args::Order::C)? };
        if block.nbytes() == 0 {
            return Ok(block);
        }
        // Elements that belong to the same positions stay together.
        let mut strides = if sub.size() == 1 {
            let mut strides = Strides::from_elem(0, self.shape.len());
            let mut step = item as isize;
            for &axis in best_axis_order(&self.shape, &like).iter().rev() {
                strides[axis] = step;
                step *= self.shape[axis] as isize;
            }
            strides
        } else {
            c_strides(&self.shape, item * sub.size())
        };
        let fancy = strides.len();
        strides.resize(shape.len(), 0);
        let mut order: SmallVec<[usize; 4]> = (0..sub.shape.len()).collect();
        // Steps of huge slices wrap around, and their absolute values can, too.
        order.sort_by_key(|&i| std::cmp::Reverse(sub.strides[i].wrapping_abs()));
        let mut step = item as isize;
        for &i in order.iter().rev() {
            strides[fancy + i] = step;
            step *= sub.shape[i] as isize;
        }
        // SAFETY: another order of axes for the same block. Dtypes of arrays are no
        // subarrays, so that the dimensions are those that were asked for.
        Ok(unsafe { block.view_raw(block.data_ptr(), dtype.clone(), shape, strides) })
    }

    /// Call `f` for all combinations of positions, together with the elements of an array
    /// that belong to them. Positions are checked if `check` is set; they must be within
    /// bounds otherwise, also after `f` or a conversion ran code of somebody else.
    ///
    /// # Safety
    /// `with` must describe elements for the shape of the index arrays, and `f` may use
    /// what it is given only like that.
    pub unsafe fn run(
        &self,
        with: Option<Companion>,
        order: NestOrder,
        check: bool,
        mut f: impl FnMut(Stretch) -> Result<()>,
    ) -> Result<()> {
        let (intp, bool) = (DType::INTP, DType::BOOL);
        let still = Strides::from_elem(0, self.shape.len());
        let with = with.unwrap_or(Companion {
            ptr: std::ptr::null_mut(),
            strides: &still,
            aligned: true,
            dtype: &bool,
            loop_dtype: &bool,
            access: Access::Read,
        });
        let k = self.arrays.len();
        let longest = self.shape.iter().product::<usize>().min(CHUNK);
        let mut offsets: SmallVec<[isize; 32]> = SmallVec::from_elem(0, longest);
        let mut part = |ptrs: &[*mut u8], steps: &[isize], n: usize| {
            let mut start = 0;
            while start < n {
                let count = CHUNK.min(n - start);
                let offsets = &mut offsets[..count];
                for (i, a) in self.arrays.iter().enumerate() {
                    let ptr = ptrs[i].wrapping_offset(start as isize * steps[i]);
                    let positions = Positions { ptr, stride: steps[i], count };
                    // SAFETY: the index arrays are described by themselves.
                    unsafe {
                        if check && let Some(bad) = positions.first_outside(a.n) {
                            return Err(out_of_bounds(bad, a.axis, a.n));
                        }
                        a.add_offsets(positions, i == 0, offsets);
                    }
                }
                let ptr = ptrs[k].wrapping_offset(start as isize * steps[k]);
                f(Stretch { offsets, ptr, step: steps[k] })?;
                start += count;
            }
            Ok(())
        };
        let plain = |a: &NdArray| a.is_aligned() && a.dtype().is_same(&intp);
        let same = with.aligned && with.dtype.is_same(with.loop_dtype);
        // With a subspace, the elements around those of the other array are needed, too, so
        // that they cannot come from a buffer.
        debug_assert!(same || !self.uses_subspace());
        if same && (self.uses_subspace() || self.arrays.iter().all(|a| plain(&a.index))) {
            let mut arrays: SmallVec<[(Cow<NdArray>, Cow<Strides>); 2]> = SmallVec::new();
            for a in &self.arrays {
                arrays.push(if plain(&a.index) {
                    (Cow::Borrowed(&*a.index), Cow::Borrowed(&a.strides))
                } else {
                    let index = a.index.astype(&intp)?;
                    let strides = index.broadcast_strides(&self.shape);
                    (Cow::Owned(index), Cow::Owned(strides.expect("shapes were broadcast")))
                });
            }
            let mut ops: SmallVec<[(*mut u8, &[isize]); 4]> =
                arrays.iter().map(|(a, strides)| (a.data_ptr(), &strides[..])).collect();
            ops.push((with.ptr, with.strides));
            // SAFETY: valid according to the caller.
            return unsafe { LoopNest::new(&self.shape, &ops, order).run(part) };
        }
        let mut ops: SmallVec<[BufferedOp; 4]> =
            self.arrays.iter().map(|a| a.operand(&intp, &a.strides)).collect();
        ops.push(BufferedOp {
            ptr: with.ptr,
            strides: with.strides,
            aligned: with.aligned,
            dtype: with.dtype,
            loop_dtype: with.loop_dtype,
            access: with.access,
            masked: false,
            reduces: false,
        });
        let bufsize = errstate::current()?.bufsize;
        let opts = BufferedOpts { order, bufsize, grow_inner: true, mask: None };
        let mut nest = BufferedNest::new(&self.shape, &ops, opts)?;
        // Conversions of positions raise no errors, so what is found without other conversions
        // comes from `f`, which reports it by itself.
        let quiet = with.dtype.is_same(with.loop_dtype) || nest.flags().contains(CastFlags::NO_FPE);
        // SAFETY: as above.
        let mut walk = || unsafe { nest.run(|run| part(run.ptrs, run.steps, run.n)) };
        if quiet { walk() } else { errstate::checked("cast", walk) }
    }
}

impl IndexArray<'_> {
    fn operand<'s>(&'s self, intp: &'s DType, strides: &'s [isize]) -> BufferedOp<'s> {
        BufferedOp {
            ptr: self.index.data_ptr(),
            strides,
            aligned: self.index.is_aligned(),
            dtype: self.index.dtype(),
            loop_dtype: intp,
            access: Access::Read,
            masked: false,
            reduces: false,
        }
    }

    pub fn ndim(&self) -> usize {
        self.index.ndim()
    }

    /// Fail if a position is out of bounds. The order of the elements decides which one
    /// the message is about.
    fn check(&self) -> Result<()> {
        let bad = |i| out_of_bounds(i, self.axis, self.n);
        if let Some(positions) = plain_positions(&self.index) {
            // SAFETY: elements of the index array.
            return unsafe { positions.first_outside(self.n) }.map_or(Ok(()), |i| Err(bad(i)));
        }
        let intp = DType::INTP;
        let ops = [self.operand(&intp, self.index.strides())];
        let bufsize = errstate::current()?.bufsize;
        let opts = BufferedOpts { order: NestOrder::K, bufsize, grow_inner: true, mask: None };
        let mut nest = BufferedNest::new(self.index.shape(), &ops, opts)?;
        // SAFETY: elements of the index array.
        unsafe {
            nest.run(|run| {
                let part = Positions { ptr: run.ptrs[0], stride: run.steps[0], count: run.n };
                part.first_outside(self.n).map_or(Ok(()), |i| Err(bad(i)))
            })
        }
    }

    /// Add what the positions contribute to the offsets, or start with it.
    #[inline(always)]
    unsafe fn add_offsets(&self, positions: Positions, first: bool, offsets: &mut [isize]) {
        let (n, stride) = (self.n as isize, self.stride);
        // SAFETY: there are as many positions as offsets.
        unsafe {
            if positions.stride == 0 {
                let offset = wrap(positions.at(0), n) * stride;
                if first {
                    offsets.fill(offset);
                } else {
                    offsets.iter_mut().for_each(|o| *o += offset);
                }
            } else if first {
                for (k, o) in offsets.iter_mut().enumerate() {
                    *o = wrap(positions.at(k), n) * stride;
                }
            } else {
                for (k, o) in offsets.iter_mut().enumerate() {
                    *o += wrap(positions.at(k), n) * stride;
                }
            }
        }
    }
}

/// The elements of an index array in the order in which they are in memory, if they can
/// be used as they are and have the same distance.
pub(crate) fn plain_positions(index: &NdArray) -> Option<Positions> {
    let dtype = index.dtype();
    let plain = dtype.num().is_signed()
        && dtype.itemsize() == size_of::<isize>()
        && (dtype.is_same(&DType::INTP) || equiv_types(dtype, &DType::INTP))
        && index.is_aligned();
    let stride = match index.strides() {
        _ if !plain => return None,
        [stride] => *stride,
        _ if index.is_c_contiguous() || index.is_f_contiguous() => size_of::<isize>() as isize,
        _ => return None,
    };
    Some(Positions { ptr: index.data_ptr(), stride, count: index.size() })
}

#[cold]
fn broadcast_error(entries: &[Entry]) -> Error {
    let mut text = String::new();
    for entry in entries {
        let shape = match entry {
            Entry::Fancy { index, .. } => index.shape(),
            Entry::Flag { index, .. } => index.shape(),
            _ => continue,
        };
        text.push_str(&fmt_shape(shape));
        text.push(' ');
    }
    err!(
        Index,
        "shape mismatch: indexing arrays could not be broadcast together with shapes {text}"
    )
}
