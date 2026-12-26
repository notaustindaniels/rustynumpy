//! `ufunc.accumulate`, `ufunc.reduceat` and `ufunc.outer` (`PyUFunc_Accumulate`,
//! `PyUFunc_Reduceat`, `prepare_input_arguments_for_outer` in `umath/ufunc_object.c`).

use rustynumpy_math::fpe::{self, FpFlags};
use smallvec::SmallVec;

use super::call::{ArgSpec, Bound, check_convertible, copy_elements};
use super::reduce::remap::{AxisData, IterOp, OpAxis, fill_axis_data, new_temp_array};
use super::reduce::{Finished, parse_axes, write};
use super::{LoopCtx, LoopFlags, UFunc, UFuncOpts};
use crate::args::{Axis, Casting, Dims, MAXDIMS, Order, Strides};
use crate::array::NdArray;
use crate::array::overlap::{
    Overlap, arrays_overlap, may_share_memory, solve_may_have_internal_overlap,
};
use crate::cast::{CastLoop, CastOpts, cast_error, cast_info, equiv_types, get_cast};
use crate::dtype::{DType, TypeArg, TypeNum};
use crate::error::Result;
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};
use crate::{bail, errstate};

/// Keyword arguments of [`UFunc::accumulate_with`] and [`UFunc::reduceat_with`].
#[derive(Clone, Debug)]
pub struct AccumulateOpts {
    pub axis: Axis,
    /// Class of the dtype to compute with. By default that of `out`, or of the array, except that
    /// sums and products of small integers are computed with `int64` or `uint64`.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AccumulateOpts {
    fn default() -> Self {
        AccumulateOpts { axis: Axis::One(0), dtype: None, out: None, __more: () }
    }
}

impl UFunc {
    /// The results of reducing the first 1, 2, ... elements along `axis`:
    /// `np.add.accumulate(a, axis)`.
    pub fn accumulate(&self, a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
        self.accumulate_with(a, &AccumulateOpts { axis: axis.into(), ..<_>::default() })
    }

    /// [`UFunc::accumulate`] with keyword arguments.
    pub fn accumulate_with(&self, a: &NdArray, opts: &AccumulateOpts) -> Result<NdArray> {
        let (bound, axis) = self.prepare(a, None, opts, "accumulate")?;
        finish("accumulate", accumulate(&bound, a, opts.out.as_ref(), axis)?)
    }

    /// Reduce slices along `axis`: entry `i` of the result is the reduction of
    /// `a[indices[i]:indices[i + 1]]`, or `a[indices[i]]` if that is empty. The last
    /// slice goes to the end.
    pub fn reduceat(
        &self,
        a: &NdArray,
        indices: &NdArray,
        axis: impl Into<Axis>,
    ) -> Result<NdArray> {
        self.reduceat_with(a, indices, &AccumulateOpts { axis: axis.into(), ..<_>::default() })
    }

    /// [`UFunc::reduceat`] with keyword arguments.
    pub fn reduceat_with(
        &self,
        a: &NdArray,
        indices: &NdArray,
        opts: &AccumulateOpts,
    ) -> Result<NdArray> {
        self.check_reducible("reduceat")?;
        let indices = reduceat_indices(indices)?;
        // Conversions of objects can change the array after the check, but not this.
        let starts: Vec<i64> = indices.to_vec()?;
        let (bound, axis) = self.prepare(a, Some(&starts), opts, "reduceat")?;
        finish("reduceat", reduceat(&bound, a, (&indices, &starts), opts.out.as_ref(), axis)?)
    }

    /// Apply the ufunc to all pairs of elements: `np.add.outer(a, b)` has the shape
    /// `a.shape + b.shape`.
    pub fn outer(&self, a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
        let mut out = self.outer_with(a, b, &UFuncOpts::default())?;
        Ok(out.pop().expect("the ufunc has an output"))
    }

    /// [`UFunc::outer`] with keyword arguments. Returns all outputs.
    pub fn outer_with(
        &self,
        a: impl Into<Operand>,
        b: impl Into<Operand>,
        opts: &UFuncOpts,
    ) -> Result<SmallVec<[NdArray; 2]>> {
        if self.signature.is_some() {
            bail!(Type, "method outer is not allowed in ufunc with non-trivial signature");
        }
        if self.nin != 2 {
            bail!(Value, "outer product only supported for binary functions");
        }
        let (a, b) = (a.into().to_array()?, b.into().to_array()?);
        let ndim = a.ndim() + b.ndim();
        if ndim > MAXDIMS {
            bail!(
                Value,
                "maximum supported dimension for an ndarray is {MAXDIMS}, but `{}.outer()` result \
                 would have {ndim}.",
                self.name
            );
        }
        let mut shape = Dims::from_slice(a.shape());
        shape.resize(ndim, 1);
        let a = a.reshape(&shape[..])?;
        self.call_with(&[a.into(), b.into()], opts)
    }

    /// Check the arguments and choose the loop, which works on one dtype only.
    fn prepare(
        &self,
        a: &NdArray,
        starts: Option<&[i64]>,
        opts: &AccumulateOpts,
        method: &str,
    ) -> Result<(Bound<'_>, usize)> {
        self.check_reducible(method)?;
        let signature = self.reduction_classes(opts.dtype.as_ref())?;
        if let Some(out) = &opts.out {
            out.require_writeable("output array")?;
        }
        let axes = parse_axes(&opts.axis, a.ndim())?;
        if a.ndim() == 0 {
            bail!(Type, "cannot {method} on a scalar");
        }
        let [axis] = axes[..] else { bail!(Value, "{method} does not allow multiple axes") };
        if let Some(starts) = starts {
            let n = a.shape()[axis] as i64;
            if let Some(i) = starts.iter().find(|i| !(0..n).contains(*i)) {
                bail!(Index, "index {i} out-of-bounds in {}.{method} [0, {n})", self.name);
            }
        }
        let arr = ArgSpec::Dtype(a.dtype());
        let out = opts.out.as_ref().map(NdArray::dtype);
        Ok((self.bind_reduction(arr, out, signature, true, Casting::Unsafe, method)?, axis))
    }
}

/// Report the errors of the loop, after writing back the result.
fn finish(name: &str, done: Finished) -> Result<NdArray> {
    // NumPy looks at the status flags last. A cast has replaced those of the loop then.
    let cast = done.copy.as_ref().map(|copy| write(copy, &done.result)).transpose()?;
    errstate::report(name, cast.flatten().unwrap_or(done.flags))?;
    Ok(done.result)
}

/// The indices of `reduceat` as a contiguous one-dimensional array of `int64`.
///
/// `reduceat` calls this itself. Bindings use it to report its errors before they convert other
/// arguments.
pub fn reduceat_indices(indices: &NdArray) -> Result<NdArray> {
    match indices.ndim() {
        0 => bail!(Value, "object of too small depth for desired array"),
        1 => {}
        _ => bail!(Value, "object too deep for desired array"),
    }
    let from = indices.dtype();
    let known = matches!(from.num(), TypeNum::Long | TypeNum::LongLong) && !from.is_swapped();
    if !known && !cast_info(from, &DType::I64)?.is_some_and(|c| Casting::Safe.allows(&c)) {
        return Err(cast_error(from, &DType::I64, Casting::Safe, false));
    }
    if known && indices.is_aligned() && indices.is_c_contiguous() {
        return Ok(indices.clone());
    }
    // SAFETY: `copy_elements` writes every element.
    let new = unsafe { NdArray::uninit(indices.shape(), DType::I64, Order::C)? };
    copy_elements(indices, &new)?;
    Ok(new)
}

/// Operands of `accumulate` and `reduceat` once they are ready for the loop, which cannot
/// use buffers.
struct Prepared<'a> {
    /// Where the loop writes.
    target: NdArray,
    /// The elements, aligned and of the dtype of the loop.
    arr: std::borrow::Cow<'a, NdArray>,
    /// The iteration over all axes but one.
    outer: LoopNest,
}

/// Can the loop use the elements where they are?
fn fits(a: &NdArray, dtype: &DType) -> bool {
    a.is_aligned() && equiv_types(a.dtype(), dtype)
}

/// Let NumPy's iterator prepare the operands and take `axis` out of it.
///
/// `axes` lists the axes of `out`, `a` and `indices`. `same_order`: the loop visits the elements of
/// `a` and `out` in the same order, so that one may be the other.
fn prepare_operands<'a>(
    bound: &Bound,
    a: &'a NdArray,
    indices: Option<&NdArray>,
    out: Option<&NdArray>,
    axes: [&[OpAxis]; 3],
    axis: usize,
    same_order: bool,
) -> Result<Prepared<'a>> {
    let ndim = a.ndim();
    let mut ops: SmallVec<[IterOp; 3]> = SmallVec::new();
    ops.push(IterOp::output(out, Some(axes[0])));
    ops.push(IterOp::input(a, Some(axes[1])));
    ops.extend(indices.map(|i| IterOp::input(i, Some(axes[2]))));
    let mut data = fill_axis_data(&ops, ndim, None, false)?;
    let order = data.k_order();
    let backward = data.backward();
    if let Some(out) = out {
        check_convertible(0, out, &bound.dtypes[0], true)?;
    }
    check_convertible(1, a, &bound.dtypes[1], false)?;

    // SAFETY (both blocks): every element is written, by a copy or by the loop.
    let temporary = |data: &AxisData, op: usize, own: Option<&[usize]>, dtype: &DType| unsafe {
        new_temp_array(data, &order, Some(axes[op]), own, dtype)
    };
    let target = match out {
        None => temporary(&data, 0, None, &bound.dtypes[0])?,
        Some(out) => {
            let same = same_order
                && out.data_ptr() == a.data_ptr()
                && out.shape() == a.shape()
                && out.strides() == a.strides()
                && out.dtype().is_same(a.dtype())
                && solve_may_have_internal_overlap(out, 1) == Overlap::No;
            let overlaps = !same && arrays_overlap(out, a)
                || indices.is_some_and(|indices| arrays_overlap(out, indices));
            if overlaps || !fits(out, &bound.dtypes[0]) {
                let copy = temporary(&data, 0, Some(out.shape()), &bound.dtypes[0])?;
                copy_elements(out, &copy)?;
                copy
            } else {
                out.clone()
            }
        }
    };
    data.replace(0, &target, Some(axes[0]));
    let arr = if fits(a, &bound.dtypes[1]) {
        std::borrow::Cow::Borrowed(a)
    } else {
        let copy = temporary(&data, 1, Some(a.shape()), &bound.dtypes[1])?;
        copy_elements(a, &copy)?;
        std::borrow::Cow::Owned(copy)
    };
    data.replace(1, &arr, Some(axes[1]));

    let mut shape = Dims::new();
    let mut strides = [Strides::new(), Strides::new()];
    let mut start = [target.data_ptr(), arr.data_ptr()];
    for &d in order.iter().filter(|d| **d != axis) {
        let n = data.shape[d];
        shape.push(n);
        let flip = out.is_some() && backward[d];
        for op in 0..2 {
            let stride = data.strides[op][d];
            if flip {
                start[op] = start[op].wrapping_offset(stride * (n as isize - 1));
            }
            strides[op].push(if flip { -stride } else { stride });
        }
    }
    let size = shape.iter().try_fold(1isize, |all, &n| all.checked_mul(n as isize));
    if size.is_none() {
        bail!(Value, "iterator is too large");
    }
    let ops = [(start[0], &strides[0][..]), (start[1], &strides[1][..])];
    let outer = LoopNest::new(&shape, &ops, NestOrder::C);
    Ok(Prepared { target, arr, outer })
}

/// Clear the flags, run the loop and collect the flags again.
fn with_flags(bound: &Bound, run: impl FnOnce(&LoopCtx) -> Result<()>) -> Result<FpFlags> {
    let ctx = bound.ctx();
    if bound.has(LoopFlags::NO_FPE) {
        run(&ctx)?;
        return Ok(FpFlags::EMPTY);
    }
    fpe::clear();
    run(&ctx)?;
    Ok(fpe::get())
}

/// Copies the first elements of the reductions.
struct First {
    itemsize: usize,
    /// For elements that own something.
    cast: Option<CastLoop>,
}

impl First {
    fn new(bound: &Bound) -> Result<First> {
        let (from, to) = (&bound.dtypes[1], &bound.dtypes[2]);
        let cast =
            to.is_refcounted().then(|| get_cast(from, to, CastOpts::default())).transpose()?;
        Ok(First { itemsize: to.itemsize(), cast })
    }
    /// # Safety
    /// Both pointers must be valid for an element, and the one at `to` initialised if it
    /// owns something.
    #[inline]
    unsafe fn copy(&self, from: *const u8, to: *mut u8) -> Result<()> {
        match &self.cast {
            Some(cast) => unsafe { cast.call(from, 0, to, 0, 1) },
            None => {
                unsafe { std::ptr::copy(from, to, self.itemsize) };
                Ok(())
            }
        }
    }
}

fn accumulate(bound: &Bound, a: &NdArray, out: Option<&NdArray>, axis: usize) -> Result<Finished> {
    let (ndim, dtypes) = (a.ndim(), &bound.dtypes);
    let first = First::new(bound)?;
    let direct = ndim == 1
        && fits(a, &dtypes[1])
        && match out {
            None => true,
            Some(out) => fits(out, &dtypes[0]) && !may_share_memory(out, a, None)?,
        };
    let (target, arr, outer) = if direct {
        let target = match out {
            Some(out) => out.clone(),
            // SAFETY: the loop writes every element.
            None => unsafe { NdArray::uninit(a.shape(), &dtypes[0], Order::C)? },
        };
        (target, std::borrow::Cow::Borrowed(a), None)
    } else {
        let axes: SmallVec<[OpAxis; 4]> = (0..ndim).map(OpAxis::Own).collect();
        let done = prepare_operands(bound, a, None, out, [&axes, &axes, &[]], axis, true)?;
        (done.target, done.arr, Some(done.outer))
    };

    let func = bound.kernel()?;
    let mut flags = FpFlags::EMPTY;
    let count = arr.shape()[axis];
    if count > 0 && target.size() > 0 {
        if outer.is_none() && target.shape() != arr.shape() {
            bail!(Value, "provided out is the wrong size for the accumulation.");
        }
        let (to, by) = (target.strides()[axis], arr.strides()[axis]);
        // SAFETY: both pointers run along `axis` of the operands, which have the same shape
        // there. They are the same array or do not overlap.
        let lane = |ctx: &LoopCtx, out: *mut u8, from: *mut u8| unsafe {
            first.copy(from, out)?;
            if count > 1 {
                let args = [out, from.wrapping_offset(by), out.wrapping_offset(to)];
                func(ctx, &args, &[count - 1], &[to, by, to])?;
            }
            Ok(())
        };
        flags = with_flags(bound, |ctx| match &outer {
            None => lane(ctx, target.data_ptr(), arr.data_ptr()),
            // SAFETY: the operands were broadcast to the shape of the iteration.
            Some(outer) => unsafe {
                outer.run(|p, s, n| {
                    (0..n as isize).try_for_each(|i| {
                        lane(ctx, p[0].wrapping_offset(s[0] * i), p[1].wrapping_offset(s[1] * i))
                    })
                })
            },
        })?;
    }
    Ok(Finished::new(out, target, flags))
}

/// `starts` are the elements of `indices`, which have been checked.
fn reduceat(
    bound: &Bound,
    a: &NdArray,
    (indices, starts): (&NdArray, &[i64]),
    out: Option<&NdArray>,
    axis: usize,
) -> Result<Finished> {
    let (ndim, dtypes) = (a.ndim(), &bound.dtypes);
    if dtypes[2].is_refcounted() && dtypes[2].num() != TypeNum::Object {
        bail!(Type, "reduceat currently only supports `object` dtype with references");
    }
    let first = First::new(bound)?;
    let (target, arr, outer) = if out.is_none() && ndim == 1 && fits(a, &dtypes[0]) {
        // SAFETY: the loop writes every element.
        let target = unsafe { NdArray::uninit(indices.shape(), &dtypes[0], Order::C)? };
        (target, std::borrow::Cow::Borrowed(a), None)
    } else {
        let own: SmallVec<[OpAxis; 4]> = (0..ndim).map(OpAxis::Own).collect();
        let mut elements = own.clone();
        elements[axis] = OpAxis::New;
        let mut slices: SmallVec<[OpAxis; 4]> = SmallVec::from_elem(OpAxis::New, ndim);
        slices[axis] = OpAxis::Own(0);
        let axes = [&own[..], &elements[..], &slices[..]];
        let done = prepare_operands(bound, a, Some(indices), out, axes, axis, false)?;
        (done.target, done.arr, Some(done.outer))
    };

    let func = bound.kernel()?;
    let mut flags = FpFlags::EMPTY;
    if target.size() > 0 {
        let length = arr.shape()[axis] as i64;
        let (to, by) = (target.strides()[axis], arr.strides()[axis]);
        // SAFETY: the indices are valid for `a`, and the result has an element for each of
        // them. It does not overlap with the others.
        let lane = |ctx: &LoopCtx, out: *mut u8, from: *mut u8| unsafe {
            let mut error = None;
            for (i, &start) in starts.iter().enumerate() {
                let end = starts.get(i + 1).copied().unwrap_or(length);
                let out = out.wrapping_offset(to * i as isize);
                let from = from.wrapping_offset(by * start as isize);
                first.copy(from, out)?;
                if end - start > 1 {
                    let args = [out, from.wrapping_offset(by), out];
                    let result = func(ctx, &args, &[(end - start - 1) as usize], &[0, by, 0]);
                    if let Err(e) = result {
                        // With several axes NumPy only looks at the end of a lane whether there
                        // was an error, so that the last one counts.
                        if outer.is_none() {
                            return Err(e);
                        }
                        error = Some(e);
                    }
                }
            }
            error.map_or(Ok(()), Err)
        };
        flags = with_flags(bound, |ctx| match &outer {
            None => lane(ctx, target.data_ptr(), arr.data_ptr()),
            // SAFETY: the operands were broadcast to the shape of the iteration.
            Some(outer) => unsafe {
                outer.run(|p, s, n| {
                    (0..n as isize).try_for_each(|i| {
                        lane(ctx, p[0].wrapping_offset(s[0] * i), p[1].wrapping_offset(s[1] * i))
                    })
                })
            },
        })?;
    }
    Ok(Finished::new(out, target, flags))
}
