//! `argmax` and `argmin` (`_PyArray_ArgMinMaxCommon` in `multiarray/calculation.c`).

use super::{check_axis, free_functions};
use crate::args::{Axis, Casting, Dims, Order, Strides};
use crate::array::{NdArray, may_overlap, require_cast};
use crate::bail;
use crate::dtype::DType;
use crate::dtype_ops::{self, ArgFn, dtype_ops};
use crate::error::Result;
use crate::strided::{LoopNest, NestOrder};

/// Keyword arguments of [`argmax_with`] and [`argmin_with`].
#[derive(Clone, Debug, Default)]
pub struct ArgmaxOpts {
    /// Of an integer dtype that `int64` can hold.
    pub out: Option<NdArray>,
    /// Keep the axis in the result, with length 1 (all axes if `axis` is `None`).
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Elements of a lane that are worth being copied to a buffer for the sake of a vector loop.
const WORTH_A_COPY: usize = 32;
/// Bytes in the buffer, unless lanes are long.
const BUFFER: usize = 1 << 17;

impl NdArray {
    /// Position of the first largest element along `axis`, or of the first NaN. `None` counts
    /// the elements of the whole array in C order.
    ///
    /// An error if there are no elements, or if they have no order.
    pub fn argmax(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argmax_with(axis, &ArgmaxOpts::default())
    }
    /// [`NdArray::argmax`] with keyword arguments.
    pub fn argmax_with(&self, axis: impl Into<Axis>, opts: &ArgmaxOpts) -> Result<NdArray> {
        arg_extremum(self, &axis.into(), opts, false)
    }

    /// Position of the first smallest element along `axis`, or of the first NaN: see
    /// [`NdArray::argmax`].
    pub fn argmin(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argmin_with(axis, &ArgmaxOpts::default())
    }
    /// [`NdArray::argmin`] with keyword arguments.
    pub fn argmin_with(&self, axis: impl Into<Axis>, opts: &ArgmaxOpts) -> Result<NdArray> {
        arg_extremum(self, &axis.into(), opts, true)
    }
}

free_functions! {
    /// Position of the first largest element of `a` along `axis`: see [`NdArray::argmax`].
    argmax argmax_with(axis: impl Into<Axis>) ArgmaxOpts;
    /// Position of the first smallest element of `a` along `axis`: see [`NdArray::argmin`].
    argmin argmin_with(axis: impl Into<Axis>) ArgmaxOpts;
}

fn arg_extremum(a: &NdArray, axis: &Axis, opts: &ArgmaxOpts, is_min: bool) -> Result<NdArray> {
    let name = if is_min { "argmin" } else { "argmax" };
    let func_for = |dtype: &DType| -> Option<ArgFn> {
        let ops = dtype_ops(dtype);
        if is_min { ops.argmin } else { ops.argmax }
    };
    let func = func_for(a.dtype());
    // Everything in a row is the most frequent case.
    let whole = match axis {
        Axis::None => a.ndim() <= 1 || a.is_c_contiguous(),
        Axis::One(axis) => a.ndim() == 1 && matches!(axis, 0 | -1),
        Axis::Many(_) => false,
    };
    if whole
        && opts.out.is_none()
        && !opts.keepdims
        && !a.dtype().is_swapped()
        && let Some(func) = func
    {
        let n = a.size();
        if n == 0 {
            return Err(dtype_ops::empty_sequence(name));
        }
        let step = if let [step] = a.strides() { *step } else { a.itemsize() as isize };
        // SAFETY: these are the elements of `a`.
        let i = unsafe { func(a.dtype(), a.data_ptr(), step, n)? };
        return Ok(NdArray::from_elem(i as i64));
    }

    let (mut lanes, axis_index) = check_axis(a, axis)?;
    let Some(mut func) = func else { return Err(dtype_ops::not_ordered()) };
    let n = lanes.shape()[axis_index];
    if n == 0 {
        return Err(dtype_ops::empty_sequence(name));
    }
    let mut outer = Dims::from_slice(lanes.shape());
    outer.remove(axis_index);
    let shape = match (opts.keepdims, axis) {
        (false, _) => outer.clone(),
        (true, Axis::None) => Dims::from_elem(1, a.ndim()),
        (true, _) => {
            let mut shape = Dims::from_slice(a.shape());
            if let Some(n) = shape.get_mut(axis_index) {
                *n = 1;
            }
            shape
        }
    };

    let positions = match &opts.out {
        // SAFETY: `search` writes all elements.
        None => unsafe { NdArray::uninit(shape, DType::INTP, Order::C)? },
        Some(out) => {
            if out.shape() != &shape[..] {
                bail!(Value, "output array does not match result of np.{name}.");
            }
            require_cast(out.dtype(), &DType::INTP, Casting::Safe, out.ndim() == 0)?;
            out.require_writeable("WRITEBACKIFCOPY base")?;
            let direct = out.is_c_contiguous()
                && out.is_aligned()
                && out.dtype().num().canonical() == DType::INTP.num().canonical()
                && !out.dtype().is_swapped();
            if direct {
                out.clone()
            } else {
                // SAFETY: as above.
                unsafe { NdArray::uninit(shape, DType::INTP, Order::C)? }
            }
        }
    };

    // NumPy converts what is not a contiguous array of the native dtype. We have to do so if
    // `out` is in the way; and for swapped numbers the vector loops make up for it.
    let plain = |a: &NdArray| a.is_c_contiguous() && a.is_aligned() && a.is_writeable();
    let last = axis_index + 1 == lanes.ndim();
    let swapped = lanes.dtype().is_swapped();
    let in_the_way = opts.out.as_ref().is_some_and(|out| may_overlap(out, &lanes));
    if swapped || in_the_way && !(last && plain(&lanes)) {
        lanes = lanes.converted(&lanes.dtype().canonical()?, Order::K)?;
        func = func_for(lanes.dtype()).expect("the byte order makes no difference");
    }
    search(&lanes, axis_index, &outer, func, &positions)?;
    match &opts.out {
        None => Ok(positions),
        Some(out) => {
            if !out.storage().ptr_eq(positions.storage()) {
                out.assign(&positions)?;
            }
            Ok(out.clone())
        }
    }
}

/// Apply `func` to all lanes of `a` along `axis`. `outer` is the shape without this axis, and
/// `to` a contiguous array with one element per lane.
fn search(a: &NdArray, axis: usize, outer: &[usize], func: ArgFn, to: &NdArray) -> Result<()> {
    let (n, by) = (a.shape()[axis], a.strides()[axis]);
    let mut from_steps = Strides::from_slice(a.strides());
    from_steps.remove(axis);
    let to_steps = crate::args::c_strides(outer, size_of::<i64>());
    let ops = [(a.data_ptr(), &from_steps[..]), (to.data_ptr(), &to_steps[..])];
    let nest = LoopNest::new(outer, &ops, NestOrder::C);

    let (dtype, itemsize) = (a.dtype(), a.itemsize());
    let gather: Option<Gather> = match itemsize {
        _ if by == itemsize as isize || n < WORTH_A_COPY => None,
        _ if !(dtype.num().is_number() || dtype.num().is_bool()) => None,
        1 => Some(gather::<u8>),
        2 => Some(gather::<u16>),
        4 => Some(gather::<u32>),
        8 => Some(gather::<u64>),
        16 => Some(gather::<u128>),
        _ => None,
    };
    let mut at_once = 0;
    let buffer = match gather {
        None => None,
        Some(gather) => {
            at_once = (BUFFER / n.saturating_mul(itemsize)).clamp(4, 64);
            at_once = at_once.min(outer.iter().product());
            // SAFETY: `gather` writes the lanes before they are read.
            Some((gather, unsafe { NdArray::uninit([at_once, n], dtype, Order::C)? }))
        }
    };
    // Comparisons of objects can fail. NumPy looks at the other lanes nevertheless, and
    // reports the last error.
    let mut error = None;
    // SAFETY: a lane starts at every position of the nest, and has `n` elements. `to` takes
    // one position per lane; its elements are aligned.
    unsafe {
        nest.run(|ptrs, steps, lanes| {
            let place = |i: usize| ptrs[1].wrapping_offset(i as isize * steps[1]).cast::<i64>();
            let start = |i: usize| ptrs[0].wrapping_offset(i as isize * steps[0]) as *const u8;
            let Some((gather, buffer)) = &buffer else {
                for i in 0..lanes {
                    match func(dtype, start(i), by, n) {
                        Ok(at) => *place(i) = at as i64,
                        Err(e) => error = Some(e),
                    }
                }
                return Ok(());
            };
            let mut done = 0;
            while done < lanes {
                let some = at_once.min(lanes - done);
                gather(start(done), by, n, steps[0], some, buffer.data_ptr());
                for i in 0..some {
                    let lane = buffer.data_ptr().add(i * n * itemsize);
                    *place(done + i) = func(dtype, lane, itemsize as isize, n)? as i64;
                }
                done += some;
            }
            Ok(())
        })?;
    }
    error.map_or(Ok(()), Err)
}

type Gather = unsafe fn(*const u8, isize, usize, isize, usize, *mut u8);

/// Copy `lanes` lanes of `n` elements at distance `by`, which start at distance `across`, so
/// that they are contiguous.
///
/// # Safety
/// All these elements must be readable, and `to` must have room for them.
unsafe fn gather<T: Copy>(
    from: *const u8,
    by: isize,
    n: usize,
    across: isize,
    lanes: usize,
    to: *mut u8,
) {
    let copy = |lane: usize, i: usize| unsafe {
        let from = from.wrapping_offset(lane as isize * across + i as isize * by).cast::<T>();
        to.cast::<T>().add(lane * n + i).write_unaligned(from.read_unaligned());
    };
    if across.unsigned_abs() < by.unsigned_abs() {
        for i in 0..n {
            for lane in 0..lanes {
                copy(lane, i);
            }
        }
    } else {
        for lane in 0..lanes {
            for i in 0..n {
                copy(lane, i);
            }
        }
    }
}
