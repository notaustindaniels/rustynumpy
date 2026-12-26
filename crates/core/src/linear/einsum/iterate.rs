//! Running over the operands (`PyArray_EinsteinSum` of `multiarray/einsum.cpp`, with the choices that
//! `multiarray/nditer_constr.c` makes for it).

use smallvec::SmallVec;

use super::kernels;
use super::parse::AxisMap;
use crate::args::{Casting, Order, Strides};
use crate::array::overlap::{Overlap, arrays_overlap, solve_may_have_internal_overlap};
use crate::array::{NdArray, assign_with, can_cast};
use crate::bail;
use crate::cast::equiv_types;
use crate::dtype::{DType, ResultArg, result_type};
use crate::error::{Error, Result};
use crate::object::runtime;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts};
use crate::ufunc::remap::{IterOp, fill_axis_data, new_temp_array};

/// Elements per buffer. `np.setbufsize` does not matter here.
const BUFSIZE: usize = 8192;

/// The dtype to calculate in if none was asked for (`npyiter_get_common_dtype`).
fn common_dtype<'a>(mut ops: impl Iterator<Item = &'a NdArray> + Clone) -> Result<DType> {
    let mut all = ops.clone();
    let first = all.next().expect("there is an operand").dtype();
    if all.all(|a| a.dtype().is_same(first)) {
        return Ok(first.to_native());
    }
    result_type(ops.by_ref().map(|a| {
        let dtype = a.dtype().to_native();
        if a.ndim() == 0 { ResultArg::Array(dtype) } else { ResultArg::DType(dtype) }
    }))
}

/// `npyiter_check_casting` for operand `i`.
fn check_casting(i: usize, a: &NdArray, want: &DType, casting: Casting, out: bool) -> Result<()> {
    let have = a.dtype();
    if equiv_types(have, want) {
        return Ok(());
    }
    if !can_cast(have, want, casting) {
        bail!(
            Type,
            "Iterator operand {i} dtype could not be cast from {have:?} to {want:?} according to \
             the rule '{casting}'"
        );
    }
    if out && !can_cast(want, have, casting) {
        bail!(
            Type,
            "Iterator requested dtype could not be cast from {want:?} to {have:?}, the operand {i} \
             dtype, according to the rule '{casting}'"
        );
    }
    Ok(())
}

/// `PyArray_AssignZero`. `new`: this is newly allocated memory without gaps.
fn fill_zero(a: &NdArray, new: bool) -> Result<()> {
    let num = a.dtype().num();
    if new && (num.is_number() || num.is_bool()) {
        // SAFETY: the array covers its memory, and all bits zero are 0 or false.
        unsafe { std::ptr::write_bytes(a.data_ptr(), 0, a.nbytes()) };
        return Ok(());
    }
    if a.dtype().has_object() && !a.dtype().is_structured() {
        let zero = runtime().from_scalar(&Scalar::I64(0))?;
        let nest = LoopNest::new(a.shape(), &[(a.data_ptr(), a.strides())], NestOrder::Any);
        // SAFETY: the elements of an array of objects are references or null.
        return unsafe {
            nest.run(|p, s, n| {
                for i in 0..n as isize {
                    zero.clone().store(p[0].wrapping_offset(i * s[0]));
                }
                Ok(())
            })
        };
    }
    assign_with(a, &NdArray::from_elem(false), Casting::Safe, None)
}

/// Add up the products of `ops` along the axes that `maps` describe.
pub(super) fn sum_of_products(
    mut ops: SmallVec<[NdArray; 4]>,
    out: Option<&NdArray>,
    maps: &[AxisMap],
    dtype: Option<&DType>,
    order: Order,
    casting: Casting,
) -> Result<NdArray> {
    let nop = ops.len();
    let ndim = maps[nop].len();
    if let Some(out) = out {
        out.require_writeable("operand array with iterator write flag set")?;
    }

    let mut data = {
        let mut iter_ops: SmallVec<[IterOp; 4]> =
            ops.iter().zip(maps).map(|(op, map)| IterOp::input(op, Some(map))).collect();
        iter_ops.push(IterOp { no_broadcast: false, ..IterOp::output(out, Some(&maps[nop])) });
        fill_axis_data(&iter_ops, ndim, None, false)?
    };
    let Some(size) = data.size else { bail!(Value, "iterator is too large") };

    let fortran = || ops.iter().chain(out).all(NdArray::is_f_contiguous);
    let axes: SmallVec<[usize; 4]> = match order {
        Order::K => data.k_order(),
        Order::F => (0..ndim).rev().collect(),
        Order::A if fortran() => (0..ndim).rev().collect(),
        _ => (0..ndim).collect(),
    };
    let backward = (order == Order::K && out.is_some()).then(|| data.backward());

    // The dtype of the loop, and that of a new array.
    let want = match dtype {
        Some(dtype) => dtype.clone(),
        None => common_dtype(ops.iter().chain(out))?,
    };
    let native = want.to_native();
    for (i, op) in ops.iter().enumerate() {
        check_casting(i, op, &native, casting, false)?;
    }
    if let Some(out) = out {
        check_casting(nop, out, &native, casting, true)?;
    }

    let fits = |a: &NdArray| a.is_aligned() && equiv_types(a.dtype(), &native);
    let map = Some(&maps[nop][..]);
    // SAFETY (both allocations): the array is filled before it is read.
    let (target, copied) = match out {
        None => (unsafe { new_temp_array(&data, &axes, map, None, &want)? }, false),
        Some(out) if ops.iter().any(|op| arrays_overlap(out, op)) => {
            let own = Some(out.shape());
            let copy = unsafe { new_temp_array(&data, &axes, map, own, &native)? };
            copy.assign(out)?;
            (copy, true)
        }
        Some(out) => (out.clone(), false),
    };
    data.replace(nop, &target, map);
    for op in &mut ops {
        // Operands without axes are converted before the loop.
        if op.ndim() == 0 && !fits(op) {
            *op = op.converted(&native, Order::K)?;
        }
    }

    let all_fit = ops.iter().chain([&target]).all(fits);
    let run = || {
        fill_zero(&target, out.is_none())?;
        if kernels::select_loop(native.num(), &SmallVec::<[isize; 8]>::from_elem(0, nop + 1))
            .is_none()
        {
            bail!(Type, "invalid data type for einsum");
        }
        if size == 0 && all_fit {
            return Ok(());
        }

        let shape: SmallVec<[usize; 4]> = axes.iter().map(|&d| data.shape[d]).collect();
        let mut ptrs: SmallVec<[*mut u8; 4]> =
            ops.iter().chain([&target]).map(NdArray::data_ptr).collect();
        let mut strides: SmallVec<[Strides; 4]> =
            data.strides.iter().map(|s| axes.iter().map(|&d| s[d]).collect()).collect();
        for (i, &d) in axes.iter().enumerate() {
            if backward.as_ref().is_some_and(|backward| backward[d]) {
                for (p, strides) in ptrs.iter_mut().zip(&mut strides) {
                    *p = p.wrapping_offset(strides[i] * (shape[i] as isize - 1));
                    strides[i] = -strides[i];
                }
            }
        }

        if all_fit {
            let raw: SmallVec<[(*mut u8, &[isize]); 4]> =
                ptrs.iter().zip(&strides).map(|(&p, s)| (p, &s[..])).collect();
            let nest = LoopNest::new(&shape, &raw, NestOrder::C);
            let (_, steps, _) = nest.layout();
            // The buffered iterator cuts long runs into pieces, and it copies elements to make long
            // runs of short ones. That matters for the rounding of a sum, and if elements of the
            // result share memory. NumPy uses another one here for up to two operands.
            let exact = native.num().is_integer() || native.num().is_bool();
            let distinct = |out: &NdArray| solve_may_have_internal_overlap(out, 1) == Overlap::No;
            let uncut = nop <= 2 && matches!(nest.depth(), 2 | 3)
                || (exact || steps.get(nop).is_some_and(|step| *step != 0))
                    && out.is_none_or(distinct);
            if uncut {
                // SAFETY: all operands fit, and the result overlaps none of the others.
                return unsafe { run_rows(&nest, &native, nop + 1) };
            }
        }

        let mut buffered: SmallVec<[BufferedOp; 4]> = SmallVec::new();
        for (i, array) in ops.iter().chain([&target]).enumerate() {
            buffered.push(BufferedOp {
                ptr: ptrs[i],
                strides: &strides[i],
                aligned: array.is_aligned(),
                dtype: array.dtype(),
                loop_dtype: &native,
                access: if i == nop { Access::ReadWrite } else { Access::Read },
                masked: false,
                reduces: data.reduces[i],
            });
        }
        let opts =
            BufferedOpts { order: NestOrder::C, bufsize: BUFSIZE, grow_inner: false, mask: None };
        // This warns about complex numbers that become real, even if there are none.
        let mut nest = BufferedNest::new(&shape, &buffered, opts)?;
        if size == 0 {
            return Ok(());
        }
        let mut started = None;
        // SAFETY: as above, the buffers included.
        unsafe {
            nest.run(|run| {
                // The steps are the same for all runs.
                let (func, steps) = match &mut started {
                    Some(started) => started,
                    None => {
                        let func = loop_for(&native, run.steps)?;
                        let mut steps: SmallVec<[isize; 8]> = SmallVec::from_slice(run.steps);
                        steps.resize(2 * (nop + 1), 0);
                        started.insert((func, steps))
                    }
                };
                kernels::call(*func, run.ptrs, [run.n, 1], steps)
            })
        }
    };
    let result = run();
    if copied && let Some(out) = out {
        // NumPy also does this after an error.
        out.assign(&target)?;
    }
    result?;
    Ok(out.cloned().unwrap_or(target))
}

fn loop_for(dtype: &DType, steps: &[isize]) -> Result<crate::ufunc::LoopFn> {
    kernels::select_loop(dtype.num(), steps)
        .ok_or_else(|| Error::type_("invalid data type for einsum"))
}

/// Run over operands of one dtype.
///
/// # Safety
/// They must be valid and aligned, and there must be elements. The last one is the result, and does
/// not overlap the others.
unsafe fn run_rows(nest: &LoopNest, dtype: &DType, nop: usize) -> Result<()> {
    let (lengths, all_steps, start) = nest.layout();
    let length = |d: usize| lengths.get(d).copied().unwrap_or(1);
    // Along a row, and from row to row. There are no axes if there is a single element.
    let mut steps: SmallVec<[isize; 8]> = SmallVec::from_elem(0, 2 * nop);
    let given = all_steps.len().min(2 * nop);
    steps[..given].copy_from_slice(&all_steps[..given]);
    let func = loop_for(dtype, &steps[..nop])?;

    let mut ptrs: SmallVec<[*mut u8; 4]> = SmallVec::from_slice(start);
    let mut index: SmallVec<[usize; 4]> = SmallVec::from_elem(0, lengths.len().saturating_sub(2));
    'rows: loop {
        // SAFETY: the caller has checked the operands, and this stays inside of them.
        unsafe { kernels::call(func, &ptrs, [length(0), length(1)], &steps)? };
        for (d, i) in index.iter_mut().enumerate() {
            let steps = &all_steps[(d + 2) * nop..(d + 3) * nop];
            *i += 1;
            let turns = *i == length(d + 2);
            let by = if turns { 1 - *i as isize } else { 1 };
            for (p, step) in ptrs.iter_mut().zip(steps) {
                *p = p.wrapping_offset(by * step);
            }
            if !turns {
                continue 'rows;
            }
            *i = 0;
        }
        return Ok(());
    }
}
