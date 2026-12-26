//! `ufunc.accumulate` and `ufunc.reduceat` (`PyUFunc_Accumulate` and
//! `PyUFunc_Reduceat` in `ufunc_object.c`).
//!
//! Neither can work in buffers, because every result is needed again for the next
//! one. If the dtypes differ, the whole arrays are converted first.

use super::exec::may_raise_fp_errors;
use super::reduction::{ReduceAxes, Reduction, check_out, find_loop};
use super::{ArrayMethod, Loop, LoopFlags, Ufunc};
use crate::alloc::Allocated;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{Casting, Order};
use crate::math::fpstatus;
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags, OperandKind};
use crate::overlap::arrays_overlap;
use crate::raw::RawArray;
use crate::transfer::{self, Request, Transfer, copy_element};
use smallvec::SmallVec;

/// The arguments of [`prepare_accumulate`] and [`prepare_reduceat`].
#[derive(Clone, Copy)]
pub struct AccumulateArgs<'a> {
    pub array: &'a RawArray,
    /// Must be a single axis.
    pub axes: ReduceAxes<'a>,
    /// The class of `dtype=`.
    pub dtype: Option<DTypeClass>,
    pub out: Option<&'a RawArray>,
}

impl<'a> AccumulateArgs<'a> {
    pub fn new(array: &'a RawArray) -> AccumulateArgs<'a> {
        AccumulateArgs {
            array,
            axes: ReduceAxes::First,
            dtype: None,
            out: None,
        }
    }
}

/// An accumulation for which everything but the memory layout is settled.
pub struct PreparedAccumulate<'a> {
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: [DType; 3],
    array: &'a RawArray,
    out: Option<&'a RawArray>,
    axis: usize,
    /// Where the segments start, for `reduceat`.
    indices: Option<&'a [isize]>,
}

/// Finds the loop and the dtypes for `ufunc.accumulate`.
pub fn prepare_accumulate<'a>(
    ufunc: &'a Ufunc,
    args: &AccumulateArgs<'a>,
) -> Result<PreparedAccumulate<'a>> {
    prepare(Reduction::Accumulate, ufunc, args, None)
}

/// Checks the indices, and finds the loop and the dtypes for `ufunc.reduceat`.
pub fn prepare_reduceat<'a>(
    ufunc: &'a Ufunc,
    args: &AccumulateArgs<'a>,
    indices: &'a [isize],
) -> Result<PreparedAccumulate<'a>> {
    prepare(Reduction::ReduceAt, ufunc, args, Some(indices))
}

fn prepare<'a>(
    operation: Reduction,
    ufunc: &'a Ufunc,
    args: &AccumulateArgs<'a>,
    indices: Option<&'a [isize]>,
) -> Result<PreparedAccumulate<'a>> {
    operation.check(ufunc)?;
    check_out(args.out)?;
    let array = args.array;
    let axis = operation.single_axis(args.axes, array.ndim())?;
    let name = operation.name();
    let len = array.shape[axis];
    for &index in indices.unwrap_or_default() {
        if !(0..len).contains(&index) {
            return Err(Error::index(format!(
                "index {index} out-of-bounds in {}.{name} [0, {len})",
                ufunc.name
            )));
        }
    }
    let (method, dtypes) = find_loop(
        ufunc,
        &array.dtype,
        args.out.map(|out| &out.dtype),
        [args.dtype, None],
        true,
        Casting::Unsafe,
        name,
    )?;
    if indices.is_some() && dtypes[2].has_refs() && dtypes[2].num() != TypeNum::Object {
        return Err(Error::type_(
            "reduceat currently only supports `object` dtype with references",
        ));
    }
    Ok(PreparedAccumulate {
        ufunc,
        method,
        dtypes,
        array,
        out: args.out,
        axis,
        indices,
    })
}

// SAFETY: whoever sends it to another thread for `run` has to make sure that the
// arrays can be used there, which is part of the contract of `run`.
unsafe impl Send for PreparedAccumulate<'_> {}

impl PreparedAccumulate<'_> {
    /// Whether [`run`](Self::run) needs the host.
    pub fn needs_host(&self) -> bool {
        self.method.flags.contains(LoopFlags::NEEDS_HOST)
            || self.dtypes.iter().any(DType::needs_api)
            || self.array.dtype.needs_api()
            || self.out.is_some_and(|out| out.dtype.needs_api())
    }

    /// The dtypes of the result so far, the elements, and the result.
    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    /// The number of elements to look at.
    pub fn size_hint(&self) -> usize {
        self.array.size()
    }

    /// Computes the result. Returns it unless there is an `out` array.
    ///
    /// # Safety
    /// The array must be readable and `out` writable, also from the current
    /// thread. Nobody else may access `out`, or write to the array, until this
    /// returns. The host must be available if [`needs_host`](Self::needs_host)
    /// says so.
    pub unsafe fn run(self) -> Result<Option<Allocated>> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if self.needs_iterator() {
                self.run_iterator()
            } else {
                self.run_row()
            }
        }
    }

    fn operation(&self) -> Reduction {
        match self.indices {
            None => Reduction::Accumulate,
            Some(_) => Reduction::ReduceAt,
        }
    }

    /// Whether the iterator will convert the result to another type of number.
    fn casts_back(&self, iter: &NdIter) -> bool {
        let (Some(out), OperandKind::Copied { write_back: true }) =
            (self.out, iter.operand_kind(0))
        else {
            return false;
        };
        let (from, to) = (self.dtypes[0].num(), out.dtype.num());
        let is_same = from.kind() == to.kind() && from.itemsize() == to.itemsize();
        from.is_numeric() && to.is_numeric() && !is_same
    }

    /// Whether there are more axes, or arrays must be converted or copied.
    fn needs_iterator(&self) -> bool {
        let array = self.array;
        let fits =
            |array: &RawArray, i: usize| array.is_aligned() && self.dtypes[i].equiv(&array.dtype);
        array.ndim() > 1
            || !fits(array, 1)
            || self.out.is_some_and(|out| {
                self.indices.is_some() || !fits(out, 0) || arrays_overlap(out, array)
            })
    }

    /// Computes a one-dimensional result.
    ///
    /// # Safety
    /// See [`run`](Self::run). [`needs_iterator`](Self::needs_iterator) must be
    /// false.
    unsafe fn run_row(&self) -> Result<Option<Allocated>> {
        let allocated = match self.out {
            Some(_) => None,
            None => {
                let len = self
                    .indices
                    .map_or(self.array.shape[0], |indices| indices.len() as isize);
                Some(Allocated::uninit(&[len], self.dtypes[0].clone(), Order::C)?)
            }
        };
        let (Some(result), array) = (allocated.as_deref().or(self.out), self.array) else {
            return Err(Error::runtime("an accumulation has no result"));
        };
        // The order matters: arrays without elements may differ in shape.
        if array.size() == 0 || result.size() == 0 {
            return Ok(allocated);
        }
        if self.indices.is_none() && result.shape != array.shape {
            return Err(Error::value(
                "provided out is the wrong size for the accumulation.",
            ));
        }
        let row = Row::new(self, result, array)?;
        let check = !row.inner.flags().contains(LoopFlags::NO_FP_ERRORS);
        errstate::checked(self.operation().name(), check, || {
            // SAFETY: both arrays are aligned and have the loop's dtypes. Shapes
            // and indices were checked.
            unsafe { row.run(self, result.data, array.data)? };
            row.inner.finish()
        })?;
        Ok(allocated)
    }

    /// Computes one row after the other, with converted copies of the arrays where
    /// necessary.
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn run_iterator(&self) -> Result<Option<Allocated>> {
        let ndim = self.array.ndim();
        let (axes, mut indexed_axes): (SmallVec<[i32; 8]>, SmallVec<[i32; 8]>) =
            (0..ndim as i32).map(|axis| (axis, axis)).unzip();
        let mut index_axes: SmallVec<[i32; 8]> = smallvec::smallvec![-1; ndim];
        let mut flags = [
            OpFlags::READWRITE
                | OpFlags::NO_BROADCAST
                | OpFlags::ALLOCATE
                | OpFlags::NO_SUBTYPE
                | OpFlags::UPDATEIFCOPY
                | OpFlags::ALIGNED,
            OpFlags::READONLY | OpFlags::COPY | OpFlags::ALIGNED,
        ];
        let indices;
        let index_operand = match self.indices {
            None => {
                // Working in place is fine: every element is read before it is
                // overwritten.
                for flags in &mut flags {
                    *flags |= OpFlags::OVERLAP_ASSUME_ELEMENTWISE;
                }
                None
            }
            Some(list) => {
                // The result has an entry per index, whereas the array has other
                // elements along that axis.
                indexed_axes[self.axis] = -1;
                index_axes[self.axis] = 0;
                indices = RawArray::contiguous(
                    list.as_ptr().cast_mut().cast(),
                    &[list.len() as isize],
                    DType::intp(),
                    false,
                );
                Some(IterOperand {
                    array: Some(indices),
                    flags: OpFlags::READONLY,
                    dtype: None,
                })
            }
        };
        let mut ops: SmallVec<[IterOperand; 3]> = SmallVec::new();
        ops.push(IterOperand {
            array: self.out.cloned(),
            flags: flags[0],
            dtype: Some(self.dtypes[0].clone()),
        });
        ops.push(IterOperand {
            array: Some(self.array.clone()),
            flags: flags[1],
            dtype: Some(self.dtypes[1].clone()),
        });
        ops.extend(index_operand);
        let op_axes = [
            Some(&axes[..]),
            Some(&indexed_axes[..]),
            Some(&index_axes[..]),
        ];
        let options = IterOptions {
            op_axes: Some(&op_axes[..ops.len()]),
            oa_ndim: Some(ndim),
            ..IterOptions::default()
        };
        let flags = IterFlags::ZEROSIZE_OK
            | IterFlags::REFS_OK
            | IterFlags::MULTI_INDEX
            | IterFlags::COPY_IF_OVERLAP;
        // SAFETY: the caller vouches for the arrays; the result is not dropped
        // before the iterator.
        let mut iter = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options)? };
        iter.remove_axis(self.axis)?;
        iter.remove_multi_index()?;
        let (Some(result), Some(array)) = (iter.operand(0).cloned(), iter.operand(1).cloned())
        else {
            return Err(Error::runtime("an accumulation has no result"));
        };
        let row = Row::new(self, &result, &array)?;
        let is_empty = array.shape[self.axis] == 0 || result.size() == 0 || iter.iter_size() == 0;
        let allocated = match self.out {
            None => iter.take_allocated(0),
            Some(_) => None,
        };
        let check = may_raise_fp_errors(row.inner.flags(), iter.transfer_flags());
        errstate::checked(self.operation().name(), check, || {
            if !is_empty {
                loop {
                    // SAFETY: the iterator points to the start of a row in both arrays,
                    // which are aligned and have the loop's dtypes.
                    unsafe { row.run(self, iter.data_ptrs()[0], iter.data_ptrs()[1])? };
                    if !iter.iternext()? {
                        break;
                    }
                }
                row.inner.finish()?;
                // Writing the result back comes first here, unlike in other places. If
                // that takes a cast, only the errors of the cast are reported, since
                // casts start by clearing the status flags.
                if self.casts_back(&iter) {
                    fpstatus::clear();
                }
            }
            iter.close()
        })?;
        Ok(allocated)
    }
}

/// How to compute one row along the axis.
struct Row<'a> {
    inner: Loop<'a>,
    /// Converts the first element of accumulations if it has references and another
    /// dtype than the result. That is the case for strings without a common
    /// `na_object`.
    convert: Option<Box<dyn Transfer>>,
    /// Number of elements of the array.
    len: isize,
    result_step: isize,
    input_step: isize,
}

impl<'a> Row<'a> {
    fn new(
        prepared: &PreparedAccumulate<'a>,
        result: &RawArray,
        array: &RawArray,
    ) -> Result<Row<'a>> {
        let axis = prepared.axis;
        let (result_step, input_step) = (result.strides[axis], array.strides[axis]);
        let step = match prepared.indices {
            None => result_step,
            // One element of the result gets several of the array.
            Some(_) => 0,
        };
        let steps = [Some(step), Some(input_step), Some(step)];
        let inner = Loop::new(prepared.ufunc, prepared.method, &prepared.dtypes, &steps)?;
        let [_, from, to] = &prepared.dtypes;
        let convert = if to.has_refs() && from != to {
            Some(transfer::find(&Request::new(from, to))?)
        } else {
            None
        };
        Ok(Row {
            inner,
            convert,
            len: array.shape[axis],
            result_step,
            input_step,
        })
    }

    /// # Safety
    /// The pointers must be at the start of rows of the arrays given to
    /// [`Row::new`], which must have elements, be aligned, and have the loop's
    /// dtypes. Their shapes must match.
    unsafe fn run(
        &self,
        prepared: &PreparedAccumulate<'_>,
        result: *mut u8,
        input: *mut u8,
    ) -> Result<()> {
        // SAFETY: `accumulate` and `reduce_segments` stay within the rows, whose
        // elements are as the caller guarantees.
        unsafe {
            match prepared.indices {
                None => self.accumulate(prepared, result, input),
                Some(indices) => self.reduce_segments(prepared, indices, result, input),
            }
        }
    }

    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn accumulate(
        &self,
        prepared: &PreparedAccumulate<'_>,
        result: *mut u8,
        input: *mut u8,
    ) -> Result<()> {
        let dtypes = &prepared.dtypes;
        // SAFETY: the first elements exist. They may be the same, unless they have
        // different dtypes.
        unsafe {
            match &self.convert {
                Some(convert) => convert.run(input, 0, result, 0, 1)?,
                None => copy_element(&dtypes[0], input, result),
            }
        }
        let count = self.len - 1;
        if count == 0 {
            return Ok(());
        }
        // Every result is an input for the next one.
        let args = [
            result,
            input.wrapping_offset(self.input_step),
            result.wrapping_offset(self.result_step),
        ];
        let steps = [self.result_step, self.input_step, self.result_step];
        // SAFETY: this many elements are left.
        unsafe { self.inner.call_part(dtypes, &args, &[count], &steps) }
    }

    /// Reduces the elements from each index to the next one, or only takes the
    /// element at the index if the next one is not larger.
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn reduce_segments(
        &self,
        prepared: &PreparedAccumulate<'_>,
        indices: &[isize],
        result: *mut u8,
        input: *mut u8,
    ) -> Result<()> {
        let dtypes = &prepared.dtypes;
        let mut outcome = Ok(());
        for (i, &start) in indices.iter().enumerate() {
            let end = indices.get(i + 1).copied().unwrap_or(self.len);
            let result = result.wrapping_offset(i as isize * self.result_step);
            let input = input.wrapping_offset(start * self.input_step);
            // SAFETY: indices are within the array. The elements may be the same.
            unsafe { copy_element(&dtypes[0], input, result) };
            let count = end - start - 1;
            if count > 0 {
                let args = [result, input.wrapping_offset(self.input_step), result];
                let steps = [0, self.input_step, 0];
                // SAFETY: this many elements are left before the next index.
                let computed = unsafe { self.inner.call_part(dtypes, &args, &[count], &steps) };
                if computed.is_err() {
                    outcome = computed;
                    // With an iterator, NumPy only looks at the end of the row whether
                    // there was an error, and then the last one is left.
                    if !prepared.needs_iterator() {
                        break;
                    }
                }
            }
        }
        outcome
    }
}
