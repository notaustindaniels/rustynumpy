//! `ufunc.at`: changing the elements an index selects in place, one after the
//! other (`ufunc_at` in `ufunc_object.c`).

use super::bind::is_stored_by_python;
use super::dispatch::{self, Classes};
use super::operands::{self, LoopDtypes, Operand, Operands, Selection};
use super::{ArrayMethod, BoundLoop, Loop, LoopFlags, Ufunc};
use crate::alloc::Allocated;
use crate::dtype::{DType, can_cast_types, requested_class};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::Casting;
use crate::index::{Index, MapIter, Run};
use crate::nditer::{input_cast_error, output_cast_error};
use crate::raw::RawArray;
use crate::transfer::{self, Request, Transfer};
use smallvec::{SmallVec, smallvec};

/// Fails if a ufunc has no `at`. NumPy checks it before it looks at any argument.
pub fn check(ufunc: &Ufunc) -> Result<()> {
    if let Some(signature) = &ufunc.signature {
        return Err(Error::type_(format!(
            "{0}.at does not support ufunc with non-trivial signature: {0} has signature {1}.",
            ufunc.name, signature.text
        )));
    }
    if ufunc.nin > 2 {
        return Err(Error::value(
            "Only unary and binary ufuncs supported at this time",
        ));
    }
    if ufunc.nout != 1 {
        return Err(Error::value(
            "Only single output ufuncs supported at this time",
        ));
    }
    Ok(())
}

/// A call of `ufunc.at` for which the loop and the dtypes are settled.
pub struct PreparedAt<'a> {
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: LoopDtypes<'a>,
    array: &'a RawArray,
    other: Option<&'a RawArray>,
}

// SAFETY: whoever sends it to another thread for `run` has to make sure that the
// arrays can be used there, which is part of the contract of `run`.
unsafe impl Send for PreparedAt<'_> {}

/// Finds the loop and the dtypes for `ufunc.at(array, index, other)`. The index
/// comes later, because NumPy does not look at it until this has worked.
pub fn prepare_at<'a>(
    ufunc: &'a Ufunc,
    array: &'a RawArray,
    other: Option<&'a RawArray>,
) -> Result<PreparedAt<'a>> {
    check(ufunc)?;
    if ufunc.nin == 2 && other.is_none() {
        return Err(Error::value("second operand needed for ufunc"));
    }
    if ufunc.nin == 1 && other.is_some() {
        return Err(Error::value("second operand provided when ufunc is unary"));
    }
    let mut operands: Operands<'a> = smallvec![Operand::Array(array)];
    operands.extend(other.map(Operand::Array));
    operands.push(Operand::Array(array));
    if operands.len() != ufunc.nargs() {
        return Err(Error::value(format!(
            "ufunc '{}' has no operands",
            ufunc.name
        )));
    }
    let method = {
        let types: SmallVec<[_; 4]> = operands.iter().map(Operand::op_type).collect();
        let mut signature: Classes = smallvec![None; operands.len()];
        dispatch::find_method(ufunc, &types, &mut signature, false)?
    };
    let Selection { method, dtypes, .. } =
        operands::resolve(ufunc, method, &mut operands, &[], Casting::Unsafe)?;
    Ok(PreparedAt {
        ufunc,
        method,
        dtypes,
        array,
        other,
    })
}

impl PreparedAt<'_> {
    /// Whether [`run`](Self::run) needs the host.
    pub fn needs_host(&self) -> bool {
        self.method.flags.contains(LoopFlags::NEEDS_HOST)
            || self.dtypes.iter().any(DType::needs_api)
            || self.array.dtype.needs_api()
            || self.other.is_some_and(|other| other.dtype.needs_api())
    }

    /// Whether [`run`](Self::run) modifies a copy of the array first.
    pub fn needs_copy(&self, index: &Index) -> bool {
        index.overlaps(self.array, self.other)
    }

    /// Changes the array.
    ///
    /// # Safety
    /// The array must be readable and writable, the other operand and the arrays
    /// in the index readable, also from the current thread. Nobody else may access
    /// the array, or write to the others, until this returns. The host must be
    /// available if [`needs_host`](Self::needs_host) says so.
    pub unsafe fn run(self, index: Index) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let iter = unsafe { MapIter::new(self.array, index, self.other)? };
        let other = self.other.map(|other| iter.broadcast(other)).transpose()?;
        let array = iter.array();

        let steps: SmallVec<[Option<isize>; 4]> = self
            .dtypes
            .iter()
            .map(|dtype| Some(dtype.itemsize() as isize))
            .collect();
        let inner = Loop::new(self.ufunc, self.method, &self.dtypes, &steps)?;

        let [first, .., result] = &self.dtypes[..] else {
            return Err(Error::runtime("ufunc.at needs a loop with two operands"));
        };
        let is_direct = array.dtype.ptr_eq(first)
            && array.dtype.ptr_eq(result)
            && array.is_aligned()
            && other
                .as_ref()
                .is_none_or(|other| other.dtype.ptr_eq(&self.dtypes[1]) && other.is_aligned());
        let is_row = array.ndim() == 1
            && iter.is_single_index()
            && self.other.is_none_or(|other| other.ndim() <= 1);
        // SAFETY: the iterator hands out valid elements; what the loop works with is
        // aligned and has its dtypes, either from the start or because of the casts.
        unsafe {
            if !is_direct {
                self.run_cast(&iter, other.as_ref(), &inner)?;
            } else if let Some(indexed) = inner.method().indexed
                && is_row
            {
                // Indexed loops get the method context, but never the
                // auxiliary data of the ordinary strided loop.
                let indexed = BoundLoop {
                    func: indexed,
                    data: None,
                    flags: inner.flags(),
                };
                let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
                errstate::checked(&self.ufunc.name, check, || {
                    iter.for_each_indexed_run(other.as_ref(), |run| {
                        let args = [run.base, run.index.cast_mut().cast(), run.other];
                        let dims = [run.count as isize, run.len];
                        let steps = [run.stride, run.index_stride, run.other_stride];
                        indexed.call(inner.method(), &self.dtypes, &args, &dims, &steps)
                    })
                })?;
            } else {
                // NumPy calls the loop for every element. Most loops do not notice. But
                // the division of timedeltas by integers reports zeros only if its
                // divisor has a step of zero, products of complex numbers are rounded
                // differently then, powers of integers end the loop if the exponent is
                // negative, and messages about objects tell their position.
                let one_by_one = inner.flags().contains(LoopFlags::NEEDS_HOST)
                    || self.ufunc.name == "power"
                    || self.dtypes.iter().any(|dtype| {
                        let num = dtype.num();
                        num.is_datetime() || num.is_complex()
                    });
                let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
                errstate::checked("at", check, || {
                    iter.for_each_run(other.as_ref(), |run| {
                        // Elements that overlap must see each other's changes.
                        let overlap = run.item_stride.unsigned_abs() < array.itemsize();
                        if overlap || one_by_one {
                            each_element(run, |run| self.call(&inner, run))
                        } else {
                            self.call(&inner, run)
                        }
                    })?;
                    inner.finish()
                })?;
            }
            iter.finish()
        }
    }

    /// Calls the loop for elements that need no cast.
    ///
    /// # Safety
    /// See [`Loop::call_part`].
    #[inline]
    unsafe fn call(&self, inner: &Loop<'_>, run: Run) -> Result<()> {
        let count = [run.count as isize];
        let (item, step) = (run.item, run.item_stride);
        // SAFETY: guaranteed by the caller.
        unsafe {
            if self.other.is_some() {
                let args = [item, run.other, item];
                let steps = [step, run.other_stride, step];
                inner.call_part(&self.dtypes, &args, &count, &steps)
            } else {
                inner.call_part(&self.dtypes, &[item; 2], &count, &[step; 2])
            }
        }
    }

    /// Casts elements to the loop's dtypes and back (`ufunc_at__slow_iter`). Working
    /// on one at a time also makes the status flags come out like NumPy's: some loops
    /// clear those of the casts before them.
    ///
    /// NumPy goes on after a result that cannot be cast, and the last exception is left at
    /// the end. But loops for objects look for any exception when they are done, which ends
    /// the iteration after the next call.
    ///
    /// # Safety
    /// See [`run`](Self::run).
    unsafe fn run_cast(
        &self,
        iter: &MapIter,
        other: Option<&RawArray>,
        inner: &Loop<'_>,
    ) -> Result<()> {
        let array = iter.array();
        let dtypes = &self.dtypes[..];
        // Some dtypes do not have all casts. NumPy's iterator notices.
        for (i, input) in [Some(array), other].into_iter().flatten().enumerate() {
            if !can_cast_types(&input.dtype, &dtypes[i], Casting::Unsafe) {
                return Err(input_cast_error(&input.dtype, &dtypes[i], i, "'unsafe'"));
            }
        }
        let mut item = Buffered::input(array, &dtypes[0])?;
        let mut value = match other {
            Some(other) => Some(Buffered::input(other, &dtypes[1])?),
            None => None,
        };
        let last = dtypes.len() - 1;
        if !can_cast_types(&dtypes[last], &array.dtype, Casting::Unsafe) {
            return Err(output_cast_error(
                &dtypes[last],
                &array.dtype,
                last,
                "'unsafe'",
            ));
        }
        let mut result = Buffered::output(array, &dtypes[last])?;
        let casts = [Some(&item), value.as_ref(), Some(&result)];
        let flags = casts
            .into_iter()
            .flatten()
            .fold(inner.flags(), |flags, operand| flags & operand.flags());
        let check = !flags.contains(LoopFlags::NO_FP_ERRORS);
        let notices_errors = inner.flags().contains(LoopFlags::NEEDS_HOST)
            && dtypes.iter().all(|dtype| dtype.num().is_legacy());
        let by_python = is_stored_by_python(&dtypes[last], &array.dtype);
        errstate::checked("at", check, || {
            iter.for_each_run(other, |run| {
                each_element(run, |run| {
                    // SAFETY: the elements are valid, and buffers have room for one.
                    unsafe {
                        let first = item.load(run.item)?;
                        let target = result.place(run.item);
                        if let Some(value) = &mut value {
                            let args = [first, value.load(run.other)?, target];
                            inner.call_part(dtypes, &args, &[1], &[0; 3])?;
                        } else {
                            inner.call_part(dtypes, &[first, target], &[1], &[0; 2])?;
                        }
                        if notices_errors {
                            inner.finish()?;
                        }
                        if !(by_python && inner.has_error()) {
                            inner.defer(result.store(run.item));
                        }
                    }
                    Ok(())
                })
            })?;
            inner.finish()
        })
    }
}

/// Calls a function for every element of a run separately.
#[inline]
fn each_element(run: Run, mut f: impl FnMut(Run) -> Result<()>) -> Result<()> {
    let mut element = Run {
        count: 1,
        item_stride: 0,
        other_stride: 0,
        ..run
    };
    for _ in 0..run.count {
        f(element)?;
        element.item = element.item.wrapping_offset(run.item_stride);
        element.other = element.other.wrapping_offset(run.other_stride);
    }
    Ok(())
}

/// The dtype that the loop gets to see. The iterator of NumPy takes generic units for a
/// request to keep the dtype of the array, so that loops misread times whose bytes are
/// swapped.
fn buffer_dtype<'a>(array: &'a RawArray, dtype: &'a DType) -> &'a DType {
    match requested_class(dtype) {
        Some(class) if class == array.dtype.num() => &array.dtype,
        _ => dtype,
    }
}

/// How an element gets to the loop: directly, or through a buffer.
struct Buffered(Option<(Box<dyn Transfer>, Allocated)>);

impl Buffered {
    fn input(array: &RawArray, dtype: &DType) -> Result<Buffered> {
        let dtype = buffer_dtype(array, dtype);
        Buffered::new(array, dtype, &array.dtype, dtype)
    }

    fn output(array: &RawArray, dtype: &DType) -> Result<Buffered> {
        let dtype = buffer_dtype(array, dtype);
        Buffered::new(array, dtype, dtype, &array.dtype)
    }

    fn new(array: &RawArray, dtype: &DType, src: &DType, dst: &DType) -> Result<Buffered> {
        if array.is_aligned() && array.dtype.equiv(dtype) {
            return Ok(Buffered(None));
        }
        let transfer = transfer::find(&Request {
            aligned: array.is_copy_aligned(),
            ..Request::new(src, dst)
        })?;
        let buffer = Allocated::with_strides(&[], &[], dtype.clone(), true)?;
        Ok(Buffered(Some((transfer, buffer))))
    }

    fn flags(&self) -> LoopFlags {
        let direct = LoopFlags::NO_FP_ERRORS;
        self.0
            .as_ref()
            .map_or(direct, |(transfer, _)| transfer.flags())
    }

    /// Where the loop finds or puts the element.
    fn place(&self, data: *mut u8) -> *mut u8 {
        self.0
            .as_ref()
            .map_or(data, |(_, buffer)| buffer.raw().data)
    }

    /// Casts an element for the loop.
    ///
    /// # Safety
    /// It must be valid for the array this was made for.
    unsafe fn load(&mut self, data: *mut u8) -> Result<*mut u8> {
        let place = self.place(data);
        if let Some((transfer, _)) = &self.0 {
            // SAFETY: guaranteed by the caller; the buffer has room for it.
            unsafe { transfer.run(data, 0, place, 0, 1)? };
        }
        Ok(place)
    }

    /// Casts what the loop has written.
    ///
    /// # Safety
    /// As for [`load`](Self::load).
    unsafe fn store(&mut self, data: *mut u8) -> Result<()> {
        if let Some((transfer, buffer)) = &self.0 {
            // SAFETY: as above.
            unsafe { transfer.run(buffer.raw().data, 0, data, 0, 1)? };
        }
        Ok(())
    }
}
