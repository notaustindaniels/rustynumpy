//! Getting from a method to the inner loop (`get_strided_loop` in `array_method.c`,
//! `PyUFunc_DefaultLegacyInnerLoopSelector` in `ufunc_type_resolution.c`).

use super::{ArrayMethod, BoundLoop, LoopFlags, LoopFn, LoopRequest, Ufunc};
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, LoopOperand, Result, UFuncError};
use smallvec::SmallVec;
use std::cell::RefCell;

/// An inner loop for certain dtypes, ready to run.
pub struct Loop<'a> {
    /// Usually the method that dispatching has found.
    method: &'a ArrayMethod,
    bound: BoundLoop,
    /// The last error that has not ended the iteration.
    deferred: RefCell<Option<Error>>,
}

impl<'a> Loop<'a> {
    /// Chooses the loop for aligned data. `steps` has the distances of elements that
    /// are the same for every call.
    pub fn new(
        ufunc: &'a Ufunc,
        method: &'a ArrayMethod,
        dtypes: &[DType],
        steps: &[Option<isize>],
    ) -> Result<Loop<'a>> {
        let method = method_for(ufunc, method, dtypes)?;
        let request = LoopRequest {
            dtypes,
            aligned: true,
            steps,
        };
        let mut bound = (method.bind)(method, &request)?;
        if let Some((func, data)) = ufunc.replaced.get(method) {
            bound.func = func;
            bound.data = data;
            // Nothing is known about the new loop.
            bound.flags = bound.flags.without(LoopFlags::NO_FP_ERRORS);
        }
        Ok(Loop {
            method,
            bound,
            deferred: RefCell::new(None),
        })
    }

    /// Uses a function instead of the method's own loop.
    pub(super) fn with_func(method: &'a ArrayMethod, func: LoopFn) -> Loop<'a> {
        let bound = BoundLoop {
            func,
            data: None,
            flags: method.flags,
        };
        Loop {
            method,
            bound,
            deferred: RefCell::new(None),
        }
    }

    pub fn method(&self) -> &'a ArrayMethod {
        self.method
    }

    pub fn flags(&self) -> LoopFlags {
        self.bound.flags
    }

    /// Runs the loop once.
    ///
    /// # Safety
    /// See [`Kernel`](super::Kernel); `dtypes` must be the ones that were given to
    /// [`Loop::new`].
    #[inline]
    pub unsafe fn call(
        &self,
        dtypes: &[DType],
        args: &[*mut u8],
        dims: &[isize],
        steps: &[isize],
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.bound.call(self.method, dtypes, args, dims, steps) }
    }

    /// Runs the loop for a part of the elements. The iteration goes on after errors that
    /// the loop [defers](LoopFlags::DEFERS_ERRORS), and [`finish`](Self::finish) returns
    /// them when it is over.
    ///
    /// # Safety
    /// See [`call`](Self::call).
    #[inline]
    pub(super) unsafe fn call_part(
        &self,
        dtypes: &[DType],
        args: &[*mut u8],
        dims: &[isize],
        steps: &[isize],
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let result = unsafe { self.call(dtypes, args, dims, steps) };
        if self.flags().contains(LoopFlags::DEFERS_ERRORS) {
            self.defer(result);
            return Ok(());
        }
        result
    }

    /// Keeps an error, in place of an earlier one, for [`finish`](Self::finish).
    #[inline]
    pub(super) fn defer(&self, result: Result<()>) {
        if let Err(error) = result {
            self.deferred.replace(Some(error));
        }
    }

    /// Whether [`finish`](Self::finish) will return an error.
    pub(super) fn has_error(&self) -> bool {
        self.deferred.borrow().is_some()
    }

    /// Ends an iteration that uses [`call_part`](Self::call_part).
    #[inline]
    pub(super) fn finish(&self) -> Result<()> {
        self.deferred.take().map_or(Ok(()), Err)
    }
}

/// Whether NumPy lets Python convert results between numbers and text. That does not work
/// while there is an exception, so errors that a loop [defers](LoopFlags::DEFERS_ERRORS)
/// take effect before the results are stored.
pub(super) fn is_stored_by_python(from: &DType, to: &DType) -> bool {
    let is_text = |dtype: &DType| matches!(dtype.num(), TypeNum::String | TypeNum::Unicode);
    let is_number = |dtype: &DType| dtype.num().is_number() || dtype.num() == TypeNum::Bool;
    is_text(from) && is_number(to) || is_number(from) && is_text(to)
}

/// The method whose loop computes with these dtypes. This is another one than the
/// given method if a type resolver chose the dtypes and the user had fixed some of
/// them, which the resolver was not told. Only the loops that resolvers know about are
/// found again (`PyUFunc_DefaultLegacyInnerLoopSelector`): not those for strings.
fn method_for<'a>(
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: &[DType],
) -> Result<&'a ArrayMethod> {
    let classes = || dtypes.iter().map(|dtype| DTypeClass::Num(dtype.num()));
    if !method.by_type_resolver || classes().eq(method.classes.iter().copied()) {
        return Ok(method);
    }
    let nums: SmallVec<[TypeNum; 4]> = dtypes.iter().map(DType::num).collect();
    let is_known = ufunc.types.iter().any(|types| types[..] == nums[..])
        || nums.iter().any(|&num| {
            let loops = ufunc.user_loops.of(num);
            loops.iter().any(|user| user.types == nums)
        });
    let classes: SmallVec<[DTypeClass; 4]> = classes().collect();
    match ufunc.method_for(&classes).filter(|_| is_known) {
        Some(method) => Ok(method),
        None => Err(Error::ufunc(UFuncError::NoLoop {
            ufunc: ufunc.name.to_string(),
            nin: ufunc.nin,
            operands: dtypes.iter().cloned().map(LoopOperand::DType).collect(),
        })),
    }
}
