//! Getting from a method to the inner loop (`get_strided_loop` in `array_method.c`,
//! `PyUFunc_DefaultLegacyInnerLoopSelector` in `ufunc_type_resolution.c`).

use super::{ArrayMethod, BoundLoop, LoopFlags, LoopFn, LoopRequest, Ufunc};
use crate::dtype::{DType, DTypeClass};
use crate::error::{Error, LoopOperand, Result, UFuncError};
use smallvec::SmallVec;

/// An inner loop for certain dtypes, ready to run.
pub struct Loop<'a> {
    /// Usually the method that dispatching has found.
    method: &'a ArrayMethod,
    bound: BoundLoop,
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
        Ok(Loop { method, bound })
    }

    /// Uses a function instead of the method's own loop.
    pub(super) fn with_func(method: &'a ArrayMethod, func: LoopFn) -> Loop<'a> {
        let bound = BoundLoop {
            func,
            data: None,
            flags: method.flags,
        };
        Loop { method, bound }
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
}

/// The method whose loop computes with these dtypes. This is another one than the
/// given method if a type resolver chose the dtypes and the user had fixed some of
/// them, which the resolver was not told. There may be none.
fn method_for<'a>(
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    dtypes: &[DType],
) -> Result<&'a ArrayMethod> {
    let classes = || dtypes.iter().map(|dtype| DTypeClass::Num(dtype.num()));
    if !method.by_type_resolver || classes().eq(method.classes.iter().copied()) {
        return Ok(method);
    }
    let classes: SmallVec<[DTypeClass; 4]> = classes().collect();
    match ufunc.method_for(&classes) {
        Some(method) => Ok(method),
        None => Err(Error::ufunc(UFuncError::NoLoop {
            ufunc: ufunc.name.to_string(),
            nin: ufunc.nin,
            operands: dtypes.iter().cloned().map(LoopOperand::DType).collect(),
        })),
    }
}
