//! Operations on single elements that sorting, searching and `nonzero` need: the
//! successor of NumPy's `PyArray_ArrFuncs`.

use std::cmp::Ordering;

use crate::dtype::DType;
use crate::error::Result;

/// Order of two elements of `dtype`: NaN and NaT come last.
///
/// # Safety
/// Both pointers must hold initialised elements of `dtype`.
pub type CompareFn = unsafe fn(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering>;
/// Truth value of an element.
///
/// # Safety
/// The pointer must hold an initialised element of `dtype`.
pub type NonzeroFn = unsafe fn(dtype: &DType, a: *const u8) -> Result<bool>;
/// Position of the first extremum of `n` elements, or of the first NaN or NaT.
///
/// # Safety
/// `n > 0`, and there must be `n` initialised elements at distance `stride`.
pub type ArgFn = unsafe fn(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize>;

/// The operations of one dtype. An operation that a dtype does not have is
/// `None`; callers raise NumPy's error for it.
#[derive(Clone, Copy, Default)]
pub struct DTypeOps {
    pub compare: Option<CompareFn>,
    pub nonzero: Option<NonzeroFn>,
    pub argmax: Option<ArgFn>,
    pub argmin: Option<ArgFn>,
}

/// The operations for elements of `dtype`. They work for any byte order.
pub fn dtype_ops(dtype: &DType) -> DTypeOps {
    let _ = dtype;
    DTypeOps::default()
}
