//! Objects (`OBJECT_compare`, `OBJECT_nonzero`, `OBJECT_argmax` of
//! `arraytypes.c.src`, `OBJECT_equal` of `umath/loops.c.src`).
//!
//! Every call into the runtime can run code that changes the array, so operands
//! are references of our own.

use std::cmp::Ordering;

use crate::dtype::DType;
use crate::error::Result;
use crate::object::{CmpOp, ObjectRef, runtime};

/// Truth of `a <op> b`.
fn holds(op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<bool> {
    let rt = runtime();
    rt.is_true(&rt.compare(op, a, b)?)
}

/// Is this memory that never got an object, as opposed to `None`?
fn is_unset(a: &ObjectRef) -> bool {
    a.as_raw().is_null() && !runtime().null_is_none()
}

/// Asks `a < b`, then `a > b`; if both are false, the objects count as equal.
pub(super) unsafe fn compare(_: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    let (a, b) = unsafe { (ObjectRef::load(a), ObjectRef::load(b)) };
    // NumPy gives this answer whichever of the two is unset.
    if is_unset(&a) || is_unset(&b) {
        return Ok(Ordering::Greater);
    }
    Ok(if holds(CmpOp::Lt, &a, &b)? {
        Ordering::Less
    } else if holds(CmpOp::Gt, &a, &b)? {
        Ordering::Greater
    } else {
        Ordering::Equal
    })
}

/// `==` without the shortcut for identical objects, so that NaN differs from
/// itself.
pub(super) unsafe fn equal(a: *const u8, b: *const u8) -> Result<bool> {
    let (a, b) = unsafe { (ObjectRef::load(a), ObjectRef::load(b)) };
    holds(CmpOp::Eq, &a, &b)
}

pub(super) unsafe fn nonzero(_: &DType, p: *const u8) -> Result<bool> {
    let a = unsafe { ObjectRef::load(p) };
    if a.as_raw().is_null() { Ok(false) } else { runtime().is_true(&a) }
}

/// Asks `element > best` (`<` for the minimum). Unset memory is skipped.
pub(super) unsafe fn arg<const MIN: bool>(
    _: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    let op = if MIN { CmpOp::Lt } else { CmpOp::Gt };
    let mut best: Option<(usize, ObjectRef)> = None;
    for i in 0..n {
        let x = unsafe { ObjectRef::load(p.wrapping_offset(i as isize * stride)) };
        if is_unset(&x) {
            continue;
        }
        let better = match &best {
            None => true,
            Some((_, b)) => holds(op, &x, b)?,
        };
        if better {
            best = Some((i, x));
        }
    }
    Ok(best.map_or(0, |(i, _)| i))
}
