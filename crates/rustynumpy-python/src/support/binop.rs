//! Which operand handles an operator (`binop_override.h`).

use super::attr::{special, special_on_instance};
use crate::array::ARRAY_TYPE;
use crate::prelude::*;
use crate::scalar;

/// `__array_priority__` of objects that do not define it, next to arrays.
pub const PRIORITY: f64 = 0.0;
/// The priority of array scalars.
pub const SCALAR_PRIORITY: f64 = -1_000_000.0;

fn is_array_exact(obj: &Obj<'_>) -> bool {
    super::check_exact(obj, &ARRAY_TYPE)
}

fn is_scalar_exact(obj: &Obj<'_>) -> bool {
    scalar::builtin_typenum(obj.get_type_ptr()).is_some()
}

/// The `__array_priority__` of an object (`PyArray_GetPriority`).
pub fn priority(obj: &Obj<'_>, default: f64) -> f64 {
    if is_array_exact(obj) {
        return PRIORITY;
    }
    if is_scalar_exact(obj) {
        return SCALAR_PRIORITY;
    }
    match special_on_instance(obj, intern!(obj.py(), "__array_priority__")) {
        Ok(Some(value)) => value.extract().unwrap_or(default),
        _ => default,
    }
}

/// The class of a new array for the elements of several others: that of the one with the highest
/// priority, or `None` for `ndarray` (`PyArray_GetSubType`).
pub fn class_among<'a, 'py: 'a>(
    arrays: impl IntoIterator<Item = &'a Arr<'py>>,
) -> Option<Bound<'py, PyType>> {
    let (mut class, mut highest) = (None, PRIORITY);
    for array in arrays {
        if !array.is_base_class() {
            let priority = priority(array.as_any(), 0.0);
            if priority > highest {
                (class, highest) = (Some(array.get_type()), priority);
            }
        }
    }
    class
}

/// Whether the operator method of `slf` should return `NotImplemented` so that
/// `other` gets its turn (`binop_should_defer`).
pub fn should_defer(slf: &Obj<'_>, other: &Obj<'_>, inplace: bool) -> bool {
    let (ty, other_ty) = (slf.get_type_ptr(), other.get_type_ptr());
    if ty == other_ty || is_array_exact(other) || is_scalar_exact(other) {
        return false;
    }
    // Classes with `__array_ufunc__` handle the ufunc call themselves; `None`
    // opts out of everything.
    if let Ok(Some(attr)) = special(other, intern!(slf.py(), "__array_ufunc__")) {
        return !inplace && attr.is_none();
    }
    // SAFETY: valid type objects.
    if unsafe { ffi::PyType_IsSubtype(other_ty, ty) } != 0 {
        // Python has already given the subclass its chance.
        return false;
    }
    priority(slf, SCALAR_PRIORITY) < priority(other, SCALAR_PRIORITY)
}

/// Whether the operator of the type `own` should be left to the second operand
/// (`BINOP_GIVE_UP_IF_NEEDED`). `function` finds the address of the function that
/// a type uses for the operator.
#[inline]
pub fn gives_up(
    a: &Obj<'_>,
    b: &Obj<'_>,
    own: *mut ffi::PyTypeObject,
    inplace: bool,
    function: impl Fn(&ffi::PyNumberMethods) -> usize,
) -> bool {
    // SAFETY: valid type objects, and `own` does have operators.
    let (theirs, ours) = unsafe {
        (
            (*b.get_type_ptr()).tp_as_number.as_ref(),
            &*(*own).tp_as_number,
        )
    };
    // Without a method of its own, `b` cannot do any better.
    theirs.is_some_and(|theirs| function(theirs) != function(ours)) && should_defer(a, b, inplace)
}
