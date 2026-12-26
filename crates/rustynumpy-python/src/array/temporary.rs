//! Reuse of temporary operands (`temp_elide.c`).
//!
//! In `a + b + c` nobody can see the sum of `a` and `b`, so the second addition may store its
//! result there. For large arrays this saves more time than the addition takes, because no memory
//! has to be fetched from the system.
//!
//! The result then has the byte order and the memory order of the operand, which are not always
//! those of a new array. This is why the conditions are NumPy's. The only exceptions are arrays
//! that can still be seen although there is just one reference to them, which NumPy overwrites:
//! those with weak references, and those in a container, like the tuple in `operator.add(*pair)`
//! or an array of objects.

use super::ctors::ensure_array;
use super::number::Op;
use super::wrap::is_any_scalar;
use crate::casting::can_cast_array_to;
use crate::prelude::*;
#[cfg(not(Py_3_14))]
use pyo3::{exceptions::PyRuntimeError, pybacked::PyBackedStr};

/// Memory for smaller arrays is cheap (`NPY_MIN_ELIDE_BYTES`).
const MIN_BYTES: usize = 256 * 1024;

/// Whether the result of an operator with one operand may replace it (`can_elide_temp_unary`).
pub fn is_replaceable(op: Op, operand: &Obj<'_>) -> bool {
    // The absolute values of complex numbers are real.
    large_array(operand)
        .is_some_and(|array| !matches!(op, Op::absolute) || !array.dtype().num().is_complex())
        && is_temporary(operand)
}

/// The operand that the result of an operator may replace, followed by the other one
/// (`try_binary_elide`).
pub fn find_replaceable<'a, 'py>(
    op: Op,
    a: &'a Obj<'py>,
    b: &'a Obj<'py>,
) -> Option<(&'a Obj<'py>, &'a Obj<'py>)> {
    let is_replaceable = |operand: &Obj<'py>, other: &Obj<'py>| {
        large_array(operand).is_some_and(|array| determines_result(array, op, other))
            && is_temporary(operand)
    };
    if is_replaceable(a, b) {
        Some((a, b))
    } else if op.is_commutative() && is_replaceable(b, a) {
        Some((b, a))
    } else {
        None
    }
}

/// An operand that is a large array of numbers with its own memory, if there is only one reference
/// to it.
fn large_array<'a, 'py>(operand: &'a Obj<'py>) -> Option<&'a Arr<'py>> {
    // SAFETY: a live object.
    if unsafe { ffi::Py_REFCNT(operand.as_ptr()) } != 1 {
        return None;
    }
    let array = operand.cast::<PyArray>().ok()?;
    let flags = array.flags();
    let owns_memory = flags.contains(ArrayFlags::OWNDATA | ArrayFlags::WRITEABLE)
        && !flags.contains(ArrayFlags::WRITEBACKIFCOPY);
    // SAFETY: a valid array object.
    let has_weak_references = !unsafe { (*array.as_array_ptr()).weakreflist }.is_null();
    let is_suitable = array.size() * array.itemsize() >= MIN_BYTES
        && array.is_base_class()
        && array.dtype().num().is_numeric()
        && owns_memory
        && !has_weak_references;
    is_suitable.then_some(array)
}

/// Whether an operator returns the shape and, apart from the byte order, the dtype of `array`
/// (`can_elide_temp`).
fn determines_result(array: &Arr<'_>, op: Op, other: &Obj<'_>) -> bool {
    if matches!(op, Op::divide) && !array.dtype().num().is_inexact() {
        return false;
    }
    let is_plain = match other.cast::<PyArray>() {
        Ok(other) => other.is_base_class() || other.ndim() == 0,
        Err(_) => is_any_scalar(other),
    };
    is_plain
        && ensure_array(other).is_ok_and(|other| {
            (other.ndim() == 0 || other.dims() == array.dims())
                && can_cast_array_to(&other, array.dtype(), Casting::Safe)
        })
}

/// Whether the one reference to an object is that of the interpreter, which calls an operator and
/// drops its operands afterwards.
fn is_temporary(operand: &Obj<'_>) -> bool {
    is_on_stack(operand) && callers::is_interpreter()
}

/// Whether the interpreter has put the one reference to an object on its stack
/// (`check_unique_temporary`).
#[cfg(Py_3_14)]
fn is_on_stack(operand: &Obj<'_>) -> bool {
    // SAFETY: a live object.
    unsafe { ffi::PyUnstable_Object_IsUniqueReferencedTemporary(operand.as_ptr()) != 0 }
}

/// Whether the interpreter has put the one reference to an object on its stack. Older versions of
/// Python only tell which instruction they execute. The operands of an operator are on the stack,
/// but not every argument of a function that calls one.
#[cfg(not(Py_3_14))]
fn is_on_stack(operand: &Obj<'_>) -> bool {
    current_instruction(operand.py()).is_ok_and(|name| {
        matches!(
            &*name,
            "BINARY_OP" | "UNARY_NEGATIVE" | "UNARY_INVERT" | "CALL_INTRINSIC_1"
        )
    })
}

#[cfg(not(Py_3_14))]
fn current_instruction(py: Python<'_>) -> PyResult<PyBackedStr> {
    // SAFETY: the frame of the running function, which exists for as long as it is running.
    let (code, position) = unsafe {
        let frame = ffi::PyEval_GetFrame();
        if frame.is_null() {
            return Err(PyRuntimeError::new_err("no Python function is running"));
        }
        let code = ffi::PyFrame_GetCode(frame).cast::<ffi::PyObject>();
        (
            Bound::from_owned_ptr(py, code),
            ffi::PyFrame_GetLasti(frame),
        )
    };
    let instructions = code.getattr(intern!(py, "co_code"))?;
    let opcode = instructions.get_item(position)?;
    imported_from!(py, "opcode", "opname")?
        .get_item(opcode)?
        .extract()
}

/// Finds out who has called an operator.
#[cfg(any(all(target_os = "linux", target_env = "gnu"), target_vendor = "apple"))]
mod callers {
    use pyo3::ffi::PyNumber_Add;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::{CStr, c_int, c_void};
    use std::mem::MaybeUninit;
    use std::ptr::null_mut;

    /// NumPy looks at ten functions. More of them can be in between without inlining.
    const MAX_CALLERS: usize = 32;

    /// What a function belongs to.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Caller {
        ThisLibrary,
        Python,
        /// The function of Python that executes instructions.
        Interpreter,
        Other,
    }

    thread_local! {
        /// The caller for every address so far. There are only a few, and searching the symbols of
        /// a library takes as long as adding two arrays.
        static CALLERS: RefCell<HashMap<usize, Caller>> = RefCell::default();
    }

    /// Whether the interpreter itself has called the operator (`check_callers`), and not a function
    /// of another library, which might go on using its operands. Neither may it be this library
    /// that calls an operator of Python, as it does for the elements of an array of objects.
    pub fn is_interpreter() -> bool {
        let mut addresses = [null_mut(); MAX_CALLERS];
        // SAFETY: there is room for this number of addresses.
        let count = unsafe { libc::backtrace(addresses.as_mut_ptr(), MAX_CALLERS as c_int) };
        let mut callers = addresses[..count as usize]
            .iter()
            .map(|&address| caller(address))
            .skip_while(|&caller| caller == Caller::ThisLibrary);
        callers.find(|&caller| caller != Caller::Python) == Some(Caller::Interpreter)
    }

    fn caller(address: *const c_void) -> Caller {
        CALLERS.with_borrow_mut(|callers| {
            *callers
                .entry(address as usize)
                .or_insert_with(|| find_caller(address))
        })
    }

    fn find_caller(address: *const c_void) -> Caller {
        let library = |address| symbol(address).map(|symbol| symbol.dli_fbase);
        let Some(symbol) = symbol(address) else {
            return Caller::Other;
        };
        // SAFETY: a name in the symbols of a library that is in use.
        let name =
            (!symbol.dli_sname.is_null()).then(|| unsafe { CStr::from_ptr(symbol.dli_sname) });
        if name == Some(c"_PyEval_EvalFrameDefault") {
            Caller::Interpreter
        } else if Some(symbol.dli_fbase) == library(PyNumber_Add as *const c_void) {
            Caller::Python
        } else if Some(symbol.dli_fbase) == library(is_interpreter as *const c_void) {
            Caller::ThisLibrary
        } else {
            Caller::Other
        }
    }

    /// The library and the exported function that an address is in.
    fn symbol(address: *const c_void) -> Option<libc::Dl_info> {
        let mut info = MaybeUninit::uninit();
        // SAFETY: `info` is written unless the function returns 0.
        unsafe { (libc::dladdr(address, info.as_mut_ptr()) != 0).then(|| info.assume_init()) }
    }
}

/// There is no way to find out who has called a function.
#[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_vendor = "apple")))]
mod callers {
    pub fn is_interpreter() -> bool {
        false
    }
}
