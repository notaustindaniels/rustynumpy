//! What the engine needs from the interpreter: operations on the elements of
//! object arrays, warnings, and the handling of floating point errors.

use crate::array::{coercion, element};
use crate::prelude::*;
use crate::scalar::api::from_memory;
use crate::support::attr::call_method;
use crate::support::{foreign, py_type_name, release, warn_hook};
use pyo3::exceptions::PyTypeError;
use pyo3::types::PyInt;
use rustynumpy_core::errstate;
use rustynumpy_core::legacy::{self, LegacyMode};
use rustynumpy_core::math::fpstatus::FpFlags;
use rustynumpy_core::object::{self, Compare, ObjBinary, ObjPtr, ObjUnary, ObjectVTable};
use rustynumpy_core::warn;

/// Connects the engine to this interpreter.
pub fn install_hooks() {
    let vtable = ObjectVTable {
        incref: |p| {
            // SAFETY: callers hold the interpreter and pass live objects.
            unsafe { ffi::Py_INCREF(p.cast()) }
        },
        decref: |p| {
            // SAFETY: as above; the reference is given up.
            unsafe { release(p.cast()) }
        },
        release: |p| {
            Python::attach(|_| {
                // SAFETY: as above.
                unsafe { ffi::Py_DECREF(p.cast()) }
            })
        },
        none: || {
            // SAFETY: `None` always exists.
            unsafe { ffi::Py_NewRef(ffi::Py_None()).cast() }
        },
        getitem,
        scalar,
        setitem,
        is_true,
        unary,
        binary,
        compare,
        compare_bool,
    };
    // SAFETY: the functions work with all Python objects, and return errors instead of panicking.
    unsafe { object::set_vtable(vtable) };
    warn::set_hook(warn_hook);
    errstate::set_hook(floating_point_errors);
    legacy::set_hook(|| {
        // Transfer setup can run detached. Read this thread's context each
        // time, even if the engine has already cached a numeric cast.
        Python::try_attach(|py| {
            if PyErr::occurred(py) {
                return LegacyMode::Off;
            }
            crate::scalar::text::legacy_mode(py).unwrap_or(LegacyMode::Off)
        })
        .unwrap_or(LegacyMode::Off)
    });
}

/// The interpreter token on a thread that the engine calls back on.
///
/// # Safety
/// The calling thread must hold the interpreter, which the engine guarantees for
/// all loops that work on objects.
unsafe fn token<'py>() -> Python<'py> {
    // SAFETY: guaranteed by the caller.
    unsafe { Python::assume_attached() }
}

/// An element of an object array. Null means `None`.
///
/// This is a reference of its own, because the methods of the object can run any code, which may
/// also take the object out of the array.
#[inline]
unsafe fn hold<'py>(py: Python<'py>, ptr: ObjPtr) -> Obj<'py> {
    // SAFETY: elements are live objects or null.
    unsafe {
        let ptr = if ptr.is_null() {
            ffi::Py_None()
        } else {
            ptr.cast()
        };
        Bound::from_borrowed_ptr(py, ptr)
    }
}

fn give(result: PyResult<Obj<'_>>) -> rustynumpy_core::Result<ObjPtr> {
    result.map(|obj| obj.into_ptr().cast()).map_err(foreign)
}

unsafe fn getitem(dtype: &DType, data: *const u8) -> rustynumpy_core::Result<ObjPtr> {
    // SAFETY: guaranteed by the engine.
    give(unsafe { element::getitem(token(), dtype, data) })
}

unsafe fn scalar(dtype: &DType, data: *const u8) -> rustynumpy_core::Result<ObjPtr> {
    // SAFETY: guaranteed by the engine.
    give(unsafe {
        let descr = PyDescr::from_dtype(token(), dtype);
        from_memory(data, &descr, None)
    })
}

unsafe fn setitem(dtype: &DType, value: ObjPtr, data: *mut u8) -> rustynumpy_core::Result<()> {
    // SAFETY: guaranteed by the engine.
    unsafe {
        let py = token();
        coercion::pack(dtype, &hold(py, value), data).map_err(foreign)
    }
}

unsafe fn is_true(obj: ObjPtr) -> rustynumpy_core::Result<bool> {
    // SAFETY: guaranteed by the engine.
    unsafe { hold(token(), obj) }.is_truthy().map_err(foreign)
}

/// Calls a C API function that returns a new reference.
macro_rules! call_ffi {
    ($py:expr, $f:ident($($arg:expr),*)) => {
        // SAFETY: the arguments are live objects.
        unsafe { Bound::from_owned_ptr_or_err($py, ffi::$f($($arg.as_ptr()),*)) }
    };
}

/// Calls a function like `PyObject_CallFunction` with the format "O", for which a tuple holds
/// all arguments.
fn call_with<'py>(function: &Obj<'py>, arg: &Obj<'py>) -> PyResult<Obj<'py>> {
    match arg.cast::<PyTuple>() {
        Ok(args) => function.call1(args),
        Err(_) => function.call1((arg,)),
    }
}

unsafe fn unary(op: ObjUnary, a: ObjPtr) -> rustynumpy_core::Result<ObjPtr> {
    // SAFETY: guaranteed by the engine.
    let py = unsafe { token() };
    // SAFETY: as above.
    let a = unsafe { hold(py, a) };
    give(match op {
        ObjUnary::Positive => call_ffi!(py, PyNumber_Positive(a)),
        ObjUnary::Negative => call_ffi!(py, PyNumber_Negative(a)),
        ObjUnary::Absolute => call_ffi!(py, PyNumber_Absolute(a)),
        ObjUnary::Invert => call_ffi!(py, PyNumber_Invert(a)),
        ObjUnary::LogicalNot => a
            .is_truthy()
            .map(|t| PyBool::new(py, !t).to_owned().into_any()),
        ObjUnary::Sign => sign(&a),
        ObjUnary::Square => call_ffi!(py, PyNumber_Multiply(a, a)),
        ObjUnary::Reciprocal => call_ffi!(py, PyNumber_TrueDivide(PyInt::new(py, 1), a)),
        ObjUnary::OnesLike => Ok(PyInt::new(py, 1).into_any()),
        ObjUnary::Floor => imported_from!(py, "math", "floor").and_then(|f| call_with(f, &a)),
        ObjUnary::Ceil => imported_from!(py, "math", "ceil").and_then(|f| call_with(f, &a)),
        ObjUnary::Trunc => imported_from!(py, "math", "trunc").and_then(|f| call_with(f, &a)),
        ObjUnary::Method { name, index } => unary_method(&a, name, index).and_then(|f| f.call0()),
        ObjUnary::Conjugate => call_method(&a, intern!(py, "conjugate"), ()),
        ObjUnary::Real => a
            .getattr_opt("real")
            .map(|real| real.unwrap_or_else(|| a.clone())),
        ObjUnary::Imag => a
            .getattr_opt("imag")
            .map(|imag| imag.unwrap_or_else(|| PyInt::new(py, 0).into_any())),
    })
}

unsafe fn binary(op: ObjBinary, a: ObjPtr, b: ObjPtr) -> rustynumpy_core::Result<ObjPtr> {
    // SAFETY: guaranteed by the engine.
    let py = unsafe { token() };
    // SAFETY: as above.
    let (a, b) = unsafe { (hold(py, a), hold(py, b)) };
    give(match op {
        ObjBinary::Add => call_ffi!(py, PyNumber_Add(a, b)),
        ObjBinary::Subtract => call_ffi!(py, PyNumber_Subtract(a, b)),
        ObjBinary::Multiply => call_ffi!(py, PyNumber_Multiply(a, b)),
        ObjBinary::TrueDivide => call_ffi!(py, PyNumber_TrueDivide(a, b)),
        ObjBinary::FloorDivide => call_ffi!(py, PyNumber_FloorDivide(a, b)),
        ObjBinary::Remainder => call_ffi!(py, PyNumber_Remainder(a, b)),
        ObjBinary::Power => call_ffi!(py, PyNumber_Power(a, b, py.None())),
        ObjBinary::LeftShift => call_ffi!(py, PyNumber_Lshift(a, b)),
        ObjBinary::RightShift => call_ffi!(py, PyNumber_Rshift(a, b)),
        ObjBinary::And => call_ffi!(py, PyNumber_And(a, b)),
        ObjBinary::Or => call_ffi!(py, PyNumber_Or(a, b)),
        ObjBinary::Xor => call_ffi!(py, PyNumber_Xor(a, b)),
        // `a and b`, `a or b`: one of the operands, not a bool.
        ObjBinary::LogicalAnd => a.is_truthy().map(|t| if t { b } else { a }),
        ObjBinary::LogicalOr => a.is_truthy().map(|t| if t { a } else { b }),
        ObjBinary::LogicalXor => a.call_method1("logical_xor", (b,)),
        ObjBinary::Maximum => a.ge(&b).map(|t| if t { a } else { b }),
        ObjBinary::Minimum => a.le(&b).map(|t| if t { a } else { b }),
        ObjBinary::Gcd => gcd(&a, &b),
        ObjBinary::Lcm => lcm(&a, &b),
        ObjBinary::Method(name) => a.call_method1(name, (b,)),
    })
}

unsafe fn compare(op: Compare, a: ObjPtr, b: ObjPtr) -> rustynumpy_core::Result<ObjPtr> {
    // SAFETY: guaranteed by the engine.
    unsafe {
        let py = token();
        let (a, b) = (hold(py, a), hold(py, b));
        give(Bound::from_owned_ptr_or_err(
            py,
            ffi::PyObject_RichCompare(a.as_ptr(), b.as_ptr(), op as i32),
        ))
    }
}

unsafe fn compare_bool(op: Compare, a: ObjPtr, b: ObjPtr) -> rustynumpy_core::Result<bool> {
    // SAFETY: guaranteed by the engine.
    unsafe {
        let py = token();
        let (a, b) = (hold(py, a), hold(py, b));
        match ffi::PyObject_RichCompareBool(a.as_ptr(), b.as_ptr(), op as i32) {
            -1 => Err(foreign(PyErr::fetch(py))),
            truth => Ok(truth != 0),
        }
    }
}

/// `OBJECT_sign`
fn sign<'py>(a: &Obj<'py>) -> PyResult<Obj<'py>> {
    let zero = PyInt::new(a.py(), 0);
    let value = if a.lt(&zero)? {
        -1
    } else if a.gt(&zero)? {
        1
    } else if a.eq(&zero)? {
        0
    } else {
        return Err(PyTypeError::new_err("unorderable types for comparison"));
    };
    Ok(PyInt::new(a.py(), value).into_any())
}

/// `npy_ObjectGCD`
fn gcd<'py>(a: &Obj<'py>, b: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = a.py();
    if let Ok(gcd) = imported_from!(py, "math", "gcd")?.call1((a, b)) {
        return Ok(gcd);
    }
    // For types that `math.gcd` refuses.
    let gcd = imported!(py, "._core._internal", "_gcd")?.call1((a, b))?;
    call_ffi!(py, PyNumber_Absolute(gcd))
}

/// `npy_ObjectLCM`
fn lcm<'py>(a: &Obj<'py>, b: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = a.py();
    let gcd = gcd(a, b)?;
    let quotient = call_ffi!(py, PyNumber_FloorDivide(a, gcd))?;
    let product = call_ffi!(py, PyNumber_Multiply(quotient, b))?;
    call_ffi!(py, PyNumber_Absolute(product))
}

/// The method that a ufunc like `np.sin` calls on object number `index`
/// (`PyUFunc_O_O_method`).
fn unary_method<'py>(obj: &Obj<'py>, name: &str, index: usize) -> PyResult<Obj<'py>> {
    let cause = match obj.getattr(name) {
        Ok(func) if func.is_callable() => return Ok(func),
        Ok(_) => None,
        Err(err) => Some(err),
    };
    let err = PyTypeError::new_err(format!(
        "loop of ufunc does not support argument {index} of type {} which has no callable {name} method",
        py_type_name(&obj.get_type())
    ));
    err.set_cause(obj.py(), cause);
    Err(err)
}

/// Warns, raises or calls back as configured with `np.errstate`.
fn floating_point_errors(operation: &str, flags: FpFlags) -> rustynumpy_core::Result<()> {
    Python::attach(|py| crate::ufunc::extobj::handle_errors(py, operation, flags)).map_err(foreign)
}
