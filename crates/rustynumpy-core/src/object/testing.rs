//! A host with a few simple types of objects, for tests.
//!
//! [`install`] makes it the host of the current thread for as long as the value it
//! returns exists. Then it checks that all references were given back.

use super::{Compare, ObjBinary, ObjPtr, ObjUnary, ObjectVTable};
use crate::dtype::{DType, LONG_IS_64, TypeNum};
use crate::error::{Error, Result};
use std::cell::Cell;

/// What an object can be. They behave like the Python types of these names.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

struct Object {
    references: Cell<usize>,
    value: Value,
}

thread_local! {
    static INSTALLED: Cell<bool> = const { Cell::new(false) };
    /// The number of objects that exist.
    static OBJECTS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn is_installed() -> bool {
    INSTALLED.get()
}

/// See [`install`].
pub(crate) struct Installed(());

pub(crate) fn install() -> Installed {
    assert!(!INSTALLED.replace(true), "there already is a host");
    Installed(())
}

impl Drop for Installed {
    fn drop(&mut self) {
        INSTALLED.set(false);
        if !std::thread::panicking() {
            assert_eq!(OBJECTS.get(), 0, "objects that were not given back");
        }
    }
}

/// Creates an object.
pub(crate) fn new(value: Value) -> ObjPtr {
    OBJECTS.set(OBJECTS.get() + 1);
    let object = Object {
        references: Cell::new(1),
        value,
    };
    Box::into_raw(Box::new(object)).cast()
}

/// What an object is; null counts as `None`.
///
/// # Safety
/// The object must be alive.
pub(crate) unsafe fn value(ptr: ObjPtr) -> Value {
    // SAFETY: guaranteed by the caller.
    unsafe { ptr.cast::<Object>().as_ref() }.map_or(Value::None, |object| object.value.clone())
}

/// Gives up a reference to an object, or to none if it is null.
///
/// # Safety
/// The object must be alive, and the reference must not be used again.
pub(crate) unsafe fn release(ptr: ObjPtr) {
    if !ptr.is_null() {
        // SAFETY: guaranteed by the caller.
        unsafe { decref(ptr) }
    }
}

unsafe fn incref(ptr: ObjPtr) {
    // SAFETY: only called for live objects.
    let references = unsafe { &(*ptr.cast::<Object>()).references };
    references.set(references.get() + 1);
}

unsafe fn decref(ptr: ObjPtr) {
    // SAFETY: as above. The last reference owns the box.
    unsafe {
        let references = &(*ptr.cast::<Object>()).references;
        references.set(references.get() - 1);
        if references.get() == 0 {
            drop(Box::from_raw(ptr.cast::<Object>()));
            OBJECTS.set(OBJECTS.get() - 1);
        }
    }
}

/// Another reference to the same object, or a new `None` in place of null.
unsafe fn same(ptr: ObjPtr) -> ObjPtr {
    if ptr.is_null() {
        return new(Value::None);
    }
    // SAFETY: guaranteed by the caller.
    unsafe { incref(ptr) };
    ptr
}

fn unsupported(operation: impl std::fmt::Debug) -> Error {
    Error::type_(format!("unsupported operand type(s) for {operation:?}"))
}

fn number(value: &Value) -> Option<f64> {
    match *value {
        Value::Bool(x) => Some(x as u8 as f64),
        Value::Int(x) => Some(x as f64),
        Value::Float(x) => Some(x),
        Value::None | Value::Str(_) => None,
    }
}

fn is_true(value: &Value) -> bool {
    match value {
        Value::None => false,
        Value::Str(text) => !text.is_empty(),
        _ => number(value) != Some(0.0),
    }
}

fn compare(operation: Compare, a: &Value, b: &Value) -> Result<bool> {
    use std::cmp::Ordering;
    let ordering = match (a, b) {
        (Value::Str(a), Value::Str(b)) => Some(a.cmp(b)),
        _ => match (number(a), number(b)) {
            (Some(a), Some(b)) => a.partial_cmp(&b),
            _ if matches!(operation, Compare::Eq | Compare::Ne) => Some(if a == b {
                Ordering::Equal
            } else {
                Ordering::Less
            }),
            _ => return Err(unsupported(operation)),
        },
    };
    Ok(match operation {
        Compare::Lt => ordering == Some(Ordering::Less),
        Compare::Le => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
        Compare::Eq => ordering == Some(Ordering::Equal),
        Compare::Ne => ordering != Some(Ordering::Equal),
        Compare::Gt => ordering == Some(Ordering::Greater),
        Compare::Ge => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
    })
}

unsafe fn unary(operation: ObjUnary, ptr: ObjPtr) -> Result<ObjPtr> {
    // SAFETY: guaranteed by the caller.
    let x = unsafe { value(ptr) };
    Ok(new(match (operation, &x) {
        (ObjUnary::LogicalNot, _) => Value::Bool(!is_true(&x)),
        (ObjUnary::OnesLike, _) => Value::Int(1),
        (ObjUnary::Negative, Value::Int(x)) => Value::Int(-x),
        (ObjUnary::Negative, Value::Float(x)) => Value::Float(-x),
        (ObjUnary::Square, Value::Int(x)) => Value::Int(x * x),
        (ObjUnary::Method { name: "sin", .. }, Value::Float(x)) => Value::Float(x.sin()),
        (ObjUnary::Method { name, index }, _) => {
            return Err(Error::type_(format!(
                "argument {index} which has no callable {name} method"
            )));
        }
        // SAFETY: guaranteed by the caller.
        (ObjUnary::Conjugate, Value::Int(_) | Value::Float(_)) | (ObjUnary::Real, _) => unsafe {
            return Ok(same(ptr));
        },
        (ObjUnary::Imag, _) => Value::Int(0),
        _ => return Err(unsupported(operation)),
    }))
}

unsafe fn binary(operation: ObjBinary, a: ObjPtr, b: ObjPtr) -> Result<ObjPtr> {
    // SAFETY: guaranteed by the caller.
    let (x, y) = unsafe { (value(a), value(b)) };
    let first = match operation {
        ObjBinary::Maximum => compare(Compare::Ge, &x, &y)?,
        ObjBinary::Minimum => compare(Compare::Le, &x, &y)?,
        ObjBinary::LogicalAnd => !is_true(&x),
        ObjBinary::LogicalOr => is_true(&x),
        _ => {
            return Ok(new(match (operation, x, y) {
                (ObjBinary::Add, Value::Int(x), Value::Int(y)) => Value::Int(x + y),
                (ObjBinary::Add, Value::Str(x), Value::Str(y)) => Value::Str(x + &y),
                (ObjBinary::Subtract, Value::Int(x), Value::Int(y)) => Value::Int(x - y),
                (ObjBinary::Add | ObjBinary::Subtract, x, y) => match (number(&x), number(&y)) {
                    (Some(x), Some(y)) if operation == ObjBinary::Add => Value::Float(x + y),
                    (Some(x), Some(y)) => Value::Float(x - y),
                    _ => return Err(unsupported(operation)),
                },
                (ObjBinary::Multiply, Value::Int(x), Value::Int(y)) => Value::Int(x * y),
                (ObjBinary::Multiply, Value::Str(x), Value::Int(y)) => {
                    Value::Str(x.repeat(y as usize))
                }
                _ => return Err(unsupported(operation)),
            }));
        }
    };
    // SAFETY: guaranteed by the caller.
    Ok(unsafe { same(if first { a } else { b }) })
}

unsafe fn getitem(dtype: &DType, data: *const u8) -> Result<ObjPtr> {
    // SAFETY: guaranteed by the caller.
    Ok(new(unsafe {
        match dtype.num() {
            TypeNum::Bool => Value::Bool(data.read() != 0),
            // What the zero in some loops is made from.
            TypeNum::Long if !LONG_IS_64 => Value::Int(data.cast::<i32>().read().into()),
            TypeNum::INT64 => Value::Int(data.cast::<i64>().read()),
            TypeNum::Double => Value::Float(data.cast::<f64>().read()),
            _ => return Err(unsupported(dtype)),
        }
    }))
}

unsafe fn setitem(dtype: &DType, ptr: ObjPtr, data: *mut u8) -> Result<()> {
    // SAFETY: guaranteed by the caller, here and below.
    let text = match (dtype.num(), unsafe { value(ptr) }) {
        (TypeNum::Object, _) => {
            // SAFETY: as above.
            unsafe { release(data.cast::<ObjPtr>().replace(same(ptr))) };
            return Ok(());
        }
        (TypeNum::String, Value::Int(number)) => number.to_string(),
        (TypeNum::String, Value::Float(number)) => format!("{number:?}"),
        _ => return Err(unsupported(dtype)),
    };
    // SAFETY: as above.
    let element = unsafe { std::slice::from_raw_parts_mut(data, dtype.itemsize()) };
    element.fill(0);
    for (byte, letter) in element.iter_mut().zip(text.bytes()) {
        *byte = letter;
    }
    Ok(())
}

pub(super) static VTABLE: ObjectVTable = ObjectVTable {
    incref,
    decref,
    release: decref,
    none: || new(Value::None),
    getitem,
    scalar: getitem,
    setitem,
    // SAFETY: guaranteed by the caller, here and below.
    is_true: |a| Ok(is_true(&unsafe { value(a) })),
    unary,
    binary,
    compare: |operation, a, b| {
        // SAFETY: as above.
        let (a, b) = unsafe { (value(a), value(b)) };
        compare(operation, &a, &b).map(|result| new(Value::Bool(result)))
    },
    compare_bool: |operation, a, b| {
        // SAFETY: as above.
        let (x, y) = unsafe { (value(a), value(b)) };
        match operation {
            Compare::Eq if a == b => Ok(true),
            Compare::Ne if a == b => Ok(false),
            _ => compare(operation, &x, &y),
        }
    },
};
