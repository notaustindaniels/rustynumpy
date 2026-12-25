//! Object dtype support.
//!
//! An `object` element is one machine word holding a reference counted opaque
//! pointer; a null word reads as `None`. What the pointer means is defined by
//! the installed [`ObjectRuntime`]:
//!
//! * the default runtime (module `value`) stores Rust `Value`s, so object
//!   arrays work in pure Rust programs;
//! * the Python extension installs a runtime whose pointers are `PyObject*`.
//!
//! The runtime is chosen once, before the first object array is created.

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::dtype::{DType, ExtKind, TypeNum};
use crate::error::Result;
use crate::scalar::Scalar;

/// Raw object element. Null means `None`.
pub type RawObject = *mut c_void;

/// Binary operations object loops need, named after Python's `operator` module.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    TrueDiv,
    FloorDiv,
    Mod,
    DivMod,
    Pow,
    LShift,
    RShift,
    And,
    Or,
    Xor,
    MatMul,
}

/// Rich comparisons.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CmpOp {
    Lt,
    Le,
    Eq,
    Ne,
    Gt,
    Ge,
}

/// Unary operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum UnOp {
    Neg,
    Pos,
    Abs,
    Invert,
}

/// Operations on object elements.
///
/// All pointer arguments are borrowed and may be null (`None`). Returned
/// pointers are owned by the caller.
///
/// # Safety
/// Implementations may assume that non-null pointers were produced by the same
/// runtime and are alive.
pub unsafe trait ObjectRuntime: Send + Sync {
    unsafe fn incref(&self, o: RawObject);
    unsafe fn decref(&self, o: RawObject);

    unsafe fn binary(&self, op: BinOp, a: RawObject, b: RawObject) -> Result<RawObject>;
    unsafe fn unary(&self, op: UnOp, a: RawObject) -> Result<RawObject>;
    /// Rich comparison returning an arbitrary object.
    unsafe fn compare(&self, op: CmpOp, a: RawObject, b: RawObject) -> Result<RawObject>;
    /// Call method `name` (`x.sqrt()`, `x.conjugate()`, ...). Fails with a
    /// `TypeError` worded like NumPy's if the object has no such method.
    unsafe fn call_method(&self, a: RawObject, name: &str) -> Result<RawObject>;
    unsafe fn get_attr(&self, a: RawObject, name: &str) -> Result<RawObject>;

    unsafe fn is_true(&self, a: RawObject) -> Result<bool>;
    unsafe fn hash(&self, a: RawObject) -> Result<i64>;
    unsafe fn repr(&self, a: RawObject) -> Result<String>;
    unsafe fn str(&self, a: RawObject) -> Result<String>;
    /// Identity (`a is b`), after normalising null to `None`.
    unsafe fn is_same(&self, a: RawObject, b: RawObject) -> bool {
        a == b
    }

    /// Box a scalar as the natural object (`int`, `float`, `datetime`, ...).
    fn from_scalar(&self, value: &Scalar) -> Result<RawObject>;
    /// Convert an object to a scalar of exactly `dtype`, like `arr[()] = obj`.
    unsafe fn to_scalar(&self, a: RawObject, dtype: &DType) -> Result<Scalar>;
}

static RUNTIME: OnceLock<&'static dyn ObjectRuntime> = OnceLock::new();

/// Install the object runtime. Returns `false` if one is already in use.
pub fn set_runtime(rt: &'static dyn ObjectRuntime) -> bool {
    RUNTIME.set(rt).is_ok()
}

/// The active runtime, if one was installed.
#[inline]
pub fn runtime() -> Option<&'static dyn ObjectRuntime> {
    RUNTIME.get().copied()
}

/// Drop the references held by `count` contiguous elements of `dtype` and
/// leave zeros behind.
///
/// # Safety
/// The memory must hold initialised elements of `dtype`.
pub unsafe fn release_elements(ptr: *mut u8, dtype: &DType, count: usize) {
    if !dtype.is_refcounted() {
        return;
    }
    let size = dtype.itemsize();
    for i in 0..count {
        unsafe { release_one(ptr.add(i * size), dtype) };
    }
}

unsafe fn release_one(ptr: *mut u8, dtype: &DType) {
    unsafe {
        match dtype.num() {
            TypeNum::Object => {
                let slot = ptr as *mut RawObject;
                let old = slot.read_unaligned();
                slot.write_unaligned(std::ptr::null_mut());
                if !old.is_null()
                    && let Some(rt) = runtime()
                {
                    rt.decref(old);
                }
            }
            TypeNum::VString => { /* filled in by the StringDType module */ }
            TypeNum::Void => match dtype.ext_kind() {
                ExtKind::Struct { fields, .. } => {
                    for f in fields {
                        release_elements(ptr.add(f.offset), &f.dtype, 1);
                    }
                }
                ExtKind::SubArray { base, shape } => {
                    release_elements(ptr, base, shape.iter().product());
                }
                _ => {}
            },
            _ => {}
        }
    }
}
