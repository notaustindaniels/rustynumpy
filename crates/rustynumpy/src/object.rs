//! `object` arrays without a Python dependency.
//!
//! An `object` element is an opaque, reference counted pointer owned by the host
//! language. The Python extension installs a table of operations at start-up;
//! until then, anything that needs to look inside an object fails cleanly.

use crate::dtype::DType;
use crate::error::{Error, Result};
use std::ffi::c_void;
use std::sync::OnceLock;

/// `PyObject *`. May be null in freshly zeroed memory, where it means `None`.
pub type ObjPtr = *mut c_void;

/// Unary operations of the object loops (`funcs.inc.src`, `loops.c.src`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ObjUnary {
    Positive,
    Negative,
    Absolute,
    Invert,
    LogicalNot,
    Sign,
    Square,
    Reciprocal,
    OnesLike,
    Floor,
    Ceil,
    Trunc,
    /// Calls the method of this name with no arguments (`np.sin` on objects
    /// calls `obj.sin()`).
    Method(&'static str),
}

/// Binary operations of the object loops.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ObjBinary {
    Add,
    Subtract,
    Multiply,
    TrueDivide,
    FloorDivide,
    Remainder,
    Power,
    LeftShift,
    RightShift,
    And,
    Or,
    Xor,
    LogicalAnd,
    LogicalOr,
    LogicalXor,
    Maximum,
    Minimum,
    Gcd,
    Lcm,
    Method(&'static str),
}

/// Rich comparisons, numbered like `Py_LT` and friends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum Compare {
    Lt = 0,
    Le = 1,
    Eq = 2,
    Ne = 3,
    Gt = 4,
    Ge = 5,
}

/// Operations on host objects. Functions returning `ObjPtr` return a new
/// reference; arguments are borrowed. All require that the calling thread may
/// use the interpreter.
pub struct ObjectVTable {
    pub incref: unsafe fn(ObjPtr),
    pub decref: unsafe fn(ObjPtr),
    /// A new reference to `None`.
    pub none: unsafe fn() -> ObjPtr,
    /// Boxes an element of any dtype (`PyArray_GETITEM`, but giving the array
    /// scalar types where NumPy's cast to object does).
    pub getitem: unsafe fn(&DType, *const u8) -> Result<ObjPtr>,
    /// Stores an object into an element of any dtype (`PyArray_Pack`).
    pub setitem: unsafe fn(&DType, ObjPtr, *mut u8) -> Result<()>,
    pub is_true: unsafe fn(ObjPtr) -> Result<bool>,
    pub unary: unsafe fn(ObjUnary, ObjPtr) -> Result<ObjPtr>,
    pub binary: unsafe fn(ObjBinary, ObjPtr, ObjPtr) -> Result<ObjPtr>,
    /// Rich comparison returning whatever object the operands produce.
    pub compare: unsafe fn(Compare, ObjPtr, ObjPtr) -> Result<ObjPtr>,
    /// Rich comparison reduced to a bool (`PyObject_RichCompareBool`).
    pub compare_bool: unsafe fn(Compare, ObjPtr, ObjPtr) -> Result<bool>,
}

static VTABLE: OnceLock<ObjectVTable> = OnceLock::new();

/// Installs the host's object operations. Returns false if already installed.
pub fn set_vtable(vtable: ObjectVTable) -> bool {
    VTABLE.set(vtable).is_ok()
}

/// The host's object operations, or an error in programs without a host.
#[inline]
pub fn vtable() -> Result<&'static ObjectVTable> {
    VTABLE.get().ok_or_else(|| {
        Error::type_("object arrays are only supported when running inside Python")
    })
}
