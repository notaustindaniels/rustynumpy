//! `object` arrays without a Python dependency.
//!
//! An `object` element is an opaque, reference counted pointer owned by the host
//! language. The Python extension installs a table of operations at start-up;
//! until then, anything that needs to look inside an object fails cleanly.

#[cfg(test)]
pub(crate) mod testing;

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
    /// calls `obj.sin()`). If there is none, the error is the `TypeError` of
    /// `PyUFunc_O_O_method`, which mentions the position of the object in the inner
    /// loop, `index`.
    Method {
        name: &'static str,
        index: usize,
    },
    /// Calls the method `conjugate`. Unlike with `Method`, it is an `AttributeError` if
    /// there is none.
    Conjugate,
    /// The attribute `real`, or the object itself if there is none.
    Real,
    /// The attribute `imag`, or the integer 0 if there is none.
    Imag,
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
    /// `Method("logical_xor")`
    LogicalXor,
    Maximum,
    Minimum,
    Gcd,
    Lcm,
    /// Calls the method of this name of the first object with the second one. It is an
    /// `AttributeError` if there is none.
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
    /// Like `decref`, but allowed on threads that do not hold the interpreter.
    pub release: unsafe fn(ObjPtr),
    /// A new reference to `None`.
    pub none: unsafe fn() -> ObjPtr,
    /// Boxes an element of any dtype (`PyArray_GETITEM`, but giving the array
    /// scalar types where NumPy's cast to object does).
    pub getitem: unsafe fn(&DType, *const u8) -> Result<ObjPtr>,
    /// The array scalar of an element of a numeric dtype (`PyArray_Scalar`).
    pub scalar: unsafe fn(&DType, *const u8) -> Result<ObjPtr>,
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
///
/// # Safety
/// They must do what is said about them, with all objects that are alive, on any thread that may
/// use the host, and must not unwind. References and elements that they return or store are valid.
pub unsafe fn set_vtable(vtable: ObjectVTable) -> bool {
    VTABLE.set(vtable).is_ok()
}

/// The host's object operations, or an error in programs without a host.
#[inline]
pub fn vtable() -> Result<&'static ObjectVTable> {
    #[cfg(test)]
    if testing::is_installed() {
        return Ok(&testing::VTABLE);
    }
    VTABLE
        .get()
        .ok_or_else(|| Error::type_("object arrays are only supported when running inside Python"))
}

/// An owned reference to a host object, for the places where NumPy lets any
/// object parametrise a dtype or ufunc. Two are equal if they are the same
/// object or compare equal in the host.
pub struct HostObject(ObjPtr);

// SAFETY: the pointer is only used through the vtable, whose users must hold the
// interpreter; `release` may be called from any thread.
unsafe impl Send for HostObject {}
// SAFETY: as above.
unsafe impl Sync for HostObject {}

impl HostObject {
    /// Takes over a new reference.
    ///
    /// # Safety
    /// `ptr` must be a non-null reference that the caller owns, and the vtable
    /// must be installed.
    pub unsafe fn from_owned(ptr: ObjPtr) -> HostObject {
        debug_assert!(!ptr.is_null());
        HostObject(ptr)
    }

    /// The borrowed pointer.
    pub fn as_ptr(&self) -> ObjPtr {
        self.0
    }
}

impl Clone for HostObject {
    /// Must be called while holding the interpreter.
    fn clone(&self) -> HostObject {
        // SAFETY: we own a reference, so the object is alive.
        unsafe { (vtable().expect("host objects need a host").incref)(self.0) };
        HostObject(self.0)
    }
}

impl Drop for HostObject {
    fn drop(&mut self) {
        if let Ok(vtable) = vtable() {
            // SAFETY: gives up the reference we own.
            unsafe { (vtable.release)(self.0) };
        }
    }
}

impl PartialEq for HostObject {
    fn eq(&self, other: &HostObject) -> bool {
        self.0 == other.0
            // SAFETY: both references are alive.
            || vtable().is_ok_and(|v| unsafe { (v.compare_bool)(Compare::Eq, self.0, other.0) }.unwrap_or(false))
    }
}

impl std::fmt::Debug for HostObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<object at {:p}>", self.0)
    }
}
