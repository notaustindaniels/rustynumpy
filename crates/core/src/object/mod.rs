//! Object dtype support.
//!
//! An `object` element is one machine word holding a reference counted opaque
//! pointer; a null word reads as `None`. What the pointer means is defined by
//! the installed [`ObjectRuntime`]:
//!
//! * the default runtime (module [`value`]) stores Rust `Value`s, so object
//!   arrays work in pure Rust programs;
//! * the Python extension installs a runtime whose pointers are `PyObject*`.
//!
//! The runtime is chosen once, before the first object array is created.
//!
//! Every call into the runtime, [`ObjectRuntime::decref`] included, can run
//! arbitrary code that reads and writes the arrays being processed. Take a new
//! reference ([`ObjectRef::load`]) before calling, and replace elements with
//! [`ObjectRef::store`].

mod reference;
pub mod value;

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

pub use reference::ObjectRef;

use crate::dtype::{DType, ExtKind, Metadata, TypeNum};
use crate::error::{Error, Result};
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

/// Functions of Python's `math` module that object loops call.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum MathFn {
    Floor,
    Ceil,
    Trunc,
    Gcd,
}

/// What became of [`ObjectRuntime::call_method`].
#[derive(Debug)]
pub enum MethodCall {
    Returned(ObjectRef),
    /// The exception that `a.name` raised, whatever its class.
    NoAttribute(Error),
    /// The type of `a.name`, which is no function.
    NotCallable(String),
}

/// Operations on object elements.
///
/// Operands are `&ObjectRef`: the caller owns a reference to every operand for
/// the whole call, because the array element it was loaded from may be
/// overwritten meanwhile. Operands may be null (`None`).
///
/// # Safety
/// Implementations may assume that non-null pointers were produced by the same
/// runtime and are alive. They must return valid references, and must accept
/// calls from any thread.
pub unsafe trait ObjectRuntime: Send + Sync {
    /// # Safety
    /// `o` must be alive and not null.
    unsafe fn incref(&self, o: RawObject);
    /// # Safety
    /// The caller must own a reference to `o` and gives it up.
    unsafe fn decref(&self, o: RawObject);

    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef>;
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef>;
    /// Rich comparison returning an arbitrary object.
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef>;
    /// `a.name(*args)`. Exceptions raised by the call are errors; what is wrong with the method
    /// itself is part of the result, because NumPy's loops differ in what they make of it.
    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall>;
    /// `math.floor(a)`, ...
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef>;
    /// `a.name`, or `None` if there is no such attribute.
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>>;

    /// `type(a).__name__`
    fn type_name(&self, a: &ObjectRef) -> String;
    fn is_true(&self, a: &ObjectRef) -> Result<bool>;
    fn hash(&self, a: &ObjectRef) -> Result<i64>;
    fn repr(&self, a: &ObjectRef) -> Result<String>;
    fn str(&self, a: &ObjectRef) -> Result<String>;
    /// Identity (`a is b`), after normalising null to `None`.
    fn is_same(&self, a: &ObjectRef, b: &ObjectRef) -> bool {
        a.as_raw() == b.as_raw()
    }

    /// Does this runtime store `None` as null? If not, null is memory that never got
    /// an object. It still reads as `None`, but sorting and `argmax` do not compare it.
    fn null_is_none(&self) -> bool {
        true
    }

    /// Box a constant as the natural object (`int`, `float`, `str`, ...).
    #[allow(clippy::wrong_self_convention)]
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef>;
    /// A `list` or `tuple` of these objects. Runtimes whose callers bring lists as objects
    /// already need none.
    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        let _ = (items, is_tuple);
        crate::bail!(NotImplemented, "Rust lists cannot become elements of an object array")
    }
    /// The element at `src` as an object, like `arr.item()` or, for dtypes
    /// without natural object, like `arr[()]`.
    ///
    /// # Safety
    /// `src` must hold an initialised element of `dtype`, which has no fields.
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef>;
    /// Convert an object to an element of `dtype`, like `arr[()] = obj`.
    ///
    /// # Safety
    /// `dst` must hold an initialised element of `dtype`, which has no fields.
    /// The conversion may run code that changes that element, so it must be
    /// finished before `dst` is written.
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()>;

    /// Is this attachment of a dtype the same as another one (titles, missing
    /// values)? The default compares addresses.
    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        Arc::ptr_eq(a, b)
    }
    /// Is a value the missing-value object `a` of a `StringDType`, or equal to it, as are all `float`
    /// NaN? Texts are compared without the runtime.
    fn equals_metadata(&self, a: &Metadata, value: &Scalar) -> bool {
        let _ = (a, value);
        false
    }
    /// `repr` of an attachment of a dtype, for the `repr` of the dtype.
    fn metadata_repr(&self, a: &Metadata) -> String {
        let _ = a;
        "<object>".to_owned()
    }
}

static RUNTIME: OnceLock<&'static dyn ObjectRuntime> = OnceLock::new();

/// Install the object runtime. Returns `false` if one is already in use.
pub fn set_runtime(rt: &'static dyn ObjectRuntime) -> bool {
    RUNTIME.set(rt).is_ok()
}

/// The active runtime; the default one is installed if there is none yet.
#[inline]
pub fn runtime() -> &'static dyn ObjectRuntime {
    *RUNTIME.get_or_init(|| &value::ValueRuntime)
}

/// Compare two attachments of dtypes.
pub(crate) fn same_metadata(a: &Metadata, b: &Metadata) -> bool {
    Arc::ptr_eq(a, b) || runtime().same_metadata(a, b)
}

/// Release what `count` contiguous elements of `dtype` own and leave zeros
/// behind. Does nothing for dtypes that own nothing.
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
                drop(ObjectRef::from_owned(old));
            }
            TypeNum::VString => crate::strings::vstring::release(ptr),
            _ => match dtype.ext_kind() {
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
        }
    }
}

/// Turn a byte copy of `count` contiguous elements into independent elements by
/// giving each its own references: the counterpart of [`release_elements`].
///
/// # Safety
/// The memory must hold a byte copy of initialised elements of `dtype` that are
/// still alive.
pub unsafe fn clone_elements(ptr: *mut u8, dtype: &DType, count: usize) {
    if !dtype.is_refcounted() {
        return;
    }
    let size = dtype.itemsize();
    for i in 0..count {
        unsafe { clone_one(ptr.add(i * size), dtype) };
    }
}

unsafe fn clone_one(ptr: *mut u8, dtype: &DType) {
    unsafe {
        match dtype.num() {
            TypeNum::Object => {
                let o = (ptr as *const RawObject).read_unaligned();
                if !o.is_null() {
                    runtime().incref(o);
                }
            }
            TypeNum::VString => crate::strings::vstring::duplicate(ptr),
            _ => match dtype.ext_kind() {
                ExtKind::Struct { fields, .. } => {
                    for f in fields {
                        clone_elements(ptr.add(f.offset), &f.dtype, 1);
                    }
                }
                ExtKind::SubArray { base, shape } => {
                    clone_elements(ptr, base, shape.iter().product());
                }
                _ => {}
            },
        }
    }
}
