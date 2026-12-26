//! Objects for programs without Python: a small dynamically typed value.

use std::sync::Arc;

use super::{BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp};
use crate::dtype::{DType, Metadata, TypeNum};
use crate::element::c128;
use crate::error::Result;
use crate::pyint::PyInt;
use crate::pytext;
use crate::scalar::Scalar;
use crate::strings::vstring;

/// The objects of the default runtime. They follow the semantics of the Python
/// types of the same name.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub enum Value {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(c128),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
}

impl Value {
    /// The value behind an object of the default runtime.
    ///
    /// # Safety
    /// `o` must have been created by [`ValueRuntime`].
    pub unsafe fn from_ref(o: &ObjectRef) -> &Value {
        if o.as_raw().is_null() { &Value::None } else { unsafe { &*(o.as_raw() as *const Value) } }
    }

    /// Python's `repr`.
    fn repr(&self) -> String {
        let join = |v: &[Value]| v.iter().map(Value::repr).collect::<Vec<_>>().join(", ");
        match self {
            Value::None => "None".to_owned(),
            Value::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
            Value::Int(v) => v.to_string(),
            Value::Float(v) => pytext::repr_f64(*v),
            Value::Complex(v) => pytext::repr_complex(v.re, v.im),
            Value::Str(v) => pytext::repr_str(&v.chars().map(u32::from).collect::<Vec<_>>()),
            Value::Bytes(v) => pytext::repr_bytes(v),
            Value::Tuple(v) if v.len() == 1 => format!("({},)", v[0].repr()),
            Value::Tuple(v) => format!("({})", join(v)),
            Value::List(v) => format!("[{}]", join(v)),
        }
    }
}

impl From<Value> for ObjectRef {
    /// Box a value. The default runtime must be the active one.
    fn from(v: Value) -> ObjectRef {
        match v {
            Value::None => ObjectRef::NONE,
            v => unsafe { ObjectRef::from_owned(Arc::into_raw(Arc::new(v)) as RawObject) },
        }
    }
}

/// The default [`ObjectRuntime`]; its objects are [`Value`]s.
pub struct ValueRuntime;

unsafe impl ObjectRuntime for ValueRuntime {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { Arc::increment_strong_count(o as *const Value) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { Arc::decrement_strong_count(o as *const Value) }
    }
    fn binary(&self, op: BinOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        crate::bail!(NotImplemented, "{op:?} of objects is not implemented yet")
    }
    fn unary(&self, op: UnOp, _: &ObjectRef) -> Result<ObjectRef> {
        crate::bail!(NotImplemented, "{op:?} of objects is not implemented yet")
    }
    fn compare(&self, op: CmpOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        crate::bail!(NotImplemented, "{op:?} of objects is not implemented yet")
    }
    fn call_method(&self, a: &ObjectRef, name: &str, _: &[&ObjectRef]) -> Result<MethodCall> {
        let ty = self.type_name(a);
        Ok(MethodCall::NoAttribute(crate::err!(
            Attribute,
            "'{ty}' object has no attribute '{name}'"
        )))
    }
    fn math(&self, f: MathFn, _: &[&ObjectRef]) -> Result<ObjectRef> {
        crate::bail!(NotImplemented, "{f:?} of objects is not implemented yet")
    }
    fn get_attr(&self, _: &ObjectRef, _: &str) -> Result<Option<ObjectRef>> {
        Ok(None)
    }
    fn type_name(&self, a: &ObjectRef) -> String {
        match unsafe { Value::from_ref(a) } {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
        }
        .into()
    }
    fn is_true(&self, _: &ObjectRef) -> Result<bool> {
        crate::bail!(NotImplemented, "truth value of objects is not implemented yet")
    }
    fn hash(&self, _: &ObjectRef) -> Result<i64> {
        crate::bail!(NotImplemented, "hash of objects is not implemented yet")
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        // SAFETY: all objects come from this runtime.
        Ok(unsafe { Value::from_ref(a) }.repr())
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        // SAFETY: as above.
        Ok(match unsafe { Value::from_ref(a) } {
            Value::Str(s) => s.clone(),
            v => v.repr(),
        })
    }
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        crate::bail!(NotImplemented, "objects from {value:?} are not implemented yet")
    }
    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        // SAFETY: all objects come from this runtime.
        let items = items.iter().map(|v| unsafe { Value::from_ref(v) }.clone()).collect();
        Ok(if is_tuple { Value::Tuple(items) } else { Value::List(items) }.into())
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        if dtype.num() == TypeNum::VString {
            // SAFETY: guaranteed by the caller.
            let text = unsafe { vstring::get(src) };
            let missing = || {
                let na = dtype.vstring_params().na.as_ref()?;
                na.object.downcast_ref::<Value>().cloned()
            };
            return Ok(match text {
                Some(text) => Value::Str(text.to_owned()),
                None => missing().unwrap_or(Value::None),
            }
            .into());
        }
        crate::bail!(NotImplemented, "objects from {dtype:?} are not implemented yet")
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        if dtype.num() == TypeNum::VString {
            // SAFETY: guaranteed by the caller.
            return unsafe { vstring::value::store(Value::from_ref(a), dtype, dst) };
        }
        crate::bail!(NotImplemented, "objects to {dtype:?} are not implemented yet")
    }

    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        match (a.downcast_ref::<Value>(), b.downcast_ref::<Value>()) {
            // NumPy takes all NaNs for the same missing value.
            (Some(Value::Float(x)), Some(Value::Float(y))) => x == y || (x.is_nan() && y.is_nan()),
            (Some(x), Some(y)) => x == y,
            _ => Arc::ptr_eq(a, b),
        }
    }
    fn equals_metadata(&self, a: &Metadata, value: &Scalar) -> bool {
        a.downcast_ref::<Value>().is_some_and(|a| vstring::value::equals(a, value))
    }
    fn metadata_repr(&self, a: &Metadata) -> String {
        let Some(value) = a.downcast_ref::<Value>() else {
            return "<object>".to_owned();
        };
        match value {
            Value::Int(v) => v.to_string(),
            v => self.repr(&ObjectRef::from(v.clone())).unwrap_or_else(|_| "<object>".to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_are_counted() {
        let o = ObjectRef::from(Value::Str("abc".into()));
        let p = o.clone();
        drop(o);
        assert_eq!(unsafe { Value::from_ref(&p) }, &Value::Str("abc".into()));
        let mut slot = [0u8; 8];
        unsafe {
            p.clone().store(slot.as_mut_ptr());
            assert_eq!(ObjectRef::load(slot.as_ptr()).as_raw(), p.as_raw());
            ObjectRef::NONE.store(slot.as_mut_ptr());
        }
        assert_eq!(slot, [0; 8]);
        let none = ObjectRef::NONE;
        assert_eq!(unsafe { Value::from_ref(&none) }, &Value::None);
    }
}
