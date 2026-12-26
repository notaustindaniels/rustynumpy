//! Values do not become objects of a runtime that has objects of its own.

use rustynumpy_core::dtype::DType;
use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::{Result, Scalar};

struct Foreign;

// SAFETY: its only objects are pointers that nobody follows.
unsafe impl ObjectRuntime for Foreign {
    unsafe fn incref(&self, _: RawObject) {}
    unsafe fn decref(&self, _: RawObject) {}
    fn binary(&self, _: BinOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        unimplemented!()
    }
    fn unary(&self, _: UnOp, _: &ObjectRef) -> Result<ObjectRef> {
        unimplemented!()
    }
    fn compare(&self, _: CmpOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        unimplemented!()
    }
    fn call_method(&self, _: &ObjectRef, _: &str, _: &[&ObjectRef]) -> Result<MethodCall> {
        unimplemented!()
    }
    fn math(&self, _: MathFn, _: &[&ObjectRef]) -> Result<ObjectRef> {
        unimplemented!()
    }
    fn get_attr(&self, _: &ObjectRef, _: &str) -> Result<Option<ObjectRef>> {
        unimplemented!()
    }
    fn type_name(&self, _: &ObjectRef) -> String {
        unimplemented!()
    }
    fn is_true(&self, _: &ObjectRef) -> Result<bool> {
        unimplemented!()
    }
    fn hash(&self, _: &ObjectRef) -> Result<i64> {
        unimplemented!()
    }
    fn repr(&self, _: &ObjectRef) -> Result<String> {
        unimplemented!()
    }
    fn str(&self, _: &ObjectRef) -> Result<String> {
        unimplemented!()
    }
    fn from_scalar(&self, _: &Scalar) -> Result<ObjectRef> {
        unimplemented!()
    }
    unsafe fn load(&self, _: &DType, _: *const u8) -> Result<ObjectRef> {
        unimplemented!()
    }
    unsafe fn store(&self, _: &ObjectRef, _: &DType, _: *mut u8) -> Result<()> {
        unimplemented!()
    }
}

#[test]
fn values_need_their_runtime() {
    static OBJECT: u64 = 0;
    assert!(set_runtime(&Foreign));
    assert!(std::panic::catch_unwind(|| ObjectRef::from(Value::Int(1.into()))).is_err());
    // SAFETY: `Foreign` takes any pointer.
    let foreign = unsafe { ObjectRef::from_owned((&raw const OBJECT).cast_mut().cast()) };
    let text = std::panic::catch_unwind(|| ValueRuntime.type_name(&foreign));
    assert!(text.is_err(), "a foreign object was read as a value");
}
