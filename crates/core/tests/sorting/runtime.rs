//! Objects that are ordered like those of Python, or in ways that no sensible program does.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;

use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::{DType, NdArray, Result, Scalar, err};

/// What to do instead of comparing two objects.
type Hook = Box<dyn FnMut(CmpOp, &ObjectRef, &ObjectRef) -> Result<bool>>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    /// References taken minus references given back on this thread.
    static REFERENCES: Cell<i64> = const { Cell::new(0) };
}

pub fn references() -> i64 {
    REFERENCES.get()
}

/// Run `f` while `hook` answers all comparisons of this thread.
pub fn with_hook<R>(
    hook: impl FnMut(CmpOp, &ObjectRef, &ObjectRef) -> Result<bool> + 'static,
    f: impl FnOnce() -> R,
) -> R {
    HOOK.set(Some(Box::new(hook)));
    let result = f();
    HOOK.set(None);
    result
}

pub fn value(o: &ObjectRef) -> &Value {
    // SAFETY: all objects here come from the default runtime.
    unsafe { Value::from_ref(o) }
}

/// Order of two values: `None` if they have none, `Some(None)` if they are unordered numbers.
fn order(a: &Value, b: &Value) -> Option<Option<Ordering>> {
    let number = |v: &Value| match v {
        Value::Bool(b) => Some(*b as i64 as f64),
        Value::Int(i) => i.to_f64().ok(),
        Value::Float(x) => Some(*x),
        _ => None,
    };
    match (a, b) {
        (Value::Str(a), Value::Str(b)) => Some(Some(a.cmp(b))),
        (Value::Bytes(a), Value::Bytes(b)) => Some(Some(a.cmp(b))),
        (Value::Tuple(a), Value::Tuple(b)) => match a.iter().zip(b).find(|(x, y)| x != y) {
            Some((x, y)) => order(x, y),
            None => Some(Some(a.len().cmp(&b.len()))),
        },
        _ => Some(number(a)?.partial_cmp(&number(b)?)),
    }
}

pub fn python_order(op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<bool> {
    let (sign, wanted) = match op {
        CmpOp::Lt => ("<", Ordering::Less),
        CmpOp::Gt => (">", Ordering::Greater),
        _ => unreachable!("sorting asks for < and > only"),
    };
    match order(value(a), value(b)) {
        Some(order) => Ok(order == Some(wanted)),
        None => {
            let (s, t) = (ValueRuntime.type_name(a), ValueRuntime.type_name(b));
            Err(err!(Type, "'{sign}' not supported between instances of '{s}' and '{t}'"))
        }
    }
}

struct Ordered;

// SAFETY: the objects and their references are those of the default runtime.
unsafe impl ObjectRuntime for Ordered {
    unsafe fn incref(&self, o: RawObject) {
        REFERENCES.set(REFERENCES.get() + 1);
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        REFERENCES.set(REFERENCES.get() - 1);
        unsafe { ValueRuntime.decref(o) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        // The hook may compare something itself.
        let hook = HOOK.take();
        let result = match hook {
            Some(mut hook) => {
                let result = hook(op, a, b);
                HOOK.set(Some(hook));
                result
            }
            None => python_order(op, a, b),
        };
        Ok(bool_object(result?))
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        Ok(*value(a) == Value::Bool(true))
    }

    fn type_name(&self, a: &ObjectRef) -> String {
        ValueRuntime.type_name(a)
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        ValueRuntime.repr(a)
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        ValueRuntime.str(a)
    }
    fn hash(&self, a: &ObjectRef) -> Result<i64> {
        ValueRuntime.hash(a)
    }
    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.binary(op, a, b)
    }
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.unary(op, a)
    }
    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall> {
        ValueRuntime.call_method(a, name, args)
    }
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        ValueRuntime.math(f, args)
    }
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        ValueRuntime.get_attr(a, name)
    }
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        ValueRuntime.from_scalar(value)
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        unsafe { ValueRuntime.load(dtype, src) }
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        unsafe { ValueRuntime.store(a, dtype, dst) }
    }
}

/// A new object; its first reference counts.
fn object(v: Value) -> ObjectRef {
    REFERENCES.set(REFERENCES.get() + 1);
    v.into()
}

fn bool_object(v: bool) -> ObjectRef {
    object(Value::Bool(v))
}

pub fn install() {
    set_runtime(&Ordered);
}

/// Array of integer objects.
pub fn integers(values: impl IntoIterator<Item = i64>) -> NdArray {
    install();
    let values: Vec<i64> = values.into_iter().collect();
    let a = NdArray::zeros(values.len(), DType::OBJECT).unwrap();
    for (i, v) in values.into_iter().enumerate() {
        // SAFETY: the element exists.
        unsafe { object(Value::Int(v.into())).store(a.ptr_at(&[i]).unwrap()) };
    }
    a
}

/// The integers in an array of [`integers`]; `None` reads as -1.
pub fn to_integers(a: &NdArray) -> Vec<i64> {
    (0..a.size())
        // SAFETY: the element exists.
        .map(|i| match value(&unsafe { ObjectRef::load(a.ptr_at(&[i]).unwrap()) }) {
            Value::Int(v) => v.as_i64().unwrap(),
            Value::None => -1,
            v => panic!("unexpected {v:?}"),
        })
        .collect()
}
