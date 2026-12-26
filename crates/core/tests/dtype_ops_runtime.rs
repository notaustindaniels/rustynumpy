//! Element operations on objects, with a runtime that writes down how it is called and
//! that can interfere with the array: which methods NumPy calls in which order, memory
//! without an object, and operands that disappear from the array.

#[path = "dtype_ops/replay.rs"]
mod replay;

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::sync::Arc;

use rustynumpy_core::dtype_ops::{ArgFn, dtype_ops, elements_equal};
use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::{DType, NdArray, Result, Scalar, err};
use rustynumpy_testkit::golden;
use rustynumpy_testkit::raw::{Checker, Value as Json, records};

thread_local! {
    static CALLS: RefCell<Vec<(&'static str, Vec<i64>)>> = const { RefCell::new(vec![]) };
    static NULL_IS_NONE: Cell<bool> = const { Cell::new(true) };
    /// An array to empty in the middle of the next comparison or truth test.
    static VICTIM: RefCell<Option<NdArray>> = const { RefCell::new(None) };
}

/// Shares the objects of the default runtime, and compares them like Python.
struct Watched;

fn value(o: &ObjectRef) -> &Value {
    // SAFETY: all objects here come from the default runtime.
    unsafe { Value::from_ref(o) }
}

/// Order of two values, or `None` if they have none.
fn order(a: &Value, b: &Value) -> Option<Option<Ordering>> {
    let number = |v: &Value| match v {
        Value::Bool(b) => Some(*b as i64 as f64),
        Value::Int(i) => i.to_f64().ok(),
        Value::Float(x) => Some(*x),
        _ => None,
    };
    let sequence = |a: &[Value], b: &[Value]| match a.iter().zip(b).find(|(x, y)| x != y) {
        Some((x, y)) => order(x, y),
        None => Some(Some(a.len().cmp(&b.len()))),
    };
    match (a, b) {
        (Value::Str(a), Value::Str(b)) => Some(Some(a.cmp(b))),
        (Value::Bytes(a), Value::Bytes(b)) => Some(Some(a.cmp(b))),
        (Value::Tuple(a), Value::Tuple(b)) | (Value::List(a), Value::List(b)) => sequence(a, b),
        _ => Some(number(a)?.partial_cmp(&number(b)?)),
    }
}

fn record(name: &'static str, operands: &[&ObjectRef]) {
    let int = |o: &&ObjectRef| match value(o) {
        Value::Int(i) => i.as_i64().unwrap_or(0),
        _ => 0,
    };
    CALLS.with_borrow_mut(|calls| calls.push((name, operands.iter().map(int).collect())));
}

/// Release all elements of the victim: the operands must survive that.
fn interfere() {
    if let Some(a) = VICTIM.take() {
        for i in 0..a.size() {
            unsafe { ObjectRef::NONE.store(a.ptr_at(&[i]).unwrap()) };
        }
    }
}

// SAFETY: counting is left to the default runtime.
unsafe impl ObjectRuntime for Watched {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { ValueRuntime.decref(o) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        let name = match op {
            CmpOp::Lt => "<",
            CmpOp::Gt => ">",
            CmpOp::Eq => "==",
            _ => unreachable!("not used by element operations"),
        };
        record(name, &[a, b]);
        interfere();
        let (x, y) = (value(a), value(b));
        let result = match (op, order(x, y)) {
            (CmpOp::Eq, None) => x == y,
            (CmpOp::Eq, Some(o)) => o == Some(Ordering::Equal),
            (CmpOp::Lt, Some(o)) => o == Some(Ordering::Less),
            (_, Some(o)) => o == Some(Ordering::Greater),
            (_, None) => {
                let (s, t) = (self.type_name(a), self.type_name(b));
                return Err(err!(
                    Type,
                    "'{name}' not supported between instances of '{s}' and '{t}'"
                ));
            }
        };
        Ok(Value::Bool(result).into())
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        if let Value::Bool(b) = value(a) {
            return Ok(*b);
        }
        record("bool", &[a]);
        interfere();
        Ok(match value(a) {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => !i.is_zero(),
            Value::Float(x) => *x != 0.0,
            Value::Complex(z) => z.re != 0.0 || z.im != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Bytes(s) => !s.is_empty(),
            Value::Tuple(v) | Value::List(v) => !v.is_empty(),
            other => panic!("unexpected object {other:?}"),
        })
    }
    fn null_is_none(&self) -> bool {
        NULL_IS_NONE.get()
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

fn watch() {
    set_runtime(&Watched);
}

fn array(values: impl IntoIterator<Item = ObjectRef>) -> NdArray {
    let values: Vec<ObjectRef> = values.into_iter().collect();
    let a = NdArray::zeros(values.len(), DType::OBJECT).unwrap();
    for (i, v) in values.into_iter().enumerate() {
        unsafe { v.store(a.ptr_at(&[i]).unwrap()) };
    }
    a
}

fn int(v: i64) -> ObjectRef {
    Value::Int(v.into()).into()
}

fn arg(f: Option<ArgFn>, a: &NdArray) -> Result<usize> {
    unsafe { f.unwrap()(a.dtype(), a.data_ptr(), a.strides()[0], a.size()) }
}

/// Every operation makes the calls that NumPy makes.
#[test]
#[cfg_attr(miri, ignore)]
fn calls_match_numpy() {
    watch();
    NULL_IS_NONE.set(false);
    let mut c = Checker::new("dtype_ops_calls");
    for r in records(env!("CARGO_MANIFEST_DIR"), "dtype_ops_calls") {
        let values = r["values"].as_array().unwrap();
        let a = array(values.iter().map(|v| v.as_i64().map_or(ObjectRef::NONE, int)));
        let (ops, dtype) = (dtype_ops(a.dtype()), a.dtype());
        let p = |i: usize| a.ptr_at(&[i]).unwrap() as *const u8;
        CALLS.take();
        let result: Json = unsafe {
            match r["op"].as_str().unwrap() {
                "compare" => (ops.compare.unwrap()(dtype, p(0), p(1)).unwrap() as i8).into(),
                "equal" => elements_equal(dtype, p(0), p(1)).unwrap().into(),
                "nonzero" => {
                    let truth = |i| ops.nonzero.unwrap()(dtype, p(i)).unwrap();
                    (0..a.size()).map(truth).collect::<Vec<bool>>().into()
                }
                "argmax" => arg(ops.argmax, &a).unwrap().into(),
                "argmin" => arg(ops.argmin, &a).unwrap().into(),
                op => panic!("unknown operation {op}"),
            }
        };
        let expected: Vec<(&str, Vec<i64>)> = r["calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| {
                let call = call.as_array().unwrap();
                let operands = call[1..].iter().map(|v| v.as_i64().unwrap()).collect();
                (call[0].as_str().unwrap(), operands)
            })
            .collect();
        let calls = CALLS.take();
        c.check(result == r["result"], || format!("{r}: result {result}"));
        c.check(calls == expected, || format!("{r}: calls {calls:?}"));
    }
    c.finish();
}

/// The recorded cases for objects, which the default runtime has to pass as well.
#[test]
#[cfg_attr(miri, ignore)]
fn objects_match_numpy() {
    watch();
    golden!("dtype_ops_object").run(replay::answer);
}

/// A comparison may drop the elements it compares from the array.
#[test]
fn operands_survive_the_comparison() {
    watch();
    let fresh = || {
        let objects: Vec<Arc<Value>> =
            [2, 5, 3].into_iter().map(|v| Arc::new(Value::Int(i64::into(v)))).collect();
        let refs = objects
            .iter()
            .map(|o| unsafe { ObjectRef::from_owned(Arc::into_raw(o.clone()) as RawObject) });
        let a = array(refs);
        VICTIM.set(Some(a.clone()));
        (a, objects)
    };
    let released = |objects: &[Arc<Value>]| objects.iter().all(|o| Arc::strong_count(o) == 1);

    let (a, objects) = fresh();
    let (ops, dtype) = (dtype_ops(a.dtype()), a.dtype());
    let (p, q) = (a.ptr_at(&[0]).unwrap(), a.ptr_at(&[1]).unwrap());
    let order = unsafe { ops.compare.unwrap()(dtype, q, p) }.unwrap();
    assert_eq!(order, Ordering::Greater);
    assert!(released(&objects));

    let (a, objects) = fresh();
    assert!(unsafe { ops.nonzero.unwrap()(dtype, a.data_ptr()) }.unwrap());
    assert!(released(&objects));

    // After 5 > 2 the third element is `None`, which has no order.
    let (a, objects) = fresh();
    let error = arg(ops.argmax, &a).unwrap_err();
    assert_eq!(error.message(), "'>' not supported between instances of 'NoneType' and 'int'");
    assert!(released(&objects));
    // Not if null is only memory without an object.
    NULL_IS_NONE.set(false);
    let (a, objects) = fresh();
    assert_eq!(arg(ops.argmax, &a).unwrap(), 1);
    assert!(released(&objects));
    NULL_IS_NONE.set(true);
}
