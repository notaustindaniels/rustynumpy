//! Products of objects, with a runtime that writes formulas instead of calculating: which
//! operations NumPy does in which order.

use std::cell::RefCell;

use rustynumpy_core::linear::einsum::einsum;
use rustynumpy_core::linear::products::*;
use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::{DType, NdArray, Result, Scalar};
use rustynumpy_testkit::raw::{Checker, Value as Json, records};

thread_local! {
    static SUMS: RefCell<Vec<String>> = const { RefCell::new(vec![]) };
}

/// Shares the objects of the default runtime.
struct Formulas;

fn text(o: &ObjectRef) -> String {
    // SAFETY: all objects here come from the default runtime.
    match unsafe { Value::from_ref(o) } {
        Value::Str(s) => s.to_string(),
        Value::Int(i) => i.as_i64().unwrap().to_string(),
        Value::None => "None".to_owned(),
        other => panic!("unexpected object {other:?}"),
    }
}

fn formula(text: String) -> ObjectRef {
    Value::Str(text).into()
}

// SAFETY: counting is left to the default runtime.
unsafe impl ObjectRuntime for Formulas {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { ValueRuntime.decref(o) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        let (a, b) = (text(a), text(b));
        Ok(match op {
            BinOp::Mul => formula(format!("{a}{b}")),
            BinOp::Add => {
                SUMS.with_borrow_mut(|sums| sums.push(format!("{a}+{b}")));
                formula(format!("({a}+{b})"))
            }
            _ => panic!("no part of a product"),
        })
    }
    fn call_method(&self, a: &ObjectRef, name: &str, _: &[&ObjectRef]) -> Result<MethodCall> {
        assert_eq!(name, "conjugate");
        Ok(MethodCall::Returned(formula(text(a) + "'")))
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.compare(op, a, b)
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        ValueRuntime.is_true(a)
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
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.unary(op, a)
    }
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        ValueRuntime.math(f, args)
    }
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        ValueRuntime.get_attr(a, name)
    }
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        match value {
            Scalar::I64(x) => Ok(Value::Int((*x).into()).into()),
            other => ValueRuntime.from_scalar(other),
        }
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        unsafe { ValueRuntime.load(dtype, src) }
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        unsafe { ValueRuntime.store(a, dtype, dst) }
    }
}

/// The addresses of all elements in C order.
fn elements(a: &NdArray) -> Vec<*mut u8> {
    let flat = a.reshape(-1).unwrap();
    (0..a.size()).map(|i| flat.ptr_at(&[i]).unwrap()).collect()
}

fn letters(first: u8, shape: &Json) -> NdArray {
    let shape: Vec<usize> =
        shape.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
    let a = NdArray::zeros(shape, DType::OBJECT).unwrap();
    for (letter, element) in (first..).zip(elements(&a)) {
        // SAFETY: the array owns this element.
        unsafe { formula(char::from(letter).to_string()).store(element) };
    }
    a
}

#[test]
#[cfg_attr(miri, ignore)]
fn operations_on_objects() {
    set_runtime(&Formulas);
    let mut c = Checker::new("linear_calls");
    for r in records(env!("CARGO_MANIFEST_DIR"), "linear_calls") {
        let (a, b) = (letters(b'a', &r["a"]), letters(b'm', &r["b"]));
        let mode = r["mode"].as_str().map(|mode| mode.parse().unwrap());
        let opts = CorrelateOpts { mode, ..Default::default() };
        SUMS.take();
        let result = match r["op"].as_str().unwrap() {
            "dot" => a.dot(&b),
            "inner" => inner(&a, &b),
            "vdot" => vdot(&a, &b),
            "tensordot" => tensordot(&a, &b, 2),
            "correlate" => correlate_with(&a, &b, &opts),
            "convolve" => convolve_with(&a, &b, &opts),
            "correlate_old" => correlate_unconjugated(&a, &b, mode.unwrap()),
            op => panic!("unknown operation {op}"),
        };
        let result = result.unwrap();
        // SAFETY: these are elements of the result.
        let got = elements(&result).into_iter().map(|p| text(&unsafe { ObjectRef::load(p) }));
        let got: Json = got.collect::<Vec<String>>().into();
        c.check(got == r["result"], || format!("{r}: result {got}"));
        let shape: Json = result.shape().to_vec().into();
        c.check(shape == r["shape"], || format!("{r}: shape {shape}"));
        let sums: Json = SUMS.take().into();
        c.check(sums == r["sums"], || format!("{r}: sums {sums}"));
    }
    c.finish();
}

#[test]
#[cfg_attr(miri, ignore)]
fn einsum_of_objects() {
    set_runtime(&Formulas);
    let mut c = Checker::new("einsum_calls");
    for r in records(env!("CARGO_MANIFEST_DIR"), "einsum_calls") {
        let shapes = r["shapes"].as_array().unwrap();
        let operands: Vec<_> =
            shapes.iter().zip(b"amsw").map(|(shape, first)| letters(*first, shape)).collect();
        SUMS.take();
        let result = einsum(r["subscripts"].as_str().unwrap(), &operands).unwrap();
        // SAFETY: these are elements of the result.
        let got = elements(&result).into_iter().map(|p| text(&unsafe { ObjectRef::load(p) }));
        let got: Json = got.collect::<Vec<String>>().into();
        c.check(got == r["result"], || format!("{r}: result {got}"));
        let shape: Json = result.shape().to_vec().into();
        c.check(shape == r["shape"], || format!("{r}: shape {shape}"));
        let sums: Json = SUMS.take().into();
        c.check(sums == r["sums"], || format!("{r}: sums {sums}"));
    }
    c.finish();
}

/// A few products without a file, for Miri: no reference is lost or released twice.
#[test]
fn references_to_objects() {
    set_runtime(&Formulas);
    let shape = |n: &[usize]| Json::from(n.to_vec());
    let texts = |a: &NdArray| {
        // SAFETY: these are elements of the array.
        let texts = elements(a).into_iter().map(|p| text(&unsafe { ObjectRef::load(p) }));
        texts.collect::<Vec<_>>()
    };
    let (a, b) = (letters(b'a', &shape(&[2, 2])), letters(b'm', &shape(&[2])));
    assert_eq!(texts(&a.dot(&b).unwrap()), ["(am+bn)", "(cm+dn)"]);
    assert_eq!(texts(&vdot(&b, &b).unwrap()), ["(m'm+n'n)"]);
    assert_eq!(texts(&convolve(&b, &b).unwrap()), ["mm", "(mn+nm)", "nn"]);
    assert_eq!(texts(&einsum("ij,j->i", [&a, &b]).unwrap()), ["((0+am)+bn)", "((0+cm)+dn)"]);
    // The result replaces an operand.
    let out = DotOpts { out: Some(a.clone()), ..Default::default() };
    dot_with(&a, &a, &out).unwrap();
    assert_eq!(texts(&a), ["(aa+bc)", "(ab+bd)", "(ca+dc)", "(cb+dd)"]);
}
