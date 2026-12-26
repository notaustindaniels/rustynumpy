//! Indexing while other code changes the arrays in use. Releasing or converting an object, or
//! asking whether it is true, can run anything: positions that were valid before need not be
//! valid afterwards.

use std::cell::RefCell;

use rustynumpy_core::dtype::{DTypeClass, TypeNum};
use rustynumpy_core::index::funcs::{
    ChooseOpts, ClipMode, PutOpts, TakeOpts, choose_with, nonzero, put_with, putmask, take_with,
};
use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopDef, UFunc};
use rustynumpy_core::{DType, Index, NdArray, Result, Scalar};

/// A position that is nowhere near any array.
const FAR: i64 = 1 << 40;

thread_local! {
    /// What happens when the next object is released, converted or asked for its truth.
    static NEXT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

fn interfere() {
    // Objects are also released when a thread ends.
    if let Ok(Some(f)) = NEXT.try_with(RefCell::take) {
        f();
    }
}

/// The default runtime, but with an accident waiting to happen.
struct Hostile;

fn value(o: &ObjectRef) -> &Value {
    // SAFETY: all objects here come from the default runtime.
    unsafe { Value::from_ref(o) }
}

// SAFETY: counting is left to the default runtime.
unsafe impl ObjectRuntime for Hostile {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        interfere();
        unsafe { ValueRuntime.decref(o) }
    }
    fn has_values(&self) -> bool {
        true
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        interfere();
        Ok(!matches!(value(a), Value::Int(v) if v.is_zero()))
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        assert_eq!(dtype, &DType::I64);
        interfere();
        let Value::Int(v) = value(a) else { panic!("an integer") };
        unsafe { (dst as *mut i64).write_unaligned(v.as_i64().unwrap()) };
        Ok(())
    }

    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        ValueRuntime.compare(op, a, b)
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
}

/// An array of the integers from `start`, as objects.
fn objects(start: i64, n: usize) -> NdArray {
    set_runtime(&Hostile);
    let a = NdArray::zeros(n, DType::OBJECT).unwrap();
    for i in 0..n {
        let v: ObjectRef = Value::Int((start + i as i64).into()).into();
        unsafe { v.store(a.ptr_at(&[i]).unwrap()) };
    }
    a
}

fn numbers(a: &NdArray) -> Vec<Option<i64>> {
    let a = a.ravel().unwrap();
    let get = |i: usize| match value(&unsafe { ObjectRef::load(a.ptr_at(&[i]).unwrap()) }) {
        Value::Int(v) => v.as_i64(),
        _ => None,
    };
    (0..a.size()).map(get).collect()
}

/// Positions, all of which become `to` while the next object is in use.
fn positions(values: impl IntoIterator<Item = i64>, to: i64) -> NdArray {
    let a = NdArray::from_vec(values.into_iter().collect::<Vec<i64>>());
    let victim = a.clone();
    NEXT.set(Some(Box::new(move || victim.fill(to).unwrap())));
    a
}

/// Did somebody notice that positions became invalid?
fn assert_noticed(result: Result<()>) {
    assert!(NEXT.take().is_none(), "nothing has happened");
    let error = result.unwrap_err();
    assert!(error.message().starts_with(&format!("index {FAR} is out of bounds")), "{error}");
}

/// Enough positions for several chunks, which are checked one after the other.
fn many() -> Vec<i64> {
    let n = if cfg!(miri) { 520 } else { 2000 };
    (0..n).map(|i| i % 3).collect()
}

#[test]
fn released_objects_change_positions() {
    // One axis, values of the same dtype.
    let a = objects(0, 3);
    let index = positions([0, 1, 2], FAR);
    assert_noticed(a.set_index(&[Index::Array(index)], objects(10, 3)));
    assert_eq!(numbers(&a), [Some(10), Some(1), Some(2)]);

    // Any number of index arrays.
    let a = objects(0, 9).reshape((3, 3)).unwrap();
    let column = NdArray::from_vec(many());
    let row = positions(many(), FAR);
    let index = [Index::Array(row), Index::Array(column)];
    assert_noticed(a.set_index(&index, objects(10, 1)));

    // Whole rows.
    let a = objects(0, 6).reshape((3, 2)).unwrap();
    let row = positions(many(), FAR);
    assert_noticed(a.set_index(&[Index::Array(row)], objects(10, 2)));
}

#[test]
fn converted_objects_change_positions() {
    let values = objects(10, 1);
    let a = NdArray::from_vec(vec![0i64; 6]).reshape((3, 2)).unwrap();
    assert_noticed(a.set_index(&[Index::Array(positions(many(), FAR))], &values));
    let a = NdArray::from_vec(vec![0i64; 3]);
    assert_noticed(a.set_index(&[Index::Array(positions(many(), FAR))], &values));
}

/// `take` and `put` use the positions that they got.
#[test]
fn copies_of_positions() {
    let out = objects(10, 3);
    let opts = |mode| TakeOpts { out: Some(out.clone()), mode, ..Default::default() };
    take_with(&objects(0, 3), positions([2, 0, 1], 0), None, &opts(ClipMode::Clip)).unwrap();
    assert!(NEXT.take().is_none());
    assert_eq!(numbers(&out), [Some(2), Some(0), Some(1)]);

    for mode in [ClipMode::Raise, ClipMode::Wrap, ClipMode::Clip] {
        let a = objects(0, 3);
        let opts = PutOpts { mode, ..Default::default() };
        put_with(&a, positions([2, 0], 1), objects(10, 2), &opts).unwrap();
        assert!(NEXT.take().is_none());
        assert_eq!(numbers(&a), [Some(11), Some(1), Some(10)]);
    }
}

/// Numbers of choices are read one by one.
#[test]
fn choices() {
    let choices = objects(0, 2).reshape((2, 1)).unwrap();
    let opts = ChooseOpts { out: Some(objects(10, 3)), mode: ClipMode::Clip, ..Default::default() };
    let out = choose_with(positions([0, 0, 0], FAR), &choices, &opts).unwrap();
    assert_eq!(numbers(&out), [Some(0), Some(1), Some(1)]);
}

/// Masks may get more true elements than there are values.
#[test]
fn masks() {
    let grown = |mask: &NdArray| {
        let mask = mask.clone();
        NEXT.set(Some(Box::new(move || mask.fill(true).unwrap())));
    };
    let a = objects(0, 6);
    let mask = NdArray::from_vec(vec![true, false, true, false, false, false]);
    grown(&mask);
    a.set_index(&[Index::Array(mask)], objects(10, 2)).unwrap();
    let changed = numbers(&a).iter().filter(|v| **v >= Some(10)).count();
    assert_eq!(changed, 2);

    let a = objects(0, 6);
    let mask = NdArray::from_vec(vec![true, false, true, false, false, false]);
    grown(&mask);
    putmask(&a, &mask, objects(10, 2)).unwrap();
    assert_eq!(numbers(&a)[..2], [Some(10), Some(11)]);
}

#[test]
fn number_of_true_elements_changes() {
    const MESSAGE: &str = "number of non-zero array elements changed during function execution.";
    /// Run `f` after some more questions.
    fn after(calls: usize, f: impl FnOnce() + 'static) {
        NEXT.set(Some(Box::new(move || if calls == 0 { f() } else { after(calls - 1, f) })));
    }
    // All elements change while the last one is counted, from true to false or back.
    for start in [0, 1] {
        let (a, other) = (objects(start, 1), objects(1 - start, 1));
        let a = NdArray::zeros(3, DType::OBJECT).and_then(|all| all.assign(&a).map(|_| all));
        let a = a.unwrap();
        let victim = a.clone();
        after(a.size() - 1, move || victim.assign(&other).unwrap());
        assert_eq!(nonzero(&a).unwrap_err().message(), MESSAGE);
        assert!(NEXT.take().is_none());
    }
}

/// Loops that were added at run time can do what they want, too.
#[test]
fn loops_change_positions() {
    unsafe fn add(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        interfere();
        for i in 0..dims[0] as isize {
            unsafe {
                let at = |k: usize| args[k].offset(steps[k] * i) as *mut i64;
                at(2).write(at(0).read() + at(1).read());
            }
        }
        Ok(())
    }
    let long = DTypeClass::Concrete(TypeNum::Long);
    let row = LoopDef::new([long; 3], add);
    let f = UFunc::new("add", 2, 1, Identity::None, None, vec![row]).unwrap();
    let one = NdArray::from_elem(1i64);

    let a = NdArray::from_vec(vec![0i64; 3]);
    let index = [Index::Array(positions(many(), FAR))];
    assert_noticed(f.at_with(&a, &index, Some(&one)));
    let a = NdArray::from_vec(vec![0i64; 6]).reshape((3, 2)).unwrap();
    let index = [Index::Array(positions(many(), FAR))];
    assert_noticed(f.at_with(&a, &index, Some(&one)));
}
