//! Objects whose operators, conversions and destructors change the array that is being processed.
//!
//! Results are what the operands were when the runtime got them, or anything else that is a
//! valid object; Miri checks that nothing is used after it was released.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use rustynumpy_core::args::{Axis, Casting};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::Nested;
use rustynumpy_core::dtype::{DType, DTypeClass, Metadata, TypeNum};
use rustynumpy_core::dtype_ops::{count_nonzero_run, dtype_ops};
use rustynumpy_core::errstate::{self, ErrState};
use rustynumpy_core::object::value::{Value, ValueRuntime};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFuncOpts, table};
use rustynumpy_core::{Result, Scalar, s, umath};

thread_local! {
    static HOOK: RefCell<Option<Rc<dyn Fn()>>> = const { RefCell::new(None) };
    static RUNNING: Cell<bool> = const { Cell::new(false) };
    /// How often the hook ran.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// What Python code would do at this point.
fn run_hook() {
    if RUNNING.get() {
        return;
    }
    let Some(hook) = HOOK.with_borrow(Clone::clone) else { return };
    RUNNING.set(true);
    CALLS.set(CALLS.get() + 1);
    hook();
    RUNNING.set(false);
}

/// The default runtime, but most calls run the hook, too.
struct Hooked;

// SAFETY: the objects and their references are those of the default runtime.
unsafe impl ObjectRuntime for Hooked {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { ValueRuntime.incref(o) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { ValueRuntime.decref(o) };
        run_hook();
    }
    fn has_values(&self) -> bool {
        true
    }
    fn binary(&self, op: BinOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        run_hook();
        ValueRuntime.binary(op, a, b)
    }
    fn unary(&self, op: UnOp, a: &ObjectRef) -> Result<ObjectRef> {
        run_hook();
        ValueRuntime.unary(op, a)
    }
    fn compare(&self, op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
        run_hook();
        ValueRuntime.compare(op, a, b)
    }
    fn call_method(&self, a: &ObjectRef, name: &str, args: &[&ObjectRef]) -> Result<MethodCall> {
        run_hook();
        ValueRuntime.call_method(a, name, args)
    }
    fn math(&self, f: MathFn, args: &[&ObjectRef]) -> Result<ObjectRef> {
        run_hook();
        ValueRuntime.math(f, args)
    }
    fn get_attr(&self, a: &ObjectRef, name: &str) -> Result<Option<ObjectRef>> {
        run_hook();
        ValueRuntime.get_attr(a, name)
    }
    fn type_name(&self, a: &ObjectRef) -> String {
        ValueRuntime.type_name(a)
    }
    fn is_true(&self, a: &ObjectRef) -> Result<bool> {
        run_hook();
        ValueRuntime.is_true(a)
    }
    fn hash(&self, a: &ObjectRef) -> Result<i64> {
        ValueRuntime.hash(a)
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        run_hook();
        ValueRuntime.repr(a)
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        run_hook();
        ValueRuntime.str(a)
    }
    fn from_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        ValueRuntime.from_scalar(value)
    }
    fn from_numpy_scalar(&self, value: &Scalar) -> Result<ObjectRef> {
        ValueRuntime.from_numpy_scalar(value)
    }
    fn from_array(&self, array: &NdArray) -> Result<ObjectRef> {
        ValueRuntime.from_array(array)
    }
    fn as_array(&self, a: &ObjectRef) -> Option<NdArray> {
        ValueRuntime.as_array(a)
    }
    fn sequence(&self, items: Vec<ObjectRef>, is_tuple: bool) -> Result<ObjectRef> {
        ValueRuntime.sequence(items, is_tuple)
    }
    fn items(&self, a: &ObjectRef) -> Result<Option<Vec<ObjectRef>>> {
        run_hook();
        ValueRuntime.items(a)
    }
    fn nested(&self, a: &ObjectRef) -> Result<Nested> {
        run_hook();
        ValueRuntime.nested(a)
    }
    unsafe fn load(&self, dtype: &DType, src: *const u8) -> Result<ObjectRef> {
        let object = unsafe { ValueRuntime.load(dtype, src) };
        run_hook();
        object
    }
    unsafe fn store(&self, a: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
        run_hook();
        unsafe { ValueRuntime.store(a, dtype, dst) }
    }
    fn discover_dtype(&self, a: &ObjectRef, to: DTypeClass) -> Result<DType> {
        run_hook();
        ValueRuntime.discover_dtype(a, to)
    }
    fn same_metadata(&self, a: &Metadata, b: &Metadata) -> bool {
        ValueRuntime.same_metadata(a, b)
    }
}

static RUNTIME: Hooked = Hooked;

fn install() {
    set_runtime(&RUNTIME);
}

fn number(v: i64) -> ObjectRef {
    Value::Int(v.into()).into()
}

/// `n` integers that are not in one block of memory with anything else.
fn integers(n: i64) -> NdArray {
    let a = NdArray::zeros(n as usize, DType::OBJECT).unwrap();
    for i in 0..n {
        a.set(&[i as usize], number(i + 1)).unwrap();
    }
    a
}

/// `f(&a, &b)` while every call into the runtime replaces all elements of both arrays: by new
/// numbers, by `None`, and by texts.
fn while_changing<R>(n: i64, f: impl Fn(&NdArray, &NdArray) -> Result<R>) {
    install();
    type Make = fn(usize) -> ObjectRef;
    let values: [Make; 3] = [
        |i| number(1000 + i as i64),
        |_| ObjectRef::NONE,
        |i| Value::Str(format!("text {i}")).into(),
    ];
    for (kind, make) in values.into_iter().enumerate() {
        let every = if kind == 1 { 2 } else { 1 };
        let wide = integers(2 * n);
        // The second one is not contiguous, and next to objects that are not part of the
        // operation.
        for (layout, a) in [integers(n), wide.i(s![..;2]).unwrap()].into_iter().enumerate() {
            if cfg!(miri) && kind != 2 * layout {
                continue;
            }
            let b = integers(n);
            let victims = [a.clone(), b.clone()];
            let count = Cell::new(0);
            let hook = move || {
                count.set(count.get() + 1);
                for victim in victims.iter().filter(|_| count.get() % every == 0) {
                    for i in 0..victim.size() {
                        victim.set(&[i], make(i)).unwrap();
                    }
                }
            };
            CALLS.set(0);
            HOOK.set(Some(Rc::new(hook)));
            // An error is as good as a result: what matters is that all objects are valid.
            let result = f(&a, &b);
            drop(HOOK.take());
            assert!(CALLS.get() > 0, "the hook never ran");
            drop(result);
            for array in [&a, &b, &wide] {
                look_at(array);
            }
        }
    }
}

/// Use every element.
fn look_at(a: &NdArray) {
    for i in 0..a.size() {
        let Scalar::Object(object) = a.item_at(&[i as isize]).unwrap() else { panic!() };
        assert!(!ValueRuntime.repr(&object).unwrap().is_empty());
    }
}

fn into(out: &NdArray) -> UFuncOpts {
    UFuncOpts {
        out: [Some(out.clone())].into_iter().collect(),
        casting: Casting::Unsafe,
        ..Default::default()
    }
}

#[test]
fn elementwise_calls() {
    let ufuncs = [&table::ADD, &table::LCM, &table::EQUAL, &table::MAXIMUM, &table::GCD];
    for ufunc in ufuncs.into_iter().take(if cfg!(miri) { 2 } else { 5 }) {
        while_changing(3, |a, b| ufunc.call([a.into(), b.into()]));
        // The results replace the operands, whose release runs the hook.
        while_changing(3, |a, b| ufunc.call_with(&[a.into(), b.into()], &into(a)));
        while_changing(3, |a, _| {
            ufunc.call_with(&[a.i(s![..2])?.into(), 2i64.into()], &into(&a.i(s![1..])?))
        });
    }
    for ufunc in [&table::NEGATIVE, &table::SIGN, &table::FLOOR, &table::LOGICAL_NOT] {
        while_changing(3, |a, _| ufunc.call_with(&[a.into()], &into(a)));
    }
    while_changing(2, |a, _| umath::sqrt(a));
}

#[test]
fn calls_with_casts_and_masks() {
    let numbers = NdArray::from_vec(vec![1.5, 2.5, 3.5]);
    while_changing(3, |a, _| table::ADD.call([a.into(), (&numbers).into()]));
    while_changing(3, |a, b| {
        let mask = NdArray::from_vec(vec![true, false, true]);
        let opts = UFuncOpts { mask: Some(mask), ..into(a) };
        table::MULTIPLY.call_with(&[(&numbers).into(), b.into()], &opts)
    });
    while_changing(3, |a, b| {
        let out = NdArray::zeros(3, DType::F64)?;
        table::ADD.call_with(&[a.into(), b.into()], &into(&out))
    });
    // More than one buffer.
    while_changing(if cfg!(miri) { 17 } else { 20 }, |a, _| {
        let n = a.size();
        let state = ErrState { bufsize: 16, ..errstate::current()? };
        let numbers = NdArray::zeros(n, DType::I32)?;
        errstate::with(state, || table::ADD.call_with(&[a.into(), (&numbers).into()], &into(a)))
    });
}

#[test]
fn reductions() {
    let ufuncs = [&table::ADD, &table::MINIMUM, &table::LOGICAL_OR];
    for ufunc in ufuncs.into_iter().take(if cfg!(miri) { 1 } else { 3 }) {
        while_changing(4, |a, _| ufunc.reduce(a, 0));
        while_changing(4, |a, _| {
            let first = a.i(s![..1])?.reshape(())?;
            let initial = Initial::Value(5i64.into());
            let opts =
                ReduceOpts { out: Some(first), initial, axis: Axis::None, ..Default::default() };
            ufunc.reduce_with(a, &opts)
        });
        while_changing(4, |a, _| {
            let opts = AccumulateOpts { out: Some(a.clone()), ..Default::default() };
            ufunc.accumulate_with(a, &opts)
        });
        while_changing(4, |a, _| {
            let opts = AccumulateOpts { out: Some(a.i(s![..2])?), ..Default::default() };
            ufunc.reduceat_with(a, &NdArray::from_vec(vec![0i64, 2]), &opts)
        });
        while_changing(2, |a, b| ufunc.outer(a, b));
    }
    while_changing(4, |a, _| {
        let table = a.reshape([2, 2])?;
        let opts = ReduceOpts { axis: Axis::One(1), ..Default::default() };
        table::ADD.reduce_with(&table, &opts)
    });
}

#[test]
fn conversions() {
    let dtypes = [DType::STR0, DType::F64, DType::I8, DType::BOOL, DType::C128, DType::bytes(4)];
    for dtype in dtypes.into_iter().take(if cfg!(miri) { 2 } else { 6 }) {
        while_changing(3, |a, _| a.astype(&dtype));
    }
    let numbers = NdArray::from_vec(vec![1.5, 2.5, 3.5]);
    // The old elements are released while the array is written.
    while_changing(3, |a, _| a.assign(&numbers));
    while_changing(3, |a, b| a.assign(b));
    while_changing(3, |a, _| a.i(s![1..])?.assign(&a.i(s![..2])?));
    while_changing(3, |a, _| a.fill(7i64));
    while_changing(3, |a, _| a.set_i(s![1..], vec![1i64, 2]));
    while_changing(3, |a, _| {
        let field = |name: &str, dtype, offset| rustynumpy_core::dtype::Field {
            name: name.into(),
            title: None,
            dtype,
            offset,
        };
        let fields = vec![field("x", DType::I32, 0), field("y", DType::OBJECT, 8)];
        let dtype = DType::structured(fields, 16, 8, true)?;
        let records = a.astype(&dtype)?;
        records.astype(DType::OBJECT)
    });
}

/// Objects next to a number, not aligned, while their release runs code.
#[test]
fn elements_of_structures() {
    install();
    let dtype = DType::from_text("i1,O,(2,)O", false).unwrap();
    let a = NdArray::zeros(3, &dtype).unwrap();
    let field = |name: &str| a.field_view(name).unwrap();
    let (one, two) = (field("f1"), field("f2"));
    two.fill("old").unwrap();
    one.fill("old").unwrap();
    let victims = (one.clone(), two.clone());
    let hook = move || {
        for i in 0..3 {
            victims.0.set(&[i], number(i as i64)).unwrap();
            victims.1.set(&[i, 1], number(-(i as i64))).unwrap();
        }
    };
    HOOK.set(Some(Rc::new(hook)));
    let b = a.copy().unwrap();
    a.assign(&b).unwrap();
    a.i(s![1..]).unwrap().assign(&a.i(s![..2]).unwrap()).unwrap();
    one.assign(&NdArray::from_vec(vec![1i64, 2, 3])).unwrap();
    table::ADD.call_with(&[(&one).into(), (&one).into()], &into(&one)).ok();
    a.fill(b.i(0).unwrap()).unwrap();
    let doubled = a.i(0).unwrap().astype(DType::OBJECT);
    drop((a, b, one, two, doubled));
    drop(HOOK.take());
    assert_eq!(dtype.num(), TypeNum::Void);
}

/// Printing, truth and search look at one element after the other.
#[test]
fn elements_that_are_looked_at() {
    while_changing(3, |a, _| rustynumpy_core::printing::array_repr(a));
    while_changing(3, |a, _| {
        let (dtype, argmax) = (a.dtype(), dtype_ops(a.dtype()).argmax.expect("objects have it"));
        // SAFETY: the pointer, the stride and the length are those of the array.
        unsafe { argmax(dtype, a.data_ptr(), a.strides()[0], a.size()) }
    });
    while_changing(3, |a, _| {
        // SAFETY: as above.
        unsafe { count_nonzero_run(a.dtype(), a.data_ptr(), a.strides()[0], a.size()) }
    });
    while_changing(3, |a, b| umath::less(a, b));
    while_changing(3, |a, b| a.rich_compare(&b.into(), CmpOp::Eq));
}
