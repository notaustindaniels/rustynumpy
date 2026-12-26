//! `frompyfunc`, against `tools/golden/gen_ufunc_pyfunc.py`.

use std::sync::Arc;

use rustynumpy_core::args::{Axis, Casting};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::Value as Object;
use rustynumpy_core::ufunc::{
    AccumulateOpts, FromPyFuncOpts, Identity, ObjectFn, ObjectIdentity, Objects, UFunc, UFuncOpts,
    frompyfunc_with,
};
use rustynumpy_core::{DType, NdArray, bail};
use rustynumpy_testkit::{Arg, Case, Value, golden};

fn value(object: &ObjectRef) -> Object {
    // SAFETY: all objects of these tests belong to the default runtime.
    unsafe { Object::from_ref(object) }.clone()
}

fn pair(a: &ObjectRef, b: &ObjectRef) -> ObjectRef {
    Object::Tuple(vec![value(a), value(b)]).into()
}

/// The function of that name, and its numbers of inputs and outputs.
fn function(name: &str) -> (ObjectFn, usize, usize) {
    fn new(f: impl Fn(&[ObjectRef]) -> Result<Objects> + Send + Sync + 'static) -> ObjectFn {
        Arc::new(f)
    }
    let one = |object| Objects::from_iter([object]);
    let swap = |x: &[ObjectRef]| Ok(Objects::from_iter([x[1].clone(), x[0].clone()]));
    match name {
        "pair" => (new(move |x| Ok(one(pair(&x[0], &x[1])))), 2, 1),
        "swap" => (new(swap), 2, 2),
        "triple" => (new(swap), 2, 3),
        "nothing" => (new(|_| Ok(Objects::new())), 1, 0),
        "something" => (new(move |x| Ok(one(x[0].clone()))), 1, 0),
        "wrap" => (new(move |x| Ok(one(Object::Tuple(vec![value(&x[0])]).into()))), 1, 1),
        "constant" => (new(move |_| Ok(one(Object::Int(7.into()).into()))), 0, 1),
        "no_nines" => {
            let f = move |x: &[ObjectRef]| {
                if matches!(value(&x[1]), Object::Int(n) if n.to_string() == "9") {
                    bail!(Value, "nine");
                }
                Ok(one(pair(&x[0], &x[1])))
            };
            (new(f), 2, 1)
        }
        other => panic!("no function {other}"),
    }
}

/// What Python calls that function.
fn python_name(name: &str) -> Option<String> {
    Some(match name {
        "nothing" | "something" | "wrap" | "constant" => "<lambda>".into(),
        "triple" => "pair".into(),
        name => name.into(),
    })
}

/// The ufunc for `function[ identity]`.
fn ufunc(text: &str) -> UFunc {
    let (name, identity) = text.split_once(' ').unwrap_or((text, ""));
    let identity = match identity {
        "" => ObjectIdentity::Missing,
        "unordered" => ObjectIdentity::None,
        "start" => ObjectIdentity::Value(Arc::new(|| Object::Str("start".into()).into())),
        "zero" => ObjectIdentity::Value(Arc::new(|| Object::Int(0.into()).into())),
        other => panic!("no identity {other}"),
    };
    let (func, nin, nout) = function(name);
    let opts = FromPyFuncOpts { name: python_name(name), identity, ..Default::default() };
    frompyfunc_with(func, nin, nout, &opts).unwrap()
}

fn call(case: &Case) -> Result<Value> {
    let (name, method) = case.op().split_once('.').unwrap_or((case.op(), ""));
    let ufunc = ufunc(name);
    if !matches!(method, "" | "outer") {
        return crate::reduce::method(&ufunc, method, case).map(Value::from);
    }
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut opts = UFuncOpts {
        out: case.opt_kwarg("out").map(|out| Some(out.array())).into_iter().collect(),
        mask: case.opt_kwarg("where").map(Arg::array),
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        ..Default::default()
    };
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = match method {
        "outer" => ufunc.outer_with(inputs[0].clone(), inputs[1].clone(), &opts)?,
        _ => ufunc.call_with(&inputs, &opts)?,
    };
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

#[test]
#[ignore = "late: needs F-object"]
fn functions_of_objects() {
    golden!("ufunc_pyfunc").layout().run(|case| match case.op() {
        "properties" => {
            let name = case.arg(0).str();
            let (func, nin, nout) = function(&name);
            let opts = FromPyFuncOpts { name: python_name(&name), ..Default::default() };
            let ufunc = frompyfunc_with(func, nin, nout, &opts)?;
            Ok(Value::Tuple(vec![
                ufunc.name().into(),
                (ufunc.nin() as i64).into(),
                (ufunc.nout() as i64).into(),
                Value::List(ufunc.types().into_iter().map(Value::from).collect()),
                ufunc.signature().map_or(Value::None, |s| s.to_string().into()),
            ]))
        }
        "identity" => {
            let ufunc = ufunc(format!("pair{}", case.arg(0).str()).as_str());
            Ok(match ufunc.object_identity().map(|object| value(&object)) {
                Some(Object::Str(text)) => text.into(),
                Some(Object::Int(n)) => n.to_string().parse::<i64>().unwrap().into(),
                _ => {
                    assert!(matches!(ufunc.identity(), Identity::None | Identity::Reorderable));
                    Value::None
                }
            })
        }
        "sizes" => {
            let (nin, nout) = (case.arg(0).usize(), case.arg(1).usize());
            let func = function("pair").0;
            frompyfunc_with(func, nin, nout, &Default::default()).map(|u| (u.nargs() as i64).into())
        }
        _ => call(case),
    });
}

#[test]
#[ignore = "late: needs F-object"]
fn conversions_to_objects() {
    golden!("ufunc_pyfunc_casts").layout().run(call);
}

/// The defaults: no name, and one axis at a time because the order matters.
#[test]
fn defaults() {
    let (func, nin, nout) = function("pair");
    let ufunc = rustynumpy_core::ufunc::frompyfunc(func, nin, nout).unwrap();
    assert_eq!(ufunc.name(), "? (vectorized)");
    assert!(ufunc.object_identity().is_none());
    assert_eq!(AccumulateOpts::default().axis, Axis::One(0));
}

/// The same without golden files, and what becomes of the references.
#[test]
#[ignore = "late: needs F-object"]
fn references() {
    let numbers = |range: std::ops::Range<i64>| {
        let a = NdArray::zeros([range.end as usize - range.start as usize], &DType::OBJECT);
        let a = a.unwrap();
        for (i, n) in range.enumerate() {
            let object = ObjectRef::from(Object::Int(n.into()));
            // SAFETY: element `i` of an array of objects.
            unsafe { object.store(a.data_ptr().add(i * a.itemsize())) };
        }
        a
    };
    let texts = |a: &NdArray| -> Vec<String> {
        // SAFETY: the arrays below are contiguous.
        let load = |i| unsafe { ObjectRef::load(a.data_ptr().add(i * a.itemsize())) };
        (0..a.size()).map(|i| format!("{:?}", value(&load(i)))).collect()
    };
    let text = |v: &Object| format!("{v:?}");
    let int = |n: i64| Object::Int(n.into());
    let both = |a, b| Object::Tuple(vec![a, b]);

    let f = ufunc("pair start");
    let (a, b) = (numbers(0..3), numbers(3..6));
    let r = f.call([(&a).into(), (&b).into()]).unwrap();
    assert_eq!(texts(&r), [0, 1, 2].map(|i| text(&both(int(i), int(i + 3)))));
    let sum = f.reduce(&a, 0).unwrap();
    assert_eq!(texts(&sum), [text(&both(both(int(0), int(1)), int(2)))]);
    let none = f.reduce(&numbers(0..0), 0).unwrap();
    assert_eq!(texts(&none), [text(&Object::Str("start".into()))]);
    let opts = AccumulateOpts { out: Some(a.clone()), ..Default::default() };
    f.accumulate_with(&a, &opts).unwrap();
    let first = both(int(0), int(1));
    assert_eq!(texts(&a), [text(&int(0)), text(&first), text(&both(first.clone(), int(2)))]);
    let all = ufunc("swap").outer_with(&b, &b, &UFuncOpts::default()).unwrap();
    assert_eq!(texts(&all[0])[..4], [3, 4, 5, 3].map(|n| text(&int(n))));
    let failing = ufunc("no_nines");
    assert!(failing.accumulate(&numbers(7..12), 0).is_err());
    assert!(failing.reduceat(&numbers(7..12), &NdArray::from_vec(vec![0i64, 1]), 0).is_err());
}

/// Reductions of objects with the usual ufuncs.
#[test]
#[ignore = "late: needs F-object"]
fn reductions_of_objects() {
    golden!("ufunc_reduce_objects").layout().run(|case| {
        let (name, method) = case.op().split_once('.').unwrap();
        crate::reduce::method(crate::kernels::real(name), method, case).map(Value::from)
    });
}
