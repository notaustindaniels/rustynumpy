//! Calls with objects. The host of [`testing`] checks that no reference is lost.

use super::*;
use crate::index::{Index, IndexItem};
use crate::object::ObjPtr;
use crate::object::testing::{self, Value};
use crate::ufunc::accumulate::{AccumulateArgs, prepare_accumulate, prepare_reduceat};
use crate::ufunc::at::prepare_at;
use crate::ufunc::reduce::{Initial, ReduceArgs, prepare_reduce};
use Value::{Float, Int};

/// An array with new objects.
fn objects(shape: &[isize], values: &[Value]) -> Allocated {
    assert_eq!(product(shape), values.len() as isize);
    let array = Allocated::uninit(shape, dt("O"), Order::C).unwrap();
    let items = array.data.cast::<ObjPtr>();
    for (i, value) in values.iter().enumerate() {
        // SAFETY: there is room for them, and the array owns them from now on.
        unsafe { items.add(i).write(testing::new(value.clone())) };
    }
    array
}

fn ints(shape: &[isize], values: &[i64]) -> Allocated {
    objects(shape, &values.iter().copied().map(Int).collect::<Vec<_>>())
}

fn texts(values: &[&str]) -> Allocated {
    let texts: Vec<Value> = values.iter().map(|&text| Value::Str(text.into())).collect();
    objects(&[values.len() as isize], &texts)
}

fn reduce(name: &str, args: ReduceArgs<'_>) -> Result<Option<Allocated>> {
    let prepared = prepare_reduce(find(name), &args)?;
    assert!(prepared.needs_host());
    // SAFETY: the tests keep their arrays alive.
    unsafe { prepared.run() }
}

fn accumulate(name: &str, args: AccumulateArgs<'_>) -> Result<Option<Allocated>> {
    // SAFETY: as above.
    unsafe { prepare_accumulate(find(name), &args)?.run() }
}

fn reduceat(name: &str, args: AccumulateArgs<'_>, indices: &[isize]) -> Result<Option<Allocated>> {
    // SAFETY: as above.
    unsafe { prepare_reduceat(find(name), &args, indices)?.run() }
}

fn at(name: &str, array: &RawArray, indices: &[isize], other: Option<&RawArray>) -> Result<()> {
    let prepared = prepare_at(find(name), array, other)?;
    assert!(prepared.needs_host());
    let indices = IndexItem::Array(borrow(&[indices.len() as isize], indices));
    // SAFETY: as above.
    unsafe { prepared.run(Index::new(&array.shape, vec![indices])?) }
}

#[test]
fn elementwise_calls() {
    let _host = testing::install();
    let (a, b) = (
        ints(&[2, 3], &[1, 2, 3, 4, 5, 6]),
        ints(&[2, 3], &[10, 20, 30, 40, 50, 60]),
    );
    assert_eq!(
        show(call("add", &[(&a).into(), (&b).into()])),
        "|O[2,3] 11 22 33 44 55 66"
    );
    let row = view(&b, 0, &[3], &[1]);
    assert_eq!(
        show(call("multiply", &[(&a).into(), (&row).into()])),
        "|O[2,3] 10 40 90 40 100 180"
    );
    assert_eq!(
        show(call("less", &[(&a).into(), (&a.transpose(&[0, 1])).into()])),
        "|b1[2,3] false false false false false false"
    );
    assert_eq!(
        show(call("negative", &[(&view(&a, 5, &[3], &[-2])).into()])),
        "|O[3] -6 -4 -2"
    );
    // Numbers become objects.
    assert_eq!(
        show(call("add", &[(&a).into(), (&arange("i8", &[2, 1])).into()])),
        "|O[2,3] 1 2 3 5 6 7"
    );
    let (one, half) = (testing::new(Int(1)), testing::new(Float(0.5)));
    // SAFETY: the object lives until the end of the test.
    let literal = unsafe { Literal::int(1).with_object(one) };
    assert_eq!(
        show(call("add", &[(&a).into(), (&literal).into()])),
        "|O[2,3] 2 3 4 5 6 7"
    );
    // SAFETY: as above.
    let huge = unsafe { Literal::huge_int(false, half) };
    let floats = objects(&[2], &[Float(1.0), Float(2.0)]);
    assert_eq!(
        show(call("add", &[(&floats).into(), (&huge).into()])),
        "|O[2] 1.5 2.5"
    );
    // SAFETY: nobody uses them any more.
    unsafe {
        testing::release(one);
        testing::release(half);
    }
    let empty = view(&a, 0, &[0, 3], &[3, 1]);
    assert_eq!(
        show(call("add", &[(&empty).into(), (&row).into()])),
        "|O[0,3]"
    );
}

/// Python numbers are as long as their text where a loop wants strings.
#[test]
fn numbers_as_strings() {
    let _host = testing::install();
    let long = 1_234_567_890_123_456_789;
    let objects = [testing::new(Float(1.5)), testing::new(Int(long))];
    // SAFETY: the objects live until the end of the test.
    let numbers = unsafe {
        [
            Literal::float(1.5).with_object(objects[0]),
            Literal::int(long.into()).with_object(objects[1]),
        ]
    };
    let add = |a: &Literal, b: &Literal| {
        let args = CallArgs {
            inputs: &[a.into(), b.into()],
            signature: &[Some(DTypeClass::Num(TypeNum::String)); 3],
            ..CallArgs::new(&[])
        };
        let sum = call_with("add", args).unwrap().remove(0).unwrap();
        // SAFETY: the array has a single element.
        let text = unsafe { std::slice::from_raw_parts(sum.data, sum.itemsize()) };
        String::from_utf8(text.to_vec()).unwrap()
    };
    let [short, long] = &numbers;
    assert_eq!(add(short, short), "1.51.5");
    assert_eq!(add(short, long), "1.51234567890123456789");
    for object in objects {
        // SAFETY: nobody uses them any more.
        unsafe { testing::release(object) };
    }
}

#[test]
fn outputs() {
    let _host = testing::install();
    let a = ints(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let into = |out: &RawArray, where_: Option<&RawArray>| {
        let args = CallArgs {
            inputs: &[(&a).into(), (&a).into()],
            outputs: &[Some(out)],
            where_,
            ..CallArgs::new(&[])
        };
        call_with("add", args).map(|_| ())
    };
    let old = objects(&[2, 3], &vec![Value::Str("old".into()); 6]);
    let mask = array("?", &[3], &[1.0, 0.0, 1.0]);
    into(&old, Some(&mask)).unwrap();
    assert_eq!(show(old.raw().clone()), "|O[2,3] 2 old 6 8 old 12");
    into(&old, None).unwrap();
    assert_eq!(show(old), "|O[2,3] 2 4 6 8 10 12");
    // New elements that the mask leaves out are `None`.
    let args = CallArgs {
        inputs: &[(&a).into(), (&a).into()],
        where_: Some(&mask),
        ..CallArgs::new(&[])
    };
    assert_eq!(show(call_with("add", args)), "|O[2,3] 2 None 6 8 None 12");
    // The output overlaps with the inputs.
    let (front, back) = (view(&a, 0, &[5], &[1]), view(&a, 1, &[5], &[1]));
    let args = CallArgs {
        inputs: &[(&front).into(), (&back).into()],
        outputs: &[Some(&back)],
        ..CallArgs::new(&[])
    };
    call_with("add", args).unwrap();
    assert_eq!(
        show(a.raw().clone()).replace("[2,3]", "[6]"),
        "|O[6] 1 3 5 7 9 11"
    );
}

#[test]
fn errors_stop_calls() {
    let _host = testing::install();
    let a = objects(&[2, 2], &[Int(1), Int(2), Value::Str("a".into()), Int(4)]);
    let b = ints(&[2, 2], &[1, 2, 3, 4]);
    assert!(call("add", &[(&a).into(), (&b).into()]).is_err());
    assert!(call("add", &[(&a).into(), (&view(&b, 0, &[2], &[1])).into()]).is_err());
    let failing = [
        ReduceArgs::new(&a),
        ReduceArgs {
            axes: ReduceAxes::All,
            ..ReduceArgs::new(&a)
        },
        ReduceArgs {
            axes: ReduceAxes::One(1),
            ..ReduceArgs::new(&a)
        },
    ];
    for args in failing {
        assert!(reduce("add", args).is_err());
        let args = AccumulateArgs {
            axes: ReduceAxes::One(0),
            ..AccumulateArgs::new(&a)
        };
        assert!(accumulate("add", args).is_err());
        assert!(reduceat("add", args, &[1, 0]).is_err());
    }
    let row = view(&a, 1, &[3], &[1]);
    let numbers = view(&b, 0, &[3], &[1]);
    assert!(at("add", &row, &[0, 0, 1], Some(&numbers)).is_err());
    assert_eq!(show(a), "|O[2,2] 1 5 a 4");
    // Objects cannot be stored as numbers.
    let out = array("f8", &[2, 2], &[0.0; 4]);
    let args = CallArgs {
        inputs: &[(&b).into(), (&b).into()],
        outputs: &[Some(&out)],
        casting: Casting::Unsafe,
        ..CallArgs::new(&[])
    };
    assert!(call_with("add", args).is_err());
}

#[test]
fn reductions() {
    let _host = testing::install();
    let a = ints(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let sum = |axes: ReduceAxes<'_>, keepdims: bool| {
        let args = ReduceArgs {
            axes,
            keepdims,
            ..ReduceArgs::new(&a)
        };
        show(reduce("add", args))
    };
    assert_eq!(sum(ReduceAxes::First, false), "|O[3] 5 7 9");
    assert_eq!(sum(ReduceAxes::One(1), true), "|O[2,1] 6 15");
    assert_eq!(sum(ReduceAxes::All, false), "|O[] 21");
    let of = |name: &str, array: &RawArray| show(reduce(name, ReduceArgs::new(array)));
    // There is an identity only if there is nothing else.
    assert_eq!(of("add", &texts(&["a", "b", "c"])), "|O[] abc");
    assert_eq!(of("add", &texts(&["a"])), "|O[] a");
    assert_eq!(of("add", &texts(&[])), "|O[] 0");
    assert_eq!(
        of("maximum", &texts(&[])),
        "ValueError: zero-size array to reduction operation maximum which has no \
         identity"
    );
    assert_eq!(of("logical_or", &texts(&[])), "|O[] false");
    assert_eq!(of("logical_or", &ints(&[3], &[0, 7, 8])), "|O[] 7");
    assert_eq!(of("logical_and", &ints(&[3], &[3, 7, 8])), "|O[] 8");

    let ten = testing::new(Int(10));
    let mask = array("?", &[2, 3], &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
    let numbers = arange("i8", &[3]);
    let args = ReduceArgs {
        initial: Initial::Object(ten),
        ..ReduceArgs::new(&a)
    };
    assert_eq!(show(reduce("add", args)), "|O[3] 15 17 19");
    let args = ReduceArgs {
        where_: Some(&mask),
        ..args
    };
    assert_eq!(show(reduce("add", args)), "|O[3] 15 10 16");
    let args = ReduceArgs {
        initial: Initial::Default,
        ..args
    };
    assert_eq!(
        show(reduce("add", args)),
        "ValueError: reduction operation 'add' does not have an identity, so to use a \
         where mask one has to specify 'initial'"
    );
    let args = ReduceArgs {
        initial: Initial::FirstElement,
        ..ReduceArgs::new(&a)
    };
    assert_eq!(show(reduce("add", args)), "|O[3] 5 7 9");
    let args = ReduceArgs {
        dtype: Some(DTypeClass::Num(TypeNum::Object)),
        initial: Initial::Object(ten),
        ..ReduceArgs::new(&numbers)
    };
    assert_eq!(show(reduce("add", args)), "|O[] 13");
    // SAFETY: nobody uses it any more.
    unsafe { testing::release(ten) };
    let out = texts(&["x", "y", "z"]);
    let args = ReduceArgs {
        out: Some(&out),
        ..ReduceArgs::new(&a)
    };
    assert!(reduce("multiply", args).unwrap().is_none());
    assert_eq!(show(out), "|O[3] 4 10 18");
}

#[test]
fn scans() {
    let _host = testing::install();
    let a = ints(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let along = |axis: isize| AccumulateArgs {
        axes: ReduceAxes::One(axis),
        ..AccumulateArgs::new(&a)
    };
    assert_eq!(show(accumulate("add", along(0))), "|O[2,3] 1 2 3 5 7 9");
    assert_eq!(show(accumulate("add", along(1))), "|O[2,3] 1 3 6 4 9 15");
    assert_eq!(
        show(reduceat("add", along(1), &[0, 1, 0])),
        "|O[2,3] 1 2 6 4 5 15"
    );
    let words = texts(&["a", "b", "c", "d"]);
    assert_eq!(
        show(accumulate("add", AccumulateArgs::new(&words))),
        "|O[4] a ab abc abcd"
    );
    assert_eq!(
        show(reduceat("add", AccumulateArgs::new(&words), &[2, 1, 1, 0])),
        "|O[4] c b b abcd"
    );
    // In place, and into an array with old objects.
    let args = AccumulateArgs {
        out: Some(&words),
        ..AccumulateArgs::new(&words)
    };
    accumulate("add", args).unwrap();
    assert_eq!(show(words.raw().clone()), "|O[4] a ab abc abcd");
    let row = view(&a, 0, &[4], &[1]);
    let args = AccumulateArgs {
        out: Some(&words),
        ..AccumulateArgs::new(&row)
    };
    accumulate("add", args).unwrap();
    assert_eq!(show(words), "|O[4] 1 3 6 10");
    let numbers = arange("i8", &[3]);
    let args = AccumulateArgs {
        dtype: Some(DTypeClass::Num(TypeNum::Object)),
        ..AccumulateArgs::new(&numbers)
    };
    assert_eq!(show(accumulate("add", args)), "|O[3] 0 1 3");
}

#[test]
fn elements_in_place() {
    let _host = testing::install();
    let a = ints(&[4], &[1, 2, 3, 4]);
    at("add", &a, &[0, 0, 3], Some(&ints(&[3], &[10, 20, 30]))).unwrap();
    assert_eq!(show(a.raw().clone()), "|O[4] 31 2 3 34");
    at("negative", &a, &[1, 1, 2], None).unwrap();
    assert_eq!(show(a.raw().clone()), "|O[4] 31 2 -3 34");
    // Numbers become objects one by one.
    at(
        "multiply",
        &a,
        &[1, 1],
        Some(&array("i8", &[2], &[5.0, 7.0])),
    )
    .unwrap();
    assert_eq!(show(a.raw().clone()), "|O[4] 31 70 -3 34");
    // The other operand is the array itself.
    at("add", &a, &[0, 1, 2, 3], Some(&view(&a, 3, &[4], &[-1]))).unwrap();
    assert_eq!(show(a), "|O[4] 65 67 67 65");
}
