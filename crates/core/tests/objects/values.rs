//! What the values of the default runtime can do, compared to Python.

use std::sync::Arc;

use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Error;
use rustynumpy_core::object::value::Value as Object;
use rustynumpy_core::object::{BinOp, MethodCall, ObjectRef, runtime};
use rustynumpy_core::ufunc::{FromPyFuncOpts, ObjectFn, frompyfunc_with};
use rustynumpy_core::{ErrorKind, Result, Scalar};
use rustynumpy_testkit::{Arg, Case, Value, golden};

use super::casts::boxed;
use super::{call, ufunc};

/// The object in an array with one element.
pub fn object(arg: Arg) -> ObjectRef {
    match arg.array().item_at(&[0]).expect("an element") {
        Scalar::Object(object) => object,
        other => panic!("{other:?} is no object"),
    }
}

fn element(case: &Case) -> ObjectRef {
    object(case.arg(0))
}

fn attribute(name: &str, case: &Case) -> Result<Value> {
    let object = element(case);
    let missing = || {
        let type_name = runtime().type_name(&object);
        let message = format!("'{type_name}' object has no attribute '{name}'");
        Error::new(ErrorKind::Attribute, message)
    };
    let value = runtime().get_attr(&object, name)?.ok_or_else(missing)?;
    let out = NdArray::zeros(1, rustynumpy_core::DType::OBJECT)?;
    // SAFETY: the only element of a new array.
    unsafe { value.store(out.data_ptr()) };
    Ok(out.into())
}

pub fn answer(case: &Case) -> Result<Value> {
    let rt = runtime();
    Ok(match case.op() {
        "hash" => Value::int(rt.hash(&element(case))?),
        "bool" => Value::Bool(rt.is_true(&element(case))?),
        "str" => Value::str(&rt.str(&element(case))?),
        "repr" => Value::str(&rt.repr(&element(case))?),
        name @ ("real" | "imag") => attribute(name, case)?,
        "divmod" => {
            let divmod: ObjectFn = Arc::new(|args| {
                let pair = runtime().binary(BinOp::DivMod, &args[0], &args[1])?;
                Ok(runtime().items(&pair)?.expect("a tuple").into_iter().collect())
            });
            let opts = FromPyFuncOpts { name: Some("divmod".into()), ..Default::default() };
            call(&frompyfunc_with(divmod, 2, 2, &opts)?, case)?
        }
        name => call(ufunc(name).expect("a ufunc"), case)?,
    })
}

#[test]
fn operators() {
    golden!("object_values").run(answer);
}

/// Methods of texts, called as `numpy.char` does.
#[test]
fn methods() {
    golden!("object_methods").run(|case| {
        let args: Vec<_> = case.args().into_iter().skip(1).map(object).collect();
        let args: Vec<_> = args.iter().collect();
        match runtime().call_method(&element(case), case.op(), &args)? {
            MethodCall::Returned(value) => boxed(value),
            MethodCall::NoAttribute(error) => Err(error),
            MethodCall::NotCallable(name) => panic!("{name} instead of a method"),
        }
    });
}

/// Texts times numbers of NumPy.
#[test]
fn multiplied_texts() {
    golden!("object_values_texts").run(answer);
}

/// `np.datetime64` and `np.timedelta64` among the operands.
#[test]
#[ignore = "late: needs W-datetime"]
fn operators_with_times() {
    golden!("object_values_times").run(answer);
}

#[test]
fn equal_values() {
    let nan = || Object::Float(f64::NAN);
    assert_eq!(nan(), nan());
    assert_eq!(Object::Bool(true), Object::Float(1.0));
    assert_ne!(Object::Str("1".into()), Object::Int(1.into()));
}
