//! Whole `.npy` files, byte for byte.

use std::io::Cursor;

use rustynumpy_core::io::npy::{
    LoadOpts, Loaded, SaveOpts, WriteArrayOpts, load_from, load_with, save_to, write_array_with,
};
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Case, Value, golden, unknown};

use crate::common::Work;

fn array(loaded: Loaded) -> NdArray {
    match loaded {
        Loaded::Array(a) => a,
        other => panic!("not an array: {other:?}"),
    }
}

/// The start of the file of an object array. Pickling it is refused, after the header.
fn header_only(a: &NdArray) -> Vec<u8> {
    let mut out = Vec::new();
    let opts = SaveOpts { allow_pickle: false, ..SaveOpts::default() };
    let error = save_to(&mut out, a, &opts).unwrap_err();
    assert_eq!(error.to_string(), "Object arrays cannot be saved when allow_pickle=False");
    out
}

/// Replay a case of `gen_npy_arrays.py`.
pub fn call(case: &Case, work: &Work) -> Result<Value> {
    let opts = LoadOpts::default();
    match case.op() {
        "save" => {
            let mut out = Vec::new();
            save_to(&mut out, &case.arg(0).array(), &SaveOpts::default())?;
            Ok(Value::Bytes(out))
        }
        "save_objects" => Ok(Value::Bytes(header_only(&case.arg(0).array()))),
        "write" => {
            let version = case.arg(1).opt(|v| {
                let v = v.shape();
                (v[0] as u8, v[1] as u8)
            });
            let opts = WriteArrayOpts { version, ..WriteArrayOpts::default() };
            let mut out = Vec::new();
            write_array_with(&mut out, &case.arg(0).array(), &opts)?;
            Ok(Value::Bytes(out))
        }
        "load" => Ok(array(load_from(Cursor::new(case.arg(0).bytes()), &opts)?).into()),
        "load_file" => {
            Ok(array(load_with(work.file("x.npy", &case.arg(0).bytes()), &opts)?).into())
        }
        "load_shape" => {
            let a = array(load_from(Cursor::new(case.arg(0).bytes()), &opts)?);
            Ok(Value::from(a.shape().to_vec()))
        }
        other => unknown(other),
    }
}

#[test]
fn files() {
    let work = Work::new();
    golden!("npy_arrays")
        .layout_if(|case| case.op().starts_with("load"))
        .run(|case| call(case, &work));
}

/// Arrays of any dtype and layout come back as they were.
#[test]
fn round_trips() {
    let opts = SaveOpts::default();
    let mut number = 0;
    let _ = golden!("npy_arrays").filter("save").report(|case| {
        if case.op() == "save" {
            let mut out = Vec::new();
            if save_to(&mut out, &case.arg(0).array(), &opts).is_ok() {
                let b = array(load_from(Cursor::new(&out), &LoadOpts::default()).unwrap());
                let mut again = Vec::new();
                save_to(&mut again, &b, &opts).unwrap();
                assert!(out == again, "case {}", case.index());
                number += 1;
            }
        }
        Ok(Value::None)
    });
    assert!(number > 1000);
}
