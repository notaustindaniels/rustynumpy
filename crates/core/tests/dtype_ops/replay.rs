//! Runs the recorded operations.

use std::cmp::Ordering;

use rustynumpy_core::dtype_ops::{self as ops, dtype_ops, elements_equal, require_order};
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Case, Outcome, Value, unknown};

/// The elements of a one-dimensional array.
fn elements(a: &NdArray) -> Vec<*const u8> {
    (0..a.size()).map(|i| a.ptr_at(&[i]).unwrap() as *const u8).collect()
}

/// `f` for all pairs of elements.
fn matrix<T: rustynumpy_core::Element>(
    a: &NdArray,
    f: impl Fn(*const u8, *const u8) -> Result<T>,
) -> Result<Outcome> {
    let p = elements(a);
    let mut out = Vec::new();
    for &x in &p {
        for &y in &p {
            out.push(f(x, y)?);
        }
    }
    Ok(NdArray::from_shape_vec([p.len(), p.len()], out)?.into())
}

/// Stable sort by insertion.
fn argsort(a: &NdArray) -> Result<Outcome> {
    let (order, p) = (require_order(a.dtype())?, elements(a));
    let mut out: Vec<i64> = vec![];
    for (i, &x) in p.iter().enumerate() {
        let mut at = out.len();
        while at > 0 && unsafe { order.is_less(x, p[out[at - 1] as usize]) }? {
            at -= 1;
        }
        out.insert(at, i as i64);
    }
    Ok(NdArray::from_vec(out).into())
}

/// Positions of all true elements, found one after the other.
fn positions(a: &NdArray) -> Result<Outcome> {
    let (n, stride) = (a.size(), a.strides()[0]);
    let (mut at, mut out) = (0, vec![]);
    while at < n {
        let p = a.ptr_at(&[at])?;
        match unsafe { ops::first_nonzero(a.dtype(), p, stride, n - at) }? {
            Some(i) => out.push((at + i) as i64),
            None => break,
        }
        at = *out.last().unwrap() as usize + 1;
        assert!(unsafe { ops::is_true(a.dtype(), a.ptr_at(&[at - 1])?) }?);
    }
    Ok(NdArray::from_vec(out).into())
}

fn arg(a: &NdArray, function: Option<ops::ArgFn>) -> Result<Outcome> {
    let f = function.ok_or_else(ops::not_ordered)?;
    Ok((unsafe { f(a.dtype(), a.data_ptr(), a.strides()[0], a.size()) }? as i64).into())
}

pub fn answer(case: &Case) -> Result<Outcome> {
    match case.op() {
        "no_compare" => return Err(ops::no_compare()),
        "no_search" => return Err(ops::no_search()),
        "no_compare_item" => return Err(ops::no_compare_item(case.arg(0).usize())),
        "empty" => return Err(ops::empty_sequence(&case.arg(0).str())),
        _ => {}
    }
    let a = case.arg(0).array();
    let dtype = a.dtype();
    let functions = dtype_ops(dtype);
    match case.op() {
        "compare" => {
            matrix(&a, |x, y| Ok(unsafe { functions.compare.unwrap()(dtype, x, y) }? as i8))
        }
        "less" => {
            let order = require_order(dtype)?;
            matrix(&a, |x, y| {
                let less = unsafe { order.is_less(x, y) }?;
                assert_eq!(less, unsafe { order.compare(x, y) }? == Ordering::Less);
                Ok(less)
            })
        }
        "equal" => matrix(&a, |x, y| unsafe { elements_equal(dtype, x, y) }),
        "argsort" => argsort(&a),
        "argmax" => arg(&a, functions.argmax),
        "argmin" => arg(&a, functions.argmin),
        "nonzero" => {
            let truth = |&p: &_| unsafe { functions.nonzero.unwrap()(dtype, p) };
            let out = elements(&a).iter().map(truth).collect::<Result<Vec<bool>>>()?;
            Ok(NdArray::from_vec(out).into())
        }
        "where" => positions(&a),
        "count_nonzero" => {
            let (p, stride, n) = (a.data_ptr(), a.strides()[0], a.size());
            let count = unsafe { ops::count_nonzero_run(dtype, p, stride, n) }?;
            assert_eq!(unsafe { ops::any_nonzero(dtype, p, stride, n) }?, count > 0);
            Ok(Value::from(count as i64))
        }
        "truth_value" => Ok(ops::truth_value(&a)?.into()),
        other => unknown(other),
    }
}
