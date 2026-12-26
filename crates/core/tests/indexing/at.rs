//! `ufunc.at`.

use rustynumpy_core::create::asarray;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::ufunc::{UFunc, table};
use rustynumpy_core::{Index, NdArray, Result};
use rustynumpy_testkit::{Case, Report, Value, golden, unknown};

use crate::gaps::now;
use crate::nested::nested;

pub fn call(case: &Case, name: &str) -> Result<Value> {
    let (name, errors) = name.split_once(' ').unwrap_or((name, ""));
    let ufunc: &UFunc = table::ALL.iter().find(|u| u.name() == name).expect("a ufunc");
    let a = case.arg(0).array();
    let index: Vec<Index> = case.arg(1).index();
    let b = case.opt_arg(2).map(|b| b.value());
    let all = |mode| ErrState {
        divide: mode,
        over: mode,
        under: mode,
        invalid: mode,
        ..errstate::current().unwrap()
    };
    let state = match errors {
        "" => errstate::current()?,
        "raise" => all(ErrMode::Raise),
        "ignore" => all(ErrMode::Ignore),
        other => return unknown(other),
    };
    let b = b.map(|b| asarray(nested(b))).transpose()?;
    errstate::with(state, || ufunc.at_with(&a, &index, b.as_ref())).map(Value::from)
}

pub fn report() -> Report {
    golden!("ufunc_at").report(|case| call(case, case.op()))
}

#[test]
fn ufunc_at_golden() {
    now(report());
}

/// The cases of another package, to which their loops belong.
fn late(package: &str) {
    let mut report = golden!("ufunc_at_late")
        .report(|case| call(case, case.op().split_once(' ').expect("a package").1));
    report.failures.retain(|f| f.call.starts_with(package));
    crate::gaps::dump(&report);
    assert!(report.is_ok(), "\n{report}\n");
}

macro_rules! late {
    ($($name:ident $package:literal $reason:literal;)*) => {$(
        #[test]
        #[ignore = $reason]
        fn $name() {
            late($package);
        }
    )*};
}
late! {
    at_datetime "W-datetime" "late: needs W-datetime";
    at_vstring "W-vstring" "late: needs W-vstring";
}

#[test]
fn at_arithmetic() {
    late("W-arith-a");
    late("W-arith-b");
}

#[test]
fn at_comparisons() {
    late("W-compare");
}

#[test]
fn at_math() {
    late("W-math");
}

#[test]
fn at_objects() {
    late("F-object");
}

#[test]
fn at_strings() {
    late("W-strings");
}

#[test]
fn at_with_signature() {
    late("W-linear");
}

/// Where NumPy reads from behind the end of `b`, it is broadcast.
#[test]
fn broadcast_to_two_dimensions() {
    let a = NdArray::from_vec(vec![0i64, 0, 0]);
    let index = NdArray::from_shape_vec((2, 2), vec![0i64, 1, 1, 2]).unwrap();
    let b = NdArray::from_vec(vec![10i64, 1]);
    table::ADD.at(&a, &index, &b).unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [10, 11, 1]);
}

/// NumPy writes to arrays that must not be written to.
#[test]
fn read_only_array() {
    let mut a = NdArray::from_vec(vec![1i64, 2]);
    a.set_writeable(false).unwrap();
    let e = table::ADD.at(&a, 0, 1).unwrap_err();
    assert_eq!(e.message(), "assignment destination is read-only");
    assert_eq!(a.to_vec::<i64>().unwrap(), [1, 2]);
}
