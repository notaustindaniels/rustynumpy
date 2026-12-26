//! Runs the recorded calls.

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::sorting::{
    PartitionOpts, SearchsortedOpts, SortOpts, argpartition_with, argsort_with, lexsort,
    partition_with, searchsorted_with, sort_complex, sort_with,
};
use rustynumpy_core::{Axis, NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, unknown};

/// `order=`: one name or several.
fn order(case: &Case) -> Option<Vec<String>> {
    let order = case.opt_kwarg("order")?;
    Some(match order.value() {
        Value::Str(_) => vec![order.str()],
        _ => order.items().into_iter().map(Arg::str).collect(),
    })
}

fn sort_opts(case: &Case) -> Result<SortOpts> {
    let kind = case.opt_kwarg("kind").map(|k| k.str().parse()).transpose()?;
    Ok(SortOpts {
        kind,
        order: order(case),
        stable: case.opt_kwarg("stable").map(Arg::bool),
        descending: case.opt_kwarg("descending").map(Arg::bool),
        ..Default::default()
    })
}

fn partition_opts(case: &Case) -> PartitionOpts {
    PartitionOpts { order: order(case), ..Default::default() }
}

fn axis(case: &Case) -> Axis {
    case.kwarg_or("axis", Axis::One(-1), Arg::axis)
}

/// Numbers of any size, lists and arrays.
fn value(arg: Arg) -> Nested {
    match arg.value() {
        Value::Int(v) => PyInt::from(v).into_nested(),
        _ => arg.array_like().into_nested(),
    }
}

fn empty() -> Outcome {
    Value::None
}

pub fn answer(case: &Case) -> Result<Outcome> {
    let array = |i: usize| case.arg(i).array();
    // What stands in parentheses only sorts the cases.
    Ok(match case.op().split(" (").next().unwrap() {
        "sort" => sort_with(&array(0), axis(case), &sort_opts(case)?)?.into(),
        "argsort" => argsort_with(&array(0), axis(case), &sort_opts(case)?)?.into(),
        "a.sort" => {
            array(0).sort_with(axis(case), &sort_opts(case)?)?;
            empty()
        }
        "partition" => {
            let kth = value(case.arg(1));
            partition_with(&array(0), kth, axis(case), &partition_opts(case))?.into()
        }
        "argpartition" => {
            let kth = value(case.arg(1));
            argpartition_with(&array(0), kth, axis(case), &partition_opts(case))?.into()
        }
        "a.partition" => {
            let kth = value(case.arg(1));
            array(0).partition_with(kth, axis(case), &partition_opts(case))?;
            empty()
        }
        "searchsorted" => {
            let side = case.kwarg_or("side", "left".into(), Arg::str).parse()?;
            let sorter = case.opt_kwarg("sorter").map(Arg::array);
            let opts = SearchsortedOpts { side, sorter, ..Default::default() };
            searchsorted_with(&array(0), value(case.arg(1)), &opts)?.into()
        }
        "lexsort" => {
            let keys: Vec<NdArray> = case.args().into_iter().map(Arg::array).collect();
            lexsort(&keys, axis(case))?.into()
        }
        "sort_complex" => sort_complex(&array(0))?.into(),
        "sort kind" => {
            let kind = Some(case.arg(0).str().parse()?);
            let a = NdArray::from_vec(vec![3i64, 1, 2]);
            sort_with(&a, -1, &SortOpts { kind, ..Default::default() })?.into()
        }
        "select kind" => {
            let kind = case.arg(0).str().parse()?;
            let a = NdArray::from_vec(vec![3i64, 1, 2]);
            partition_with(&a, 1, -1, &PartitionOpts { kind, ..Default::default() })?.into()
        }
        "search side" => {
            let side = case.arg(0).str().parse()?;
            let a = NdArray::from_vec(vec![1i64, 2]);
            searchsorted_with(&a, 1, &SearchsortedOpts { side, ..Default::default() })?.into()
        }
        op => return unknown(op),
    })
}
