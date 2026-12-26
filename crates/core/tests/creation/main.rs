//! `np.array`, `zeros`, `full`, `arange`, `concatenate` and relatives against
//! recorded NumPy results.

mod blocks;
#[path = "../gaps/mod.rs"]
mod gaps;
mod nested;
mod values;

use blocks::blocks;
use gaps::{late_tests, now};
use nested::{nested, operand};
use rustynumpy_core::create::{self, *};
use rustynumpy_core::{Order, Result};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

/// Calls of functions that convert one value to an array.
fn conversion(case: &Case, convert: impl Fn(Value) -> Nested) -> Result<Value> {
    let value = convert(case.arg(0).value());
    let dtype = case.kwarg_or("dtype", None, Arg::opt_dtype);
    let order = case.kwarg_or("order", Order::K, Arg::order);
    let as_opts = AsContiguousOpts { dtype: dtype.clone(), ..Default::default() };
    let copy = |default| case.kwarg_or("copy", default, |v| v.opt(Arg::bool));
    match case.op() {
        "array" | "array scalar" | "array typed" => {
            let mut opts = ArrayOpts { dtype, order, copy: copy(Some(true)), ..Default::default() };
            opts.ndmin = case.kwarg_or("ndmin", opts.ndmin, Arg::isize);
            opts.ndmax = case.kwarg_or("ndmax", opts.ndmax, Arg::isize);
            array_with(value, &opts)
        }
        "asarray" | "asanyarray" => {
            let opts = AsarrayOpts { dtype, order, copy: copy(None), ..Default::default() };
            if case.op() == "asarray" {
                asarray_with(value, &opts)
            } else {
                asanyarray_with(value, &opts)
            }
        }
        "copy" => copy_order(value, order),
        "ascontiguousarray" => ascontiguousarray_with(value, &as_opts),
        "asfortranarray" => asfortranarray_with(value, &as_opts),
        "require" => case
            .kwarg("requirements")
            .items()
            .into_iter()
            .map(|r| r.str().parse())
            .collect::<Result<Vec<Requirement>>>()
            .and_then(|r| require_with(value, &r, &as_opts)),
        other => return unknown(other).map(|_| unreachable!()),
    }
    .map(Value::from)
}

fn dtype_of(case: &Case) -> rustynumpy_core::DType {
    case.arg_or(1, None, Arg::opt_dtype)
        .or_else(|| case.kwarg_or("dtype", None, Arg::opt_dtype))
        .unwrap_or(rustynumpy_core::DType::F64)
}

fn filled(case: &Case) -> Result<Value> {
    let order = case.kwarg_or("order", Order::C, Arg::order);
    let like = || LikeOpts {
        dtype: case.kwarg_or("dtype", None, Arg::opt_dtype),
        order: case.kwarg_or("order", Order::K, Arg::order),
        shape: case.kwarg_or("shape", None, |s| Some(s.shape())),
        ..Default::default()
    };
    let shape = |i| case.arg(i).shape();
    match case.op() {
        "zeros" => zeros_order(shape(0), dtype_of(case), order),
        "ones" => ones_order(shape(0), dtype_of(case), order),
        "empty" | "empty zeroed" => empty_order(shape(0), dtype_of(case), order),
        "full" => {
            let dtype = case.kwarg_or("dtype", None, Arg::opt_dtype);
            let opts = FullOpts { dtype, order, ..Default::default() };
            full_with(shape(0), operand(case.arg(1)), &opts)
        }
        "zeros_like" => zeros_like_with(&case.arg(0).array(), &like()),
        "ones_like" => ones_like_with(&case.arg(0).array(), &like()),
        "full_like" => full_like_with(&case.arg(0).array(), operand(case.arg(1)), &like()),
        "arange" | "arange typed" | "arange time" => {
            let opts = ArangeOpts {
                dtype: case.kwarg_or("dtype", None, Arg::opt_dtype),
                arrays: std::array::from_fn(|i| case.arg(i).is_array()),
                ..Default::default()
            };
            let v = |i| operand(case.arg(i));
            arange_with(v(0), v(1), v(2), &opts)
        }
        "fromiter" => {
            let items = case.arg(0).items().into_iter().map(|v| nested(v.value()));
            fromiter(items, case.arg(1).dtype(), case.kwarg("count").isize())
        }
        "resize" => create::resize(&case.arg(0).array(), case.arg(1).isizes()),
        other => return unknown(other).map(|_| unreachable!()),
    }
    .map(Value::from)
}

fn joined(case: &Case) -> Result<Value> {
    let values: Vec<_> = case.arg(0).items().into_iter().map(operand).collect();
    let axis = case
        .opt_arg(1)
        .or_else(|| case.opt_kwarg("axis"))
        .map_or(rustynumpy_core::Axis::One(0), Arg::axis);
    let defaults = ConcatenateOpts::default();
    let opts = ConcatenateOpts {
        out: case.kwarg_or("out", None, Arg::opt_array),
        dtype: case.kwarg_or("dtype", None, Arg::opt_dtype),
        casting: case.kwarg_or("casting", defaults.casting, Arg::casting),
        ..defaults
    };
    concatenate_operands(&values, axis, &opts).map(Value::from)
}

fn arrays() -> Report {
    golden!("creation_array").layout().report(|case| conversion(case, nested))
}
fn filled_arrays() -> Report {
    golden!("creation_filled").layout().report(filled)
}
fn joined_arrays() -> Report {
    golden!("concatenate").layout().report(joined)
}
fn random_arrays() -> Report {
    golden!("creation_random").layout().report(|case| match case.op() {
        "array" => conversion(case, nested),
        "concatenate" | "concatenate mixed" => joined(case),
        _ => filled(case),
    })
}

#[test]
fn array_golden() {
    now(arrays());
}

/// Lists of equal Rust types become one block of memory at once.
#[test]
fn array_blocks_golden() {
    let replay = golden!("creation_array").layout().filter("array");
    now(replay.report(|case| conversion(case, blocks)));
}

#[test]
fn filled_golden() {
    now(filled_arrays());
}

#[test]
fn concatenate_golden() {
    now(joined_arrays());
}

#[test]
fn random_golden() {
    now(random_arrays());
}

fn all(judge: &dyn Fn(Report)) {
    judge(arrays());
    judge(filled_arrays());
    judge(joined_arrays());
    judge(random_arrays());
}
late_tests!(all);
