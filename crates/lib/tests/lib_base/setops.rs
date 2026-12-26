//! `unique`, `isin`, `union1d`, ...

use rustynumpy_core::Result;
use rustynumpy_core::args::Axis;
use rustynumpy_lib::setops::*;
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{array, either, now, scalar, value};

pub fn unique_case(case: &Case) -> Result<Value> {
    let x = value(case.arg(0));
    let named = |name: &str, fields: Vec<(&str, _)>| Value::Named {
        name: name.to_owned(),
        fields: fields.into_iter().map(|(k, v): (_, _)| (k.to_owned(), Value::Array(v))).collect(),
    };
    Ok(match case.op() {
        "unique" => {
            let flag = |name| case.kwarg_or(name, false, Arg::bool);
            let opts = UniqueOpts {
                return_index: flag("return_index"),
                return_inverse: flag("return_inverse"),
                return_counts: flag("return_counts"),
                axis: case.kwarg_or("axis", Axis::None, Arg::axis),
                equal_nan: case.kwarg_or("equal_nan", true, Arg::bool),
                sorted: case.kwarg_or("sorted", true, Arg::bool),
                ..Default::default()
            };
            let u = unique_with(x, &opts)?;
            let mut parts = vec![Value::from(u.values)];
            parts.extend([u.index, u.inverse, u.counts].into_iter().flatten().map(Value::from));
            if parts.len() == 1 { parts.remove(0) } else { Value::Tuple(parts) }
        }
        "unique_all" => {
            let u = unique_all(x)?;
            named(
                "UniqueAllResult",
                vec![
                    ("values", u.values),
                    ("indices", u.indices),
                    ("inverse_indices", u.inverse_indices),
                    ("counts", u.counts),
                ],
            )
        }
        "unique_counts" => {
            let u = unique_counts(x)?;
            named("UniqueCountsResult", vec![("values", u.values), ("counts", u.counts)])
        }
        "unique_inverse" => {
            let u = unique_inverse(x)?;
            let parts = vec![("values", u.values), ("inverse_indices", u.inverse_indices)];
            named("UniqueInverseResult", parts)
        }
        "unique_values" => unique_values(x)?.into(),
        other => return unknown(other),
    })
}

pub fn set_case(case: &Case) -> Result<Value> {
    let x = value(case.arg(0));
    let assume_unique = case.kwarg_or("assume_unique", false, Arg::bool);
    let sets = SetOpts { assume_unique, ..Default::default() };
    match case.op() {
        "ediff1d" => {
            let edge = |i, name| {
                let given = case.opt_arg(i).or_else(|| case.opt_kwarg(name));
                given.map(array).transpose()
            };
            let (to_end, to_begin) = (edge(1, "to_end")?, edge(2, "to_begin")?);
            ediff1d_with(x, &Ediff1dOpts { to_end, to_begin, ..Default::default() })
        }
        "union1d" => union1d(x, value(case.arg(1))),
        "intersect1d" => {
            let return_indices = case.kwarg_or("return_indices", false, Arg::bool);
            let opts = Intersect1dOpts { assume_unique, return_indices, ..Default::default() };
            let out = intersect1d_with(x, value(case.arg(1)), &opts)?;
            return Ok(match out.indices {
                Some((a, b)) => Value::Tuple(vec![out.values.into(), a.into(), b.into()]),
                None => out.values.into(),
            });
        }
        "setxor1d" => setxor1d_with(x, value(case.arg(1)), &sets),
        "setdiff1d" => setdiff1d_with(x, value(case.arg(1)), &sets),
        "isin" => {
            let y = value(case.arg(1));
            let kind = either(case, 9, "kind", None, Arg::opt_str);
            let opts = IsinOpts {
                assume_unique,
                invert: case.kwarg_or("invert", false, Arg::bool),
                kind: kind.map(|k| k.parse()).transpose()?,
                ..Default::default()
            };
            return isin_with(x, y, &opts).map(scalar);
        }
        other => return unknown(other),
    }
    .map(Value::from)
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(golden!("unique").layout().report(unique_case));
    judge(golden!("setops").layout().report(set_case));
}

#[test]
fn golden_unique() {
    now(golden!("unique").layout().report(unique_case));
}
#[test]
fn golden_setops() {
    now(golden!("setops").layout().report(set_case));
}
