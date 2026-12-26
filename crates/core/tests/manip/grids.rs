//! `meshgrid`, `indices`, `fromfunction`, `mgrid`, `ogrid`, `r_`, `c_` and `ix_`.

use rustynumpy_core::manip::*;
use rustynumpy_core::{DType, NdArray, Operand, Result, umath};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{now, operand, tuple};

fn bound(v: Value) -> Option<Operand> {
    match v {
        Value::None => None,
        Value::Array(a) | Value::NpScalar(a) => Some(a.into()),
        Value::Bool(v) => Some(v.into()),
        Value::Int(v) => Some(rustynumpy_core::pyint::PyInt::from(v).into()),
        Value::Float(v) => Some(v.into()),
        Value::Complex(v) => Some(v.into()),
        other => panic!("{} in a slice", other.type_name()),
    }
}

fn grid_of(arg: Arg) -> GridSlice {
    let Value::Slice(parts) = arg.value() else { panic!("expected a slice") };
    let [start, stop, step] = *parts;
    GridSlice { start: bound(start), stop: bound(stop), step: bound(step) }
}

fn item(arg: Arg) -> Result<Item> {
    Ok(match arg.value() {
        Value::Str(_) => Item::Directive(arg.str()),
        Value::Slice(_) => grid_of(arg).into(),
        Value::Array(a) => a.into(),
        Value::List(_) => crate::array(arg)?.into(),
        _ => Item::Scalar(operand(arg)),
    })
}

pub fn grid_case(case: &Case) -> Result<Value> {
    let dtype = |default| case.kwarg_or("dtype", default, Arg::dtype);
    let slices = || case.args().into_iter().map(grid_of).collect::<Vec<GridSlice>>();
    let arrays = || case.args().into_iter().map(Arg::array).collect::<Vec<NdArray>>();
    let items = || case.args().into_iter().map(item).collect::<Result<Vec<Item>>>();
    match case.op() {
        "meshgrid" => {
            let arrays = arrays();
            let copy = case.kwarg_or("copy", true, Arg::bool);
            let sparse = case.kwarg_or("sparse", false, Arg::bool);
            let indexing = case.kwarg_or("indexing", Ok(Indexing::Xy), |v| v.str().parse())?;
            let opts = MeshgridOpts { copy, sparse, indexing, ..Default::default() };
            meshgrid_with(&arrays, &opts).map(tuple)
        }
        "indices" if case.kwarg_or("sparse", false, Arg::bool) => {
            indices_sparse(case.arg(0).shape(), dtype(DType::I64)).map(tuple)
        }
        "indices" => {
            let opts = IndicesOpts { dtype: dtype(DType::I64), ..Default::default() };
            indices_with(case.arg(0).shape(), &opts).map(Value::from)
        }
        "fromfunction" => {
            let dtype = case.arg_or(1, DType::F64, Arg::dtype);
            let opts = FromFunctionOpts { dtype, ..Default::default() };
            fromfunction_with(|args| Ok(args.to_vec()), case.arg(0).shape(), &opts).map(tuple)
        }
        "fromfunction sum" => {
            let sum = |p: &[NdArray]| umath::add(&p[0], &umath::multiply(2, &p[1])?);
            fromfunction(sum, case.arg(0).shape()).map(Value::from)
        }
        "mgrid" => mgrid(&slices()).map(Value::from),
        "ogrid" => ogrid(&slices()).map(tuple),
        "grid_slice" | "ogrid slice" => grid_slice(grid_of(case.arg(0))).map(Value::from),
        "r_" => r_(&items()?).map(Value::from),
        "c_" => c_(&items()?).map(Value::from),
        "ix_" => ix_(&arrays()).map(tuple),
        other => unknown(other),
    }
}

fn grids() -> Report {
    golden!("manip_grids").layout().report(grid_case)
}

#[test]
fn grids_golden() {
    now(grids());
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(grids());
}
