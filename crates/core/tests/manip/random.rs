//! Random calls of all functions.

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Report, Value, golden, unknown};

use crate::{edit, grids, join, now, spaces, twodim, without_fma};

fn any_case(case: &Case) -> Result<Value> {
    match case.op() {
        "linspace" | "logspace" | "geomspace" => spaces::space_case(case),
        "insert" | "delete" => edit::insert_case(case),
        "flip" | "rot90" | "roll" | "trim_zeros" => edit::flip_case(case),
        "take_along_axis" | "put_along_axis" => edit::along_axis_case(case),
        "stack" | "unstack" | "vstack" | "hstack" | "dstack" | "column_stack" => {
            join::stack_case(case)
        }
        "block" | "block_slicing" => join::block_case(case),
        "split" | "array_split" | "tile" | "append" => join::split_case(case),
        "meshgrid" | "indices" | "ix_" | "mgrid" | "ogrid" | "grid_slice" | "r_" | "c_" => {
            grids::grid_case(case)
        }
        "eye" | "tri" | "tril" | "triu" | "tril_indices" | "triu_indices" | "diag" | "diagflat"
        | "vander" | "fill_diagonal" => twodim::twodim_case(case),
        other => unknown(other),
    }
}

fn random() -> Report {
    golden!("manip_random").layout().report(any_case)
}

#[test]
fn random_golden() {
    without_fma("random::random_golden", || now(random()));
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(random());
}
