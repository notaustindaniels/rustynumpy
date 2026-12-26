//! `diff`, `gradient`, `trapezoid`, `unwrap`, `angle`, `sinc`, `i0`, windows, `fix`, ...

use rustynumpy_core::Result;
use rustynumpy_core::args::Axis;
use rustynumpy_lib::functions::*;
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{array, either, now, operand, scalar, tuple, value};

pub fn case(case: &Case) -> Result<Value> {
    let x = || value(case.arg(0));
    let axis = |default: Axis| case.kwarg_or("axis", default, Arg::axis);
    let out =
        || OutOpts { out: either(case, 1, "out", None, Arg::opt_array), ..Default::default() };
    match case.op() {
        "diff" => {
            let edge = |name| case.opt_kwarg(name).map(array).transpose();
            let opts = DiffOpts {
                n: either(case, 1, "n", 1, Arg::isize),
                axis: axis((-1).into()),
                prepend: edge("prepend")?,
                append: edge("append")?,
                ..Default::default()
            };
            diff_with(x(), &opts)
        }
        "gradient" => {
            let opts = GradientOpts {
                varargs: case.args().into_iter().skip(1).map(operand).collect(),
                axis: axis(Axis::None),
                edge_order: case.kwarg_or("edge_order", 1, Arg::isize),
                ..Default::default()
            };
            let mut parts = gradient_with(x(), &opts)?;
            return Ok(if parts.len() == 1 { parts.remove(0).into() } else { tuple(parts) });
        }
        "trapezoid" => {
            let opts = TrapezoidOpts {
                x: case.opt_arg(1).or_else(|| case.opt_kwarg("x")).map(array).transpose()?,
                dx: case.kwarg_or("dx", 1.0.into(), operand),
                axis: axis((-1).into()),
                ..Default::default()
            };
            trapezoid_with(x(), &opts)
        }
        "unwrap" => {
            let default = UnwrapOpts::default();
            let opts = UnwrapOpts {
                discont: case.opt_kwarg("discont").map(operand),
                axis: axis((-1).into()),
                period: case.kwarg_or("period", default.period, operand),
                ..Default::default()
            };
            unwrap_with(x(), &opts)
        }
        "angle" => {
            let deg = either(case, 1, "deg", false, Arg::bool);
            angle_with(x(), &AngleOpts { deg, ..Default::default() })
        }
        "sinc" => sinc(x()),
        "i0" => i0(x()),
        "bartlett" => bartlett(operand(case.arg(0))),
        "blackman" => blackman(operand(case.arg(0))),
        "hamming" => hamming(operand(case.arg(0))),
        "hanning" => hanning(operand(case.arg(0))),
        "kaiser" => kaiser(operand(case.arg(0)), operand(case.arg(1))),
        "fix" => fix_with(x(), &out()),
        "isposinf" => isposinf_with(x(), &out()),
        "isneginf" => isneginf_with(x(), &out()),
        other => return unknown(other),
    }
    .map(scalar)
}

fn replay() -> Report {
    golden!("functions").layout().report(case)
}

/// Does a case multiply complex numbers by each other? NumPy does that with fused operations
/// if the CPU has them, and so does the port. The results were recorded without them.
fn is_complex_product(call: &str) -> bool {
    call.starts_with("trapezoid(") && call.contains(", x=") && call.contains("complex")
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(replay());
}

#[test]
fn golden_functions() {
    let mut report = replay();
    if std::env::var_os(LEVEL).is_none_or(|v| v != "v2") {
        report.failures.retain(|f| !is_complex_product(&f.call));
    }
    now(report);
}

/// A CPU level without fused operations.
const LEVEL: &str = "RUSTYNUMPY_CPU";

#[test]
fn golden_functions_without_fused_operations() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "functions::golden_functions", "--nocapture"])
        .env(LEVEL, "v2")
        .env_remove("GOLDEN_DUMP")
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(output.status.success(), "{}{}", text(&output.stdout), text(&output.stderr));
}
