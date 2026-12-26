//! Random calls on objects: `tools/golden/gen_object_random.py`.

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Value, golden};

fn answer(case: &Case) -> Result<Value> {
    match case.op() {
        "astype" | "setitem" | "fill" | "assign" | "array" | "tolist" => super::casts::answer(case),
        name if name.contains('.') => super::loops::answer(case),
        _ => super::values::answer(case),
    }
}

#[test]
fn random_calls() {
    golden!("object_random").run(answer);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn random_calls_with_times() {
    golden!("object_random_times").run(answer);
}
