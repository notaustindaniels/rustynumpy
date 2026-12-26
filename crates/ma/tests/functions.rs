//! Scenarios with the functions and operators of masked arrays.

mod operations;
mod scenario;

use rustynumpy_testkit::{golden, unknown};

macro_rules! scenarios {
    ($($(#[$attribute:meta])* $name:ident: $topic:literal;)*) => {$(
        #[test]
        $(#[$attribute])*
        fn $name() {
            golden!($topic).run(|case| match case.op() {
                "scenario" => {
                    let steps = (0..case.num_args()).map(|i| case.arg(i)).collect();
                    Ok(scenario::run_with(steps, operations::step))
                }
                op => unknown(op),
            });
        }
    )*};
}

scenarios! {
    ufuncs: "ma_ufuncs";
    operators: "ma_operators";
    reductions: "ma_reductions";
    functions: "ma_functions";
    #[ignore = "late: needs W-strings"]
    text: "ma_text";
    random: "ma_operations_random";
    #[ignore = "late: needs F-object"]
    random_objects: "ma_operations_objects";
    #[ignore = "late: needs W-datetime"]
    random_times: "ma_operations_times";
}
