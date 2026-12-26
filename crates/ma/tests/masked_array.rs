//! Scenarios with masked arrays: data, mask, fill value and flags after every step.

mod scenario;

use rustynumpy_testkit::{Value, golden, unknown};

macro_rules! scenarios {
    ($($(#[$attribute:meta])* $name:ident: $topic:literal;)*) => {$(
        #[test]
        $(#[$attribute])*
        fn $name() {
            golden!($topic).run(|case| match case.op() {
                "scenario" => {
                    Ok(scenario::run((0..case.num_args()).map(|i| case.arg(i)).collect()))
                }
                "texts" => {
                    let steps = scenario::run((0..case.num_args()).map(|i| case.arg(i)).collect());
                    let Value::List(steps) = steps else { unreachable!() };
                    let result = |step| match step {
                        Value::Tuple(parts) => parts.into_iter().next().expect("two parts"),
                        _ => unreachable!(),
                    };
                    Ok(Value::List(steps.into_iter().skip(1).map(result).collect()))
                }
                op => unknown(op),
            });
        }
    )*};
}

scenarios! {
    chosen: "masked_array";
    edge_cases: "masked_edge_cases";
    numpy_tests: "masked_numpy_tests";
    #[ignore = "late: needs F-object"]
    numpy_tests_objects: "masked_numpy_tests_objects";
    numpy_tests_times: "masked_numpy_tests_times";
    print: "masked_print";
    constructors: "masked_constructors";
    #[ignore = "late: needs F-object"]
    constructors_objects: "masked_constructors_objects";
    #[ignore = "late: needs W-datetime"]
    constructors_times: "masked_constructors_times";
    constructors_texts: "masked_constructors_texts";
    convert: "masked_convert";
    #[ignore = "late: needs F-object"]
    convert_objects: "masked_convert_objects";
    #[ignore = "late: needs W-datetime"]
    convert_times: "masked_convert_times";
    #[ignore = "late: needs F-object"]
    print_objects: "masked_print_objects";
    #[ignore = "late: needs W-datetime"]
    print_times: "masked_print_times";
    #[ignore = "late: needs W-vstring"]
    print_vstrings: "masked_print_vstrings";
    random: "masked_array_random";
    #[ignore = "late: needs F-object"]
    random_objects: "masked_array_objects";
    #[ignore = "late: needs W-datetime"]
    random_times: "masked_array_times";
    #[ignore = "late: needs W-vstring"]
    random_vstrings: "masked_array_vstrings";
}
