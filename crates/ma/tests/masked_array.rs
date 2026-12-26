//! Scenarios with masked arrays: data, mask, fill value and flags after every step.

mod scenario;

use rustynumpy_testkit::{golden, unknown};

macro_rules! scenarios {
    ($($(#[$attribute:meta])* $name:ident: $topic:literal;)*) => {$(
        #[test]
        $(#[$attribute])*
        fn $name() {
            golden!($topic).run(|case| match case.op() {
                "scenario" => {
                    Ok(scenario::run((0..case.num_args()).map(|i| case.arg(i)).collect()))
                }
                op => unknown(op),
            });
        }
    )*};
}

scenarios! {
    chosen: "masked_array";
    random: "masked_array_random";
    #[ignore = "late: needs F-object"]
    random_objects: "masked_array_objects";
    #[ignore = "late: needs W-datetime"]
    random_times: "masked_array_times";
    #[ignore = "late: needs W-vstring"]
    random_vstrings: "masked_array_vstrings";
}
