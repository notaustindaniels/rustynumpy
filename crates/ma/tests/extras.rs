//! Scenarios with the functions of `numpy.ma.extras`.

mod operations;
mod scenario;

use rustynumpy_testkit::{Case, Tol, golden, unknown};

/// The matrix product behind covariances adds in another order than OpenBLAS.
fn products(case: &Case) -> Tol {
    let is_covariance =
        |i| matches!(&*case.arg(i).items().remove(0).str(), "e.cov" | "e.corrcoef");
    if (0..case.num_args()).any(is_covariance) { Tol::Norm(1e-14) } else { Tol::Exact }
}

macro_rules! scenarios {
    ($($(#[$attribute:meta])* $name:ident: $topic:literal;)*) => {$(
        #[test]
        $(#[$attribute])*
        fn $name() {
            golden!($topic).tolerance(products).run(|case| match case.op() {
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
    functions: "ma_extras";
    apply: "ma_extras_apply";
    text: "ma_extras_text";
    objects: "ma_extras_objects";
    times: "ma_extras_times";
    random: "ma_extras_random";
    random_objects: "ma_extras_random_objects";
    random_times: "ma_extras_random_times";
}
