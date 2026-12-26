//! Golden cases that need parts of the crate which are still stubs.
//!
//! [`now`] accepts failures that only say that such a part is missing. The late tests
//! made by [`late_tests!`] accept nothing; each reports the failures that belong to one
//! package. Once they all pass, `Replay::run` can take the place of this module.

use rustynumpy_testkit::{Failure, Report};

/// Judge a report, not counting failures for which a missing part is to blame.
pub fn now(mut report: Report) {
    dump(&report);
    let before = report.failures.len();
    report.failures.retain(|f| !is_gap(f));
    let gaps = before - report.failures.len();
    println!("{}: {gaps} of {} cases are for late tests", report.topic, report.count());
    assert!(report.is_ok(), "\n{report}\n");
}

/// Judge the cases of the package that `reason` names, once it is there.
pub fn needs(mut report: Report, reason: &str) {
    let package = reason.strip_prefix("late: needs ").expect("the reason");
    report.failures.retain(|f| package_of(f) == Some(package));
    assert!(report.is_ok(), "\n{report}\n");
}

/// Does the failure come from a conversion or ufunc that does not exist yet?
fn is_gap(failure: &Failure) -> bool {
    let missing = |problem: &String| {
        let got = problem.rsplit("got ").next().unwrap_or_default();
        got.starts_with("NotImplementedError")
            || got.starts_with("TypeError: Cannot cast ")
            || got.starts_with("TypeError: cannot cast dtype ")
            || got.starts_with("TypeError: ufunc '") && failure.call.contains("object[")
            || got.starts_with("_UFuncInputCastingError") && failure.call.contains("timedelta64[")
    };
    failure.problems.iter().any(missing) && package_of(failure).is_some()
}

fn package_of(failure: &Failure) -> Option<&'static str> {
    let text = format!("{} {}", failure.call, failure.problems.join(" "));
    let has = |part: &str| text.contains(part);
    Some(match () {
        _ if has("Cannot cast ufunc") && failure.call.contains("timedelta64[") => "W-datetime",
        // Differences of things that are not numbers.
        _ if has("ufunc '") => "F-object",
        _ if has("StringDType") => "W-vstring",
        _ if has("datetime64") || has("timedelta64") => "W-datetime",
        _ if has("object[") || has("object(") || has("dtype object") || has("dtype('O')") => {
            "F-object"
        }
        _ if has(": object @") || has("objects from ") || has("elements of an object array") => {
            "F-object"
        }
        _ => return None,
    })
}

/// With `GOLDEN_DUMP=<directory>`, write all failures to `<topic>.txt`.
pub fn dump(report: &Report) {
    let Ok(directory) = std::env::var("GOLDEN_DUMP") else { return };
    let line = |f: &Failure| format!("#{} {} => {}\n", f.index, f.call, f.problems.join(" | "));
    let text: String = report.failures.iter().map(line).collect();
    std::fs::write(format!("{directory}/{}.txt", report.topic), text).expect("a writable path");
}

/// Ignored tests that replay all topics once a package is there. `$all` gets a function
/// for the reports.
macro_rules! late_tests {
    ($all:path) => {
        $crate::gaps::late_tests!($all;
            late_objects "late: needs F-object", late_times "late: needs W-datetime",
            late_vstrings "late: needs W-vstring");
    };
    ($all:path; $($name:ident $reason:literal),*) => {$(
        #[test]
        #[ignore = $reason]
        fn $name() {
            $all(&|report| $crate::gaps::needs(report, $reason));
        }
    )*};
}
pub(crate) use late_tests;
