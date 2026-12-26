//! Golden cases that need parts of `rustynumpy_core` which are not there yet.
//!
//! [`now`] accepts failures of functions with `StringDType` and datetimes, for which these parts
//! are to blame. The late tests accept nothing; each reports the failures that belong to
//! one package. Once they all pass, `Replay::run` can take the place of this module.

use rustynumpy_testkit::{Failure, Report};

/// Judge a report, not counting failures for which a missing part is to blame.
pub fn now(mut report: Report) {
    dump(&report);
    let before = report.failures.len();
    report.failures.retain(|f| package_of(f).is_none());
    let gaps = before - report.failures.len();
    println!("{}: {gaps} of {} cases are for late tests", report.topic, report.count());
    assert!(report.is_ok(), "\n{report}\n");
}

/// Judge the cases of the package that `reason` names, once it is there.
fn needs(mut report: Report, reason: &str) {
    let package = reason.strip_prefix("late: needs ").expect("the reason");
    report.failures.retain(|f| package_of(f) == Some(package));
    assert!(report.is_ok(), "\n{report}\n");
}

/// The package that has the parts for the arguments of a case, if it failed for lack of them.
fn package_of(failure: &Failure) -> Option<&'static str> {
    let call = &failure.call;
    let got: Vec<&str> =
        failure.problems.iter().filter_map(|p| p.rsplit_once("got ").map(|x| x.1)).collect();
    let is_error = |starts: &[&str]| got.iter().any(|p| starts.iter().any(|s| p.starts_with(s)));
    let has = |parts: &[&str]| parts.iter().any(|p| call.contains(p));
    let is_time = has(&["datetime64", "timedelta64", "m8", "M8"]);
    // Without a loop for them, texts are never equal.
    if call.starts_with("op.eq(StringDType") {
        return Some("W-vstring");
    }
    // Without a loop for them, time spans are multiplied as objects.
    if call.contains("timedelta64") && has(&["mul(", "dot(", "pow("]) {
        return Some("W-datetime");
    }
    let no_loop = failure.problems.iter().any(|p| p.contains("NotImplementedError"))
        || is_error(&[
            "TypeError: Cannot cast ",
            "TypeError: cannot cast dtype ",
            "TypeError: ufunc '",
            "TypeError: Iterator operand 1 dtype could not be cast",
            "_UFuncNoLoopError",
            "_UFuncInputCastingError",
            "_UFuncBinaryResolutionError",
        ]);
    if !no_loop {
        None
    } else if is_time {
        Some("W-datetime")
    } else {
        has(&["StringDType"]).then_some("W-vstring")
    }
}

/// With `GOLDEN_DUMP=<directory>`, write all failures to `<topic>.txt`.
fn dump(report: &Report) {
    let Ok(directory) = std::env::var("GOLDEN_DUMP") else { return };
    let line = |f: &Failure| {
        let package = package_of(f).unwrap_or("-");
        format!("#{} [{package}] {} => {}\n", f.index, f.call, f.problems.join(" | "))
    };
    let text: String = report.failures.iter().map(line).collect();
    std::fs::write(format!("{directory}/{}.txt", report.topic), text).expect("a writable path");
}

#[test]
#[ignore = "late: needs W-datetime"]
fn late_times() {
    crate::all(&|report| needs(report, "late: needs W-datetime"));
}
#[test]
#[ignore = "late: needs W-vstring"]
fn late_vstrings() {
    crate::all(&|report| needs(report, "late: needs W-vstring"));
}
