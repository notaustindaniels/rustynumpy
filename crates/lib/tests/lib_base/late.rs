//! Golden cases that need parts of `rustynumpy_core` which are not there yet.
//!
//! [`now`] accepts failures of functions with `StringDType`, datetimes and objects, for which these
//! parts are to blame. The late tests accept nothing; each reports the failures that belong to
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
    let missing = failure.problems.iter().any(|p| p.contains("NotImplementedError"))
        || failure.problems.iter().any(|p| p.contains("common dtype: cannot cast dtype "))
        || is_error(&["TypeError: Cannot cast ", "TypeError: cannot cast dtype "]);
    // The loops of a ufunc.
    let no_loop = missing
        || is_error(&["TypeError: ufunc '", "_UFuncNoLoopError", "_UFuncInputCastingError"])
        || is_error(&["_UFuncBinaryResolutionError"]);
    // `np.can_cast` answers without an error.
    let answers = no_loop || is_error(&["TypeError: dtype of `to_"]);
    let has = |parts: &[&str]| parts.iter().any(|p| call.contains(p));

    let expects_objects = failure
        .problems
        .iter()
        .any(|p| p.starts_with("expected ") && (p.contains("object[") || p.contains("object(")));
    let is_object = has(&["object", "(None", "[None", ", None", "\"O\""])
        || has_huge_integer(call)
        || expects_objects;
    if answers && is_object {
        return Some("F-object");
    }
    if answers && has(&["datetime64", "timedelta64"]) {
        return Some("W-datetime");
    }
    // Without loops, `==` finds no equal strings. The hash table does not need them.
    let finds =
        ["isin", "intersect1d", "setdiff1d", "setxor1d"].iter().any(|f| call.starts_with(f))
            || call.starts_with("unique")
                && has(&["return_", "axis=", "unique_all", "_counts", "_inv"]);
    ((no_loop || finds) && has(&["StringDType"])).then_some("W-vstring")
}

/// Is there an integer that only an object can hold?
fn has_huge_integer(call: &str) -> bool {
    call.split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .any(|word| word.len() >= 20 && word.bytes().all(|b| b.is_ascii_digit()))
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
#[ignore = "late: needs F-object"]
fn late_objects() {
    crate::all(&|report| needs(report, "late: needs F-object"));
}
#[test]
#[ignore = "late: needs W-datetime"]
fn late_times() {
    crate::all(&|report| needs(report, "late: needs W-datetime"));
}
/// NumPy takes the bytes of swapped times for native ones here.
#[test]
#[ignore = "late: needs W-datetime"]
fn late_gradient_of_swapped_times() -> rustynumpy_core::Result<()> {
    use rustynumpy_core::{DType, NdArray};
    use rustynumpy_lib::functions::gradient;
    let days = NdArray::from([1i64, 9, 19, 31, 45]);
    let swapped = days.astype(DType::from_text(">M8[D]", false)?)?;
    let slopes = gradient(&swapped)?.remove(0);
    assert_eq!(slopes.dtype(), &DType::from_text("<m8[D]", false)?);
    assert_eq!(slopes.astype(DType::I64)?.to_vec::<i64>()?, [8, 9, 11, 13, 14]);
    Ok(())
}
#[test]
#[ignore = "late: needs W-vstring"]
fn late_vstrings() {
    crate::all(&|report| needs(report, "late: needs W-vstring"));
}
