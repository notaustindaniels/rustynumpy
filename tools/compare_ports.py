"""Measure the old port and explain changes against the actual host NumPy.

For strict pairwise verification use numpy_tests.py compare --preserve-passes.
This additional comparison reports every changed pass, including changes in
collection and markers when the old port had the wrong long double ABI.
Use references in Linux CI to check both a stored and a live NumPy wheel.
"""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

from numpy_tests import BASELINE, Results, Suite


def measure(options):
    """Run the historical checkout's own unmodified runner from its root."""
    directory = options.directory.resolve()
    configuration = directory / "tests/suite.ini"
    expected = set(Suite("rustynumpy", directory, configuration, options).files())
    output = Path("build/numpy-tests.json")
    if not expected or not configuration.exists() or output.exists():
        raise SystemExit("Prepare a fresh historical checkout before measuring it")
    command = [
        sys.executable,
        "tools/numpy_tests.py",
        "run",
        "--fresh",
        "--directory",
        str(directory),
    ]
    if options.memory:
        command += ["--memory", str(options.memory)]
    if options.jobs:
        command += ["--jobs", str(options.jobs)]
    result = subprocess.run(command, check=False)
    # The old code fails Cython and C tests when their compilers are present.
    # Its exit code 1 is a measurement only if we have the entire report.
    if result.returncode not in (0, 1) or not output.exists():
        raise SystemExit(f"Historical test driver exited with {result.returncode}")
    old = Results.load(output)
    if old.files.keys() != expected:
        raise SystemExit(
            f"Incomplete historical report: {sorted(expected ^ old.files.keys())}"
        )
    counts = Counter(o.kind for tests in old.files.values() for o in tests.values())
    print(f"Historical test driver returned {result.returncode} with {dict(counts)}")
    if counts["crashed"] or counts["timeout"] or not counts["passed"]:
        raise SystemExit("Invalid historical run")


def matches_reference(file, test, after, reference):
    """Only consider exact, non-failure outcomes in two complete collections."""
    current = after.files.get(file, {})
    wheel = reference.files.get(file, {})
    if not current or "" in current or current.keys() != wheel.keys():
        return False
    if test not in current:
        return True  # Both collected exactly the same other IDs in this file.
    now = current[test]
    expected = wheel[test]
    return (
        now.kind in ("skipped", "xfailed")
        and now.kind == expected.kind
        and bool(now.message)
        and now.message == expected.message
    )


def passes(report):
    return {
        (file, test)
        for file, tests in report.files.items()
        for test, outcome in tests.items()
        if test and outcome.passes
    }


def host_skip(file, test, absent, after, reference):
    """Return the shared skip reason, including disabled CPU targets.

    NumPy puts the vector width in the class name only if the target is
    enabled. Require the corresponding skipped ID on both builds, with
    exactly matching collections and reasons, before attributing a stored
    pass to this host's missing instructions.
    """
    if not absent:
        return None
    if file == "_core/tests/test_simd.py" and test not in reference.files.get(file, {}):
        targets = reference.about.get("simd targets", {})
        for name, bits in (("X86_V3", 256), ("X86_V4", 512)):
            if name in absent and name in targets and targets[name] is None:
                test = test.replace(f"_{bits}_{name}_", f"__{name}_", 1)
    actual = after.outcome(file, test)
    if actual.kind == "skipped" and matches_reference(file, test, after, reference):
        return actual.message
    return None


def references(after, reference, stored):
    """Check two wheel baselines without changing test selection on either side.

    Keep the committed pass set, including XPASS, and add every pass seen on
    this host (including f2py). The historical wheel may have more CPU features.
    A shared skip must include the exact reason and the complete list of IDs.
    """
    if (
        not after.about["rustynumpy version"]
        or reference.about["rustynumpy version"]
        or stored.about["rustynumpy version"]
    ):
        raise ValueError("Expected a port and two NumPy wheels")
    for key in ("platform", "numpy version"):
        if not after.about[key] == reference.about[key] == stored.about[key]:
            raise ValueError(f"Cannot compare different {key} values")
    for key in ("python version", "cpu features"):
        if after.about[key] != reference.about[key]:
            raise ValueError(f"Different host {key} values")
    if after.about.get("simd targets") != reference.about.get("simd targets"):
        raise ValueError("Different host SIMD targets")
    # Archived reports from the port with an empty targets table predate
    # this field. Only those reports can classify the old gap as an omission.
    legacy = "simd targets" not in after.about and "simd targets" not in reference.about
    current, wheel, saved = map(passes, (after, reference, stored))
    if not current or not wheel or not saved:
        raise ValueError("Empty test results")
    if after.files.keys() != reference.files.keys():
        raise ValueError("Port and wheel ran different test files")

    for report in (after, reference):
        for file, rows in report.files.items():
            for test, outcome in rows.items():
                if outcome.kind in ("crashed", "timeout", "error"):
                    raise ValueError(f"{file}::{test} {outcome.kind} in live report")

    absent = set(stored.about["cpu features"]) - set(reference.about["cpu features"])
    shared = 0
    required = wheel | saved
    unexpected = {
        (file, test)
        for baseline in (reference, stored)
        for file, test, _ in baseline.new_failures(after)
    }
    failed = 0
    omitted = 0
    for file, test in sorted((required - current) | unexpected):
        actual = after.outcome(file, test)
        if legacy and file == "_core/tests/test_simd.py" and after.files.get(file) == {}:
            omitted += 1
        elif reason := host_skip(file, test, absent, after, reference):
            print(f"{file}::{test} skipped on both builds here: {reason}")
            shared += 1
        else:
            print(f"REGRESSION {file}::{test} {actual.kind} {actual.message or ''}")
            failed += 1
    print(
        f"{len(saved)} stored and {len(wheel)} same-host passes including XPASS, "
        f"{len(required & current)} of {len(required)} distinct passes preserved"
    )
    print(
        f"{omitted} documented omissions, {shared} identical host skips, "
        f"{failed} regressions"
    )
    return bool(failed)


def compare(before, after, reference):
    if [r.about["package"] for r in (before, after, reference)] != [
        "rustynumpy",
        "rustynumpy",
        "numpy",
    ]:
        raise ValueError("Expected two ports and a NumPy wheel")
    for key in ("platform", "python version", "numpy version"):
        if not before.about[key] == after.about[key] == reference.about[key]:
            raise ValueError(f"Cannot compare different {key} values")
    old, new, wheel = map(passes, (before, after, reference))
    if not old or not new or not wheel:
        raise ValueError("Empty test results")
    changes = old - new
    regressions = 0
    for file, test in sorted(changes):
        actual = after.outcome(file, test)
        expected = reference.outcome(file, test)
        matches = matches_reference(file, test, after, reference)
        regressions += not matches
        label = "matches wheel" if matches else "REGRESSION"
        print(
            f"{file}::{test}  {before.outcome(file, test).kind} -> {actual.kind}  "
            f"(NumPy {expected.kind}, {label})\n  {actual.message or ''}"
        )
    print(
        f"{len(old)} previous passes including XPASS, {len(new)} current, {len(new - old)} gained"
    )
    print(
        f"{len(old & wheel)} passed with both previous port and wheel, {len(changes & wheel)} lost"
    )
    print(
        f"{len(changes)} previous passes changed, {len(changes) - regressions} match the wheel, {regressions} regressions"
    )
    return bool(regressions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    record = modes.add_parser(
        "measure", help="run from a freshly built historical checkout"
    )
    record.add_argument("directory", type=Path)
    record.add_argument("--memory", type=int)
    record.add_argument("-j", "--jobs", type=int)
    check = modes.add_parser(
        "compare", help="compare three full reports from one runner"
    )
    for key in ("before", "after", "reference"):
        check.add_argument(key, type=Path)
    refs = modes.add_parser(
        "references", help="check a full run against live and stored NumPy wheels"
    )
    refs.add_argument("after", type=Path)
    refs.add_argument("reference", type=Path)
    refs.add_argument("--stored", type=Path, default=BASELINE)
    args = parser.parse_args()
    if args.action == "measure":
        return measure(args)
    if args.action == "references":
        return references(
            Results.load(args.after),
            Results.load(args.reference),
            Results.load(args.stored),
        )
    return compare(
        *(Results.load(path) for path in (args.before, args.after, args.reference))
    )


if __name__ == "__main__":
    sys.exit(main())
