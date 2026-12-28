"""Measure the old port and explain changes against the actual host NumPy.

For strict pairwise verification use numpy_tests.py compare --preserve-passes.
This additional comparison reports every changed pass, including changes in
collection and markers when the old port had the wrong long double ABI.
"""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

from numpy_tests import Results, Suite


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
    args = parser.parse_args()
    if args.action == "measure":
        return measure(args)
    return compare(
        *(Results.load(path) for path in (args.before, args.after, args.reference))
    )


if __name__ == "__main__":
    sys.exit(main())
