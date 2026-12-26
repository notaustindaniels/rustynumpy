"""Run NumPy's own test suite and compare every outcome with that of real NumPy.

    python tools/acceptance/run.py [-n JOBS] [--only PATH]... [--save FILE] [--write-baseline]

Run it with the interpreter whose `numpy` is to be judged. `baseline.txt.gz` holds
the outcomes of the official NumPy 2.5.3 wheel, written with --write-baseline.
`expected.txt` lists the tests that are meant to differ, with the reasons.
Exit code 0: every other test did what it does there, and all of the listed ones differ.
"""

import argparse
import collections
import gzip
import importlib.util
import os
import pathlib
import resource
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
BASELINE = HERE / "baseline.txt.gz"
EXPECTED = HERE / "expected.txt"
DIRECTORIES = """_core lib linalg fft random polynomial ma matrixlib testing .""".split()
# Not applicable to a port: tests of the C API and ABI, of f2py, and of the
# universal intrinsics that only NumPy's C code uses.
EXCLUDED = {
    "_core/tests/test_simd.py",
    "_core/tests/test_simd_module.py",
    "_core/tests/test_limited_api.py",
    "_core/tests/test_cython.py",
    "_core/tests/test_mem_policy.py",
    "_core/tests/test_array_interface.py::test_cstruct",
}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    outcomes = {}
    with opener(path, "rt", encoding="utf8") as f:
        for line in f:
            outcome, nodeid = line.rstrip("\n").split("\t", 1)
            outcomes[nodeid] = outcome
    return outcomes


def run(jobs, only, timeout):
    root = pathlib.Path(importlib.util.find_spec("numpy").submodule_search_locations[0])
    paths = [root / d / "tests" for d in DIRECTORIES]
    command = [sys.executable, "-m", "pytest", "-q", "--tb=no", "-rN", "--disable-warnings", "-p", "no:cacheprovider"]
    command += ["-p", "outcomes", "-n", str(jobs), f"--rootdir={root}", "-W", "ignore::pytest.PytestWarning"]
    for name in sorted(EXCLUDED):
        flag = "--deselect" if "::" in name else "--ignore"
        command += [f"{flag}={name if '::' in name else root / name}"]
    if only:
        command += [str(root / o) for o in only]
    else:
        command += [str(p) for p in paths if p.is_dir()]
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "outcomes.txt"
        # Absolute, because the tests run in another directory.
        entries = filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))
        path = os.pathsep.join([str(HERE), *map(os.path.abspath, entries)])
        env = dict(os.environ, ACCEPTANCE_OUT=str(out), ACCEPTANCE_TIMEOUT=str(timeout), PYTHONPATH=path)
        subprocess.run(command, env=env, cwd=tmp, check=False, preexec_fn=limit_memory)
        if not out.exists():
            sys.exit("pytest did not finish")
        return read(out), read(pathlib.Path(f"{out}.reasons"))


def below(nodeid, path):
    """Whether a test belongs to a directory, file, class or function."""
    path = path.rstrip("/")
    return nodeid == path or nodeid.startswith((f"{path}/", f"{path}::", f"{path}["))


def read_expected():
    """The paths in `expected.txt`."""
    lines = map(str.strip, EXPECTED.read_text(encoding="utf8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def limit_memory():
    """Turns runaway allocations into a MemoryError instead of a dead machine."""
    limit = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-n", "--jobs", default=os.cpu_count(), type=int)
    parser.add_argument("--only", action="append", default=[], metavar="PATH",
                        help="path below numpy/, e.g. fft/tests or fft/tests/test_helper.py::TestFFTShift")
    parser.add_argument("--save", type=pathlib.Path, metavar="FILE",
                        help="write all outcomes to this file, and the errors to FILE.reasons")
    parser.add_argument("--timeout", type=float, default=600, help="seconds for one test")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--show", type=int, default=40, help="number of differences to list")
    args = parser.parse_args()

    want = {} if args.write_baseline else read(BASELINE)
    if args.only:
        want = {n: o for n, o in want.items() if any(below(n, p) for p in args.only)}
        if not want and not args.write_baseline:
            sys.exit("NumPy has no such tests: " + " ".join(args.only))
    got, reasons = run(args.jobs, args.only, args.timeout)
    text = "".join(f"{o}\t{n}\n" for n, o in sorted(got.items()))
    if args.save:
        args.save.write_text(text, encoding="utf8")
        errors = "".join(f"{r}\t{n}\n" for n, r in sorted(reasons.items()))
        pathlib.Path(f"{args.save}.reasons").write_text(errors, encoding="utf8")
    if args.write_baseline:
        BASELINE.write_bytes(gzip.compress(text.encode(), 9, mtime=0))
        print(f"{len(got)} outcomes written to {BASELINE}")
        return 0

    different = [n for n, o in sorted(want.items()) if got.get(n) != o]
    expected = read_expected()
    intended = {n for n in different if any(below(n, path) for path in expected)}
    differences = [(n, want[n], got.get(n, "missing")) for n in different if n not in intended]
    # Paths that --only leaves out say nothing, but without --only each must exist.
    outdated = [path for path in expected if not any(below(n, path) for n in intended)
                and (not args.only or any(below(n, path) for n in want))]
    unknown = sorted(set(got) - set(want))
    by_file = collections.Counter(n.split("::")[0] for n, _, _ in differences)
    print(f"\n{len(want) - len(different)} of {len(want)} tests do what they do in NumPy 2.5.3")
    if intended:
        print(f"{len(intended)} differ on purpose, see {EXPECTED.name}")
    if differences:
        print(f"{len(differences)} differ:")
    for name, count in by_file.most_common():
        print(f"{count:7} {name}")
    causes = collections.Counter(reasons[n].split(": ", 1)[-1][:150] for n, _, _ in differences if n in reasons)
    if causes:
        print("Most frequent errors:")
        for cause, count in causes.most_common(20):
            print(f"{count:7} {cause}")
    for nodeid, expected, actual in differences[: args.show]:
        print(f"  {nodeid}: {actual}, in NumPy {expected}" + (f" ({reasons[nodeid]})" if nodeid in reasons else ""))
    if len(differences) > args.show:
        print(f"  ... and {len(differences) - args.show} more")
    if unknown:
        print(f"{len(unknown)} tests are not in the baseline, e.g. {unknown[0]}")
    for path in outdated:
        print(f"  {path} no longer differs: remove it from {EXPECTED.name}")
    return 1 if differences or outdated else 0


if __name__ == "__main__":
    sys.exit(main())
