"""Run NumPy's own test suite and compare every outcome with that of real NumPy.

    python tools/acceptance/run.py [-n JOBS] [--only TEXT]... [--write-baseline]

Run it with the interpreter whose `numpy` is to be judged. `baseline.txt.gz` holds
the outcomes of the official NumPy 2.5.3 wheel, written with --write-baseline.
Exit code 0: every test did what it does there.
"""

import argparse
import collections
import gzip
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
BASELINE = HERE / "baseline.txt.gz"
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


def run(jobs, only):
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
        path = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))
        env = dict(os.environ, ACCEPTANCE_OUT=str(out), PYTHONPATH=path)
        subprocess.run(command, env=env, cwd=tmp, check=False)
        if not out.exists():
            sys.exit("pytest did not finish")
        return read(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-n", "--jobs", default=os.cpu_count(), type=int)
    parser.add_argument("--only", action="append", default=[], help="path below numpy/, e.g. fft/tests")
    parser.add_argument("--save", type=pathlib.Path, help="write all outcomes to this file")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--show", type=int, default=40, help="number of differences to list")
    args = parser.parse_args()

    got = run(args.jobs, args.only)
    text = "".join(f"{o}\t{n}\n" for n, o in sorted(got.items()))
    if args.save:
        args.save.write_text(text, encoding="utf8")
    if args.write_baseline:
        BASELINE.write_bytes(gzip.compress(text.encode(), 9, mtime=0))
        print(f"{len(got)} outcomes written to {BASELINE}")
        return 0

    want = read(BASELINE)
    if args.only:
        want = {n: o for n, o in want.items() if any(n.startswith(p.rstrip("/")) for p in args.only)}
    differences = [(n, o, got.get(n, "missing")) for n, o in sorted(want.items()) if got.get(n) != o]
    unknown = sorted(set(got) - set(want))
    by_file = collections.Counter(n.split("::")[0] for n, _, _ in differences)
    print(f"\n{len(want) - len(differences)} of {len(want)} tests do what they do in NumPy 2.5.3")
    for name, count in by_file.most_common():
        print(f"{count:7} {name}")
    for nodeid, expected, actual in differences[: args.show]:
        print(f"  {nodeid}: {actual}, in NumPy {expected}")
    if len(differences) > args.show:
        print(f"  ... and {len(differences) - args.show} more")
    if unknown:
        print(f"{len(unknown)} tests are not in the baseline, e.g. {unknown[0]}")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
