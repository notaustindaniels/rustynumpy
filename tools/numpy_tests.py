#!/usr/bin/env python3
"""Runs NumPy's own test suite against rustynumpy.

    python tools/numpy_tests.py prepare           # create the tests from NumPy's source
    python tools/numpy_tests.py run               # run all of them
    python tools/numpy_tests.py run test_dtype    # only that file
    python tools/numpy_tests.py run lib ma/tests/test_core.py::TestMaskedArray -k repr
    python tools/numpy_tests.py run --failing     # what passes with NumPy and did not here
    python tools/numpy_tests.py compare           # why tests fail that pass with NumPy
    python tools/numpy_tests.py compare test_dtype --all
    python tools/numpy_tests.py report --write    # update docs/COMPATIBILITY.md

``run`` keeps the outcomes in a file and replaces those of the tests that it runs, so
the suite can be run bit by bit. A test that crashes or hangs does not affect others.
``compare`` and ``report`` measure the outcomes against the baseline: what the same
tests do with NumPy itself, as recorded by ``baseline``. The interpreter is the one
that `dev.py` uses. It needs pytest and hypothesis, and NumPy for the baseline.
"""

import argparse
import collections
import gzip
import json
import lzma
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import dev
import vendor_numpy
from rewrite import Renamer
from vendor_numpy import NUMPY_VERSION, ROOT, Change, shown

WORKER = Path(__file__).resolve().with_name("test_worker.py")
OUTCOMES = ROOT / "build" / "numpy-tests.json"
BASELINE = ROOT / "tests" / "baseline" / f"numpy-{NUMPY_VERSION}.json.xz"
REPORT = ROOT / "docs" / "COMPATIBILITY.md"

# Changes to the tests other than renaming the package. None of them changes what
# is expected of the package.
TEST_CHANGES = [
    Change(
        "`load_library` is tested with NumPy's extension modules. Here they are all in "
        "one library, which is called `_rust`.",
        {
            "tests/test_ctypeslib.py": [
                (
                    "            '_multiarray_umath', np._core._multiarray_umath.__file__)\n",
                    "            '_rust', np._core._multiarray_umath.__file__)\n",
                ),
                (
                    "        test_cdll = load_library(\n            '_multiarray_tests', ",
                    "        test_cdll = load_library(\n            '_rust', ",
                ),
                (
                    "load_library('_multiarray_umath', loader_path)",
                    "load_library('_rust', loader_path)",
                ),
                (
                    "load_library(Path('_multiarray_umath'), loader_path)",
                    "load_library(Path('_rust'), loader_path)",
                ),
                (
                    "load_library('_multiarray_umath', Path(loader_path))",
                    "load_library('_rust', Path(loader_path))",
                ),
                (
                    "load_library(b'_multiarray_umath', loader_path)",
                    "load_library(b'_rust', loader_path)",
                ),
                ("f'_multiarray_umath{so_ext}'", "f'_rust{so_ext}'"),
            ]
        },
    ),
    Change(
        "The renaming has to recognise the name of the package.",
        {
            "_core/tests/test_multiarray.py": [
                ("of '(numpy.|)ndarray' objects is", "of '(numpy.ndarray|ndarray)' objects is")
            ]
        },
    ),
]

# Places where the word is data, not the name of the package.
KEEP = {
    # How old versions of NumPy print these, which the legacy modes imitate.
    "_core/tests/test_arrayprint.py": [
        "\"numpy.datetime64('2012')\"",
        "\"numpy.timedelta64(1,'s')\"",
    ],
    # The elements of an array have five characters.
    "ma/tests/test_core.py": ["('numpy',)", "'numpy']]"],
}

# The tests of what rustynumpy leaves out on purpose, see `vendor_numpy.EXCLUDED` and
# docs/DEVIATIONS.md. They count like all the others, but need not be looked into.
LEFT_OUT = {
    "`_simd`, which makes NumPy's internal vector instructions callable": [
        "_core/tests/test_simd.py",
        "_core/tests/test_simd_module.py",
    ],
    "the arena that NumPy keeps long strings of a StringDType array in": [
        "_core/tests/test_stringdtype.py::TestImplementation",
    ],
    "dtypes that are nested in more than 100 levels": [
        "_core/tests/test_dtype.py::TestMonsterType::test_deep_subarray_dtype_dealloc",
    ],
    "raw bytes that claim to contain objects": [
        "_core/tests/test_dtype.py::TestRecord::test_nonstructured_with_object",
    ],
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    command = commands.add_parser("prepare", help="create the tests in the package")
    command.set_defaults(action=prepare)
    vendor_numpy.add_source_option(command)
    add_package_options(command)

    command = commands.add_parser("run", help="run tests")
    command.set_defaults(action=run)
    command.add_argument(
        "tests",
        nargs="*",
        help="a file, a directory or the name of a file, and ::NAME for a class or a "
        "function in it (default: everything)",
    )
    command.add_argument("-k", metavar="EXPRESSION", help="run tests that match it, as in pytest")
    command.add_argument("-m", metavar="MARKERS", help="run tests with these markers, as in pytest")
    command.add_argument(
        "--failing",
        action="store_true",
        help="run tests that pass with NumPy but do not have such an outcome here",
    )
    command.add_argument("--fresh", action="store_true", help="forget all earlier outcomes")
    add_outcome_options(command)
    add_package_options(command)
    add_run_options(command)

    command = commands.add_parser("baseline", help="run the whole suite with NumPy")
    command.set_defaults(action=create_baseline)
    vendor_numpy.add_source_option(command)
    command.add_argument("--output", type=Path, default=BASELINE, metavar="FILE")
    add_run_options(command)

    command = commands.add_parser("compare", help="show why tests fail that pass with NumPy")
    command.set_defaults(action=compare)
    command.add_argument(
        "tests",
        nargs="*",
        help="a file, a directory or the name of a file (default: everything)",
    )
    command.add_argument("--all", action="store_true", help="list the tests instead of the reasons")
    command.add_argument(
        "--preserve-passes",
        action="store_true",
        help="fail for any previous PASS or XPASS no longer passing, without exclusions",
    )
    add_outcome_options(command)

    command = commands.add_parser("report", help="show how many tests pass in each file")
    command.set_defaults(action=report)
    command.add_argument(
        "--write",
        nargs="?",
        type=Path,
        const=REPORT,
        metavar="FILE",
        help=f"write it as Markdown (to {shown(REPORT)})",
    )
    add_outcome_options(command)

    options = parser.parse_args()
    # So that nothing is left behind and the outcomes are saved.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    if options.action in (compare, report) and hasattr(signal, "SIGPIPE"):
        # One may want to see only the beginning.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(options.action(options))


def add_package_options(parser):
    parser.add_argument("--package", default=vendor_numpy.PACKAGE, help="the name of the package")
    parser.add_argument("--directory", type=Path, help="where it is (default: python/PACKAGE)")


def add_run_options(parser):
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(4, os.cpu_count()),
        help="how many files to run at the same time (default: %(default)s)",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=60,
        help="the CPU time that a test may use; five times that if it is marked as slow "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--memory",
        type=int,
        default=default_memory(),
        metavar="GB",
        help="skip tests that say that they need more memory than this, and stop those "
        "that use much more without saying it. docs/COMPATIBILITY.md is about a run with "
        "10, which takes a machine with 16 GB: some tests use twice what they say, and there "
        "are several at the same time (default: %(default)s, which depends on the machine)",
    )


def default_memory():
    """Half of the machine's memory, but at most 6 GB. Few tests need more."""
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError):  # Windows does not have this
        return 4
    return min(6, total // (2 * 10**9))


def add_outcome_options(parser):
    parser.add_argument(
        "--outcomes",
        type=Path,
        default=OUTCOMES,
        metavar="FILE",
        help=f"where the outcomes are (default: {shown(OUTCOMES)})",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE,
        metavar="FILE",
        help=f"the outcomes with NumPy (default: {shown(BASELINE)})",
    )


# Preparing -------------------------------------------------------------------


def prepare(options):
    source = vendor_numpy.find_source(options.source)
    package = options.directory or ROOT / "python" / options.package
    if not (package / "__init__.py").exists():
        sys.exit(f"there is no package in {shown(package)}, create it with tools/vendor_numpy.py")
    renamer = Renamer(options.package)
    files = {"tests/suite.ini": renamer.references(vendor_numpy.read(source / "pytest.ini")).encode()}
    for path in sorted((source / "numpy").rglob("*")):
        name = path.relative_to(source / "numpy").as_posix()
        if path.is_file() and vendor_numpy.is_test(name) and not vendor_numpy.is_excluded(name):
            files[name] = prepare_file(renamer, name, path)
    changed = 0
    for name, content in files.items():
        path = package / name
        if not path.exists() or path.read_bytes() != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            changed += 1
    if options.package == "rustynumpy" and not (package.parent / ".dev-bin").is_dir():
        # Wheel commands are namespaced. Activate their ordinary names only
        # for children of this runner, leaving installed entry points intact.
        dev.install_commands(
            ROOT / "build" / "test-commands",
            {"numpy-config": "rustynumpy._configtool", "f2py": "rustynumpy.f2py.f2py2e"},
            dev.interpreter(),
        )
    print(f"{shown(package)}: {len(files)} files for the tests, {changed} changed")


def prepare_file(renamer, name, path):
    """Returns the content of a file of the test suite for the renamed package."""
    if path.suffix in (".py", ".pyi"):
        text = vendor_numpy.apply_changes(TEST_CHANGES, name, vendor_numpy.read(path))
        return renamer.source(text, name, KEEP.get(name, ())).encode()
    content = path.read_bytes()
    if name.endswith(".pkl"):
        return renamer.pickle(content)
    if name.endswith(".pkl.gz"):
        return gzip.compress(renamer.pickle(gzip.decompress(content)), mtime=0)
    return content


# Outcomes --------------------------------------------------------------------


class Outcome(NamedTuple):
    """What became of a test: "passed", "failed", "error" (outside of the test
    itself), "skipped", "xfailed", "xpassed", "crashed", "timeout" or "missing"."""

    kind: str
    seconds: float = 0
    message: str | None = None

    @property
    def passes(self):
        """Also if that is not what the test suite expects."""
        return self.kind in ("passed", "xpassed")

    @property
    def fails(self):
        """Not if the test suite skips it or expects that."""
        return not self.passes and self.kind not in ("skipped", "xfailed")

    @property
    def lacks_memory(self):
        """Whether the test needs more than it may use, which NumPy's tests find out."""
        reason = self.message or ""
        return not self.fails and ("NPY_AVAILABLE_MEM=" in reason or reason == "MemoryError raised")


class Results:
    """The outcomes of a suite: a dictionary by test for each file. An outcome for
    the empty name is one of the file as a whole."""

    def __init__(self, about=None, files=None):
        self.about = about or {}
        self.files = files or {}

    @classmethod
    def load(cls, path):
        if not path.exists():
            sys.exit(f"there is no {shown(path)}")
        content = path.read_bytes()
        if path.suffix == ".xz":
            content = lzma.decompress(content)
        content = json.loads(content)
        files = {
            file: {test: Outcome(*outcome) for test, outcome in tests.items()}
            for file, tests in content["files"].items()
        }
        return cls(content["about"], files)

    def save(self, path):
        content = {"about": self.about, "files": dict(sorted(self.files.items()))}
        content = json.dumps(content, indent=0).encode()
        if path.suffix == ".xz":
            content = lzma.compress(content, preset=9 | lzma.PRESET_EXTREME)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".new")
        temporary.write_bytes(content)
        os.replace(temporary, path)

    def update(self, file, tests):
        """Replaces the outcomes of some of the tests in a file, or of all of them
        if there is one that concerns the whole file."""
        known = {} if "" in tests else self.files.get(file, {})
        self.files[file] = {name: outcome for name, outcome in known.items() if name} | tests

    def outcome(self, file, test):
        tests = self.files.get(file)
        if tests is None:
            return Outcome("missing", 0, "the file has not been run")
        if test not in tests and "" in tests:
            return tests[""]
        return tests.get(test, Outcome("missing", 0, "there is no such test"))

    def failures(self, other):
        """Yields ``(file, test, outcome in other)`` for the tests that pass here and
        do not pass there."""
        for file, tests in self.files.items():
            for test, outcome in tests.items():
                if outcome.kind == "passed":
                    actual = other.outcome(file, test)
                    if not actual.passes:
                        yield file, test, actual

    def new_failures(self, other):
        """Yields the same for the tests that fail there and are skipped here, or do not
        exist: with another system or Python, some tests have other names."""
        for file, tests in self.files.items():
            for test, outcome in other.files.get(file, {}).items():
                if test and outcome.fails and (test not in tests or tests[test].kind == "skipped"):
                    yield file, test, outcome

    def seconds(self, file):
        return sum(outcome.seconds for outcome in self.files.get(file, {}).values())


# Running ---------------------------------------------------------------------


class Suite(NamedTuple):
    """The test suite of an importable package, and how to run it."""

    package: str
    directory: Path
    configuration: Path
    options: argparse.Namespace
    arguments: tuple = ()
    # Whether Python finds the package without help.
    is_installed: bool = False

    @property
    def environment(self):
        """The environment for processes that import the package."""
        python = Path(dev.interpreter())
        environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        scripts = [str(python.parent), os.environ["PATH"]]
        if not self.is_installed:
            environment["PYTHONPATH"] = str(self.directory.parent)
            commands = self.directory.parent / ".dev-bin"
            if self.package == "rustynumpy" and not commands.is_dir():
                commands = ROOT / "build" / "test-commands"
            scripts.insert(0, str(commands))
        return environment | {
            # Some tests run programs that NumPy installs next to Python.
            "PATH": os.pathsep.join(scripts),
            # Some tests have parameters from a set.
            "PYTHONHASHSEED": "0",
            "OPENBLAS_NUM_THREADS": "1",
            # NumPy's tests ask this before they allocate gigabytes.
            "NPY_AVAILABLE_MEM": f"{self.options.memory} GB",
        }

    def describe(self):
        """Returns facts about the package and where it runs, which also makes sure
        that it can be imported."""
        program = (
            f"import json, platform, {self.package} as np\n"
            "features = np._core._multiarray_umath.__cpu_features__\n"
            "print(json.dumps({\n"
            "    'package': np.__name__,\n"
            "    'numpy version': np.__version__,\n"
            "    'rustynumpy version': getattr(np, '__rustynumpy_version__', None),\n"
            "    'python version': platform.python_version(),\n"
            "    'platform': f'{platform.system()} {platform.machine()}',\n"
            "    'cpu features': [name for name in features if features[name]],\n"
            "}))"
        )
        command = [dev.interpreter(), "-c", program]
        with tempfile.TemporaryDirectory() as scratch:
            process = subprocess.run(
                command, cwd=scratch, env=self.environment, stdout=subprocess.PIPE, text=True
            )
        if process.returncode != 0:
            sys.exit(f"cannot import {self.package} from {shown(self.directory.parent)}")
        return json.loads(process.stdout)

    def files(self):
        """Returns the names of the test files, relative to the package."""
        names = (path.relative_to(self.directory).as_posix() for path in self.directory.rglob("test_*.py"))
        return sorted(
            name
            for name in names
            if vendor_numpy.is_test(name) and "/data/" not in name and not vendor_numpy.is_excluded(name)
        )

    def run(self, selection, expected):
        """Runs the files in `selection`, which has the names of the tests to run in
        each, or None for all. Yields ``(file, outcomes)`` when a file is done."""
        # The longest first, so that none is left over at the end.
        files = sorted(selection, key=expected.seconds, reverse=True)
        with ThreadPoolExecutor(self.options.jobs) as pool:
            jobs = {pool.submit(self.run_file, file, selection[file]): file for file in files}
            try:
                for job in as_completed(jobs):
                    yield jobs[job], job.result()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                for worker in list(workers):
                    worker.terminate()

    def run_file(self, file, selection):
        """Runs tests in a file and returns their outcomes by name."""
        tests, outcomes, status, last_words = self.start_worker(file, selection)
        left = [test for test in tests if test not in outcomes]
        while left and not hasattr(os, "fork"):
            # It had no children, so that the first of these has ended it.
            kind = "timeout" if last_words.startswith("Timeout ") else "crashed"
            outcomes[left[0]] = Outcome(kind, 0, f"exit status {status:#x}: {last_words}")
            if len(left) > 1:
                _, others, status, last_words = self.start_worker(file, left[1:])
                outcomes |= others
            left = [test for test in left if test not in outcomes]
        message = f"the process that ran the tests ended with status {status}"
        return outcomes | dict.fromkeys(left, Outcome("error", 0, message))

    def start_worker(self, file, selection):
        """Runs tests in a file with a process of their own. Returns the names of all, the
        outcomes by name, the exit status, and what the process has written at last."""
        tests, outcomes = None, {}
        # On Windows, nobody can delete a file that somebody still uses.
        with tempfile.TemporaryDirectory(prefix="numpy-tests-", ignore_cleanup_errors=os.name == "nt") as scratch:
            log, job = Path(scratch, "log"), Path(scratch, "job")
            description = {
                "package": self.package,
                "selection": selection,
                "seconds": self.options.seconds,
                "memory": self.options.memory * 15 * 10**8,
                "log": str(log),
                "arguments": [
                    *("-c", str(self.configuration), "--rootdir", str(self.directory.parent)),
                    # Else pytest does not look for conftest.py above the configuration.
                    *("--confcutdir", str(self.directory)),
                    *("-p", "no:cacheprovider", "-p", "no:faulthandler", "--capture=sys", "--tb=short"),
                    *self.arguments,
                    str(self.directory / file),
                ],
            }
            job.write_text(json.dumps(description), encoding="utf-8")
            with log.open("ab") as errors:
                worker = subprocess.Popen(
                    [dev.interpreter(), WORKER, job],
                    cwd=scratch,
                    env=self.environment | dict.fromkeys(("TMPDIR", "TEMP", "TMP"), scratch),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                    text=True,
                )
            with worker:
                workers.add(worker)
                for line in worker.stdout:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        tests = value["tests"]
                    else:
                        outcomes[value[0]] = Outcome(*value[1:])
            workers.discard(worker)
            text = " ".join(log.read_text(encoding="utf-8", errors="replace").split())
            if tests is None:
                _, crash, stack = text.partition("Fatal Python error: ")
                outcomes[""] = Outcome("crashed", 0, stack[:500]) if crash else Outcome("error", 0, text[-500:])
        return tests or (), outcomes, worker.returncode, text[:500]


# The processes that run tests now, to be stopped when this one is.
workers = set()


def run(options):
    package = options.directory or ROOT / "python" / options.package
    configuration = package / "tests" / "suite.ini"
    if not configuration.exists():
        sys.exit("there are no tests, create them with 'python tools/numpy_tests.py prepare'")
    arguments = []
    for flag, value in (("-k", options.k), ("-m", options.m)):
        arguments += [flag, value] if value else []
    suite = Suite(options.package, package, configuration, options, tuple(arguments))
    baseline = Results.load(options.baseline)
    has_outcomes = options.outcomes.exists() and not options.fresh
    results = Results.load(options.outcomes) if has_outcomes else Results()

    selection = select(suite.files(), options.tests)
    if options.failing:
        if any(selection.values()):
            sys.exit("--failing chooses tests by itself, so it cannot be used with ::NAME")
        failing = collections.defaultdict(list)
        for file, test, _ in baseline.failures(results):
            failing[file].append(test)
        selection = {file: failing[file] for file in selection if file in failing}
    results.about = suite.describe()
    is_other_system = results.about["platform"] != baseline.about["platform"]

    before = Results(files=dict(results.files))
    failed = False
    saved = time.monotonic()
    try:
        for file, tests in show_progress(suite.run(selection, baseline), len(selection)):
            if selection[file] is None and not arguments:
                results.files[file] = tests
            else:
                results.update(file, tests)
            failed |= is_worse(file, tests, baseline.files.get(file, {}), is_other_system)
            # Now and then, for those who do not want to wait for the end.
            if time.monotonic() > saved + 20:
                results.save(options.outcomes)
                saved = time.monotonic()
    finally:
        results.save(options.outcomes)

    worse = [(file, test, outcome) for file, test, outcome in before.failures(results) if file in selection]
    if worse:
        print(f"\nPassed before and not now: {len(worse)}")
        show_tests(worse[:20])
    print()
    show_totals(baseline, results)
    return 1 if failed else 0


def is_worse(file, tests, expected, is_other_system):
    """Whether one of the tests of a file does not pass, but does with NumPy, or fails and
    is skipped with NumPy. Those of what is left out do not count, nor do those that need
    more memory than there is. On another system than that of the baseline, neither do those
    that NumPy's tests skip or expect to fail there."""

    def counts(test, outcome):
        if left_out(file, test):
            return False
        known = expected[test].kind if test in expected else "skipped"
        if known == "passed" and not is_other_system:
            return not outcome.passes and not outcome.lacks_memory
        return outcome.fails and known in ("passed", "skipped")

    if "" in tests:
        return any(outcome.kind == "passed" and not left_out(file, test) for test, outcome in expected.items())
    return any(counts(test, outcome) for test, outcome in tests.items())


def select(files, patterns):
    """Returns the files that the patterns stand for, and for each the names of the
    classes and functions to run, or None if that is everything."""
    if not patterns:
        return dict.fromkeys(files)
    selection = {}
    for pattern in patterns:
        path, _, name = pattern.partition("::")
        # Names are relative to the package, but the shell completes others.
        path = re.sub(r"^.*numpy/", "", path).strip("/")
        chosen = [
            file
            for file in files
            if file == path or file.startswith(f"{path}/") or Path(file).name in (path, f"{path}.py")
        ]
        if not chosen:
            sys.exit(f"there is no test file {pattern}")
        for file in chosen:
            if not name:
                selection[file] = None
            elif selection.setdefault(file, []) is not None:
                selection[file].append(name)
    return selection


def create_baseline(options):
    query = "import numpy, os; print(os.path.dirname(numpy.__file__))"
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as scratch:
        package = subprocess.check_output(
            [dev.interpreter(), "-c", query], cwd=scratch, env=environment, text=True
        )
        configuration = Path(scratch, "suite.ini")
        source = vendor_numpy.find_source(options.source)
        configuration.write_text(vendor_numpy.read(source / "pytest.ini"), encoding="utf-8")
        suite = Suite("numpy", Path(package.strip()), configuration, options, is_installed=True)
        results = Results(suite.describe())
        if results.about["numpy version"] != NUMPY_VERSION:
            sys.exit(f"{suite.directory} is NumPy {results.about['numpy version']}, not {NUMPY_VERSION}")
        previous = Results.load(options.output) if options.output.exists() else Results()
        selection = dict.fromkeys(suite.files())
        for file, tests in show_progress(suite.run(selection, previous), len(selection)):
            # What took no time compresses best.
            results.files[file] = {
                test: outcome._replace(seconds=round(outcome.seconds, 1)) for test, outcome in tests.items()
            }
    results.save(options.output)
    kinds = collections.Counter(outcome.kind for tests in results.files.values() for outcome in tests.values())
    print(f"{shown(options.output)}: {counts(kinds)}")


def show_progress(finished_files, total):
    """Passes on ``(file, outcomes)`` and prints a line for each."""
    for number, (file, tests) in enumerate(finished_files, 1):
        kinds = collections.Counter(outcome.kind for outcome in tests.values())
        print(f"[{number:3}/{total}] {file}: {counts(kinds) or 'no tests'}", flush=True)
        yield file, tests


# Comparing -------------------------------------------------------------------


def compare(options):
    baseline, results = Results.load(options.baseline), Results.load(options.outcomes)
    baseline.files = {file: baseline.files[file] for file in select(baseline.files, options.tests)}
    if options.preserve_passes:
        return preserve_passes(baseline, results)
    failures = [*baseline.failures(results), *baseline.new_failures(results)]
    if options.all:
        show_tests(failures)
        return
    reasons = collections.defaultdict(list)
    for file, test, outcome in failures:
        if part := left_out(file, test):
            outcome = outcome._replace(message=f"rustynumpy leaves out {part}")
        message = re.sub(r" \(\S+:\d+\)$", "", outcome.message or "")
        reasons[outcome.kind, re.sub(r"\d+", "#", message)[:120]].append((file, test, outcome))
    for tests in sorted(reasons.values(), key=len, reverse=True)[:50]:
        file, test, outcome = tests[0]
        print(f"{len(tests):6} {outcome.kind}: {outcome.message}\n       {file}::{test}")
    if len(reasons) > 50:
        print(f"... and {len(reasons) - 50} other reasons")
    print()
    show_totals(baseline, results)


def preserve_passes(before, after):
    """Compare two ports by exact ID, including cases marked as expected failures."""
    passed = {
        (file, test)
        for file, tests in before.files.items()
        for test, outcome in tests.items()
        if test and outcome.passes
    }
    if not passed:
        raise ValueError("no passing tests in previous results")
    lost = []
    for file, test in sorted(passed):
        actual = after.outcome(file, test)
        if not actual.passes:
            lost.append((file, test, actual))
    show_tests(lost)
    print(f"{len(passed)} previous passes, {len(lost)} lost")
    return bool(lost)


def left_out(file, test):
    """Returns what a test is about if that is something rustynumpy leaves out."""
    name = f"{file}::{test}"
    for part, tests in LEFT_OUT.items():
        if any(name == listed or name.startswith((f"{listed}::", f"{listed}[")) for listed in tests):
            return part
    return None


def show_tests(tests):
    for file, test, outcome in tests:
        print(f"{outcome.kind:8}{file}::{test}\n        {outcome.message}")


def show_totals(baseline, results):
    kinds = sum((kinds for _, kinds in outcomes_by_file(baseline, results)), collections.Counter())
    if kinds:
        print(f"Of {kinds.total()} tests that pass with NumPy, {percentage(kinds)} pass here: {counts(kinds)}.")


def outcomes_by_file(baseline, results):
    """Yields ``(file, kinds)``, where `kinds` counts the outcomes of the tests that
    pass with NumPy."""
    for file, tests in baseline.files.items():
        kinds = collections.Counter(
            results.outcome(file, test).kind for test, outcome in tests.items() if outcome.kind == "passed"
        )
        if kinds:
            yield file, kinds


def counts(kinds):
    return ", ".join(f"{count} {kind}" for kind, count in kinds.most_common())


def percentage(kinds):
    """Formats the share of tests that pass. Only all of them are 100 %."""
    passed, total = kinds["passed"] + kinds["xpassed"], kinds.total()
    return "100 %" if passed == total else f"{min(100 * passed / total, 99.99):.2f} %"


def report(options):
    baseline, results = Results.load(options.baseline), Results.load(options.outcomes)
    if options.write:
        options.write.parent.mkdir(parents=True, exist_ok=True)
        options.write.write_text(as_markdown(baseline, results), encoding="utf-8")
        print(f"wrote {shown(options.write)}")
        return
    print(f"{'NumPy':>7}" + "".join(f"{title:>9}" for title in COLUMNS) + f"{'':>10}  file")
    for file, kinds in outcomes_by_file(baseline, results):
        print(
            f"{kinds.total():7}"
            + "".join(f"{sum(kinds[kind] for kind in column) or '':>9}" for column in COLUMNS.values())
            + f"{percentage(kinds):>10}  {file}"
        )
    print()
    show_totals(baseline, results)


# The columns of the report, and the outcomes counted in each.
COLUMNS = {
    "passed": ["passed", "xpassed"],
    "failed": ["failed"],
    "error": ["error"],
    "crashed": ["crashed", "timeout"],
    "skipped": ["skipped", "xfailed"],
    "missing": ["missing"],
}


def as_markdown(baseline, results):
    files = list(outcomes_by_file(baseline, results))
    total = sum((kinds for _, kinds in files), collections.Counter())
    header = ["Test file", "NumPy", *COLUMNS, ""]
    rows = [
        [
            f"`{file}`",
            kinds.total(),
            *(sum(kinds[kind] for kind in column) or "" for column in COLUMNS.values()),
            percentage(kinds),
        ]
        for file, kinds in [*files, ("Total", total)]
    ]
    table = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    unexpected = [
        (file, test)
        for file, tests in baseline.files.items()
        for test, outcome in tests.items()
        if outcome.kind == "xpassed"
    ]
    extra = sum(results.outcome(file, test).passes for file, test in unexpected)
    including_xpass = total["passed"] + total["xpassed"] + extra
    failures = list(baseline.failures(results))
    by_part = collections.defaultdict(list)
    for file, test, outcome in failures:
        by_part[left_out(file, test)].append((file, test, outcome))
    others_that_fail = by_part.pop(None, [])
    explained = [
        f"- {part}: {len(tests)} in {', '.join(sorted({f'`{file}`' for file, _, _ in tests}))}"
        for part, tests in sorted(by_part.items(), key=lambda item: -len(item[1]))
    ]
    unexplained = [f"- `{file}::{test}`: {outcome.kind}" for file, test, outcome in others_that_fail]
    if unexplained:
        how_many = f"Of the {len(failures)} tests that do not pass, {len(failures) - len(unexplained)} cannot"
        rest = f"The other {len(unexplained)} are:\n\n{chr(10).join(unexplained)}\n\n"
    else:
        how_many, rest = f"The {len(failures)} tests that do not pass cannot", ""
    numpy, about = baseline.about, results.about
    includes_fortran = any(name.startswith("f2py/") for name in baseline.files)
    fortran = (
        "This run includes f2py. The compiled cases need a Fortran compiler, Meson and Ninja."
        if includes_fortran
        else "The original baseline predates f2py. Use a fresh reference to include it."
    )
    record = (
        "    python tools/numpy_tests.py baseline --memory 10 -j 2 --output build/reference.json.xz\n"
        if includes_fortran
        else ""
    )
    compare_to = " --baseline build/reference.json.xz" if includes_fortran else ""
    return f"""\
# Compatibility with NumPy

rustynumpy is tested with NumPy's own tests, in which only the names of the package
and of its shared library have been changed. This is how many of those that pass
with NumPy {numpy["numpy version"]} also pass with rustynumpy {about["rustynumpy version"]}:

**{total["passed"] + total["xpassed"]} of {total.total()} tests, {percentage(total)}**

NumPy ran them with Python {numpy["python version"]} on {numpy["platform"]}, and rustynumpy with
Python {about["python version"]} on {about["platform"]}.

The table uses ordinary NumPy passes as its denominator. It counts both
PASS and XPASS on the port for those tests. Of the {len(unexpected)} unexpected
passes (XPASS) on NumPy, {extra} also passed on the port. Including them gives
**{including_xpass} of {total.total() + len(unexpected)}**.

{fortran}

{chr(10).join(f"| {' | '.join(map(str, row))} |" for row in table)}

"crashed" includes tests that were stopped after too long a time, and "missing" are
tests that do not exist here, because they depend on something that NumPy has and
rustynumpy does not. {how_many}, since
rustynumpy leaves out what they are about:

{chr(10).join(explained)}

{rest}This file is generated:

{record}    python tools/numpy_tests.py prepare
    python tools/numpy_tests.py run --fresh --memory 10 -j 2
    python tools/numpy_tests.py report{compare_to} --write
"""


if __name__ == "__main__":
    main()
