#!/usr/bin/env python3
"""Compare the actual tests installed by the SciPy, pandas and matplotlib wheels.

Use a private environment with NumPy 2.5.3, pytest and the packages' test
dependencies. DIR contains numpy/ from vendor_numpy.py and the as-numpy build.

    python tools/downstream_tests.py run scipy --port DIR
    python tools/downstream_tests.py run pandas matplotlib --port DIR
    python tools/downstream_tests.py run scipy --port DIR --single-session
    python tools/downstream_tests.py compare

To run with only one implementation visible at a time, install the NumPy
wheel in a separate target directory and pass --reference TARGET. The
environment containing the consumer wheels must then have no NumPy.

--which reference or --which port runs only one side. --group limits a
diagnostic run to one group, e.g. scipy.linalg or pandas.tests.frame.
By default each group runs in its own process and temporary directory.
--single-session runs the same targets together in one pytest invocation
per package and implementation. --repeat-pairs N runs N independent pairs,
alternating which side goes first. All comparisons must agree, including
across repetitions of the same build. An interrupted run leaves a journal.
Only tests with recorded results are omitted on recovery after a fatal
signal. The crash itself is always a result.

Use --installed for a separate check with two clean virtual environments.
Run each side in its own interpreter with -I, then compare the reports.

    python -I tools/downstream_tests.py run scipy --installed --which reference
    python -I tools/downstream_tests.py run scipy --installed --which port
    python -I tools/downstream_tests.py compare scipy --installed
"""

import argparse
import base64
import collections
import csv
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import platform
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

PACKAGES = ("scipy", "pandas", "matplotlib")
OUTPUT = Path(__file__).resolve().parents[1] / "build" / "downstream"
IMPLEMENTATIONS = ("reference", "port")
PASSED = {"passed", "xpassed"}


def test_groups(package, *, single_session=False):
    """Keep each component's conftest.py and package tree intact."""
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        raise SystemExit(f"Install {package} with {sys.executable} first")
    site = Path(spec.origin).resolve().parents[1]
    if package == "matplotlib":
        directories = [
            site / package / "tests",
            *sorted((site / "mpl_toolkits").glob("*/tests")),
        ]
        groups = {path: [path] for path in directories}
    else:
        base = site / package
        if package == "pandas":
            base /= "tests"
        groups = {}
        for path in sorted(base.rglob("*.py")):
            if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
                continue
            first = path.relative_to(base).parts[0]
            if path.parent == base:
                groups.setdefault(base, []).append(path)
            else:
                groups[base / first] = [base / first]
    if not groups:
        raise SystemExit(f"Could not locate {package}'s installed tests")
    if single_session:
        # Use exactly the component targets, including top-level files and
        # external toolkits. Pointing pytest at a parent can change collection.
        targets = [str(t.relative_to(site)) for paths in groups.values() for t in paths]
        yield f"{package}.all", (site, targets)
        return
    for path, targets in groups.items():
        name = ".".join(path.relative_to(site).parts)
        yield name, (site, [str(target.relative_to(site)) for target in targets])


def float_parameter(item, np):
    """Identify an automatically formatted, single binary64 test parameter."""
    spec = getattr(item, "callspec", None)
    if spec is None or len(spec.params) != 1:
        return None
    ((key, value),) = spec.params.items()
    if type(value) is not float and type(value) is not np.float64:
        return None
    if not math.isfinite(value) or spec.id != str(value):
        return None
    parent, _, name = item.nodeid.rpartition("::")
    original = getattr(item, "originalname", None)
    if not original or name != f"{original}[{spec.id}]":
        return None
    return [
        parent,
        original,
        key,
        spec.indices[key],
        type(value).__name__,
        float(value).hex(),
    ]


def changed_ids(reference, port, left, right):
    """Pair two passing cases only if their sole parameter moved by one ULP.

    NumPy's logspace on AVX-512 can change the last digit of a pytest ID.
    Require the same function, argument name, parameter index and type. Report
    both IDs and both exact values. Never pair missing, skipped or failed tests.
    """

    def identities(rows, parameters):
        ids = collections.defaultdict(list)
        for name, (*identity, _value) in parameters.items():
            if name in rows:
                ids[tuple(identity)].append(name)
        return ids

    first = identities(reference, left)
    second = identities(port, right)
    pairs = {}
    for key in first.keys() & second.keys():
        if len(first[key]) != 1 or len(second[key]) != 1:
            continue
        old, new = first[key][0], second[key][0]
        if old in port or new in reference:
            continue
        if reference[old][0] != "passed" or port[new][0] != "passed":
            continue
        x, y = float.fromhex(left[old][-1]), float.fromhex(right[new][-1])
        if x != y and math.nextafter(x, y) == y:
            pairs[old] = new
    return pairs


def differences(reference, port, left=None, right=None):
    pairs = changed_ids(reference, port, left or {}, right or {})
    for name in sorted((reference.keys() | port.keys()) - set(pairs.values())):
        old, why = reference.get(name, ("missing", ""))
        port_id = pairs.get(name, name)
        new, detail = port.get(port_id, ("missing", ""))
        if old != new or port_id != name:
            change = {
                "id": name,
                "reference": old,
                "port": new,
                "lost_pass": old in PASSED and new not in PASSED,
                "reference_reason": why,
                "port_reason": detail,
            }
            if port_id != name:
                change.update(
                    port_id=port_id, parameter_hex=[left[name][-1], right[port_id][-1]]
                )
            yield change


def outcomes(rows):
    return dict(sorted(collections.Counter(row[0] for row in rows.values()).items()))


def fingerprint():
    """Record the exact interpreter and distribution versions for both workers."""
    versions = sorted(
        (d.name, d.version) for d in importlib.metadata.distributions() if d.name
    )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": dict(versions),
    }


def implementation_hash(directory):
    """Identify the runtime, independent of its location or file timestamps."""
    checksum = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if "tests" in relative.parts or path.suffix not in {".py", ".so", ".pyd"}:
            continue
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").digest()
        checksum.update(relative.as_posix().encode() + b"\0" + digest)
    return checksum.hexdigest()


def wheel_records(package):
    # Distribution.files omits missing entries on some Python versions.
    # A missing test file must fail even when it is absent from both runs.
    dist = importlib.metadata.distribution(package)
    manifest = dist.read_text("RECORD")
    if not manifest:
        raise RuntimeError(f"Install the {package} wheel with its RECORD file")
    for relative, digest, _size in csv.reader(io.StringIO(manifest, newline="")):
        yield Path(relative), Path(dist.locate_file(relative)), digest


def wheel_code(package):
    """Check the installed Python code, tests and native libraries against RECORD."""
    checksum = hashlib.sha256()
    count = 0
    extensions = {".py", ".pyd", ".so", ".dll", ".dylib"}
    for entry, path, expected in sorted(wheel_records(package)):
        if entry.suffix not in extensions and ".so." not in entry.name:
            continue
        algorithm, _, value = expected.partition("=")
        if algorithm != "sha256" or not value:
            raise RuntimeError(f"No wheel SHA-256 for {package} file {entry}")
        if not path.is_file():
            raise RuntimeError(f"Missing {package} wheel file: {entry}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=") != value.encode():
            raise RuntimeError(f"Modified {package} wheel file: {entry}")
        checksum.update(entry.as_posix().encode() + b"\0" + digest)
        count += 1
    if not count:
        raise RuntimeError(f"No code in {package} wheel RECORD")
    return {"files": count, "sha256": checksum.hexdigest()}


def check_wheel_targets(package, components):
    """Independently check the selection against the wheel's RECORD.

    Equal outcome files alone cannot detect a test tree omitted on both
    sides. Check the two default pytest file patterns, including tests in
    separately installed namespace directories such as mpl_toolkits.
    """
    targets = collections.Counter(
        (site / target).resolve()
        for site, paths in components.values()
        for target in paths
    )
    count = 0
    for entry, path, _ in wheel_records(package):
        if not (entry.match("test_*.py") or entry.match("*_test.py")):
            continue
        path = path.resolve()
        matches = targets[path] + sum(targets[parent] for parent in path.parents)
        if matches != 1:
            raise RuntimeError(
                f"{package} wheel test module {entry} covered by {matches} targets"
            )
        count += 1
    if not count:
        raise RuntimeError(f"No pytest test modules in {package} wheel RECORD")
    return count


def check_isolation(root, paths):
    """A shadowed NumPy can still be used by subprocesses or import hooks."""
    expected = (Path(root) / "numpy" / "__init__.py").resolve()
    origins = set()
    for path in paths:
        spec = importlib.machinery.PathFinder.find_spec("numpy", [path])
        if spec and spec.origin:
            origins.add(Path(spec.origin).resolve())
    if origins != {expected}:
        raise RuntimeError(
            f"Expected only {expected} on the import path, found {origins}"
        )


def github_contents_url(url, filename):
    """Use the same SciPy repository, file and branch through the contents API."""
    repo = f"dataset-{Path(filename).stem}"
    if url == f"https://raw.githubusercontent.com/scipy/{repo}/main/{filename}":
        return f"https://api.github.com/repos/scipy/{repo}/contents/{filename}?ref=main"
    return None


def cache_scipy_datasets():
    """Warm this worker's private cache with SciPy's own verified downloads."""
    if importlib.util.find_spec("pooch") is None:
        return
    import pooch
    from requests.exceptions import RequestException
    from scipy.datasets import _registry, download_all

    # Raw GitHub URLs can return 503 even when the matching dataset exists.
    # Retry the network transfer, never the tests. The upstream module fixture
    # still calls download_all and the tests verify the saved files' hashes.
    for delay in (2, 5):
        try:
            download_all()
            return
        except RequestException as error:
            print(
                f"Fetching SciPy data failed ({error}), retry in {delay}s", flush=True
            )
            time.sleep(delay)
    # raw.githubusercontent.com sometimes keeps returning 503 for the
    # entire job. Pooch verifies SciPy's original digest before installing
    # each file and leaves files that already match alone.
    downloader = pooch.HTTPDownloader(
        headers={"Accept": "application/vnd.github.raw+json"}, timeout=30
    )
    for name, digest in _registry.registry.items():
        url = github_contents_url(_registry.registry_urls[name], name)
        if url is None:
            continue
        try:
            pooch.retrieve(
                url=url,
                known_hash=digest,
                fname=name,
                path=pooch.os_cache("scipy-data"),
                downloader=downloader,
            )
        except RequestException as error:
            print(f"GitHub contents request failed for {name} ({error})", flush=True)
    # Let the normal fixture try the download and report any remaining error.


def recorder_for(journal, reports, load_numpy, completed=()):
    """Record the original pytest IDs, every result and the final exit status."""
    import pytest

    class Recorder:
        """Persist the active ID before any fixtures or extension code can run."""

        def record(self, *fields):
            print(json.dumps(fields), file=journal, flush=True)

        def pytest_collectreport(self, report):
            if not report.passed:
                status = "error" if report.failed else "skipped"
                self.record(
                    "result",
                    report.nodeid + "::<collection>",
                    status,
                    reports.reason(report),
                )

        if completed:

            @pytest.hookimpl(trylast=True)
            def pytest_collection_modifyitems(self, items):
                items[:] = [item for item in items if item.nodeid not in completed]

        def pytest_collection_finish(self, session):
            np = load_numpy()
            self.record("count", len(session.items))
            for item in session.items:
                if parameter := float_parameter(item, np):
                    self.record("parameter", item.nodeid, parameter)

        def pytest_runtest_logstart(self, nodeid):
            self.reports = []
            self.record("start", nodeid)

        def pytest_runtest_logreport(self, report):
            self.reports.append(report)

        def pytest_runtest_logfinish(self, nodeid):
            if not self.reports:
                self.record(
                    "result", nodeid, "error", "pytest emitted no phase reports"
                )
            else:
                self.record("result", nodeid, *reports.summarise(self.reports))

    return Recorder()


def worker(job_path):
    import pytest

    # Keep the normal script directory in position zero. The pandas
    # generate_legacy_storage_files helper removes that entry at import.
    # Without it pandas would remove the selected NumPy from the path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_worker

    job = json.loads(Path(job_path).read_text())
    site = Path(job["site"])
    port = job["port"]
    if job["reference"]:
        check_isolation(port or job["reference"], sys.path)
    import numpy as np

    if np.__version__ != "2.5.3" or hasattr(np, "__rustynumpy_version__") != bool(port):
        raise RuntimeError(f"Wrong implementation: {np.__version__} in {np.__file__}")
    if port and Path(np.__file__).resolve().parent != Path(port) / "numpy":
        raise RuntimeError(f"Unexpected numpy in {np.__file__}")

    dist = importlib.metadata.distribution("numpy")
    if dist.version != np.__version__ or (
        Path(dist.locate_file("numpy")).resolve() != Path(np.__file__).resolve().parent
    ):
        raise RuntimeError(
            f"NumPy metadata does not match the runtime at {np.__file__}"
        )

    if str(Path("scipy") / "datasets") in job["targets"]:
        cache_scipy_datasets()

    completed = set(job["completed"])

    with open(job["journal"], "w", encoding="utf-8") as journal:
        recorder = recorder_for(journal, test_worker, lambda: np, completed)
        recorder.record("import", np.__file__)
        status = pytest.main(
            [
                "-q",
                "--tb=short",
                # An unexpected pass with NumPy is also a pass to preserve.
                # Log the traceback when it becomes an expected failure.
                "-rfxXE",
                "--xfail-tb",
                "--disable-warnings",
                "--color=no",
                "--continue-on-collection-errors",
                "--rootdir",
                str(site),
                "--confcutdir",
                str(site),
                "--import-mode=importlib",
                "-o",
                "cache_dir=" + str(Path.cwd() / ".pytest_cache"),
                *(str(site / target) for target in job["targets"]),
            ],
            plugins=[recorder],
        )
        if job["reference"]:
            check_isolation(port or job["reference"], sys.path)
        if port:
            # A reference extension loaded into the port invalidates the check.
            for name, module in tuple(sys.modules.items()):
                if (
                    name.startswith("numpy.")
                    and (path := getattr(module, "__file__", None))
                    and not Path(path).resolve().is_relative_to(Path(port) / "numpy")
                ):
                    raise RuntimeError(f"Reference NumPy module loaded on port: {path}")
        recorder.record("exit", int(status))


def installed_targets(package):
    """Importable names for pytest --pyargs, including separate toolkit packages."""
    return {
        "scipy": ["scipy"],
        "pandas": ["pandas.tests"],
        "matplotlib": [
            "matplotlib.tests",
            "mpl_toolkits.axes_grid1.tests",
            "mpl_toolkits.axisartist.tests",
            "mpl_toolkits.mplot3d.tests",
        ],
    }[package]


def installed_runtime(site, side):
    # Check the implementation imported by the package during collection.
    import numpy as np

    check_isolation(site, sys.path)
    if (
        np.__version__ != "2.5.3"
        or hasattr(np, "__rustynumpy_version__") != (side == "port")
        or Path(np.__file__).resolve() != site / "numpy/__init__.py"
    ):
        raise RuntimeError(f"Unexpected {side} runtime at {np.__file__}")
    for name, module in tuple(sys.modules.items()):
        if (
            name.startswith("numpy.")
            and (path := getattr(module, "__file__", None))
            and not Path(path).resolve().is_relative_to(site / "numpy")
        ):
            raise RuntimeError(f"Foreign NumPy module loaded: {name} from {path}")
    return np


def installed_run(package, side, output):
    """Use the installed packages directly, without adding anything to sys.path."""
    if not sys.flags.isolated or sys.prefix == sys.base_prefix:
        raise RuntimeError("Use a fresh virtual environment and python -I")
    for key in ("PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        if key in os.environ:
            raise RuntimeError(f"Unset {key} before running an installed comparison")
    site = Path(sysconfig.get_path("platlib")).resolve()
    if not site.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Unexpected installation directory: {site}")
    check_isolation(site, sys.path)
    for name in ("numpy", package):
        dist = importlib.metadata.distribution(name)
        if Path(dist.locate_file(name)).resolve() != site / name:
            raise RuntimeError(f"Expected {name} in {site}")
    if importlib.metadata.version("numpy") != "2.5.3":
        raise RuntimeError("Install NumPy 2.5.3 or the as-numpy build")

    import pytest

    path = Path(__file__).with_name("test_worker.py")
    spec = importlib.util.spec_from_file_location("test_worker", path)
    reports = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reports)

    group = f"{package}.all"
    selected = installed_targets(package)
    targets = [name.replace(".", "/") for name in selected]
    count = check_wheel_targets(package, {group: (site, targets)})
    wheel = wheel_code(package)
    reference = wheel_code("numpy") if side == "reference" else None
    digest = implementation_hash(site / "numpy")
    environment = {
        **fingerprint(),
        "isolated": True,
        "wheel_code": {package: wheel},
        "mode": "installed",
        "test_modules": count,
        "pyargs": selected,
    }
    print(
        sys.version, environment["platform"], side, selected, count, wheel, flush=True
    )
    print("Import path before pytest:", sys.path, flush=True)
    if package == "scipy":
        cache_scipy_datasets()
    dest = output / side
    dest.mkdir(exist_ok=True, parents=True)
    result = dest / (group + ".json")
    journal = result.with_suffix(".jsonl")
    if result.exists() or journal.exists():
        raise RuntimeError(f"Use a fresh output directory for {side} {package}")

    started = time.monotonic()
    with journal.open("x", encoding="utf-8") as stream:
        recorder = recorder_for(stream, reports, lambda: installed_runtime(site, side))
        status = pytest.main(
            [
                "-q",
                "--tb=short",
                "-rfxXE",
                "--xfail-tb",
                "--color=no",
                "--disable-warnings",
                "--continue-on-collection-errors",
                "--rootdir",
                str(site),
                "-o",
                "cache_dir=" + str(Path.cwd() / ".pytest_cache"),
                "--pyargs",
                *selected,
            ],
            plugins=[recorder],
        )
        recorder.record("exit", int(status))
    rows = {}
    parameters = {}
    active, expected, recorded, code = read_journal(journal, rows, parameters)
    if active or not expected or recorded != expected or code not in (0, 1):
        raise RuntimeError(f"Incomplete session: {recorded} of {expected}, exit {code}")
    installed_runtime(site, side)
    if digest != implementation_hash(site / "numpy") or wheel_code(package) != wheel:
        raise RuntimeError("The NumPy installation or test wheel changed during pytest")
    if reference is not None and wheel_code("numpy") != reference:
        raise RuntimeError("The reference wheel changed during pytest")
    record = {
        "group": group,
        "tests": rows,
        "float_parameters": parameters,
        "environment": environment,
        "implementation": side,
        "attempts": 1,
        "duration": round(time.monotonic() - started, 2),
        "numpy_sha256": digest,
        "numpy_record": reference,
        "targets": targets,
    }
    result.write_text(json.dumps(record), encoding="utf-8")
    journal.unlink()
    print("Installed", side, package, outcomes(rows), flush=True)
    return any(row[0] == "error" for row in rows.values())


def run_process(job, work, log, timeout):
    environment = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MPLBACKEND"):
        environment.pop(variable, None)
    # Also support an isolated --target installation outside site-packages.
    runtime = job["port"] or job["reference"]
    roots = [runtime] if runtime else []
    if job["site"] in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        roots.append(job["site"])
    if roots:
        environment["PYTHONPATH"] = os.pathsep.join(roots)
    for variable in (
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "HYPOTHESIS_STORAGE_DIRECTORY",
        "XDG_CONFIG_HOME",
    ):
        directory = work / variable
        directory.mkdir(exist_ok=True)
        environment[variable] = str(directory)
    bins = [str(Path(sys.executable).parent), environment["PATH"]]
    if job["port"]:
        commands = Path(job["port"]) / ".dev-bin"
        if commands.is_dir():
            bins.insert(0, str(commands))
    elif job["reference"]:
        bins.insert(0, str(Path(job["reference"]) / "bin"))
    environment.update(
        # pandas' qapp fixtures write to the clipboard. Keep it virtual.
        QT_QPA_PLATFORM="offscreen",
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        PYTHONFAULTHANDLER="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PATH=os.pathsep.join(bins),
    )
    config = work / "job.json"
    config.write_text(json.dumps(job))
    started = time.time()
    with (
        log.open("ab") as output,
        subprocess.Popen(
            [sys.executable, "-P", Path(__file__).resolve(), "_worker", config],
            env=environment,
            cwd=work,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc,
    ):
        try:
            while True:
                try:
                    return proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    path = Path(job["journal"])
                    last = path.stat().st_mtime if path.exists() else started
                    if timeout and time.time() - last > timeout:
                        return "timeout"
        finally:
            if proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()


def read_journal(path, rows, parameters=None):
    active = expected = status = None
    count = 0
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # interrupted during write
                event, *args = json.loads(line)
                if event == "count":
                    expected = args[0]
                elif event == "parameter" and parameters is not None:
                    parameters[args[0]] = args[1]
                elif event == "start":
                    active = args[0]
                elif event == "result":
                    name, outcome, message = args
                    if not name.endswith("::<collection>"):
                        if name in rows or active != name:
                            raise RuntimeError(f"Repeated or unpaired ID: {name}")
                        active = None
                        count += 1
                    rows[name] = (outcome, message)
                elif event == "exit":
                    status = args[0]
    return active, expected, count, status


def run_group(
    folder, name, site, targets, port, timeout, digest, wheels=None, reference=None
):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".json")
    path.unlink(missing_ok=True)
    log = path.with_suffix(".log")
    log.unlink(missing_ok=True)
    rows = {}
    parameters = {}
    started = time.monotonic()
    journal = path.with_suffix(".jsonl")
    attempts = 0
    while True:
        attempts += 1
        journal.unlink(missing_ok=True)
        job = {
            "reference": str(reference) if reference else None,
            "port": str(port) if port else None,
            "site": str(site),
            "targets": targets,
            "completed": list(rows),
            "journal": str(journal),
        }
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            code = run_process(job, Path(tmp), log, timeout)
        active, expected, count, status = read_journal(journal, rows, parameters)
        if code == 0 and status in (0, 1, 5) and expected == count:
            if status == 5 and not rows:
                rows[name + "::<collection>"] = ("error", "No tests collected")
            break
        reason = f"process {code}, pytest {status}, {count} of {expected} recorded"
        if active is None or active in rows:
            rows[name + "::<process>"] = ("error", reason)
            break
        rows[active] = ("timeout" if code == "timeout" else "crashed", reason)
        print(f"{active} {reason}", flush=True)
        # Preserve the native trace in the log. Start a fresh interpreter
        # for the tests that never ran.
        if count + 1 == expected:
            break
    summary = {
        "group": name,
        "tests": rows,
        "float_parameters": parameters,
        "duration": round(time.monotonic() - started, 2),
        "environment": {
            **fingerprint(),
            "wheel_code": wheels,
            "isolated": reference is not None,
        },
        "numpy_sha256": digest,
        "targets": targets,
        "attempts": attempts,
        "implementation": folder.name,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=True))
    tmp.replace(path)
    journal.unlink(missing_ok=True)
    print(folder.name, name, outcomes(rows), summary["duration"], "seconds", flush=True)
    return any(row[0] in {"error", "crashed", "timeout"} for row in rows.values())


def compare(root, names, *, installed=False):
    failed = False
    all_differences = []
    total = {side: collections.Counter() for side in IMPLEMENTATIONS}
    digests = {side: set() for side in IMPLEMENTATIONS}
    for name in names:
        paths = [root / side / (name + ".json") for side in IMPLEMENTATIONS]
        if not all(path.exists() for path in paths):
            print(name, "missing results", *(str(p) for p in paths if not p.exists()))
            failed = True
            continue
        left, right = (json.loads(path.read_text()) for path in paths)
        for key in ("environment", "targets", "group"):
            if left[key] != right[key]:
                raise SystemExit(f"Cannot compare {name}: different {key}")
        for side, report in zip(IMPLEMENTATIONS, (left, right)):
            if report["implementation"] != side or report["group"] != name:
                raise ValueError(f"Wrong report for {side} {name}")
            if (report["environment"].get("mode") == "installed") != installed:
                raise ValueError(f"Wrong installation mode for {side} {name}")
            if installed and bool(report.get("numpy_record")) != (side == "reference"):
                raise ValueError(f"Wrong NumPy wheel record for {side} {name}")
            digests[side].add(report["numpy_sha256"])
        a, b = left["tests"], right["tests"]
        for side, rows in zip(IMPLEMENTATIONS, (a, b)):
            total[side].update(outcomes(rows))
            for ident, row in rows.items():
                if row[0] in {"crashed", "timeout", "error"}:
                    print(side, row[0], ident, row[1] or "")
                    failed = True
        for change in differences(
            a, b, left.get("float_parameters"), right.get("float_parameters")
        ):
            all_differences.append(change)
            # Agreement is symmetric. A gain can also mean the two
            # environments did not exercise the same code or fixtures.
            # The one-ULP ID pairs above have two ordinary passes.
            if change["reference"] != change["port"]:
                failed = True
            print(
                change["reference"],
                "->",
                change["port"],
                change["id"],
                "-> " + change["port_id"] if "port_id" in change else "",
                change["port_reason"] or "",
            )
    for side, values in digests.items():
        if len(values) > 1:
            print(f"Results from different {side} builds, rerun with a single build")
            failed = True
    if digests["reference"] & digests["port"]:
        print("Reference and port have the same implementation hash")
        failed = True
    if not total["reference"] or not total["port"]:
        print("No test outcomes for one or both implementations")
        failed = True
    print("Reference", dict(total["reference"]))
    print("Port", dict(total["port"]))
    print(
        f"{len(all_differences)} differences, {sum(row['lost_pass'] for row in all_differences)} lost passes"
    )
    root.mkdir(parents=True, exist_ok=True)
    (root / "differences.json").write_text(json.dumps(all_differences, indent=2) + "\n")
    return failed


def trials(root, count):
    for index in range(count):
        folder = root if count == 1 else root / f"trial-{index + 1}"
        order = IMPLEMENTATIONS[::-1] if index % 2 else IMPLEMENTATIONS
        yield folder, order


def compare_trials(root, names, count):
    """Report all pairs, including losses on the first or last trial.

    A single pair can also conceal a change on both sides. Report these
    separately so we can distinguish an unstable reference from a stable
    discrepancy. Never replace a result with a later one.
    """
    if count == 1:
        return compare(root, names)
    results = list(trials(root, count))
    failed = False
    for folder, order in results:
        print(folder.name, *order)
        failed |= compare(folder, names)

    unstable = []
    for name in names:
        for side in IMPLEMENTATIONS:
            reports = [folder / side / (name + ".json") for folder, _ in results]
            if not all(p.exists() for p in reports):
                # Already reported by compare(). Other groups can still be checked.
                failed = True
                continue
            rows = []
            for path in reports:
                report = json.loads(path.read_text())
                identity = (
                    report["environment"],
                    report["targets"],
                    report["numpy_sha256"],
                )
                if not rows:
                    first = identity
                elif identity != first:
                    raise SystemExit(f"Changed environment, targets or build: {path}")
                rows.append(report["tests"])
            for key in sorted(set().union(*rows)):
                statuses = [r.get(key, ("missing",))[0] for r in rows]
                if len(set(statuses)) > 1:
                    print("Variable outcome:", side, key, *statuses)
                    unstable.append(
                        {"group": name, "side": side, "id": key, "outcomes": statuses}
                    )
    (root / "variation.json").write_text(json.dumps(unstable, indent=2) + "\n")
    return failed or bool(unstable)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("run", "compare"))
    parser.add_argument("packages", nargs="*", metavar="PACKAGE")
    parser.add_argument("--port", type=Path, help="parent of the as-numpy package")
    parser.add_argument(
        "--reference",
        type=Path,
        help="separate NumPy wheel directory for isolated comparisons",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--which", choices=(*IMPLEMENTATIONS, "both"), default="both")
    parser.add_argument(
        "--repeat-pairs",
        type=int,
        default=1,
        metavar="N",
        help="repeat both builds in alternating order, retaining and checking every pair",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--group", action="append", help="exact component name for a diagnostic run"
    )
    scope.add_argument(
        "--single-session",
        action="store_true",
        help="run all components of each package in the same pytest process",
    )
    scope.add_argument(
        "--installed",
        action="store_true",
        help="check a clean site-packages install using pytest --pyargs and python -I",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="seconds without a test result, 0 for unlimited",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the available groups and exit"
    )
    args = parser.parse_args()
    if args.repeat_pairs < 1:
        parser.error("--repeat-pairs requires a positive integer")
    if args.repeat_pairs > 1 and args.which != "both":
        parser.error("repeating pairs requires --which both")
    packages = args.packages or PACKAGES
    if not set(packages) <= set(PACKAGES):
        parser.error(f"supported packages: {', '.join(PACKAGES)}")
    if args.installed:
        if args.repeat_pairs != 1 or args.port or args.reference or args.list:
            parser.error("--installed uses two environments without path overrides")
        root = (args.output or OUTPUT.with_name("downstream-installed")).resolve()
        if args.action == "compare":
            return compare(root, [f"{pkg}.all" for pkg in packages], installed=True)
        if len(packages) != 1 or args.which == "both":
            parser.error("--installed needs one package and --which reference or port")
        return installed_run(packages[0], args.which, root)
    groups = {}
    for pkg in packages:
        components = dict(test_groups(pkg, single_session=args.single_session))
        if not args.group and not args.list and args.action == "run":
            count = check_wheel_targets(pkg, components)
            print(f"{pkg}: {count} wheel test modules covered exactly once", flush=True)
        groups.update(components)
    if args.group:
        if missing := set(args.group) - groups.keys():
            parser.error(f"unknown groups: {sorted(missing)}")
        groups = {key: groups[key] for key in args.group}
    if args.list:
        print(*groups, sep="\n")
        return False
    default = OUTPUT.with_name("downstream-session") if args.single_session else OUTPUT
    if args.repeat_pairs > 1:
        default = default.with_name(default.name + "-repeated")
    root = (args.output or default).resolve()
    if args.action == "compare":
        return compare_trials(root, groups, args.repeat_pairs)
    if args.which != "reference" and (
        not args.port or not (args.port / "numpy/__init__.py").is_file()
    ):
        parser.error("--port must be the parent of the as-numpy package")
    reference = args.reference.resolve() if args.reference else None
    if reference:
        if importlib.util.find_spec("numpy") is not None:
            parser.error("--reference requires an environment without another NumPy")
        if not (reference / "numpy/__init__.py").is_file():
            parser.error("--reference must be the parent of the NumPy wheel package")
        # Only the coordinator reads the reference RECORD for both workers.
        sys.path.insert(0, str(reference))
    wheels = {pkg: wheel_code(pkg) for pkg in ("numpy", *packages)}

    def run_side(folder, side):
        failure = False
        port = args.port.resolve() if side == "port" else None
        source = (port or reference or next(iter(groups.values()))[0]) / "numpy"
        digest = implementation_hash(source)
        for name, (site, targets) in groups.items():
            pkg = name.partition(".")[0]
            if pkg == "mpl_toolkits":
                pkg = "matplotlib"
            failure |= run_group(
                folder / side,
                name,
                site,
                targets,
                port,
                args.timeout,
                digest,
                {"numpy": wheels["numpy"], pkg: wheels[pkg]},
                reference,
            )
        if digest != implementation_hash(source):
            raise RuntimeError(f"{source} changed during the run")
        for pkg, original in wheels.items():
            if wheel_code(pkg) != original:
                raise RuntimeError(f"{pkg} wheel changed during the run")
        return failure

    if args.which != "both":
        return run_side(root, args.which)
    failed = False
    for folder, order in trials(root, args.repeat_pairs):
        for side in order:
            failed |= run_side(folder, side)
    failed |= compare_trials(root, groups, args.repeat_pairs)
    return failed


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2])
    else:
        sys.exit(main())
