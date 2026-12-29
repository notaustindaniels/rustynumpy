"""Independent installed-wheel run. Start with python -I in an empty directory.

Use pytest's package discovery on the actual installed packages. Listen for
outcomes only. Both virtual environments have ordinary site-packages trees.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
import sysconfig
import time
from pathlib import Path


def tool(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


runner = tool("downstream_tests")


def capture(pkg, output, side):
    import pytest

    reports = tool("test_worker")
    site = Path(sysconfig.get_path("platlib")).resolve()
    assert sys.flags.isolated and sys.prefix != sys.base_prefix
    assert "PYTHONPATH" not in os.environ and site.is_relative_to(Path(sys.prefix).resolve())
    runner.check_isolation(site, sys.path)
    assert not any(Path(p).resolve() == Path.cwd() for p in sys.path)
    assert Path(importlib.metadata.distribution("numpy").locate_file("numpy")).resolve() == site / "numpy"
    assert importlib.metadata.version("numpy") == "2.5.3"
    assert Path(importlib.metadata.distribution(pkg).locate_file(pkg)).resolve() == site / pkg

    selected = {
        "scipy": ["scipy"],
        "pandas": ["pandas.tests"],
        "matplotlib": [
            "matplotlib.tests", "mpl_toolkits.axes_grid1.tests", "mpl_toolkits.axisartist.tests",
            "mpl_toolkits.mplot3d.tests",
        ],
    }[pkg]
    targets = [s.replace(".", "/") for s in selected]
    name = pkg + ".all"
    count = runner.check_wheel_targets(pkg, {name: (site, targets)})
    wheel = runner.wheel_code(pkg)
    reference = runner.wheel_code("numpy") if side == "reference" else None
    runtime = runner.implementation_hash(site / "numpy")
    environment = {
        **runner.fingerprint(),
        "isolated": True, "wheel_code": {pkg: wheel},
        "mode": "installed", "test_modules": count, "pyargs": selected,
    }
    print(sys.version, environment["platform"], side, selected, count, wheel, flush=True)
    print("Import path before pytest:", sys.path, flush=True)
    if pkg == "scipy":
        runner.cache_scipy_datasets()
    dest = output / side
    dest.mkdir(exist_ok=True, parents=True)
    journal = dest / (name + ".jsonl")

    class Results:
        def write(self, *row):
            print(json.dumps(row), file=stream, flush=True)

        def pytest_collectreport(self, report):
            if not report.passed:
                state = "error" if report.failed else "skipped"
                self.write("result", report.nodeid + "::<collection>", state, reports.reason(report))

        def pytest_collection_finish(self, session):
            import numpy as np

            assert hasattr(np, "__rustynumpy_version__") == (side == "port")
            assert np.__version__ == "2.5.3"
            assert Path(np.__file__).resolve() == site / "numpy/__init__.py"
            self.write("count", len(session.items))
            for item in session.items:
                parameter = runner.float_parameter(item, np)
                if parameter is not None:
                    self.write("parameter", item.nodeid, parameter)

        def pytest_runtest_logstart(self, nodeid):
            self.phases = []
            self.write("start", nodeid)

        def pytest_runtest_logreport(self, report):
            self.phases.append(report)

        def pytest_runtest_logfinish(self, nodeid):
            if not self.phases:
                raise RuntimeError(f"no phases reported for {nodeid}")
            self.write("result", nodeid, *reports.summarise(self.phases))

    start = time.monotonic()
    with journal.open("x") as stream:
        status = pytest.main([
            "-q", "--tb=short", "-rfxXE", "--xfail-tb", "--color=no", "--disable-warnings",
            "--continue-on-collection-errors", "--rootdir", str(site),
            "-o", "cache_dir=" + str(Path.cwd() / ".pytest_cache"), "--pyargs", *selected,
        ], plugins=[Results()])
        print(json.dumps(["exit", int(status)]), file=stream)
    rows = {}
    parameters = {}
    active, expected, recorded, code = runner.read_journal(journal, rows, parameters)
    assert active is None and recorded == expected and expected > 0 and code in (0, 1)
    runner.check_isolation(site, sys.path)
    assert runtime == runner.implementation_hash(site / "numpy")
    assert runner.wheel_code(pkg) == wheel
    if reference is not None:
        assert runner.wheel_code("numpy") == reference
    for module, value in tuple(sys.modules.items()):
        if module == "numpy" or module.startswith("numpy."):
            path = getattr(value, "__file__", None)
            if path:
                assert Path(path).resolve().is_relative_to(site / "numpy"), path
    result = dict(group=name, tests=rows, float_parameters=parameters, environment=environment,
                  implementation=side, attempts=1, duration=round(time.monotonic() - start, 2),
                  numpy_sha256=runtime, numpy_record=reference, targets=targets)
    (dest / (name + ".json")).write_text(json.dumps(result))
    journal.unlink()
    print("Installed", side, pkg, runner.outcomes(rows), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("reference", "port", "compare"))
    parser.add_argument("package", choices=runner.PACKAGES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if args.action == "compare":
        raise SystemExit(runner.compare(args.output, [args.package + ".all"]))
    capture(args.package, args.output, args.action)


if __name__ == "__main__":
    main()
