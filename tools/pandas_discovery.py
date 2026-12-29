"""Inspect collection differences, with only unmodified PyPI wheels in the controls."""
from collections import Counter
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


def original():
    from verify_results import api, dump, fetch
    views = []
    for n, kind, artifact in (
        (52419683075, "downstream", "comparison-pandas"),
        (52428679448, "installed", "installed-ubuntu-24.04-pandas"),
    ):
        run = api(f"runs/{n}")
        assert run["conclusion"] == "success" and run["run_attempt"] == 1
        assert run["path"] == f".github/workflows/{kind}.yml"
        desc = {"head_sha":run["head_sha"], "archives":{}}
        files = api(f"runs/{n}/artifacts")["artifacts"]
        with fetch(desc, files, artifact) as z:
            reports = {side:json.loads(z.read(f"{side}/pandas.all.json")) for side in ("reference", "port")}
        views.append(reports)
        dump(f"discovery/{kind}-source.json", desc)
    first, second = views
    for side in first:
        ea, eb = (view[side]["environment"] for view in views)
        assert ea["wheel_code"]["pandas"] == eb["wheel_code"]["pandas"]
        print("Different versions", side, sorted(set(ea["packages"].items()) ^ set(eb["packages"].items())))
        a, b = first[side]["tests"], second[side]["tests"]
        changed = {key:(a.get(key),b.get(key)) for key in sorted(set(a) | set(b))
                   if a.get(key, ["missing"])[0] != b.get(key, ["missing"])[0]}
        print("Original changes", side, len(changed), list(changed.items())[:2])
        print("Original classifications", Counter((x[0],y[0]) for x,y in changed.values() if x and y))
        dump(f"discovery/{side}-original.json", changed)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def record(path, tools, target, mode, pre):
    import pytest
    site = Path(sysconfig.get_path("platlib")).resolve()
    test = "pandas.tests.extension.test_numpy"
    if pre == "numpy":
        import numpy as np
    if pre == "numpy-path":
        sys.path.insert(0, str(tools))
        import numpy as np
    recorder = load(tools, "downstream_tests")
    worker = load(tools, "test_worker")
    original = {k:recorder.wheel_code(k) for k in ("numpy", "pandas")}
    assert sys.prefix != sys.base_prefix
    opts = ["-q", "--tb=short", "--disable-warnings", "--xfail-tb", "-rfxXE",
            "--rootdir", str(site), "-o", "cache_dir=" + str(Path.cwd() / ".pytest_cache")]
    if mode == "cutdir":
        opts.extend(["--confcutdir", str(site)])
    if target == "name":
        opts.extend(["--pyargs", test])
    else:
        opts.append(str(site / "pandas/tests/extension/test_numpy.py"))
    class Observe:
        def pytest_runtest_logreport(self, report):
            if (report.when == "call" and
                "::test_arith_frame_with_scalar[object-__add__]" in report.nodeid):
                excerpt = report.longreprtext if report.longrepr else ""
                path.with_suffix(".result").write_text(excerpt + "\n" + str(report.outcome))
    print("Invocation", opts, flush=True)
    with path.with_suffix(".jsonl").open("x") as stream:
        monitor = recorder.recorder_for(stream, worker, lambda: recorder.installed_runtime(site, "reference"))
        status = pytest.main(opts, plugins=[monitor, Observe()])
        monitor.record("exit", int(status))
    rows = {}
    active, count, done, status = recorder.read_journal(path.with_suffix(".jsonl"), rows)
    assert not active and count and count == done and status in (0,1)
    assert {k:recorder.wheel_code(k) for k in ("numpy", "pandas")} == original
    path.write_text(json.dumps(rows))


def run(root):
    tools = Path(__file__).resolve().parents[2] / "code/tools"
    output = root / "evidence/discovery"
    output.mkdir(parents=True, exist_ok=True)
    trials = {}
    for flags, target, mode, pre in itertools.product(("-I",), ("name", "file"),
                                                     ("default", "cutdir"), ("cold",)):
        name = "_".join((flags[1:],target,mode,pre))
        dest = output / (name + ".json")
        work = root / name
        work.mkdir()
        env = os.environ.copy()
        for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "HYPOTHESIS_STORAGE_DIRECTORY"):
            directory = work / key
            directory.mkdir()
            env[key] = str(directory)
        with dest.with_suffix(".log").open("xb") as out:
            proc = subprocess.run([sys.executable, flags, "-B", "-u", __file__, "child", dest, tools, target, mode, pre],
                                  cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=300)
        if proc.returncode:
            print(dest.with_suffix(".log").read_text()[-1800:])
            proc.check_returncode()
        rows = json.loads(dest.read_bytes())
        trials[name] = rows
        print("Observation", name, dest.with_suffix(".result").read_text()[-1550:])
        print(name, len(rows), Counter(v[0] for v in rows.values()),
              Counter(v[0] for k,v in rows.items() if "::test_arith_frame_with_scalar[object-" in k))
    changed = {}
    for key in sorted(set().union(*(trial.keys() for trial in trials.values()))):
        values = [r.get(key, ["missing"])[0] for r in trials.values()]
        if len(set(values)) > 1:
            changed[key] = dict(zip(trials, values))
    print("Different outcomes", len(changed), list(changed.items())[:2])
    (output / "trials.json").write_text(json.dumps(changed, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "original":
        original()
    elif sys.argv[1] == "child":
        record(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
    else:
        run(Path(os.environ["RUNNER_TEMP"]))
