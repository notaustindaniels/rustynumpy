"""Repeat the original interactive backend file or scipy.signal in four clean installations.

Two independent NumPy wheel installs measure reproducibility on this very
host. All environments run in all positions. Do not filter markers or IDs.
"""

from collections import Counter
import importlib.util
from itertools import pairwise
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


SUBJECT = os.environ["CONTROL_SUITE"]
IS_SCIPY = SUBJECT.startswith("scipy")
PACKAGE = "scipy" if IS_SCIPY else "matplotlib"
TARGET = "scipy.signal" if IS_SCIPY else "matplotlib.tests.test_backends_interactive"


def module(directory, name):
    spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def run(name, tools, path):
    assert sys.flags.isolated and sys.prefix != sys.base_prefix
    assert not ({"PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MPLBACKEND"} & os.environ.keys())
    import pytest
    recorder = module(tools, "downstream_tests")
    reporting = module(tools, "test_worker")
    root = Path(sysconfig.get_path("platlib")).resolve()
    assert root.is_relative_to(Path(sys.prefix).resolve())
    side = "port" if name in {"base", "port"} else "reference"
    wheel = recorder.wheel_code(PACKAGE)
    original = recorder.wheel_code("numpy") if side == "reference" else None
    sha = recorder.implementation_hash(root / "numpy")
    journal = path.with_suffix(".jsonl")
    with journal.open("x", encoding="utf-8") as out:
        plugin = recorder.recorder_for(out, reporting, lambda: recorder.installed_runtime(root, side))
        status = pytest.main([
            "-q", "--tb=short", "-rfxXE", "--xfail-tb", "--color=no", "--disable-warnings",
            "--continue-on-collection-errors", "--rootdir", str(root),
            "-o", "cache_dir=" + str(Path.cwd() / ".pytest_cache"),
            "--pyargs", TARGET,
        ], plugins=[plugin])
        plugin.record("exit", int(status))
    results = {}
    active, expected, recorded, code = recorder.read_journal(journal, results)
    assert not active and expected and expected == recorded and code in (0, 1)
    recorder.installed_runtime(root, side)
    assert recorder.wheel_code(PACKAGE) == wheel
    if original:
        assert recorder.wheel_code("numpy") == original
    assert recorder.implementation_hash(root / "numpy") == sha
    path.write_text(json.dumps(dict(name=name, env=recorder.fingerprint(), wheel=wheel,
                                     reference=original, implementation=sha, tests=results), indent=2))


def main(base, output, scratch):
    tools = base / "tools"
    names = ("left", "right", "base", "port")
    # All positions and all distinct ordered pairs of consecutive installations.
    orders = [[names[(j+i)%4] for j in (0,1,3,2)] for i in range(4)]
    assert all(set(column) == set(names) for column in zip(*orders, strict=True))
    assert len({link for order in orders for link in pairwise(order)}) == 12
    results = []
    for trial, order in enumerate(orders, 1):
        for position, name in enumerate(order, 1):
            trial_id = f"{trial}-{position}-{name}"
            print("Starting", trial_id, flush=True)
            work = scratch / trial_id
            work.mkdir()
            venv = base / "build" / name
            env = os.environ | {"VIRTUAL_ENV": str(venv), "PATH": str(venv / "bin") + ":" + os.environ["PATH"]}
            for key in ("HOME", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "HYPOTHESIS_STORAGE_DIRECTORY"):
                directory = work / key.lower()
                directory.mkdir()
                env[key] = str(directory)
            env.update(TEMP=env["TMPDIR"], TMP=env["TMPDIR"])
            path = output / (trial_id + ".json")
            with path.with_suffix(".log").open("xb") as log:
                child = subprocess.run(
                    [venv / "bin/python", "-I", "-B", "-X", "faulthandler", "-u", __file__,
                     "run", name, tools, path], cwd=work, env=env,
                    stdout=log, stderr=subprocess.STDOUT, timeout=450
                )
            if child.returncode != 0:
                print(path.with_suffix(".log").read_text(errors="replace")[-2400:])
                child.check_returncode()
            entry = json.loads(path.read_bytes())
            rows = entry["tests"]
            print(trial_id, Counter(v[0] for v in rows.values()), flush=True)
            results.append(entry)
    first = results[0]
    for entry in results:
        assert entry["env"] == first["env"] and entry["wheel"] == first["wheel"]
        assert entry["tests"].keys() == first["tests"].keys()
        if entry["name"] in ("left", "right"):
            assert entry["reference"] == first["reference"]
    assert len({entry["implementation"] for entry in results}) == 3
    for n in names:
        hashes={r["implementation"] for r in results if r["name"]==n}
        assert len(hashes)==1
        print("HASH",n,hashes.pop())
    summary = {"env": first["env"], "observations": {}, "order": [r["name"] for r in results],
               "test_count": len(first["tests"])}
    changes = 0
    for ident in sorted(first["tests"]):
        values = [r["tests"][ident][0] for r in results]
        changed = len(set(values)) > 1
        if changed or "other_signal_before_sigint" in ident or "test_sepfir2d_strided_3" in ident:
            groups = {name: [r["tests"][ident][0] for r in results if r["name"] == name] for name in names}
            summary["observations"][ident] = groups
            print("Observed", ident, groups)
        changes += int(changed)
    for n in names:
        observed=Counter()
        for ident,groups in summary["observations"].items():
            if IS_SCIPY and "test_sepfir2d_strided_3[numpy-" in ident:
                print("FILTER",n,ident,groups[n])
            if "test_other_signal_before_sigint[show-" in ident and "MPLBACKEND=macosx" in ident:
                observed.update(groups[n])
        if not IS_SCIPY:
            print("NATIVE",n,dict(observed))
            assert sum(observed.values())==len(orders)
    assert len(first["tests"])==(15907 if IS_SCIPY else 166) and len(results)==16
    for entry in results:
        assert not {"failed","error","timeout","crashed"} & {v[0] for v in entry["tests"].values()}
    summary["varying_outcomes"] = changes
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Recorded", len(results), "sessions with", len(first["tests"]), "tests each.", changes, "varying outcomes.")
    if changes:
        raise SystemExit("The 16 sessions did not all agree. See summary.json for the observed differences.")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        main(*(Path(p).resolve() for p in sys.argv[1:]))
