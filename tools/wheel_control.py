"""Repeat one entire upstream file on the unmodified NumPy wheel alone.

This is a control for the macOS signal investigation, separate from the
complete runs of matplotlib. Do not substitute these outcomes for them.
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

import downstream_tests as runner

reference = Path("build/reference").resolve()
site = Path(importlib.metadata.distribution("matplotlib").locate_file("")).resolve()
assert not importlib.util.find_spec("numpy")
sys.path.insert(0, str(reference))
original = {k: runner.wheel_code(k) for k in ("numpy", "matplotlib")}
digest = runner.implementation_hash(reference / "numpy")
root = Path("build/controls").resolve()
target = "matplotlib/tests/test_backends_interactive.py"
tag = "matplotlib.tests.test_backends_interactive"
groups = {}
for i in range(1, 9):
    folder = root / f"trial-{i}" / "reference"
    failed = runner.run_group(folder, tag, site, [target], None, 1200, digest,
                              original, reference)
    current = json.loads((folder / (tag + ".json")).read_bytes())
    assert not failed and current["attempts"] == 1 and current["tests"]
    assert current["environment"]["packages"]["matplotlib"] == "3.11.2"
    assert current["environment"]["packages"]["numpy"] == "2.5.3"
    assert current["environment"]["isolated"]
    assert current["numpy_sha256"] == digest
    assert runner.implementation_hash(reference / "numpy") == digest
    assert {k: runner.wheel_code(k) for k in original} == original
    assert Path(importlib.util.find_spec("numpy").origin) == reference / "numpy" / "__init__.py"
    groups[i] = current
    assert current["environment"] == groups[1]["environment"]

ids = set.union(*(set(g["tests"]) for g in groups.values()))
variations = {}
for ident in sorted(ids):
    outcomes = [g["tests"].get(ident, ["missing"])[0] for g in groups.values()]
    if len(set(outcomes)) > 1 or "test_other_signal_before_sigint[show-kwargs0-MPLBACKEND=macosx" in ident:
        variations[ident] = outcomes
        print(ident, outcomes, flush=True)
assert any("test_other_signal_before_sigint[show-kwargs0-MPLBACKEND=macosx" in k
           for k in variations)
summary = {"test_file": target, "sha256": hashlib.sha256((site / target).read_bytes()).hexdigest(),
           "environment": groups[1]["environment"], "numpy_sha256": digest,
           "repetitions": len(groups), "changes_and_signal_test": variations}
(root / "baseline.json").write_text(json.dumps(summary, indent=2) + "\n")
