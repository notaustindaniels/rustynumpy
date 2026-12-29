"""A crash or collection failure must never turn a missing test into a match."""

import base64
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "downstream_tests.py"
spec = importlib.util.spec_from_file_location("downstream_tests", TOOL)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_scipy_dataset_fallback_preserves_origin():
    url = "https://raw.githubusercontent.com/scipy/dataset-ascent/main/ascent.dat"
    assert runner.github_contents_url(url, "ascent.dat") == (
        "https://api.github.com/repos/scipy/dataset-ascent/contents/ascent.dat?ref=main"
    )
    assert runner.github_contents_url(url, "face.dat") is None
    assert runner.github_contents_url(url.replace("main", "dev"), "ascent.dat") is None
    assert (
        runner.github_contents_url(url.replace("scipy", "other"), "ascent.dat") is None
    )


@pytest.mark.parametrize("filename", ["tests/test_example.py", "core.so", "lib.so.1"])
def test_wheel_code_matches_record(tmp_path, filename, monkeypatch):
    info = tmp_path / "example-1.dist-info"
    info.mkdir()
    original = b"original"
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(original).digest()).decode().rstrip("=")
    )
    (info / "RECORD").write_text(f"{filename},sha256={digest},8\n")
    dist = importlib.metadata.PathDistribution(info)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    code = tmp_path / filename
    code.parent.mkdir(exist_ok=True)
    code.write_bytes(original)
    assert runner.wheel_code("example")["files"] == 1
    code.write_bytes(b"altered!")
    with pytest.raises(RuntimeError, match="Modified example wheel file"):
        runner.wheel_code("example")


@pytest.mark.parametrize(
    ("before", "after", "same_build", "must_fail"),
    [
        ("passed", "passed", False, False),
        ("failed", "failed", False, False),
        ("passed", "passed", True, True),
        ("skipped", "passed", False, True),
        ("xfailed", "xpassed", False, True),
        ("skipped", "failed", False, True),
        ("passed", None, False, True),
        (None, None, False, True),
    ],
)
def test_compare_requires_identical_outcomes_on_distinct_builds(
    tmp_path, before, after, same_build, must_fail
):
    for side, status in zip(runner.IMPLEMENTATIONS, (before, after)):
        folder = tmp_path / side
        folder.mkdir()
        report = {
            "group": "pkg",
            "tests": {"case": [status, None]} if status else {},
            "targets": ["pkg"],
            "environment": {},
            "implementation": side,
            "numpy_sha256": "same" if same_build else side,
        }
        (folder / "pkg.json").write_text(json.dumps(report))
    assert runner.compare(tmp_path, ["pkg"]) is must_fail


def test_compare_passes(tmp_path):
    ref = {
        "a": ["passed", None],
        "b": ["passed", None],
        "c": ["xpassed", None],
        "d": ["skipped", "optional"],
    }
    port = {
        "a": ["skipped", "missing dependency"],
        "c": ["failed", "wrong result"],
        "d": ["passed", None],
    }
    for side, tests in zip(runner.IMPLEMENTATIONS, [ref, port]):
        (tmp_path / side).mkdir()
        (tmp_path / side / "pkg.json").write_text(
            json.dumps(
                {
                    "group": "pkg",
                    "tests": tests,
                    "environment": {},
                    "targets": [],
                    "numpy_sha256": side,
                    "implementation": side,
                }
            )
        )
    assert runner.compare(tmp_path, ["pkg"])
    rows = json.loads((tmp_path / "differences.json").read_text())
    assert [row["id"] for row in rows if row["lost_pass"]] == ["a", "b", "c"]
    assert rows[1]["port"] == "missing"
    assert rows[-1]["reference"] == "skipped"


def test_resume_after_crash(tmp_path, monkeypatch):
    def fake(job, work, log, timeout):
        records = [["result", "mod::<collection>", "skipped", "missing package"]]
        if not job["completed"]:
            records += [
                ["count", 3],
                ["start", "one"],
                ["result", "one", "passed", None],
                ["start", "two"],
            ]
            code = -11
        else:
            assert set(job["completed"]) == {"mod::<collection>", "one", "two"}
            records += [
                ["count", 1],
                ["start", "three"],
                ["result", "three", "failed", "broken"],
                ["exit", 1],
            ]
            code = 0
        Path(job["journal"]).write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
        return code

    monkeypatch.setattr(runner, "run_process", fake)
    assert runner.run_group(tmp_path, "pkg", tmp_path, [], None, 0, "hash")
    summary = json.loads((tmp_path / "pkg.json").read_text())
    assert summary["attempts"] == 2
    assert runner.outcomes(summary["tests"]) == {
        "passed": 1,
        "crashed": 1,
        "failed": 1,
        "skipped": 1,
    }


def test_incomplete_journal(tmp_path):
    journal = tmp_path / "events"
    journal.write_text('["count", 1]\n["start", "test"]\n["result", "test", "pass')
    assert runner.read_journal(journal, {}) == ("test", 1, 0, None)
    journal.write_text('["result", "other", "passed", null]\n')
    with pytest.raises(RuntimeError, match="unpaired"):
        runner.read_journal(journal, {})


def test_compare_adjacent_float_parameters():
    a, b = "test_f[9.999999999999999e-06]", "test_f[1e-05]"
    ref = {a: ["passed", None]}
    port = {b: ["passed", None]}
    identity = ["pkg.py", "test_f", "k", 5, "float64"]
    left = {a: [*identity, (9.999999999999999e-06).hex()]}
    right = {b: [*identity, (1e-05).hex()]}
    (diff,) = runner.differences(ref, port, left, right)
    assert (diff["id"], diff["port_id"]) == (a, b)
    assert diff["parameter_hex"] == [left[a][-1], right[b][-1]]
    assert not diff["lost_pass"]
    for outcome in ("failed", "xfailed", "skipped", "crashed", "timeout"):
        changes = runner.differences(ref, {b: [outcome, "reason"]}, left, right)
        assert [row["id"] for row in changes if row["lost_pass"]] == [a]
    for other in (
        ["other.py", *identity[1:], right[b][-1]],
        [*identity[:3], 4, *right[b][4:]],
        [*identity, (1e-04).hex()],
    ):
        changes = runner.differences(ref, port, left, {b: other})
        assert [row["id"] for row in changes if row["lost_pass"]] == [a]


def test_hidden_reference_install(tmp_path):
    roots = [tmp_path / name for name in ("port", "wheel")]
    for root in roots:
        (root / "numpy").mkdir(parents=True)
        (root / "numpy/__init__.py").write_text("raise AssertionError('do not import')")
    paths = list(map(str, roots))
    runner.check_isolation(roots[0], paths[:1])
    with pytest.raises(RuntimeError, match="Expected only"):
        runner.check_isolation(roots[0], paths)
    with pytest.raises(RuntimeError, match="Expected only"):
        runner.check_isolation(roots[0], paths[1:])


def test_shared_fixture_error_is_incomplete(tmp_path):
    for side in runner.IMPLEMENTATIONS:
        folder = tmp_path / side
        folder.mkdir()
        (folder / "pkg.json").write_text(
            json.dumps(
                {
                    "group": "pkg",
                    "tests": {"test_data": ["error", "HTTP 503"]},
                    "environment": {},
                    "targets": [],
                    "numpy_sha256": side,
                    "implementation": side,
                }
            )
        )
    assert runner.compare(tmp_path, ["pkg"])
    assert json.loads((tmp_path / "differences.json").read_text()) == []


@pytest.mark.parametrize(
    ("package", "targets", "expected"),
    [
        (
            "scipy",
            [
                "scipy/datasets/tests/test_img.py",
                "scipy/test_root.py",
                "scipy/linalg/tests/test_mat.py",
            ],
            ["scipy/datasets", "scipy/linalg", "scipy/test_root.py"],
        ),
        (
            "pandas",
            ["pandas/tests/frame/test_frame.py", "pandas/tests/test_top.py"],
            ["pandas/tests/frame", "pandas/tests/test_top.py"],
        ),
        (
            "matplotlib",
            [
                "matplotlib/tests/test_axis.py",
                "mpl_toolkits/mplot3d/tests/test_axes.py",
            ],
            ["matplotlib/tests", "mpl_toolkits/mplot3d/tests"],
        ),
    ],
)
def test_single_session_keeps_component_targets(
    monkeypatch, tmp_path, package, targets, expected
):
    site = tmp_path.resolve()
    for target in targets:
        path = site / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    origin = site / package / "__init__.py"
    origin.touch()
    spec = importlib.util.spec_from_file_location(package, origin)
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: spec)
    grouped = list(runner.test_groups(package))
    assert len(grouped) == len(expected)
    normal = [target for _, (_, items) in grouped for target in items]
    assert normal == [str(Path(path)) for path in expected]
    assert list(runner.test_groups(package, single_session=True)) == [
        (f"{package}.all", (site, normal))
    ]


def test_trials_order(tmp_path):
    assert list(runner.trials(tmp_path, 1)) == [(tmp_path, ("reference", "port"))]
    assert list(runner.trials(tmp_path, 4)) == [
        (tmp_path / "trial-1", ("reference", "port")),
        (tmp_path / "trial-2", ("port", "reference")),
        (tmp_path / "trial-3", ("reference", "port")),
        (tmp_path / "trial-4", ("port", "reference")),
    ]


@pytest.mark.parametrize(
    ("initial", "later", "variation", "must_fail"),
    [
        (("xpassed", "xpassed"), ("xpassed", "xpassed"), [], False),
        (("xpassed", "xfailed"), ("xpassed", "xpassed"), ["port"], True),
        (("xpassed", "xfailed"), ("xpassed", "xfailed"), [], True),
        (("xfailed", "xpassed"), ("xpassed", "xpassed"), ["reference"], True),
        (
            ("xfailed", "xfailed"),
            ("xpassed", "xpassed"),
            list(runner.IMPLEMENTATIONS),
            True,
        ),
        (("passed", "passed"), (None, None), list(runner.IMPLEMENTATIONS), True),
    ],
)
def test_repeat_pairs_preserves_each_comparison(
    tmp_path, initial, later, variation, must_fail
):
    for index, outcomes in enumerate((initial, later), 1):
        for side, status in zip(runner.IMPLEMENTATIONS, outcomes):
            folder = tmp_path / f"trial-{index}" / side
            folder.mkdir(parents=True)
            tests = {"ordinary": ["passed", None]}
            if status:
                tests["suspect"] = [status, None]
            report = {
                "group": "pkg",
                "tests": tests,
                "environment": {},
                "targets": ["pkg"],
                "numpy_sha256": side,
                "implementation": side,
            }
            (folder / "pkg.json").write_text(json.dumps(report))
    assert runner.compare_trials(tmp_path, ["pkg"], 2) is must_fail
    for index, outcomes in enumerate((initial, later), 1):
        directory = tmp_path / f"trial-{index}"
        diff = json.loads((directory / "differences.json").read_text())
        assert len(diff) == int(outcomes[0] != outcomes[1])
    changes = json.loads((tmp_path / "variation.json").read_text())
    assert [entry["side"] for entry in changes] == variation
    for entry in changes:
        side = runner.IMPLEMENTATIONS.index(entry["side"])
        assert entry["id"] == "suspect"
        assert entry["outcomes"] == [initial[side], later[side] or "missing"]
    latest = tmp_path / "trial-2" / "reference" / "pkg.json"
    report = json.loads(latest.read_text())
    report["numpy_sha256"] = "different"
    latest.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="Changed environment, targets or build"):
        runner.compare_trials(tmp_path, ["pkg"], 2)


def test_wheel_targets_include_separate_namespace_and_top_level_files(
    tmp_path, monkeypatch
):
    info = tmp_path / "example-1.dist-info"
    info.mkdir()
    record = info / "RECORD"
    record.write_text(
        "example/tests/test_base.py,,\n"
        "example/tests/sub/extra_test.py,,\n"
        "example/tests/conftest.py,,\n"
        "example/test_data/helpers.py,,\n"
        "example/test_main.py,,\n"
        "toolkits/other/tests/test_shapes.py,,\n"
    )
    for entry in record.read_text().splitlines():
        module = tmp_path / entry.split(",")[0]
        module.parent.mkdir(parents=True, exist_ok=True)
        module.touch()
    (tmp_path / "example/core.py").touch()
    monkeypatch.setattr(
        runner.importlib.metadata,
        "distribution",
        lambda name: importlib.metadata.PathDistribution(info),
    )
    groups = {"example": (tmp_path, ["example/tests", "example/test_main.py"])}
    with pytest.raises(RuntimeError, match="test_shapes.py covered by 0 targets"):
        runner.check_wheel_targets("example", groups)
    groups["toolkits.other.tests"] = tmp_path, ["toolkits/other/tests"]
    assert runner.check_wheel_targets("example", groups) == 4
    groups["nested"] = tmp_path, ["example/tests/sub"]
    with pytest.raises(RuntimeError, match="extra_test.py covered by 2 targets"):
        runner.check_wheel_targets("example", groups)
    record.write_text("example/core.py,,\n")
    with pytest.raises(RuntimeError, match="No pytest test modules"):
        runner.check_wheel_targets("example", groups)


def test_missing_wheel_module_fails_integrity_check(tmp_path, monkeypatch):
    info = tmp_path / "example-1.dist-info"
    info.mkdir()
    module = tmp_path / "present.py"
    module.write_bytes(b"original")
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(module.read_bytes()).digest())
        .decode()
        .rstrip("=")
    )
    (info / "RECORD").write_text(
        f"present.py,sha256={digest},8\n"
        f'"tests/test_missing,quoted.py",sha256={digest},8\n'
    )
    dist = importlib.metadata.PathDistribution(info)
    monkeypatch.setattr(runner.importlib.metadata, "distribution", lambda name: dist)
    with pytest.raises(
        RuntimeError, match="Missing example wheel file: .*test_missing,quoted"
    ):
        runner.wheel_code("example")


def test_new_session_only_records_results():
    recorder = runner.recorder_for(None, None, None)
    assert not hasattr(recorder, "pytest_collection_modifyitems")


def test_installed_requires_isolated_python(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.sys, "base_prefix", runner.sys.prefix)
    with pytest.raises(RuntimeError, match="virtual environment"):
        runner.installed_run("scipy", "port", tmp_path)


def test_installed_reports_are_distinct_from_overlay_checks(tmp_path):
    for side in runner.IMPLEMENTATIONS:
        folder = tmp_path / side
        folder.mkdir()
        data = {
            "group": "scipy.all",
            "tests": {"case": ["passed", None]},
            "environment": {"mode": "installed"},
            "implementation": side,
            "numpy_sha256": side,
            "numpy_record": {"files": 100} if side == "reference" else None,
            "targets": ["scipy"],
        }
        (folder / "scipy.all.json").write_text(json.dumps(data))

    assert not runner.compare(tmp_path, ["scipy.all"], installed=True)
    with pytest.raises(ValueError, match="installation mode"):
        runner.compare(tmp_path, ["scipy.all"])
    data["numpy_record"] = {"files": 100}
    (tmp_path / "port" / "scipy.all.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="wheel record"):
        runner.compare(tmp_path, ["scipy.all"], installed=True)


def test_installed_matplotlib_includes_external_toolkits():
    targets = runner.installed_targets("matplotlib")
    assert set(targets) == {
        "matplotlib.tests",
        "mpl_toolkits.axes_grid1.tests",
        "mpl_toolkits.axisartist.tests",
        "mpl_toolkits.mplot3d.tests",
    }
