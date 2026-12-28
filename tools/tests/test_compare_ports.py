"""Three-way comparison is separate from the strict two-way check."""

import pytest
from compare_ports import compare
from numpy_tests import Outcome, Results


def report(status="passed", reason="reason", package="rustynumpy"):
    tests = {"untouched": Outcome("passed")}
    if status:
        tests["old"] = Outcome(status, 1.0, reason)
    about = {
        "package": package,
        "python version": "3.13",
        "numpy version": "2.5.3",
        "platform": "Linux x86_64",
    }
    return Results(about, {"test.py": tests})


@pytest.mark.parametrize("status", ["skipped", "xfailed", None])
def test_host_collection_change(status, capsys):
    before = report("xpassed")
    current = report(status)
    wheel = report(status, package="numpy")
    assert not compare(before, current, wheel)
    assert "1 previous passes changed, 1 match the wheel" in capsys.readouterr().out
    assert compare(before, current, report(package="numpy"))
    assert compare(before, current, report("xpassed", package="numpy"))
    wheel.files["test.py"]["extra"] = Outcome("passed")
    assert compare(before, current, wheel)


@pytest.mark.parametrize("status", ["failed", "timeout", "error", "crashed"])
def test_matching_failure_is_still_a_regression(status):
    assert compare(report(), report(status), report(status, package="numpy"))


def test_changed_reason_and_missing_file():
    before = report()
    current = report("skipped")
    wheel = report("skipped", "different", package="numpy")
    assert compare(before, current, wheel)
    for report_ in (current, wheel):
        report_.files = {"other.py": {"other": Outcome("passed")}}
    assert compare(before, current, wheel)


def test_require_same_platform():
    other = report(package="numpy")
    other.about["platform"] = "Darwin arm64"
    with pytest.raises(ValueError, match="platform"):
        compare(report(), report(), other)


def test_historical_runner_requires_complete_results(tmp_path, monkeypatch):
    import argparse

    import compare_ports

    monkeypatch.chdir(tmp_path)
    package = tmp_path / "old"
    tests = package / "tests"
    tests.mkdir(parents=True)
    (tests / "suite.ini").touch()
    (tests / "test_sample.py").touch()
    options = argparse.Namespace(directory=package, memory=10, jobs=2)
    previous = report()
    output = tmp_path / "build/numpy-tests.json"

    def run(command, check):
        assert check is False
        assert "--fresh" in command
        previous.save(output)
        return argparse.Namespace(returncode=1)

    monkeypatch.setattr(compare_ports.subprocess, "run", run)
    with pytest.raises(SystemExit, match="Incomplete historical report"):
        compare_ports.measure(options)
    previous.files["tests/test_sample.py"] = previous.files.pop("test.py")
    output.unlink()
    compare_ports.measure(options)
    with pytest.raises(SystemExit, match="fresh historical checkout"):
        compare_ports.measure(options)
    output.unlink()
    previous.files["tests/test_sample.py"]["old"] = Outcome("crashed")
    with pytest.raises(SystemExit, match="Invalid historical run"):
        compare_ports.measure(options)
