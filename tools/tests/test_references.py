"""Require all NumPy passes in the live and committed reports."""

import pytest
from compare_ports import references
from numpy_tests import Outcome, Results


def results(status, *, port=False, features=("v3",), reason="no v4"):
    info = {
        "package": "rustynumpy" if port else "numpy",
        "rustynumpy version": "0.1" if port else None,
        "platform": "Linux x86_64",
        "numpy version": "2.5.3",
        "python version": "3.13.18",
        "cpu features": list(features),
    }
    tests = {"always": Outcome("passed")}
    if status:
        tests["case"] = Outcome(status, 0.1, reason)
    return Results(info, {"test.py": tests})


def test_stored_pass_on_a_different_cpu(capsys):
    saved = results("passed", features=("v3", "v4"))
    after = results("skipped", port=True)
    wheel = results("skipped")
    assert not references(after, wheel, saved)
    assert "1 identical host skips" in capsys.readouterr().out
    assert references(after, wheel, results("passed"))
    assert references(after, results("skipped", reason="other"), saved)
    wheel.files["test.py"]["more"] = Outcome("skipped")
    assert references(after, wheel, saved)


@pytest.mark.parametrize("status", ["skipped", "xfailed", "failed", None])
@pytest.mark.parametrize("positive", ["passed", "xpassed"])
def test_live_pass_is_required(status, positive):
    after = results(status, port=True)
    assert references(after, results(positive), results(None))
    assert references(after, results(positive), results(positive))


@pytest.mark.parametrize("status", ["crashed", "timeout", "error"])
def test_incomplete_reports_cannot_lose_or_define_the_live_pass_set(status):
    for port, wheel in [(status, "passed"), ("passed", status), (status, status)]:
        with pytest.raises(ValueError, match=status):
            references(results(port, port=True), results(wheel), results("passed"))


@pytest.mark.parametrize("status", ["xfailed", "failed", None])
def test_two_nonpasses_cannot_replace_a_stored_pass(status):
    after = results(status, port=True)
    saved = results("passed", features=("v3", "v4"))
    assert references(after, results(status), saved)


def test_new_failure_without_a_previous_pass():
    assert references(results("failed", port=True), results("skipped"), results(None))


def test_unchanged_omissions_are_still_counted(capsys):
    after, live, saved = (
        results("passed", port=True),
        results("passed"),
        results("passed"),
    )
    omitted = "_core/tests/test_simd.py"
    live.files[omitted] = {"private": Outcome("passed")}
    after.files[omitted] = {}
    assert not references(after, live, saved)
    assert "1 documented omissions" in capsys.readouterr().out
    del after.files[omitted]
    with pytest.raises(ValueError, match="files"):
        references(after, live, saved)


@pytest.mark.parametrize(
    "key", ["platform", "numpy version", "python version", "cpu features"]
)
def test_reports_must_share_a_host(key):
    wheel = results("passed")
    after = results("passed", port=True)
    after.about[key] = "changed"
    with pytest.raises(ValueError, match=key):
        references(after, wheel, results("passed"))
