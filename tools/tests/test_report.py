"""The historical per-file denominator counts only ordinary reference passes."""

from numpy_tests import Outcome, Results, as_markdown


def test_report_counts_xpass_by_id():
    about = {
        "numpy version": "2.5.3",
        "rustynumpy version": "0.1.0",
        "python version": "3.13",
        "platform": "Linux",
    }

    def suite(**kinds):
        return Results(
            about, {"test_file.py": {k: Outcome(v) for k, v in kinds.items()}}
        )

    reference = suite(a="passed", b="xpassed", c="xpassed", d="skipped")
    port = suite(a="xpassed", b="passed", c="xfailed", d="passed", e="passed")
    report = as_markdown(reference, port)
    assert "**1 of 1 tests, 100 %**" in report
    assert "Of the 2 unexpected" in report
    assert "(XPASS) on NumPy, 1 also passed" in report
    assert "Including them gives\n**2 of 3**" in report
