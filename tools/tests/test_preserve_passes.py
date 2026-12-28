"""An extra pass cannot compensate for a missing or skipped one."""

import pytest
from numpy_tests import Outcome, Results, preserve_passes


@pytest.mark.parametrize("status", ["failed", "skipped", "crashed", "xfailed", "timeout"])
def test_preserves_individual_passes(status):
    before = Results(files={"f": {"a": Outcome("passed"), "b": Outcome("xpassed")}})
    after = Results(files={"f": {"a": Outcome("passed"), "c": Outcome("passed")}})
    assert preserve_passes(before, after)
    after.files["f"]["b"] = Outcome(status)
    assert preserve_passes(before, after)
    after.files["f"]["b"] = Outcome("passed")
    assert not preserve_passes(before, after)


def test_rejects_empty_reference():
    with pytest.raises(ValueError, match="no passing tests"):
        preserve_passes(Results(), Results())
