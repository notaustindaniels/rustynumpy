"""All SIMD passes on this host count, including tests with changing class names."""

import pytest
from compare_ports import references
from numpy_tests import Outcome, Results, is_worse


SIMD = "_core/tests/test_simd.py"
MODULE = "_core/tests/test_simd_module.py"
CASE = "Test_SIMD_BOOL_512_X86_V4_b8::test_tobits"
INACTIVE = "Test_SIMD_BOOL__X86_V4_b8::test_tobits"
NO_CPU = Outcome("skipped", 0, "target 'X86_V4' isn't supported by current machine")


def suite(*, port=False, wide=True):
    info = {
        "package": "numpy",
        "rustynumpy version": "0.1.0" if port else None,
        "platform": "Linux x86_64",
        "numpy version": "2.5.3",
        "python version": "3.13.18",
        "cpu features": ["X86_V3", "X86_V4"] if wide else ["X86_V3"],
        "simd targets": {"X86_V3": 256, "X86_V4": 512 if wide else None, "baseline": 128},
    }
    return Results(
        info,
        {
            SIMD: {CASE: Outcome("passed")} if wide else {INACTIVE: NO_CPU},
            MODULE: {"Test_SIMD_MODULE::test_compare": Outcome("passed")},
        },
    )


@pytest.mark.parametrize("file", [SIMD, MODULE])
@pytest.mark.parametrize("status", [None, "skipped", "xfailed", "failed"])
def test_current_results_require_every_live_simd_pass(file, status):
    port = suite(port=True)
    wheel = suite()
    name = next(iter(wheel.files[file]))
    if status is None:
        port.files[file].clear()
    else:
        port.files[file][name] = Outcome(status)
        assert is_worse(file, port.files[file], wheel.files[file], False)
    assert references(port, wheel, suite())


def test_identical_disabled_target_case_is_required():
    port = suite(port=True, wide=False)
    wheel = suite(wide=False)
    assert not references(port, wheel, suite())
    port.files[SIMD][INACTIVE] = Outcome("skipped", 0, "other reason")
    assert references(port, wheel, suite())
    port.files[SIMD].clear()
    assert references(port, wheel, suite())
    wheel.files[SIMD].clear()
    assert references(port, wheel, suite())


def test_enabled_target_cannot_be_hidden():
    port = suite(port=True)
    port.about["simd targets"]["X86_V4"] = None
    with pytest.raises(ValueError, match="SIMD targets"):
        references(port, suite(), suite())
