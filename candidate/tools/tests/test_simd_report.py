"""A missing target, a disabled target and a missing measurement differ."""

from numpy_tests import simd_table


def test_simd_widths():
    wheel = {"simd targets": {"baseline": 128, "X86_V3": 256, "X86_V4": None}}
    port = {"simd targets": {"baseline": 128, "X86_V3": None}}
    text = simd_table(wheel, port)
    assert "| `baseline` | 128 bits | 128 bits |" in text
    assert "| `X86_V3` | 256 bits | disabled |" in text
    assert "| `X86_V4` | disabled | absent |" in text


def test_older_reports():
    targets = {"simd targets": {"baseline": 128}}
    assert "| `baseline` | unrecorded | 128 bits |" in simd_table({}, targets)
    assert "| `baseline` | 128 bits | unrecorded |" in simd_table(targets, {})
    assert simd_table({}, {}) == ""
    assert simd_table({"simd targets": {}}, targets).endswith("| absent | 128 bits |\n\n")
