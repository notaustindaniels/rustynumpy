"""Differences between NumPy and rustynumpy that are intended.

Each entry has a pattern for the code, one for the difference that it makes, and the
reason. docs/DEVIATIONS.md explains them. Make the patterns as narrow as possible: they
hide whatever they match.
"""

import re

KNOWN = [
    (
        r"longdouble|longcomplex|clongdouble|float128|complex256|'[<>=|]?[gG]'|c32|f16\b",
        r"",
        "long double is the same as double",
    ),
    (r"\.at\(", r"iterator write flag set is read-only", "NumPy writes to read-only arrays"),
    (r"", r"instead of SystemError", "NumPy returns a result and an exception"),
    (
        r"np\.power.*-|-.*np\.power",
        r"^value: .* is np\.(u?int\d+\(0\)|False_) instead of",
        "after an error, NumPy leaves uninitialised memory in the output",
    ),
]

_COMPILED = [(re.compile(code), re.compile(difference), why) for code, difference, why in KNOWN]


def reason(code, difference):
    """Returns why a difference is intended, or None."""
    for code_pattern, difference_pattern, why in _COMPILED:
        if code_pattern.search(code) and difference_pattern.search(difference):
            return why
    return None
