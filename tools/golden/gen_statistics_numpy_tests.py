"""The calls in NumPy's own tests of statistics, nan-functions, histograms and pad (crates/lib/tests/statistics).

Runs these tests with functions that record their arguments. Tests with random examples of
`hypothesis` are left out, as are arguments that a file cannot hold, such as subclasses."""

import functools
import sys

from golden import Unencodable

import numpy as np
import pytest
from stat_calls import FUNCTIONS, ORIGINALS, Recorder, normalized

CLASSES = {
    "test_function_base": ["TestAverage", "TestCorrCoef", "TestCov", "TestPercentile", "TestQuantile", "TestMedian"],
    "test_nanfunctions": [],
    "test_histograms": [],
    "test_arraypad": [],
}
call = Recorder("statistics_numpy_tests", split=True)
skipped = {}
# How often each function was recorded with many elements.
large_calls = {}
is_inside = False


def recording(name):
    original = ORIGINALS[name]

    @functools.wraps(original)
    def fn(*args, **kwargs):
        global is_inside
        if not is_inside:
            is_inside = True
            try:
                given, named = normalize(name, args, kwargs)
                call(name, *given, **named)
            except Unencodable as e:
                skipped[str(e)[:70]] = skipped.get(str(e)[:70], 0) + 1
            finally:
                is_inside = False
        is_inside, before = True, is_inside
        try:
            return original(*args, **kwargs)
        finally:
            is_inside = before

    return fn


def normalize(name, args, kwargs):
    """Arguments that the call may change without an effect on the test."""
    try:
        args, kwargs = normalized(name, args, kwargs)
    except TypeError as e:
        raise Unencodable(str(e)) from None
    if callable(kwargs.get("mode")):
        raise Unencodable("a callback")

    if kwargs.get("mode") == "empty":
        raise Unencodable("undefined values")
    if name == "pad" and (args[1] is None or not isinstance(kwargs.get("mode", ""), str)):
        raise Unencodable("no width or mode")
    if "stat_length" in kwargs and kwargs["stat_length"] is None:
        raise Unencodable("a default that some modes do not take")
    if name in ("nanvar", "nanstd") and np.dtype(kwargs.get("dtype")).char in "gG":
        raise Unencodable("rounding of longdouble")
    if isinstance(kwargs.get("range"), np.ndarray):
        kwargs["range"] = tuple(kwargs["range"])
    if type(args[0]) is list and any(isinstance(v, (np.generic, np.ndarray)) for v in args[0]):
        args[0] = np.array(args[0])
    size = sum(v.size for v in [*args, *kwargs.values()] if isinstance(v, np.ndarray))
    if size > 3000 or size > 200 and large_calls.setdefault(name, 0) >= 4:
        raise Unencodable("a large array")
    large_calls[name] = large_calls.get(name, 0) + (size > 200)

    def copy(v):
        return v.copy(order="K") if type(v) is np.ndarray else v

    return [copy(v) for v in args], {k: copy(v) for k, v in kwargs.items() if v is not np._NoValue}


class Seeded:
    """Seeds the global generator before each test."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        np.random.seed(len(item.name))


for name in FUNCTIONS:
    setattr(np, name, recording(name))
root = np.__path__[0] + "/lib/tests/"
tests = []
for file, classes in CLASSES.items():
    tests += [f"{root}{file}.py::{c}" for c in classes] or [f"{root}{file}.py"]
status = pytest.main(["-q", "-p", "no:cacheprovider", "-k", "not hypo and not Lerp", *tests], plugins=[Seeded()])
print(skipped)
if status not in (0, 1):
    sys.exit(f"pytest failed: {status}")
call.save()
