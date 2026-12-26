"""What NumPy's own tests compute with sets and functions: some files of numpy/lib/tests run
here with functions that record their calls. Needs pytest and hypothesis.

Calls with subclasses, functions or objects of test classes cannot be recorded; gen_lib_apply.py
and gen_lib_functions.py have cases like these."""

import collections
import inspect

import golden
import numpy as np
import pytest
from gen_lib_setops import hashes_swapped_complex

FILES = ["test_arraysetops", "test_function_base", "test_ufunclike", "test_type_check", "test_shape_base"]
# How many arguments the replay expects without a name.
PLAIN = {
    "unique": 1, "unique_all": 1, "unique_counts": 1, "unique_inverse": 1, "unique_values": 1,
    "isin": 2, "union1d": 2, "intersect1d": 2, "setdiff1d": 2, "setxor1d": 2, "ediff1d": 1,
    "diff": 2, "trapezoid": 1, "unwrap": 1, "angle": 1, "sinc": 1, "i0": 1,
    "bartlett": 1, "blackman": 1, "hamming": 1, "hanning": 1, "kaiser": 2, "select": 3,
    "iscomplex": 1, "isreal": 1, "nan_to_num": 1, "real_if_close": 1, "asarray_chkfinite": 1,
}  # fmt: skip
NAMES = [*PLAIN, "gradient", "fix", "isposinf", "isneginf"]
skipped = collections.Counter()

g = golden.Golden("lib", "lib_numpy_tests", duplicates="skip")


def fits(v):
    """Can the argument be recorded, and does it not need the digits of a long double?"""
    if isinstance(v, (list, tuple)):
        return all(map(fits, v))
    if isinstance(v, (np.ndarray, np.generic)):
        # `np.array` of records with objects that are arrays, and the like
        return type(v) is np.ndarray and v.dtype.char not in "gG" or isinstance(v, np.generic) and v.dtype.char not in "gG"
    return v is None or type(v) in (bool, int, float, complex, str, bytes) or isinstance(v, (type, np.dtype))


def record(name, original, args, kwargs):
    if name in PLAIN:
        try:
            given = inspect.signature(original).bind(*args, **kwargs).arguments
        except TypeError:
            return
        values = list(given.items())
        args = [v for _, v in values[: PLAIN[name]]]
        kwargs = dict(values[PLAIN[name] :])
    if not all(map(fits, args)) or not all(map(fits, kwargs.values())) or kwargs.get("copy") is False:
        skipped[name] += 1
        return
    kwargs = {k: v for k, v in kwargs.items() if k not in ("to_begin", "to_end") or v is not None}
    # Numbers of another type have no place in Rust's signature; `n=0` returns a list itself.
    n = args[1] if name == "diff" and len(args) > 1 else 1
    if type(n) is not int or n == 0 and type(args[0]) is list or type(kwargs.get("axis")) is float:
        skipped[name] += 1
        return
    na = getattr(getattr(args[0], "dtype", None), "na_object", "")
    if name == "unique" and na != "" and kwargs.get("sorted") is False and kwargs.get("equal_nan") is False:
        skipped[name] += 1  # The order depends on the address of the missing value.
        return
    if hashes_swapped_complex(name, args, kwargs) or name.startswith("is") and (len(args) > 1 and name != "isin" or "out" in kwargs):
        skipped[name] += 1
        return
    try:
        if sum(np.size(a) for a in args) < 3000:
            g.case(name, original, *args, **kwargs)
            return
    except (golden.Unencodable, TypeError, ValueError):
        pass  # or lists of different lengths, or `out`
    skipped[name] += 1


def recording(name, original):
    def call(*args, **kwargs):
        if g.recording:
            return original(*args, **kwargs)
        g.recording = True
        try:
            record(name, original, args, kwargs)
        finally:
            g.recording = False
        return original(*args, **kwargs)

    return call


g.recording = False
for name in NAMES:
    setattr(np, name, recording(name, getattr(np, name)))
np.random.seed(20)
status = pytest.main(["-q", "-p", "no:cacheprovider", "--pyargs", *(f"numpy.lib.tests.{f}" for f in FILES), "--tb=line", "--no-header"])
if status:
    raise SystemExit(f"NumPy's tests fail: {status}")
print("not recorded:", dict(skipped))
g.save()
