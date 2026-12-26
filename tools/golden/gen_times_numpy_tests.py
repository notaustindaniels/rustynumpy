"""Golden cases from NumPy's own tests of times: the calls that these tests make are recorded."""

import inspect
import itertools
import warnings

from golden import *  # must come before numpy
import numpy as np
import numpy._core.tests.test_datetime as tests
import pytest

g = Golden("core", "times_numpy_tests", duplicates="skip")
UFUNCS = ["isnat", "add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "remainder",
          "mod", "divmod", "less", "less_equal", "greater", "greater_equal", "equal", "not_equal",
          "maximum", "minimum", "fmax", "fmin", "abs", "absolute", "negative", "sign", "positive",
          "isfinite", "isinf", "isnan"]
FUNCTIONS = ["array", "arange", "busday_offset", "busday_count", "is_busday", "datetime_as_string"]


def as_arrays(name, args, given):
    """Dates as the business day functions convert them."""
    if "holidays" in given:
        given["holidays"] = np.asarray(given["holidays"], "M8[D]")
    dates = "M8[D]" if name == "is_busday" else "M8"
    kinds = [dates, None if name == "busday_offset" else dates]
    return [np.asarray(a, dtype) for a, dtype in zip(args, kinds)]


def is_for_core(name, args, result):
    """Python's dates and arrays of objects are a matter of the Python layer."""
    if name not in ("array", "arange"):
        return True
    kinds = "mM" if name == "arange" else "mMSUbifd"
    return "datetime." not in repr(args) and result.dtype.kind in kinds


def recorder(name):
    real = getattr(np, name)

    def call(*args, **kwargs):
        allowed = {"dtype", "roll", "weekmask", "holidays", "out", "unit", "timezone", "casting"}
        depends_on_time = any(word in repr(args).lower() for word in ["today", "now"])
        if set(kwargs) <= allowed and not depends_on_time:
            given = dict(kwargs)
            if "dtype" in given and name in ("array", "arange"):
                given["dtype"] = np.dtype(given["dtype"])
            mutates = ("out",) if "out" in given else ()
            if name.startswith(("busday", "is_busday")):
                args = as_arrays(name, args, given)
            op = getattr(real, "__name__", name)
            try:
                result = real(*args, **kwargs)
            except Exception:
                result = np.zeros(0, "m8[s]")  # an error is for core
            if not is_for_core(name, args, result):
                return result
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("always")
                    g.case(op, getattr(np, name), *args, mutates=mutates, **given)
            except (Unencodable, SystemExit, TypeError):
                pass  # other objects than core knows
        return real(*args, **kwargs)

    for method in ["reduce", "accumulate", "reduceat", "outer", "at"]:
        if hasattr(real, method):
            setattr(call, method, getattr(real, method))
    return call


class Module:
    """`numpy` for the tests, with functions that keep a record."""

    def __getattr__(self, name):
        if name in UFUNCS or name in FUNCTIONS:
            value = recorder(name)
        else:
            value = getattr(np, name)
        setattr(self, name, value)
        return value


def parameters(function):
    """What `pytest.mark.parametrize` passes."""
    sets = [{}]
    for mark in getattr(function, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        names, values = mark.args[:2]
        names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
        rows = []
        for value in values:
            if isinstance(value, type(pytest.param())):
                value = value.values if len(names) > 1 else value.values[0]
            rows.append(dict(zip(names, value if len(names) > 1 else [value])))
        sets = [a | b for a, b in itertools.product(sets, rows)]
    return sets


tests.np = Module()
failed = 0
for _, cls in inspect.getmembers(tests, inspect.isclass):
    if not cls.__name__.startswith("Test"):
        continue
    for name, function in inspect.getmembers(cls, inspect.isfunction):
        if not name.startswith("test") or "pickle" in name:
            continue
        for kwargs in parameters(function):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    function(cls(), **kwargs)
            except pytest.skip.Exception:
                pass
            except Exception as error:
                failed += 1
                print("not finished:", name, kwargs, repr(error)[:200])
g.save()
