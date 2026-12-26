"""Golden files for reductions of dtypes that other packages bring: objects, times and strings (crates/core/tests/reductions)."""

from golden import ALL_DTYPES, DATETIMES, STRINGS, STRUCTURED, TIMEDELTAS, VSTRINGS, Golden, sample, special

import numpy as np
from reductions import ARGS, CUMULATIVE, REDUCTIONS, recorder

ALL = REDUCTIONS + ARGS + CUMULATIVE

# --- objects -------------------------------------------------------------------------------

g = Golden("core", "reductions_objects", duplicates="skip")
call = recorder(g)


def objects(items):
    a = np.empty(len(items), object)
    a[:] = items
    return a


LISTS = [[1, 2, 3], [1.5, -2, 7], [2**70, 1, -3], [True, False, True], [1 + 2j, 3, 4.5], [0, 0], [3], [], [1.0, float("nan"), 2.0]]
for items in LISTS:
    a = objects(items)
    for name in ALL:
        call(name, a)
        if name not in CUMULATIVE:
            call(name, a, keepdims=True)
        call(name, np.stack([a, a[::-1]]), axis=0)
        call(name, np.stack([a, a[::-1]]), axis=1)
    for name in ["mean", "var", "std", "sum"]:
        call(name, a, dtype=np.dtype("d"))
        call(name, a, dtype=np.dtype("O"), axis=0)
        call(name, np.array([1.5, 2.5, 4.0]), dtype=np.dtype("O"))
        call(name, a, out=np.zeros(()))
        call(name, a, out=np.array(None, "O"))
    for name in ["any", "all"]:
        call(name, a, dtype=np.dtype("O"), method=True)
        call(name, a, dtype=np.dtype("O"), method=True, keepdims=True)
    for decimals in [0, 1, -1]:
        call("round", a, decimals=decimals)
    call("var", a, ddof=1)
    call("trace", np.stack([a, a]))
    call("cumulative_sum", a, include_initial=True)
    for equal_nan in [False, True]:
        call("isclose", a, a, equal_nan=equal_nan)
        call("array_equal", a, a.copy(), equal_nan=equal_nan)
        call("array_equal", a, a, equal_nan=equal_nan)
    call("array_equiv", a, a[:1])
call("array_equal", objects([None, 1]), objects([None, 1]))
call("array_equiv", objects([None, 1]), objects([None]))
call("argmax", objects([None, 1]))
call("argmax", objects([None, 10, None, 30]))
call("argmin", objects([None, 30, None, 10]))
call("var", objects([1j, 0]))
g.save()

# --- times -----------------------------------------------------------------------------------

g = Golden("core", "reductions_times", duplicates="skip")
call = recorder(g)
rng = g.rng
for dtype in DATETIMES + TIMEDELTAS:
    ordinary = sample(dtype, 6, rng)
    with_nat = ordinary.copy()
    with_nat[2] = "NaT"
    small = np.arange(1, 7).astype(dtype)
    for a in [ordinary, with_nat, small, special(dtype), small[:0], small[:1]]:
        for name in ALL:
            call(name, a)
            if name not in CUMULATIVE:
                call(name, a, keepdims=True)
        if a.size == 6:
            for name in ALL:
                call(name, a.reshape(2, 3), axis=0)
                call(name, a.reshape(2, 3), axis=1)
        for decimals in [0, 1, -1]:
            # The function tries again after the error, and gives warnings twice.
            call("round", a, decimals=decimals, method=True)
        call("mean", a, dtype=np.dtype("d"))
        call("mean", a, where=a == a)
        call("cumulative_sum", a, include_initial=True)
        call("array_equal", a, a)
        for equal_nan in [False, True]:
            call("array_equal", a, a.copy(), equal_nan=equal_nan)
            call("array_equal", a, a[::-1], equal_nan=equal_nan)
            call("isclose", a, a, equal_nan=equal_nan)
            call("isclose", a, a[::-1], atol=1, equal_nan=equal_nan)
            call("isclose", a, a[::-1], atol=np.timedelta64(1, "D"), equal_nan=equal_nan)
            call("isclose", a, a, atol=np.timedelta64("NaT", "D"), equal_nan=equal_nan)
            call("allclose", a, a, atol=np.timedelta64(1, "D"), equal_nan=equal_nan, rtol=0)
        call("array_equiv", a, a[:1])
    call("trace", small.reshape(2, 3))
    call("array_equal", small, np.arange(1, 7))
    call("array_equal", small, np.arange(1, 7), equal_nan=True)
    call("isclose", small, np.arange(1, 7), atol=1)
a = np.arange(1000, dtype="m8[s]")
call("mean", a)
call("mean", a.reshape(10, 100), axis=0)
a = np.array([[1, 2, 3, "NaT"]], dtype="m8[ns]")
call("isclose", a, a, atol=np.timedelta64(1, "ns"), equal_nan=True)
call("allclose", a, a, atol=np.timedelta64(1, "ns"), equal_nan=True)
for texts in [
    ["1923-04-14T12:43:12", "1994-06-21T14:43:15", "2001-10-15T04:10:32", "2041-12-03T14:05:03"],
    ["NaT", "NaT", "2010-01-03T05:14:12", "NaT", "2015-09-23T10:10:13", "1932-10-10T03:50:30"],
    ["2059-03-14T12:43:12", "1996-09-21T14:43:15", "NaT", "2022-12-25T16:02:16", "1963-10-04T03:14:12"],
]:
    for name in ["argmax", "argmin", "max", "min"]:
        call(name, np.array(texts, "M8[s]"))
        call(name, np.repeat(np.array(texts, "M8[s]"), 29))
b1 = np.array(["1", "2", "NaT"], "m8[D]")
for x, y in [(b1, b1), (b1, b1.copy()), (b1, b1[::-1].copy())]:
    for equal_nan in [False, True]:
        call("array_equal", x, y, equal_nan=equal_nan)
for name in ["any", "all"]:
    call(name, np.ones(3, "M8[ms]"))
for to in ["M8[s]", "m8[s]"]:
    for name in ["sum", "mean", "var", "cumsum", "cumulative_sum"]:
        call(name, np.array([1.5, 2, 4]), dtype=np.dtype(to))
    call("trace", np.array([[1.5, 2], [3, 4]]), dtype=np.dtype(to))
g.save()

# --- strings -----------------------------------------------------------------------------------

g = Golden("core", "reductions_strings", duplicates="skip")
call = recorder(g)
for dtype in STRINGS:
    a = special(dtype)
    small = a[:4].reshape(2, 2)
    for name in [*ALL, "round", "trace", "cumulative_sum"]:
        call(name, small, **({"axis": 0} if name == "cumulative_sum" else {}))
        if name in ARGS:
            call(name, a)
            call(name, small, axis=0)
            call(name, a[:0])
    for equal_nan in [False, True]:
        for b in [a, a.copy(), a[::-1], a[1:]]:
            call("array_equal", a, b, equal_nan=equal_nan)
        call("array_equal", a[:4], a[:4].copy(), equal_nan=equal_nan)
        call("array_equal", a[:0], a[:0].copy(), equal_nan=equal_nan)
    for b in [a.copy(), a[1:], a[:1]]:
        call("array_equiv", a, b)
        call("array_equiv", np.stack([a, a]), b)
    for other in ALL_DTYPES:
        if other.kind not in "OTmM":
            for x, y in [(np.zeros(2, dtype), np.zeros(2, other)), (np.zeros(2, other), np.zeros(2, dtype))]:
                call("array_equal", x, y)
                call("array_equal", x, y, equal_nan=True)
                call("array_equiv", x, y[:1])
    for name in ["any", "all"]:
        call(name, np.ones(3, "U10"))
call("array_equal", np.array("foo"), np.array(1))
call("array_equiv", np.array("foo"), np.array(1))
for a in [special(STRUCTURED[1]), np.zeros(2, STRUCTURED[1])]:
    for equal_nan in [False, True]:
        call("array_equal", a, a.copy(), equal_nan=equal_nan)
        call("array_equal", a, a[::-1], equal_nan=equal_nan)
        call("array_equal", a[:2], np.zeros(2, STRUCTURED[0]), equal_nan=equal_nan)
    call("array_equiv", a, a[:1])
for name in ["sum", "mean", "var", "cumsum", "cumulative_sum"]:
    call(name, np.array([1.5, 2, 4]), dtype=np.dtype("S3"))
call("trace", np.array([[1.5, 2], [3, 4]]), dtype=np.dtype("S3"))
g.save()

# --- variable-width strings --------------------------------------------------------------------

g = Golden("core", "reductions_vstrings", duplicates="skip")
call = recorder(g)
for dtype in VSTRINGS:
    a = special(dtype)
    for b in [a, a[[1, 2]], a[1:3], a[:0], np.array(["b", "a", "c", "c"], dtype), np.zeros(10, dtype)]:
        for name in ALL:
            call(name, b)
        for name in ["max", "argmax", "argmin", "any", "sum"]:
            call(name, b, axis=0)
        call("array_equal", b, b.copy())
        call("array_equal", b, b.copy(), equal_nan=True)
        call("array_equiv", b, b[:1])
g.save()

# --- texts of tolerances -----------------------------------------------------------------------

g = Golden("core", "reductions_tolerances", duplicates="skip")
call = recorder(g)
a = np.array([1.0, 2.0])
for dtype in "efdgFD":
    for bad in [np.nan, np.inf, -np.inf]:
        call("isclose", a, a, rtol=np.array(bad, dtype))
        call("isclose", a, a, atol=np.array([bad, 0.1], dtype))
        call("isclose", a, a, rtol=np.array(0.1, dtype), atol=np.array([[bad], [2]], dtype))
        call("allclose", a, a, atol=bad, rtol=np.array([1, 2], "i4"))
        call("allclose", a, a, atol=bad, rtol=np.array(3, "u1"))
call("isclose", a, a, atol=np.nan, rtol=np.array([True, False]))
call("isclose", np.ones(2000), 1.0, atol=np.full(2000, np.inf))
g.save()
