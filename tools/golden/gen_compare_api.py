"""Python integers in comparisons, the operators ==, <, ... on all dtypes, and np.clip.

Writes compare_api, and compare_late with the cases that need the loops for objects, strings,
dates and `positive`."""

import operator

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "compare_api", duplicates="skip")
late = Golden("core", "compare_late", duplicates="skip")
rng = g.rng
UFUNCS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
OPERATORS = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt,
    "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}

# --- Python integers (test_nep50_promotions.py) --------------------------------------------

for dt in "bBhHiIlLqQ":
    info = np.iinfo(dt)
    a = np.array([info.min, info.min + 1, 0, 10, info.max - 1, info.max], dt)
    numbers = [info.min - 1, info.min, info.min + 1, 0, 10, info.max - 1, info.max, info.max + 1]
    for name in UFUNCS:
        f = getattr(np, name)
        for w in numbers + [-1, 2**63 - 1, 2**63, 2**64, -(2**63) - 1, 2**200, -(2**200)]:
            g.case(name, f, a, w)
            g.case(name, f, w, a)
        g.case(name, f, a[3], 2**70)
        g.case(name, f, a[3], 10)
for w in [-1, 5, 256, 2**100]:
    a = rng.integers(0, 10, (4, 6)).astype(np.uint8)
    for x in layouts(a) if w in (5, 256) else [a[::2]]:
        g.case("less", np.less, x, w)
    b = a.astype(">u4")
    big = np.resize(b.ravel(), 20000)
    for name in ["equal", "greater_equal"]:
        f = getattr(np, name)
        g.case(name, f, b, w)
        g.case(name, f, big, w)
        for out in [np.zeros((4, 6), "f4"), np.ones((6, 4), bool).T, np.ones((4, 12), "i2")[:, ::2]]:
            g.case(name, f, b, w, mutates="out", out=out)
            if w in (5, 256):  # NumPy may crash if the number is out of range
                g.case(name, f, b, w, mutates="out", out=out.copy(), where=a > 4)
        g.case(name, f, b, w, casting="no")
        g.case(name, f, a, w, casting="no")
        g.case(name, f, a, w, casting="unsafe")
        g.case(name, f, a, w, order="F")
        g.case(name, f, a, w, dtype=np.dtype("?"))
        for t in "?bldO":
            if t != "O" and not (t == "b" and w > 100):
                sig = (np.dtype(t), np.dtype(t), np.dtype("?"))
                g.case(name, f, a, w, signature=sig)
                g.case(name, f, a, w, signature=sig, casting="unsafe")
        g.case(name, f, a, w, signature=(np.dtype("B"), None, None))
        g.case(name, f, a, w, signature=(None, np.dtype("i"), None))
        if w < 2**60:
            g.case(name, f, a > 3, w)
for name in UFUNCS:
    f = getattr(np, name)
    # Before any other call with objects: NumPy then knows a loop for this signature, too.
    late.case("object " + name, f, np.array([1, 2], "B"), 1, signature=(np.dtype("O"), None, None))
    for x, y in [(1, 2), (2**200, -(2**200)), (3, 3), (2**70, 2**70)]:
        late.case("object " + name, f, x, y)
        late.case("object " + name, f, x, y, dtype=np.dtype("O"))
    late.case("object " + name, f, np.array([1, 2.5, 3], "O"), 2)
    late.case("object " + name, f, np.array([True, False]), 2**70)

# --- operators ------------------------------------------------------------------------------


def compare(a, b, ops="== != <", late_for=None):
    """Both ways round. `late_for`: what the missing loops work on."""
    text = f"{a.dtype!s} {getattr(b, 'dtype', '')}".replace("datetime64", "M8")
    for op in ops.split():
        # The search for a loop looks at the casts of datetimes, too.
        needs = late_for or ("datetime" if "M8" in text and ("U" in text or op in "<>=") else None)
        file, name = (g, op) if needs is None else (late, f"{needs} {op}")
        file.case(name, OPERATORS[op], a, b)
        if isinstance(b, np.ndarray):
            file.case(name, OPERATORS[op], b, a)


# Numbers go to the ufunc.
a = rng.integers(-3, 3, (3, 4))
for dt in "?bLefdFg":
    for x in (a.astype(dt), a.astype(dt)[0, 0]):
        x = np.asarray(x)
        compare(x, a, "== != < <= > >=")
        for w in [1, 2**80, -0.5, 1j]:
            if not (dt == "?" and w == 2**80):
                compare(x, w, "== != < <= > >=")
compare(a, a[:, 0])
compare(a, np.zeros((2, 3, 1), "f"))
compare(a, np.zeros((0, 3, 4), "f"))

# Dtypes without a common loop are unequal.
times = np.zeros((3, 4), "M8[s]")
spans = np.arange(4).astype("m8[s]")
for x, y in [
    (a, np.zeros(4, "S3")), (a, np.zeros((3, 1), "U2")), (a.astype("f"), np.zeros((), "S1")),
    (a, times), (a.T, times.T), (a, times.T), (a[:, 0], times), (a[:2], times),
    (times, np.zeros((3, 4), "U1")), (a > 0, np.zeros((3, 4), "S2").T), (a.astype("D"), spans),
    (np.array(1), np.array("a")), (np.array(1.5), np.array(b"a")), (np.array(1), times[0, 0]),
    (np.asfortranarray(a), np.zeros((3, 4), "S2", order="F")), (a[::-1, ::2], times[:, ::2]),
    (np.zeros((5, 0)), np.zeros((5, 1), "U3")), (np.zeros((3, 1, 4)), np.zeros((2, 1), "S1")),
    (np.asfortranarray(a), np.zeros((), "S2")), (a[0, 0], np.str_("x")),
]:
    compare(np.asarray(x), np.asarray(y), "== != < >=")

# --- voids ----------------------------------------------------------------------------------

S = np.dtype([("a", "i4"), ("b", "f8")])
x = np.array([(1, 2.0), (3, np.nan), (5, 0.0), (-1, 1.5)], S)
y = np.array([(1, 2.0), (3, np.nan), (5, -0.0), (1, 1.5)], S)
everything = "== != < <= > >="
compare(x, y, everything)
compare(x, y[0:1])
compare(np.asarray(x[0]), y)
compare(np.asarray(x[0]), np.asarray(y[0]), everything)
compare(np.asarray(x[0]), y[1])
compare(x[:, None], y)
compare(x, y[:3], everything)
compare(np.zeros(3, "i,i"), np.array([], "i,i"))
for i, u in enumerate(layouts(np.resize(x, (3, 4)))):
    for j, v in enumerate(layouts(np.resize(y, (3, 4)))):
        if i == j or 0 in (i, j):
            compare(u, v, "== !=")

# Fields are paired by position; the names have to agree.
compare(x, y.astype([("a", ">i8"), ("b", ">f4")]))
compare(x, y.astype([("b", "i4"), ("a", "f8")]))
compare(x, y.astype([("x", "i4"), ("y", "f8")]))
compare(x, y.view([(("title", "a"), "i4"), ("b", "f8")]))
compare(y.view([(("title", "a"), "i4"), ("b", "f8")]), y.view([(("title", "a"), "i4"), ("b", "f8")]))
compare(x, y[["a"]])
compare(x[["b"]], y[["b"]])
compare(x[["a"]], np.zeros(4, [("a", "S3")]))
compare(x[["a"]], np.zeros(4, [("a", "M8[s]")]))
compare(np.zeros(3, "10>f8,5<f8"), np.zeros(3, "10<i8,5>i8"))
padded = np.dtype({"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [4, 16], "itemsize": 32})
compare(x, y.astype(padded))
nested = np.dtype([("s", S), ("n", "u1"), ("t", S, (2,))])
u, v = np.zeros((2, 3), nested), np.zeros((2, 3), nested)
u["s"]["a"], v["s"]["a"] = np.arange(6).reshape(2, 3), 3
u["t"]["b"][1, 2, 1] = 7
for i in (u, u.T, u[::-1, ::2], np.asfortranarray(u)):
    compare(i, v.T if i.shape == (3, 2) else v[:, : i.shape[1]])
u["s"], u["t"] = v["s"], v["t"]
compare(u, v)

# Subarrays (test_subarray_comparison)
for shape in [(1,), (2,), (3, 2), (2, 1, 2), (0,), (2, 0), 1]:
    t = np.dtype([("a", "f8", shape), ("b", "i1")])
    i = np.zeros((2, 1), t)
    j = np.zeros((1, 3), t)
    i["a"][1], i["b"][1] = 1, 1
    j["a"][0, 1] = 1
    if j["a"].size:
        j["a"][0, 1].flat[0] = 0
        j["a"][0, 2], j["b"][0, 2] = 1, 1
    for order in "CF":
        k = np.broadcast_to(i, (2, 3)).copy(order)
        compare(k, j)
        compare(k, k[:, ::-1])
    compare(i, j)
    compare(i[0, 0:1], j)
    compare(np.asarray(i[1, 0]), j)
    compare(np.asarray(i[1, 0]), np.asarray(j[0, 2]))
    compare(np.zeros((1, 0, 1), t), np.zeros((1, 0, 1), t))
    compare(k, np.zeros(3, [("a", "f8", (2,)), ("b", "i1")]))
compare(np.zeros(1, [("a", "f4", (1, 2))]), np.zeros(1, [("a", "f4", (2,))]))
compare(np.zeros(1, [("a", "f4", (2, 1))]), np.zeros(1, [("a", "f4", (2,))]))
t = np.dtype([("a", "i2", (4, 5))])
i = np.zeros((50, 40), t)
i["a"][rng.integers(0, 50, 99), rng.integers(0, 40, 99), rng.integers(0, 4, 99)] = 1
compare(i, np.zeros(40, t))

# No fields: always equal.
empty = np.dtype([])
for i, j in [((3,), (3,)), ((2, 1), (3,)), ((), ()), ((2,), (3,)), ((0,), (1,))]:
    compare(np.zeros(i, empty), np.zeros(j, empty), everything)
compare(np.zeros((2, 3), empty, order="F"), np.zeros((2, 3), empty, order="F"))

# Not structured
for n in (0, 1, 3, 8, 17):
    i = np.zeros((2, 3), f"V{n}")
    compare(i, i.copy(), everything)
    if n:
        j = np.frombuffer(bytes(rng.integers(0, 2, 6 * n, np.uint8) * (n <= 3)), f"V{n}")
        j = j.reshape(2, 3).copy()
        j[1, 1] = b"\1" * n
        j[0, 0] = bytes(n)
        compare(i, j)
        compare(i[0], j)
        compare(i[:, :1], np.asfortranarray(j))
        compare(np.asfortranarray(i), np.asfortranarray(j))
        compare(j[::-1], j[:, ::-1])
        compare(np.asarray(j[1, 1]), j)
        compare(np.asarray(j[1, 1]), np.asarray(j[1, 1]))
        compare(i, j[:, :2])
        compare(np.zeros(3, "V7"), np.zeros(3, f"V{n}"))
compare(np.zeros(3, "V4"), np.zeros(3, S))
compare(np.zeros(3, "V12"), np.zeros(3, S))
compare(np.zeros(3, "V4"), np.zeros(3, "i4"), everything)
compare(np.zeros(3, "V4"), np.zeros(3, "S4"))
compare(np.zeros(3, "V4"), np.zeros(4, "S4"))
compare(np.array(np.zeros((), "V4")), np.zeros((), "S4"))
for w in [0, 1.5, 2**70, 1j]:
    compare(x, w, everything)
    compare(np.zeros(3, "V4"), w, everything)
compare(np.zeros((), S), 0)

for i, j in [
    (np.array(["a", "b\0", "abc"]), np.array(["a", "b", "abd"])),
    (np.array([b"a", b"b\0", b"abc"]), np.array([[b"a"], [b"abc"]])),
    (np.array(["a", "b"]), np.array([b"a", b"b"])),
    (np.array(["a", "b"], ">U3"), np.array(["a", "c"], "U1")),
    (np.array("a"), np.array("a")), (np.array(["a", "b"]), np.array(["a", "b", "c"])),
    (np.array([("a", 1), ("b", 2)], "U2,i4"), np.array([("a", 1), ("c", 2)], "U3,i4")),
    (np.array([("a", 1), ("b", 2)], "U2,i4"), np.array([(b"a", 1), (b"c", 2)], "S3,i4")),
]:
    compare(i, j, everything, "string")
for i, j in [
    (np.array([1, 2, 3], "M8[s]"), np.array([1000, 2, 3000], "M8[ms]")),
    (np.array([1, "NaT", 3], "m8[s]"), np.array([1, "NaT", 4], "m8[s]")),
    (np.array([1, 2], "M8[s]"), np.array([1, 2], "m8[s]")),
    (np.array([1, 2], "m8[s]"), np.array([1, 2], "i8")),
    (np.array([1, 2], "M8[s]"), np.array([1, 2], "i8")),
    (np.array([(1, 1), (2, 2)], "M8[s],i4"), np.array([(1, 1), (3, 2)], "M8[s],i4")),
    (np.array([1, 2], "m8[Y]"), np.array([1, 2], "m8[D]")),
]:
    compare(i, j, everything, "datetime")
for name in ["logical_and", "logical_or", "logical_xor"]:
    f = getattr(np, name)
    late.case("datetime " + name, f, np.zeros(3), np.array([0, 1, "NaT"], "M8[s]"))
    late.case("datetime " + name, f, np.array([0, 1, "NaT"], "m8"), np.array([1, 0, 1], "m8"))
o = np.array([1, "a", None, 2.5], "O")
compare(o, np.array([1, "a", None, 3], "O"), "== !=", "object")
compare(o, 1, "== != <", "object")
compare(np.ones(3), np.array([None, 1, 2], "O"), "== !=", "object")
compare(np.array([(1, "a"), (2, "b")], "i4,O"), np.array([(1, "a"), (2, "c")], "i4,O"), "== !=", "object")

# --- clip -----------------------------------------------------------------------------------


def clip(*args, mutates=(), **kwargs):
    """The function; the method with `min` and `max` as positions if it takes these arguments."""
    old = {"a_min", "a_max"} & kwargs.keys()
    names = ["min", "max"]
    lo, hi = (kwargs.get(n, kwargs.get("a_" + n)) for n in names)
    lo, hi = [*args[1:], lo, hi][:2] if len(args) != 2 else (args[1], hi)
    a = np.asarray(args[0])
    if a.dtype.kind in "iu":
        lo = None if type(lo) is int and lo <= np.iinfo(a.dtype).min else lo
        hi = None if type(hi) is int and hi >= np.iinfo(a.dtype).max else hi
    bounds = [v for v in (lo, hi) if v is not None and type(v) is not int]
    prefix = "positive " if lo is None and hi is None else ""
    if any(np.asarray(v).dtype.kind == "O" for v in (a, *bounds)):
        prefix = "object "
    file = late if prefix else g
    file.case(prefix + "clip", np.clip, *args, mutates=mutates, **kwargs)
    # Rust cannot give the method an argument twice.
    if isinstance(args[0], np.ndarray) and not old and not {*names[: len(args) - 1]} & kwargs.keys():
        method = lambda a, *rest, **kw: a.clip(*rest, **kw)
        file.case(prefix + "a.clip", method, *args, mutates=mutates, **kwargs)


for dt in "?bBhHiIlLqQefdgFDG":
    clip(np.ones(10, dt), 1, 0)
    a = rng.integers(0, 8, (2, 5)).astype(dt)
    for lo, hi in [(2, 4), (4, 2), (None, 3), (3, None), (None, None)]:
        clip(a, lo, hi)
        clip(a, min=lo, max=hi)
    if dt in "bBhHiIlLqQ":
        info = np.iinfo(dt)
        a = np.array([info.min, 0, 1, info.max], dt)
        for lo in [info.min - 1, info.min, info.min + 1, -(2**100), 2**100, None]:
            for hi in [info.max + 1, info.max, info.max - 1, 2**100, -(2**100), None]:
                clip(a, lo, hi)
        clip(a, 0.5, 2)
        clip(a, info.min - 1, 2.5)
        clip(a, np.array(1, dt), 2**70)
        clip(a, np.int64(-5), np.int8(100))
for lo, hi in [
    (-0.5, 0.6), (np.nan, 1), (None, np.nan), (np.nan, np.nan), (np.array(np.nan), np.zeros(6)),
    (-np.inf, np.inf), (-0.0, 0.0), (1, 1j), (-0.5 + 1j, None), (np.float32(1), np.float64(2)),
    (np.zeros((2, 1)), np.arange(6)), (np.zeros((2, 1)), np.arange(5)), (True, 3), (None, True),
]:
    clip(np.array([-2.0, np.nan, 0.5, 3.0, 0.0, -0.0]), lo, hi)
    clip(np.array([-2.0, np.nan, 0.5, 3.0, 0.0, -0.0], ">f4"), lo, hi)
    clip(np.arange(6) - 2, lo, hi)
clip(np.zeros(10, int), np.array(np.nan), np.zeros(10, "i4"))
clip(rng.random((3, 4)), rng.random((2, 1, 1)), rng.random(4))
for x in layouts(rng.integers(-5, 5, (3, 4)) / 2):
    clip(x, -1, 1.5)
    clip(x, np.zeros((3, 4)), 1)

# out, casting, where, order, dtype
a = rng.integers(0, 10, (3, 4)).astype("i4")
for x, lo, hi in [(a, 2.0, 5.0), (a, 2, 5), (a, np.float64(0), np.float64(2)), (a, None, 3.5),
                  (a, 3.5, None), (a, np.int32(-1), np.int32(1)), (a.astype("f8"), -1.0, 2.0),
                  (a, -(2**40), 5), (a.astype("B"), -1, 300)]:
    for t in ["i4", "i8", "f4", ">f8", "u1", "?"]:
        for kwargs in [{}, {"casting": "unsafe"}, {"casting": "safe"}, {"where": a > 4}]:
            clip(x, lo, hi, mutates="out", out=np.zeros((3, 4), t), **kwargs)
    if type(lo) is not int or lo > -1:
        clip(x, lo, hi, dtype=np.dtype("f4"))
        clip(x, lo, hi, dtype=np.dtype("i2"))
        clip(x, lo, hi, dtype=np.dtype("i2"), casting="unsafe")
        for order in "CFAK":
            clip(x.T, lo, hi, order=order)
        clip(x, lo, hi, casting="no")
        clip(x, lo, hi, casting="equiv")
clip(np.arange(16).reshape(4, 4), 4, 10, mutates="out", out=np.zeros((4, 4), int).T)
clip(a, 1, 2, mutates="out", out=np.zeros((2, 3, 4), "i4"))
clip(a, 1, 2, mutates="out", out=np.zeros((4, 3), "i4"))
clip(a, np.zeros((2, 1, 1), "i4"), 2, mutates="out", out=np.zeros((3, 4), "i4"))
readonly = np.zeros((3, 4), "i4")
readonly.flags.writeable = False
clip(a, 1, 2, out=readonly)
for x in [np.arange(8.0), np.arange(16.0)[::2], np.array([3.0])]:
    x = x.copy() if x.size == 8 else x
    clip(x, 2, 5.0, mutates=(0, "out"), out=x)
    clip(x, np.arange(x.size) / 2, 5.0, mutates=(0, "out"), out=x)
base = np.arange(16).reshape(4, 4)
clip(base[:-1], 4, 10, mutates=(0, "out"), out=base[1:])

# Which arguments go together (test_clip_min_max_args)
a = np.arange(5)
for args in [(), (2,), (2, 3), (None,), (None, 3), (2, None), (None, None)]:
    for kwargs in [{}, {"min": 1}, {"max": 3}, {"min": 1, "max": 3}, {"min": None},
                   {"a_min": 2}, {"a_max": 2}, {"a_min": 2, "max": 3}, {"a_max": None, "min": 1},
                   {"a_min": 1, "a_max": 3}, {"a_min": 1, "a_max": 3, "max": 4}]:
        if not {*["a_min", "a_max"][: len(args)]} & kwargs.keys():
            clip(a, *args, **kwargs)
clip(5, 1, 3)
clip(2.5, 3, None)
clip([1, 5, 9], 2, 6)
clip(np.array(5), 1, 3)
clip(np.float32(5), 1, 3.5)
clip(np.zeros((0, 3)), 1, 2)
clip(a, np.zeros(3), 1)
clip(a, np.zeros(5, "S2"), np.ones(5, "S2"))
clip(np.zeros(3, S), 1, 2)
clip(np.zeros(3, "V3"), None, np.zeros(3, "V3"))

g.save()
late.save()
