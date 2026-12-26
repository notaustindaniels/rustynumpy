"""Golden cases for the element operations of dtypes: order, truth, argmax and argmin.

Writes `dtype_ops` for numbers, times, strings and structured dtypes,
`dtype_ops_object` with the same operations on objects, and `dtype_ops_calls`, which
lists the calls NumPy makes to the methods of objects.
"""

import ctypes

from golden import *  # must come before numpy
import golden
import arrfuncs
import numpy as np
from numpy._core._multiarray_umath import _get_sfloat_dtype

NONE_STRING = StringDType(na_object=None)
TEXT_STRING = StringDType(na_object="m\u00e9")
STRUCTS = [
    np.dtype([("h", "f2"), ("b", "?")]),
    np.dtype([("h", ">f2"), ("m", ">M8[s]"), ("u", ">U2")]),
    np.dtype([("z", ">c8"), ("i", "u1"), ("n", [("d", ">f8"), ("s", "S2")])]),
    np.dtype([("a", "f8", (2,)), ("b", ">i2")]),
    # No gaps between the fields: copies leave garbage there, which must not be recorded.
    np.dtype({"names": ["b", "a", "c"], "formats": ["i2", "f4", "u1"], "offsets": [5, 1, 0]}),
    np.dtype([(("title", "t"), "m8[D]"), ("q", ">u8")]),
    np.dtype([]),
]


def structs(dtype, n, rng):
    """Elements that share most of their fields, so that later fields matter."""
    out = np.zeros(n, dtype)
    for name in dtype.names or ():
        target = out[name]
        base = dtype.fields[name][0].base
        if base.names is not None:
            target[...] = structs(base, n, rng)
        else:
            pool = special(base)
            target[...] = pool[rng.integers(0, len(pool), target.shape)]
            target[rng.random(target.shape) < 0.5] = pool[0]
    return out


def elements(rng):
    """One-dimensional arrays with all the values that are special for a dtype."""
    for dtype in ALL_NUMERIC + LONGLONGS + DATETIMES[1:2] + TIMEDELTAS[-1:] + STRINGS + VSTRINGS:
        yield special(dtype)
    # Bytes and code points are unsigned, and NULs count.
    yield np.array([b"", b"\0", b"a", b"a\0", b"a\0b", b"a\x7f", b"a\x80", b"\xff", b"\0\1"], "S3")
    yield np.array([0, 1, 0x7F, 0x80, 0x100, 0x10FFFF, 0x1F600, 0xE000] * 2, "u4").view("U2")
    yield np.zeros(3, "U0")
    yield np.zeros(3, "S0")
    yield np.zeros(2, "V0")
    yield np.array([b"\0\0\0", b"\0\0\1", b"\1\0\0", b"\xff\0\0", b"\x7f\xff\xff"], "V3")
    yield np.array(["b", "", None, "a", None, "b"], NONE_STRING)
    yield np.array(["m", "m\u00e9", None, "n", "", None, "m\u00e9\u00e9"], TEXT_STRING)
    # Bytes other than 0 and 1 are true.
    yield np.array([0, 1, 2, 255, 128, 0], "u1").view("?")
    yield np.array([2.5, -np.inf, np.nan, -0.0, 0.0, -np.nan, 1e300], "g")
    yield np.array([2, complex(np.nan, 1), complex(1, np.nan), -0.0, complex(0, -1)], "G")
    yield np.array([1, 1, 255, 0, 2, 0, 0, 2, 1, 1], "u1").view([("a", "?"), ("b", "?")])
    for dtype in STRUCTURED:
        yield special(dtype)
    for dtype in STRUCTS:
        yield structs(dtype, 24, rng)


def less_all(a):
    """`a[i] < a[j]` for all pairs, as binary search sees it."""
    return np.array(
        [[np.searchsorted(a[i : i + 1], a[j : j + 1], "left")[0] == 1 for j in range(len(a))]
         for i in range(len(a))]
    ).reshape(len(a), len(a))


def equal_all(a):
    return np.asarray(a[:, None] == a[None, :])


def common(g, a):
    """Cases for one array in every layout."""
    for x in layouts(a, skip=("F", "readonly")):
        if x.dtype.char != "e" and not (x.dtype.char == "?" and np.any(x.view("u1") > 1)):
            # NumPy sorts these without the functions of their dtypes, which give
            # another order: NaN first, and all true values equal. `less` has the
            # order that counts; the functions are used for fields only.
            g.case("compare", arrfuncs.compare_all, x)
        g.case("nonzero", arrfuncs.nonzero_all, x)
        g.case("count_nonzero", np.count_nonzero, x)
        g.case("where", lambda x: np.nonzero(x)[0], x)
        g.case("equal", equal_all, x)
        g.case("argsort", lambda x: np.argsort(x, kind="stable"), x)
        g.case("argmax", np.argmax, x)
        g.case("argmin", np.argmin, x)
    if len(a) <= 32:
        g.case("less", less_all, a)


# Around the lengths where the vector loops change their ways.
LENGTHS = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100]
LONG = [127, 128, 129, 255, 256, 257, 259, 511, 513, 1000, 2047, 4097, 5000]


def extrema(g, dtype, rng):
    """Ties, NaN and NaT in every part of short and long arrays."""
    kind = dtype.kind
    top = {"b": 1, "u": 200, "i": 100}.get(kind, 90)
    for n in LENGTHS:
        x = rng.integers(0, 2 if kind == "b" else 6, n).astype("i8").astype(dtype)
        g.case("argmax", np.argmax, x)
        g.case("argmin", np.argmin, x)
        g.case("count_nonzero", np.count_nonzero, x)
        if kind in "fcmM":
            x = x.copy()
            x[int(rng.integers(n)) :: 5] = "NaT" if kind in "mM" else np.nan
            g.case("argmax", np.argmax, x)
            g.case("argmin", np.argmin, x)
    for n in LONG:
        x = np.full(n, 1 if kind == "b" else 50, "i8").astype(dtype)
        for op, fn, v in (("argmax", np.argmax, top), ("argmin", np.argmin, 0)):
            y = np.zeros(n, dtype) if kind == "b" and op == "argmax" else x.copy()
            places = rng.integers(0, n, 3)
            y[places] = np.int64(v).astype(dtype)
            g.case(op, fn, y)
            y = y.copy()
            y[-1] = np.int64(v).astype(dtype)
            y[places] = y[(places[0] + 1) % n]
            g.case(op, fn, y)
            if kind in "fcmM":
                y = y.copy()
                y[places[1:]] = "NaT" if kind in "mM" else np.nan
                g.case(op, fn, y)
        x = np.zeros(n, dtype)
        x[rng.integers(0, n, n // 3)] = np.int64(1).astype(dtype)
        g.case("count_nonzero", np.count_nonzero, x)
        g.case("where", lambda x: np.nonzero(x)[0], x[: 2 * n // 3].copy())


def gaps(g):
    """Bytes between the fields count for nothing."""
    raw = np.array([[0, 1, 0, 9], [0, 2, 0, 8], [1, 3, 0, 7], [0, 0, 1, 6], [0, 0, 1, 5]], "u1")
    a = raw.view(np.dtype({"names": ["x", "y"], "formats": ["u1", "i1"], "offsets": [2, 0], "itemsize": 4}))
    a = a[:, 0]
    g.case("compare", arrfuncs.compare_all, a)
    g.case("nonzero", arrfuncs.nonzero_all, a)
    g.case("equal", equal_all, a)
    g.case("argsort", lambda x: np.argsort(x, kind="stable"), a)


def arrays_of_test_multiarray(g):
    """The inputs of TestArgmax.test_combinations and TestArgmin.test_combinations."""
    nan, inf = np.nan, np.inf
    data = [([0, 1, 2, 3, nan], "fd"), ([nan, 0, nan, 2, 3], "fd"), ([1, 2, 3, 4, -1, -2, -3], "bhilfd")]
    data += [([0, 1, 2, complex(nan, 0), 3], "FD"), ([0, 1, 2, complex(0, nan), 3], "FD")]
    data += [([complex(nan, 0), complex(nan, 2), complex(nan, 1)], "FD")]
    data += [([complex(nan, 0), complex(nan, 2), complex(nan, nan)], "FD")]
    data += [([0, 2j, 1j], "FD"), ([1, 2j, 1j], "FD"), ([1, 2j, 1 + 1j], "FD")]
    data += [([-inf, inf, -inf], "efd"), ([0.0, -0.0, 0.0], "efdFD"), ([-0.0, 0.0], "efdFD")]
    data += [([False, False, True], "?"), ([True, False, True, False], "?")]
    for values, chars in data:
        for char in chars:
            a = np.array(values, char)
            padded = np.concatenate((a, np.repeat(a[-1:], 513)))
            for x in (a, a.repeat(129), padded):
                g.case("argmax", np.argmax, x)
                g.case("argmin", np.argmin, x)
    for char in "bhil":
        info = np.iinfo(char)
        a = np.array([1, info.max, info.min], char)
        for x in (a, a.repeat(129)):
            g.case("argmax", np.argmax, x)
            g.case("argmin", np.argmin, x)


def errors(g):
    for fn in (np.argmax, np.argmin):
        g.case("empty", lambda name, fn=fn: fn(np.zeros(0)), fn.__name__)
    a = np.array([3.0, 1.0, 2.0]).view(_get_sfloat_dtype()(1.0))
    g.case("no_compare", lambda: np.partition(a, 1))
    g.case("no_search", lambda: np.searchsorted(a, a))
    g.case("no_compare_item", lambda i: np.lexsort((np.arange(3), a)), 1)
    for x in (0, 1, 2):
        g.case("truth_value", bool, np.zeros(x))
        g.case("truth_value", bool, np.ones((x, 1), "i4"))
    g.case("truth_value", bool, np.zeros((2, 0, 3)))
    for x in (True, 0, 7, -0.0, np.nan, 0j, 1j, "", " ", b"\0", np.datetime64("NaT"), np.timedelta64(0, "s")):
        g.case("truth_value", bool, np.array(x))
    g.case("truth_value", bool, np.array([(0, 0.0)], "i4,f8"))
    g.case("truth_value", bool, np.array([(0, 3.0)], "i4,>f8"))


g = Golden("core", "dtype_ops", duplicates="skip")
for a in elements(g.rng):
    common(g, a)
for dtype in STRINGS + VSTRINGS + [np.dtype("S1")]:
    for n in (1, 2, 20, 60):
        common(g, sample(dtype, n, g.rng))
for dtype in ALL_NUMERIC + DATETIMES[:1] + TIMEDELTAS[1:2]:
    extrema(g, dtype, g.rng)
arrays_of_test_multiarray(g)
gaps(g)
errors(g)
g.save()

g = Golden("core", "dtype_ops_object", duplicates="skip")
OBJECTS = [
    [3, 1, 2, 1, 3, 0],
    [0, 1, -3, 2**70, -(2**64), 1.5, -0.0, float("inf"), True, False],
    [1.0, float("nan"), 0.5, float("nan"), 2],
    ["b", "a", "", "ab", "\u00e9"],
    [b"b", b"", b"a"],
    [(1, 2), (1,), (), (1, 2)],
    [[1, "a"], [0], []],
    [1, None],
    [None, 1],
    [None, None],
    [1, 2, "a"],
    [1j, 0j],
    [],
    [None],
]


def ordered(a):
    """Can all elements be compared? If not, the algorithm decides which error is seen."""
    try:
        arrfuncs.compare_all(a)
    except TypeError:
        return False
    return True


for values in OBJECTS:
    a = np.empty(len(values), object)
    for i, v in enumerate(values):
        a[i] = v
    for x in layouts(a, only=("C", "strided", "reversed")):
        g.case("nonzero", arrfuncs.nonzero_all, x)
        g.case("count_nonzero", np.count_nonzero, x)
        g.case("compare", arrfuncs.compare_all, x)
        g.case("equal", equal_all, x)
        if ordered(a):
            g.case("argsort", lambda x: np.argsort(x, kind="stable"), x)
        if len(a):
            g.case("argmax", np.argmax, x)
            g.case("argmin", np.argmin, x)
PAIRS = np.dtype([("i", "i4"), ("o", "O")])
OBJECT_PAIRS = np.dtype([("i", "i4"), ("o", "O", (2,))])
a = np.array([(1, "b"), (1, "a"), (0, 5), (2, None), (0, 0)], PAIRS)
g.case("nonzero", arrfuncs.nonzero_all, a)
g.case("compare", arrfuncs.compare_all, a[:2].copy())
g.case("compare", arrfuncs.compare_all, a[1:4].copy())
g.case("compare", arrfuncs.compare_all, a)
g.case("equal", equal_all, a)
a = np.array([(0, (0, 0)), (0, (None, None)), (1, (1, 2))], OBJECT_PAIRS)
g.case("nonzero", arrfuncs.nonzero_all, a)
g.case("equal", equal_all, a)
g.save()


class Logged:
    """A number that writes down how it is used."""

    calls = []

    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        self.calls.append(["<", self.value, other.value])
        return self.value < other.value

    def __gt__(self, other):
        self.calls.append([">", self.value, other.value])
        return self.value > other.value

    def __eq__(self, other):
        self.calls.append(["==", self.value, other.value])
        return self.value == other.value

    def __bool__(self):
        self.calls.append(["bool", self.value])
        return self.value != 0


def calls():
    """What NumPy asks objects; `None` stands for memory without an object (NULL)."""
    functions = {
        "compare": lambda a: arrfuncs.compare(a, 0, 1),
        "equal": lambda a: bool((a[:1] == a[1:2])[0]),
        "nonzero": lambda a: arrfuncs.nonzero_all(a).tolist(),
        "argmax": lambda a: int(np.argmax(a)),
        "argmin": lambda a: int(np.argmin(a)),
    }
    pairs = [[1, 2], [2, 1], [1, 1], [None, 1], [1, None], [None, None]]
    runs = [[2, 1, 3, 3, 0], [0], [None, None, 2, None, 5, 1, 5], [None], [None] * 4, [None, 0]]
    inputs = {"compare": pairs, "equal": pairs[:3]}
    for op, function in functions.items():
        for values in inputs.get(op, pairs + runs):
            a = np.empty(len(values), object)
            for i, v in enumerate(values):
                if v is None:
                    a[i] = None
                    ctypes.memset(a.ctypes.data + 8 * i, 0, 8)
                else:
                    a[i] = Logged(v)
            Logged.calls.clear()
            result = function(a)
            yield {"op": op, "values": values, "calls": list(Logged.calls), "result": result}


golden.write_records("core", "dtype_ops_calls", calls())
