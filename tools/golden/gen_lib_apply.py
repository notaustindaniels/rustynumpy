"""Golden cases for apply_along_axis, apply_over_axes and vectorize.

Functions are recorded by name; crates/lib/tests/lib_base/apply.rs has the same ones.
"""

import golden
from golden import *  # must come before numpy
import numpy as np
import gen_lib_functions
from gen_lib_functions import NUMBERS, OTHERS, SWAPPED, values
from random_views import random_view

nan, inf = np.nan, np.inf


class Cases(gen_lib_functions.Cases):
    def call(self, name, fn, *args, **kwargs):
        return super().call(name, *args, fn=fn, **kwargs)


g = Cases("lib", "apply", duplicates="skip")
rng = g.rng

# --- apply_along_axis and apply_over_axes -------------------------------------------------


def growing():
    count = iter(range(1, 100))
    return lambda x: np.arange(next(count))


def fails(x):
    raise ValueError("no")


ALONG = {
    "sum": lambda x: x.sum(),
    "same": lambda x: x,
    "sort": np.sort,
    "ends": lambda x: x[[0, -1]],
    "outer": lambda x: x[:, None] * x,
    "one": lambda x: 1,
    "half": lambda x: 0.5,
    "list": lambda x: [1, 2, 3],
    "empty": lambda x: x[:0],
    "fortran": lambda x: np.asfortranarray(x[:, None] * x),
    "fails": fails,
}


def along(name, axis, a):
    return np.apply_along_axis(growing() if name == "growing" else ALONG[name], axis, a)


def over(name, a, axes):
    functions = {
        "sum": np.sum,
        "keep": lambda x, axis: np.sum(x, axis, keepdims=True),
        "max": np.max,
        "all": lambda x, axis: np.sum(x),
        "more": lambda x, axis: x[None],
    }
    return np.apply_over_axes(functions[name], a, axes)


cube = values("i4", (2, 3, 4))
for name in (*ALONG, "growing"):
    for axis in (0, 1, 2, -1, -3, 3, -4):
        g.call("apply_along_axis", along, name, axis, cube)
    g.call("apply_along_axis", along, name, 0, [1.5, 0.5])
    g.call("apply_along_axis", along, name, 0, 5)
    for shape in ((0, 2), (2, 0), (0,), (1, 1)):
        for axis in (0, 1):
            g.call("apply_along_axis", along, name, axis, np.zeros(shape))
for dtype in NUMBERS + SWAPPED + OTHERS:
    for a in layouts(values(dtype, (2, 3))):
        for name in ("same", "ends"):
            for axis in (0, 1):
                g.call("apply_along_axis", along, name, axis, a)
    if dtype in NUMBERS:
        g.call("apply_along_axis", along, "sum", 1, values(dtype, (2, 3)))
for name in ("sum", "keep", "max", "all", "more"):
    for axes in (0, 1, 2, -1, -2, (0, 2), (2, 0), [0, 1], (0, 1, 2), (-1, -2), (), (0, 0), 3, -4, None, (1, 5)):
        g.call("apply_over_axes", over, name, cube, axes)
    for a in layouts(cube):
        g.call("apply_over_axes", over, name, a, (0, 2))
    g.call("apply_over_axes", over, name, np.zeros((0, 3)), 1)
    g.call("apply_over_axes", over, name, np.array(3), 0)

# --- vectorize ----------------------------------------------------------------------------

FUNCTIONS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "div": lambda a, b: a / b,
    "same": lambda a: a,
    "double": lambda a: a * 2,
    "half": lambda a: a / 2,
    "addsub": lambda a, b: (a + b, a - b),
    "pair": lambda a: (a, 2.5),
    "one": lambda *a: 1,
    "text": lambda a: str(a),
    "greater": lambda a, b: a > b,
    "list": lambda a: [1, 2],
    "vector": lambda a: np.array([1.0, 2.0]),
    "scalar": lambda a: np.float32(a),
    "nan": lambda a: nan,
    "big": lambda a: 2**70,
    "nothing": lambda: 7,
    "single": lambda a: (a,),
    "fails": fails,
}
# For signatures.
FUNCTIONS |= {
    "sum": lambda a: a.sum(),
    "sum0": lambda a: a.sum(axis=0),
    "inner": lambda a, b: (a * b).sum(),
    "reverse": lambda a: a[::-1],
    "outer": lambda a, b: a[:, None] * b,
    "minmax": lambda a: (a.min(), a.max()),
    "arange": lambda a: np.arange(3),
}


def vectorize(name, args, **options):
    return np.vectorize(FUNCTIONS[name], **options)(*args)


def calls(name, args, **options):
    """Results do not depend on the cache, the number of calls does."""
    count = 0

    def counted(*a):
        nonlocal count
        count += 1
        return FUNCTIONS[name](*a)

    out = np.vectorize(counted, **options)(*args)
    return out, count


def trace(args, **options):
    """The order of the calls."""
    seen = []

    def keep(*a):
        seen.append([int(x) for x in a])
        return 1

    np.vectorize(keep, **options)(*args)
    return np.array(seen)


def v(name, *args, **options):
    g.call("vectorize", vectorize, name, args, **options)


UNARY = ("same", "double", "half", "pair", "one", "text", "scalar", "nan")
for dtype in NUMBERS + SWAPPED + OTHERS:
    if dtype.names:
        continue  # The port gives the function arrays without axes instead of tuples.
    x = values(dtype, (2, 3))
    for name in UNARY:
        if name == "text" and dtype.kind not in "biuSU" or name == "scalar" and dtype.kind not in "biuf":
            continue
        if name in ("double", "half") and dtype.kind not in "iufc":
            continue
        if name == "half" and dtype.char in "gG":
            continue  # a double where long doubles are doubles
        v(name, x)
    for a in layouts(x):
        v("same", a)
    v("same", values(dtype, ()))
    v("same", values(dtype, 0))
    for code in "?bBhHiIlLqQefdgFDGSUO":
        v("same", x, otypes=code)
        v("same", values(dtype, 0), otypes=code)
for a in "?bBiLefdD":
    for b in "?bBiLefdD":
        for name in ("add", "sub", "greater"):
            if a == b == "?" and name == "sub" or "D" in (a, b) and name == "greater":
                continue
            v(name, values(a, 4), values(b, 4, 3))
        if a != "?" and b != "?":
            v("div", values(a, 4), values(b, 4, 3))
x = np.arange(6).reshape(2, 3)
for args in ((x, 1), (1, x), (x, 1.5), (x, [1, 2, 3]), (x, [[1], [2]]), ([1, 2], [1, 2, 3]), (x, np.arange(4).reshape(2, 2)), (3, 4), (2.5, 1j), ([], 1), (x, []), (x[:, :, None], x), (np.zeros((0, 3)), 1)):
    for options in ({}, {"cache": True}, {"otypes": "d"}, {"otypes": [int]}, {"otypes": ["f4"], "cache": True}):
        v("add", *args, **options)
        v("addsub", *args, **options)
        v("addsub", *args, **(options | ({"otypes": "dl"} if "otypes" in options else {})))
for value in (300, -1, 2.7, nan, inf, 1j, "12", "x", True, 2**70, b"7", 1e300):
    for code in "?bBlLefdDSUO":
        v("same", [value], otypes=code)
        v("same", np.array([value, value]) if type(value) is not int or value < 2**63 else [value], otypes=code)
for name in ("list", "vector", "big", "fails", "text", "scalar", "nan"):
    for options in ({}, {"otypes": "d"}, {"otypes": "l"}, {"otypes": "U"}, {"otypes": "O"}):
        v(name, [1, 2, 30], **options)
v("nothing")
v("nothing", otypes="d")
v("text", [1, 20, 300], otypes="S")
v("text", [1, 20, 300], otypes=["U2"])
v("text", [1, 20, 300], otypes=[str])
v("text", [], otypes=[str])
v("same", [1, 2], otypes="x")
v("same", [1, 2], otypes="dé")
v("same", [1, 2], otypes=["M8[s]"])
v("same", np.array([1, 2], "m8[s]"), otypes="m")
v("same", [1, 2], otypes=[np.dtype("i4,f8")])
v("same", [1, 2], otypes=[">f4"])
# With fewer results than otypes NumPy returns `None` for all elements, and the port an error.

for order in ("C", "F"):
    a = np.arange(6).reshape(2, 3, order=order)
    for args in ((a,), (a[::-1],), (a[:, ::-1],), (a, a.T.copy().T), (a.copy("F"), a.copy("C")), (a, [1, 2, 3]), ([[1], [2]], a), (a[None], a[:, None])):
        for options in ({}, {"cache": True}, {"otypes": "d"}):
            g.call("vectorize_trace", trace, args, **options)
            g.call("vectorize_calls", calls, "one", args, **options)
g.call("vectorize_trace", trace, (np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1),), otypes="d")
g.call("vectorize_trace", trace, (np.arange(4).astype(object)[::-1],), otypes="d")
for _ in range(80):
    args = (random_view(rng, "i4", 3), random_view(rng, "i4", 3)) if rng.integers(0, 2) else (random_view(rng, "i4", 4),)
    v("one", *args, otypes="d")
    if len(args) == 2:
        v("sub", *args, otypes="d")
        g.call("vectorize_trace", trace, args, otypes="d")

# Named and excluded arguments.


def keywords(name, args, kwargs, **options):
    functions = {
        "power": lambda a, b=2: a * a if b == 2 else a * b,
        "polyval": lambda p, x: p[0] * x + p[1],
        "combine": lambda a, b=1, c=10: a + b * c,
    }
    options = dict(options)
    if "excluded" in options:
        options["excluded"] = set(options["excluded"])
    return np.vectorize(functions[name], **options)(*args, **kwargs)


def k(name, args, kwargs, **options):
    g.call("vectorize_kwargs", keywords, name, args, kwargs, **options)


k("combine", ([1, 2, 3],), {})
k("combine", ([1, 2, 3],), {"b": [4, 5, 6]})
k("combine", ([1, 2, 3],), {"c": [4, 5, 6]})
k("combine", ([1, 2, 3],), {"c": [[4], [5]], "b": 0.5})
k("combine", ([1, 2, 3],), {"c": [[4], [5]], "b": 0.5}, otypes="f")
k("combine", ([1, 2, 3],), {"b": 7}, excluded=["b"])
k("combine", ([1, 2, 3], [4, 5, 6]), {"c": 7}, excluded=["c"])
k("combine", (), {"a": [1, 2], "b": 3})
k("combine", (), {"a": [1, 2], "b": [3, 4, 5]})
k("combine", (1,), {"b": 3}, excluded=[0, "b"])
k("combine", (5,), {}, excluded=[0], otypes="d")
k("power", ([1, 2, 3], 3), {})
k("power", ([1, 2, 3], 3), {}, excluded=[1])
k("power", ([1, 2, 3], 2), {}, excluded=[1], cache=True)
k("polyval", ([1, 2], [3, 4, 5]), {}, excluded=[0])
k("polyval", ([1.5, 2], [3, 4, 5]), {}, excluded=[0, "p"], otypes="f")
k("polyval", (), {"p": [1, 2], "x": [3, 4, 5]}, excluded=[0, "p"])
k("combine", ([1, 2, 3],), {"b": []})

# Signatures.
A = np.arange(24.0).reshape(2, 3, 4)
for signature in ("(n)->()", "(n),(n)->()", "( n , n1 ) -> ( n )", "()->(n)", "(x),(y)->(x,y),()", "", "(n)", "->", "()->", "->()", "(n)->()x", "n->n", "((n))->()", "(n,)->()", "(,)->()", "(a b)->()", "(n)()->()", "(n)->()->()", "(n),->()", "(ä_1)->()", "(a-b)->()", "(n)\n->()\t", "(n)->()\n", "(n\u00a0)->()", "(²)->()"):
    v("sum", [1, 2, 3], signature=signature)
for options in ({}, {"otypes": "f"}, {"otypes": [">i4"]}, {"cache": True}, {"otypes": "S"}):
    for x in (A, A[0], A[0, 0], A.T, 5.0, [], np.zeros((0, 3)), np.zeros((3, 0)), np.asfortranarray(A), A.astype("i2")):
        v("sum", x, signature="(n)->()", **options)
        v("sum0", x, signature="(m,n)->(n)", **options)
        v("reverse", x, signature="(n)->(n)", **options)
        v("minmax", x, signature="(n)->(),()", **options)
        v("arange", x, signature="()->(n)", **options)
        v("one", x, signature="()->()", **options)
    for x, y in ((A, A), (A, A[0, 0]), (A, A[:, :1]), (A, [1.0, 2]), (A, 3), (A, A[:1]), (A, np.zeros((3, 3, 4))), ([1, 2], [3, 4])):
        v("inner", x, y, signature="(n),(n)->()", **options)
        v("outer", x, y, signature="(a),(b)->(a,b)", **options)
v("sum", [1, 2], [3, 4], signature="(n)->()")
v("sum", signature="(n)->()")
v("sum", [1, 2], signature="(n)->(),()")
v("minmax", [1, 2], signature="(n)->()")
v("minmax", [1, 2], signature="(n)->(),()", otypes="d")
v("minmax", [1, 2], signature="(n)->(),()", otypes="dlf")
v("minmax", [[1, 2]], signature="(n)->(),()", otypes="lf")
v("reverse", [1, 2, 3], signature="(n)->(m)")
v("reverse", [1, 2, 3], signature="(n)->(n,n)")
v("reverse", np.zeros((0, 3)), signature="(n)->(m)", otypes="d")
v("reverse", np.zeros((0, 3)), signature="(n)->(n)", otypes="d")
v("sum", 5, signature="(n)->()")
v("sum", [5, 6], signature="(n,m)->()")
v("arange", [1, 2, 3, 4], signature="(n)->(n)")
v("outer", [1, 2], [3, 4, 5], signature="(it),(b)->(it,b)")
k("combine", ([1, 2, 3],), {"b": [4, 5, 6]}, signature="(n),(n)->(n)")
k("polyval", ([1, 2], [[3, 4], [5, 6]]), {}, signature="(n)->(n)", excluded=[0])


# Dates and times, which are objects of the module `datetime` here.
TIMES = (
    np.array(["2000-01-02T03:04:05.000006", "0001-01-01", "9999-12-31T23:59:59.999999"], "M8[us]"),
    np.array(["2000-01-02", "0001-01-01"], "M8[D]"),
    np.array(["2000", "12000"], "M8[Y]"),
    np.array(["2000-01-02T03", "12000-01-01T00"], "M8[h]"),
    np.array([5, 6], "M8[ns]"),
    np.array([0, 5, 86400, -1, 90061, -86400, 172800], "m8[s]"),
    np.array([1, 1500000, -1], "m8[us]"),
    np.array([5, 0], "m8[ns]"),
    np.array([5, 0], "m8[Y]"),
    np.array([10**10, 1], "m8[W]"),
)
for x in TIMES:
    v("same", x)
    for code in "?ldgFDSUMmV":
        v("same", x, otypes=code)
    v("same", x, otypes=[StringDType()])

# Sequences as single elements.
for code in "?bldefgFDSUMmV":
    v("list", [1, 2], otypes=code)
    v("vector", [1, 2], otypes=code)
    v("addsub", [1, 2], 3, otypes=code)
v("list", [1, 2], otypes=[StringDType()])
v("vector", [1, 2], otypes=[StringDType()])
v("addsub", [1, 2], 3, otypes=[StringDType()])
v("addsub", [1, 2], 3, otypes=[np.dtype("i4,f8")])

# Many more arguments than usual.
v("one", *[[1, 2]] * 20)
v("one", *[[1, 2]] * 63, otypes="d")
v("one", *[[1, 2]] * 64, otypes="d")

# One result in a tuple, which is taken out only to find its dtype.
for options in ({}, {"cache": True}, {"otypes": "d"}, {"otypes": "O"}, {"otypes": "?", "cache": True}):
    v("single", [1, 2], **options)
    v("single", [True], **options)
    v("single", ["a", "b"], **options)

# Text that is empty everywhere.
for x in ([""], ["", ""], [b""], ["", "ab"], [], np.array(""), np.zeros((2, 1), "S3")):
    for options in ({"otypes": "S"}, {"otypes": "U"}, {"otypes": ["S2"]}) + (({},) if np.size(x) else ()):
        v("same", x, **options)

# The first element of an array of objects determines the dtype.
for x in (["a", 1, 2.5], ["abc", None], [b"ab", b"c"], [True, 2], [2.5, 1], [1 + 2j, 1]):
    x = np.array(x, object)
    v("same", x)
    v("same", x[::-1])
    v("pair", x[:1])
    v("same", x, otypes="U")

# NumPy scalars are the elements of arrays of objects.
for x in (A[0], A[0].astype("f4"), A[0].astype("i2"), A[0].astype("F"), A[0] > 3):
    v("minmax", x, signature="(n)->(),()", otypes="Od")
    v("minmax", x[0], signature="(n)->(),()", otypes="Od")
    v("one", x[0], signature="(n)->()", otypes="O")
    v("sum", x, signature="(n)->()", otypes="O")
    v("one", x, signature="(n)->()", otypes="O")
    v("reverse", x, signature="(n)->(n)", otypes="O")

# Sequences are the elements of arrays of objects.
for name in ("vector", "arange", "list"):
    v(name, [[1, 2]], otypes="O")

# The layout of arrays of objects with axes of length 1.
for shape in ((1, 3, 3), (3, 1, 3), (3, 3, 1), (1, 3, 1, 2)):
    for _ in range(4):
        x = np.ones(rng.permutation(shape), "i4").transpose(rng.permutation(len(shape)))
        for a in (x, x[::-1], np.ones([2 * n for n in shape], "i4")[(slice(None, None, 2),) * len(shape)]):
            v("big", a)
            v("one", a, otypes="O")
            v("addsub", a, a, otypes="OO")
            v("add", a, 1, otypes="O")
            v("add", a, a.copy("F"), otypes="O")
            v("add", a, a[:1], otypes="O")
g.save()
