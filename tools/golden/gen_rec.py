"""numpy.rec: record arrays, records, and the functions that make them."""

import io
import itertools
import warnings

import golden  # noqa: F401  (before numpy)
import numpy as np
from numpy import rec
from record_values import Records, describe, plain, plain_dtype, steps

g = Records("lib", "rec", duplicates="skip")

AB = np.dtype([("a", "i4"), ("b", "f8")])
NESTED = np.dtype([("a", "i2"), ("n", [("x", ">f4"), ("y", "S2")]), ("s", "f8", (2,)), ("m", AB, (2,))])
TITLES = np.dtype({"names": ["a", "b"], "formats": ["i4", "U2"], "titles": ["A", None], "offsets": [3, 9]})
ALIGNED = np.dtype([("a", "i1"), ("b", "f8")], align=True)


def filled(shape, dtype):
    """Elements that differ, whatever the dtype."""
    a = np.zeros(shape, dtype)
    if a.dtype.names is not None:
        for i, n in enumerate(a.dtype.names):
            a[n] = filled(a[n].shape, a[n].dtype) if a[n].dtype.names else fill(a[n], i)
        return a
    return fill(a, 0)


def fill(a, start):
    count = np.arange(start, start + a.size).reshape(a.shape)
    a[...] = count.astype(a.dtype) if a.dtype.kind in "SU" else count * (1.5 if a.dtype.kind in "fc" else 1)
    return a


# --- format_parser and find_duplicate -----------------------------------------


def format_parser(formats, names=None, titles=None, aligned=False, byteorder=None):
    return rec.format_parser(formats, names, titles, aligned, byteorder).dtype


FORMATS = [
    "f8, i4, S5", "f8, i4, a5".replace("a5", "S5"), "i1,f8", "f8", "(2,3)f4, u1", "2f4", "", "xx", "i4,,f8", "i4,",
    ["i1", "f8"], ["i1", AB, "(2,)i4"], [], ["f8"], ["i1,i8", "f4"], ["zz"], AB, NESTED, TITLES, np.dtype("f8"),
    np.dtype(("i4", (2,))), ALIGNED, ">i2, <f4, |S3", None, [np.dtype("f8"), np.dtype(">i2")],
]  # fmt: skip
for f in FORMATS:
    g.case("format_parser", format_parser, f)
    for kw in (
        {"names": "x"}, {"names": " x , y,z,w,v"}, {"names": ["q", " r "]}, {"names": "a,,b"}, {"names": "a,a,b,b"},
        {"names": "f1"}, {"names": ""}, {"names": []}, {"titles": ["T1", " T2 "]}, {"titles": []}, {"titles": ["a"] * 9},
        {"titles": ["f0"]}, {"titles": ["f1"]}, {"names": "a,b", "titles": ["A", "B", "C", "D", "E"]}, {"titles": [""]},
        {"aligned": True}, {"aligned": True, "names": "p,q"},
        *({"byteorder": b} for b in ("b", "l", "n", "B", "L", "N", "S", "s", ">", "<", "=", "|", "I", "i", "big", "x", "")),
    ):  # fmt: skip
        g.case("format_parser", format_parser, f, **kw)
g.case("format_parser", format_parser, "i4,i4", names="\u3000a\t,\x1fb\x00")
for items in ([1, 2, 3, 4, 2, 1], ["a", "b"], [], ["b", "a", "c", "a", "b", "a"]):
    g.case("find_duplicate", rec.find_duplicate, items)

# --- recarray -----------------------------------------------------------------


def recarray(shape, **kwargs):
    """New memory is not initialised."""
    x = rec.recarray(shape, **kwargs)
    if "buf" not in kwargs and x.size:
        plain(x)[...] = np.zeros((), plain_dtype(x.dtype))
    return describe(x) | {"strides": x.strides}


def before_buffer(f, *args, offset, **kw):
    """Does this read memory before the buffer, which NumPy does not notice?"""
    with warnings.catch_warnings(action="ignore"):
        try:
            return offset < 0 and f(*args, offset=offset, **kw).size > 0
        except (TypeError, ValueError):
            return False


DATA = bytes(range(1, 200))
for shape in ((), 0, 3, (2,), (0,), (2, 3), (2, 0), -1, (-1,), (2, -1)):
    for kw in ({"dtype": AB}, {"formats": "i2,S3", "names": "u,v"}, {"dtype": np.dtype("i4")}, {"dtype": NESTED}):
        for order in ("C", "F"):
            g.case("recarray", recarray, shape, order=order, **kw)
        for offset in (0, 5, -1, -7, 1000, 150, 188, 199):
            if before_buffer(rec.recarray, shape, buf=DATA, offset=offset, **kw):
                continue
            g.case("recarray", recarray, shape, buf=DATA, offset=offset, **kw)
g.case("recarray", recarray, 3)
g.case("recarray", recarray, 3, names="a")
g.case("recarray", recarray, 3, dtype=np.dtype(("i2", (2,))))
g.case("recarray", recarray, 3, dtype=np.dtype(("i2", (2,))), buf=DATA)
g.case("recarray", recarray, 3, formats=["i4", "f8"], names=["p", "q"], titles=["P", "Q"], aligned=True, byteorder=">")
for strides, offset in itertools.product(((12,), (24,), (-12,), (8,), (0,), (5, 5), (), (100,)), (0, 12, 40, 190)):
    g.case("recarray", recarray, (3,), dtype=AB, buf=DATA, strides=strides, offset=offset)
g.case("recarray", recarray, (2, 3), dtype=AB, buf=DATA, order="F")
g.case("recarray", recarray, (2, 3), dtype=AB, buf=DATA, order="F", offset=100)
g.case("recarray", recarray, (3,), dtype=AB, strides=(12,))
g.case("recarray", recarray, (3,), dtype=AB, strides=(24,))
g.case("recarray", recarray, (2, 3), dtype=AB, strides=(12, 24), offset=99)
g.case("recarray", recarray, 2, dtype=AB, buf=b"")
g.case("recarray", recarray, 0, dtype=AB, buf=b"")
g.case("recarray", recarray, (2,), dtype=np.dtype([]), buf=b"")
g.case("recarray", recarray, 2**62, dtype=AB)

# --- operations on record arrays ----------------------------------------------


def session(a, todo):
    g.case("steps", steps, a, todo, mutates=(0,))


ARRAYS = [filled(3, AB), filled((2, 2), NESTED), filled(2, TITLES), filled((), AB), filled((0, 2), AB)]
ARRAYS += [filled(3, "i4"), filled(0, AB), np.array([b"ab", b"cd"], "V2"), filled(2, ALIGNED), filled(4, "S3")]
INT_FIELDS = np.dtype(("i4", {"lo": ("u2", 0), "hi": ("i2", 2)}))
LONG = filled(1200, AB)
for a in [*ARRAYS, LONG]:
    session(a, [])
    session(a, [("copy",)])
for a in ARRAYS:
    names = a.dtype.names or ()
    for n in (*names, "A", "zz", "shapes"):
        session(a, [("attr", n)])
        session(a, [("field", n)])
        session(a, [("get", n)])
        for v in (7, [1, 2], (1, 2.5), "12", np.float32(3), np.arange(2)):
            session(a.copy(), [("set_field", n, v)])
        # Python objects get a new attribute for other names.
        if n in (a.dtype.fields or ()):
            session(a.copy(), [("set_attr", n, 5)])
        if n in names or n == "A":
            session(a.copy(), [("set", n, 5)])
    for i in (0, 1, -1, 5, -9):
        session(a, [("field", i)])
        session(a.copy(), [("set_field", i, 3)])
        session(a, [("get", i)])
    for i in ((), ..., (0, ...), slice(1, None), [0, 1], (0, 1), None, np.array([True, False, True]), np.int8(1)):
        session(a, [("get", i)])
        session(a, [("get", np.array(1) if type(i) is tuple and not i else i)])
    session(a, [("get", ["a", "b"])])
    session(a, [("view", AB)])
    session(a, [("view", np.dtype("i4"))])
    session(a, [("view", np.dtype("V4,V8"))])
    session(a, [("reshape", (-1, 1))])
    session(a, [("reshape", 2)])
    session(a.copy(), [("set", 0, (9, 8.5))])
    session(a.copy(), [("set", slice(None), 4)])
R = ARRAYS[1]
RECORD = [("get", (1, 0))]
for todo in (
    [("attr", "n")], [("attr", "n"), ("attr", "x")], [("attr", "s")], [("attr", "m")], [("attr", "a")], [("attr", "zz")],
    [("get", "n")], [("get", "n"), ("get", "y")], [("get", "s")], [("get", "m")], [("get", "m"), ("get", 0)], [("get", 0)],
    [("get", -1)], [("get", 3)], [("get", 4)], [("get", -5)], [("get", 2**33 + 7)], [("get", ["a", "s"])], [("get", ["a", "zz"])],
    [("get", ...)], [("get", ())], [("get", None)], [("get", slice(None))], [("get", "zz")], [("pprint",)],
    [("attr", "n"), ("pprint",)], [("set_attr", "a", 5)], [("set_attr", "s", 5)], [("set_attr", "s", [5, 6])],
    [("set_attr", "s", [5, 6, 7])], [("set_attr", "n", (5, b"6"))], [("set_attr", "m", [(5, 6), (7, 8)])],
    [("set_attr", "m", (5, 6))], [("set_attr", "zz", 1)], [("set", "a", 5)], [("set", 0, 6)], [("set", -2, [4, 5])],
    [("set", 9, 1)], [("set", "zz", 1)], [("set", ..., 1)], [("set", ["a"], 1)], [("attr", "n"), ("set_attr", "y", b"zz")],
    [("get", "n"), ("set", "x", 77)],
):  # fmt: skip
    session(R.copy(), RECORD + todo)
session(ARRAYS[2], [("get", 1), ("attr", "A")])
session(ARRAYS[2], [("get", 1), ("get", "A")])
session(ARRAYS[2], [("get", 1), ("pprint",)])
session(ARRAYS[0], [("get", 0), ("set_attr", "b", "text")])
session(filled(2, np.dtype([])), [("get", 0), ("pprint",)])
session(filled(2, np.dtype([])), [])
session(filled(2, np.dtype([("e", []), ("x", "i4")])), [("attr", "e")])
WIDE = filled(2, np.dtype([(n, "f8") for n in ("one", "zwei", "trois", "\u00e4\u00f6\u00fc\u00df\u00e4\u00f6")]))
session(WIDE, [("get", 0), ("pprint",)])
session(WIDE, [])
for d in "?bBhHiIlLqQefdFD":
    a = filled(3, np.dtype([("x", d), ("y", d, (2,))]))
    session(a, [])
    session(a, [("get", 1), ("pprint",)])
READONLY = filled(2, AB)
READONLY.flags.writeable = False
session(READONLY, [("set_attr", "a", 1)])
session(READONLY, [("set_field", "a", 1)])
session(READONLY, [("get", 0), ("set_attr", "a", 1)])


def legacy(a, version):
    with np.printoptions(legacy=version):
        x = a.view(np.recarray)
        out = [repr(x), str(x)]
        if a.ndim == 1 and a.dtype.names:
            out += [repr(x[1]), str(x[1]), x[1].pprint()]
        return out


for a in (*ARRAYS[:6], WIDE):
    for version in ("1.13", "1.21", "1.25", "2.1", False):
        g.case("legacy", legacy, a, version)

# --- fromarrays ---------------------------------------------------------------


def made(f):
    def run(*args, **kwargs):
        return describe(f(*args, **kwargs))

    return run


fromarrays = made(rec.fromarrays)
X1, X2 = np.array([1, 2, 3, 4]), np.array(["a", "dd", "xyz", "12"])
X3 = np.array([1.1, 2, 3, 4], "f4")
SHAPES = (None, 0, 4, (4,), (2, 2), -1, (), (4, 1), (4, 2), 3)
g.case("fromarrays", fromarrays, [X1, X2, X3])
g.case("fromarrays", fromarrays, [X1, X2, X3], names="a,b,c")
g.case("fromarrays", fromarrays, [X1, X2, X3], names="a,b", titles=["A", "B"], aligned=True, byteorder=">")
g.case("fromarrays", fromarrays, [X1, X2, X3], formats="i4,S3,f8", names=["a", "b", "c"])
g.case("fromarrays", fromarrays, [X1, X2, X3], formats=["i4", "U1", "i1"], byteorder="s")
g.case("fromarrays", fromarrays, [X1, X2, X3], dtype=np.dtype([("q", "f2"), ("r", "S2"), ("s", ">i8")]), names="ignored")
g.case("fromarrays", fromarrays, [X1, X2, X3], names="a,a")
for shape in SHAPES:
    g.case("fromarrays", fromarrays, [X1, X3], shape=shape)
    g.case("fromarrays", fromarrays, [X1, X3], shape=shape, dtype=AB)
    g.case("fromarrays", fromarrays, [np.arange(8).reshape(4, 2), X3], shape=shape, dtype=np.dtype([("a", "i4", (2,)), ("b", "f8")]))
g.case("fromarrays", fromarrays, [X1, X3], dtype=np.dtype("i4"))
g.case("fromarrays", fromarrays, [X1, X3], formats="i4")
g.case("fromarrays", fromarrays, [X1, X3], formats="i4,i4,i4")
g.case("fromarrays", fromarrays, [X1, X1[:3]])
g.case("fromarrays", fromarrays, [X1, X2], dtype=AB)
g.case("fromarrays", fromarrays, [])
g.case("fromarrays", fromarrays, [], shape=3)
g.case("fromarrays", fromarrays, [], shape=3, dtype=np.dtype([]))
g.case("fromarrays", fromarrays, [], shape=3, dtype=np.dtype("i4"))
g.case("fromarrays", fromarrays, [[1, 2], (3.5, 4)])
g.case("fromarrays", fromarrays, [1, 2.5, "c"])
g.case("fromarrays", fromarrays, [filled(3, AB), filled(3, NESTED), filled(3, TITLES)], names="p")
g.case("fromarrays", fromarrays, [np.arange(6).reshape(2, 3), np.ones((2, 3), bool)])
SUB = np.dtype([("a", "i4", (2, 2)), ("b", "f8", (3,))])
g.case("fromarrays", fromarrays, [np.arange(12).reshape(3, 2, 2), np.arange(9.0).reshape(3, 3)], dtype=SUB)
g.case("fromarrays", fromarrays, [np.arange(4).reshape(2, 2), np.arange(3.0)], dtype=SUB)
g.case("fromarrays", fromarrays, [np.arange(4), np.arange(3.0)], dtype=SUB)
g.case("fromarrays", fromarrays, [np.arange(4), np.arange(3.0)], dtype=SUB, shape=())
VARIABLE = np.array(["a", "b", "c", "d"], np.dtypes.StringDType())
g.case("fromarrays", fromarrays, [VARIABLE])
g.case("fromarrays", fromarrays, [np.zeros((10, 10)), np.ones((10, 10))], names="a,b")

# --- fromrecords --------------------------------------------------------------

fromrecords = made(rec.fromrecords)
RECORDS = [
    [(456, "dbe", 1.2), (2, "de", 1.3)], [(1, 2), (3,)], [(1, "a"), (3, b"x")], [], [()], (), [[]], 5, 2.5, "ab", [1, 2], (1, 2),
    (1, 2.5), np.arange(6, dtype="i2").reshape(3, 2), np.arange(6, dtype="u8").reshape(3, 2), np.arange(6, dtype="f4").reshape(1, 3, 2),
    np.array([[1, 2], [3, 2**63]], "u8"), [(np.int8(1), np.float32(2)), (3, 4)], [(np.array(1, "i2"), np.float32(2)), (3, 4)],
    [(np.array([1, 2], "i2"), 1), (3, 4)], [(np.array([1, 2], "i2"), np.array([4, 5], "i1"))] * 2, filled(2, AB), filled(3, NESTED),
    [filled((), AB)[()], (3, 4)], [filled((), AB)[()]] * 2, [[(1, 2), (3, 4)], [(5, 6), (7, 8)]], [(1, [2, 3]), (3, 4)],
    [(1, [2, 3]), (3, [4, 5])], [[1, [2, 3]], [3, [4, 5]]], [[1, 2], [3, 4]], [[1, 2, 3], [3, 4]], ((1, 2), (3, 4)), ([1, 2], [3, 4]),
    [(1, "a"), ("b", 2)], [(2**63, 1), (1, 2)], [(True, 1), (False, 2)], np.array(["ab", "c"], "U7"), np.array([["ab", "c"]]),
    np.array([[b"ab", b"c\0"]], "S9"), np.array([[1 + 2j, 3]], "c8"), np.zeros((0, 2)), np.zeros((2, 0)), np.array(5), np.float64(2),
    np.ones((2, 2), bool), [np.arange(2), np.arange(2.0)], [np.zeros((2, 2)), [1, 2]], [[1, 2], np.zeros((2, 2))],
    np.array([[b"abc", b"d\0f"]], "V3"), [(1, 2), 3], [1, (2, 3)], [("ab", "cd"), ["ef", "gh"]], ["ab", "cd"], [b"ab", b"cd"],
    [(1, 2.5, 3j), (2, 3, 4)], [([], 1), ([], 2)], [([], 1), ([1], 2)], np.arange(6)[::-1].reshape(2, 3),
]  # fmt: skip
WANTED = [
    {}, {"dtype": AB}, {"dtype": np.dtype("i4,2i4")}, {"dtype": np.dtype("i4")}, {"formats": "U2,S2", "names": "p,q"},
    {"formats": "f8,U3,i2", "names": "a,b,c", "titles": ["A"], "aligned": True, "byteorder": "b"}, {"names": "x,y,z"},
    {"names": "x", "titles": ["X", "Y"], "byteorder": ">"}, {"dtype": NESTED},
]  # fmt: skip
for r, kw in itertools.product(RECORDS, WANTED):
    g.case("fromrecords", fromrecords, r, **kw)
for r in ([(1, 2), (3, 4)], [[1, 2], [3, 4]], [(1, 2)] * 4, ([1, 2], [3, 4]), [1, 2], np.arange(4).reshape(2, 2), [[1, 2, 3], [4, 5]]):
    for shape in (0, 1, 2, 3, (2,), (1, 2), (2, 1), (), -1, (2, 2), 4, (-1,), (0,)):
        g.case("fromrecords", fromrecords, r, shape=shape)
        g.case("fromrecords", fromrecords, r, shape=shape, dtype=AB)

# --- fromstring and fromfile --------------------------------------------------

fromstring = made(rec.fromstring)


def fromfile(data, start=0, **kwargs):
    f = io.BytesIO(data)
    f.seek(start)
    return describe(rec.fromfile(f, **kwargs)) | {"tell": f.tell()}


for shape in (None, 0, 1, 2, -1, -2, (2,), (3, 2), (2, -1), (-1, 2), (-1, -1), (), (-2,), (0,), (-1, 0), (0, 5), 100):
    for kw in ({"dtype": AB}, {"formats": "u1,>u2,S2", "names": "a,b,c"}, {"dtype": np.dtype("i4")}):
        for offset in (0, 3, -1, 60, 300):
            if not before_buffer(rec.fromstring, DATA[:70], shape=shape, offset=offset, **kw):
                g.case("fromstring", fromstring, DATA[:70], shape=shape, offset=offset, **kw)
            g.case("fromfile", fromfile, DATA[:70], shape=shape, offset=offset, **kw)
        g.case("fromfile", fromfile, DATA[:70], 7, shape=shape, offset=2, **kw)
for name, f in (("fromstring", fromstring), ("fromfile", fromfile)):
    g.case(name, f, DATA)
    g.case(name, f, DATA, names="a")
    g.case(name, f, DATA, dtype=np.dtype("i4,O"))
    g.case(name, f, DATA, dtype=np.dtype([]))
    g.case(name, f, DATA, dtype=np.dtype([]), shape=3)
    g.case(name, f, b"", dtype=AB)
    g.case(name, f, DATA, dtype=NESTED)
    g.case(name, f, DATA, dtype=TITLES)
    g.case(name, f, DATA, dtype=np.dtype("i4,M8[s]"), shape=2)
    g.case(name, f, DATA, formats=["f8", "i1"], titles=["A", "B"], aligned=True, byteorder=">", shape=2)

# --- array --------------------------------------------------------------------

array = made(rec.array)
SOURCES = [
    None, "abc", DATA, b"", np.bytes_(DATA[:24]), np.str_("abc"), [], (), [(1, 2), (3, 4)], [[1, 2], [3, 4]], ((1, 2), (3, 4)),
    [X1, X3], [1, 2.5], (X1, X3), filled(3, AB), filled((2, 2), NESTED)[::-1], filled(4, "i4"), filled((2, 3), AB).T, 5, 2.5,
    np.float64(2.5), filled((), AB)[()], np.array(1), ["ab", "cd"], [np.arange(2), [3, 4]], [(1, "a", 2.5)], 2**70,
]  # fmt: skip
for x in SOURCES:
    for kw in (
        {}, {"dtype": AB}, {"formats": "i4,f8", "names": "u,v"}, {"names": "u,v", "byteorder": ">"}, {"shape": 2},
        {"dtype": AB, "shape": 2, "offset": 4}, {"dtype": AB, "copy": False}, {"copy": False}, {"dtype": np.dtype("i4")},
        {"formats": "i4,f8", "aligned": True, "titles": ["U"]}, {"dtype": AB, "shape": (2,), "strides": (24,)}, {"shape": 0, "dtype": AB},
        {"dtype": AB, "shape": (1, 2)}, {"aligned": True, "titles": ["U"]},
    ):  # fmt: skip
        if x is None and kw.get("shape") and "dtype" in kw:
            g.case("empty", lambda **kw: rec.array(None, **kw).shape, **kw)
            continue
        g.case("array", array, x, **kw)


def array_from(data, **kwargs):
    return describe(rec.array(io.BytesIO(data), **kwargs))


for kw in ({}, {"dtype": AB}, {"formats": "i1,S3", "names": "a,b", "shape": 3, "offset": 2}, {"dtype": AB, "shape": 0}, {"names": "a"}):
    g.case("array_from", array_from, DATA[:36], **kw)
g.save()
