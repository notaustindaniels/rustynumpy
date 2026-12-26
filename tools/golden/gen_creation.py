"""Golden cases for np.array, zeros, full, arange, concatenate and relatives."""

import itertools

from golden import *  # must come before numpy
import numpy as np

SMALL = [np.dtype(c) for c in "?bBhHiIlLqQefdgFDG"]
SWAPPED = [np.dtype(c) for c in (">i2", ">u4", ">i8", ">f2", ">f4", ">f8", ">c8", ">c16")]
TEXT = [np.dtype(c) for c in ("S", "S1", "S3", "S30", "U", "U1", "U3", "U30", ">U5")]
TIMES = [np.dtype(c) for c in ("M8", "M8[s]", "M8[D]", ">M8[ms]", "m8", "m8[s]", "m8[7h]")]
VOIDS = [np.dtype("V"), np.dtype("V4"), np.dtype("i4,f8"), np.dtype("i2,(2,)f4,O")]
SUBARRAYS = [np.dtype("(3,)i4"), np.dtype("(2,2)f4"), np.dtype("(0,)i4")]
ANY = SMALL + SWAPPED + TEXT + TIMES + [np.dtype("O"), StringDType()] + VOIDS
nan, inf = np.nan, np.inf


# --- array and what converts only if needed ----------------------------------

g = Golden("core", "creation_array", duplicates="skip")


def array(value, **kwargs):
    g.case("array", np.array, value, **kwargs)


# Discovery of shape and dtype.
nested = [
    [],
    [[]],
    [[], []],
    [[[]], [[]]],
    [1, 2, 3],
    [[1, 2], [3, 4]],
    [[[1], [2]], [[3], [4]]],
    [True, False],
    [True, 2],
    [True, 2.5],
    [1, 2.5],
    [1, 2.5, 3j],
    [1.5],
    [1j, 2],
    [2**63],
    [2**63, 1],
    [2**63, 2**64 - 1],
    [2**63, -1],
    [2**63, 1.5],
    [2**62, 2**63],
    [2**64],
    [2**64, 1],
    [10**30, 1.5],
    [-(2**63), 0],
    [-(2**63) - 1],
    ["a", "abc"],
    ["", ""],
    [["a"], ["\u00e9\u4e2d"]],
    [b"a", b"abcd"],
    [b"a", "abc"],
    ["a", 1],
    ["a", 1.5],
    ["a", True],
    ["a", 1j],
    [b"a", 1],
    [b"abc", 1.5],
    [b"abc", True],
    (1, 2),
    ((1, 2), [3, 4]),
    [(1, 2), (3, 4)],
    # ragged
    [[1, 2], [3]],
    [[1], 2],
    [1, [2]],
    [1, [2, 3]],
    [[1, 2], [3, 4], [5]],
    [[[1, 2], [3, 4]], [[5, 6], [7]]],
    [[[1, 2], [3, 4]], [[5, 6]]],
    [[[1], [2]], [3, 4]],
    [[1, 2], [[3], [4]]],
    [[], 1],
    [1, []],
    [[], [1]],
    [[1], []],
    [[], [[]]],
    [[[]], []],
    ["ab", ["c"]],
    [["a", "b"], "ab"],
    [(1, 2), 3],
]
for v in nested:
    array(v)
for v in (0, 1, -5, 2**62, 2**63, 2**64, True, 1.5, nan, 1j, "abc", "", b"abc", b"", "\u4e2d"):
    array(v)
    array(v, ndmin=2)

# Arrays and NumPy scalars inside of lists.
a23 = np.arange(6, dtype="i2").reshape(2, 3)
inside = [
    [a23, a23],
    [a23, a23.astype("f4")],
    [a23, [[1, 2, 3], [4, 5, 6]]],
    [[[1, 2, 3], [4, 5, 6]], a23],
    [a23, 1],
    [1, a23],
    [a23, a23[:1]],
    [a23, a23[0]],
    [a23[0], a23],
    [a23, a23[:, :2]],
    [a23[0], [1, 2]],
    [np.array(1), np.array(2.5, "f4")],
    [np.array(1), 2],
    [[np.array(1)], [2]],
    [np.zeros(0)],
    [np.zeros(0), []],
    [np.zeros((0, 3)), np.zeros((0, 3))],
    [np.zeros((0, 3)), np.zeros((0, 2))],
    [np.zeros((2, 0)), np.zeros((2, 0))],
    [np.int8(1), np.uint8(2)],
    [np.int64(1), np.uint64(2)],
    [np.float32(1.5), 2],
    [np.float32(1.5), 2.5],
    [np.int8(1), 2],
    [np.uint8(3), True],
    [np.float16(1), np.int8(1)],
    [np.float16(1), np.int16(1)],
    [np.complex64(1j), 2],
    [np.str_("ab"), "abc"],
    [np.bytes_(b"ab"), "abc"],
    [np.int64(1), "a"],
    [np.int8(1), "a"],
    [np.datetime64("2001-01-01"), np.datetime64("2001-01-01T10", "h")],
    [np.datetime64("2001-01-01"), 1],
    [np.timedelta64(1, "D"), 1],
    [np.timedelta64(1, "D"), np.timedelta64(1, "h")],
    [np.timedelta64(1, "D"), np.datetime64("2001-01-01")],
]
for v in inside:
    array(v)
for v in ([1, np.longlong(2)], [np.longlong(2), 1], [np.ulonglong(1), np.uint64(2)], [np.zeros(1, "q"), np.zeros(1, "l")]):
    array(v)
    array(v[::-1])
for x in (np.int8(5), np.float32(2.5), np.datetime64("2001-01-01"), np.str_("abc"), np.bool(True)):
    array(x)
    array([x, x])

# Python numbers to every dtype: range checks, rounding, text.
numbers = [0, 1, -1, 127, 128, 200, 255, 256, 300, -128, -129, 32768, 65535, 65536, -32769]
numbers += [2**31 - 1, 2**31, 2**32 - 1, 2**32, -(2**31), -(2**31) - 1, 2**53 + 1, 2**62]
numbers += [2**63 - 1, 2**63, 2**64 - 1, 2**64, -(2**63), -(2**63) - 1, 10**30, -(10**30), 10**400]
numbers += [16777217, 9007199791611905, 65504, 65519, 65520]
floats = [0.0, -0.0, 0.5, 1.5, -1.5, 127.9, 128.0, 255.9, 256.5, 300.5, -0.9, -129.0, 1e10, 1e19]
floats += [1e20, -1e19, 1e300, 65519.9, 65520.0, 3.4e38, 3.5e38, 1e-8, 1e-46, 0.1, nan, inf, -inf]
complexes = [0j, 1j, 1 + 2j, complex(nan, 1), complex(1e300, 1), complex(1, 0), complex(inf, -inf)]
for dt in ANY + [np.dtype("bool")]:
    for v in numbers + floats + complexes + [True, False]:
        if dt.char in "gG" and isinstance(v, int) and (abs(v) > 2**70 or int(float(v)) != v):
            continue  # longdouble holds more digits than float64
        g.case("array scalar", np.array, v, dtype=dt)
for dt in ANY:
    for v in ([1, 2, 3], [1.5, -2.5], [1, 300], [2.7, 1e10], [1, 2.5], [1 + 1j, 2], [True, False],
              [[1, 2], [3, 4]], [2**64, 1], [nan, 1.0], [], [[], []]):
        array(v, dtype=dt)
for dt in SUBARRAYS:
    for v in (1, 1.5, [1, 2], [[1, 2], [3, 4]], [], np.arange(4), np.arange(4).reshape(2, 2)):
        array(v, dtype=dt)
    array([[1, 2], [3, 4]], dtype=np.dtype(dt), order="F") if dt.shape == (0,) else None
for dt in TEXT + [StringDType(), np.dtype("O"), np.dtype("?"), np.dtype("i4"), np.dtype("f8")]:
    for v in (["a", "abcd"], ["1", "12"], "abcdef", "7", b"abcdef", [b"1", b"22"], ["1.5"], ["\u00e9"],
              [1, "a"], [1.5, "a"], [1.5, 2], [100, 2**70], [True, 2], ["x", b"y"]):
        array(v, dtype=dt)

# NumPy scalars and arrays to every dtype.
typed = [np.int64(300), np.int8(-1), np.uint8(200), np.float32(300.5), np.float32(1e10)]
typed += [np.float64(nan), np.float64(1e300), np.complex64(1 + 2j), np.complex128(3), np.bool(True)]
typed += [np.uint64(2**64 - 1), np.float16(inf), np.str_("12"), np.bytes_(b"12")]
typed += [np.datetime64(5, "s"), np.timedelta64(5, "s")]
# Signed integers take the int() of the scalar, others cast it.
for value in (np.datetime64(5, "ns"), np.datetime64(300, "ns"), np.datetime64(5, "D"), np.datetime64("NaT", "s"),
              np.timedelta64(5, "Y"), np.array(5).view("m8")[()], np.timedelta64("NaT", "D"), np.str_("12"),
              np.str_("300"), np.bytes_(b"12"), np.array((1, 2.0), "i4,f8")[()]):
    for dt in ("i1", "u1", "i8", "f8", "?"):
        for v in (value, [value], [[value], [value]]):
            g.case("array typed", np.array, v, dtype=np.dtype(dt))
for dt in ANY:
    for v in typed:
        if dt.char in "gG" and isinstance(v, np.uint64):
            continue
        for value in (v, [v], np.array(v), [np.array(v)]):
            g.case("array typed", np.array, value, dtype=dt)

# Strings keep null characters at their end where the dtype can hold them.
for v in ("a\0", "\0", "1\0", b"a\0", ["a\0", "b"], ["\0", ""], ["1", "2\0"]):
    for dt in ("?", "O", StringDType(), "S", "U", "i4", "f8", "c16", "V3"):
        array(v, dtype=np.dtype(dt))
    array(v)

# Python objects as elements of raw bytes.
for v in (True, "12", b"12", 1, 2.5, [True, False], ["1", "2"], np.arange(4, dtype="u1")[::2]):
    for dt in ("V4", [("a", "u1"), ("b", "V2")], [("a", "V3", (2,))]):
        array(v, dtype=np.dtype(dt))
        array([(v, v)], dtype=np.dtype([("x", "V2"), ("y", "V3")]))
long = "x\u00e9" * 150
for dt in ("i4", "u8", "f4", "c8"):
    for v in (long, [long], [b"1", b"y" * 300], [np.str_(long)]):
        array(v, dtype=np.dtype(dt))

# Scalars of raw bytes and records.
record = np.array((1, 2.5), "i2,f8")[()]
for v in (np.void(b"abc"), record, np.array((5,), "i4,")[()], np.array((3, (1, 2)), "u1,(2,)i4")[()], np.array(((1, 2), 3), "O,i4")[()][1]):
    for dt in ("V", "V3", "V12", "i2,f8", "f8,i2", "i4", [("a", "i2")], [("b", "V2"), ("c", "S2")], "S3", "?", "f4,(2,)i2", "u1,(2,)i4"):
        for value in (v, [v], (v,), np.asarray(v), [np.asarray(v)]):
            array(value, dtype=np.dtype(dt))
for v in ([], [1], (1, 2), [[1]], np.zeros((1, 2)), [np.zeros(2)], [["a"]]):
    for n in (0, 1):
        for dt in ("V", "S", "U", "M8", "O", "i4"):
            array(v, dtype=np.dtype(dt), ndmax=n)

# Tuples are elements of structured arrays.
two, deep = np.dtype("i4,f8"), np.dtype([("a", "i4"), ("b", [("c", "u1"), ("d", "S3")])])
for v in ((1, 2.5), [(1, 2.5), (3, 4.5)], [[(1, 2.5)]], (1, 2, 3), (1,), [(1, 2), 3], [1, (1, 2)],
          [[1, 2.5]], 7, [], (1, (2, 3)), (300.5, 1), (1, [2])):
    array(v, dtype=two)
for v in ((1, (2, "xyz")), [(1, (2, b"wxyz"))], (1, 2), (1, (300, "x")), (1, (1, 2, 3)), 1):
    array(v, dtype=deep)
for v in ((1, [1, 2], 5), (1, 2, None), (1, (3, 4), "x"), (1, [1, 2, 3], 0), (1, [1], 0)):
    array(v, dtype=VOIDS[-1])
array([(1, 2), (3, 4)], dtype=np.dtype([("a", "u1")]))
array([(1, 2)], dtype=np.dtype(([("a", "u1"), ("b", "u1")], (2,))))

# Limits on the number of dimensions.
for v in (1, [1], [[1, 2]], [[[1]]], [[1], 2]):
    for n in (0, 1, 2, 64):
        array(v, ndmax=n)
        array(v, ndmin=n)
        array(v, ndmin=1, ndmax=n)
for kw in ({"ndmin": 65}, {"ndmin": -1}, {"ndmax": -1}, {"ndmax": 65}, {"ndmin": 3, "ndmax": 2}):
    array([1, 2], **kw)
    array(np.zeros((2, 2)), **kw)
array(np.zeros((2, 2)), ndmax=1)
array(np.zeros((2, 2)), ndmax=1, dtype=np.dtype("i4"))
array(np.zeros((2, 2)), ndmax=1, dtype=np.dtype("d"))
deep_list = 1
for _ in range(66):
    deep_list = [deep_list]
array(deep_list)
array(deep_list[0][0])

# copy, order, dtype, ndmin on arrays.
base = sample("i4", (2, 3, 2), g.rng)
for x in layouts(base):
    for order in "KACF":
        for copy in (True, False, None):
            array(x, order=order, copy=copy)
            array(x, order=order, copy=copy, dtype=np.dtype("i4"))
            array(x, order=order, copy=copy, dtype=np.dtype("f8"))
        array(x, order=order, copy=None, ndmin=5)
        g.case("copy", np.copy, x, order=order)
        for name in ("asarray", "asanyarray"):
            g.case(name, getattr(np, name), x, order=order)
            g.case(name, getattr(np, name), x, dtype=np.dtype(">i4"), order=order)
            g.case(name, getattr(np, name), x, copy=False, order=order)
    for name in ("ascontiguousarray", "asfortranarray", "copy", "asarray", "array"):
        g.case(name, getattr(np, name), x) if (name, id(x)) else None
        if name not in ("copy",):
            g.case(name, getattr(np, name), x, dtype=np.dtype("i8"))
for x in (np.array(3), np.zeros(0), np.zeros((3, 0, 2), "i2"), np.arange(6)[::2], np.arange(3)[::-1]):
    for name in ("ascontiguousarray", "asfortranarray", "copy", "asarray", "asanyarray"):
        g.case(name, getattr(np, name), x)
    for n in (1, 3):
        array(x, ndmin=n)
        array(x, ndmin=n, order="F")
    for order in "KACF":
        array(x, order=order, copy=False)
for c in (False, None):
    array([1, 2], copy=c)
    array(3, copy=c)
    array(np.arange(3), copy=c, dtype=np.dtype("q"))
    array(np.arange(3), copy=c, dtype=np.dtype("M8[s]"))
    array(np.zeros((3, 4))[:, ::2], copy=c, dtype=np.dtype("d"), order="C")
array(np.arange(3), dtype=np.dtype("q"))
g.case("ascontiguousarray", np.ascontiguousarray, [1, 2, 3])
g.case("ascontiguousarray", np.ascontiguousarray, 3)
g.case("asfortranarray", np.asfortranarray, [[1, 2], [3, 4]], dtype=np.dtype("f4"))
for x in (np.zeros(3, "S3"), np.array(["ab", "c"]), np.array(["2001-01-02"], "M8[D]")):
    for dt in ("S", "U", "S1", "V", "M8", "M8[s]", "m8", "O", "?"):
        array(x, dtype=np.dtype(dt), copy=None)

# require
fortran = np.asfortranarray(base[0])
readonly = np.arange(4)
readonly.flags.writeable = False
requirements = [[], ["C"], ["F"], ["A"], ["W"], ["O"], ["E"], ["C", "F"], ["c", "Writeable"]]
requirements += [["F", "O", "W"], ["X"], ["ENSUREARRAY", "C_CONTIGUOUS"], ["aligned", "OwnData"]]
requirements += [["CONTIGUOUS"], ["FORTRAN"], ["F_CONTIGUOUS", "CONTIGUOUS"], ["C", "nope"], ["WO"]]
for x in (base[0].copy(), base[:, 1], fortran, readonly, [1, 2]):
    for r in requirements:
        g.case("require", np.require, x, requirements=r)
    g.case("require", np.require, x, dtype=np.dtype("f4"), requirements=["C"])
    g.case("require", np.require, x, dtype=np.dtype("f4"), requirements=[])
for x in layouts(np.arange(6.0).reshape(2, 3), only=["unaligned", "readonly"]):
    for r in (["A"], ["W"], ["A", "F"], ["O"]):
        g.case("require", np.require, x, requirements=r)
g.save()


# --- zeros, ones, empty, full, arange, fromiter, resize -----------------------

g = Golden("core", "creation_filled", duplicates="skip")
SHAPES = [(), (0,), (3,), (2, 3), (2, 0, 3), (1, 1)]
for dt in ANY + SUBARRAYS:
    for name in ("zeros", "ones"):
        for shape in ((), (3,), (2, 0)):
            g.case(name, getattr(np, name), shape, dt)
        for order in "CF":
            g.case(name, getattr(np, name), (2, 3), dt, order=order)
    if not dt.hasobject and dt.char != "g":
        g.case("zeros", np.zeros, 4, dt)
    for fill in (7, 1.5, 2 + 1j, True, 300, nan):
        g.case("full", np.full, 2, fill, dtype=dt)
for order in "KA":
    for name in ("zeros", "ones", "empty"):
        g.case(name, getattr(np, name), (2, 3), np.dtype("f8"), order=order)
    g.case("full", np.full, (2, 3), 1.5, order=order)
for dt in ("d", "S", "V", "i4", "O", "M8", "i4,f8"):
    # Only shape and layout: the contents are arbitrary.
    g.case("empty zeroed", lambda s, d, order: np.zeros_like(np.empty(s, d, order=order))
           if d.char != "O" else np.empty(s, d, order=order),
           (2, 3), np.dtype(dt), order="F")
for shape in SHAPES + [(2**40, 2**40), (2**62, 2), (1,) * 64, (1,) * 65, (2**62, 0, 8), (2**63 - 1,)]:
    g.case("zeros", np.zeros, shape, np.dtype("f8"))
    g.case("zeros", np.zeros, shape, np.dtype("S"))
g.case("zeros", np.zeros, (1,) * 63, np.dtype("(2,2)i4"))
g.case("zeros", np.zeros, (2**50, 2**10), np.dtype("f8"))
g.case("ones", np.ones, (2**50, 2**10), np.dtype("i4"))
g.case("full", np.full, (2**50, 2**10), 1.0)
for value in (7, 2.5, 1j, True, 2**63, 2**64, np.float32(1.5), np.int8(3), "abc", b"ab",
              np.arange(3), np.arange(3)[:, None], np.arange(4), np.zeros(0), np.array("ab"),
              np.datetime64("2001-01-01"), np.array([1.5, 2.5, 3.5], ">f4")):
    for shape in ((), (3,), (2, 3)):
        g.case("full", np.full, shape, value)
        g.case("full", np.full, shape, value, order="F")
        g.case("full", np.full, shape, value, dtype=np.dtype("i4"))
        g.case("full", np.full, shape, value, dtype=np.dtype("S"))
        g.case("full", np.full, shape, value, dtype=np.dtype("U5"))
        g.case("full", np.full, shape, value, dtype=np.dtype("e"))
        g.case("full", np.full, shape, value, dtype=np.dtype("O"))

like = [np.zeros((2, 3, 4), "i2"), np.zeros((2, 3, 4), "i2").transpose(1, 0, 2).copy("K")]
like += [np.asfortranarray(np.zeros((2, 3), "f4")), np.zeros((4, 6), "i4")[::2, ::-3], np.zeros(5)[::-1]]
like += [np.array(3, "i2"), np.zeros((2, 0, 3)), np.broadcast_to(np.zeros((3, 1), "i4"), (2, 3, 4))]
like += [np.zeros((3, 1, 2), "i4", order="F"), np.array(["ab", "c"]), np.zeros((2, 2), ">i4")]
like += [np.zeros((2, 2), "i4,f8"), np.array([None, 1]), np.zeros((2, 3, 4, 2), "i1").transpose(2, 0, 3, 1)]
names = {"zeros_like": (), "ones_like": (), "full_like": (5,)}
for x in like:
    for name, extra in names.items():
        for order in "KACF":
            g.case(name, getattr(np, name), x, *extra, order=order)
        for dt in ("f8", "S", "U3", "O", ">i4", "(2,)i4", "M8[s]", "m8", "V", "V3", "i1,f4"):
            g.case(name, getattr(np, name), x, *extra, dtype=np.dtype(dt))
        for shape in ((), (4,), (3, 2), (2, 2, 2), (2, 3, 4, 2), (0, 2)):
            g.case(name, getattr(np, name), x, *extra, shape=shape)
            g.case(name, getattr(np, name), x, *extra, shape=shape, order="F", dtype=np.dtype("u1"))
for value in (300, 1.5, nan, 1j, 2**64, np.int64(300), np.float32(2.5), np.arange(3.0), np.arange(4), "12"):
    for x in (np.zeros((2, 3), "i1"), np.zeros((2, 3), "f4"), np.zeros(3, "O"), np.zeros(3, "S2")):
        g.case("full_like", np.full_like, x, value)

# arange: (start, stop, step) are always given.
rows = [
    (0, 5, 1), (0, 5, 2), (5, 0, 1), (5, 0, -1), (5, 0, -2), (0, 0, 1), (-3, 3, 1), (3, 3, -1),
    (0, 1, 5), (0, 5.0, 1), (0, 5.5, 1), (0.0, 1.0, 0.1), (1, 2, 0.1), (0.5, 3, 1), (1.0, 0.0, -0.3),
    (0, 1, 0.25), (0, -1, 0.25), (0, nan, 1), (nan, 1, 1), (0, inf, 1), (0, 1, inf), (0, 1, -inf),
    (0, 1, nan), (inf, inf, 1), (0, 5, 0), (0, 5.0, 0), (0.0, 0.0, 0.0), (0, 0, 0), (0, 5, 0j), (1, 5, 1j),
    (0, 3 + 3j, 1), (0, 3j, 1), (0, 3 + 3j, 1 + 1j), (1j, 4 + 5j, 1), (0, 5 + 0j, 1), (0, 5 + 5j, 1),
    (0, 1e-320, 1e10), (0, 1e-320, -1e10), (0, 10**20, 10**19), (10**20, 10**20 + 3, 1),
    (2**63, 2**63 + 3, 1), (2**63 - 3, 2**63, 1), (-(2**63), -(2**63) + 3, 1), (2**63 - 3, 2**63 - 1, 1),
    (0, 2**70, 1), (0, 10**400, 1), (0, 10**400, 10**399), (0, 10**400, 1.0), (0, 1e300, 1),
    (0, 2**63, 2**62), (0, 2**62 + 1, 2**61), (2**64 - 2, 2**64, 1), (0, 9007199254740993, 9007199254740992),
    (0, 2**62, 1), (0, 1, 10**400), (0, -1, 10**400), (True, 5, 1), (0, True, 1), (False, True, True),
    (0, 100, 7), (0, 1000, 0.37), (1e16, 1e16 + 20, 2), (0.1, 1.0, 0.1),
]
for row in rows:
    g.case("arange", np.arange, *row)
    for dt in "?bBhHiIlLqQefdgFDGO":
        if dt in "gG" and any(isinstance(v, float) and v % 0.25 != 0 for v in row):
            continue  # needs the digits of a real longdouble
        if dt in "gG" and any(abs(v) > 2**53 for v in row):
            continue
        if dt in "QLlqdDO" or max(abs(v) for v in row if v == v) < 2**70:
            g.case("arange", np.arange, *row, dtype=np.dtype(dt))
for dt in ("b", "B", "e", "f", "F", "h"):
    for row in ((0, 300, 1), (250, 260, 1), (-130, 0, 1), (0, 100000, 9973), (0, 1e5, 1e4), (299, 301, 1)):
        g.case("arange", np.arange, *row, dtype=np.dtype(dt))
for dt in SWAPPED + TEXT[:4] + [StringDType()] + VOIDS + SUBARRAYS:
    g.case("arange", np.arange, 1, 6, 2, dtype=dt)
    g.case("arange", np.arange, 1, 1, 2, dtype=dt)
for row in ((np.float32(0), np.float32(1), np.float32(0.1)), (np.int8(0), np.int8(5), np.int8(2)),
            (np.uint64(1), 5, 1), (0, np.float16(3), 1), (0, np.float32(3), 1), (np.int16(5), 0, -1),
            (0, np.complex64(3 + 3j), 1), (np.array(1), np.array(4), 1), (0, np.uint8(4), 1),
            (0, np.array([1, 2]), 1), (np.uint8(250), np.uint8(255), np.uint8(3)),
            (np.uint8(10), np.uint8(5), np.uint8(1)), (0, np.array([3]), 1), (0, "a", 1), (0, np.float64(0.0), 0)):
    g.case("arange typed", np.arange, *row)
    g.case("arange typed", np.arange, *row, dtype=np.dtype("f4"))
for row in ((0, np.complex128(3 + 4j), 1), (np.complex64(1), 4, 1), (0, np.complex64(5 + 2j), 1), (0, np.array([]), 1),
            (0, np.array([[2]]), 1), (np.array(100, "i1"), np.array(500, "i2"), np.array(100, "i1")),
            (0, "a", 1), (1.5, "a", 1), ("a", 1, 1), (0, 3, "a"), (0, b"a", 1), (0, 3 + 3j, 1), (np.int64(300), 303, 1),
            (False, 3, True), (0.1, 3, 0.7), (True, False, True), (0, np.float64(-1e30), 1), (np.int64(0), 0, 0)):
    for dt in ("?", "i1", "u4", "e", "d", "F", "D", "O"):
        g.case("arange typed", np.arange, *row, dtype=np.dtype(dt))
    g.case("arange typed", np.arange, *row)
g.case("arange time", np.arange, np.datetime64("2001-01-01"), np.datetime64("2001-01-05"), 1)
g.case("arange time", np.arange, 0, 5, 1, dtype=np.dtype("m8[s]"))

# fromiter
for dt in ("i4", "f8", "u1", "S", "S2", "U3", "(2,)i4", "i4,f8", "O", ">f4", "?"):
    for count in (-1, 0, 2, 3, 5, -2):
        g.case("fromiter", lambda v, d, count: np.fromiter(iter(v), d, count), [1, 2, 3], np.dtype(dt), count=count)
    for v in ([], [1.5, 300.0], [[1, 2], [3, 4]], [1, [2, 3]], [(1, 2.5), (2, 3)], ["1", "23"], [nan]):
        g.case("fromiter", lambda v, d, count: np.fromiter(iter(v), d, count), v, np.dtype(dt), count=-1)

for x in (np.arange(4), np.arange(6).reshape(2, 3).T, np.zeros((0, 2), "i2"), np.array(3), np.array(["ab", "c"]),
          np.arange(5, dtype="u1")[::-1], np.arange(3, dtype=">i2"), np.array([None, 5])):
    for shape in ((), (3,), (2, 4), (0,), (3, 3, 2), (-1,), (2, -3), (20,)):
        g.case("resize", np.resize, x, shape)
g.save()


# --- concatenate ---------------------------------------------------------------

g = Golden("core", "concatenate", duplicates="skip")


def join(arrays, axis=0, **kwargs):
    g.case("concatenate", np.concatenate, arrays, axis, **kwargs)


# Dtypes.
kinds = [np.dtype(c) for c in "?bBhHiIlLqQefdFD"] + [np.dtype(c) for c in (">i4", ">f8", "S2", "S5", "U3", ">U4")]
kinds += [np.dtype(c) for c in ("M8[D]", "M8[s]", "m8[D]", "m8[h]", "m8", "V3", "V4", "i4,f8", "O")] + [StringDType()]
for x, y in itertools.product(kinds, kinds):
    a, b = sample(x, 2, g.rng), sample(y, 1, g.rng)
    join([a, b])
    if x.char in "?bLdF" or y.char in "?bLdF":
        join([a, b], axis=None)
        join([a.reshape(1, 2)], dtype=y)
for x in (np.arange(3), np.array([1.5, 2.5], "f4")):
    for dt in kinds + [np.dtype(c) for c in ("S", "U", "V", "M8", "m8", "S0", "(2,)i4")]:
        for casting in ("no", "equiv", "safe", "same_kind", "unsafe"):
            join([x, x[:1]], dtype=dt, casting=casting)
join([np.arange(3)], casting="same_value")
join([np.zeros(2, "S"), np.zeros(1, "S1")])
for d in ("S", "U"):
    empty_text = np.zeros(2, [("a", "i1"), ("b", d)])["b"]
    join([empty_text])
    join([empty_text, empty_text])

# Shapes and errors.
z = np.zeros
join([])
join([], axis=None)
for arrays in (
    [z(2), z(3)], [z((2, 3)), z((1, 3))], [z((2, 3)), z((2, 2))], [z((2, 3)), z(3)], [z(3), z((2, 3))],
    [np.array(1), np.array(2)], [z(1), np.array(2)], [z((0, 3)), z((2, 3))], [z(0), z(0)], [z(0), z(2)],
    [z((2, 3, 4)), z((2, 1, 4))], [z((2, 3, 4)), z((3, 3, 4))], [z((1, 0)), z((2, 0))], [z((2, 3))],
):
    for axis in (0, 1, -1, 2, -3, None):
        join(arrays, axis=axis)

# Layouts of inputs and result.
shape = (2, 3, 4)
base = np.arange(24, dtype="i2").reshape(shape)
perms = [np.ascontiguousarray(base.transpose(p)).transpose(np.argsort(p)) for p in itertools.permutations(range(3))]
for x, y in itertools.product(perms, perms):
    for axis in (0, 1, 2):
        join([x, y], axis=axis)
for x in layouts(base):
    for axis in (0, 1, 2, None):
        join([x, x], axis=axis)
        join([x], axis=axis)
        join([x, base], axis=axis, dtype=np.dtype("f4"))
for x in (z((1, 3, 1), "i2", order="F"), z((3, 1), "i2", order="F"), z((3, 1), "i2"), z((1, 1, 3), "i2")):
    for axis in range(x.ndim):
        join([x], axis=axis)
        join([x, x], axis=axis)

# Views that repeat an element can have more elements than there is memory.
many = np.broadcast_to(np.int8(1), (2**62,))
join([many, many])
join([many, many], axis=None)
join([many, many], out=z(3, "i1"))

# out
a, b = np.arange(6.0).reshape(2, 3), -np.arange(6.0).reshape(2, 3)
for out in (z((4, 3)), z((4, 3), order="F"), z((4, 3), "f4"), z((4, 3), "i4"), z((8, 6))[::2, ::-2], z((3, 4)),
            z(12), z((2, 6)), z((4, 3), ">f8"), z((4, 3), "S30"), z((4, 3), "O")):
    for axis in (0, 1, None):
        for casting in ("same_kind", "unsafe", "safe"):
            join([a, b], axis=axis, out=out, casting=casting, mutates="out")
for out in (z(12), z(24)[::2], z(12)[::-1], z((12, 1)), z(11)):
    join([a, b.T], axis=None, out=out, mutates="out")
join([a, b], out=z((4, 3)), dtype=np.dtype("f8"))
frozen = z((4, 3))
frozen.flags.writeable = False
join([a, b], out=frozen)
join([a, b], axis=None, out=np.broadcast_to(z(1), 12))
buffer = np.arange(12.0).reshape(4, 3)
join([buffer[2:], buffer[:2]], out=buffer, mutates=(0, "out"))
join([buffer[1:3], buffer[:2]], out=buffer, mutates=(0, "out"))
join([a, b], axis=5, out=z(3))

# Python numbers adapt to arrays, which only flattening allows.
for values in ([np.arange(2, dtype="i1"), 5], [np.array([1.5], "f4"), 5, 2.5], [np.arange(2, dtype="i1"), 2.5],
               [1, 2.5], [np.array([1.5], "e"), 1j], [np.array(["a"]), 5], [np.arange(2, dtype="i1"), 300],
               [np.array([True]), 5], [5], [2**63, 1], [np.array([1.5], "f4"), [1, 2]]):
    g.case("concatenate mixed", np.concatenate, values, None)
    g.case("concatenate mixed", np.concatenate, values)
for number in (5, 300, -5, 2.5, 1j):
    for dt in ("?", "u1", "i2", ">u4", "f4", "c8", "S3", "O", "M8[s]", "m8[s]"):
        for casting in ("no", "same_kind", "unsafe"):
            g.case("concatenate mixed", np.concatenate, [np.zeros(1, dt), number], None, casting=casting)
            g.case("concatenate mixed", np.concatenate, [number], None, casting=casting, dtype=np.dtype(dt))
            out = np.zeros(1, dt)
            g.case("concatenate mixed", np.concatenate, [number], None, casting=casting, out=out, mutates="out")
g.save()
