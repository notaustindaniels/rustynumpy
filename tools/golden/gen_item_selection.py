"""Golden cases for take, put, putmask, place, choose, repeat, nonzero, count_nonzero, where,
diagonal, compress, extract, ravel_multi_index and unravel_index."""

import golden
from golden import *  # must come before numpy
import numpy as np
from random_index import INTEGERS, TYPES, VALUES, pick, positions, relayout, values
from random_views import random_view

S = np.s_
MODES = ["raise", "wrap", "clip"]
SOME = [np.dtype(c) for c in ("?", "i1", "i2", "f4", "i8", "c16", ">i4", "S3", "S32", "U3", "M8[s]")]
SOME += [np.dtype("i4,f8"), np.dtype("i4,O"), np.dtype("O"), StringDType()]


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


def frozen(a):
    a = a.copy()
    a.flags.writeable = False
    return a


# --- take, compress, extract ------------------------------------------------------------

g = Cases("core", "take", duplicates="skip")
rng = g.rng
for dtype in TYPES:
    line, grid = values(dtype, 6), values(dtype, (3, 4))
    for mode in MODES:
        for index in (np.array([5, 0, -1, -6]), 2, np.array([[0, 1], [2, 3]]), [], np.array([6, 0]), -7):
            g.call("take", line, index, mode=mode)
        for axis in (0, 1, -1, None):
            g.call("take", grid, np.array([2, 0, -1]), axis=axis, mode=mode)
            out = np.zeros(np.take(grid, [0, 0, 0], axis).shape, dtype)
            g.call("take", grid, np.array([2, 0, -1]), axis=axis, mode=mode, out=out, mutates="out")
    for x in layouts(grid):
        g.call("take", x, np.array([2, 0]), axis=0)
        g.call("take", x, np.array([2, 0]), axis=1)
        g.call("take", x, 1, axis=1)
        g.call("take", x, np.array([7, 2, -3]))
    g.call("take", values(dtype, ()), np.array([0, 0]))
    g.call("take", values(dtype, ()), 0, axis=0)
    g.call("take", values(dtype, (0, 3)), np.array([1]), axis=1)
    g.call("compress", np.array([True, False, True]), grid, axis=0)
    g.call("extract", np.arange(12).reshape(3, 4) % 5, grid)
for shape in ((), (4,), (3, 4), (2, 3, 4), (2, 0, 3), (0,), (1, 2, 1, 3)):
    x = values("i2", shape)
    for index in (0, 1, -1, [0, 1], [[0, 1, 1]], np.zeros((0,), int), np.zeros((2, 0), int), np.array(1), 5, [-9]):
        for axis in (None, 0, 1, -1, -2, 3, -4):
            for mode in MODES:
                g.call("take", x, index, axis=axis, mode=mode)
for dtype in golden.ALL_NUMERIC + [np.dtype("M8[s]"), np.dtype("S1"), np.dtype("O")]:
    g.call("take", np.arange(5), values(dtype, 2))
    g.call("take", np.arange(5), values(dtype, 2), mode="wrap")
    g.call("take", np.arange(5), values(dtype, ()))
for index in ([1.0, 2.0], 1.5, [True, False], np.float64(1), np.uint64(2), 2**63, [2**70], [[1], [2, 3]], "a", ["1"]):
    g.call("take", np.arange(5), index)
g.call("take", np.arange(5), np.array([2**63], "u8"))
g.call("take", np.arange(5), np.array([-(10**5) - 3, 10**5 + 1, 7, -6]), mode="wrap")
g.call("take", np.arange(5), np.array([-(2**63), 2**63 - 1, 7, -6]), mode="clip")
for mode in ("Raise", "c", "wrong", "foo", "", "it's", "WRAP", "clip"):
    g.call("take", np.arange(5), [1], mode=mode)
for mode in MODES:
    for source in ("i4", "f8", "c8", "S3", "?"):
        for target in ("i4", "i2", "f8", "f4", ">i4", "c16", "?", "S3", "U5"):
            out = values(target, 3, 50)
            g.call("take", values(source, 4), [1, 3, 0], out=out, mode=mode, mutates="out")
            g.call("take", values(source, 4), [1, 9, 0], out=out.copy(), mode=mode, mutates="out")
    x = np.arange(12).reshape(3, 4)
    for out in layouts(np.zeros((3, 2), int)):
        g.call("take", x, [1, 0], axis=1, out=out, mode=mode, mutates="out")
    for shape in ((2,), (2, 3), (3, 2, 1), (3, 1), ()):
        g.call("take", x, [1, 0], axis=1, out=np.zeros(shape, int), mode=mode, mutates="out")
    line = np.arange(10)
    g.call("take", line, [3, 1, 2], out=line[:3], mode=mode, mutates="out")
    g.call("take", line, [3, 1, 2], out=line[2:5], mode=mode, mutates=("out", 0))
    g.call("take", line, line[7:], out=line[:3], mode=mode, mutates="out")
    g.call("take", line, line[7:], out=line[6:9], mode=mode, mutates="out")
    g.call("take", line, [20], out=frozen(np.zeros(1, int)), mode=mode)
    g.call("take", line, [20], out=np.zeros(1), mode=mode, mutates="out")
for _ in range(700):
    dtype = pick(rng, SOME[:-4] if rng.integers(0, 2) else VALUES)
    x = random_view(rng, dtype) if dtype.kind not in "SUmM" else values(dtype, (2, 3))
    axis = pick(rng, [None, *range(-x.ndim, x.ndim)])
    n = x.size if axis is None or x.ndim == 0 else x.shape[axis]
    shape = tuple(int(i) for i in rng.integers(0 if rng.integers(0, 5) == 0 else 1, 4, rng.integers(0, 3)))
    mode = pick(rng, MODES)
    index = positions(rng, n if mode == "raise" else n + 5, shape)
    g.call("take", x, index, axis=axis, mode=mode)
for x in (np.arange(12).reshape(3, 4), np.arange(12, dtype="f4").reshape(3, 4).T, np.array(5)):
    for condition in (
        [True, False, True],
        [1, 0],
        [0, 2.5, 0, 1],
        [],
        [True] * 5,
        [False] * 5,
        True,
        [[True]],
        np.array(["a", "", "b"]),
        np.array([1, 0, 1], ">i4"),
        np.ones(1, "i4,i4"),
    ):
        for axis in (None, 0, 1, -1, 2):
            g.call("compress", condition, x, axis=axis)
        g.call("extract", condition, x)
    g.call("compress", [False, True], x, axis=0, out=np.zeros(4), mutates="out")
    g.call("compress", [False, True], x, axis=0, out=np.zeros((1, 4)), mutates="out")
    g.call("compress", [False, True], x, axis=0, out=np.zeros((1, 4), "i2"), mutates="out")
    g.call("extract", x % 3 == 0, x)
lut, colours = np.ones((8, 4)), np.arange(16.0).reshape(4, 4)
g.call("take", lut, colours, axis=0, mode="clip", out=np.zeros((4, 4, 4)), mutates="out")
words = np.array(["a" * 40, "", "x", "b" * 20, None], StringDType(na_object=None))
g.call("take", words, np.arange(5), out=np.array(["hello"] * 5, words.dtype), mutates="out")
g.call("take", np.arange(9000, dtype="f4"), (np.arange(9001) * 7 % 9000).astype("u2"))
g.save()

# --- put, putmask, place ------------------------------------------------------------------

g = Cases("core", "put", duplicates="skip")
rng = g.rng


def put(a, ind, v, **kwargs):
    g.call("put", a, ind, v, mutates=0, **kwargs)


def putmask(a, mask, v):
    g.call("putmask", a, mask, v, mutates=0)
    g.call("place", a, mask, v, mutates=0)


for dtype in TYPES:
    grid = values(dtype, (3, 4))
    mask = np.arange(12).reshape(3, 4) % 5 < 2
    for x in layouts(grid, skip=("broadcast",)):
        for v in (values(dtype, 1, 60), values(dtype, 2, 60), values(dtype, (3, 4), 60), values(dtype, 20, 60), values(dtype, 0), values(dtype, (), 70)):
            put(x.copy("K") if x.flags.writeable else x, np.array([0, 11, -2, 0]), v)
            putmask(x.copy("K") if x.flags.writeable else x, mask, v)
        for mode in MODES:
            put(x.copy("K") if x.flags.writeable else x, np.array([[13, 2], [-13, -1]]), values(dtype, 3, 60), mode=mode)
    x = grid.copy()
    put(x, [5, 6, 7], x[0])
    put(x, [5, 6, 7], x[1])
    put(x, [1, 2, 3, 12], x[0])
    g.call("putmask", x, mask, x[::-1], mutates=0)
    g.call("putmask", x, mask, x[1:], mutates=0)
    g.call("place", x, mask, x[1:], mutates=0)
    if dtype.kind != "T":  # strings would be lost: NumPy copies them to where they are
        g.call("place", x, mask, x[:1], mutates=0)
for to in VALUES + [np.dtype("S3"), np.dtype("U3"), np.dtype("O"), np.dtype("M8[s]"), np.dtype("i4,f4")]:
    for v in (1, 300, -1, 1.5, [1, 2.5], 1j, 2**70, "7", "ab", [[1, 2], [3, 4]], [[1], [2, 3]], [], True):
        try:
            put(values(to, 5), [0, 3], v)
            putmask(values(to, 5), [True, False, False, True, True], v)
        except (TypeError, golden.Unencodable) as e:
            print("skipped", to, v, e)
    for source in ("i1", "i8", "u8", "f8", "f4", "c8", "?", ">i2", "S2", "U2", "M8[D]"):
        if to == "O" and source == "M8[D]":
            continue  # dates cannot be recorded
        put(values(to, 5), np.array([0, 3]), values(source, 2))
        putmask(values(to, 5), np.array([1, 0, 0, 1, 1], "i1"), values(source, 2))
    g.call("put", values(to, 3), 9, values("i8", 2), mutates=0)
x = np.arange(6).reshape(2, 3)
for index in (
    0, -1, [0, 7], [-7], 7, [], np.zeros((0, 2), int), [1.0, 2.0], np.array([1.0]), np.array([1, 2], "u8"), np.array([1, 2], ">i2"),
    np.array([True, False]), "a", np.array([1], "M8[s]"), np.array([1], "O"), 2**63, [[0, 1], [2, 3]], [[1], [2, 3]],
):
    for v in (9, [10, 11], [], np.array([1.7, 2.7])):
        for mode in MODES:
            put(x.copy(), index, v, mode=mode)
    put(np.zeros(0, int), index, 1)
    put(np.array(5), index, 1)
    put(np.zeros((0, 3)), index, [])
for mode in ("bogus", "Wrap"):
    put(x.copy(), 0, 1, mode=mode)
for mask in (True, [True] * 6, [[1, 0, 2.5], [0, 0, 1]], [True] * 5, np.zeros((2, 3), bool), np.array(["", "a"] * 3), [], np.ones((3, 2), "i1"), np.array([1, 0, None, 3, 4, 5], "O"), np.ones(6, "i4,i4")):
    for v in (9, [10, 11], [], np.array([1.7, 2.7]), np.arange(6), np.arange(6).reshape(3, 2), np.arange(9)):
        putmask(x.copy(), mask, v)
        putmask(np.asfortranarray(x), mask, v)
for y in (frozen(x), frozen(np.asfortranarray(x)), frozen(np.zeros(0))):
    put(y, 0, 1)
    put(y, 99, 1)
    putmask(y, y > 1, 1)
    putmask(y, [True], 1)
    putmask(y, y > 100, [])
line = np.arange(12)
put(line, line[:3], line[5:7])
put(line, line[::-1], [1, 2])
put(line, line[::4] % 5, line[::4])
flags = np.arange(12) % 3 == 0
g.call("putmask", flags, flags, np.ones(1, bool), mutates=0)
g.call("putmask", flags, flags, ~flags, mutates=0)
g.call("putmask", flags, flags, flags[::-1], mutates=0)
g.call("place", flags, flags[::-1], [False], mutates=0)
wide = np.zeros((3, 4), "i2")
for n in (1, 2, 5, 12, 13):
    putmask(wide[:, ::2].copy(), wide[:, ::2] == 0, np.arange(n))
    g.call("putmask", wide[:, ::2], wide[:, ::2] == 0, np.arange(n), mutates=0)
    g.call("place", wide[:, ::2], wide[:, ::2] == 0, np.arange(n), mutates=0)
    g.call("put", wide[:, ::2], np.arange(6), np.arange(n), mutates=0)
put(np.zeros(20000, "i2"), (np.arange(9000) * 2).astype("u2"), np.arange(9000) % 77)
words = np.array(["ab" * 20, "cd", "ef"], StringDType())
g.call("place", words, [True, False, True], np.array(["xy", "zw" * 30], StringDType()), mutates=0)
g.call("putmask", words, [True, False, True], np.array(["xy", "zw" * 30], StringDType()), mutates=0)
g.call("put", words, [2, 0], np.array(["xy", "zw" * 30], StringDType()), mutates=0)
g.save()

# --- choose ---------------------------------------------------------------------------------

g = Cases("core", "choose", duplicates="skip")
rng = g.rng


def choose(a, choices, **kwargs):
    g.call("choose", a, choices, mutates="out" if "out" in kwargs else (), **kwargs)


for dtype in SOME + VALUES:
    a = np.array([[0, 1, 2], [2, 1, 0]])
    choices = values(dtype, (3, 2, 3))
    choose(a, choices)
    choose(a, list(choices))
    choose(a, choices.copy("F"))
    choose(a, choices[::-1])
    choose(a, [choices[0], choices[1, 0], choices[2, 1, 2]])
    for mode in MODES:
        choose(a * 3 - 2, choices, mode=mode)
        out = np.zeros((2, 3), dtype)
        choose(a, choices, mode=mode, out=out)
        choose(a, choices, mode=mode, out=np.zeros((2, 3), "i2") if dtype.kind in "iuf" else out)
    for other in ("i2", "f8", ">i4", "c8", "S5"):
        if dtype.kind != "T":
            choose(a, [choices[0], choices[1], values(other, 3)])
for a in (0, 1, -1, 3, [0, 1, 1], [[0], [1]], [], np.array([0, 1], "i1"), np.array([0, 1], "u8"), np.array([0, 1], ">i4"), [0.0, 1.0], np.array([0.0, 1.0]), np.array([True, False]), np.array("a")):
    for choices in (
        [1, 2],
        [1, 2.5],
        [np.int8(3), 5],
        [np.zeros(3, "i1"), 100],
        [np.zeros(3, "i1"), 1.5],
        [np.zeros(3, "f4"), 2**40],
        [np.arange(3), np.arange(3) + 10],
        [np.arange(2), np.arange(3)],
        [[1, 2], [3, 4]],
        [[1, 2], [3]],
        np.arange(6).reshape(2, 3),
        np.arange(6).reshape(2, 1, 3),
        np.arange(2),
        np.zeros((0, 3)),
        [],
        np.array(5),
        ["a", "bcd"],
        [np.zeros(2, "M8[s]"), np.zeros(2, "M8[ms]")],
        [np.zeros(2, "M8[s]"), 1],
        [np.zeros(3, "i4,i4"), 1],
    ):
        choose(a, choices)
        choose(a, choices, mode="wrap")
        choose(a, choices, mode="clip")
a = np.array([[0, 1, 2], [2, 1, 0]])
c = np.arange(18).reshape(3, 2, 3)
for shape in ((3, 2), (2, 3, 1), (3,), (1, 2, 3)):
    choose(a, c, out=np.zeros(shape, int))
for mode in MODES:
    for out in layouts(np.zeros((2, 3), int), only=["C", "byteswapped", "unaligned", "readonly"] if mode == "raise" else ["C", "byteswapped"]):
        choose(a, c, out=out, mode=mode)
    b = np.arange(18).reshape(3, 2, 3)
    g.call("choose", a, b, out=b[0], mode=mode, mutates="out")
    g.call("choose", a, b, out=b[2], mode=mode, mutates="out")
    b = a.copy()
    g.call("choose", b, c, out=b, mode=mode, mutates="out")
choose(np.array([5]), c, out=np.zeros((2, 3), int))
choose(np.array([0]), [np.arange(3)] * 62)
choose(np.array([0]), [np.arange(3)] * 63)
choose(np.array([0]), [np.arange(3)] * 64)
choose(np.array([0]), np.zeros((64, 1), "i1"))
choose(np.array([0]), np.zeros((63, 1), "i1"))
choose(a, c, mode="nope")
for _ in range(150):
    shape = tuple(int(i) for i in rng.integers(1, 4, rng.integers(1, 4)))
    n = int(rng.integers(1, 5))
    arrays = [relayout(rng, values(pick(rng, VALUES[1:]), tuple(1 if rng.integers(0, 4) == 0 else i for i in shape), 10 * k)) for k in range(n)]
    choose(positions(rng, n, tuple(1 if rng.integers(0, 4) == 0 else i for i in shape)), arrays, mode=pick(rng, MODES))
short, long = np.array(["x"] * 6, StringDType()), np.array(["y" * 40, ""] * 3, StringDType())
for mode in ("raise", "wrap"):
    choose(np.arange(6) % 2, [short, long], mode=mode)
    choose(np.arange(6) % 2, [long, short], mode=mode, out=np.array(["old" * 9] * 6, StringDType()))
x = np.arange(5)
g.call("choose", [0, 0, 0], [x[:3], x[:3], x[:3]], out=x[1:4], mode="wrap", mutates="out")
g.save()

# --- repeat -----------------------------------------------------------------------------------

g = Cases("core", "repeat", duplicates="skip")
rng = g.rng
for dtype in TYPES:
    for x in layouts(values(dtype, (2, 3))):
        g.call("repeat", x, 2)
        g.call("repeat", x, 2, axis=0)
        g.call("repeat", x, 3, axis=1)
        g.call("repeat", x, np.array([2, 0, 1]), axis=1)
        g.call("repeat", x, np.array([1, 0, 1, 2, 0, 3]))
    g.call("repeat", values(dtype, 40), 1)
    g.call("repeat", values(dtype, ()), 3)
for shape in ((), (3,), (2, 3), (2, 3, 2), (0,), (0, 3), (3, 0), (1, 1)):
    x = values("i2", shape)
    for counts in (0, 1, 2, -1, [1], [2, 2], [1, 2, 0], [1, -1], [-1], [], [1.7], 1.5, [[1, 2]], np.array([[1, 2]]), np.array(2), np.array([2.0]), np.array([2], "u8"), np.array([1, 2, 3], "i1"), np.array([1, 2, 3], ">i4"), np.array([True, False, True]), True, "a", 2**62, 2**63, [2**62, 2**62], None):
        for axis in (None, 0, 1, -1, 5):
            if type(counts) is int and counts == 2**62 and x.size == 12 and axis is None:
                continue  # NumPy does not notice that 12 * 2**62 is not 0
            try:
                g.call("repeat", x, counts, axis=axis)
            except (golden.Unencodable, MemoryError) as e:
                print("skipped", shape, counts, axis, repr(e)[:80])
for _ in range(150):
    x = random_view(rng, pick(rng, ["i1", "i2", "i4", "f8", "c16", "V3", "V32"]), max_bytes=300)
    axis = pick(rng, [None, *range(-x.ndim, x.ndim)])
    n = x.size if axis is None or x.ndim == 0 else x.shape[axis]
    counts = int(rng.integers(0, 4)) if rng.integers(0, 2) else rng.integers(0, 4, n)
    g.call("repeat", x, counts, axis=axis)
g.save()

# --- nonzero and its relatives, where -----------------------------------------------------------

g = Cases("core", "nonzero", duplicates="skip")
rng = g.rng
for dtype in TYPES + golden.ALL_DTYPES:
    for data in (special(dtype), values(dtype, 5), np.zeros((2, 3), dtype), values(dtype, (0, 3))):
        for x in layouts(data) if data.size == 5 else [data]:
            for name in ("nonzero", "flatnonzero", "argwhere", "count_nonzero", "where"):
                g.call(name, x)
            g.call("count_nonzero", x, axis=0)
            g.call("count_nonzero", x, axis=0, keepdims=True)
for x in (np.array(5), np.array(0), np.array(True), np.array(False), 5, 0, 2.5, True, [1, 0, 2], [[0, 1], [2, 0]], [], "a", "", ["", "a"], np.float32(0), [None, 1]):
    for name in ("nonzero", "flatnonzero", "argwhere", "count_nonzero", "where"):
        g.call(name, x)
    for axis in (None, 0, (), 1, -1):
        g.call("count_nonzero", x, axis=axis)
        g.call("count_nonzero", x, axis=axis, keepdims=True)
for shape in ((3, 4), (2, 3, 4), (2, 0, 3), (1, 5, 1), (2, 2, 2, 2)):
    for dtype in ("?", "i1", "f8", "c8", ">i2", "S2"):
        x = values(dtype, shape)
        if dtype != "S2":
            x[rng.random(shape) < 0.5] = 0
        for y in layouts(x):
            g.call("nonzero", y)
            g.call("argwhere", y)
            for axis in (None, 0, 1, -1, (0, 1), (0, -1), (1, 1), (), 4, (0, 9)):
                g.call("count_nonzero", y, axis=axis)
                if dtype == "?":
                    g.call("count_nonzero", y, axis=axis, keepdims=True)
for n in (7, 8, 9, 63, 64, 65, 511, 512, 513, 1500):
    for density in (0.0, 0.05, 0.5, 0.97, 1.0):
        x = rng.random(n) < density
        for y in (x, x[::2], x[::-1], x.astype("f4"), x.view("i1") * np.int8(-3)):
            if n < 1000 or y.dtype.kind in "bi":
                g.call("flatnonzero", y)
                g.call("count_nonzero", y)
        g.call("nonzero", x[: n // 3 * 3].reshape(-1, 3))
odd = np.array([0, 1, 2, 128, 255, 0, 7], "u1").view("?")
g.call("nonzero", odd)
g.call("count_nonzero", odd)
g.call("count_nonzero", odd, axis=0)
for _ in range(250):
    x = random_view(rng, pick(rng, ["?", "i1", "i4", "f8", "c8"]))
    x = x if rng.integers(0, 2) else x * (rng.random(x.shape) < 0.5)
    g.call("nonzero", x)
    axes = tuple(int(i) for i in rng.permutation(x.ndim)[: rng.integers(0, x.ndim + 1)])
    g.call("count_nonzero", x, axis=axes, keepdims=bool(rng.integers(0, 2)))
for i in range(20):
    for hits in (slice(i, None, 20), slice(10 + i, 20 + i)):
        x = np.zeros(200 + i, bool)
        x[hits] = True
        g.call("flatnonzero", x)
        g.call("count_nonzero", x)
records = np.zeros(5, "i1,i8,i8")
records["f2"][1:3] = 4
g.call("nonzero", records)
g.call("nonzero", records["f2"])
g.call("count_nonzero", records)
swapped = np.array([0x80000000, 0x00000080, 0], "u4")
g.call("nonzero", swapped.view("f4"))
g.call("nonzero", swapped.view(">f4"))
nested = np.array([[1, 2], 3, None, [], 0], "O")
g.call("nonzero", nested)
g.save()

g = Cases("core", "where", duplicates="skip")
rng = g.rng
for dtype in SOME + VALUES:
    for x in layouts(values(dtype, (2, 3))):
        condition = np.array([[1, 0, 1], [0, 0, 1]], bool)
        g.call("where", condition, x, values(dtype, 3, 50))
        g.call("where", condition, values(dtype, (), 60), x)
        g.call("where", condition.T.copy().T, x, values(dtype, (2, 1), 50))
        g.call("where", x, x, x)
    for number in (0, 1, -1, 300, 2.5, 2j, 2**40, 2**64, True):
        g.call("where", [True, False], values(dtype, 2), number)
        g.call("where", [True, False], number, values(dtype, 1))
    for other in VALUES + [np.dtype("S3"), np.dtype("U3"), np.dtype("M8[s]"), np.dtype("O"), np.dtype("i4,f8")]:
        g.call("where", [True, False, False], values(dtype, 3), values(other, 3, 50))
for x, y in ((1, 2), (1, 2.5), (1, 2j), (True, 2), (2**63, 1), (2**70, 1), (-1, 2**63), ("a", "bcd"), ("a", 1), (None, 1), ([1, 2], 3), ([[1], [2]], [3, 4]), (1, None), (None, None), (np.float32(1), 2), (np.int8(1), 300), (np.int8(1), 2)):
    for condition in (True, [True, False], [[1], [0]], [], np.array(0), [0.0, 2.5], ["", "a"], [None, 1]):
        g.call("where", condition, x, y)


def where_one(condition, x):
    return np.where(condition, x)


g.case("where one", where_one, [True, False], 1)
for shapes in (((2,), (3,), ()), ((2, 3), (3,), (2,)), ((2,), (2,), (2, 2, 3)), ((0,), (1,), (1,)), ((0,), (1,), (2,)), ((3, 1), (1, 4), ()), ((1,), (2, 0), (1, 1)), ((1, 1, 1), (), ())):
    g.call("where", np.ones(shapes[0], bool), np.zeros(shapes[1]), np.ones(shapes[2]))
for _ in range(400):
    shape = tuple(int(i) for i in rng.integers(1, 5, rng.integers(0, 5)))
    while np.prod(shape) > 60:
        shape = shape[1:]

    def operand(dtype, start=1):
        s = tuple(1 if rng.integers(0, 5) == 0 else n for n in shape)
        s = s[int(rng.integers(0, len(s) + 1)) if rng.integers(0, 4) == 0 else 0 :]
        x = relayout(rng, values(dtype, s, start))
        if x.ndim > 1 and rng.integers(0, 3) == 0:
            x = x.transpose(np.argsort(rng.permutation(x.ndim)))
            x = x.reshape(-1).reshape(s) if rng.integers(0, 2) else x.copy("K").reshape(s, order="A")
        return x

    dtype = pick(rng, SOME[:-4] + VALUES)
    other = pick(rng, VALUES) if dtype in VALUES and rng.integers(0, 2) else dtype
    g.call("where", operand(pick(rng, ["?", "?", "i4", ">f4"])), operand(dtype), operand(other, 60))
n = 9000
g.call("where", odd, 1, 2)
g.call("where", np.arange(n) % 7 < 3, np.arange(n, dtype="i2"), np.arange(n, dtype="i1"))
g.call("where", np.arange(n) % 5, np.float64(np.arange(n) // 100), np.float32(3))
g.save()

# --- diagonal ---------------------------------------------------------------------------------------

g = Cases("core", "diagonal", duplicates="skip")
for shape in ((3, 3), (2, 4), (4, 2), (2, 3, 4), (0, 3), (3, 0), (2, 0, 3), (1, 1), (3,), ()):
    for x in layouts(values("i2", shape)):
        for offset in (0, 1, -1, 2, 3, 4, -3, 7, -(2**30)):
            g.call("diagonal", x, offset)
        for axis1, axis2 in ((1, 0), (0, 2), (2, 1), (-1, 0), (0, 0), (-1, 1), (5, 0), (0, -4), (-7, 9)):
            for offset in (0, 1, -2):
                g.call("diagonal", x, offset, axis1, axis2)
for dtype in SOME:
    g.call("diagonal", values(dtype, (3, 4)))
g.save()

# --- ravel_multi_index, unravel_index ------------------------------------------------------------------

g = Cases("core", "multi_index", duplicates="skip")
rng = g.rng


def ravel(index, dims, **kwargs):
    g.call("ravel_multi_index", index, dims, **kwargs)


def unravel(index, shape, **kwargs):
    g.call("unravel_index", index, shape, **kwargs)


for dtype in INTEGERS + [np.dtype(c) for c in ("?", ">i4", "f8", "O", "M8[s]", "S1")]:
    i, j = values(dtype, 3, 0), values(dtype, 3, 0)[::-1]
    ravel((i, j), (3, 3))
    unravel(i, (2, 2))
    unravel(i.reshape(3, 1), (2, 2), order="F")
for index, dims in (
    (([3, 6, 6], [4, 5, 1]), (7, 6)),
    ([[3, 6, 6], [4, 5, 1]], (7, 6)),
    ((3, 1, 4, 1), (6, 7, 8, 9)),
    ((3, 1), (6, 7, 8)),
    (([3, 7], [0, 0]), (7, 6)),
    (([-1], [0]), (7, 6)),
    (([1, 2], [1, 2, 3]), (7, 6)),
    (([[1], [2]], [1, 2, 3]), (7, 6)),
    ((), ()),
    ((np.zeros(0, int), np.zeros(0, int)), (0, 6)),
    ((np.zeros(1, int), 0), (0, 6)),
    ((np.zeros((0, 2), int), np.zeros(2, int)), (7, 6)),
    (([1.0], [2.0]), (7, 6)),
    ((1.5, 2), (7, 6)),
    ((True, False), (7, 6)),
    (("a", 1), (7, 6)),
    ((2**63, 1), (7, 6)),
    ((0, 0), (2**32, 2**32)),
    ((0, 0), (2**31, 2**32)),
    ((0, 0), (2**31, 2**31)),
    ((1, 2), (2**31, 2**31)),
    ([3], 7),
    ([3, 4], 7),
    (np.array([3, 4]), (7, 6)),
    (np.array([[3, 4], [1, 2]]), (7, 6)),
    ((0,) * 64, (1,) * 64),
    ((0,) * 63, (1,) * 63),
    ((0,) * 32, (4,) * 32),
    ((3,) * 31, (4,) * 31),
):
    for order in ("C", "F", "A", "K"):
        ravel(index, dims, order=order)
    for mode in MODES + ["foo"] * (type(dims) is int or len(dims) < 64) + [("wrap", "clip"), ("wrap",), ["raise", "wrap"], ("clip", "raise", "wrap")]:
        ravel(index, dims, mode=mode)
ravel((1, 2), (7, 6), mode=("wrap", "oops"))
for index in (22, [22, 41, 37], [], [[0, 1], [2, 3]], np.array([], int), 99, -1, [1, 99], [1.5], 1.5, "a", True, None, np.array([[1, 2, 3], [4, 5, 6]], order="F"), np.arange(12).reshape(3, 4)[::-1, ::2], np.arange(8).reshape(2, 2, 2).transpose(2, 0, 1), np.uint64(7), 2**63, [2**63], np.zeros((0, 3), int)):
    for shape in ((7, 6), (6,), (), 50, (2, 3, 4, 2), (0, 3), (1, 1), (2**32, 2**32), (2**40, 2), (2**62, 1)):
        for order in ("C", "F"):
            unravel(index, shape, order=order)
    unravel(index, (7, 6), order="A")
unravel([1, 2], (1,) * 63)
unravel([0, 0], (1,) * 64)
unravel([0, 0], (1,) * 65)
unravel(np.zeros((1,) * 40, int), (1,) * 63)
for _ in range(400):
    dims = tuple(int(n) for n in rng.integers(1, 6, rng.integers(1, 5)))
    shape = tuple(int(n) for n in rng.integers(1, 4, rng.integers(0, 4)))
    arrays = tuple(
        positions(rng, n, tuple(1 if rng.integers(0, 4) == 0 else k for k in shape), 0.1) for n in dims
    )
    mode = pick(rng, MODES + [tuple(pick(rng, MODES) for _ in dims)] * 3)
    ravel(arrays, dims, mode=mode, order=pick(rng, ["C", "F"]))
    size = int(np.prod(dims))
    index = np.abs(positions(rng, size, shape, 0.1).astype("l")).astype(pick(rng, INTEGERS[2:]))
    unravel(relayout(rng, index), dims, order=pick(rng, ["C", "F"]))
g.save()
