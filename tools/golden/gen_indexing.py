"""Golden cases for indexing with arrays and masks: `a[index]` and `a[index] = value`."""

import itertools

import golden
from golden import *  # must come before numpy
import numpy as np
from random_index import TYPES, VALUES, pick, random_index, relayout, values
from random_views import random_view

S = np.s_


class Cases(Golden):
    def get(self, a, index):
        return self.case("getitem", lambda a, index: a[index], a, index)

    def set(self, a, index, value):
        def fn(a, index, value):
            a[index] = value

        self.case("setitem", fn, a, index, value, mutates=0)


# --- every combination of kinds of entries (TestMultiIndexingAutomated) ------------

g = Cases("core", "indexing_combinations", duplicates="skip")
SKIP = "skip"
a = np.arange(3 * 5 * 6, dtype="B").reshape(3, 1, 5, 6)
b = np.empty((3, 0, 5, 6), "B")
entries = [
    SKIP,
    Ellipsis,
    0,
    np.array([True, False, False]),
    np.array([[True, False], [False, True]]),
    np.array([[[False, False], [False, False]]]),
    slice(-5, 5, 2),
    slice(1, 1, 100),
    slice(4, -1, -2),
    slice(None, None, -3),
    np.empty((0, 1, 1), dtype=np.intp),
    np.array([0, 1, -2]),
    np.array([[2], [0], [1]]),
    np.array([[0, -1], [0, 1]], dtype=np.dtype("intp").newbyteorder()),
    np.array([2, -1], dtype=np.int8),
    np.zeros([1] * 31, dtype=int),
    np.array([0.0, 1.0]),
]
simple = [Ellipsis, None, -1, np.array([1]), np.array([True]), SKIP]
fill = [slice(None), 0]


def check(x, index):
    g.get(x, index)
    try:
        count = x[index].size
    except IndexError:
        g.set(x.copy(), index, 7)
        return
    g.set(x.copy(), index, 7)
    if count:
        shape = x[index].shape
        g.set(x.copy(), index, (100 + np.arange(count) % 150).astype("B").reshape(shape))
        g.set(x.copy(), index, np.array([[3]], "l"))


for place in (0, 2, 3):
    choices = [fill, entries, fill, fill]
    choices[place] = simple
    for index in itertools.product(*choices):
        index = tuple(i for i in index if not (isinstance(i, str) and i == SKIP))
        check(a, index)
        check(b, index)
for x in (a, b):
    check(x, (0, 0, 0, 0))
    check(x, (0, 0, 0, 0, 0))
    check(x, (0, 0, np.array([1]), 0, 0))
    for mask in (np.zeros_like(x, bool), np.zeros_like(x, bool)[..., 0], np.zeros_like(x, bool)[None]):
        check(x, (mask,))
        check(x, mask)
line = np.arange(10, dtype="B")
for index in entries[1:]:
    check(line, index)
    check(line, (index,))
records = np.zeros(2, "i4,f8")
for index in ([0, 1], [0, 7], ([0, 1], S[:]), ([0, 1], [0, 1]), ([0, 7], S[:]), S[:]):
    g.set(np.zeros((2, 2)), index, records)
    g.set(np.zeros((2, 2), "i4,f8,i2"), index, records)
for index in ([True, True], np.ones((2, 2), bool), (True, S[:])):
    g.set(np.zeros((2, 2)), index, records[:1])
g.save()

# --- random ------------------------------------------------------------------------

g = Cases("core", "indexing_random", duplicates="skip")
rng = g.rng


def attempt(call, *args):
    try:
        call(*args)
    except golden.Unencodable:
        pass


for turn in range(5200):
    dtype = pick(rng, VALUES if turn % 2 else TYPES)
    if turn % 3:
        shape = tuple(int(n) for n in rng.choice([1, 2, 3, 4, 5], size=rng.integers(0, 6)))
        if rng.integers(0, 12) == 0 and shape:
            shape = shape[:-1] + (0,)
        while np.prod(shape) > 60:
            shape = shape[1:]
        x = relayout(rng, values(dtype, shape))
    elif dtype.kind in "SUTVOmM":
        continue
    else:
        x = random_view(rng, dtype, max_ndim=5, max_bytes=300)
    index = random_index(rng, x.shape)
    if len(index) == 1 and rng.integers(0, 2):
        index = index[0]
    if turn % 5 < 2:
        attempt(g.get, x, index)
        continue
    target = x.copy(order="K") if x.flags.writeable and 0 in x.strides else x
    try:
        part = target[index]
    except IndexError:
        attempt(g.set, target, index, 1)
        continue
    # Values of the right shape or of one that is broadcast, sometimes of another dtype.
    shape = np.shape(part)
    if len(shape) and rng.integers(0, 2):
        shape = tuple(1 if rng.integers(0, 3) == 0 else n for n in shape)
        shape = shape[int(rng.integers(0, len(shape) + 1)) if rng.integers(0, 2) else 0 :]
    elif rng.integers(0, 6) == 0:
        shape = (1,) * int(rng.integers(1, 3)) + shape
    if rng.integers(0, 25) == 0:
        shape = shape + (7,)
    plain = target.dtype.char in "?bBhHiIlLqQefdFD"
    source = pick(rng, VALUES) if plain and rng.integers(0, 3) == 0 else target.dtype
    if source.kind == "c" and target.dtype.kind != "c":
        source = np.dtype("d")
    if np.prod(shape) > 4000:
        continue
    value = relayout(rng, values(source, shape, 60))
    if plain and rng.integers(0, 5) == 0:
        value = pick(rng, [0, 1, 7, 1.5, True, [[3]]])
    attempt(g.set, target, index, value)
records = np.zeros(2, "i4,f8")
for index in ([0, 1], [0, 7], ([0, 1], S[:]), ([0, 1], [0, 1]), ([0, 7], S[:]), S[:]):
    g.set(np.zeros((2, 2)), index, records)
    g.set(np.zeros((2, 2), "i4,f8,i2"), index, records)
for index in ([True, True], np.ones((2, 2), bool), (True, S[:])):
    g.set(np.zeros((2, 2)), index, records[:1])
g.save()

# --- special cases -------------------------------------------------------------------

g = Cases("core", "indexing", duplicates="skip")
rng = g.rng

# Every dtype and layout with the short cuts for a single index array or mask.
for dtype in TYPES:
    lines = values(dtype, 12)
    grid = values(dtype, (4, 5))
    flags = np.arange(12) % 3 != 1
    for x in layouts(lines, skip=("readonly",) if dtype.kind == "O" else ()):
        g.get(x, np.array([3, -1, 0, 3, 11]))
        g.get(x, np.array([3, -1, 0], ">i4"))
        g.get(x, np.array([[3, -1], [0, 3]], order="F"))
        g.get(x, flags)
        for value in (values(dtype, 3, 50), values(dtype, (), 60), values(dtype, 1, 70)):
            g.set(x.copy("K"), np.array([3, -1, 3]), value)
        for value in (values(dtype, 8, 50), values(dtype, (), 60), values(dtype, 1, 70)):
            g.set(x.copy("K"), flags, value)
        g.set(x.copy("K"), flags, values(dtype, 5, 50))
        g.set(x.copy("K"), np.array([1, 2]), values(dtype, 5, 50))
    for x in layouts(grid, skip=("readonly", "broadcast")):
        g.get(x, np.array([1, 3]))
        g.get(x, (S[:], np.array([1, 3, -1])))
        g.get(x, (np.array([[0], [1]]), np.array([1, 3])))
        g.get(x, np.arange(20).reshape(4, 5) % 3 == 0)
        g.set(x.copy("K"), np.array([1, 3]), values(dtype, (2, 5), 50))
        g.set(x.copy("K"), (S[:], np.array([1, 3, -1])), values(dtype, (4, 3), 50))
        g.set(x.copy("K"), (np.array([[0], [1]]), np.array([1, 3])), values(dtype, 2, 50))
        g.set(x.copy("K"), np.arange(20).reshape(4, 5) % 3 == 0, values(dtype, 7, 50))
        g.set(x.copy("K"), (np.array([0, 2]), S[1:3]), values(dtype, (), 50))

# Index arrays of every dtype and layout.
x = np.arange(100, 112, dtype="i2")
for dtype in golden.ALL_DTYPES + golden.LONGDOUBLES:
    index = values(dtype, 3)
    g.get(x, index)
    g.get(x, (index,))
    g.get(x, index[:0])
    g.set(x.copy(), index, 1)
    if dtype.kind in "?biu":
        g.get(x, index[1])
    g.get(x, index[1:2].reshape(()))
    if dtype.char in "?bBhHiIlLqQ":
        for i in layouts(values(dtype, (3, 4)) if dtype.char != "?" else values(dtype, 12)):
            g.get(x, i)
            g.set(x.copy(), i, 5)
            g.set(x.copy(), i, np.arange(12).reshape(3, 4)) if i.ndim == 2 else None
for mask in layouts(np.arange(12).reshape(3, 4) % 5 < 2):
    for y in layouts(np.arange(12, dtype="f4").reshape(3, 4)):
        g.get(y, mask)
        g.set(y.copy("K"), mask, np.float64(2.5))
        if mask.sum() == 5:
            g.set(y.copy("K"), mask, np.arange(5))

# Lengths around those that are handled together.
for n in (1, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 200, 511, 512, 513, 1100):
    y = np.arange(n, dtype="u1") if n % 2 else np.arange(n, dtype="i2")
    for density in (0.02, 0.3, 0.7, 0.98, 1.0):
        mask = rng.random(n) < density
        g.get(y, mask)
        g.set(y.copy(), mask, 200 if n % 2 else 300)
        g.set(y.copy(), mask, np.full(mask.sum(), 9, y.dtype))
    index = rng.integers(-n, n, n)
    g.get(y, index)
    g.set(y.copy(), index, np.arange(n, dtype="u1"))
    for bad in (n, -n - 1):
        index[int(rng.integers(0, n))] = bad
        g.get(y, index)
        g.set(y.copy(), index, 3)

# Empty arrays, masks and indexes.
for shape in ((0,), (3, 0), (0, 3), (2, 0, 3), ()):
    y = np.zeros(shape, "i4")
    for index in (
        np.array([], int),
        np.array([0]),
        np.array([[]], int),
        np.zeros((0, 3), int),
        np.zeros(shape, bool),
        np.ones(shape, bool),
        (np.array([], int), S[:]),
        (S[:], np.array([], int)),
        (S[:], np.array([5])),
        (np.array([], int), np.array([7])),
        (np.zeros((0, 1), int), np.array([1, 9])),
        True,
        False,
        (True, None),
        (True, False),
        (False, ...),
        (np.array(True), np.array([0, 0])),
        (np.array(False), np.array([0])),
        (np.array(False), np.array([0, 0])),
        (),
        (...,),
        [],
        [[]],
        (np.array(0),),
        np.array([], "f8"),
        np.array([], "S1"),
    ):
        g.get(y, index)
        g.set(y.copy(), index, 1)
        g.set(y.copy(), index, np.ones(3))
        g.set(y.copy(), index, np.ones(0))

# Messages.
y = np.arange(24, dtype="i4").reshape(2, 3, 4)
one = np.array([1])
for index in (
    (one, one, one, one),
    (one, S[:], S[:], 0),
    (one, ..., ...),
    (..., one, ...),
    (np.array([0, 1]), np.array([0, 1, 1])),
    (np.array([[0], [1]]), S[:], np.array([[0, 1, 1]]), 0),
    (np.array([0, 1]), S[:], np.array([0, 1, 1])),
    (np.array([0, 1]), np.array([True, True, True])),
    np.ones(3, bool),
    np.ones((2, 2), bool),
    np.ones((2, 3, 4, 1), bool),
    (S[:], np.ones(2, bool)),
    (S[:], np.ones((3, 5), bool)),
    (0, np.ones((4, 3), bool)),
    np.array([2]),
    np.array([-3]),
    (S[:], np.array([3])),
    (..., np.array([4])),
    (..., np.array([-5]), 0),
    (0, np.array([0, 9]), 0),
    (one, 3),
    (one, 0, -5),
    np.array([1.0]),
    np.array(1.0),
    "f0",
    ["f0", "f1"],
    (one, "a"),
    np.array(["a"]),
    np.array([None]),
    np.array([1], "O"),
    np.array([1], "M8[s]"),
    np.array([2**63], "u8"),
    np.array(2**63, "u8"),
    np.uint64(2**63),
    np.zeros((1,) * 40, int),
    (True,) * 70,
    (np.array(True),) * 64,
    (np.array(True),) * 65,
    (None,) * 65,
    (one,) + (None,) * 62,
    (one,) + (None,) * 64,
    (np.zeros((1,) * 62, int), S[:], S[:]),
    (np.zeros((1,) * 63, int), S[:], S[:]),
    (np.zeros((1,) * 63, int), S[:], one),
):
    for z in (y, y[:, :, 0]):
        try:
            g.get(z, index)
            g.set(z.copy(), index, 1)
        except (golden.Unencodable, TypeError) as e:
            print("skipped", str(index)[:60], e)
for value in (np.ones(5), np.ones((2, 3)), np.ones((1, 2, 2)), np.ones((3, 1)), np.ones((1, 1, 4))):
    g.set(y.copy(), np.array([0, 1]), value)
    g.set(y.copy(), (S[:], np.array([0, 1])), value)
    g.set(y.copy(), (np.array([0, 1]), S[:], np.array([0, 1])), value)
    g.set(y.copy(), (np.array([[0, 1]]), 0, np.array([[0, 1]])), value)
    g.set(y.copy(), y % 2 == 0, value)
    g.set(y.copy(), (y % 2 == 0,), value)
    g.set(y.copy(), (np.array([True, False]),), value)
huge = np.lib.stride_tricks.as_strided(np.zeros(1, "u1"), (2**40,), (0,))
huge.flags.writeable = False
big = np.lib.stride_tricks.as_strided(np.zeros(1, "u1"), (1, 2**40), (0, 0))
zeros = np.lib.stride_tricks.as_strided(np.zeros(1, "l"), (2**30,), (0,))
g.get(big, zeros)
frozen = np.arange(5)
frozen.flags.writeable = False
for index in (one, frozen > 2, np.array([9]), np.array([1.5]), (one, one), [1], np.ones(4, bool)):
    g.set(frozen, index, 1)
    g.set(frozen, index, [1, 2])

# Values: conversions, numbers that do not fit, lists.
for dtype in ("i1", "u1", "i8", "f4", "c8", "?", "S3", "U3", "O", "M8[s]", "i4,f4", "i2,O"):
    z = values(dtype, 5)
    for index in (np.array([0, 2]), np.array([True, False, True, False, False]), (one, None)):
        for value in (1, 300, -1, 2**70, 1.5, 1e300, 1j, "7", "abcdef", b"1", None, [1, 2], (3, 4)):
            if value is None and dtype != "O":
                continue
            try:
                g.set(z.copy(), index, value)
            except (golden.Unencodable, TypeError) as e:
                print("skipped", dtype, value, e)
        for value in (np.array([1.5, np.nan]), np.array([300, -1]), np.array([1 + 2j, 3]), np.array(["5", "6"])):
            g.set(z.copy(), index, value)
        g.set(z.copy(), index, [1, 2, 3])
        g.set(z.copy(), index, [[1, 2]])
        g.set(z.copy(), index, [[1, 2], [3]])

# The same memory on both sides.
for dtype in ("i4", "S3", "O", ">i2", "i4,f8"):
    z = values(dtype, 8)
    for order in ([1, 2, 3, 4], [4, 3, 2, 1], [0, 0, 7, 7]):
        g.set(z, np.array(order), z[:4])
        g.set(z, np.array(order), z[4:])
        g.set(z, np.array(order), z[::-2])
        g.set(z, (np.array(order),), z[3])
z = np.arange(8)
for index in (z, z[::-1], z[4:], (z[:4],), z[:4].reshape(2, 2)):
    g.set(z, index, 3)
    g.set(z, index, np.arange(100, 100 + len(np.ravel(index[0] if type(index) is tuple else index))).reshape(np.shape(index[0] if type(index) is tuple else index)))
    g.set(z, index, z[:1])
z = np.arange(16).reshape(4, 4)
g.set(z, (z[0], S[:]), z.T)
g.set(z, (S[:], z[0]), z.T)
g.set(z, (z[0], z[0, ::-1]), z[2])
g.set(z, np.array([0, 1]), z[1:3])
g.set(z, (S[:], np.array([0, 1])), z[:, 1:3])

# Repeated positions: the last value wins.
g.set(np.zeros(3, "i4"), np.array([0, 1, 0, 1, 0]), np.arange(5))
g.set(np.zeros((3, 2), "i4"), np.array([0, 1, 0, 1, 0]), np.arange(10).reshape(5, 2))
g.set(np.zeros((3, 2), "i4"), (np.array([[0, 1], [0, 1]]), 0), np.arange(4).reshape(2, 2))
g.set(np.zeros((3, 2), "i4"), (np.array([[0, 1], [0, 1]], order="F"), 0), np.arange(4).reshape(2, 2))
g.set(np.zeros(5, "i4"), np.zeros((3, 4), int), np.arange(12).reshape(3, 4))
g.set(np.zeros(5, "i4"), np.zeros((3, 4), int, order="F"), np.arange(12).reshape(3, 4))
g.set(np.zeros(5, "i4"), np.zeros((3, 4), int, order="F"), np.arange(12).reshape(3, 4, order="F"))
g.set(np.zeros(5, "i4"), np.zeros((3, 4), int), np.arange(12).reshape(3, 4, order="F"))
g.set(np.zeros(5, "i4"), np.zeros(4, int)[::-1], np.arange(4))
g.set(np.zeros((2, 5), "i4"), (np.zeros((3, 1), int), np.zeros((1, 4), int)), np.arange(12).reshape(3, 4))

# Fields.
records = values("i4,f8,O", 4)
plain = values("i4,f8,S3", (2, 2))
for r in (records, plain):
    for index in ("f0", "f1", "nope", ["f0", "f2"], ["f2", "f0"], ["f0", "f0"], ["f0", "nope"], []):
        g.get(r, index)
        g.set(r.copy(), index, 3)
    g.get(r, np.array([1, 0]))
    g.get(r, 0)
    g.get(r, (0, "f0"))
g.set(plain.copy(), ["f0", "f1"], (5, 6))
g.set(plain.copy(), ["f0", "f1"], values("i4,f4", (2, 2), 9))

# Fields that were left out stay as they are.
other = values("i4,f8,S3", (2, 2), 40)[["f0", "f2"]]
part = plain[["f0", "f2"]]
for index, value in (
    (np.array([0]), other[1:]),
    (np.array([0]), other[0, 0]),
    ((S[:], np.array([1, 0])), other),
    ((np.array([1, 0]), 1), other[0]),
    (np.array([[True, False], [True, True]]), other[0, 0]),
    (np.array([[True, False], [True, True]]), other.ravel()[1:]),
    (0, other[1]),
    ((0, 0), other[1, 1]),
):
    g.set(part, index, value)
g.set(part[0], np.array([1, 0]), other[1])
g.set(part, ..., other)

# What comes out keeps the order of the index arrays, and has no gaps.
z = np.arange(120, dtype="i2").reshape(2, 3, 4, 5)
i, j = np.array([[0, 1, 0], [1, 0, 1]]), np.array([[2, 1, 0], [0, 1, 2]])
for x in (z, z.copy("F"), z.transpose(2, 0, 3, 1).copy().transpose(1, 3, 0, 2), z[:, :, ::-1]):
    for m, n in ((i, j), (i.copy("F"), j.copy("F")), (i, j.copy("F")), (i.T, j.T), (i[:1], j), (i[..., :1], j)):
        g.get(x, (m, n))
        g.get(x, (m, S[:], n))
        g.get(x, (S[:], n, m))
        g.get(x, (S[:], n, S[:], m))
        g.get(x, (m, S[:], S[:], n))
        g.get(x, (..., n, 1))
        g.get(x, (1, ..., n))
        g.get(x, (None, m, 0, None, n))
        g.get(x, (m, None, n))
        g.get(x, (m, 0, n, 0))

# From NumPy's tests.
line = np.arange(10.0)
weird = np.broadcast_to(np.arange(10)[:, None, None, None], (10, 55, 4, 4))
g.get(line[:, None], (weird[:, :5], np.zeros(4, int)))
g.get(line, weird[:, ::11])
g.get(line, np.arange(10).reshape(5, 2).T)
g.get(line[:, None], (np.arange(10).reshape(5, 2).T, 0))
g.set(np.arange(6), np.arange(6).reshape(2, 1, 3)[:, :, 0], -1)
g.set(np.zeros((4, 4))[::-1, ::-1], (S[:], [0, 1, 2, 3]), 10)
for ndim in (1, 64):
    for count in (64, 80):
        for index in (True, False, np.array([0])):
            g.get(np.ones((1,) * ndim), (index,) * count)
            g.set(np.ones((1,) * ndim), (index,) * count, 1.0)
for index in (S[...], [0, 1, 2], (S[:], [0, 1]), ([[0], [1], [2]], [0, 1]), S[:, 0:2], ([0, 1, 2],)):
    for shape in ((1, 3, 2), (1, 1, 1, 2), (2, 3, 2), (1, 2), (3, 0), (3, 1), (2, 1)):
        g.set(np.zeros((3, 2)), index, np.ones(shape))
for index in ((..., [1, 2], S[:]), ([0, 1], ..., 0), (..., [1, 2], [1, 2])):
    g.set(np.zeros((3, 4, 2, 3, 2), "i1"), index, np.zeros((100, 100), "i1"))
flags = np.zeros((8, 63), bool)
flags[0, 1] = True
for index in (flags, ([0], [1]), (S[:], [1, 1]), 0):
    for value in (np.array([2 + 1j]), np.array(1j), 1j, [1j]):
        g.set(np.zeros((8, 63), "f4"), index, value)
        g.set(np.zeros((8, 63), "i2"), index, value)
objects = np.arange(5).astype(object)
for index in (S[:3], [0, 1, 2], (None, [0, 1, 2]), [True, True, True, False, False]):
    g.set(objects.copy(), index, [1, (1, 2), 3])
    g.set(objects.copy(), index, (1, 2))
    g.set(objects.copy(), index, [[1, 2, 3]])
g.set(objects.reshape(5, 1).copy(), (S[:3], [0]), [[1], [(1, 2)], [3]])
g.set(np.arange(5), [0, 2, 1], np.array(["2", "-1", "-3"]))
g.set(np.arange(5)[None, :].copy(), ([0], S[:3]), np.array([["2", "-3", "-1"]]))
g.set(np.arange(20000) % 100, np.arange(20000), np.where(np.arange(20000) == 9000, "x", "1"))
g.set(np.zeros(6), np.array([0, 9, 1]), [1, 2, "a"])
raw = np.arange(97, 161, dtype="i1")[1:-7]
for index in (np.arange(7), np.arange(7, dtype="i2"), np.arange(7) % 2 == 0, S[::2]):
    g.get(raw.view("S8"), index)
    g.set(raw.view("S8").copy(), index, np.array(b"b" * 8))
records = np.zeros(2, "i4,f8")
for index in ([0, 1], [0, 7], ([0, 1], S[:]), ([0, 1], [0, 1]), ([0, 7], S[:]), S[:]):
    g.set(np.zeros((2, 2)), index, records)
    g.set(np.zeros((2, 2), "i4,f8,i2"), index, records)
for index in ([True, True], np.ones((2, 2), bool), (True, S[:])):
    g.set(np.zeros((2, 2)), index, records[:1])
g.save()
