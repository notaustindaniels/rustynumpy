"""Golden cases for insert, delete, trim_zeros, flip, rot90, roll, take_along_axis and
put_along_axis."""

import golden
from golden import *  # must come before numpy
import numpy as np
from random_index import INTEGERS, TYPES, VALUES, pick, positions, relayout, values
from random_views import random_view

S = np.s_
SOME = [np.dtype(c) for c in ("?", "i1", "u2", "f4", "i8", "f8", "c8", ">i4", "S3", "U3", "M8[s]")]
SOME += [np.dtype("i4,f8"), np.dtype("O"), StringDType()]


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


# --- insert and delete --------------------------------------------------------------------

g = Cases("core", "manip_insert", duplicates="skip")
rng = g.rng
OBJECTS = [
    0, 1, -1, 2, 3, -3, 5, -6, 6, 100, -100,
    [0], [1], [-1], [5], [6], [-7], [1, 1], [0, 3], [3, 0], [-1, 1], [2, 2, 2, 0], [1, 9], [-9, 1], [], [0, 1, 2],
    np.array(1), np.array([1]), np.array([], int), np.array([], float), np.array([], "u1"), np.array(-2), np.array(77), np.array([77]),
    np.array([[1]]), np.array([[0, 1]]), np.array([[0], [1]]), np.int8(1), np.uint8(2), np.uint64(1), np.uint64(2**63), np.array([2**64 - 1], "u8"),
    S[:], S[1:], S[:2], S[::2], S[::-1], S[4:1:-2], S[1:4:3], S[3:3], S[-2:], S[1:2], S[10:20], S[::7], S[::-7], S[::-(2**62)], S[2::2**62], S[::0],
    np.array([True, False, False, True, False]), np.array([False, True, False, False, False]), np.zeros(5, bool), np.ones(5, bool), np.array([True]), np.array([True, False]),
    np.array([False] * 7 + [True]), np.array(True), np.array([[True, False]]),
    np.array([1.0]), np.array(1.0), np.array([9.5]), np.array([9.0]), np.array(9.0), np.array([-1e20]), np.array([0.0, 1.0]), np.array([1j]), np.array(["a"]), np.array(["a", "b"]),
    np.array([1], "m8[s]"), np.array([1, 2], "m8[s]"), np.array([1], "M8[s]"), np.array([1, 0], "M8[s]"), None, Ellipsis, np.array([b"1"]),
]
for shape in ((5,), (5, 3), (3, 5), ()):
    x = values("i4", shape)
    for obj in OBJECTS:
        for axis in (None, 0, 1, -1):
            g.call("delete", x, obj, axis=axis)
            g.call("insert", x, obj, 9, axis=axis)
        g.call("insert", x, obj, [7, 8, 9], axis=None)
        g.call("insert", x, obj, [[7], [8], [9]], axis=1)
        g.call("insert", x, obj, np.array([[7.5, 8.5, 9.5]]), axis=0)
for dtype in INTEGERS:
    for index in ([1, 2], [2, 1, 1], [0]):
        for n in (4, 120, 300):
            index = np.array(index, dtype)
            g.call("insert", np.arange(n, dtype="i2")[: n if n < 5 else None], index, 3)
            g.call("delete", np.arange(n, dtype="i2"), index)
for index in ([-1, 1], [-3, -3], [-1, -1, 2], [-5, 1], [1, -4]):
    for dtype in "bhilq":
        g.call("insert", np.arange(4), np.array(index, dtype), [7, 8, 9][: len(index)])
        g.call("insert", np.arange(4), np.array(index, dtype), [7, 8, 9])
for dtype in TYPES:
    x = values(dtype, (2, 3))
    for a in layouts(x):
        for obj in (1, [0, 1], [1], S[::2], np.array([True, False])):
            g.call("delete", a, obj, axis=0)
            g.call("insert", a, obj, values(dtype, 3, 60), axis=0)
        g.call("delete", a, S[1::2])
        g.call("delete", a, S[4:0:-2])
        g.call("insert", a, [2, 1], values(dtype, 2, 60))
    for v in (1, 2.5, "7", b"7", 1j, 300, -1, [1, 2.5], 2**70, None, True):
        g.call("insert", values(dtype, 3), 1, v)
        g.call("insert", values(dtype, 3), [1, 2], v)
    for source in ("i1", "i8", "f8", "c16", "S2", "M8[D]", "?"):
        g.call("insert", values(dtype, 3), 1, values(source, 2))
        g.call("insert", values(dtype, 3), [0, 1], values(source, 2))
x = np.array([[1, 1], [2, 2], [3, 3]])
for obj in (1, [1], [1, 2], S[1:2], S[:2]):
    for v in (np.arange(3), [1, 2, 3], [[1], [2], [3]], [[1, 2, 3]], np.arange(6).reshape(3, 2), np.arange(6).reshape(2, 3), np.ones((2, 3, 2)), np.ones((1, 1, 1)), [], np.zeros((3, 0)), np.arange(2)):
        for axis in (0, 1, None):
            g.call("insert", x, obj, v, axis=axis)
cube = values("i2", (2, 3, 4))
for axis in (0, 1, 2, -1, -3, 3):
    for obj in (0, -1, [0], [0, 1], S[::2]):
        g.call("delete", cube, obj, axis=axis)
        g.call("insert", cube, obj, 5, axis=axis)
        for shape in ((2, 3), (3, 4), (2, 4), (1, 1, 1), (2, 1, 1), (1, 3, 1), (4,), (2,), (3,)):
            g.call("insert", cube, obj, values("i2", shape, 50), axis=axis)
            if rng.integers(0, 2):
                g.call("insert", np.asfortranarray(cube), obj, values("i2", shape, 50), axis=axis)
pairs = np.array([(1, "a"), (2, "b"), (3, "c")], dtype="i4,U1")
g.call("insert", pairs, [0, 2], np.array((9, "z"), "i4,U1"))
g.call("delete", pairs, [0, 2])
for x in (np.zeros(0), np.zeros((0, 3)), np.zeros((3, 0))):
    for obj in (0, -1, 1, [], [0], [0, 0], S[:], np.zeros(0, bool)):
        for axis in (None, 0, 1):
            g.call("delete", x, obj, axis=axis)
            g.call("insert", x, obj, 1, axis=axis)
g.call("delete", np.arange(3), 0, axis=(0,))
g.call("insert", np.arange(3), 0, 0, axis=(0,))
# How arrays look in messages.
for n in (4, 11, 12, 13, 24, 25, 1000, 1001, 1200):
    mask = np.zeros(n, bool)
    mask[-1] = True
    g.call("insert", np.arange(2), mask, 1)
for v in (1e-5, 0.25, 1e-4, 99999999.0, 1e8, 123456789.123, 1.23456789012, 5.5, 1e100, -1e-300, float("inf"), float("nan"), -0.1, 1e16, 2.0**24, 65504.0):
    for dtype in ("f2", "f4", "f8"):
        g.call("insert", np.zeros(0), np.array([v], dtype), 1)
        g.call("insert", np.zeros(0), np.array(v, dtype), 1)
        g.call("insert", np.zeros(0), np.dtype(dtype).type(v), 1)
for _ in range(900):
    a = random_view(rng, pick(rng, VALUES[1:]), 3, 200)
    axis = pick(rng, [None, *range(-a.ndim, a.ndim)])
    n = a.size if axis is None else a.shape[axis]
    kind = rng.integers(0, 4)
    if kind == 0:
        obj = int(rng.integers(-n, n)) if n else 0
    elif kind == 1:
        ends = [None if rng.integers(0, 3) == 0 else int(i) for i in rng.integers(-n - 1, n + 2, 2)]
        obj = slice(*ends, pick(rng, [None, 1, 2, 3, -1, -2, -3]))
    elif kind == 2:
        obj = rng.integers(0, 2, n).astype(bool)
    else:
        obj = positions(rng, n, (int(rng.integers(0, 5)),))
    g.call("delete", a, obj, axis=axis)
    shape = list(a.shape) if axis is not None else [1]
    if axis is not None:
        shape[axis] = 1
        if rng.integers(0, 2):
            shape = shape[int(rng.integers(0, a.ndim)):]
    g.call("insert", a, obj, values(pick(rng, VALUES[1:]), tuple(shape), 30), axis=axis)
g.save()

# --- flip, rot90, roll, trim_zeros --------------------------------------------------------

g = Cases("core", "manip_flip", duplicates="skip")
rng = g.rng
for shape in ((), (3,), (2, 3), (2, 3, 4), (0,), (2, 0), (1, 2, 1, 2)):
    x = values("i2", shape)
    for a in layouts(x):
        for name in ("flip", "fliplr", "flipud", "rot90"):
            g.call(name, a)
        for axis in (None, 0, 1, -1, 2, -4, (), (0,), (0, 1), (1, -1), (0, 0), (2, 0), (0, 5)):
            g.call("flip", a, axis)
    for k in (0, 1, 2, 3, 4, -1, -2, -3, 7, 10**9 + 1):
        for axes in ((0, 1), (1, 0), (-1, 0), (0, -1), (1, 2), (0, 2), (-1, -2), (2, 1)):
            g.call("rot90", x, k=k, axes=axes)
    for axes in ((0,), (0, 1, 2), (), (0, 0), (0, 3), (-4, 0), (0, -2), (5, 6), [0, 1], (1, -1), (-9, 1)):
        g.call("rot90", x, axes=axes)
for dtype in TYPES:
    x = values(dtype, (2, 3))
    for name in ("flip", "fliplr", "flipud", "rot90"):
        g.call(name, x)
    for a in layouts(x):
        g.call("roll", a, 1)
        g.call("roll", a, (1, 2), axis=(0, 1))
        g.call("roll", a, 0, axis=1)
for shape in ((), (5,), (2, 3), (2, 3, 4), (0,), (2, 0), (1, 1)):
    x = values("i2", shape)
    for shift in (
        0, 1, -1, 2, 7, -8, 2**100, -(2**100), 2**63, 2**62, True, 1.7, -1.2, float("nan"), float("inf"), 2 + 1j, None,
        (1, 2), (1,), (1, -1, 2), [3, 1], [[1, 2]], [], np.array([1, 2], "u1"), np.array(2**63, "u8"), np.array([1.5, 2.5], "f4"), np.int8(-1), "1", "x", "é", ["2", "1"], b"3", b"q",
        (2**70, 1), [2**64, -(2**64)], [[2**64]], [2**63, 2**63 - 1],
    ):
        for axis in (None, 0, 1, -1, (0, 1), (1, 0), (0, 0), (0, 1, 1), (0,), (), (1, -1), 3, (0, 3)):
            if axis in ((), (0,), 3) and isinstance(shift, (str, bytes, float, complex)):
                continue
            g.call("roll", x, shift, axis=axis)
for _ in range(400):
    a = random_view(rng, pick(rng, VALUES[1:]), 4, 300)
    if rng.integers(0, 4) == 0:
        g.call("roll", a, int(rng.integers(-9, 10)))
    elif a.ndim:
        n = int(rng.integers(1, 4))
        axis = tuple(int(i) for i in rng.integers(-a.ndim, a.ndim, n))
        g.call("roll", a, tuple(int(i) for i in rng.integers(-5, 6, n)), axis=axis)
    g.call("flip", a)
    if a.ndim > 1:
        i, j = (int(i) for i in rng.permutation(a.ndim)[:2])
        g.call("rot90", a, k=int(rng.integers(-4, 5)), axes=(i, j - a.ndim if rng.integers(0, 2) else j))

inner = np.array([0, 0, 1, 0, 2, 3, 0])
grid = np.zeros((4, 5), int)
grid[1, 2] = grid[2, 1] = 3
hyper = np.zeros((2, 5, 6, 7), "i1")
hyper[0, 1, 2, 3] = hyper[1, 3, 4, 3] = 1
TRIMS = ["fb", "bf", "f", "b", "FB", "F", "Bf"]
for x in (inner, inner * 1j, inner.astype(bool), grid, hyper, grid[:, :, None], np.zeros(8, "?"), np.zeros((3, 2)), np.zeros(0), np.zeros((0, 3)), np.array(0), np.array(4), np.array([np.nan, 0.0]), np.array([0, 5]), np.ones(3)):
    for trim in TRIMS:
        g.call("trim_zeros", x, trim=trim)
        for axis in (0, -1, 1, (), (0,), (0, 1), (0, 0), 3):
            g.call("trim_zeros", x, trim=trim, axis=axis)
    for trim in ("", "x", "ff", "fbf", "it's", "BB", "İ"):
        g.call("trim_zeros", x, trim=trim)
for a in layouts(grid):
    g.call("trim_zeros", a)
for x in (
    np.array([0, 0, 1, 0, 2, 3, 0], "O"), np.array([None, 0, 1, None], "O"), np.array([0, None, 0], "O"), np.array(["", "a", "b", ""]), np.array(["", "a", ""], StringDType()),
    np.array([b"", b"x"]), np.array([0, 1, 0], "m8[s]"), np.array([0, 1, 0], "M8[s]"), np.array([(0, 0), (1, 0), (0, 0)], "i1,i1"), np.array([2**62, 0, 2**63 - 1, 0], "u8"),
):
    for trim in ("fb", "f", "b"):
        g.call("trim_zeros", x, trim=trim)
for _ in range(150):
    a = random_view(rng, pick(rng, [np.dtype(c) for c in "?bhfd"]), 3, 60)
    x = a * (rng.random(a.shape) < 0.25).astype(a.dtype)
    x = np.asarray(x)
    axis = pick(rng, [None, *range(-x.ndim, x.ndim)])
    g.call("trim_zeros", relayout(rng, x), trim=pick(rng, TRIMS), axis=axis)
g.save()

# --- take_along_axis and put_along_axis ---------------------------------------------------

g = Cases("core", "manip_along_axis", duplicates="skip")
rng = g.rng


def put(a, indices, v, axis):
    g.call("put_along_axis", a, indices, v, axis, mutates=0)


for dtype in TYPES:
    x = values(dtype, (3, 4))
    for a in layouts(x):
        g.call("take_along_axis", a, np.array([[2, 0], [1, 1], [-1, -4]]), axis=1)
        g.call("take_along_axis", a, np.array([[2, 0, 0, 1]]), axis=0)
        g.call("take_along_axis", a, np.array([11, 0, -1]), axis=None)
    for a in layouts(x, skip=("broadcast",)):
        b = a.copy("K") if a.flags.writeable else a
        put(b, np.array([[2, 0], [1, 1], [-1, -4]]), values(dtype, (3, 2), 60), 1)
        put(a.copy("K") if a.flags.writeable else a, np.array([[2, 0, 0, 1]]), values(dtype, (), 60), 0)
    put(x.copy(), np.array([11, 0, -1]), values(dtype, 3, 60), None)
for dtype in INTEGERS + [np.dtype(c) for c in ("?", "f8", "m8[s]", "M8[s]", "S1", "O", ">i4")]:
    index = values(dtype, (3, 1)) if dtype != "S1" else np.array([[b"1"]] * 3)
    g.call("take_along_axis", np.arange(12).reshape(3, 4), index, axis=1)
    put(np.arange(12).reshape(3, 4), index, 7, 1)
x = np.arange(60).reshape(3, 4, 5)
for indices in (
    np.zeros((3, 4, 1), int), np.zeros((1, 4, 1), int), np.zeros((3, 1, 5), int), np.zeros((1, 1, 1), int), np.zeros((3, 4), int), np.zeros((2, 4, 5), int), np.full((3, 4, 1), 7),
    np.zeros((3, 4, 0), int), np.zeros((3, 0, 5), int), np.zeros(3, int), np.array(1), np.full((3, 4, 1), -5), np.ones(1), np.ones((3, 4, 1)),
):
    for axis in (0, 1, 2, -1, -2, None, 3, -4, (0,)):
        g.call("take_along_axis", x, indices, axis=axis)
        put(x.copy(), indices, 99, axis)
        put(np.asfortranarray(x), indices, -1, axis)
for v in (1.5, [1, 2], [[1], [2], [3]], 1j, np.array([1.5, 2.5]), [1, 2, 3], "5", "x", 2**70, np.array([300, 400]), None):
    put(np.arange(12, dtype="i2").reshape(3, 4), np.array([[0, 1], [1, 2], [2, 3]]), v, 1)
g.call("take_along_axis", np.array(5), np.array([0, 0]), axis=None)
g.call("take_along_axis", np.array(5), np.array(0), axis=0)
g.call("take_along_axis", np.zeros((0, 2)), np.zeros((0, 1), int), axis=1)
g.call("take_along_axis", np.zeros((2, 0)), np.zeros((2, 1), int), axis=1)
g.call("take_along_axis", np.arange(6).reshape(2, 3), np.array([[0, 1]]))
for _ in range(400):
    a = random_view(rng, pick(rng, VALUES[1:]), 3, 200)
    if a.ndim == 0:
        continue
    axis = int(rng.integers(-a.ndim, a.ndim))
    shape = [1 if rng.integers(0, 5) == 0 else n for n in a.shape]
    shape[axis] = int(rng.integers(0, 4))
    indices = positions(rng, a.shape[axis], tuple(shape))
    g.call("take_along_axis", a, indices, axis=axis)
    b = a.copy()
    put(b, indices, values(pick(rng, VALUES[1:]), tuple(shape[int(rng.integers(0, a.ndim)):]), 30), axis)
g.save()
