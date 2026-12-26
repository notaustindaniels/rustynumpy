"""Golden cases for joining, splitting and repeating arrays: the stack family, block, unstack,
the split family, tile and append."""

import golden
from golden import *  # must come before numpy
import numpy as np
from numpy._core import shape_base
from random_index import TYPES, VALUES, pick, relayout, values
from random_views import random_shape, random_view

SOME = [np.dtype(c) for c in ("?", "i1", "u2", "f4", "i8", "f8", "c8", ">i4", "S3", "U3", "M8[s]")]
SOME += [np.dtype("i4,f8"), np.dtype("O"), StringDType()]
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


# --- the stack family -------------------------------------------------------------------

g = Cases("core", "manip_stack", duplicates="skip")
rng = g.rng
JOINS = ["vstack", "hstack", "dstack", "column_stack"]
for name in JOINS:
    g.call(name, [])
    for shapes in (
        [()], [(), ()], [(3,)], [(3,), (3,)], [(3,), (2,)], [(1, 3), (2, 3)], [(2, 1), (2, 3)], [(3,), (2, 3)],
        [(3, 1), (3, 1)], [(2, 3, 4), (2, 3, 4)], [(2, 3, 4), (2, 5, 4)], [(2, 3), (2, 3, 1)], [(), (1,)], [(0,), (3,)],
        [(0, 3), (2, 3)], [(2,), (2, 2)], [(3,), (3, 2), (3,)], [(2,), ()], [(), (2, 2)], [(4,)] * 5,
    ):
        arrays = [values("i4", shape, 1 + 7 * i) for i, shape in enumerate(shapes)]
        g.call(name, arrays)
        g.call(name, tuple(np.asfortranarray(a) for a in arrays))
    for dtype in TYPES:
        g.call(name, [values(dtype, (2, 3)), values(dtype, (2, 3), 30)])
        g.call(name, [values(dtype, 2), values(dtype, 2, 30)])
    for a in VALUES:
        g.call(name, [values(a, 2), values(pick(rng, VALUES), 2)])
for name in ("vstack", "hstack"):
    a, b = np.array([1, 2, 3]), np.array([2.5, 3.5, 4.5])
    for casting in CASTINGS:
        for dtype in ("i4", "i8", "f4", "f8", "c16", "S3", ">f8"):
            g.call(name, [a, b], dtype=np.dtype(dtype), casting=casting)
        g.call(name, [a, a], dtype=np.dtype("i8"), casting=casting)
        g.call(name, [a, b], casting=casting)
    g.call(name, [], dtype=np.dtype("i4"))
g.call("stack", [])
for shape in ((), (3,), (2, 3), (3, 1, 2), (0, 2), (1,)):
    arrays = [values("i2", shape, 1 + 10 * i) for i in range(3)]
    for axis in range(-len(shape) - 3, len(shape) + 3):
        g.call("stack", arrays, axis=axis)
        g.call("stack", arrays[:1], axis)
    g.call("stack", arrays)
    g.call("stack", arrays, axis=None)
    g.call("stack", arrays, axis=(0,))
for shapes in ([(), (3,)], [(3,), ()], [(3, 3), (3,)], [(2,), (3,)], [(1,), (3,)]):
    g.call("stack", [np.ones(s) for s in shapes])
    g.call("stack", [np.ones(s) for s in shapes], axis=1)
g.call("stack", [np.ones((1,) * 64)] * 2)
for dtype in TYPES:
    x = values(dtype, (2, 3))
    g.call("stack", [x, values(dtype, (2, 3), 40)], axis=1)
    for a in layouts(x):
        g.call("stack", [a, a], axis=-1)
a, b = np.array([1, 2, 3]), np.array([2.5, 3.5, 4.5])
for casting in CASTINGS + ["same_value"]:
    for dtype in ("i4", "i8", "f4", "f8", "c16", "S3", ">f8"):
        g.call("stack", [a, b], dtype=np.dtype(dtype), casting=casting)
        g.call("stack", [a, b], axis=1, out=np.zeros((3, 2), dtype), casting=casting, mutates="out")
for out in (np.zeros((3, 2)), np.zeros((2, 3, 1)), np.zeros(6), np.zeros((2, 3), order="F"), np.zeros((4, 6))[::2, ::2]):
    g.call("stack", [a, b], out=out, mutates="out")
g.call("stack", [a, b], out=np.zeros((2, 3)), dtype=np.dtype("f8"), mutates="out")
frozen = np.zeros((2, 3))
frozen.flags.writeable = False
g.call("stack", [a, b], out=frozen)
for _ in range(500):
    shape = random_shape(rng, 3)
    dtype = pick(rng, SOME)
    arrays = []
    for i in range(int(rng.integers(1, 4))):
        if rng.integers(0, 4) == 0 and shape:
            shape = list(shape)
            shape[int(rng.integers(0, len(shape)))] = int(rng.integers(0, 4))
        arrays.append(relayout(rng, values(dtype, tuple(shape), 1 + 20 * i)))
    name = pick(rng, JOINS + ["stack"])
    if name == "stack":
        g.call(name, arrays, axis=int(rng.integers(-len(shape) - 1, len(shape) + 1)))
    else:
        g.call(name, arrays)


def unstack(x, **kwargs):
    return np.unstack(x, **kwargs)


for shape in ((), (1,), (3,), (2, 3), (2, 0), (0, 2), (2, 3, 4), (1, 2, 1, 3)):
    x = values("i4", shape)
    g.case("unstack", unstack, x)
    for axis in range(-len(shape) - 1, len(shape) + 1):
        for a in layouts(x):
            g.case("unstack", unstack, a, axis=axis)
g.case("unstack", unstack, np.ones((2, 3)), axis=(0,))
g.case("unstack", unstack, np.ones((2, 3)), axis=(0, 1))
g.case("unstack", unstack, np.ones((2, 3)), axis=None)
for dtype in TYPES:
    g.case("unstack", unstack, values(dtype, (2, 3)), axis=1)
g.save()

# --- block ------------------------------------------------------------------------------

g = Cases("core", "manip_block", duplicates="skip")
rng = g.rng


def slicing(arrays):
    arrays, list_ndim, result_ndim, _ = shape_base._block_setup(arrays)
    return shape_base._block_slicing(arrays, list_ndim, result_ndim)


def concatenation(arrays):
    arrays, list_ndim, result_ndim, _ = shape_base._block_setup(arrays)
    return shape_base._block_concatenate(arrays, list_ndim, result_ndim)


def block(arrays):
    g.call("block", arrays)
    g.case("block_slicing", slicing, arrays)
    g.case("block_concatenate", concatenation, arrays)


one, two = np.ones((2, 2)), 2 * np.ones((2, 2))
line, column = np.array([1, 2, 3]), np.array([[1], [2]])
cube = values("i4", (2, 2, 2))
for arrays in (
    one, line, np.array(3), 5, 2.5, True, [one, two], [[one], [two]], [[one, two], [two, one]], [line, 2, 3], [column, column],
    [[line, 1], [9, line]], [[np.zeros((2, 2)), np.zeros((2, 1))], [np.ones((1, 2)), 3]], [line, line[:, None]], [1, 2], [[1, 2], [3, 4]],
    [[[1]]], [[[1, 2]], [[3, 4]]], [[[cube, cube]]], [[[cube], [cube]]], [[cube, cube]], [cube, one], [[cube], [one, one]],
    [], [[]], [[], []], [[1], []], [[], [1]], [1, []], [[], 1], [[[], []]], [[1, 2], [[], []]], [[[1]], [[]]], [[1], 2], [1, [2]], [[1], [[2]]], [[[1]], [2]],
    [np.ones(2), np.ones((1, 3))], [[np.ones(2)], [np.ones(3)]], [[np.ones((2, 2)), np.ones((3, 2))]], [[1, 2], [3]], [[np.ones(3)], [1, 2, 3], [np.ones(2), 0]],
    [np.zeros((0, 3)), np.zeros((0, 2))], [[np.zeros((0, 3))], [np.ones((2, 3))]], [[np.zeros((2, 0))], [np.zeros((1, 0))]], [np.zeros((1,) * 64)],
    [[np.zeros((1,) * 64)]], [[np.ones((1, 2, 3)), np.ones((2, 2, 3))]], [[[[one, one]]]], [[[np.ones((2, 1)), 1]]],
):
    block(arrays)
for left in (np.asfortranarray, np.ascontiguousarray, lambda a: a[::-1]):
    for right in (np.asfortranarray, np.ascontiguousarray):
        a, b = left(values("i4", (3, 4))), right(values("f4", (3, 4), 50))
        for arrays in ([a, b], [[a], [b]], [[a, b], [b, a]], [[[a, b]], [[b, a]]], a, [a], [[a]]):
            block(arrays)
for a in SOME:
    for b in SOME:
        if (a.kind in "SUTMO" or a.names or b.kind in "SUTMO" or b.names) and a != b and rng.integers(0, 3):
            continue
        block([values(a, (2, 2)), values(b, (2, 1), 9)])
        block([[values(a, 2)], [values(b, 2, 9)]])
# The larger one of the algorithms' areas.
big, small = np.zeros((600, 500), "?"), np.ones((600, 30), "?")
g.call("block", [[big, small], [np.ones((1, 500), "?"), np.zeros((1, 30), "?")]])
g.case("block shape", lambda a: np.block(a).shape, [[big.T.copy("F"), np.ones((500, 1), order="F")]])
g.call("block", [[big], [small]])
g.call("block", [[big, big[:2]]])
g.call("block", big)
for _ in range(250):
    depth = int(rng.integers(1, 4))
    ndim = int(rng.integers(1, 4))
    dtype = pick(rng, SOME[:8])

    def build(level, shape):
        axis = max(ndim, depth) - depth + level
        if level == depth:
            shape = shape[len(shape) - ndim:]
            if rng.integers(0, 40) == 0:
                shape = tuple(shape) + (2,)
            return relayout(rng, values(dtype, tuple(shape), int(rng.integers(0, 90))))
        items = []
        for _ in range(int(rng.integers(1, 3))):
            part = list(shape)
            part[axis] = int(rng.integers(0 if rng.integers(0, 9) == 0 else 1, 4))
            items.append(build(level + 1, part))
        return items

    try:
        block(build(0, [int(i) for i in rng.integers(1, 3, max(ndim, depth))]))
    except ValueError as e:
        print("skipped", e)
g.save()

# --- the split family, tile, append -------------------------------------------------------

g = Cases("core", "manip_split", duplicates="skip")
rng = g.rng
SPLITS = ["split", "array_split"]
for shape in ((), (6,), (4, 6), (2, 4, 6), (0,), (0, 4), (5, 1)):
    x = values("i2", shape)
    for sections in (1, 2, 3, 5, 7, 0, -1, -2, [], [1], [1, 3], [3, 1], [-1], [-2, -1], [0, 9, 2], [100], (2, 4), [2, 2]):
        for name in SPLITS:
            g.call(name, x, sections)
            for axis in (0, 1, -1, -2, 2, 5):
                g.call(name, x, sections, axis=axis)
        for name in ("hsplit", "vsplit", "dsplit"):
            g.call(name, x, sections)
for name in SPLITS:
    x = values("i2", (4, 6))
    for sections in (
        np.array(2), np.array([1, 3]), np.array([1, 3], "u1"), np.array([1, 3], "u8"), np.array([], int), np.array([-1], "i1"), np.array([2**64 - 1], "u8"),
        np.array([1.0]), np.array([[1, 2]]), np.array([True]), np.int32(2),
    ):
        g.call(name, x, sections)
    for axis in (None, (0,), (0, 1)):
        g.call(name, x, 2, axis=axis)
        g.call(name, x, [1], axis=axis)
    for a in layouts(x):
        for sections in (2, [1], [3, 1]):
            for axis in (0, 1):
                g.call(name, a, sections, axis=axis)
for dtype in TYPES:
    g.call("split", values(dtype, (4, 2)), 2)
    g.call("array_split", values(dtype, (4, 2)), [1], axis=-1)
for _ in range(300):
    a = random_view(rng, pick(rng, VALUES[1:12]))
    if a.ndim == 0:
        continue
    n = int(rng.integers(1, 5))
    sections = n if rng.integers(0, 2) else [int(i) for i in rng.integers(-5, 6, n)]
    g.call(pick(rng, SPLITS), a, sections, axis=int(rng.integers(-a.ndim, a.ndim)))

REPS = [0, 1, 2, 3, -1, (), (1,), (2,), (1, 1), (2, 1), (1, 2), (2, 3), (0, 2), (2, 0), (1, 1, 1), (2, 1, 1), (2, 2, 2), (1, -2), [2, 1], (1, 1, 1, 1, 2)]
for shape in ((), (1,), (3,), (2, 3), (1, 2, 2), (0,), (0, 3), (3, 0)):
    x = values("i4", shape)
    for reps in REPS:
        g.call("tile", x, reps)
        g.call("tile", np.asfortranarray(x), reps)
for dtype in TYPES:
    x = values(dtype, (2, 3))
    for a in layouts(x):
        for reps in (1, 2, (2, 1), (1, 1, 1), (3, 2)):
            g.call("tile", a, reps)
g.call("tile", np.zeros((0, 3)), (1, 2**62))
g.call("tile", np.zeros((0, 3)), (1, 2**61))
g.call("tile", np.zeros((1,) * 3), (1,) * 65)
g.call("tile", np.arange(4), np.array([2, 2]))
for _ in range(200):
    a = random_view(rng, pick(rng, VALUES[1:12]), 3, 60)
    g.call("tile", a, tuple(int(i) for i in rng.integers(1, 4, rng.integers(0, 4))))

for shape in ((), (3,), (2, 3), (2, 0)):
    x = values("i4", shape)
    for v in (7, 2.5, 2**40, [7], [[7, 8, 9]], np.array([[1.5], [2.5]], "f4"), [], np.zeros((1, 0)), "a", True, 1j, np.float32(1), [[1, 2], [3, 4]]):
        for axis in (None, 0, 1, -1, 2):
            g.call("append", x, v, axis=axis)
g.call("append", np.arange(3), np.arange(3), axis=(0,))
for a in TYPES:
    g.call("append", values(a, 2), values(a, (2, 2), 9))
    g.call("append", values(a, (1, 2)), values(a, (2, 2), 9), axis=0)
    g.call("append", values(a, 2), values(pick(rng, VALUES), 2))
    for x in layouts(values(a, (2, 2))):
        g.call("append", x, x)
g.save()
