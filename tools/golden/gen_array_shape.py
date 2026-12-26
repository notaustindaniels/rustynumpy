"""Golden cases for reshaping and rearranging axes, layouts included."""

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np
from random_views import random_target, random_view

g = Golden("core", "array_shape", duplicates="skip")
rng = g.rng

NUM = 0x507  # contiguity, OWNDATA, ALIGNED and WRITEABLE


def with_flags(r):
    return r, r.flags.num & NUM


def dtype():
    return rng.choice(["i1", "i2", "f8", "c16", "S3", ">i4"])


# Reshape: random views to random shapes.
for _ in range(1500):
    a = random_view(rng, dtype())
    order = str(rng.choice(["C", "C", "F", "A"]))
    copy = [None, None, None, False, True][rng.integers(0, 5)]
    shape = random_target(rng, a.size)
    g.case("reshape", lambda a, s, order, copy: with_flags(a.reshape(s, order=order, copy=copy)),
           a, shape, order=order, copy=copy)

a = np.arange(6).reshape(2, 3)
empty = np.zeros((3, 0))
for x, shapes in (
    (a, [(4, 2), (-1, -1), (-2, 3), (-1, 4), (3, -5), (6,), (7,), (-1,), (), (0,), (0, -1), (-1, 0),
         (2**40, 2**40), (2**62, 4, -1), (-1, 2, 5), (4, -1, 5), (-1, -1, 5), (1,) * 64 + (6,),
         [1] * 60 + [2, 3], (5, 7, 9), (2, -1, 5, 7)]),
    (empty, [(0, -1), (3, -1), (-1, 3), (-1, 0), (0, 3), (3, 0, 5), (2**40, 2**40, 0),
             (2**32, 2**20, 0, 2**30), (0,), (1,), (), (5, 0, 0, 2), (2, 3)]),
    (np.array(5.0), [(), (1,), (1, 1), (-1,), (2,), (0,), (-1, 1, 1)]),
    (np.zeros((3, 0, 4), order="F"), [(0, 3), (2, 0, 3), (4, 0, 3), (3, 0, 4), (0, 7, 2)]),
    (np.zeros(3, "V0"), [(3,), (3, 1), (1, 3), (-1,), (2,)]),
):
    for shape in shapes:
        for order in "CF":
            g.case("reshape", lambda a, s, order, copy: with_flags(a.reshape(s, order=order, copy=copy)),
                   x, tuple(shape), order=order, copy=None)
for order in "KkAFC":
    for copy in (None, True, False):
        for x in (a, a.T, a[::-1], np.asfortranarray(a)):
            g.case("reshape", lambda a, s, order, copy: with_flags(a.reshape(s, order=order, copy=copy)),
                   x, (3, 2), order=order, copy=copy)


def set_shape(a, shape):
    v = a.view()
    v.shape = shape
    return with_flags(v)


def set_strides(a, strides):
    v = a.view()
    v.strides = strides
    return with_flags(v)


for _ in range(150):
    a = random_view(rng, dtype())
    g.case("set_shape", set_shape, a, random_target(rng, a.size))
for shape in ((4, 2), (-1, -1), (3, -1)):
    g.case("set_shape", set_shape, np.arange(6), shape)
b = np.arange(24, dtype="i4").reshape(4, 6)
for x, strides in (
    (b, (24, 4)), (b, (4, 4)), (b, (4, 16)), (b, (28, 4)), (b, (-24, 4)), (b[::-1], (24, 4)),
    (b[::-1], (-24, 4)), (b, (4,)), (b, ()), (b, (0, 0)), (b[1:3, ::2], (24, 4)), (b[1:3, ::2], (3, 5)),
    (b[1:3], (-24, 4)), (b[1:3], (-25, 4)), (b[3:], (-1000, 4)), (b[:0], (1000, 1000)),
    (np.array(3), ()), (np.array(3), (8,)),
):
    g.case("set_strides", set_strides, x, strides)


def resize(a, shape, refcheck):
    # A copy that owns its memory and nobody else knows.
    a = a.copy(order="K")
    a.resize(shape, refcheck=refcheck)
    return with_flags(a)


def resize_shared(a, shape, refcheck, how):
    a = a.copy(order="K")
    other = a[...] if how == "view" else a if how == "handle" else None
    if how == "of view":
        a = a[...]
    if how == "read-only":
        a.flags.writeable = False
    a.resize(shape, refcheck=refcheck)
    return with_flags(a), other


for d in ("i1", "f8", "U2", "c8"):
    a = np.arange(6).reshape(2, 3).astype(d)
    for x in (a, a.T, a[0]):
        for shape in ((2, 3), (3, 2), (6,), (7,), (5,), (3, 4), (0,), (0, 4), (), (1, 1), (2, 2, 2), 3, 9):
            g.case("resize", resize, x, shape, True)
a = np.arange(6)
for shape in ((-1,), (2, -3), (2**40, 2**40), (2**62,), (2**63 - 1,), (1,) * 65, (2**50, 2**10)):
    g.case("resize", resize, a, shape, False)
for x in (np.zeros((2, 0)), np.zeros(0), np.zeros((0, 3), order="F"), np.array(7)):
    for shape in ((3,), (2, 2), (0,), (0, 0), ()):
        g.case("resize", resize, x, shape, True)
for how in ("view", "handle", "of view", "read-only"):
    for refcheck in (True, False):
        for shape in ((3, 2), (4,)):
            if how in ("view", "handle") and not refcheck and shape == (4,):
                continue  # leaves a dangling pointer in NumPy
            g.case("resize_shared", resize_shared, a, shape, refcheck, how)


def strided_resize(a, shape):
    a = a[:]
    a.resize(shape)


for x in (np.arange(8)[::2], np.arange(8)[::-1], np.arange(8).reshape(2, 2, 2).swapaxes(0, 1)):
    g.case("resize_view", strided_resize, x, (2, 2))
    g.case("resize_view", strided_resize, x, (1,) * 65)

# Ravel and flatten.
for _ in range(500):
    a = random_view(rng, dtype())
    order = str(rng.choice(list("CFAK")))
    g.case("ravel", lambda a, order: with_flags(a.ravel(order)), a, order=order)
    if rng.integers(0, 2):
        g.case("flatten", lambda a, order: with_flags(a.flatten(order)), a, order=order)
for x in (np.zeros(()), np.zeros((3, 0)), np.zeros((0, 2), order="F"), np.arange(8).reshape(2, 2, 2).swapaxes(1, 2)):
    for order in "CFAK":
        g.case("ravel", lambda a, order: with_flags(a.ravel(order)), x, order=order)
        g.case("flatten", lambda a, order: with_flags(a.flatten(order)), x, order=order)

# Axes.
for _ in range(250):
    a = random_view(rng, dtype())
    n = a.ndim
    lo, hi = -n - 1, n + 1
    axes = [int(i) for i in rng.permutation(n)]
    axes = tuple(i - n if rng.integers(0, 2) else i for i in axes)
    if rng.integers(0, 8) == 0:
        axes = tuple(int(i) for i in rng.integers(lo, hi, size=int(rng.integers(0, n + 2))))
    g.case("transpose", lambda a, axes: with_flags(a.transpose(axes)), a, axes)
    g.case("t", lambda a: with_flags(a.T), a)
    i, j = (int(i) for i in rng.integers(lo, hi, size=2))
    g.case("swapaxes", lambda a, i, j: with_flags(a.swapaxes(i, j)), a, i, j)
    g.case("rollaxis", lambda a, i, j: with_flags(np.rollaxis(a, i, j)), a, i, j)
    k = int(rng.integers(0, n + 1))
    src = tuple(int(i) for i in rng.permutation(n)[:k])
    dst = tuple(int(i) - n for i in rng.permutation(n)[:k])
    g.case("moveaxis", lambda a, s, d: with_flags(np.moveaxis(a, s, d)), a, src, dst)
    g.case("moveaxis", lambda a, s, d: with_flags(np.moveaxis(a, s, d)), a, i, j)
    g.case("squeeze", lambda a, axis: with_flags(a.squeeze(axis)), a, None)
    g.case("squeeze", lambda a, axis: with_flags(a.squeeze(axis)), a, i)
    ones = tuple(i for i in range(n) if a.shape[i] == 1)
    g.case("squeeze", lambda a, axis: with_flags(a.squeeze(axis)), a, ones)
    k = int(rng.integers(0, 3))
    new = tuple(int(i) for i in rng.integers(-(n + k), max(n + k, 1), size=k))
    g.case("expand_dims", lambda a, axis: with_flags(np.expand_dims(a, axis)), a, new)
    g.case("expand_dims", lambda a, axis: with_flags(np.expand_dims(a, axis)), a, i)
    for name in ("atleast_1d", "atleast_2d", "atleast_3d"):
        g.case(name, lambda a, f=getattr(np, name): with_flags(f(a)), a)
    g.case("mT", lambda a: with_flags(a.mT), a)
    g.case("matrix_transpose", lambda a: with_flags(np.matrix_transpose(a)), a)
    g.case("size", np.size, a, None)
    g.case("size", np.size, a, i)
    g.case("size", np.size, a, src)
    g.case("ndim", np.ndim, a)
    g.case("shape", np.shape, a)
a = np.arange(6).reshape(2, 3)
for source, destination in (((0, 0), (0, 1)), (0, (0, 1)), (5, 0), (0, 5), ((0, 1), (1, 1)), ((), ())):
    g.case("moveaxis", lambda a, s, d: with_flags(np.moveaxis(a, s, d)), a, source, destination)
for start in range(-4, 6):
    g.case("rollaxis", lambda a, i, j: with_flags(np.rollaxis(a, i, j)), a, 1, start)
for axis in ((0, 0), (0, -4), (1, 5), 65):
    g.case("expand_dims", lambda a, axis: with_flags(np.expand_dims(a, axis)), a, axis)
g.case("expand_dims", lambda a, axis: with_flags(np.expand_dims(a, axis)), a, tuple(range(63)))
g.case("squeeze", lambda a, axis: with_flags(a.squeeze(axis)), np.zeros((1, 2, 1)), (0, -3))
for axis in (0, -1, 1, (), (0,), (0, 0)):
    g.case("squeeze", lambda a, axis: with_flags(a.squeeze(axis)), np.array(1), axis)

# Structured and object arrays: views only.
s = np.zeros((2, 3), [("a", "i1"), ("b", "f8")])
o = np.array([[1, "a", None], [2.5, 3, 4]], dtype=object)
for x in (s, o, np.array([["a", "bcd"]], dtype=np.dtypes.StringDType())):
    g.case("t", lambda a: with_flags(a.T), x)
    g.case("ravel", lambda a, order: with_flags(a.ravel(order)), x, order="C")
    g.case("reshape", lambda a, s, order, copy: with_flags(a.reshape(s, order=order, copy=copy)),
           x, (-1, 2), order="C", copy=None)

for shape in ((), (0,), (3,), (2, 0, 3), (2, 1, 3), (1, 1), (2, 2)):
    g.case("ndindex", lambda s: list(np.ndindex(s)), shape)
for x in (np.arange(6).reshape(2, 3).T, np.array(3.5), np.zeros((0, 2)), np.array([["a", "bc"]])):
    g.case("ndenumerate", lambda a: [(i, v) for i, v in np.ndenumerate(a)], x)

# From NumPy's own tests.
a = np.arange(24).reshape(1, 2, 3, 4)
for axis in range(-5, 5):
    for start in range(-5, 6):
        g.case("rollaxis", lambda a, i, j: with_flags(np.rollaxis(a, i, j)), a, axis, start)
for source, destination in (
    (0, 0), (3, -1), (-1, 3), ((0, -1), (0, -1)), ((2, 0), (2, 0)), ((0, 1, 2, 3), (0, 1, 2, 3)), ((0, 1), (2, 3)),
    ((2, 3), (0, 1)), ((0, 1, 2), (2, 3, 0)), ((3, 0), (1, 0)), ((0, 3), (0, 1)), ((0, 1), (0,)), (-5, 0),
):
    g.case("moveaxis", lambda a, s, d: with_flags(np.moveaxis(a, s, d)), a, source, destination)
for x, shapes in (
    (np.zeros((4, 3), "i4")[:, 2], [(4, 1), (1, 4), (2, 2)]), (np.zeros(12)[::2].reshape(3, 2), [(3, 2, 1, 1)]),
    (np.array(0, "i4"), [(1, 1)]), (np.zeros((0, 2)), [(-1, 2)]), (np.ones((4, 5, 0)), [(-1, 0), (5, -1)]),
    (np.broadcast_to(np.arange(1), (5,)), [(5, 1), (1, 5), (5, 1, 1)]),
    (np.arange(1, 13).reshape(4, 3), [(2, 6), (3, 4), (12,)]),
    (np.zeros((2, 2, 2), order="F")[:, :, ::2].squeeze(), [(4,), (2, 1, 2)]),
):
    for shape in shapes:
        for order in "CFA":
            g.case("reshape", lambda a, s, order, copy: with_flags(a.reshape(s, order=order, copy=copy)),
                   x, shape, order=order, copy=None)

from numpy.lib import array_utils

for ndim in (0, 1, 3):
    for axis in range(-4, 4):
        for prefix in (None, "source"):
            g.case("normalize_axis_index", array_utils.normalize_axis_index, axis, ndim, prefix)
    for axes in ((), (0,), (-1, 0), (0, 0), (2, -1), (1, 2, 0), (-3, 5), (-4,)):
        for name in (None, "axis"):
            for allow in (False, True):
                g.case("normalize_axis_tuple", array_utils.normalize_axis_tuple, axes, ndim, name, allow)
for x in (np.array(1), np.zeros(0), np.zeros((2, 2))):
    g.case("iterable", np.iterable, x)
g.save()
