"""Golden cases for outputs that share memory with inputs, masks and each other."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_overlap", duplicates="skip")
rng = g.rng


def random_view(a):
    """A view of `a`, as `random_slice` in NumPy's test_mem_overlap.py makes them."""
    index = []
    for n in a.shape:
        step = int(rng.choice([1, 1, 1, 2, 3, -1, -2]))
        lo, hi = sorted(int(x) for x in rng.integers(0, n + 1, 2))
        s = slice(lo, hi, step)
        if step < 0:
            s = slice(hi - 1 if hi > lo else lo, lo - 1 if lo > 0 else None, step)
        index.append(s)
    v = a[tuple(index)]
    if v.ndim > 1 and rng.random() < 0.4:
        v = v.transpose(rng.permutation(v.ndim))
    return v


def block(dtype, shape):
    n = int(np.prod(shape))
    return (np.arange(n) % 113 + 1).astype(dtype).reshape(shape)


def crop(*views):
    """The same number of elements along every axis."""
    ndim = views[0].ndim
    shape = [min(v.shape[i] for v in views) for i in range(ndim)]
    return [v[tuple(slice(0, n) for n in shape)] for v in views]


for shape in [(12,), (40,), (5, 7), (3, 4, 5)]:
    for dtype in ["d", "h", "D", ">f4", "b"]:
        for _ in range(45):
            base = block(dtype, shape)
            a, b, out = crop(random_view(base), random_view(base), random_view(base))
            if not out.size and rng.random() < 0.9:
                continue
            kind = rng.integers(4)
            if kind == 0:
                g.case("add", np.add, a, b, out=out, mutates="out")
            elif kind == 1:
                g.case("multiply", np.multiply, a, 3, out=out, mutates="out")
            elif kind == 2:
                other = np.full(a.shape, 2, "f8")
                g.case("subtract", np.subtract, other, a, out=out, mutates="out", casting="unsafe")
            else:
                mask = rng.integers(0, 2, a.shape).astype(bool)
                g.case("add", np.add, a, b, out=out, where=mask, mutates="out")

# In place, with conversions.
for dtype in ["i", "f", ">i2", ">f8", "e", "F"]:
    for other in ["d", "i", "h"]:
        for shape in [(), (6,), (3, 4)]:
            for order in "CF":
                a = np.array(block(dtype, shape), order=order)
                g.case("add", np.add, a, block(other, shape), out=a, mutates=(0, "out"),
                       casting="unsafe")
                a = np.array(block(dtype, shape), order=order)
                g.case("add", np.add, a, a, out=a, mutates=(0, 1, "out"))
                a = np.array(block(dtype, shape), order=order)
                g.case("multiply", np.multiply, 2, a, out=a, mutates=(1, "out"))

# Broadcast inputs that lie in the output.
for dtype in "dif":
    a = block(dtype, (4, 5))
    g.case("add", np.add, a, a[2], out=a, mutates=(0, 1, "out"))
    a = block(dtype, (4, 5))
    g.case("add", np.add, a, a[:, 1:2], out=a, mutates=(0, 1, "out"))
    a = block(dtype, (4, 5))
    g.case("add", np.add, a[1, 1], a, out=a, mutates=(1, "out"))
    a = block(dtype, (4, 5))
    g.case("add", np.add, a[1:2, 1:2], a, out=a, mutates=(0, 1, "out"))
    a = block(dtype, (5, 5))
    g.case("add", np.add, a, a.T, out=a, mutates=(0, 1, "out"))
    a = block(dtype, 9)
    g.case("add", np.add, a[:-1], a[1:], out=a[1:], mutates=(0, 1, "out"))
    a = block(dtype, 9)
    g.case("add", np.add, a[:-1], a[1:], out=a[:-1], mutates=(0, 1, "out"))
    a = block(dtype, 9)
    g.case("add", np.add, a[::-1], a, out=a, mutates=(0, 1, "out"))

# The mask lies in the output or in an input, the output repeats its elements.
for step in [1, 2]:
    a = np.array([True, False, True, True, False, False, True, False] * 2)
    g.case("add", np.add, a[::step], True, out=a[::step], where=a[::step], mutates=(0, "out", "where"))
    a = np.array([True, False, True, True, False, False, True, False])
    g.case("add", np.add, a[:-1], False, out=a[1:], where=a[:-1], mutates=(0, "out", "where"))
a = np.zeros(4)
repeated = np.lib.stride_tricks.as_strided(a, (4, 4), (0, 8))
g.case("add", np.add, repeated, np.arange(16.0).reshape(4, 4), out=repeated, mutates=(0, "out"))
a = np.zeros(6)
windows = np.lib.stride_tricks.as_strided(a, (4, 3), (8, 8))
g.case("add", np.add, windows, np.arange(12.0).reshape(4, 3), out=windows, mutates=(0, "out"))
a = np.arange(20, dtype="u1")
g.case("add", np.add, a[:8].view("i8"), a[1:17].view("i2")[:1], out=a[4:12].view("i8"),
       mutates=(0, 1, "out"))

# Outputs whose elements overlap with each other: the last one written stays, and copies that were
# made because of the input are written back like any assignment.
def inside(base, offset, strides, shape):
    return np.ndarray(shape, base.dtype, base, offset, strides)


for dtype in "hdbF":
    for shape, strides in [
        ((4, 5), (1, 1)), ((4, 5), (2, 1)), ((4, 5), (1, 2)), ((4, 5), (-1, 1)), ((4, 5), (1, -2)),
        ((3, 4, 2), (1, 4, 1)), ((3, 4, 2), (2, -1, 3)), ((6,), (0,)), ((3, 4), (0, 1)),
    ]:
        for unaligned in [False, True]:
            base = block(dtype, 400)
            size = base.itemsize
            unit = 1 if unaligned else size
            start = 40 * size
            out = inside(base, start, tuple(s * unit for s in strides), shape)
            whole = inside(base, start - size, np.zeros(shape, dtype).strides, shape)
            apart = block(dtype, shape)
            g.case("negative", np.negative, whole, out=out, mutates=(0, "out"))
            other = whole.astype(">c16" if dtype == "F" else ">f8")
            g.case("negative", np.negative, other, out=out, mutates="out",
                   casting="unsafe")
            g.case("add", np.add, whole, apart, out=out, mutates=(0, "out"))
            g.case("add", np.add, apart, apart[::-1], out=out, mutates="out")
            g.case("add", np.add, whole, 1, out=out, where=np.arange(out.size).reshape(shape) % 2 == 1,
                   mutates=(0, "out"))

# Outputs that repeat their elements and lie in the input are written like by an assignment.
as_strided = np.lib.stride_tricks.as_strided
for shape in [(7, 5), (3, 5, 4)]:
    for dtype in "hdD":
        for step in [0, 1, 8]:
            a = block(dtype, shape)
            out = as_strided(a, shape, (step, *a.strides[1:]))
            g.case("add", np.add, a, 1, out=out, mutates=(0, "out"))
            g.case("add", np.add, a[:, ::-1], 1, out=out[:, ::-1], mutates=(0, "out"))
            g.case("add", np.add, a.T, 1, out=out.T, mutates=(0, "out"))
g.save()
