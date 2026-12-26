"""Golden cases for broadcasting, stride tricks and overlapping memory."""

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np
from numpy._core import _multiarray_tests as mt
from numpy.lib import array_utils
from numpy.lib.stride_tricks import as_strided, sliding_window_view
from random_views import random_shape, random_view

g = Golden("core", "array_overlap", duplicates="skip")
rng = g.rng
NUM = 0x507


def with_flags(r):
    return r, r.flags.num & NUM


# Broadcasting shapes.
def compatible(shape):
    """A shape that broadcasts to `shape`, most of the time."""
    out = [n if rng.integers(0, 3) else 1 for n in shape]
    if rng.integers(0, 8) == 0 and out:
        out[int(rng.integers(0, len(out)))] = int(rng.integers(0, 5))
    return tuple(out[int(rng.integers(0, len(out) + 1)) :] if rng.integers(0, 2) else out)


def ufunc_shape(*shapes):
    return np.add(*(np.zeros(s) for s in shapes)).shape


def iterator_shape(*shapes):
    it = np.nditer([np.empty(s) for s in shapes], ["zerosize_ok", "multi_index"])
    # An iterator without elements does not tell its shape.
    return it.shape if it.itersize else np.nditer(
        [*(np.empty(s) for s in shapes), None], ["zerosize_ok"], [["readonly"]] * len(shapes) + [["writeonly", "allocate"]]
    ).operands[-1].shape


for _ in range(400):
    shape = random_shape(rng, 4)
    shapes = [compatible(shape) for _ in range(int(rng.integers(1, 5)))]
    g.case("broadcast_shapes", np.broadcast_shapes, *shapes)
    if all(isinstance(s, tuple) for s in shapes):
        g.case("broadcast", lambda *s: np.broadcast(*(np.empty(x) for x in s)).shape, *shapes)
    g.case("iterator_shape", iterator_shape, *shapes)
    g.case("iterator_shape", ufunc_shape, *(shapes * 2)[:2])
for shapes in (
    [], [()], [(2**62, 4)], [(0, 2**62, 4)], [(2**62, 4, 0)], [(2**62, 1), (2,)], [(2**62, 1), (0,)],
    [(2**62, 1, 1), (2, 0)], [(2**40, 1), (2**40,)], [(1,) * 64, (2,)], [(1,) * 65], [(1,) * 66, (2,)],
    [(1,) * 32, (2,)], [(1,) * 33], [(2,), (3,), (1,) * 33], [(2,), (3,), (1,) * 65], [(3,)] * 70 + [(1,) * 40],
    [(3,)] * 70 + [(4,)], [(3,)] * 70 + [(5, 1), (1, 1)], [(1,)] * 63 + [(3,), (4,)],
    [(2**60,)] * 64, [(2**60,)] * 65, [(2**60 - 1,)] * 65, [(0, 2**60)] * 65, [(2**59, 2, 1)] * 65,
    [(1,)] * 126 + [(3,), (4,)], [(3,)] + [(1,)] * 125 + [(4,)], [(3,)] + [(1,)] * 126 + [(4,)], [(1,)] * 200,
):
    g.case("broadcast_shapes", np.broadcast_shapes, *shapes)
for count in (0, 64, 65):
    g.case("broadcast", lambda *s: np.broadcast(*(np.empty(x) for x in s)).shape, *[(2,)] * count)

for _ in range(400):
    a = random_view(rng, rng.choice(["i1", "f8", "S3"]), max_ndim=3)
    shape = [int(rng.integers(0, 4)) if n == 1 and rng.integers(0, 2) else n for n in a.shape]
    shape = tuple(int(n) for n in rng.integers(1, 4, size=int(rng.integers(0, 3)))) + tuple(shape)
    if rng.integers(0, 6) == 0:
        shape = random_shape(rng, 4)
    g.case("broadcast_to", lambda a, s: with_flags(np.broadcast_to(a, s)), a, shape)


def broadcast_layout(a, shape):
    r = np.broadcast_to(a, shape)
    return r.shape, r.strides, r.flags.num & NUM


one, empty = np.zeros(1, "u1"), np.zeros((2, 0))
for x, shape in (
    (np.zeros(3, "u1"), (6148914691236517206, 3)), (one, (2**62, 2)), (one, (2**62, 1)),
    (np.zeros(1), (2**62, 1)), (np.zeros(1), (0, 2**62)), (np.zeros(1), (2**62, 0)), (one, (2**62, 4, 0)),
    (one, (0, 2**62, 4)), (empty, (2, 3)), (empty, (3, 2, 0)), (empty, ()), (empty, (0,)), (one, (1,) * 65),
    (one, (1,) * 64), (np.zeros((1, 1, 2)), (1, 1)), (one, ()), (np.array(1), ()), (np.array(1), (2, 3)),
    (np.array(["a"], object), (3,)), (np.zeros((2, 1), [("a", "i1"), ("b", "f4")]), (2, 3)),
):
    # Some of the results are too large to record.
    g.case("broadcast_to_layout", broadcast_layout, x, shape)


def arrays_with_flags(*arrays):
    return [(r, r.flags.num) for r in np.broadcast_arrays(*arrays)]


for _ in range(250):
    shape = random_shape(rng, 3)
    arrays = [np.arange(int(np.prod(s, dtype=int)), dtype="i2").reshape(s) for s in
              (compatible(shape) for _ in range(int(rng.integers(1, 4))))]
    if rng.integers(0, 5) == 0:
        arrays[0].flags.writeable = False
    if rng.integers(0, 3) == 0 and arrays[0].ndim:
        arrays[0] = arrays[0][::-1]
    g.case("broadcast_arrays", arrays_with_flags, *arrays)


def write(a, shape, how):
    r = np.broadcast_arrays(a, np.empty(shape))[0]
    if how == "view first":
        v = r[...]
        v[...] = 1
        r[...] = 2
    elif how == "twice":
        r[...] = 1
        r[...] = 2
    elif how == "view later":
        r[...] = 1
        r[...][...] = 2
    elif how == "transposed":
        r.T[...] = 1
    elif how == "allowed":
        r.flags.writeable = True
        r[...] = 1
    return r.flags.num


for how in ("view first", "twice", "view later", "transposed", "allowed"):
    for shape in ((2, 3), (3,)):
        g.case("write_broadcast", write, np.arange(3), shape, how, mutates=0)


# Stride tricks.
def strided(a, shape, strides, writeable):
    return with_flags(as_strided(a, shape, strides, writeable=writeable, check_bounds=True))


base = np.arange(24, dtype="i4").reshape(4, 6)
frozen = np.arange(24, dtype="i4").reshape(4, 6)
frozen.flags.writeable = False
for x in (base, base[1:3, 1:5], base[::-1, ::2], base.T, base[:, 0], frozen, np.array(3), np.zeros(0), base[:0]):
    for shape in (None, (2, 2), (2,), (3, 2, 2), (0,), (0, 5), (), (1,), (24,), (25,), (1,) * 65, (2**40, 2**40),
                  (0, 2**62, 4)):
        for strides in (None, (4,), (-4,), (0,), (24, 4), (4, 4), (-24, 8), (3,), (), (8, 4, 24), (2**40,),
                        (-(2**40), 4), (0, 0)):
            if shape is not None and strides is not None and len(shape) != len(strides) and rng.integers(0, 3):
                continue
            g.case("as_strided", strided, x, shape, strides, bool(rng.integers(0, 3)))
for x in (np.zeros(3, [("a", "i1"), ("b", "i4")]), np.zeros(4, ">f8"), np.zeros(3, "M8[s]"), np.zeros(5, "S3")):
    g.case("as_strided", strided, x, (2, 2), (x.itemsize, x.itemsize), True)
    g.case("as_strided", strided, x, (2,), None, True)
objects = np.array([1, "a", None, 2.5], dtype=object)
g.case("as_strided", strided, objects, (2, 3), (8, 8), True)
g.case("as_strided", strided, objects, (4,), (0,), True)


def windows(a, window_shape, axis, writeable):
    return with_flags(sliding_window_view(a, window_shape, axis, writeable=writeable))


for _ in range(300):
    a = random_view(rng, rng.choice(["i1", "f8"]), max_ndim=3)
    n = a.ndim
    if rng.integers(0, 2):
        axis, k = None, n if rng.integers(0, 6) else int(rng.integers(0, 4))
    else:
        axis = tuple(int(i) for i in rng.integers(-n - (rng.integers(0, 8) == 0), max(n, 1), size=int(rng.integers(0, 4))))
        k = len(axis) if rng.integers(0, 6) else int(rng.integers(0, 4))
        if len(axis) == 1 and rng.integers(0, 2):
            axis = axis[0]
    window = tuple(int(i) for i in rng.integers(-1 if rng.integers(0, 6) == 0 else 0, 4, size=k))
    if len(window) == 1 and rng.integers(0, 2):
        window = window[0]
    g.case("sliding_window_view", windows, a, window, axis, bool(rng.integers(0, 2)))


# Overlap.
def bounds(a):
    lo, hi = array_utils.byte_bounds(a)
    start = a.__array_interface__["data"][0]
    return lo - start, hi - start


for _ in range(150):
    g.case("byte_bounds", bounds, random_view(rng, rng.choice(["i1", "f8", "S3"])))


def slices(a):
    """Random view of `a`, which is not copied."""
    index = []
    for n in a.shape:
        start, stop = sorted(int(i) for i in rng.integers(0, n + 1, size=2))
        step = int(rng.choice([1, 1, 2, 3, -1, -2]))
        index.append(slice(start, stop, step) if step > 0 else slice(stop, start or None, step))
    a = a[tuple(index)]
    if rng.integers(0, 3) == 0:
        a = a.transpose(rng.permutation(a.ndim).tolist())
    if rng.integers(0, 4) == 0 and a.flags.c_contiguous and a.size:
        a = a.reshape(-1)
        t = str(rng.choice(["u1", "u2", "i4"]))
        if a.nbytes % np.dtype(t).itemsize == 0 and (a.itemsize % np.dtype(t).itemsize == 0 or a.itemsize == 1):
            a = a.view(t)[int(rng.integers(0, 2)) :: int(rng.integers(1, 3))]
    return a


for _ in range(1200):
    shape = tuple(int(n) for n in rng.integers(1, 7, size=int(rng.integers(1, 4))))
    x = np.zeros(shape, rng.choice(["i1", "i2", "i4", "f8", "S3"] if len(shape) < 3 else ["i1", "i2", "i4"]))
    a, b = slices(x), slices(x)
    max_work = [None, None, -1, -2, 0, 1, 2, 5][rng.integers(0, 8)]
    kw = {} if max_work is None else {"max_work": max_work}
    g.case("shares_memory", np.shares_memory, a, b, **kw)
    g.case("may_share_memory", np.may_share_memory, a, b, **kw)
for op in ("shares_memory", "may_share_memory"):
    for a, b in ((np.zeros(3), np.zeros(3)), (np.zeros(0), np.zeros(0)), (np.zeros(3, "V0"), np.zeros(3, "V0"))):
        g.case(op, getattr(np, op), a, b)
        g.case(op, getattr(np, op), a, a)
        g.case(op, getattr(np, op), a, a, max_work=-3)

for _ in range(500):
    x = np.zeros(int(rng.integers(20, 120)), "u1")
    dtype = np.dtype(str(rng.choice(["i1", "i2", "i4", "S3"])))
    n = int(rng.integers(1, 4))
    shape = tuple(int(i) for i in rng.integers(1 if rng.integers(0, 10) else 0, 5, size=n))
    strides = tuple(int(i) for i in rng.integers(-8, 16, size=n))
    low = sum(min(0, s * (d - 1)) for d, s in zip(shape, strides))
    high = sum(max(0, s * (d - 1)) for d, s in zip(shape, strides)) + dtype.itemsize
    if high - low > x.size or 0 in shape:
        continue
    a = as_strided(x[-low : -low + dtype.itemsize].view(dtype), shape, strides)
    max_work = [None, None, -1, 0, 1, 3][rng.integers(0, 6)]
    kw = {} if max_work is None else {"max_work": max_work}
    g.case("internal_overlap", mt.internal_overlap, a, **kw)


def far_apart(op, nbytes, dtype, first, second, max_work):
    """Views of a block that is too large to record, given as (offset, shape, strides)."""
    x = np.zeros(nbytes, "u1")
    a, b = (np.ndarray(shape, dtype, x, offset, strides) for offset, shape, strides in (first, second))
    return getattr(np, op)(a, b, max_work)


HARD = (0, (1049, 1049, 1049), (36674, 61119, 85569)), (12345, (1049, 1049, 1049), (36674, 61119, 85569))
for op in ("shares_memory", "may_share_memory"):
    for max_work in (0, 1, 1000):
        g.case("far_apart", far_apart, op, 192175722, np.dtype("i1"), *HARD, max_work)
    g.case("far_apart", far_apart, op, 10**8, np.dtype("i4"), (0, (100, 100), (400000, 40)), (4, (100, 100), (400000, 40)), -1)
    g.case("far_apart", far_apart, op, 10**8, np.dtype("i4"), (0, (100, 100), (400000, 40)), (40, (100, 99), (400000, 40)), -1)
    g.case("far_apart", far_apart, op, 10**8, np.dtype("S3"), (0, (7, 5, 3), (999983, 9973, 97)), (1, (6, 5, 4), (999979, 9967, 89)), -1)

# The equations themselves.
for _ in range(2000):
    n = int(rng.integers(0, 6))
    big = [20, 1000, 2**31, 2**62][rng.integers(0, 4)] if rng.integers(0, 3) == 0 else 20
    A = tuple(int(i) for i in rng.integers(0 if rng.integers(0, 30) == 0 else 1, big, size=n))
    bound = [3, 10, 2**31, 2**62][rng.integers(0, 4)] if rng.integers(0, 4) == 0 else 6
    U = tuple(int(i) for i in rng.integers(-1 if rng.integers(0, 20) == 0 else 0, bound, size=n))
    nontrivial = int(rng.integers(0, 3) == 0)
    if nontrivial and rng.integers(0, 10):
        U = tuple(u // 2 * 2 for u in U)
    # A right-hand side that has a chance.
    if rng.integers(0, 2):
        x = [int(rng.integers(0, max(u, 0) + 1)) for u in U]
        b = sum(a * i for a, i in zip(A, x))
    else:
        b = int(rng.integers(-2, 100))
    if abs(b) >= 2**63:
        b = int(rng.integers(0, 2**62))
    max_work = int(rng.integers(-1, 20)) if rng.integers(0, 3) == 0 else 2000
    simplify = int(rng.integers(0, 2))
    g.case("solve_diophantine", mt.solve_diophantine, A, U, b, max_work, simplify, nontrivial)

# From NumPy's own tests.
PAIRS = [
    ((1,), (3,)), ((1, 3), (3, 3)), ((3, 1), (3, 3)), ((1, 3), (3, 1)), ((1, 1), (3, 3)), ((1, 1), (1, 3)),
    ((1, 1), (3, 1)), ((1, 0), (0, 0)), ((0, 1), (0, 0)), ((1, 0), (0, 1)), ((1, 1), (0, 0)), ((1, 1), (1, 0)),
    ((1, 1), (0, 1)), ((), (3,)), ((3,), (3, 3)), ((3,), (3, 1)), ((1,), (3, 3)), ((), (3, 3)), ((1, 1), (3,)),
    ((1,), (3, 1)), ((1,), (1, 3)), ((), (1, 3)), ((), (3, 1)), ((), (0,)), ((0,), (0, 0)), ((0,), (0, 1)),
    ((1,), (0, 0)), ((), (0, 0)), ((1, 1), (0,)), ((1,), (0, 1)), ((1,), (1, 0)), ((), (1, 0)), ((), (0, 1)),
    ((3,), (4,)), ((2, 3), (2,)), ((3,), (3,), (4,)), ((1, 3, 4), (2, 3, 3)), ((1, 2), (3, 1), (3, 2), (10, 5)),
    ((6, 7), (5, 6, 1), (7,), (5, 1, 7)), ((1, 3), (2, 1), (2,)), ((2,),) * 32 + ((3,),) * 32,
]
for shapes in PAIRS:
    for s in (shapes, shapes[::-1]):
        g.case("broadcast_shapes", np.broadcast_shapes, *s)
        g.case("broadcast", lambda *s: np.broadcast(*(np.empty(x) for x in s)).shape, *s)
        if len(s) == 2:
            x, y = (np.arange(int(np.prod(q))).reshape(q) for q in s)
            g.case("broadcast_arrays", arrays_with_flags, x, y)
            g.case("broadcast_arrays", arrays_with_flags, x.T, y.T)
            if x.ndim and y.ndim:
                g.case("broadcast_arrays", arrays_with_flags, x[::-1], y[::-1])
                g.case("broadcast_arrays", arrays_with_flags, x.T[::-1], y.T[::-1])
for shape, target in (((0,), ()), ((1,), ()), ((3,), ()), ((3,), (1,)), ((3,), (2,)), ((3,), (4,)), ((1, 2), (2, 1)),
                      ((1, 1), (1,)), ((1,), (1, 2, 3)), ((1, 2), (0, 2)), ((2, 1), (2, 0)), ((1,), (0,))):
    g.case("broadcast_to", lambda a, s: with_flags(np.broadcast_to(a, s)), np.ones(shape), target)
for part, shape, strides in (
    (np.s_[:10], (5,), (32,)), (np.s_[:10], (10,), (16,)), (np.s_[:20], (15,), (16,)), (np.s_[:], (201,), (8,)),
    (np.s_[:20], (5, 5), (80, 8)), (np.s_[:20], (3, 10), (64, 8)), (np.s_[:10], (5,), (-8,)),
    (np.s_[:], (2, 3, 4), (96, 32, -8)), (np.s_[:], (2, 3, 4), (-96, 32, 8)), (np.s_[:2], (2,), (400,)),
    (np.s_[100:102], (2,), (80,)), (np.s_[5:7], (2,), (-48,)), (np.s_[195:197], (2,), (200,)),
    (np.s_[15:20], (2,), (160,)), (np.s_[::2], (10,), (16,)), (np.s_[0:10], (2,), (552,)),
    (np.s_[0:10], (2,), (553,)), (np.s_[190:195], (2,), (72,)), (np.s_[190:195], (2,), (73,)),
    (np.s_[5:7], (2,), (-40,)), (np.s_[5:7], (2,), (-41,)), (np.s_[199:], (10,), (-8,)), (np.s_[:1], (100,), (0,)),
):
    g.case("as_strided", strided, np.arange(200)[part], shape, strides, True)

BLOCK = (17, 34, 71, 97)
STEPS = np.zeros(BLOCK, "i2").strides
SIZE = int(np.prod(BLOCK)) * 2


def place(index, order):
    """Offset, shape and strides of a view of a block of that shape."""
    offset, shape, strides = 0, [], []
    for (start, stop, step), n, stride in zip(index, BLOCK, STEPS):
        start, stop, step = slice(start, stop, step).indices(n)
        shape.append(len(range(start, stop, step)))
        strides.append(step * stride)
        offset += start * stride
    if 0 in shape:
        return None
    return offset, tuple(shape[i] for i in order), tuple(strides[i] for i in order)


def random_index(steps):
    index = []
    for n, step in zip(BLOCK, steps):
        start = int(rng.integers(0, n + 1))
        stop = int(rng.integers(start, n + 1))
        index.append((stop, start or None, -step) if rng.integers(0, 2) else (start, stop, step))
    return index


def random_steps():
    return [int(rng.integers(1, 11)) if rng.integers(0, 5) == 0 else 1 for _ in BLOCK]


for i in range(700):
    steps = random_steps()
    first = place(random_index(steps), rng.permutation(4).tolist())
    second = place(random_index(steps if i % 2 else random_steps()), rng.permutation(4).tolist())
    if first is None or second is None:
        continue
    g.case("far_apart", far_apart, "may_share_memory", SIZE, np.dtype("i2"), first, second, 1)
    if i % 2:
        g.case("far_apart", far_apart, "shares_memory", SIZE, np.dtype("i2"), first, second, 100)

# Large and small coefficients and bounds.
for _ in range(700):
    n = int(rng.integers(0, 8))
    a_max, u_max = 1 + int(rng.integers(0, 11)) ** 6, int(rng.integers(0, 11)) ** 6
    A = tuple(int(i) for i in rng.integers(1, a_max + 1, size=n))
    U = tuple(int(i) for i in rng.integers(0, u_max + 2, size=n))
    b = int(rng.integers(-1, sum(a * u for a, u in zip(A, U)) + 2))
    for simplify in (0, 1):
        g.case("solve_diophantine", mt.solve_diophantine, A, U, b, 100000, simplify, 0)
top = 2**63 - 1
for A, U, b in (
    ((top // 2, top // 2 - 10), (top // 2, top // 2 - 10), 2 * (top // 2) - 10), ((3, 2), (4, 6), 0),
    ((6, 2), (30, 4), 0), ((top, 1), (1, top), top), ((top, top), (top, top), 0),
):
    for nontrivial in (0, 1):
        g.case("solve_diophantine", mt.solve_diophantine, A, U, b, -1, 0, nontrivial)
g.save()
