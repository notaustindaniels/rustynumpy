"""Golden cases for flatiter, broadcast, Arrayterator and the neighbourhood iterators."""

import numpy._core._multiarray_tests as helpers

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

g = Golden("core", "iterators", duplicates="skip")
# Casts between objects or `StringDType` and other dtypes.
objects = Golden("core", "iterators_object", duplicates="skip")
strings = Golden("core", "iterators_vstring", duplicates="skip")
rng = g.rng
DTYPES = [*"? i1 >i2 i4 u8 f4 >f8 c16 S3 U2".split(), np.dtypes.StringDType(), "O"]


def attempt(f, *args):
    try:
        return f(*args)
    except Exception as e:
        return "Err", type(e).__name__, str(e)


# flatiter


def moved(a, steps):
    it = a.flat
    for _ in range(steps):
        next(it)
    return it


def flat_get(a, index, steps=0):
    it = moved(a, steps)
    return attempt(lambda: it[index]), it.index, it.coords


def flat_set(a, index, value, steps=0):
    it = moved(a, steps)

    def change():
        it[index] = value

    return attempt(change), it.index


def flat_assign(a, value):
    a.flat = value


def flat_walk(a):
    it, places = a.flat, []
    places.append((it.index, it.coords))
    values = []
    for v in it:
        values.append(v)
        places.append((it.index, it.coords))
    return np.array(values, a.dtype), places, len(it), it.base is a


def flat_array(a):
    return a.flat.__array__(), a.flat.copy()


def get(a, index, **kw):
    g.case("flat_get", flat_get, a, index, **kw)


def set_(a, index, value, to=g, **kw):
    to.case("flat_set", flat_set, a, index, value, mutates=[0], **kw)


def flat():
    for dtype in DTYPES:
        for shape in (2, 3), (2, 1, 3), (0, 2), (), (5,):
            for a in layouts(sample(dtype, shape, rng)):
                g.case("flat_walk", flat_walk, a)
                g.case("flat_array", flat_array, a)
                get(a, slice(None))
                get(a, slice(None, None, -2))
                if a.size:
                    get(a, np.array([[0, -1], [1 % a.size, 0]]))
                    get(a, rng.random(a.size) < 0.5)
                    get(a, a.size - 1)

    a = np.arange(6.0).reshape(2, 3)
    t = np.arange(6.0).reshape(2, 3).T
    indices = [
        0, 5, -1, -6, 6, -7, 1.0, "x", "3", "", [], [1, 2], [-1, -2], [6], [[1, 2], [3, 4]],
        [True, 1], [True, True], [True, False, True], [1.0, 2.0], [1.5], ["1", "2"], ["1", "x"],
        [True] * 6, True, False, None, ..., (), (1,), (True,), (slice(1, 3),), (..., 3), (0, 0),
        (1, 2, 3), (3, None), (..., ...), (slice(None), ...), (True, 3), (3, True), ([1], [2]),
        ([True, False],), (None, None), (np.array([1, 2]), 0),
        slice(1, 3), slice(5, 10), slice(10, 5), slice(-3, None), slice(None, None, -1),
        slice(4, 0, -2), slice(None, None, 100), slice(None, None, 0), slice(None, 2),
        np.array(2), np.array(2, "u1"), np.array(-1, "i2"), np.array(9), np.array(2**63, "u8"),
        np.array([2**63], "u8"), np.array([1, 5], "i2"), np.array([1, 5], ">u4"),
        np.array([[1], [5]]), np.array([], int), np.array([]), np.array([1.0]), np.array(1.0),
        np.array(["a"]), np.array(["1"]), np.array([""]), np.array(True), np.array(False),
        np.True_, np.int8(3), np.float32(1),
        np.array([True, False, True]), np.array([True] * 7), np.array([], bool),
        np.array([True, False, True, True, False, False]), np.zeros(6, bool),
        np.ones((2, 3), bool), np.ones((1, 6), bool), np.array([1 + 0j]), np.array([None]),
    ]  # fmt: skip
    for index in indices:
        for x, steps in (a, 0), (t, 2), (a[:1, :1], 0), (a[:0], 0):
            first = index[0] if isinstance(index, tuple) and index else index
            if x.size == 0 and np.ndim(first) == 0 and np.asarray(first).dtype == bool:
                continue  # reads beyond the array
            get(x, index, steps=steps)
            for value in 7, [7, 8], [], [[1, 2], [3, 4]]:
                set_(x, index, value, steps=steps)
    readonly = np.arange(6.0)
    readonly.flags.writeable = False
    for index in 0, 9, None, slice(None), [1, 2], (0, 0), "x":
        set_(readonly, index, 1)
    g.case("flat_assign", flat_assign, readonly, 3, mutates=[0])

    # Values of other dtypes, too many or too few, and parts of the array itself.
    for dtype in DTYPES + ["V3", "M8[s]"]:
        shape = (2, 4)
        for a in layouts(sample(dtype, shape, rng), only=("F", "reversed", "strided", "unaligned")):
            others = [sample(dtype, n, rng) for n in ((), (3,), (2, 2), (0,), (12,))]
            if dtype != "V3" and dtype != "M8[s]":
                others += [1, [1, 0], np.array([1, 0, 1], "i2"), "1", np.array([0.0, 1.0]), None, [None, 1]]
                others += [1.5, 300, "x", np.array(["1", "x"])]
            for other in others:
                wrapped = isinstance(other, np.ndarray) and other.dtype == object
                wrapped |= other is None or isinstance(other, list) and None in other
                to = g if wrapped == (dtype == "O") and not isinstance(other, list) else objects
                if not isinstance(dtype, str) and getattr(other, "dtype", None) != a.dtype:
                    to = strings
                to.case("flat_assign", flat_assign, a, other, mutates=[0])
                index = [slice(None), slice(1, None, 3), [3, 0, 3], 2, ...][int(rng.integers(5))]
                packs = dtype == "O" or not isinstance(dtype, str)
                if packs and index == 2 and isinstance(other, (np.ndarray, list)):
                    index = ...  # not a whole array as an object or a string
                set_(a, index, other, to)
                set_(a, rng.random(8) < 0.6, other, to)
    for dtype in "i1", "f8", ">f8", "c16", "S3":
        for v, w in [
            (slice(None), slice(None, None, -1)), (slice(1, None), slice(None, -1)),
            (slice(None, -1), slice(1, None)), (slice(None, None, 2), slice(1, None, 2)),
            (slice(None), slice(2, 5)), (slice(None), slice(None)),
        ]:  # fmt: skip
            b = sample(dtype, 8, rng)
            g.case("flat_assign", flat_assign, b[v], b[w], mutates=[0, 1])
            g.case("flat_set", flat_set, b[v], slice(None, None, -1), b[w], mutates=[0, 2])
            g.case("flat_set", flat_set, b[v], [1, 2, 3], b[w], mutates=[0, 2])
        c = sample(dtype, (3, 3), rng)
        g.case("flat_assign", flat_assign, c, c.T, mutates=[0, 1])
        g.case("flat_assign", flat_assign, c.T, c, mutates=[0, 1])
        g.case("flat_assign", flat_assign, c, c[::-1], mutates=[0, 1])
    m = np.array([True, False, True, True])
    g.case("flat_set", flat_set, m, m, [False, True], mutates=[0, 1])
    p = np.array([1, 2, 0, 3])
    g.case("flat_set", flat_set, p, p, [3, 1], mutates=[0, 1])
    s = np.zeros(3, [("a", "i2"), ("b", "O")])
    objects.case("flat_walk", flat_walk, s)
    objects.case("flat_assign", flat_assign, s, np.array([(1, "x"), (2, "y")], s.dtype), mutates=[0])
    g.case("flat_walk", flat_walk, np.ones((1,) * 32))
    g.case("flat_walk", flat_walk, np.ones((1,) * 33))


# broadcast


def broadcast(args, groups=None, start=0):
    if groups:
        cuts = [0, *groups, len(args)]
        args = [np.broadcast(*args[a:b]) for a, b in zip(cuts, cuts[1:])]
    b = np.broadcast(*args)
    seen = []
    for values in b:
        values = [np.array(v, it.base.dtype) for v, it in zip(values, b.iters)]
        seen.append((values, b.index, [(it.index, it.coords) for it in b.iters]))
        if len(seen) > 30:
            break
    b.reset()
    shapes = [it.base.shape for it in b.iters]
    return b.shape, b.nd, b.ndim, b.size, b.numiter, seen, b.index, shapes


def two_iterators(x, y):
    """One of the iterators is used by itself."""
    b = np.broadcast(x, y)
    next(b)
    it = b.iters[0]
    out = [len(it), it[:], it[-1], it.index, attempt(lambda: it[b.size]), it.copy(), it.__array__()]
    next(b)
    return out, next(it), it.index, b.index


def broadcasts():
    def zeros(*shape):
        return sample("i2", shape, rng)

    f = zeros
    for args in [
        (), (f(),), (f(3),), (f(3), f(2, 3)), (f(2, 1), f(1, 3), f()), (f(0, 3), f(3)),
        (f(6, 7), f(5, 6, 1), f(7), f(5, 1, 7)), (f(1, 3), f(3, 1), f(2)), (f(2), f(3)),
        (f(2), f(1), f(2), f(2, 3)), (f(2, 3).T, f(3, 1)), (f(0), f(2)), (f(1, 0), f(4, 1)),
        ([[1, 2, 3]], [[4], [5]], [6, 7]), ([[1, 2, 3]], [[4], [5]]), (1, [2.0, 3.0]), ("ab", [1]),
        (np.ones((1,) * 32), f(2)), (np.ones((1,) * 33), f(2)), (f(2), np.ones((1,) * 33), f(3)),
        [f(1)] * 64, [f(1)] * 65, (sample("O", 2, rng), f(2, 1)),
    ]:  # fmt: skip
        args = list(args)
        g.case("broadcast", broadcast, args)
        for groups in [1], [2], [1, 2], [0]:
            if len(args) >= groups[-1]:
                g.case("broadcast", broadcast, args, groups)
    g.case("broadcast", broadcast, [f(1)] * 70, [40])
    n = 2**40
    big = np.broadcast_to(np.int8(1), (n, 1)), np.broadcast_to(np.int8(1), (1, n))
    g.case("broadcast", broadcast, list(big))
    for _ in range(60):
        ndim = int(rng.integers(0, 4))
        shape = rng.integers(1, 4, ndim)
        args = []
        for _ in range(int(rng.integers(1, 4))):
            own = [1 if rng.random() < 0.3 else int(n) for n in shape]
            own = own[int(rng.integers(0, ndim + 1)) :]
            if own and rng.random() < 0.1:
                own[0] = 2
            args.append(list(layouts(sample(DTYPES[int(rng.integers(0, 10))], own, rng)))[-1])
        g.case("broadcast", broadcast, args)
        # NumPy forgets the size of the steps for arrays without dimensions, and can crash.
        if len(args) > 1 and args[0].ndim and any(a.size > 1 for a in args[:2]):
            g.case("two_iterators", two_iterators, *args[:2])


# Arrayterator


def arrayterator(a, buf_size, indices=(), elements=True):
    it = np.lib.Arrayterator(a, buf_size)
    for index in indices:
        it = it[index]
    blocks = []

    def run():
        for block in it:
            blocks.append(block)
            if len(blocks) > 60:
                break

    end = attempt(run)
    out = it.shape, it.start, it.stop, it.step, blocks, end, attempt(it.__array__)
    return *out, attempt(lambda: np.array(list(it.flat), a.dtype)) if elements else None


def arrayterators():
    a = np.arange(24).reshape(2, 3, 4)
    for buf_size in None, 0, 1, 2, 3, 4, 5, 8, 11, 12, 13, 24, 100:
        g.case("arrayterator", arrayterator, a, buf_size)
        g.case("arrayterator", arrayterator, a.T[::-1], buf_size)
        g.case("arrayterator", arrayterator, a[:, 0, 0], buf_size)
        g.case("arrayterator", arrayterator, np.zeros((2, 0, 3)), buf_size)
        g.case("arrayterator", arrayterator, np.array(5), buf_size)
    s = slice
    for index in [
        0, 1, 5, -1, s(1, None), s(None, 1), s(None, None, 2), s(1, 3, 2), s(-1, None), s(2, 1),
        s(None, 0), s(None, None, 0), s(None, 100), ..., (), (0, 1), (..., 1), (1, ...),
        (0, ..., 1), (..., s(1, None, 2)), (s(None), 2), (1, 2, 3), (1, 2, 3, 4), (..., ...),
        (s(None), s(1, 3), s(None, None, 3)), (0, 1, 2, ...), (s(1, 2), ..., s(0, 2)),
    ]:  # fmt: skip
        for buf_size in None, 3, 7:
            elements = not (isinstance(index, int) and index in (5, -1))
            g.case("arrayterator", arrayterator, a, buf_size, [index], elements)
    g.case("arrayterator", arrayterator, a, 4, [s(1, None), (s(None), s(1, None))])
    g.case("arrayterator", arrayterator, np.arange(30), 4, [s(2, None, 3), s(1, None, 2)])
    for _ in range(80):
        shape = rng.integers(1, 7, int(rng.integers(1, 5))).tolist()
        a = np.arange(np.prod(shape)).reshape(shape)
        index = []
        for n in shape:
            start, stop, step = int(rng.integers(n)), int(rng.integers(n)) + 1, int(rng.integers(n)) + 1
            index.append(slice(start, stop, step))
        buf_size = int(rng.integers(0, 2 * a.size))
        g.case("arrayterator", arrayterator, a, buf_size)
        g.case("arrayterator", arrayterator, a, buf_size, [tuple(index)])

    # Numbers near the limits of integers, for which Python has none.
    a, big = np.arange(6), 2**62
    for indices in [
        [s(None, None, big)], [s(1, None, 2**63 - 1)],
        [s(big, None)], [s(None, big, 3)], [s(5, None, -1)], [s(-5, None, -1)], [2**63 - 1], [-(2**63)],
    ]:  # fmt: skip
        for buf_size in None, 1, 4, 2**63 - 1:
            g.case("arrayterator", arrayterator, a, buf_size, indices, False)


# Neighbourhood iterators


def neighborhood(*args):
    return helpers.test_neighborhood_iterator(*args)


def stacked(*args):
    return helpers.test_neighborhood_iterator_oob(*args)


def neighborhoods():
    # zero, one, constant, circular, mirror
    modes = range(5)
    for dtype in "i4", "f8", "O":
        x = np.array([[0, 1], [2, 3]], dtype)
        y = np.array([1, 2, 3, 4, 5], dtype)
        z = np.arange(12).reshape(2, 3, 2).astype(dtype)
        for mode in modes:
            fill = np.array(9, dtype)
            to = objects if dtype == "O" and mode < 2 else g
            for bounds in [-1, 0, -1, 1], [0, 0, 0, 0], [-5, 4, 1, 2], [1, 0, 0, 0]:
                to.case("neighborhood", neighborhood, x, bounds, fill, mode, 0)
            for bounds in [-1, 1], [-2, 2], [-13, 11], [2, 3], [-7, -6]:
                # NumPy does not move the coordinates if there is only one.
                for start in 0, 5:
                    to.case("neighborhood", neighborhood, y, bounds, fill, mode, start)
            for start in 2, 5, -1:
                to.case("neighborhood", neighborhood, y[None], [0, 0, -2, 2], fill, mode, start)
                to.case("neighborhood", neighborhood, z.T, [0, 0, -1, 2, -1, 0], fill, mode, start)
            to.case("neighborhood", neighborhood, y[::-2], [-1, 2], fill, mode, 0)
            to.case("neighborhood", neighborhood, x, [-1, 1], fill, mode, 0)
            to.case("neighborhood", neighborhood, z, [-1, 0, -1, 1, 0, 2], fill, mode, 3)
    x = np.array([1.0, 2.0, 3.0])
    pairs = [[-1, 3], [-2, 4], [1, 1], [-1, 1], [0, 2]], [[0, 0], [-1, 1], [-2, 2], [0, 2], [-2, 0]]
    for one, two in ((a, b) for a in pairs[0] for b in [*pairs[1], [-1, 2], [-4, 5]]):
        for m in modes:
            for n in modes:
                if m != 2 and n != 2:
                    g.case("stacked", stacked, x, one, m, two, n)


flat()
broadcasts()
arrayterators()
neighborhoods()
g.save()
objects.save()
strings.save()
