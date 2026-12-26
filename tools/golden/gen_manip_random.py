"""Random calls of everything in `manip`: mixed dtypes, extreme numbers, odd layouts, arguments
that share memory. `SCALE=20` makes a larger file with other numbers, to look for bugs."""

import os
import warnings

import golden
from golden import *  # must come before numpy
import numpy as np
from numpy._core import shape_base
from random_index import INTEGERS, VALUES, pick, positions, random_slice, relayout, values
from random_views import random_shape, random_view

SCALE = int(os.environ.get("SCALE", "1"))
if SCALE > 1:
    golden.MAX_SIZE = 1 << 30
ODD = [np.dtype(c) for c in (">i2", ">f8", ">c8", "S3", "U4", "V3", "i4,f8")]
SOME = VALUES + ODD
DIMS = [(), (), (), (1,), (2,), (3,), (3, 1), (1, 3), (2, 1, 1), (0,), (2, 3)]


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


g = Cases("core", "manip_random", duplicates="skip")
rng = np.random.default_rng(SCALE)


def integer(low, high):
    return int(rng.integers(low, high))


def chance(n):
    return integer(0, n) == 0


def numbers(dtype, shape):
    """Extreme or ordinary values."""
    if chance(2):
        return np.asarray(golden.sample(dtype, shape, rng))
    pool = special(dtype)
    return np.asarray(pool[rng.integers(0, pool.size, shape)])


def end(wide=True):
    """One end of a sequence: a Python number, a NumPy scalar or an array."""
    kind = integer(0, 6)
    if kind == 0:
        return integer(-20, 20)
    if kind == 1:
        return pick(rng, [0.0, -0.0, 0.1, -2.5, 1e-310, 1e308, -1e308, 7.0, 3 + 1j, -1j, 5e-324, 2**53 + 1, 2**63, -(2**63), 2**64 - 1, np.True_])
    x = numbers(pick(rng, VALUES + ODD[:3]), pick(rng, DIMS) if kind > 3 else ())
    return x[()] if kind < 4 else relayout(rng, x)


# --- numbers in a range ---
for _ in range(500 * SCALE):
    options = {"num": pick(rng, [0, 1, 2, 3, 4, 5, 6, 7, 9, 13])}
    if chance(2):
        options["endpoint"] = chance(2)
    if chance(3):
        options["dtype"] = pick(rng, SOME[:-2])
    if chance(3):
        options["axis"] = integer(-3, 3)
    a, b = end(), end()
    g.call("linspace", a, b, retstep=chance(2), **options)
    if chance(2):
        g.call("geomspace", a, b, **options)
    if chance(2):
        a, b = (np.clip(v, -30, 30) if np.asarray(v).dtype.kind == "f" else v for v in (a, b))
        if chance(2):
            options["base"] = pick(rng, [2, 10, 0.5, -3.0, 1e10, np.float32(3), np.int8(2), end()])
        g.call("logspace", a, b, **options)
if SCALE == 1:
    # Results of one sample have the strides of new arrays along its axis.
    a = np.asfortranarray(np.array([[3, 3, 7], [2, 1, 5]], "i2"))
    for name in ("linspace", "logspace", "geomspace"):
        for axis in (0, 1, 2):
            g.call(name, a, 9, num=1, axis=axis)
            g.call(name, a.T, 9, num=1, axis=axis)

# --- insert, delete ---
OBJECTS = [np.array([1], "O"), np.array(1, "O"), np.array([1, 0], "O"), np.array([99], "O"), np.array([None], "O"), np.array([True], "O"), np.array(["a"], "O"), np.array([1.5], "O"), np.array([-1], "O")]
OBJECTS += [np.array([n], f"m8[{unit}]") for n in (1, 99, "NaT") for unit in ("ns", "Y", "s", "D")]
OBJECTS += [np.array([n], f"M8[{unit}]") for n in (1, 99, "NaT") for unit in ("ns", "Y", "s", "D", "h", "W", "ps")]
OBJECTS += [np.array([1.0]), np.array(9.0), np.array(["1"]), np.array([1j]), np.array([b"ab"], "V2"), np.array([(1, 2)], "i4,i4")]
if SCALE == 1:
    for obj in OBJECTS:
        for v in (7, "x", np.ones((3, 3, 3))):
            g.call("insert", np.arange(4), obj, v)
        g.call("insert", np.arange(6).reshape(2, 3), obj, np.ones((4, 4)), axis=0)
        g.call("delete", np.arange(4), obj)
for _ in range(500 * SCALE):
    a = random_view(rng, pick(rng, SOME), 3, 200)
    axis = pick(rng, [None, *range(-a.ndim, a.ndim)])
    n = a.size if axis is None else a.shape[axis]
    kind = integer(0, 6)
    if kind == 0:
        obj = integer(-n - 1, n + 2)
    elif kind == 1:
        obj = random_slice(rng, n)
    elif kind == 2:
        obj = relayout(rng, rng.integers(0, 3, n + (chance(8))) > 0)
    elif kind == 3:
        obj = positions(rng, n, ())
    else:
        obj = positions(rng, n, (integer(0, 6),))
    if chance(2):
        g.call("delete", a, obj, axis=axis)
    shape = [1 if chance(3) else integer(1, 4) if chance(3) else m for m in (a.shape if axis is not None else (n,))]
    v = relayout(rng, values(pick(rng, SOME), tuple(shape[integer(0, len(shape) + 1) :]), 30))
    if chance(4):
        v = a[:1] if a.ndim else a
    g.call("insert", a, obj, v, axis=axis)

# --- join ---
for _ in range(400 * SCALE):
    shape = random_shape(rng, 3)
    first = pick(rng, SOME)
    arrays = []
    for i in range(integer(1, 5)):
        if chance(5) and shape:
            shape = list(shape)
            shape[integer(0, len(shape))] = integer(0, 4)
        dtype = pick(rng, SOME) if chance(3) else first
        arrays.append(relayout(rng, values(dtype, tuple(shape), 1 + 20 * i)))
    name = pick(rng, ["vstack", "hstack", "dstack", "column_stack", "stack", "stack", "append"])
    if name == "append":
        g.call(name, arrays[0], arrays[-1], axis=pick(rng, [None, 0, -1, 1]))
        continue
    options = {}
    if name in ("stack", "vstack", "hstack") and chance(2):
        options["casting"] = pick(rng, ["no", "equiv", "safe", "same_kind", "unsafe"])
        if chance(2):
            options["dtype"] = pick(rng, SOME)
    if name == "stack":
        axis = options["axis"] = integer(-len(shape) - 1, len(shape) + 1)
        if chance(3) and "dtype" not in options:
            whole = list(shape)
            whole.insert(axis % (len(shape) + 1), len(arrays))
            out = relayout(rng, values(pick(rng, VALUES), tuple(whole), 50))
            if not out.flags.writeable:
                continue
            # The parts may be views of the array that they are written to.
            if chance(2) and len({a.shape for a in arrays}) == 1:
                arrays = [np.moveaxis(out, axis, 0)[integer(0, len(arrays))] for _ in arrays]
                arrays = [a if isinstance(a, np.ndarray) else np.array(a) for a in arrays]
            g.call(name, arrays, out=out, mutates="out", **options)
            continue
    g.call(name, arrays, **options)


def nested(level, depth, ndim):
    if level == depth or chance(60):
        if chance(6):
            return pick(rng, [3, 2.5, True, 1j, np.float32(1)])
        shape = tuple(1 if chance(3) else 2 for _ in range(max(0, ndim - integer(0, 2))))
        return relayout(rng, values(pick(rng, SOME[:16]), shape, integer(0, 90)))
    return [nested(level + 1, depth, ndim) for _ in range(integer(0 if chance(40) else 1, 4))]


def slicing(arrays):
    arrays, list_ndim, result_ndim, _ = shape_base._block_setup(arrays)
    return shape_base._block_slicing(arrays, list_ndim, result_ndim)


for _ in range(300 * SCALE):
    arrays = nested(0, integer(1, 4), integer(0, 4))
    g.call("block", arrays)
    g.case("block_slicing", slicing, arrays)

# --- split, tile, roll, flip ---
for _ in range(300 * SCALE):
    a = random_view(rng, pick(rng, SOME), 4, 300)
    if a.ndim:
        n = integer(0, 5)
        sections = pick(rng, [n, rng.integers(-5, 6, n), [int(i) for i in rng.integers(-5, 6, n)], np.zeros(0), positions(rng, 4, (n,)), np.int8(2), np.array(3)])
        g.call(pick(rng, ["split", "array_split"]), a, sections, axis=integer(-a.ndim, a.ndim))
        n = integer(0, 4)
        shift = pick(rng, [integer(-9, 9), rng.integers(-9, 9, n), float(rng.normal()) * 5, np.int8(-3), rng.normal(size=n).astype("f4") * 4])
        g.call("roll", a, shift, axis=pick(rng, [None, integer(-a.ndim, a.ndim), tuple(int(i) for i in rng.integers(-a.ndim, a.ndim, n))]))
        if a.dtype.kind in "biufcSU":
            g.call("trim_zeros", a, trim=pick(rng, ["fb", "f", "b"]), axis=pick(rng, [None, integer(-a.ndim, a.ndim)]))
    if a.size < 30:
        axes = tuple(int(i) for i in rng.integers(-3, 3, integer(0, 3)))
        g.call("flip", a, pick(rng, [None, integer(-3, 3), axes]))
        g.call("rot90", a, k=integer(-5, 6), axes=pick(rng, [(0, 1), axes, (-1, 0)]))
        if a.ndim != 1:  # NumPy's items are copies then
            g.call("unstack", a, axis=integer(-3, 3))
        g.call("tile", a, tuple(int(i) for i in rng.integers(0 if chance(4) else 1, 4, integer(0, 4))))

# --- positions along an axis, with memory shared between all arguments ---
for _ in range(300 * SCALE):
    a = relayout(rng, np.asarray(rng.integers(0, 3, random_shape(rng, 3, (1, 2, 3, 3))).astype(pick(rng, INTEGERS))))
    if a.ndim == 0 or min(a.shape) < 1 or not a.flags.writeable:
        continue
    axis = integer(-a.ndim, a.ndim)
    n = a.shape[axis]
    indices = pick(rng, [np.minimum(a, n - 1), positions(rng, n, tuple(1 if chance(4) else m for m in a.shape))])
    if a.max() < n and chance(2):
        indices = a
    g.call("take_along_axis", a, indices, axis=axis)
    v = pick(rng, [a, a[::-1], np.flip(a), a[:1], 7])
    g.call("put_along_axis", a, indices, v, axis, mutates=0)

# --- matrices ---
for _ in range(400 * SCALE):
    n, m = integer(0, 7), pick(rng, [None, integer(0, 7)])
    k = integer(-8, 9)
    dtype = pick(rng, SOME[:-2])
    g.call(pick(rng, ["eye", "tri"]), n, m, k=k, dtype=dtype)
    g.call(pick(rng, ["tril_indices", "triu_indices"]), n, k=k, m=m)
    a = random_view(rng, pick(rng, SOME), 4, 300)
    g.call(pick(rng, ["tril", "triu"]), a, k=k)
    if a.size < 9:
        g.call(pick(rng, ["diag", "diagflat"]), a, k)
    if chance(3):
        x = numbers(pick(rng, VALUES), integer(0, 6))
        g.call("vander", relayout(rng, x), pick(rng, [None, integer(0, 6)]), increasing=chance(2))
    a = relayout(rng, values(pick(rng, SOME), pick(rng, [(3, 3), (n, n), (n, 3), (3, n), (n, 2), (2, 2, 2), (n, 1)]), 1))
    if not a.flags.writeable:
        continue
    v = numbers(pick(rng, VALUES), pick(rng, [(), 1, 2, 5, (2, 2)])) if a.dtype.kind in "biufc" else values(a.dtype, 2, 60)
    if chance(3):
        v = pick(rng, [a, a[::-1], a[:, :1], a.T, a[1:]])
    g.call("fill_diagonal", a, v, wrap=chance(2), mutates=0)
if SCALE == 1:
    # The 1 is converted even if there is no place for it, unless the diagonal is right of
    # the matrix.
    for dtype in ("M8", "m8", "V3", "S0", "M8[s]"):
        for n, m, k in ((0, None, 0), (3, None, -5), (3, 0, -1), (3, None, 5), (3, None, 2), (3, 0, 0)):
            g.call("eye", n, m, k=k, dtype=np.dtype(dtype))
for low in (127, 128, 32767, 32768, 2**31 - 1, 2**31):
    for k in (low - 1, low, low + 1, -low, -low - 1, -low + 1):
        if SCALE == 1:
            g.call("tri", 3, 3, k=k, dtype=np.dtype("i1"))
            g.call("triu_indices", 2, k=k, m=2)
            g.call("tril", np.ones((2, 2), "i1"), k=k)


# --- grids ---
def bound():
    kind = integer(0, 5)
    if kind == 0:
        return None
    if kind < 3:
        return integer(-9, 9)
    if kind == 3:
        return pick(rng, [0.5, -1.25, 3.0, 1e-3, 2.0**60, -7.5, 1j, np.True_, 2**40])
    x = numbers(pick(rng, VALUES), ())[()]
    parts = complex(x).real, complex(x).imag
    return x if all(abs(v) < 9 for v in parts) else x.dtype.type(3)


def key():
    step = pick(rng, [None, None, 1, 2, -1, 0.5, -0.3, 3j, 1j, 7j, 4.9j, np.float32(0.3), np.int8(2), np.complex64(3j), np.uint8(2), np.float16(0.7), 0])
    return slice(bound(), bound(), step)


def small(s):
    """Few enough points? `arange` of truth values differs: the port takes them as Python's."""
    numbers = [v for v in (s.start, s.stop) if v is not None]
    truths = [isinstance(v, np.bool_) for v in numbers]
    if all(truths) and numbers or any(truths) and (s.step == 0 or any(isinstance(v, complex) for v in numbers)):
        return False
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            step = 1 if s.step is None else s.step
            return isinstance(step, (complex, np.complexfloating)) or not abs(((s.stop or 0) - (s.start or 0)) / step) > 30
    except (TypeError, ZeroDivisionError, OverflowError):
        return True


for _ in range(400 * SCALE):
    keys = [k for k in (key() for _ in range(integer(1, 4))) if small(k)]
    for name in ("mgrid", "ogrid"):
        g.case(name, lambda *keys: getattr(np, name)[keys], *keys)
    if keys:
        g.case("grid_slice", lambda key: np.mgrid[key], keys[0])


if SCALE == 1:
    f2, f4, f8, u8 = np.float16, np.float32, np.float64, np.uint64
    fixed = [
        # Python's `complex` takes `float64` for a `float`.
        (slice(f8(1), 1j, 0.5), slice(0, 2)),
        (slice(0, 2 + 2j, f8(0)),),
        (slice(0, 2 + 2j, f4(0)),),
        (slice(f8(1), 2 + 2j, f8(1)),),
        # Python's numbers are converted first, which can overflow.
        (slice(1e18, f2(3), 3j), slice(0, 2)),
        (slice(f2(0), 2, 70000), slice(0, 2)),
        (slice(f4(1), 1, 1e300),),
        (slice(0, np.int8(3), 1e300),),
        (slice(0, np.int8(3), 300),),
        # The last operation of a grid is the first that needs a small number.
        (slice(2, u8(0), f2(0.7)), slice(0.5, 1j, -0.3)),
        (slice(0, 2**64), slice(0, -1)),
        (slice(0, -1), slice(0, 2.0**70)),
        (slice(0, -(2**70)), slice(0, 2)),
        (slice(0, 1, 2.0**64 * 1j), slice(0, 2)),
        (slice(0, 1, 2.0**64 * 1j),),
        (slice(0, 2**62), slice(0, 2)),
        (slice(None, 1, 2.0**64 * 1j), slice(None, None, 3j)),
    ]
    for keys in fixed:
        for name in ("mgrid", "ogrid"):
            g.case(name, lambda *keys: getattr(np, name)[keys], *keys)
        g.case("grid_slice", lambda key: np.mgrid[key], keys[0])
        g.case("r_", lambda *keys: np.r_[keys], keys[0])


def concatenator(name):
    def get(*key):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            return np.asarray(getattr(np, name)[key])

    return get


NUMBERS = ["-9", "-3", "-2", "-1", "0", "1", "2", "3", "5"]
HUGE = ["99999999999999999999", "-99999999999999999999", "1099511627776", "-1099511627776", "2147483647", "-2147483648", "65", "64"]
for _ in range(500 * SCALE):
    items = []
    if chance(2):
        n = integer(1, 4)
        items.append(",".join(pick(rng, HUGE if chance(25) else NUMBERS) for _ in range(n)) if chance(8) or n == 1 else ",".join([pick(rng, NUMBERS[2:7]), pick(rng, NUMBERS[4:]), pick(rng, NUMBERS)][:n]))
    elif chance(8):
        items.append(pick(rng, ["r", "c"]))
    side = random_shape(rng, 3)
    for _ in range(integer(1, 4)):
        kind = integer(0, 6)
        s = key()
        if kind == 0:
            items.append(pick(rng, [1, -3, 2.5, np.True_, 2j, 300, 2**40, numbers(pick(rng, VALUES), ())[()]]))
        elif kind == 1 and small(s):
            items.append(s)
        else:
            shape = side if chance(2) else side[integer(0, len(side) + 1) :]
            items.append(relayout(rng, values(pick(rng, VALUES), shape, 9)))
    if len(items) == 1 and isinstance(items[0], str):
        continue
    name = pick(rng, ["r_", "c_"])
    g.case(name, concatenator(name), *items)
for text in HUGE:
    for directive in (text, "0," + text, "0,2," + text, "0,1," + text, "0,3," + text):
        if SCALE == 1:
            for item in (1, np.arange(2), slice(0, 2)):
                g.case("r_", concatenator("r_"), directive, item)

for _ in range(200 * SCALE):
    xi = [relayout(rng, values(pick(rng, SOME), random_shape(rng, 1) if chance(4) else integer(1, 4), 1 + 9 * i)) for i in range(integer(1, 5))]
    g.call("meshgrid", *xi, indexing=pick(rng, ["xy", "ij"]), sparse=chance(2), copy=chance(2))
    g.call("ix_", *(x if chance(3) else rng.integers(0, 2, x.size) > 0 for x in xi))
    g.call("indices", random_shape(rng, 3), dtype=pick(rng, VALUES), sparse=chance(2))
if SCALE == 1:
    for n in (32, 33, 64):
        for sparse in (False, True):
            for copy in (False, True):
                g.call("meshgrid", *[np.arange(1)] * n, sparse=sparse, copy=copy)
    for n in (32, 33, 63, 64):
        g.call("ix_", *[np.arange(1)] * n)
        for name in ("mgrid", "ogrid"):
            g.case(name, lambda *keys: getattr(np, name)[keys], *[slice(0, 1)] * n)
g.save()
