"""Random elementwise calls: everything that a call can have, combined at random.

`UFUNC_RANDOM_CASES=50000` makes a larger sweep, and `UFUNC_RANDOM_SEED` another one (do not
commit their files). Sweeps contain inexact complex products, which depend on the CPU: replay
them with `RUSTYNUMPY_CPU=base`, or generate them with an empty `NPY_DISABLE_CPU_FEATURES`.
"""

import os

import golden
from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_random", duplicates="skip")
CASES = int(os.environ.get("UFUNC_RANDOM_CASES", 0))
if CASES:
    golden.MAX_SIZE = 1 << 30
rng = np.random.default_rng(int(os.environ.get("UFUNC_RANDOM_SEED", 20260)))
UFUNCS = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}
DTYPES = "? b B h H i I l L q Q e f d F D >i2 >u4 >i8 >f2 >f4 >f8 >c8 >c16".split()
WEAK = [0, 1, -1, 3, 127, 128, 255, 256, -129, 40000, 2**24 + 1, 2**31, -(2**31) - 1, 2**53 + 1,
        2**63 - 1, 2**63, 2**64 - 1, 2**64, -(2**63), -(2**63) - 1, 0.1, -0.0, 65519.5, 65520.0,
        1e-8, 3.5e38, 1e300, float("inf"), float("nan"), 1j, 0.1 - 0.3j, 1e39j, True, False]

EXACT = False  # numbers whose complex products are the same with and without fused operations


def pick(items, p=None):
    return items[int(rng.choice(len(items), p=p))]


def elements(dtype, n):
    """Special values, all bit patterns, or numbers of moderate size with many digits."""
    dt = np.dtype(dtype)
    native = dt.newbyteorder("=")
    kind = rng.integers(0, 10)
    if EXACT:
        a = rng.integers(0, 12, n)
    elif kind < 3:
        a = rng.choice(special(native), n)
    elif kind < 5 and dt.kind in "iu":
        a = np.frombuffer(rng.bytes(n * dt.itemsize), native)
    elif dt.kind in "biu":
        a = rng.integers(0, 2 if dt.kind == "b" else 100, n)
    else:
        a = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)
        if dt.kind == "c":
            a = a + 1j * rng.standard_normal(n)
        if kind < 5:  # some overflow
            limit = np.finfo(native).max
            a = np.where(rng.random(n) < 0.2, float(limit) * rng.uniform(0.3, 1), a)
    with np.errstate(all="ignore"):
        return a.astype(dt)


def arrange(dtype, shape, plain=0.4):
    """Array of this shape somewhere in a block, with any steps and order of axes."""
    dt = np.dtype(dtype)
    if rng.random() < plain:
        a = elements(dt, int(np.prod(shape))).reshape(shape)
        return np.array(a, order=pick("CCF"))
    perm = rng.permutation(len(shape))
    steps = [pick([1, 1, 1, -1, 2, -2, 3]) for _ in shape]
    full = [n * abs(s) + int(rng.integers(0, 2)) for n, s in zip(shape, steps)]
    block = elements(dt, int(np.prod(full))).reshape([full[i] for i in perm])
    a = block.transpose(np.argsort(perm)) if shape else block
    a = a[(*(slice(None, None, s) for s in steps), ...)][(*(slice(0, n) for n in shape), ...)]
    if rng.random() < 0.15 and a.size and dt.itemsize > 1:
        raw = np.zeros(a.nbytes + 1, "u1")
        moved = np.ndarray(a.shape, dt, raw, 1)
        moved[...] = a
        return moved
    return a


def drop_axes(shape):
    """A shape that broadcasts to `shape`."""
    if rng.random() < 0.5:
        return shape
    shape = tuple(1 if rng.random() < 0.35 else n for n in shape)
    return shape[int(rng.integers(0, len(shape) + 1)) :] if rng.random() < 0.5 else shape


LENGTHS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 40, 65, 130]
WEIGHTS = np.array([0.4] + [2] * 6 + [1] * 9)


def random_shape():
    while True:
        ndim = pick([0, 1, 2, 3, 4], [0.08, 0.35, 0.32, 0.17, 0.08])
        shape = tuple(int(n) for n in rng.choice(LENGTHS, ndim, p=WEIGHTS / WEIGHTS.sum()))
        if np.prod(shape) <= 300:
            return shape


def overlapping(shape, dtype, others):
    """An output that shares memory with one of the inputs, or None."""
    for a in others:
        if isinstance(a, np.ndarray) and a.dtype == dtype and a.shape == shape and a.size:
            kind = rng.integers(0, 4)
            if kind == 0:
                return a
            root = a if a.base is None else a.base
            if not (isinstance(root, np.ndarray) and root.dtype == a.dtype):
                return a
            if kind == 1 and a.ndim:
                axis = int(rng.integers(0, a.ndim))
                return np.flip(a, axis)
            if kind == 2 and root.size >= a.size:
                return root.reshape(-1)[root.size - a.size :].reshape(shape)
            return a
    return None


def bufsized(name, bufsize, mode):
    def call(*args, **kwargs):
        old = np.setbufsize(bufsize)
        try:
            with np.errstate(all=mode):
                result = UFUNCS[name](*args, **kwargs)
        finally:
            np.setbufsize(old)
        if "where" in kwargs and "out" not in kwargs:  # elements that NumPy does not set
            result = np.asarray(result)
            result[~np.broadcast_to(kwargs["where"], result.shape)] = 0
        return result

    return call


def random_case():
    global EXACT
    name = pick(["add", "add", "subtract", "multiply", "multiply"])
    EXACT = name == "multiply" and not CASES and rng.random() < 0.3
    if name == "multiply" and not CASES and not EXACT:
        dtypes, weak = [d for d in DTYPES if d[0] not in "FD" and "c" not in d], WEAK[:-5]
    else:
        dtypes, weak = DTYPES, [1, 3, 2.5, 2j, -1 + 2j] if EXACT else WEAK
    shape = random_shape()
    args = []
    first = pick(dtypes)
    for i in range(2):
        dtype = first if rng.random() < 0.5 else pick(dtypes)
        args.append(pick(weak) if rng.random() < 0.12 else arrange(dtype, drop_axes(shape)))
    if rng.random() < 0.01:
        shape = random_shape()  # hardly fits
    kwargs = {}
    if rng.random() < 0.5:
        dtype = pick([a.dtype for a in args if isinstance(a, np.ndarray)] + DTYPES[-14:])
        full = np.broadcast_shapes(*(np.shape(a) for a in args)) if rng.random() < 0.95 else shape
        out = overlapping(full, dtype, args) if rng.random() < 0.5 else None
        kwargs["out"] = out if out is not None else arrange(dtype, full)
    if rng.random() < 0.25:
        kwargs["where"] = arrange("?", drop_axes(shape))
    if rng.random() < 0.5:
        kwargs["casting"] = pick(["no", "equiv", "safe", "same_kind", "unsafe", "unsafe", "unsafe"])
    if rng.random() < 0.3:
        kwargs["order"] = pick("CFAK")
    if rng.random() < 0.15:
        kwargs["dtype"] = np.dtype(pick([d for d in dtypes if len(d) == 1]))
    elif rng.random() < 0.05:
        kwargs["signature"] = pick(["dd->d", "ff->f", "ii->i", "ll->l", "ee->e"])
    bufsize = pick([16, 16, 32, 48, 112, 8192])
    mode = pick(["warn", "warn", "warn", "raise", "ignore"])
    try:
        g.case(f"{name} {bufsize} {mode}", bufsized(name, bufsize, mode), *args,
               mutates=("out",) if "out" in kwargs else (), **kwargs)
    except Unencodable as e:
        if "copy small views" not in str(e):
            raise


# Which errors are reported in whose name, and in which order: a single element is converted
# at once, others in chunks. An output that is written through a copy stays as it is if the
# loop raises.
big, line = np.array(1e300), np.arange(12, dtype="f8")
for mode in ("warn", "raise"):
    call = bufsized("add", 16, mode)
    g.case(f"add 16 {mode}", call, np.ones((2, 3)), big, dtype=np.dtype("f4"), casting="unsafe")
    g.case(f"add 16 {mode}", call, np.ones((2, 0)), big, dtype=np.dtype("f4"), casting="unsafe")
    huge = line * 1.5e307
    g.case(f"add 16 {mode}", call, huge, huge, out=huge[::-1], mutates=("out",))
    one = np.array([1e308, 5.0])[:1]
    g.case(f"add 16 {mode}", call, one, one[::-1], out=one, mutates=("out",))
# Conversions warn even if there are no elements.
empty = np.zeros((3, 0), "c8")
for out in ("f8", "c8", ">c16"):
    g.case("add 16 warn", bufsized("add", 16, "warn"), empty, empty, dtype=np.dtype("f8"),
           casting="unsafe", out=np.zeros((3, 0), out))

while len(g.lines) < (CASES or 450):
    random_case()
g.save()
