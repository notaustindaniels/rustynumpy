"""Golden cases for random sequences of view operations on arrays with arbitrary strides.

Each case starts from a view of a block of bytes with any strides that stay inside
(overlapping, unaligned, zero, negative) and applies up to five operations.
"""

import sys

import golden

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view

DTYPES = [np.dtype(d) for d in "? i1 >i2 i4 f8 >c8 c16 S3 U1 V5 M8[s] V0".split()]
DTYPES += [
    np.dtype([("a", ">i2"), ("b", "f4")]),
    np.dtype([("a", "i1"), ("b", "i4", (2,))], align=True),
    np.dtype({"names": ["a", "b"], "formats": ["i4", "(2,)i2"], "offsets": [2, 0], "itemsize": 12}),
    np.dtype([]),
]
# With gaps, whose bytes a copy need not keep.
PADDED = [d for d in DTYPES if d.names and sum(d[n].itemsize for n in d.names) < d.itemsize]
TARGETS = DTYPES + [np.dtype("S0"), np.dtype(("i2", (2,))), np.dtype(("u1", (2, 2))), np.dtype(("i1", (0,))), np.dtype("V"), np.dtype("U")]


def strided(rng, dtype):
    """View of a block of random bytes with arbitrary strides."""
    while True:
        ndim = int(rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 6]))
        shape = tuple(int(n) for n in rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 0], size=ndim))
        item = max(dtype.itemsize, 1)
        unit = item if rng.integers(0, 4) else 1
        kind = rng.integers(0, 3)
        if kind == 0:  # a permuted dense layout, possibly with a gap
            strides, step = [0] * ndim, item
            for i in rng.permutation(ndim).tolist():
                strides[i] = step * int(rng.choice([1, 1, 1, -1]))
                step *= shape[i] + int(rng.integers(0, 6) == 0) or 1
        else:
            strides = [unit * int(s) for s in rng.integers(-6, 13, size=ndim)]
            if kind == 1:
                strides = [s if rng.integers(0, 3) else 0 for s in strides]
        low = sum(min(s * (n - 1), 0) for n, s in zip(shape, strides) if n)
        high = sum(max(s * (n - 1), 0) for n, s in zip(shape, strides) if n) + dtype.itemsize
        if high - low <= 500:
            break
    lead = int(rng.choice([0, 0, 8, 1, 3]))
    block = rng.integers(0, 256, size=max(high - low, 1) + lead + int(rng.integers(0, 9)), dtype="u1")
    if dtype == "?":
        block &= 1
    if dtype.kind == "U":
        block[:] = 0
    return np.ndarray(shape, dtype, block, lead - low, strides)


def factors(rng, size, max_ndim=6):
    shape = [1] * int(rng.integers(1, max_ndim + 1))
    f = 2
    while size > 1:
        if size % f:
            f += 1
            continue
        shape[int(rng.integers(0, len(shape)))] *= f
        size //= f
    return shape


def restridable(a):
    """Can the strides be changed at will?

    Not in results of `as_strided`, which NumPy takes for the whole memory while the
    port knows better, and not if the memory has padding, whose bytes are arbitrary.
    """
    while isinstance(a.base, np.ndarray) and a.dtype not in PADDED:
        a = a.base
    return a.base is None and a.dtype not in PADDED


def random_op(rng, a):
    """Name and arguments of an operation that has a good chance to work on `a`."""
    n = a.ndim
    axis = lambda: int(rng.integers(-n - (rng.integers(0, 12) == 0), max(n, 1)))  # noqa: E731
    order = str(rng.choice(list("CCFAK")))
    dtype = TARGETS[int(rng.integers(0, len(TARGETS)))]
    name = str(rng.choice(OPS))
    if a.dtype in PADDED and name in ("view", "set_dtype", "getfield"):
        name = "field"
    if name == "imag" and a.itemsize == 0:
        name = "real"  # NumPy marks only views without itemsize as contiguous in both orders
    if name in ("as_strided", "set_strides", "setflags") and not restridable(a):
        name = "t"
    if name in ("reshape", "set_shape", "resize"):
        shape = factors(rng, a.size)
        if a.size == 0:
            shape = [int(i) for i in rng.integers(0, 4, size=len(shape))]
        kind = rng.integers(0, 8)
        if kind == 0:
            shape[int(rng.integers(0, len(shape)))] = -1
        elif kind == 1 and a.size == 1:
            shape = []
        elif kind == 2:
            shape[int(rng.integers(0, len(shape)))] += int(rng.choice([1, -1, 2**61 if a.size else 2]))
        if name == "resize" and 0 in shape:
            shape = [max(k, 0) for k in shape]  # negative lengths are kept behind a zero
        if name == "reshape":
            return name, shape, order, [None, None, False, True][int(rng.integers(0, 4))]
        return name, shape
    if name == "copy" and order == "K":
        order = "A"  # the tests of creation look at the layout of such copies
    if name in ("ravel", "flatten", "copy"):
        return name, order
    if name in ("transpose", "moveaxis"):
        axes = [int(i) - n * int(rng.integers(0, 2)) for i in rng.permutation(n)]
        if name == "transpose":
            return name, axes
        return name, axes[: n // 2 + 1], [int(i) for i in rng.permutation(n)][: n // 2 + 1]
    if name in ("swapaxes", "rollaxis"):
        return name, axis(), axis()
    if name == "squeeze":
        ones = [i for i, k in enumerate(a.shape) if k == 1]
        return name, [None, tuple(ones[:2]), axis()][int(rng.integers(0, 3))]
    if name == "expand_dims":
        return name, tuple(int(i) for i in rng.integers(-n - 2, n + 2, size=int(rng.integers(0, 3))))
    if name in ("view", "set_dtype", "getfield"):
        return name, dtype, int(rng.integers(-1, 4)) * 2
    if name == "field":
        return name, str(rng.choice(["a", "b"]))
    if name == "broadcast_to":
        lead = [int(i) for i in rng.integers(0, 4, size=int(rng.integers(0, 3)))]
        return name, lead + [int(rng.integers(0, 4)) if k == 1 or rng.integers(0, 20) == 0 else k for k in a.shape]
    if name == "broadcast_arrays":
        return name, [int(rng.integers(1, 4)) if k == 1 else 1 for k in a.shape]
    if name == "as_strided":
        k = int(rng.integers(0, 4))
        unit = max(a.itemsize, 1)
        shape = None if rng.integers(0, 4) == 0 else [int(i) for i in rng.integers(0, 4, size=k)]
        k = n if shape is None else k
        strides = None if rng.integers(0, 4) == 0 else [int(i) * unit for i in rng.integers(-2, 4, size=k)]
        return name, shape, strides, bool(rng.integers(0, 4))
    if name == "sliding_window_view":
        axes = None if rng.integers(0, 2) else [axis() for _ in range(int(rng.integers(0, 3)))]
        k = n if axes is None else len(axes)
        return name, [int(i) for i in rng.integers(0, 3, size=k)], axes, bool(rng.integers(0, 2))
    if name == "set_strides" and a.size:
        return name, [int(i) * a.itemsize for i in rng.integers(-2, 4, size=n)]
    if name == "setflags":
        # `uic=False` would take the base away from the view.
        flags = [[None, None, True, False][int(i)] for i in rng.integers(0, 4, size=3)]
        return name, *flags[:2], flags[2] or None
    return (name,) if name != "set_strides" else ("t",)


def apply(a, op):
    name, *args = op
    f = {
        "reshape": lambda s, order, copy: a.reshape(s, order=order, copy=copy),
        "ravel": a.ravel,
        "flatten": a.flatten,
        "copy": a.copy,
        "transpose": a.transpose,
        "t": lambda: a.T,
        "mT": lambda: a.mT,
        "moveaxis": lambda s, d: np.moveaxis(a, s, d),
        "swapaxes": a.swapaxes,
        "rollaxis": lambda i, start: np.rollaxis(a, i, start),
        "squeeze": a.squeeze,
        "expand_dims": lambda axis: np.expand_dims(a, axis),
        "atleast_1d": lambda: np.atleast_1d(a),
        "atleast_2d": lambda: np.atleast_2d(a),
        "atleast_3d": lambda: np.atleast_3d(a),
        "view": lambda d, _: a.view(d),
        "getfield": lambda d, offset: a.getfield(d, offset),
        "field": lambda name: a[name],
        "real": lambda: a.real,
        "imag": lambda: a.imag,
        "byteswap": a.byteswap,
        "broadcast_to": lambda s: np.broadcast_to(a, s),
        "broadcast_arrays": lambda s: np.broadcast_arrays(a, np.empty(s))[0],
        "as_strided": lambda s, st, w: as_strided(
            a, s, st, writeable=w, check_bounds=0 not in (a.shape if s is None else s)
        ),
        "sliding_window_view": lambda s, axis, w: sliding_window_view(a, s, axis, writeable=w),
    }.get(name)
    if f is not None:
        return f(*args)
    if name == "resize":
        a = a.copy(order="A")
        a.resize(*args)
        return a
    a = a.view()
    if name == "setflags":
        a.setflags(*args)
    elif name == "set_shape":
        a._set_shape(*args)
    elif name == "set_strides":
        a.strides = args[0]
    else:
        a._set_dtype(args[0])
    return a


OPS = """reshape reshape reshape reshape ravel flatten copy transpose t mT moveaxis swapaxes rollaxis squeeze
expand_dims atleast_1d atleast_2d atleast_3d view view getfield field real imag byteswap broadcast_to
broadcast_arrays as_strided as_strided sliding_window_view set_shape set_strides set_dtype setflags resize""".split()


def chain(a, ops):
    first = a
    for op in ops:
        a = apply(a, op)
    shared = np.may_share_memory(first, a), np.shares_memory(first, a)
    # Without a size, elements are contiguous in any order; NumPy says so for views only.
    return a, a.flags.num if a.itemsize else a.flags.num & ~7, shared


def special():
    """What random chains meet rarely."""
    x = np.arange(24, dtype="i2")
    for shape, strides in (
        ((3, 1, 2), (4, 0, 12)), ((3, 1, 2), (4, 2, 12)), ((3, 2), (0, 2)), ((2, 3), (4, 0)), ((2, 3, 2), (-2, 0, 8)),
        ((1, 3, 2), (2, 4, 8)), ((2, 1, 2), (8, 2, 4)), ((2, 2, 2), (4, 0, 4)),
        ((2, 2, 1), (4, 0, 12)), ((2, 2, 2), (0, 4, 8)),
    ):
        a = np.ndarray(shape, x.dtype, x, 6, strides)
        yield a, [("flatten", "K")]
        yield a, [("ravel", "K")]
    shared = ("broadcast_arrays", [3])
    yield x[:1], [shared, ("as_strided", [2], [0], True)]
    yield x[:1], [shared, ("sliding_window_view", [2], None, True)]
    yield x[:1], [shared, ("setflags", False, None, None), ("broadcast_arrays", [3, 1])]
    yield x[:1], [shared, ("broadcast_to", [1, 3]), ("broadcast_arrays", [2, 1])]
    yield np.zeros((0, 3), "c16"), [("imag",), ("sliding_window_view", [0, 1], None, False)]


def main(topic, count, seed=0):
    if count > 5000 and "--check" not in sys.argv:
        golden.MAX_SIZE = 1 << 30
    g = Golden("core", topic, duplicates="skip")
    for a, ops in special():
        g.case("chain", chain, a, ops)
    rng = np.random.default_rng([zlib.crc32(topic.encode()), seed])
    for _ in range(count):
        a = strided(rng, DTYPES[int(rng.integers(0, len(DTYPES)))])
        ops, x = [], a
        for _ in range(int(rng.integers(1, 6))):
            op = random_op(rng, x)
            ops.append(op)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y = apply(x, op)
            except (ValueError, TypeError, AttributeError, IndexError, MemoryError):
                if rng.integers(0, 6) == 0:
                    break
                ops.pop()
                continue
            if y.dtype.char in "SU" and y.itemsize == 0 or max(y.nbytes, y.size) > 3000 or y.ndim > 12:
                ops.pop()
                break
            x = y
        if ops:
            g.case("chain", chain, a, ops)
    g.save()


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["array_chains"]), *(int(i) for i in sys.argv[2:] or ["3000"]))
