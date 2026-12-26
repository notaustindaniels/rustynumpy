"""What the generators of reductions share (gen_reductions*.py)."""

from golden import Unencodable, special

import numpy as np

REDUCTIONS = ["sum", "prod", "max", "min", "any", "all", "ptp", "mean", "var", "std"]
ARGS = ["argmax", "argmin"]
CUMULATIVE = ["cumsum", "cumprod"]


def is_complex_product(name, args, kwargs):
    """Products of complex numbers depend on the CPU level."""
    dtypes = [getattr(x, "dtype", None) for x in [*args, kwargs.get("out")]] + [kwargs.get("dtype")]
    return "prod" in name and any(getattr(d, "kind", "") == "c" for d in dtypes)


def recorder(g, products=None):
    """Record in `g`, and products of complex numbers in `products`.

    `call("mean raise", a, axis=0)` records `np.mean(a, axis=0)` under `errstate(all="raise")`."""

    def call(op, *args, method=False, **kwargs):
        name, *words = op.split()
        fn = getattr(np.ndarray if method else np, name)

        def run(*args, **kwargs):
            size = np.getbufsize()
            state = {"all": "warn", "under": "ignore"}
            for word in words:
                if word != "buffer":
                    state = {"all": word}
            try:
                if "buffer" in words:
                    np.setbufsize(16)
                with np.errstate(**state):
                    return fn(*args, **kwargs)
            finally:
                np.setbufsize(size)

        mutates = ("out",) if kwargs.get("out") is not None else ()
        to = products if products and is_complex_product(name, args, kwargs) else g
        try:
            return to.case(op, run, *args, mutates=mutates, **kwargs)
        except Unencodable as e:
            # Results of longdouble that a double cannot hold.
            if "longdouble" not in str(e):
                raise

    return call


def values(dtype, shape, rng):
    """Array of numbers with few digits, whose sums depend on the order."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return np.asarray(rng.integers(0, 2, shape)).astype(dtype)
    if dtype.kind in "iu":
        return np.asarray(rng.integers(0 if dtype.kind == "u" else -100, 100, shape)).astype(dtype)
    if dtype.char in "gG":
        # Sums that are exact: the port computes with double precision.
        return np.asarray(rng.integers(-4, 5, shape)).astype(dtype)
    if dtype.kind == "c":
        part = np.zeros(0, dtype).real.dtype
        return np.asarray(values(part, shape, rng) + 1j * values(part, shape, rng)).astype(dtype)
    high = 2 if dtype.itemsize == 2 else 4
    scale = 10.0 ** rng.integers(-2, high, shape)
    return np.asarray(np.round(rng.uniform(-1, 1, shape) * scale, 3)).astype(dtype)


def reduced_shape(shape, axis, keepdims=False):
    """Shape of a reduction over a valid axis."""
    ndim = len(shape)
    axes = range(ndim) if axis is None else [axis] if isinstance(axis, int) else axis
    axes = {a % ndim for a in axes} if ndim else set()
    if keepdims:
        return tuple(1 if i in axes else n for i, n in enumerate(shape))
    return tuple(n for i, n in enumerate(shape) if i not in axes)


def some_axes(rng, ndim, none=0.3):
    """`None`, an axis or a tuple of axes."""
    if rng.random() < none:
        return None
    if ndim and rng.random() < 0.6:
        return int(rng.integers(-ndim, ndim))
    chosen = [a for a in range(ndim) if rng.random() < 0.5]
    rng.shuffle(chosen)
    return tuple(int(a) - ndim * int(rng.integers(0, 2)) for a in chosen)


def output(rng, dtype, shape):
    """Output with some layout and something in it."""
    kind = rng.integers(0, 5)
    if kind == 0:
        a = np.zeros(tuple(2 * n for n in shape), dtype)[(*(slice(None, None, 2) for _ in shape), ...)]
    elif kind == 1:
        a = np.zeros(shape, dtype)[(*(slice(None, None, -1) for _ in shape), ...)]
    else:
        a = np.zeros(shape, dtype, order="F" if kind == 2 else "C")
    a[...] = 1
    return a


def specials(dtype):
    """Short arrays of special values, which do not all hide in one NaN."""
    a = special(dtype)
    yield a
    if a.dtype.kind in "fc":
        yield a[np.isfinite(a)]
        yield a[~np.isnan(a)]
        with np.errstate(all="ignore"):
            yield a[np.abs(a) < 100]
