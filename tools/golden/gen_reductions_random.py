"""Golden files for random calls of reductions (crates/core/tests/reductions), and for arrays
that are too large for a file: both sides compute their elements."""

from golden import Golden

import numpy as np
from random_views import random_view
from reductions import ARGS, CUMULATIVE, REDUCTIONS, output, recorder, reduced_shape, some_axes, values

g = Golden("core", "reductions_random", duplicates="skip")
products = Golden("core", "reductions_random_products", duplicates="skip")
call = recorder(g, products)
rng = g.rng
DTYPES = ["f", "f", "d", "d", "F", "D", "e", ">f4", ">f8", "h", "i", "l", "B", "Q", "?", ">c8"]


def view(dtype, max_bytes=300):
    a = random_view(rng, dtype, max_bytes=max_bytes, broadcast=False)
    root = a
    while isinstance(root.base, np.ndarray):
        root = root.base
    root[...] = values(root.dtype, root.shape, rng)
    if a.ndim < 4 and rng.integers(0, 12) == 0:
        a = np.broadcast_to(a, (int(rng.integers(1, 4)), *a.shape))
    return a


def pick(items):
    return items[int(rng.integers(0, len(items)))]


for i in range(5000):
    name = pick(["mean", "mean", "var", "var", "var", "std", "std", "ptp", "sum", "max", "any", "prod"])
    a = view(pick(DTYPES))
    axis = some_axes(rng, a.ndim)
    kwargs = {"axis": axis}
    if name not in ("ptp", "max", "any") and rng.random() < 0.3:
        kwargs["dtype"] = np.dtype(pick("fdeFDi"))
    if rng.random() < 0.3:
        kwargs["keepdims"] = True
    if rng.random() < 0.25:
        shape = reduced_shape(a.shape, axis, kwargs.get("keepdims"))
        kwargs["out"] = output(rng, pick(["f", "d", "e", ">f8", "F", "l"]), shape)
    if name not in ("ptp", "max") and rng.random() < 0.25:
        shape = a.shape[int(rng.integers(0, a.ndim + 1)) :]
        kwargs["where"] = np.asarray(rng.integers(0, 3, shape) > 0)
    if name in ("var", "std"):
        if rng.random() < 0.3:
            kwargs[pick(["ddof", "correction"])] = pick([1, 2, 0.5, 1.0])
        if rng.random() < 0.15:
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kwargs["mean"] = np.mean(a, axis=axis, keepdims=True)
    call(name + pick(["", "", " buffer"]), a, **kwargs)

for i in range(1500):
    name = pick(ARGS + CUMULATIVE)
    a = view(pick(DTYPES))
    if rng.random() < 0.5:
        # Few values: the first of several equal ones counts.
        a = np.asarray(a.real.astype("i8") % 3).astype(a.dtype, order="K")
        if a.dtype.kind in "fc" and rng.random() < 0.4:
            a[np.asarray(rng.integers(0, 6, a.shape)) == 0] = np.nan
    axis = None if not a.ndim or rng.random() < 0.2 else int(rng.integers(-a.ndim, a.ndim))
    kwargs = {"axis": axis}
    if name in ARGS and rng.random() < 0.3:
        kwargs["keepdims"] = True
    if name in CUMULATIVE and rng.random() < 0.3:
        kwargs["dtype"] = np.dtype(pick("fdeFDi"))
    if rng.random() < 0.3:
        if name in ARGS:
            shape = reduced_shape(a.shape, axis, kwargs.get("keepdims"))
        else:
            shape = a.shape if axis is not None else (a.size,)
        kwargs["out"] = output(rng, pick(["l", "l", ">i8", "i", "b", "d", "I"]), shape)
    call(name, a, **kwargs)

for i in range(700):
    a = view(pick(DTYPES))
    kwargs = {"decimals": int(rng.integers(-3, 5))}
    if rng.random() < 0.3:
        kwargs["out"] = output(rng, pick(["f", "d", ">f8", "D", "l"]), a.shape)
    call("round", a, **kwargs)
    if a.ndim >= 2:
        axis1, axis2 = (int(x) for x in rng.permutation(a.ndim)[:2])
        kwargs = {"offset": int(rng.integers(-2, 3)), "axis1": axis1, "axis2": axis2 - a.ndim}
        call("trace", a, **kwargs)
g.save()
products.save()

# --- many elements ----------------------------------------------------------------------

g = Golden("core", "reductions_large", duplicates="skip")
rng = g.rng


def numbers(n):
    """The same formula as in large.rs."""
    i = np.arange(n) * 7919 % 10007
    return (i - 5000) / (1.0 + i % 97 * (i % 13))


def large(name, dtype, shape, order, steps, axis):
    full = [n * abs(s) for n, s in zip(shape, steps)]
    a = numbers(int(np.prod(full))).astype(dtype).reshape(full, order=order)
    a = a[tuple(slice(None, None, s) for s in steps)]
    result = getattr(np, name)(a, axis=axis)
    if name in CUMULATIVE:
        return result.ravel()[:: max(result.size // 40, 1)]
    return result


for name in [*REDUCTIONS, *ARGS, *CUMULATIVE]:
    for dtype in ["f", "d", "e", ">f8", "D", "i", "B"]:
        if name == "prod" and dtype in "eBi" or name == "cumprod" and dtype == "D" or name == "prod" and dtype == "D":
            continue
        for shape, steps in [
            ((1000,), (1,)), ((8191,), (1,)), ((8193,), (-1,)), ((20001,), (2,)), ((129,), (1,)), ((137,), (3,)),
            ((257,), (-2,)), ((100, 130), (1, 1)), ((130, 11), (1, -1)), ((11, 700), (2, 1)), ((9, 10, 120), (1, 1, 1)),
        ]:  # fmt: skip
            for axis in [None] if len(shape) == 1 else [None, 0, len(shape) - 1]:
                if len(shape) == 1 or rng.random() < 0.5:
                    if axis == 0 and shape[-1] > 200:
                        continue
                    g.case("large", large, name, np.dtype(dtype), shape, str(rng.choice(["C", "F"])), steps, axis)
g.save()
