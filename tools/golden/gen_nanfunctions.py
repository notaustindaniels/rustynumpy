"""Golden cases for the reductions that ignore NaN (crates/lib/tests/statistics)."""

from golden import ALL_NUMERIC, layouts, sample, special

import numpy as np
from reductions import output, reduced_shape, some_axes, specials
from stat_calls import Recorder, nan_values

nan, inf = np.nan, np.inf
call = Recorder("nanfunctions")
rng = call.rng

SUMS = ["nansum", "nanprod"]
EXTREMA = ["nanmin", "nanmax"]
ARGS = ["nanargmin", "nanargmax"]
CUMULATIVE = ["nancumsum", "nancumprod"]
MOMENTS = ["nanmean", "nanvar", "nanstd"]
ALL = SUMS + EXTREMA + ARGS + CUMULATIVE + MOMENTS + ["nanmedian"]


def is_complex_product(name, a):
    """Products of complex numbers depend on the CPU level; small integers do not."""
    return "prod" in name and np.asarray(a).dtype.kind == "c"


def small(name, a):
    if is_complex_product(name, a):
        return np.where(np.isnan(a), a, np.sign(a.real) + 1j * np.sign(a.imag)).astype(a.dtype)
    return a


for dtype in ALL_NUMERIC:
    for shape in [(), (1,), (6,), (3, 4), (2, 3, 4), (0,), (0, 3), (3, 0)]:
        a = nan_values(dtype, shape, rng)
        for name in ALL:
            x = small(name, a)
            call(name, x)
            for axis in range(-len(shape), 0):
                call(name, x, axis=axis)
                if name not in CUMULATIVE:
                    call(name, x, axis=axis, keepdims=True)
    a = nan_values(dtype, (3, 4), rng, share=0.5)
    a[1] = np.array(nan if a.dtype.kind in "fc" else 0, dtype)
    for name in ALL:
        x = small(name, a)
        call(name, x)
        call(name, x, axis=0)
        call(name, x, axis=1)
        if name not in CUMULATIVE + ARGS:
            call(name, x, axis=(0, 1))
            call(name, x, axis=(1, 0), keepdims=True)
            call(name, x, axis=())
        for part in layouts(small(name, nan_values(dtype, (3, 4), rng))):
            call(name, part, axis=0)
            call(name, part)
        with np.errstate(all="ignore"):
            for part in specials(dtype):
                if name in ["nanvar", "nanstd"] and dtype in ["c8", "c16"]:
                    # Whether products overflow in both parts depends on the CPU level.
                    part = part[~(np.isfinite(part) & (np.abs(part) > 1e18))]
                if not is_complex_product(name, part):
                    call(name, part)
        if name == "nanmedian":
            call(name, x.copy(), overwrite_input=True)
            call(name, x.copy(), axis=0, overwrite_input=True)
            call(name, x.copy(), axis=1, overwrite_input=True)
    for name in SUMS + CUMULATIVE + MOMENTS:
        for to in ["f4", "f8", "i8", "c16", "f2", "?"]:
            x = small(name, a)
            if not (x.dtype.kind != "c" and to == "c16" and "prod" in name):
                call(name, x, axis=1, dtype=np.dtype(to))
    for name in ALL:
        x = small(name, a)
        for to in ["f4", "f8", "i8", "c16", "f2", "?"]:
            if is_complex_product(name, np.zeros(0, to)):
                continue
            shape = x.shape if name in CUMULATIVE else (3,)
            call(name, x, axis=1, out=np.ones(shape, to))
            if name not in CUMULATIVE:
                call(name, x, out=np.ones((), to))
                call(name, x, axis=0, out=np.ones((1, 4), to), keepdims=True)

a = nan_values("d", (3, 4), rng)
b = nan_values("f4", (3, 4), rng)
where = rng.random((3, 4)) < 0.6
where[2] = False
for x in [a, b, np.arange(12).reshape(3, 4), a * 1j]:
    for name in ["nansum", "nanprod"] + EXTREMA + MOMENTS:
        if is_complex_product(name, x):
            continue
        initial = {"initial": -5.0} if name == "nanmax" else {"initial": 9} if name == "nanmin" else {}
        for mask in [where, where[0], where[:, :1]]:
            call(name, x, where=mask, **initial)
            call(name, x, axis=0, where=mask, **initial)
            call(name, x, axis=1, where=mask, keepdims=True, **initial)
        if name in EXTREMA:
            call(name, x, axis=0, where=where)
        if name in SUMS + EXTREMA:
            call(name, x, initial=2)
            call(name, x, axis=0, initial=2.5)
            call(name, x[:, :0], axis=1, initial=1)
    for name in ["nanvar", "nanstd"]:
        for ddof in [0, 1, 2, 4, 0.5, -1, np.array([0, 1, 2]), np.float32(1.5)]:
            call(name, x, axis=1, ddof=ddof)
            if not isinstance(ddof, np.ndarray):
                call(name, x, ddof=ddof)
                call(name, x, axis=1, correction=ddof)
                call(name, x, ddof=ddof, correction=1)
        call(name, x, axis=1, ddof=np.array([[0], [1], [2]]), keepdims=True)
        mean = np.nanmean(x, axis=1, keepdims=True)
        call(name, x, axis=1, mean=mean)
        call(name, x, axis=1, mean=mean, where=where)
        call(name, x, mean=0.5)
        call(name, x, mean=np.float32(0.5), dtype=np.dtype("f4"))
        call(name, x, ddof=np.array([1, 2]))
for name in ALL:
    for axis in [2, -3, (0, 0), (0, 1), (0, 5)]:
        call(name, a, axis=axis)
    if name not in CUMULATIVE:
        call(name, a, axis=0, out=np.ones(3))
    call(name + " raise", np.array([nan, nan]))
    call(name + " raise", np.array([nan, 1]))
    call(name + " raise", np.array([1e308, nan, 1e308]))
    call(name, np.array([1e308, nan, 1e308]))
    call(name, np.array([[1e308, nan, 1e308], [1e200, 1e-200, 3]]), axis=1)
    call(name, np.array([[65000, nan, 65000], [1, 2, 3]], "f2"), axis=1)
    call(name, np.array([[-inf, inf, nan], [inf, nan, inf], [nan, -inf, 1]]), axis=1)
    call(name, np.array([complex(inf, 5), complex(inf, 7), complex(nan, 1)])) if "prod" not in name else None
    call(name, np.array([[complex(inf, 5), 2, nan], [complex(inf, 7), complex(inf, 1), nan]]), axis=1) if "prod" not in name else None

# The median takes another path for longer lanes.
for n in [599, 600, 601, 700]:
    for dtype in ["f8", "f4", "i4", "?"]:
        a = nan_values(dtype, (3, n), rng, share=0.4)
        for x in [a, a[::-1].copy()]:
            if x.dtype.kind == "f":
                x[0] = nan
            call("nanmedian", x, axis=1)
            call("nanmedian", x.T.copy(), axis=0, keepdims=True)
        call("nanmedian", a.copy(), axis=1, overwrite_input=True)
        call("nanmedian", a, axis=1, out=np.zeros(3, "f4"))
a = nan_values("f4", (2, 3, 4), rng, share=0.6)
a[0, 0] = nan
b = a[::-1, ::-1].copy()
for x in [a, b, a.astype("i2"), a.astype("f8")]:
    for name in ["nanquantile", "nanpercentile"]:
        for q in [0.4, [0.1, 0.9], [[0.5, 1], [0, 0.3]], np.float32(0.4), 1]:
            for axis in [None, 0, 1, 2, (0, 2), (2, 1), (0, 1, 2)]:
                call(name, x, q, axis=axis)
            call(name, x, q, axis=1, keepdims=True)
            shape = np.shape(q)
            call(name, x, q, axis=2, out=np.zeros((*shape, 2, 3), "f8"))
            call(name, x, q, axis=2, out=np.zeros((*shape, 2, 3), "i4"))
            call(name, x, q, axis=2, out=np.zeros((*shape, 2, 3, 1), "f8"), keepdims=True)
        call(name, x.copy(), 0.4, axis=1, overwrite_input=True)
        call(name, x.copy(), [0.4], overwrite_input=True)
for shape in [(0,), (0, 3), (3, 0)]:
    for q in [0.5, [0.5, 0.6]]:
        for dtype in ["f4", "i4"]:
            call("nanquantile", np.zeros(shape, dtype), q)
            call("nanquantile", np.zeros(shape, dtype), q, axis=-1, keepdims=True)
            call("nanpercentile", np.zeros(shape, dtype), q, axis=0)
call("nanquantile", np.array([nan, nan]), np.zeros((1, 1, 1)))
call("nanquantile", np.array([[nan, nan]]), [0.5], axis=1, out=np.zeros((2, 1)))
call.save()

# --- random calls --------------------------------------------------------------------------------

call = Recorder("nanfunctions_random")
rng = call.rng
CHARS = ["?", "b", "B", "h", "H", "i", "I", "l", "L", "e", "f", "d", "F", "D"]
for _ in range(2500):
    name = str(rng.choice(ALL + ["nanquantile", "nanpercentile"]))
    dtype = str(rng.choice(CHARS))
    shape = tuple(int(n) for n in rng.integers(0 if rng.random() < 0.05 else 1, 6, rng.integers(1, 4)))
    a = small(name, nan_values(dtype, shape, rng, share=rng.choice([0, 0.1, 0.5])))
    a = list(layouts(a))
    a = a[rng.integers(0, len(a))]
    kwargs = {}
    if name in ARGS + CUMULATIVE:
        kwargs["axis"] = None if rng.random() < 0.3 else int(rng.integers(-a.ndim, a.ndim))
    else:
        kwargs["axis"] = some_axes(rng, a.ndim)
    if name not in CUMULATIVE and rng.random() < 0.3:
        kwargs["keepdims"] = True
    args = (a,)
    q_shape = ()
    if name in ["nanquantile", "nanpercentile"]:
        q_shape = [(), (1,), (3,), (2, 2)][rng.integers(0, 4)]
        q = np.round(rng.random(q_shape), 2) * (100 if name == "nanpercentile" else 1)
        args = (a, float(q) if q_shape == () else q)
    if rng.random() < 0.25:
        shape = a.shape if name in CUMULATIVE else reduced_shape(a.shape, kwargs["axis"], kwargs.get("keepdims", False))
        if name in CUMULATIVE and kwargs["axis"] is None:
            shape = (a.size,)
        to = str(rng.choice([dtype, "d", "f"]))
        if a.size:
            kwargs["out"] = output(rng, to, (*q_shape, *shape))
    if name in MOMENTS + ["nansum"] and rng.random() < 0.3:
        kwargs["where"] = rng.random(a.shape[-1:]) < 0.7
    if name in ["nanvar", "nanstd"] and rng.random() < 0.3:
        kwargs["ddof"] = int(rng.integers(0, 3))
    call(name, *args, **kwargs)
call.save()
