"""Golden cases for median, quantile, percentile, average, cov and corrcoef (crates/lib/tests/statistics)."""

from golden import ALL_NUMERIC, FLOATS, layouts, sample, special

import numpy as np
from reductions import some_axes, specials, values
from stat_calls import METHODS, Recorder, nan_values

nan, inf = np.nan, np.inf

# --- quantiles -------------------------------------------------------------------------------

call = Recorder("quantiles")
rng = call.rng
Q = [0.0, 0.1, 0.25, 0.5, 0.77, 1.0]
for method in METHODS:
    for n in [1, 2, 3, 4, 5, 8, 11]:
        a = values("d", n, rng)
        call("quantile", a, Q, method=method)
        call("quantile", a, np.linspace(0, 1, 2 * n + 1), method=method)
        for q in [0, 1, 0.5, 0.3]:
            call("quantile", a, q, method=method)
    for dtype in ALL_NUMERIC:
        a = values(dtype, (3, 4), rng)
        call("quantile", a, 0.4, axis=0, method=method)
        call("quantile", a, [0.5, 0.9], axis=1, method=method)
        call("percentile", a, np.float64(30), method=method)
        call("percentile", a, np.array([20, 50.0], "f4"), axis=-1, method=method, keepdims=True)
        call("nanquantile", a, 0.4, axis=0, method=method)
        call("nanpercentile", a, 60, method=method)
    a = nan_values("d", (4, 6), rng)
    for axis in [None, 0, 1, (0, 1)]:
        for name in ["quantile", "nanquantile"]:
            call(name, a, [[0.2, 0.5], [0, 1]], axis=axis, method=method)
            call(name, a.copy(), 0.6, axis=axis, method=method, overwrite_input=True)
            call(name, a, 0.6, axis=axis, method=method, keepdims=True)
    call("quantile", np.array([]), 0.5, method=method)
    call("quantile", np.array([], int), 0.5, method=method)
    call("quantile", np.zeros((0, 3)), [0.5], axis=1, method=method)
    call("quantile", np.zeros((3, 0)), [], axis=0, method=method)
    call("quantile", np.arange(4.0), [], method=method)
    call("quantile", np.array(3.5), 0.5, method=method)
    for a in [[inf, inf], [-inf, inf], [-inf, 1, inf], [1, nan], [-1.7e308, 1.7e308], [-0.0, 0.0]]:
        for q in [0.3, [0.5, 1.0], np.array(0.5)]:
            call("quantile", np.array(a), q, method=method)
            call("nanquantile", np.array(a), q, method=method)
    call("quantile raise", np.array([-inf, inf]), 0.5, method=method)
for q in [0.1, np.array(0.1), np.array([0.1]), np.float32(0.1), np.float16(0.1), 1, True, np.int8(1)]:
    for dtype in ["f2", "f4", "f8", "g", "i1", "u8", "i8", "?"]:
        for method in ["linear", "weibull", "lower"]:
            call("quantile", values(dtype, 7, rng), q, method=method)
            call("percentile", values(dtype, (2, 5), rng), q, axis=1, method=method)
for q in [-0.1, 1.1, nan, [0.5, nan], [0.5, 2], [], np.zeros((1, 1, 1)), np.full(12, 0.5), np.full(12, 1.5), 0.5j, "a"]:
    for name in ["quantile", "percentile", "nanquantile", "nanpercentile"]:
        if not (isinstance(q, (str, complex)) and "percentile" in name):
            call(name, np.arange(5.0), q)
        call(name, np.arange(6.0).reshape(2, 3), q if not isinstance(q, str) else 101, axis=1)
call("percentile", np.arange(5.0), 100)
call("percentile", np.arange(5.0), 100.1)
for a in [np.array([1j, 2]), np.array([-(2**63), 2**63 - 1]), np.array([0, 2**64 - 1], "u8"), np.array([-128, 127], "i1")]:
    for q in [0.3, [0.3]]:
        call("quantile", a, q)
        call("nanpercentile", a, q)
for method in ["linear", "nearest", "inverted_cdf"]:
    for x in layouts(values("d", (3, 4), rng)):
        call("quantile", x, [0.3, 0.6], axis=0, method=method)
        call("quantile", x, 0.3, method=method)
for method in ["linear", "higher"]:
    a = values("d", (3, 4), rng)
    for dtype in ["f8", "f4", "i4", "c16"]:
        call("quantile", a, 0.3, axis=0, out=np.ones(4, dtype), method=method)
        call("quantile", a, [0.3, 0.4], axis=1, out=np.ones((2, 3), dtype), method=method)
        call("nanquantile", a, [0.3, 0.4], axis=1, out=np.ones((2, 3), dtype), method=method)
        call("quantile", a, 0.3, out=np.ones((), dtype), method=method)
        call("quantile", a, 0.3, out=np.ones((1, 1), dtype), keepdims=True, method=method)
        call("nanquantile", a, 0.3, out=np.ones((1, 1), dtype), keepdims=True, method=method)
        call("quantile", a, 0.3, axis=0, out=np.ones((1, 4), dtype), keepdims=True, method=method)
    call("quantile", a, 0.3, axis=0, out=np.ones(3), method=method)
    call("quantile", a, 0.3, axis=2, method=method)
    call("quantile", a, 0.3, axis=(0, 0), method=method)
# Weights.
W = "inverted_cdf"
for dtype in ["f8", "f4", "i4", "?", "f2"]:
    for wdtype in ["f8", "i8", "?", "f4", "f2"]:
        a, w = values(dtype, (3, 4), rng), rng.integers(0, 4, (3, 4)).astype(wdtype) + np.ones((), wdtype)
        for q in [0.3, [0, 0.5, 1], np.float32(0.4), np.array([[0.2, 0.7]], "f2")]:
            for name in ["quantile", "nanquantile"]:
                call(name, a, q, weights=w, method=W)
                call(name, a, q, weights=w, method=W, axis=1)
                call(name, a, q, weights=w[0], method=W, axis=1)
                call(name, a, q, weights=w, method=W, axis=(0, 1), keepdims=True)
for name in ["quantile", "percentile", "nanquantile", "nanpercentile"]:
    a = np.arange(12.0).reshape(3, 4)
    a[1, 2] = nan
    a[2] = nan
    ones = np.ones((3, 4))
    call(name, a, 0.5, weights=ones)
    call(name, a, 0.5, weights=-ones, method=W)
    call(name, a, 0.5, weights=ones[0], method=W)
    call(name, a, 0.5, weights=ones[0], method=W, axis=0)
    call(name, a, 0.5, weights=ones.T, method=W, axis=0)
    call(name, a, 0.5, weights=0 * ones, method=W)
    call(name, a, 0.5, weights=0 * ones, method=W, axis=0)
    call(name, a, 0.5, weights=ones * nan, method=W, axis=1)
    call(name, a, 0.5, weights=ones * inf, method=W, axis=1)
    call(name, a, 0.5, weights=ones, method=W, axis=0, out=np.zeros(4))
    call(name, a, 0.5, weights=ones, method=W, axis=0, out=np.zeros(3))
    call(name, a, 0.5, weights=ones, method=W, axis=0, out=np.zeros((1, 4)), keepdims=True)
    call(name, a, 0.5, weights=ones, method=W, out=np.zeros(()))
    call(name, a.copy(), 0.5, weights=ones.copy(), method=W, axis=1, overwrite_input=True)
    call(name, a[:2, :2], 0.0, weights=np.array([[0, 1], [0, 0.0]]), method=W, axis=0)
    call(name, a[0], [0, 0.25, 1], weights=np.array([0, 1, 0, 2]), method=W)
    call(name, np.zeros((2, 0)), 0.5, weights=np.zeros((2, 0)), method=W, axis=1)
    call(name, np.arange(24.0).reshape(2, 3, 4), [0.5, 0.7], weights=np.arange(8).reshape(4, 2), axis=(2, 0), method=W)
    call(name, np.arange(3.0), 0.5, method="foo")
call.save()

# --- median, average, covariance ---------------------------------------------------------------

call = Recorder("statistics")
rng = call.rng
for dtype in ALL_NUMERIC:
    for shape in [(1,), (2,), (3,), (7,), (8,), (3, 4), (2, 3, 5), ()]:
        a = values(dtype, shape, rng)
        call("median", a)
        for axis in range(-len(shape), len(shape)):
            call("median", a, axis=axis, keepdims=axis < 0)
    a = values(dtype, (2, 3, 4), rng)
    call("median", a, axis=(0, 2))
    call("median", a, axis=(1, -1), keepdims=True)
    call("median", a, axis=())
    call("median", a.copy(), overwrite_input=True)
    call("median", a.copy(), axis=1, overwrite_input=True)
    call("median", a.copy(), axis=(0, 1), overwrite_input=True)
    call("median", a, keepdims=True)
    call("average", a)
    call("average", a, axis=1, returned=True)
    call("average", a, axis=(0, 2), keepdims=True, returned=True)
    for wdtype in ["f8", "f4", "i4", "?", "c8", dtype]:
        w = values(wdtype, (2, 3, 4), rng)
        call("average", a, weights=w, returned=True)
        call("average", a, axis=-1, weights=w)
        call("average", a, axis=1, weights=np.array([1, 0, 1]).astype(wdtype), returned=True)
        call("average", a, axis=(0, 1), weights=np.ones((2, 3), wdtype), keepdims=True, returned=True)
    for part in specials(dtype):
        call("median", part)
        call("median", part[:4])
        call("average", part[:4])
    for x in layouts(values(dtype, (3, 4), rng)):
        call("median", x, axis=0)
        call("median", x)
for dtype in FLOATS + ["c8", "c16"]:
    a = nan_values(dtype, (5, 6), rng, share=0.1)
    for axis in [None, 0, 1]:
        call("median", a, axis=axis)
        call("median", a.copy(), axis=axis, overwrite_input=True)
        call("median", a, axis=axis, out=np.zeros(np.median(a, axis=axis).shape, dtype))
    for shape in [(0,), (0, 3), (3, 0)]:
        call("median", np.zeros(shape, dtype))
        call("median", np.zeros(shape, dtype), axis=0)
        call("median", np.zeros(shape, dtype), axis=-1, keepdims=True)
a = values("d", (3, 4), rng)
for dtype in ["f8", "f4", "i4", "c16"]:
    call("median", a, axis=0, out=np.ones(4, dtype))
    call("median", a, axis=0, out=np.ones((1, 4), dtype), keepdims=True)
    call("median", a, axis=0, out=np.ones((1, 4), dtype))
    call("median", a, out=np.ones((), dtype))
    call("median", a, out=np.ones((1, 1), dtype), keepdims=True)
    call("median", np.array([1, nan]), out=np.ones((), dtype))
for axis in [2, -3, (0, 0), (0, 2)]:
    call("median", a, axis=axis)
    call("average", a, axis=axis)
    call("average", a, axis=axis, weights=a)
call("median", np.array([inf, inf]))
call("median", np.array([-inf, inf]))
call("median raise", np.array([-inf, inf]))
call("median", np.array([1.7e308, 1.7e308]))
call("median raise", np.array([1.7e308, 1.7e308]))
for shape in [(0,), (0, 3), (3, 0)]:
    for axis in [None, 0, -1]:
        call("average", np.zeros(shape), axis=axis)
        call("average", np.zeros(shape), axis=axis, weights=np.zeros(shape))
for weights in [[1, -1, 0, 0], [1, 2], np.ones((3, 1)), np.ones((4, 3)), 1, [[1, 2, 3, 4]] * 3]:
    for axis in [None, 0, 1, (0, 1), (1, 0)]:
        call("average", a, axis=axis, weights=weights)
        call("average", a, axis=axis, weights=weights, returned=True)
call("average", np.array([1e308, 1e308]), weights=np.array([1e10, 1.0]))
call("average", np.array([1.0, 2.0]), weights=np.array([nan, 1.0]))
call("average", np.array([1, 2, 3], "f4"), weights=np.array([1, 2, 3]))

for dtype in ALL_NUMERIC:
    for shape in [(4,), (3, 5), (1, 4), (3, 1), (0, 4), (3, 0)]:
        a = values(dtype, shape, rng)
        for name in ["cov", "corrcoef"]:
            call(name, a)
            call(name, a, rowvar=False)
    a = values(dtype, (2, 5), rng)
    for name in ["cov", "corrcoef"]:
        call(name, a, y=values("d", (5,), rng))
        call(name, a, y=values("f4", (3, 5), rng))
        call(name, a.T, y=values("d", (5, 1), rng), rowvar=False)
        call(name, a, y=values("d", (3, 4), rng))
        for to in ["f4", "f8", "c16", "i8", "f2"]:
            call(name, a, dtype=np.dtype(to))
a = values("d", (3, 5), rng)
for f in [None, [1, 2, 3, 1, 1], [1.0, 2, 0, 0, 0], np.array([2, 2, 2, 2, 2], "f8")]:
    for w in [None, [0.5, 1, 1, 2, 0.25], np.array([1, 1, 2, 2, 3], "f4")]:
        for options in [{}, {"bias": True}, {"ddof": 0}, {"ddof": 1}, {"ddof": 2}, {"ddof": -1}, {"ddof": 9}]:
            f = f.copy() if isinstance(f, np.ndarray) else f
            call("cov", a, fweights=f, aweights=w, **options)
        call("cov", a[0], fweights=f, aweights=w, y=a[1])
for bad in [[1, 2], [[1, 2, 3, 4, 5]], [1, 2, 3, 4, -5], [1, 2, 3, 4, 5.5], 3, [0, 0, 0, 0, 0]]:
    call("cov", a, fweights=bad)
    call("cov", a, aweights=bad)
for ddof in [1.5, nan, inf, 2.0, 5, 6]:
    call("cov", a, ddof=ddof)
call("cov", np.zeros((2, 3, 4)))
call("cov", a, y=np.zeros((2, 3, 4)))
call("cov", np.array(3.0))
call("corrcoef", np.array(3.0))
call("cov", np.array([[1, nan, 2], [3, 4, 5]]))
call("corrcoef", np.array([[1, nan, 2], [3, 4, 5]]))
call("cov", np.array([[1, inf, 2], [3, 4, 5]]))
call("corrcoef", np.zeros((2, 3)))
call("corrcoef", np.array([[1e-200, 2e-200, 0], [3, 1, 5]]))
call.save()

# --- random calls ----------------------------------------------------------------------------

call = Recorder("statistics_random")
rng = call.rng
for _ in range(700):
    # Two elements: interpolation between any numbers.
    exponents = rng.integers(-300, 300, 1) + rng.integers(-3, 4, 2)
    dtype = str(rng.choice(["d", "d", "f", "e"]))
    with np.errstate(all="ignore"):
        a = (rng.normal(size=2) * (10.0**exponents if dtype == "d" else 1)).astype(dtype)
    q = float(rng.random()) if rng.random() < 0.7 else np.float32(rng.random())
    call("quantile", a, q, method=str(rng.choice(["linear", "midpoint", "hazen"])))
for _ in range(1500):
    dtype = str(rng.choice(["b", "B", "h", "i", "l", "L", "e", "f", "d", "?"]))
    shape = tuple(int(n) for n in rng.integers(1, 7, int(rng.integers(1, 4))))
    a = nan_values(dtype, shape, rng, share=float(rng.choice([0, 0, 0.05])))
    if a.ndim > 1 and rng.random() < 0.5:
        a = a.transpose(rng.permutation(a.ndim))
    axis = [None, 0, -1, tuple(range(a.ndim)), (0, -1) if a.ndim > 1 else (0,)][rng.integers(5)]
    keepdims = bool(rng.random() < 0.3)
    name = str(rng.choice(["median", "quantile", "percentile", "average"]))
    if name == "median":
        call(name, a, axis=axis, keepdims=keepdims)
        continue
    if name == "average":
        weights = rng.integers(1, 9, a.shape).astype(str(rng.choice(["b", "l", "f", "d", "e"])))
        call(name, a, axis=axis, keepdims=keepdims, weights=weights, returned=bool(rng.random() < 0.3))
        continue
    q = rng.random(int(rng.integers(1, 4))).astype(str(rng.choice(["d", "f", "e"])))
    q = float(q[0]) if rng.random() < 0.5 else q
    kwargs = {"method": str(rng.choice(METHODS))}
    if kwargs["method"] == "inverted_cdf" and rng.random() < 0.7:
        kwargs["weights"] = rng.integers(1, 9, a.shape).astype(str(rng.choice(["b", "l", "f", "d", "e"])))
    call(name, a, q if name == "quantile" else q * 100, axis=axis, keepdims=keepdims, **kwargs)
for _ in range(300):
    rows, columns = (int(n) for n in rng.integers(1, 8, 2))
    a = values(str(rng.choice(["b", "l", "f", "d", "e"])), (rows, columns), rng)
    kwargs = {}
    if rng.random() < 0.3:
        kwargs["fweights"] = rng.integers(1, 5, columns)
    if rng.random() < 0.3:
        kwargs["aweights"] = rng.integers(1, 9, columns) / 4
    if rng.random() < 0.3:
        kwargs["ddof"] = int(rng.integers(0, 4))
    if rng.random() < 0.3:
        kwargs["y"] = values("d", columns if rng.random() < 0.5 else (2, columns), rng)
    call("cov", a, **kwargs)
    call("corrcoef", a)
call.save()
