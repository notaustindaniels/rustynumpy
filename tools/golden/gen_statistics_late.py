"""Golden cases of statistics, nan-functions, histograms and pad for dtypes that other packages bring: objects, times and strings (crates/lib/tests/statistics)."""

import numpy as np
from stat_calls import METHODS, Recorder

nan, inf = np.nan, np.inf
call = Recorder("statistics_late", split=True)
rng = call.files["objects"].rng
SUMS = ["nansum", "nanprod"]
EXTREMA = ["nanmin", "nanmax"]
ARGS = ["nanargmin", "nanargmax"]
CUMULATIVE = ["nancumsum", "nancumprod"]
MOMENTS = ["nanmean", "nanvar", "nanstd"]
REDUCTIONS = SUMS + EXTREMA + ARGS + MOMENTS + ["nanmedian", "median"]
MODES = ["constant", "edge", "linear_ramp", "maximum", "mean", "median", "minimum", "reflect", "symmetric", "wrap", "empty"]


def objects(items, shape=None):
    a = np.empty(len(items), object)
    a[:] = items
    return a if shape is None else a.reshape(shape)


def durations(items, unit):
    return np.array([np.timedelta64("NaT") if v is None else np.timedelta64(v, unit) for v in items], f"m8[{unit}]")


OBJECTS = [
    objects([3, 1, 2]),
    objects([4, 1, 3, 2]),
    objects([1.5, 2, -3.5, 8]),
    objects([1.5, nan, -3.5, 8]),
    objects([nan, nan]),
    objects([2**70, 1, -(2**65), 7]),
    objects([True, False, True]),
    objects([5]),
    objects([]),
    objects([1 + 2j, 3, 0.5]),
    objects([4, 1, 3, 2, 9, 0], (2, 3)),
    objects([4.0, nan, 3, 2, 9, 0], (2, 3)),
    objects(["b", "a"]),
    objects([None, 1]),
]
TIMES = [
    durations([5, 1, 3], "s"),
    durations([5, 1, 3, 2], "h"),
    durations([5, None, 3, 2], "D"),
    durations([None, None], "D"),
    durations([], "D"),
    durations([7], "ms"),
    durations([5, 1, 3, 2, 11, 7], "s").reshape(2, 3),
    durations([5, None, 3, 2, 11, 7], "s").reshape(2, 3),
    durations([None, 5, None, 3, None, 7], "s").reshape(3, 2),
    durations([1, 2, 3], "s").astype(">m8[s]"),
    np.array(["2020-01-01", "2019-05-02", "2021-07-08"], "M8[D]"),
    np.array(["2020-01-01", "NaT", "2021-07-08", "2000-01-01"], "M8[D]"),
    np.array(["NaT", "NaT"], "M8[s]"),
    np.array(["2020-01-01", "2019-05-02", "2021-07-08", "2020-03-01"], "M8[us]").reshape(2, 2),
]
STRINGS = [np.array(["b", "a", "cc"]), np.array([b"b", b"a", b"cc", b""]), np.array([["x", "yy"], ["", "z"]])]

for a in OBJECTS + TIMES + STRINGS:
    is_time = a.dtype.kind in "mM"
    for name in REDUCTIONS + CUMULATIVE:
        for axis in [None, 0, -1]:
            call(name, a, axis=axis)
        if name not in CUMULATIVE:
            call(name, a, axis=0, keepdims=True)
        if name in ["median", "nanmedian"]:
            call(name, a.copy(), overwrite_input=True)
            call(name, a, axis=(0, 1))
        elif name not in ARGS:
            call(name, a, dtype=np.dtype("f8")) if name not in EXTREMA else None
    call("average", a)
    call("average", a, axis=0, returned=True)
    call("average", a, weights=np.ones(a.shape), returned=True)
    call("average", a, weights=np.arange(a.size).reshape(a.shape))
    call("cov", a)
    call("corrcoef", a)
    for name, q in [("quantile", 0.3), ("quantile", [0.0, 0.5, 1]), ("quantile", 1.5), ("percentile", 40), ("nanquantile", 0.3), ("nanpercentile", [10, 60])]:
        call(name, a, q)
        call(name, a, q, axis=0)
        call(name, a, q, axis=-1, keepdims=True)
        call(name, a, q, weights=np.ones(a.shape), method="inverted_cdf")
        for method in METHODS:
            call(name, a, q, method=method)
    for bins in [3, "auto", [1, 2, 3], np.sort(a.ravel()) if a.dtype.kind != "O" else [0, 4]]:
        call("histogram", a, bins=bins)
        call("histogram_bin_edges", a, bins=bins)
    if a.ndim == 1:
        call("histogram2d", a, a, bins=2)
    call("histogramdd", a, bins=2)
    for mode in MODES:
        if mode == "empty":
            continue
        for width in [1, (2, 0), ((1, 2),), 0]:
            call("pad", a, width, mode=mode)

# --- objects ---------------------------------------------------------------------------------

numbers = np.array([1.0, 4.0, 2.0, 8.0])
for weights in [objects([1, 2, 3, 4]), objects([1.5, 0, 2, 1])]:
    call("average", numbers, weights=weights, returned=True)
    call("histogram", numbers, bins=3, weights=weights)
    call("histogram", numbers, bins=[0, 2, 9], weights=weights)
    call("histogram", numbers, bins=[0, 2, 9], weights=weights, density=True)
    call("histogramdd", numbers, bins=3, weights=weights)
    for method in ["inverted_cdf", "linear"]:
        call("quantile", numbers, 0.5, weights=weights, method=method)
    call("cov", numbers, aweights=weights)
    call("cov", numbers, fweights=weights)
for q in [objects([0.25, 0.5]), objects([25, 100]), objects([None]), objects([nan])]:
    for name in ["quantile", "percentile", "nanquantile", "nanpercentile"]:
        call(name, numbers, q)
        call(name, objects([1, 5, 2]), q)
for name in REDUCTIONS + CUMULATIVE:
    call(name, numbers, out=np.array(None, "O") if name not in CUMULATIVE else np.empty(4, "O"))
for name in ["nansum", "nanprod", "nanmin", "nanmax"]:
    call(name, objects([4, nan, 1]), initial=2)
    call(name, objects([4, nan, 1]), where=np.array([True, True, False]), initial=5)
for name in ["nanmean", "nanvar", "nanstd"]:
    call(name, objects([4, nan, 1]), where=np.array([True, True, False]))
    call(name, np.array([4, nan, 1]), dtype=np.dtype("O"))
for name in ["nanvar", "nanstd"]:
    call(name, objects([4, nan, 1]), ddof=1)
    call(name, objects([4, nan, 1]), ddof=2)
    call(name, objects([4, nan, 1]), mean=objects([2.5]))
for bins in [objects([1, 2, 3]), objects([3, 2]), np.array(3, "O")]:
    call("histogram", numbers, bins=bins)
    call("histogram", numbers.astype(int), bins=bins)
    call("histogramdd", numbers, bins=[bins])
call("histogram", numbers, bins=2, range=(np.array(1, "O"), np.array(3, "O")))
call("histogram", objects([1, 5, 2, 7]), bins=3, range=(0, 6))
call("histogram", objects([1, 5, 2, 7]), bins=3, weights=numbers)
for a in [objects([1, 2.5, 7]), numbers]:
    for values in [objects([3, 4]), objects([0.5, 2**70]), objects([None, 7])]:
        call("pad", a, 2, constant_values=values)
        call("pad", a, 3, mode="linear_ramp", end_values=values)
call("pad", objects([1, 2, 7]), 2, constant_values=(4, 6))
call("pad", objects([1, 2, 7]), 3, mode="linear_ramp", end_values=(4, 6))
call("pad", objects([1, 2.5, 7]), 3, mode="reflect", reflect_type="odd")
call("pad", objects([1, 2.5, 7]), 3, mode="symmetric", reflect_type="odd")
call("pad", objects([1, 2, 7]), 2, mode="mean", stat_length=2)
call("pad", objects(range(6), (2, 3)), 2, mode="wrap")
call("pad", numbers, objects([1, 2]))
call("pad", numbers, objects([1, 2.5]))

# --- times -----------------------------------------------------------------------------------

for name in ["nansum", "nanmin", "nanmax"]:
    call(name, TIMES[2], initial=np.timedelta64(1, "D"))
    call(name, TIMES[2], initial=np.timedelta64(100, "s"))
    call(name, TIMES[2], where=np.array([True, True, False, True]), initial=np.timedelta64(9, "D"))
for name in ["nansum", "nanmean", "nanmedian", "median", "nanmax"]:
    for to in ["m8[ms]", "m8[D]", "m8[W]", "m8", "f8", "i8", "M8[s]"]:
        call(name, TIMES[1], out=np.zeros((), to))
        call(name, TIMES[7], axis=1, out=np.zeros(2, to))
    call(name, TIMES[1], dtype=np.dtype("m8[ms]")) if name in ["nansum", "nanmean"] else None
for a in [TIMES[1], TIMES[2], TIMES[10], TIMES[11], np.arange(700, dtype="m8[s]").reshape(700, 1)[::-1]]:
    for q in [0.0, 0.1, 0.25, 0.5, 0.77, 1.0, [0.1, 0.9], np.float32(0.3)]:
        call("quantile", a, q)
        call("nanquantile", a, q, axis=0)
        call("quantile", a, q, out=np.zeros(np.shape(q) + a.shape[1:], a.dtype), axis=0)
    call("nanmedian", a, axis=0)
    call("median", a, axis=0)
for dtype in ["m8[s]", "M8[s]", "m8[h]", "M8[D]", "m8"]:
    a = rng.integers(-20, 20, 30).astype(dtype)
    b = np.where(rng.random(30) < 0.3, np.array("NaT", dtype), a)
    for x in [a, b]:
        # The search in durations without a unit is an error for some integers. (All of them warn.)
        numbers_allowed = [[-10, 0, 10]] if dtype != "m8" else []
        for edges in [np.array([-10, 0, 10], dtype), np.array([-10, 0, 10], dtype.replace("[h]", "[s]").replace("[D]", "[h]")), np.array(["NaT", 3], dtype), np.array([10, 0], dtype), *numbers_allowed]:
            call("histogram", x, bins=edges)
            call("histogram", x, bins=edges, density=True)
            call("histogram", x, bins=edges, weights=np.arange(30) % 5)
            call("histogram", x, bins=edges, weights=np.arange(30) / 5)
            call("histogramdd", x, bins=[edges])
        for bins in [4, "sqrt", "fd", "stone"]:
            for limits in [None, (x.min(), x.max()), (np.array(-10, dtype), np.array(10, dtype)), (0, 5)]:
                call("histogram", x, bins=bins, range=limits)
                call("histogram_bin_edges", x, bins=bins, range=limits)
        for name in REDUCTIONS + CUMULATIVE:
            if (name, dtype) != ("nanmedian", "m8"):  # Masked arrays warn some times more.
                call(name, x.reshape(5, 6), axis=1)
            call(name, x.reshape(5, 6), axis=(0, 1)) if name not in CUMULATIVE + ARGS else None
        for method in METHODS:
            call("nanquantile", x.reshape(5, 6), [0.2, 0.6], axis=1, method=method)
            call("percentile", x.reshape(5, 6), 20, axis=1, method=method)
        for mode in MODES[:-1]:
            call("pad", x[:5], (2, 3), mode=mode)
            call("pad", x[:4], (7, 1), mode=mode)
        for mode in ["reflect", "symmetric"]:
            call("pad", x[:5], (2, 7), mode=mode, reflect_type="odd")
        for mode in ["maximum", "mean", "median", "minimum"]:
            call("pad", x[:7], 2, mode=mode, stat_length=3)
        call("pad", x[:5], 2, constant_values=np.array([3, 4], dtype))
        call("pad", x[:5], 2, constant_values=(3, 4))
        call("pad", x[:5], 2, mode="linear_ramp", end_values=np.array([3, 4], dtype))
        call("pad", x[:5], 2, mode="linear_ramp", end_values=3)
call("histogram", np.arange(3.0), bins=2, weights=durations([1, 2, 3], "s"))
call("histogram", np.arange(3.0), bins=[0, 1, 4], weights=durations([1, 2, 3], "s"))
call("histogram", np.arange(3.0), bins=[0, 1, 4], weights=durations([1, 2, 3], "s"), density=True)
call("average", np.arange(3.0), weights=durations([1, 2, 3], "s"), returned=True)
call("average", durations([1, 2, 3], "s"), weights=[1, 2, 5], returned=True)
call("quantile", np.arange(3.0), 0.5, weights=durations([1, 2, 3], "s"), method="inverted_cdf")
call("quantile", durations([1, 2, 3], "s"), 0.5, weights=[1.0, 2, 5], method="inverted_cdf")
call("quantile", np.arange(3.0), durations([1], "s"))
call("pad", np.arange(3), durations([1], "s"))
call("pad", np.arange(3), 1, constant_values=durations([1], "s"))

# --- strings ---------------------------------------------------------------------------------

call("pad", np.array(["ab", "c"]), 2, constant_values="xyz")
call("pad", np.array(["ab", "c"]), 2, constant_values=np.array(["x", "yy"]))
call("pad", np.array([b"ab", b"c"]), 2, constant_values=7)
call("pad", np.array([1, 2]), 2, constant_values=np.array("12"))
call("pad", np.array([1, 2]), 2, constant_values=np.array("x"))
call("pad", np.array([1, 2]), np.array("12"))
call("quantile", np.arange(3.0), np.array("0.5"))
call("histogram", np.arange(3.0), bins=np.array(["0", "1"]))
call("histogram", np.arange(3.0), bins=np.array("3"))
call("histogramdd", np.arange(3.0), bins=[np.array(["0", "1"])])
call("histogram", np.arange(3.0), weights=np.array(["0", "1", "2"]))
call("average", np.arange(3.0), weights=np.array(["0", "1", "2"]))

# Single objects are Python's numbers, which have rules of their own: they must fit into an
# output, do not influence dtypes, and divide without warnings.
for a in [objects([nan, nan]), objects([2.5, 300, -1]), objects([np.float32(2.5), np.float32(300), nan])]:
    for char in "bBld":
        for q in [0, 1.0]:
            for name in ["quantile", "nanquantile"]:
                call(name, a, q, method="inverted_cdf", out=np.zeros((), char))
                weights = np.ones(a.shape)
                call(name, a, q, method="inverted_cdf", weights=weights, out=np.zeros((), char))
        call("nanmedian", a, out=np.zeros((), char))
for v in [2, 2.5, 1 + 2j, np.inf]:
    for weights in [np.array(3), np.array(0.5), np.array(1j)]:
        call("average", objects([v], ()), weights=weights)
        call("average", objects([v]), weights=weights.reshape(1))
        call("average", objects([v, v]), weights=objects([1, np.inf]))
for dtype in [object, "f4", "F", "?"]:
    a = np.array([[1, 0], [1, 1]], dtype)
    for ends in [
        np.array([[True, False], [False, True]]),
        np.array([True, False]),
        objects([1.1, 2.3]),
        objects([1.1, 2.3, 3, 4], (2, 2)),
        objects([True, np.float32(0.1), 3, 4j], (2, 2)),
    ]:
        is_real = not any(isinstance(v, complex) for v in ends.flat)
        if dtype == object or ends.dtype == object and is_real:
            call("pad", a, 3, constant_values=ends)
        if dtype in ["f4", "F"] and ends.dtype == object and is_real:
            call("pad", a, 3, mode="linear_ramp", end_values=ends)
call.save()
