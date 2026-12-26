"""Golden cases for histogram, histogram_bin_edges, histogramdd and histogram2d (crates/lib/tests/statistics)."""

from golden import ALL_NUMERIC, layouts

import numpy as np
from reductions import specials, values
from stat_calls import ESTIMATORS, Recorder, nan_values

nan, inf = np.nan, np.inf
call = Recorder("histograms", skip=["strings"])
rng = call.rng

EDGES = [[0, 1, 2], [0.0, 0.5, 0.5, 3], [-10, 10], [3], [], [3, 2], [nan, nan], [1, nan], [[1, 2]], [False, True], np.array([-3, 0, 4], "i1"), np.array([0, 100, 200], "u1"), np.array([-1.5, 2], "f4")]
WEIGHTS = ["f8", "f4", "f2", "i1", "i8", "u8", "?", "c8", "c16", "g"]

for dtype in ALL_NUMERIC:
    for shape in [(9,), (3, 5)] + [(1,), (), (0,)] * (dtype in ["f8", "i8", "u1"]):
        a = values(dtype, shape, rng)
        call("histogram", a)
        for bins in [1, 3, 7]:
            call("histogram", a, bins=bins)
            call("histogram", a, bins=bins, range=(-20, 50), density=True)
            call("histogram", a, bins=bins, range=(0.5, 1.5))
            call("histogram_bin_edges", a, bins=bins)
        for edges in EDGES:
            call("histogram", a, bins=edges)
        call("histogram", a, bins=np.array([0, 1, 5]), density=True)
    a = values(dtype, 12, rng)
    for w in WEIGHTS:
        weights = values(w, 12, rng)
        call("histogram", a, bins=4, weights=weights)
        call("histogram", a, bins=[-50, 0, 1, 50], weights=weights)
        if w != "g":  # a double here
            call("histogram", a, bins=4, weights=weights, density=True)
        call("histogram", a, bins=5, range=(-10, 10), weights=weights)
    for part in specials(dtype):
        call("histogram", part, bins=3)
        call("histogram", part, bins=[-1, 0, 1, 2])
        call("histogram_bin_edges", part, bins="sqrt")
    for x in layouts(values(dtype, (3, 4), rng)):
        call("histogram", x, bins=3)
        call("histogram", x, bins=[-3, 0, 3])

samples = [np.round(a, 3) for n in [50, 200] for a in [rng.normal(size=n), rng.integers(0, 40, n), rng.exponential(size=n), np.linspace(-10, 10, n)]]
for method in ESTIMATORS:
    for dtype in ["f8", "f4", "f2", "i1", "u1", "i4", "i8", "u8", "?", "c16", "g"]:
        for n in [0, 1, 2, 3, 5, 20]:
            a = values(dtype, n, rng)
            call("histogram_bin_edges", a, bins=method)
            call("histogram", a, bins=method, range=(-30, 30))
    for a in samples:
        call("histogram", a, bins=method)
        call("histogram_bin_edges", a, bins=method, range=(0, 1.5))
        call("histogram_bin_edges", a.astype("f4"), bins=method)
    call("histogram", np.ones(5), bins=method)
    call("histogram", np.array([0, 0, 0, 1.0, 0, 0]), bins=method)
    call("histogram", np.arange(5.0), bins=method, weights=np.ones(5))
    call("histogram", np.array([1.0, nan]), bins=method)
    call("histogram", np.arange(5.0), bins=method, range=(8, 9))
    call("histogram", np.arange(5.0), bins=method, density=True)
    call("histogram", np.array([-128, 127, 5], "i1"), bins=method)
    if method != "stone":
        call("histogram", np.array([1e308, -1e308]), bins=method)
a = np.arange(6.0)
for bins in [0, -1, 2.5, True, np.int8(3), np.array(3), np.float64(3), np.array([[1, 2]]), "foo", "Auto", 2**63, 2**63 - 2, 2**62, 2**64 - 1]:
    call("histogram", a, bins=bins)
    call("histogram_bin_edges", a, bins=bins)
for limits in [(1, 1), (2, 1), (nan, 1), (0, inf), (-inf, np.float32(1)), (np.float32(nan), 1), (np.float32(0.1), np.float32(0.7)), (np.float64(0), np.int8(3)), (0, 2**62), (-(2**63), 2**63 - 1), (1, 1 + 1e-16), (0.0, 5e-324), (2j, 5), (1.5, 2j), (2j, np.float64(3))]:
    call("histogram", a, bins=3, range=limits)
    call("histogram", a.astype("f4"), bins=3, range=limits)
    call("histogram", a.astype("i2"), bins=3, range=limits)
    call("histogram", a, bins=[1, 2], range=limits)
call("histogram", a, weights=np.ones(5))
call("histogram", a, weights=np.ones((6, 1)))
call("histogram", a.reshape(2, 3), weights=np.ones((2, 3)))
call("histogram_bin_edges", a, weights=np.ones(5))
call("histogram_bin_edges", a, weights=np.ones(6))
for x in [[nan, 1], [inf, 1], [-inf, inf], [1e16, 1e16 + 2], [-(2**63), 2**63 - 1], [0, 1e-320], [1e308, -1e308]]:
    call("histogram", np.array(x), bins=10)
    call("histogram", np.array(x), bins=[0, 2], density=True)
call("histogram", np.array([-128, 127, 0], "i1"), bins=7)
call("histogram", np.array([0, 2**64 - 1], "u8"), bins=7)
call("histogram", np.array([1 + 1j, 2]), bins=3)
# Elements on edges that rounding moves.
for n in [7, 10, 49, 99]:
    for scale in [0.1, 1 / 3, 7.7]:
        a = np.linspace(0, scale, n + 1)
        call("histogram", a, bins=n)
        call("histogram", np.concatenate([a, np.nextafter(a, -1), np.nextafter(a, 9)]), bins=n, range=(0, scale))
        call("histogram", a.astype("f4"), bins=n)
        call("histogram", a.astype("f4"), bins=n, range=(0.0, np.float64(scale)))
# More than one block.
a = np.tile(rng.integers(0, 50, 100), 660).astype("i1")
call("histogram", a, bins=5)
call("histogram", a, bins=[0, 7, 20, 49])
call("histogram", a, bins=[0, 7, 20, 49], weights=a)
call("histogram", a.astype("f2"), bins=9, weights=a % 3)

call.save()

call = Recorder("histogramdd", skip=["strings"])
rng = call.rng
for shape in [(8, 2), (8, 3), (8, 1), (0, 2), (5,), (1, 1), (3, 0), (2, 2, 2), ()]:
    for dtype in ["f8", "i4", "f4"]:
        a = values(dtype, shape, rng)
        call("histogramdd", a, bins=3)
        call("histogramdd", a, bins=3, density=True)
        call("histogramdd", a, bins=[2] * max(len(shape), 1))
for a in [values("f8", (9, 2), rng), values("i2", (9, 2), rng), values("f4", (9, 2), rng), values("?", (9, 2), rng), nan_values("f8", (9, 2), rng)]:
    columns = [a[:, 0].copy(), a[:, 1].copy()]
    for bins in [4, [2, 3], np.array([2, 3]), [2, [-10, 0, 1, 10]], [[-5, 0, 5], np.array([-3, 3.5])], np.array([[-1, 0, 1], [0, 1, 2]]), [[0, 1], [1, 0]], [[[1, 2]], 2], [0, 2], [2, 2.5], 2.5, 0.5, -1, [2], [1, 2, 3], ["auto", 2], "auto", [[], 2], [[1], 2], np.array([2.0, 3.0]), np.array(3), "fd"]:
        for options in [{}, {"density": True}, {"weights": np.arange(9)}, {"range": [(-5, 5), None]}]:
            call("histogramdd", a, bins=bins, **options)
        call("histogram2d", *columns, bins=bins)
        call("histogram2d", *columns, bins=bins, density=True, weights=np.linspace(0, 1, 9))
    call("histogramdd", columns, bins=3)
    call("histogramdd", columns, bins=[3, 2])
    for limits in [[(-5, 5)], [(1, 0), None], [(nan, 1), (1, 2)], [(0, 0), (1, 1)], [(0, 1), (np.float32(0.1), 2)]]:
        call("histogramdd", a, bins=2, range=limits)
        call("histogram2d", *columns, bins=[2, 3], range=limits)
    for weights in [np.ones(8), np.ones((9, 1)), np.ones(9) * 1j, np.ones(9, "f4"), np.ones(9, "?")]:
        call("histogramdd", a, bins=2, weights=weights)
    call("histogram2d", *columns)
    call("histogram2d", *columns, bins=[-5, 0, 1, 5])
    call("histogram2d", *columns, bins=np.array([-5, 0, 1, 5.5]))
    call("histogram2d", *columns, bins=np.array([]))
call("histogram2d", np.arange(3.0), np.arange(2.0))
call("histogram2d", np.array(3.0), np.arange(2.0))
call("histogram2d", np.ones((2, 2)), np.ones((2, 2)))
a = np.linspace(0, 1, 11)
call("histogram2d", a, a, bins=10)
call("histogramdd", np.zeros((3, 33)), bins=1)
call.save()

call = Recorder("histograms_random")
rng = call.rng
for _ in range(1200):
    dtype = str(rng.choice(["b", "B", "h", "H", "i", "I", "l", "L", "e", "f", "d"]))
    n = int(rng.choice([1, 2, 5, 17, 60]))
    a = values(dtype, n, rng)
    if rng.random() < 0.3 and dtype in "efd":
        a = (a / 3).astype(dtype)
    kwargs = {}
    kind = rng.integers(0, 4)
    if kind == 0:
        kwargs["bins"] = int(rng.integers(1, 30))
    elif kind == 1:
        kwargs["bins"] = str(rng.choice(ESTIMATORS))
    elif kind == 2:
        kwargs["bins"] = np.sort(values(str(rng.choice(["b", "l", "f", "d"])), int(rng.integers(1, 9)), rng))
    if kind != 2 and rng.random() < 0.4:
        lo, hi = sorted(np.round(rng.normal(size=2) * 30, 1).tolist())
        kwargs["range"] = (lo, hi) if rng.random() < 0.5 else (int(lo), int(hi))
    if kind != 1 and rng.random() < 0.4:
        kwargs["weights"] = values(str(rng.choice(["b", "l", "f", "d", "D", "e"])), n, rng)
    if rng.random() < 0.3:
        kwargs["density"] = True
    call("histogram", a, **kwargs)
for _ in range(300):
    d = int(rng.integers(1, 4))
    a = values(str(rng.choice(["l", "f", "d"])), (int(rng.integers(1, 20)), d), rng)
    kwargs = {"bins": [int(rng.integers(1, 5)) if rng.random() < 0.6 else np.sort(values("d", 4, rng)) for _ in range(d)]}
    if rng.random() < 0.3:
        kwargs["weights"] = values("d", len(a), rng)
    if rng.random() < 0.3:
        kwargs["density"] = True
    call("histogramdd", a, **kwargs)
call.save()
