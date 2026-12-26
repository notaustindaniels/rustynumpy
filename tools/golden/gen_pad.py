"""Golden cases for pad (crates/lib/tests/statistics)."""

from golden import ALL_NUMERIC, layouts

import numpy as np
from reductions import values
from stat_calls import Recorder, nan_values

nan, inf = np.nan, np.inf
call = Recorder("pad")
rng = call.rng
MODES = ["constant", "edge", "linear_ramp", "maximum", "mean", "median", "minimum", "reflect", "symmetric", "wrap"]
STATS = ["maximum", "mean", "median", "minimum"]
WIDTHS = [0, 1, 3, 9, (2, 0), (0, 5), (7, 4)]

for mode in MODES:
    for dtype in ALL_NUMERIC:
        for n in [1, 2, 5]:
            a = values(dtype, n, rng)
            for width in WIDTHS:
                call("pad", a, width, mode=mode)
        a = values(dtype, (2, 3), rng)
        call("pad", a, 2, mode=mode)
        call("pad", a, ((3, 1), (0, 4)), mode=mode)
        call("pad", values(dtype, (2, 1, 3), rng), ((1, 1), (2, 0), (0, 4)), mode=mode)
        call("pad", values(dtype, (), rng), 1, mode=mode)
    for a in layouts(values("d", (3, 4), rng)):
        call("pad", a, ((1, 2), (5, 0)), mode=mode)
    for shape in [(0,), (0, 3), (3, 0)]:
        for width in [0, 1, ((1, 0), (0, 0)), ((0, 0), (0, 2))]:
            call("pad", np.zeros(shape), width, mode=mode)
    a = nan_values("d", (3, 4), rng, share=0.3)
    call("pad", a, 3, mode=mode)
    call("pad", np.array([inf, 1, -inf]), 2, mode=mode)
    for options in [{"constant_values": 1}, {"end_values": 1}, {"stat_length": 1}, {"reflect_type": "odd"}, {"reflect_type": "even"}]:
        call("pad", np.arange(4), 3, mode=mode, **options)
a = np.arange(6).reshape(2, 3)
for width in [
    [1, 2], (1,), [[1, 2]], [[1], [2]], [[1, 2], [3, 4]], ((1, 2), (3, 4)), np.array([1, 2], "i1"), np.array([1, 2], "u1"), np.int8(2),
    1.0, 1.5, "1", True, [], (), [1, 2, 3], [[1, 2, 3], [3, 4, 5]], [[1, 2]] * 3, np.zeros((1, 1, 1), int), np.zeros((2, 1, 2), int),
    -1, (-1, 1), (1, -1), [[1, 2], [-1, 3]], [[[-1]]], np.zeros((0, 2), int),
    {0: 1}, {1: (2, 3)}, {-1: (0, 1), 0: 2}, {}, {2: 1}, {-3: 1}, {0: -1},
]:  # fmt: skip
    call("pad", a, width)
    call("pad", a, width, mode="edge")
for mode in ["foo", "Constant", ""]:
    call("pad", a, 1, mode=mode)
call("pad", np.array(5), {0: 1})
for width in [2**62, (2**62, 2**62), ((2**62, 0), (1, 1)), ((2**63 - 3, 3), (1, 1))]:
    call("pad", np.zeros((2, 2)) if np.ndim(width) == 2 else np.zeros(3), width)

VALUES = [5, 300, -1, 2.7, nan, inf, 1e300, 3 + 1j, True, np.int64(300), np.int64(-1), np.float32(1.25), np.array(300), "7"]
PAIRS = [(1, 2), [3.5, -1], (300, 1), ((1, 2), (3, 4)), ((1.5, 300), (2, -3)), [[1], [2]], [[1, 2, 3]], [[nan, 1], [2, 3]], [[1j, 1], [2, 3]], np.array([[1, 2], [3, 4]], "f4"), np.array([[1, 300], [3, 4]]), [[True, False], [False, True]], [[-1, 2**64 - 1], [0, 0]], []]
for dtype in ALL_NUMERIC:
    a = values(dtype, (2, 3), rng)
    for v in VALUES + PAIRS:
        call("pad", a, ((1, 2), (2, 1)), constant_values=v)
        if not isinstance(v, str):
            call("pad", a, ((3, 2), (2, 4)), mode="linear_ramp", end_values=v)
    for mode in STATS:
        for length in [None, 1, 2, 10, 0, (1, 2), (0, 1), (1, 0), ((1, 2), (3, 1)), ((9, 2), (3, 9)), 1.5, 2.5, -1, nan, [1, 2, 3]]:
            call("pad", a, ((1, 2), (2, 1)), mode=mode, stat_length=length)
    for mode in ["reflect", "symmetric"]:
        for n in [1, 2, 3, 6]:
            for width in WIDTHS:
                call("pad", values(dtype, n, rng), width, mode=mode, reflect_type="odd")
        call("pad", a, ((5, 7), (4, 9)), mode=mode, reflect_type="odd")
        call("pad", a, 3, mode=mode, reflect_type="xyz")
    call.callback(a, 2, before=7, after=9)
call.callback(np.zeros((2, 3, 2)), ((1, 2), (0, 3), (2, 0)), before=1.5, after=-2)
call.callback(np.zeros((2, 0)), 1, before=1, after=2)
call.callback(np.array(3), 1, before=1, after=2)
call.callback(np.asfortranarray(np.ones((2, 3))), {1: 2}, before=1, after=2)

for _ in range(1500):
    dtype = str(rng.choice(["b", "B", "i", "l", "e", "f", "d", "D"]))
    shape = tuple(int(n) for n in rng.integers(1, 5, rng.integers(1, 4)))
    a = values(dtype, shape, rng)
    mode = str(rng.choice(MODES))
    width = tuple((int(x), int(y)) for x, y in rng.integers(0, 8, (len(shape), 2)))
    kwargs = {}
    if mode in STATS and rng.random() < 0.6:
        kwargs["stat_length"] = tuple((int(x), int(y)) for x, y in rng.integers(1, 5, (len(shape), 2)))
    if mode in ["reflect", "symmetric"] and rng.random() < 0.5:
        kwargs["reflect_type"] = "odd"
    if mode == "linear_ramp":
        kwargs["end_values"] = tuple((int(x), int(y)) for x, y in rng.integers(0, 90, (len(shape), 2)))
    call("pad", np.asfortranarray(a) if rng.random() < 0.2 else a, width, mode=mode, **kwargs)
call.save()
