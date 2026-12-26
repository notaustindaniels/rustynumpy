"""Golden cases for linspace, logspace and geomspace."""

import golden
from golden import *  # must come before numpy
import numpy as np
from random_index import TYPES, VALUES, pick, values

INEXACT = [np.dtype(c) for c in "efdgFDG"]
INTEGERS = [np.dtype(c) for c in "bBhHiIlLqQ"]


class Cases(Golden):
    def call(self, name, *args, **kwargs):
        try:
            return self.case(name, getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


g = Cases("core", "manip_linspace", duplicates="skip")
rng = g.rng
tiny = np.finfo(float).tiny
for start, stop in (
    (0, 10), (2, 10), (0, 1), (0, 0), (1, 1), (10, 0), (-1, 1), (0.0, 1.0), (1.5, -3), (0, 1j), (1 + 2j, 3 - 4j), (0.1, 0.7), (1e300, -1e300), (0, 5e-324), (0, 3 * tiny / 2**52),
    (1, 1 + 1e-15), (-(2**63), 2**63 - 1), (0, 2**64 - 1), (0, 2**70), (2**70, 1.5), (True, False), (float("inf"), 1), (0, float("nan")), (float("-inf"), float("inf")), (1e308, -1e308 - 1e308),
    (np.float32(0.1), 1), (np.float32(0.1), np.float32(0.7)), (np.float16(1), 3), (np.float16(1), 3.5), (np.int8(100), np.int8(-100)), (np.uint8(5), np.uint8(1)), (np.int64(3), 9), (np.complex64(1j), 2),
    (np.float32(1), 1j), (np.array(1.0), 2), (np.array(1), np.array(4.0, "f4")), (np.float64(0), 1), (np.uint64(2**63), np.uint64(0)), (np.bool_(True), 3), (0, np.float32(1e-45)),
):
    for num in (0, 1, 2, 3, 5, 50):
        for endpoint in (True, False):
            g.call("linspace", start, stop, num=num, endpoint=endpoint, retstep=True)
    g.call("linspace", start, stop)
    for dtype in INTEGERS[::3] + INEXACT + [np.dtype(c) for c in ("?", ">f8", ">i4", "S5", "O")]:
        g.call("linspace", start, stop, num=4, dtype=dtype)
# Quotients of longdouble numbers have more digits here than in the port.
for num in (0, 1, 2, 3, 5):
    g.call("linspace", np.longdouble(1), 2, num)
    g.call("linspace", np.zeros(2, "g"), 2, num)
for num in (-1, -(2**40)):
    g.call("linspace", 0, 1, num)
    g.call("logspace", 0, 1, num)
    g.call("geomspace", 1, 2, num)
for num in (7, 64, 65, 513, 1000):
    g.call("linspace", 0.1, 17.3, num)
    g.call("linspace", -3, 5, num, endpoint=False)
    g.call("linspace", np.float32(0.1), np.float32(17.3), num)
    g.call("linspace", -100, 100, num, dtype=np.dtype("i4"))
ends = [
    (np.array([0, 1]), np.array([5, 9])), (np.array([0.0, 1.0]), 5), (0, np.array([1, 2, 3])), (np.array([[1], [2]]), np.array([3, 4, 5])), (np.array([1, 2]), np.array([1, 2])),
    (np.array([1, 2]), np.array([1, 5])), (np.array([1.5, 2], "f4"), 7), (np.array([1, 2], "f2"), np.array([4, 5], "i1")), (np.array([1j, 2]), 0), (np.zeros((0,)), 1), (np.zeros((2, 0)), 1),
    (np.array([1]), 2), (np.array([1, 2]), np.array([1, 2, 3])), (np.array([True, False]), 3), (np.array([1, 2], ">f4"), 9), (np.array([1, 2], ">f8"), 9), (np.array([1, 2], ">i4"), 9), ([1, 2], [3, 4]), ([1, 2], 3.0),
    (np.array([2**62, 1], "i8"), np.array([-(2**62), 2])), (np.array(["a"]), 1), (np.zeros(2, "i4,i4"), 1), (np.array([0, 0.0]), np.array([5e-324, 1.0])),
]
for start, stop in ends:
    for num in (0, 1, 2, 4):
        for endpoint in (True, False):
            g.call("linspace", start, stop, num=num, endpoint=endpoint, retstep=True)
    for axis in (-3, -2, -1, 0, 1, 2, 5, None, (0,), (0, 1)):
        g.call("linspace", start, stop, num=3, axis=axis)
        g.call("linspace", start, stop, num=3, axis=axis, dtype=np.dtype("i4"))
    for dtype in ("f4", "c8", "i1", ">f8", "S4", "U9", "O"):
        g.call("linspace", start, stop, 3, dtype=np.dtype(dtype))
for a in VALUES:
    for b in VALUES:
        x, y = values(a, (), 1), values(b, (2,), 5)
        g.call("linspace", x, y, 4)
        g.call("linspace", x[()], y[0], 4, retstep=True)
for start, stop, dtype in (("a", 1, None), (np.timedelta64(0, "s"), np.timedelta64(10, "s"), None), (np.datetime64(0, "s"), np.datetime64(10, "s"), None), (0, 5, "m8[s]"), (0, 5, "M8[s]"), (np.array([0, 1], "m8[s]"), np.array([9, 9], "m8[s]"), None)):
    g.call("linspace", start, stop, 3, **({"dtype": np.dtype(dtype)} if dtype else {}))
g.call("linspace", 0, 1j, 3, dtype=np.dtype("i4"))
for _ in range(500):
    a, b = (golden.sample(pick(rng, VALUES), pick(rng, [(), (), (2,), (3, 1), (1, 3)]), rng) for _ in range(2))
    if (a.ndim and b.ndim) and (a.shape + b.shape).count(2) == 1:
        a = a[..., :1]
    g.call("linspace", a[()], b[()], int(rng.integers(0, 9)), endpoint=bool(rng.integers(0, 2)), axis=pick(rng, [0, 0, -1]), retstep=True)
g.save()

g = Cases("core", "manip_logspace", duplicates="skip")
rng = g.rng
for start, stop in (
    (0, 6), (2, 3), (0.0, 1.0), (-3, 3.5), (6, 0), (1j, 2), (0, 400), (np.float32(0), 3), (np.float32(0.5), np.float32(3)), (np.float16(0), np.float16(2)), (np.array([0, 1]), 3), (np.array([[1], [2]]), np.array([1, 2])),
    (np.array([1.5, 2], "f4"), np.array([3, 4], "f4")), (0, np.array([1, 2, 3])), (np.complex64(1), 2),
):
    for num in (0, 1, 2, 5):
        for endpoint in (True, False):
            g.call("logspace", start, stop, num=num, endpoint=endpoint)
    for base in (2, 2.0, 10, 0.5, 0, -2.0, 1, 2j, np.float32(2), np.float64(10), np.array(3), np.array([1, 2]), np.array([2.0, 3.0], "f4"), [2, 10], np.array([[2], [4]]), np.array([1, 2, 3])):
        g.call("logspace", start, stop, num=3, base=base)
        for axis in (0, -1, 1, 3, None, (0,)):
            g.call("logspace", start, stop, num=4, base=base, axis=axis)
    for dtype in ("i4", "f4", "f8", "c8", "u1", ">f8"):
        g.call("logspace", start, stop, num=4, dtype=np.dtype(dtype))
    g.call("logspace", start, stop)
g.call("logspace", np.ones((1,) * 33), 2, 3, base=np.array([1, 2]))
for start, stop in (
    (1, 1e6), (1, 256), (8, 2), (1, 1000), (1000, 1), (-100, -1), (-1, -100), (1, -1), (-3, 3), (1, 1j), (1j, 16j), (-1j, -16j), (1 + 1j, 1000 + 1000j), (-1 + 1j, -1000 + 1000j), (-1, 3 + 2j), (3 + 2j, -1), (1e-300, 1e300),
    (0, 3), (3, 0), (0.0, 1), (0j, 1), (True, 9), (5e-324, 1), (float("inf"), 1), (float("nan"), 1), (2, float("inf")), (1, 1), (0.1, 0.7), (np.float32(1), np.float32(8)), (np.float16(1), np.float16(300)), (np.int8(1), np.int8(100)),
    (np.complex64(1j), 8), (np.array([1.0, 2.0]), np.array([100.0, 200.0])), (np.array([1, 2]), 64), (np.array([[1], [-2]]), np.array([[-8, -16]])), (np.array([1, 0]), 2), (np.array([-1.0, 1j]), np.array([-8, 8j])),
    (np.array([1.5, 2], "f4"), 7), ([1, 2], [3, 4]), (np.array([1, 2], ">f8"), 9), (np.zeros(0), 3), (np.array([1, 2, 3]), np.array([1, 2])), (2**70, 2**80), (np.array([1, 2], "i1"), np.array([100, 3], "i1")),
):
    for num in (0, 1, 2, 4, 9):
        for endpoint in (True, False):
            g.call("geomspace", start, stop, num=num, endpoint=endpoint)
    g.call("geomspace", start, stop)
    for dtype in ("i4", "f2", "f4", "f8", "c8", "c16", "u1", ">f8", ">c8"):
        g.call("geomspace", start, stop, num=4, dtype=np.dtype(dtype))
    for axis in (-1, 1, -2, 2, None, (0,)):
        g.call("geomspace", start, stop, num=3, axis=axis)
for a in VALUES[1:]:
    for b in VALUES[1:]:
        g.call("logspace", values(a, (), 0)[()], values(b, (2,), 1), 3)
        g.call("geomspace", values(a, (), 3)[()], values(b, (2,), 5), 3)
for _ in range(400):
    a, b = (golden.sample(pick(rng, VALUES[1:]), pick(rng, [(), (), (3,), (2, 1), (1, 3)]), rng) for _ in range(2))
    g.call("geomspace", a[()], b[()], int(rng.integers(0, 9)), endpoint=bool(rng.integers(0, 2)), axis=pick(rng, [0, 0, -1]))
    a, b = (np.clip(x, -5, 5).astype(x.dtype) if x.dtype.kind != "c" else x for x in (a, b))
    g.call("logspace", a[()], b[()], int(rng.integers(0, 9)), endpoint=bool(rng.integers(0, 2)), axis=pick(rng, [0, 0, -1]), base=pick(rng, [2, 10.0, np.float32(3), 0.25]))
g.save()
