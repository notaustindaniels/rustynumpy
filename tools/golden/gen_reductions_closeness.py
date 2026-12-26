"""Golden files for isclose, allclose, array_equal and array_equiv (crates/core/tests/reductions)."""

from golden import ALL_DTYPES, ALL_NUMERIC, LONGLONGS, STRUCTURED, Golden, layouts, sample, special

import numpy as np
from random_views import random_view
from reductions import recorder, values

g = Golden("core", "reductions_closeness", duplicates="skip")
call = recorder(g)
rng = g.rng
NUMBERS = ALL_NUMERIC + LONGLONGS
np.seterr(all="ignore")


def pick(items):
    return items[int(rng.integers(0, len(items)))]


def near(a, scale):
    """Other values close to those of `a`."""
    if a.dtype.kind in "biu":
        return a.copy()
    return np.asarray(a + a * rng.choice([0, 0.5, 1, 1.5, -1], a.shape) * scale).astype(a.dtype)


# --- isclose -----------------------------------------------------------------------------

for dtype in NUMBERS:
    a = special(dtype)
    for equal_nan in [False, True]:
        call("isclose", a, a, equal_nan=equal_nan)
        # Which loop takes the absolute value of complex numbers that lie in reverse, and
        # whether it reports an overflow, depends on the CPU.
        call("isclose", a, a[::-1].copy() if dtype.kind == "c" else a[::-1], equal_nan=equal_nan)
        call("isclose", a, rng.permutation(a), equal_nan=equal_nan)
        call("allclose", a, a.copy(), equal_nan=equal_nan)
    for state in ["raise", "ignore", "warn"]:
        call(f"isclose {state}", a, rng.permutation(a))
    call("isclose", a, 1)
    call("isclose", 1, a)
    call("isclose", a, 1.5)
    call("isclose", 1.5, a, equal_nan=True)
    call("isclose", a, 1j)
    call("isclose", a, np.float32(1))
    call("isclose", a, float("nan"), equal_nan=True)
    call("isclose", a, float("inf"))
    for x in a[:: max(len(a) // 6, 1)]:
        for y in [x, a[0], a[-1]]:
            call("isclose", x, y)
            call("allclose", x, y, equal_nan=True)
    for scale in [1e-5, 1e-3]:
        b = values(dtype, 8, rng)
        c = near(b, scale)
        call("isclose", b, c)
        call("isclose", b, c, rtol=1e-3)
        call("isclose", b, c, rtol=0)
        call("isclose", b, c, atol=0.01)
        call("isclose", b, c, atol=0, rtol=0)
        call("allclose", b, c, rtol=1e-2)
    for other in NUMBERS:
        call("isclose", values(dtype, 4, rng), values(other, 4, rng), rtol=0.5)

for i in range(700):
    a = random_view(rng, pick("fdeFDhlB?"), max_ndim=3, max_bytes=120)
    b = near(a, 1e-5) if rng.random() < 0.5 else values(pick("fdDl"), a.shape[-1:], rng)
    kwargs = {}
    if rng.random() < 0.5:
        kwargs["rtol"] = pick([0, 1, 1e-3, 0.5, -0.1, 1e300, np.float32(0.1), np.float64(1e-5), np.array([0.5]), 1j, np.array(2)])
    if rng.random() < 0.5:
        kwargs["atol"] = pick([0, 1, 1e-3, 100.0, -1.0, 1e300, np.float32(0.1), np.float64(1e-8), np.array([[0.5]]), np.array(3), np.int8(5)])
    if rng.random() < 0.3:
        kwargs["equal_nan"] = True
    call(pick(["isclose", "isclose", "allclose"]), a, b, **kwargs)

# Scalars
SCALARS = [0, 1, -3, 1.0, 1.0 + 1e-9, float("inf"), float("-inf"), float("nan"), 1e308, 1e-300, 2j, 1 + 1e-9j,
           complex("nan"), np.float32(1), np.float64(1 + 1e-9), np.float16(1), np.int64(1), np.int8(-128),
           np.int64(-(2**63)), np.uint8(255), np.bool(True), np.complex64(1), np.float32(np.inf), np.float64(np.nan)]  # fmt: skip
for x in SCALARS:
    for y in SCALARS:
        call(pick(["isclose", "isclose", "allclose"]), x, y, equal_nan=bool(rng.integers(0, 2)))
        if rng.random() < 0.2:
            call(f"isclose {pick(['raise', 'warn'])}", x, y, rtol=pick([1e-5, 1e300, np.float32(1e-5), 2]), atol=pick([0, 1e-300, np.float64(1e-3)]))
call("isclose", 2**70, 2**70)
call("isclose", 1.0, 2**70)
call("isclose", 1.0, 2**1030)
call("isclose", 2**1030, 1.0)
call("isclose", np.array([1.0]), 2**1030)
call("isclose", 1.7e308 + 1.7e308j, 1.7e308 + 1.7e308j)

# Tolerances that are no numbers
a = np.array([1.0, 2.0, np.nan])
for state in ["", " raise", " ignore", " warn"]:
    for x in [float("nan"), float("inf"), float("-inf"), np.float64(np.nan)]:
        call("isclose" + state, a, a, rtol=x)
        call("isclose" + state, a, a, atol=x)
        call("allclose" + state, a, a[::-1], atol=x, rtol=1e-3)
        call("isclose" + state, 1.0, 2.0, atol=x, rtol=2)
        for y in [1, float("nan"), float("inf")]:
            call("isclose" + state, np.array([1, 2, 3]), np.array([1, 2, 3]), atol=x, rtol=y)
call("isclose", a, a, atol=complex("nan"))
call("isclose", a, a, atol=np.array(np.nan))
for rtol in [np.array([0, 1.0, 2.0]), np.array([[0], [1.0]]), np.array([1.0, 2.0])]:
    call("isclose", a, a[::-1], rtol=rtol)
    call("isclose", a, a[::-1], atol=rtol)
    call("isclose", a, 2, atol=rtol, rtol=rtol)
    call("allclose", 1, 2, atol=rtol)
call("isclose", a, a[:2])
call("allclose", a, a[:2])
call("isclose", np.zeros(0), np.zeros(0))
call("allclose", np.zeros(0), np.zeros(0))
call("allclose", np.zeros((0, 3)), np.zeros(3))
for b in layouts(values("f", (2, 3), rng)):
    call("isclose", b, near(b, 1e-5))
    call("isclose", 1.5, b)

# --- array_equal, array_equiv --------------------------------------------------------------

OTHERS = [d for d in ALL_DTYPES if d.kind not in "OTmMSU" and d != STRUCTURED[1]]  # which has strings
for dtype in OTHERS:
    a = special(dtype)
    b = a.copy()
    for equal_nan in [False, True]:
        call("array_equal", a, a, equal_nan=equal_nan)
        call("array_equal", a, b, equal_nan=equal_nan)
        call("array_equal", a, a[::-1], equal_nan=equal_nan)
        call("array_equal", a, a[1:], equal_nan=equal_nan)
        call("array_equal", a[:4], a[:4].copy(), equal_nan=equal_nan)
        call("array_equal", a[:0], a[:0].copy(), equal_nan=equal_nan)
        call("array_equal", a[-1:], a[-1:].copy(), equal_nan=equal_nan)
        call("array_equal", a[:2], a[2:4], equal_nan=equal_nan)
    call("array_equiv", a, b)
    call("array_equiv", a, a[1:])
    call("array_equiv", a, a[:1])
    call("array_equiv", np.stack([a, a]), a)
    call("array_equiv", np.stack([a, a]), a[:, None])
    for other in OTHERS:
        if (rng.random() < 0.3 or dtype.names or other.names):
            x, y = np.zeros(2, dtype), np.zeros(2, other)
            call("array_equal", x, y)
            call("array_equal", x, y, equal_nan=True)
            call("array_equiv", x, y[:1])
for shape in [(), (1,), (2, 3), (0, 2)]:
    for a in layouts(sample("d", shape, rng)):
        call("array_equal", a, a.copy())
        call("array_equiv", a, a.copy(), )
nan = np.full(3, np.nan)
for a in [nan, nan.astype("f"), nan.astype("D"), np.array([1, np.nan]), np.array([np.nan, 1, np.nan])]:
    for b in [nan, nan.astype("e"), np.array([1, np.nan]), np.array([1, 2]), np.array([np.nan, 2, np.nan]), np.arange(3)]:
        call("array_equal", a, b, equal_nan=True)
        call("array_equal", a, b)
call("array_equal", np.array([1, 2]), 1)
call("array_equal", 1, 1.0)
call("array_equiv", np.array([1, 1]), 1)
call("array_equiv", [1, 2], [[1, 2], [1, 2]])
call("array_equal", STRUCTURED[0].type(b"\0" * 12), 0)
g.save()
