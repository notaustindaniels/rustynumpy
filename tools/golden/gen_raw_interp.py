"""Golden cases for crates/core/src/raw/interp.rs: np.interp and interp_complex.

  raw_interp            everything but
  raw_interp_objects    integers that become Python objects
  raw_interp_dates      dates that become numbers
"""

import golden
import numpy as np
from golden import Golden, layouts, special
from numpy._core.multiarray import interp_complex

g = Golden("core", "raw_interp", duplicates="skip")
rng = g.rng
nan, inf = np.nan, np.inf


def record(*args, **kw):
    """Record a call, with the names that longdouble dtypes have in the port."""
    before = len(g.lines)
    g.case(*args, **kw)
    if len(g.lines) > before:
        g.lines[-1] = g.lines[-1].replace("float128", "float64").replace("complex256", "complex128")


def interp(*args, **kw):
    record("interp", np.interp, *args, **kw)


def points(n, lo=0.0, hi=10.0):
    return np.sort(rng.uniform(lo, hi, n))


# Number of points on both sides of every special case, and orders of x that make the last
# position a good guess, a bad one and a guess that is nearly right.
for n in (0, 1, 2, 3, 4, 5, 6, 12, 13, 40, 200):
    xp = points(n)
    f, z = rng.normal(size=n), rng.normal(size=n) + 1j * rng.normal(size=n)
    for m in (0, 1, 3, 60):
        for kind in ("sorted", "random", "steps"):
            x = rng.uniform(-1, 11, m)
            if kind == "sorted":
                x = np.sort(x)
            elif kind == "steps":
                x = np.linspace(0, 10, m) + rng.uniform(-0.6, 0.6, m)
            interp(x, xp, f)
            interp(x, xp, z)
    interp(np.concatenate([xp, xp[::-1], [nan]]), xp, f)
    interp(np.concatenate([xp, xp[::-1], [nan]]), xp, z)
xp, x = np.arange(100.0), rng.integers(0, 100, 300) + rng.choice([0.0, 0.25, 1e-14], 300)
interp(x, xp, rng.normal(size=100))
interp(x[:50], xp, rng.normal(size=100))
interp(np.repeat(np.arange(0, 100, 9.0), 2), xp, xp**2)

xp, f = np.array([1.0, 2.0, 4.0, 7.0, 7.5]), np.array([3.0, -1.0, 0.5, 2.0, 2.0])
z = f + 1j * f[::-1]
x = np.array([-5.0, 1.0, 1.5, 2.0, 3.9, 7.0, 7.2, 7.5, 9.0, nan, inf, -inf, -0.0])
for left in (None, -99.5, 0, nan, True):
    for right in (None, 88.25, inf):
        interp(x, xp, f, left=left, right=right)
        interp(x, xp, z, left=left, right=right)
        interp(x, xp[:1], f[:1], left=left, right=right)
        interp(x, xp[:1], z[:1], left=left, right=right)
interp(x, xp, z, left=1 - 2j, right=3j)
interp(x, xp, f, left=1 - 2j)
interp(x, xp, f, right=1 - 2j)
interp(x, xp, f, left=1 - 2j, period=3)
interp(np.array([]), xp, f, left=1 - 2j)
g.case("interp_complex", interp_complex, x, xp, f)
g.case("interp_complex", interp_complex, x, xp, z, 1 + 1j, 5)
g.case("interp_complex", interp_complex, x, xp, z, left=None, right=2j)

# Points at the same place and infinite numbers.
values = [0.0, 1.0, 1.0, inf, -inf, nan, 2.0]
for n in (2, 3, 5, 6):
    for _ in range(40):
        xp = np.sort(rng.choice([0.0, 1.0, 1.0, 2.0, 3.0, inf, -inf], n))
        f = rng.choice(values, n)
        x = np.array([-inf, -1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, inf])
        interp(x, xp, f)
        interp(x[4:6], xp, f)
        interp(x, xp, f + 1j * 0 if _ % 2 else f + 1j * rng.choice([0.0, 1.0, 2.0], n))
# Not sorted: garbage, but always the same.
for n in (3, 5, 9, 30):
    for _ in range(12):
        xp = rng.permutation(np.append(np.arange(n - 1.0), nan if _ % 4 == 0 else n))
        interp(rng.uniform(-1, n, 25), xp, np.arange(n) ** 2.0)

xp, f = np.array([1.0, 2.0, 4.0, 7.0, 7.5]), np.array([3.0, -1.0, 0.5, 2.0, 2.0])
x = np.array([[0.5, 1.5, 2.0], [3.0, 7.25, 8.0]])
for v in layouts(x):
    interp(v, xp, f)
    interp(v, xp, f, period=2.5)
for v in layouts(xp):
    interp(x, v, f)
    interp(x, v, f, period=6)
for v in [*layouts(f), *layouts(f + 2j)]:
    interp(x, xp, v)
    interp(x, xp, v, period=6)
for v in (2.5, np.array(2.5), np.float32(2.5), 3, [], [[1, 2.5]], [nan]):
    interp(v, xp, f)
    interp(v, [1, 2, 3], [4, 5, 7])
    interp(v, [1, 2, 3], [4, 5, 7], period=3)

for period in (1, 2.5, 6, 360, -4.5, 1e-3, inf, nan, 0, 0.0, -0.0):
    for x in (np.linspace(-20, 20, 31), np.array([inf, 0.0, nan]), 3.0):
        for value in (f, f + 1j):
            interp(x, xp, value, period=period)
            interp(x, xp[::-1], value, period=period)
interp([-180, -170, 185, 365], [190, -190, 350, -350], [5, 10, 3, 4], period=360)
interp([1.0, 2.0], [], [], period=3)
interp([], [], [], period=3)
interp([1.0], [2.0], [5.0], period=3)
interp([1.0], [2.0, inf], [5.0, 1.0], period=3)
interp([1.0], [2.0, 5.0, 8.0, 1.0], [1.0, 2.0, 3.0, 4.0], period=3)
interp([1.0, 2.0], [], [])
interp([], [], [])
interp([], [], [1.0])
interp([1.0], [], [1.0])
interp([1.0], [1.0, 2.0], [1.0])
interp([1.0], [1.0, 2.0], [1.0], period=2)
interp([1.0], [1.0, 2.0], [1j])
interp([1.0], [[1.0, 2.0]], [1.0, 2.0])
interp([1.0], [1.0, 2.0], [[1.0, 2.0]])
interp([1.0], [[1.0, 2.0]], [1.0, 2.0], period=2)
interp([1.0], 1.0, 2.0)
interp([1.0], 1.0, 2.0, period=2)

for dtype in golden.ALL_NUMERIC + golden.LONGLONGS + golden.LONGDOUBLES + golden.DATETIMES[:1]:
    a = np.array([1, 2, 4], "i8").astype(dtype)
    if dtype.kind == "M":
        a = a.copy()
    interp(a, [0.5, 1, 3], [1, 2, 7])
    interp([1, 1.5], a[1:], [1, 2])
    interp([1, 1.5], [0, 2, 3], a)
    if dtype.kind != "M":
        interp(a, [0.5, 1, 3], [1, 2, 7], period=2)
        interp([1, 1.5], a[1:], [1, 2], period=2)
        interp([1, 1.5], [0, 2, 3], a, period=5)
for dtype in golden.STRINGS + [np.dtype("V3")]:
    a = np.array(["1", "2"], "S1").astype(dtype)
    interp(a, [0.5, 1], [1, 2])
    interp([1, 1.5], a, [1, 2])
    interp([1, 1.5], [1, 2], a)
interp(np.array(["1.5"]), [0.5, 1], [1, 2], period=2)
for v in (["1.5"], ["x", "1"], [1j], [2**70], "1.5", 1j, [1.5, True]):
    interp(v, [0.5, 1], [1, 2])
    interp([0.7], v, [1] * np.size(v))
    if v != [2**70]:
        interp([0.7] * np.size(v), [1] * np.size(v), v)
    interp(v, [0.5, 1], [1, 2], period=2)
g.save()

g = Golden("core", "raw_interp_objects")
interp([0.7], [1], [2**70])
interp([0.7], [1], [2**70], period=2)
g.save()

g = Golden("core", "raw_interp_dates")
for dtype in golden.DATETIMES + golden.TIMEDELTAS:
    a = np.array([1, 2, 4], "i8").view(dtype)
    for period in (None, 5):
        interp(a[0], [0.5, 1, 3], [1, 2, 7], period=period)
        interp([1, 1.5], a[0], [1], period=period)
    interp(a, [0.5, 1, 3], [1, 2, 7], period=2)
    interp([1, 1.5], a, [1, 2, 0], period=5)
    interp([1, 1.5], [0, 2, 3], a, period=5)
g.save()
