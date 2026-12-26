"""Golden cases for `numpy.polynomial.chebyshev`: what all bases have, and its extras."""

import contextlib
import itertools

import polynomial_cases as cases
from golden import *  # must come before numpy
import numpy as np
from numpy.polynomial import Chebyshev, chebyshev

nan, inf = np.nan, np.inf

cases.record_functions("chebyshev_functions", chebyshev)
cases.record_random("chebyshev_random", chebyshev, seed=20260102)
cases.record_fits("chebyshev_fits", chebyshev)
cases.record_series("chebyshev_series", chebyshev, others=["Polynomial"])
cases.record_series_fits("chebyshev_series_fits", chebyshev)
cases.record_objects("chebyshev_objects", chebyshev, others=["Polynomial"])

g = Golden("polynomial", "chebyshev_extras", duplicates="skip")
rng = np.random.default_rng(3)


def record(name, *args):
    with contextlib.suppress(Unencodable):
        g.case(name.lstrip("_"), getattr(chebyshev, name), *args)


# --- conversion ---------------------------------------------------------------

series = [[1], [0], [0, 0, 0], [1, 2], [1, 2, 3], [1, 2, 0, 0], [0.5, 0, 0, 0, 2], [1j, 2, 3, 1 - 1j], 3, 2.5, [],
          [[1, 2]], [nan, 1, 2, 3], [1, 2, inf], [1e308, 1e308, 1e308, 1e308], np.array(["a"]), np.array(["a"] * 4),
          np.arange(12.0)[::-2], np.arange(5, dtype=">f4"), [-0.0, 1.0, -0.0, 1.0]]
series += [np.array([1, 0, 2, 1]).astype(c) for c in cases.ALL_TYPES]
series += [[0] * i + [1] for i in range(12)]
series += [rng.normal(size=n) for n in range(1, 16)]
series += [rng.normal(size=n).astype("f") for n in range(1, 8)]
series += [rng.normal(size=n) + 1j * rng.normal(size=n) for n in range(1, 8)]
for c in series:
    record("cheb2poly", c)
    record("poly2cheb", c)

# --- z-series, which are private ----------------------------------------------

vectors = [np.array(c) for c in series if np.ndim(c) == 1]
for c in vectors:
    if c.dtype.kind == "U":
        continue
    record("_cseries_to_zseries", c)
    record("_zseries_to_cseries", c)


def symmetric(a):
    return chebyshev._cseries_to_zseries(a)


def antisymmetric(a):
    return np.concatenate([-a[::-1], [0], a]).astype(a.dtype)


def derivative(zs):
    return chebyshev._zseries_der(zs.copy())


# Without longdouble, whose results have to be exact in the port's 64 bits.
for c in "efdFD":
    parts = [rng.normal(size=n).astype(c) for n in range(1, 8)]
    for a, b in itertools.product(parts, repeat=2):
        record("_zseries_mul", symmetric(a), symmetric(b))
        record("_zseries_div", symmetric(a), symmetric(b))
    for a in parts:
        record("_zseries_div", antisymmetric(a), symmetric(parts[1]))
        record("_zseries_div", symmetric(a), np.array([2.0]).astype(c))
        with contextlib.suppress(Unencodable):
            g.case("zseries_der", derivative, symmetric(a))
        record("_zseries_int", symmetric(a))
        record("_zseries_int", antisymmetric(a))
record("_zseries_div", np.longdouble([1, 2, 1, 2, 1]), np.longdouble([2, 1, 2]))
record("_zseries_div", np.array([1, 2, 1]), np.array([2]))
record("_zseries_div", np.array([1, 2, 1]), np.array([2, 1, 2]))
record("_zseries_div", np.array([0.0, 2, 0]), np.array([0.0, 1, 0]))

# --- points and weights -------------------------------------------------------

counts = [*range(-1, 20), 64, 100, 257, 2.0, 2.5, 0.5, -1.5, nan, inf, 1j, True, np.int8(5), np.uint8(255), np.int8(127),
          np.float32(6), np.float64(1e3), np.array(7), np.array([3]), np.array(4.0), np.bool(True), 10**30, 2**62]
for n in counts:
    for name in ["chebgauss", "chebpts1", "chebpts2"]:
        record(name, n)

for x in [0, 1, 0.5, -1, 2, 0.5j, True, np.float32(0.25), np.float64(0.25), np.int8(1), np.complex64(0.5j), nan, inf,
          np.linspace(-1, 1, 11), np.linspace(-1, 1, 11)[1:-1], np.float32([0.1, 0.9, -1.0]), np.array([0.5j, 1]),
          np.arange(3), np.array([True, False]), np.array([[0.5], [0.25]]), np.zeros(0), np.array(["a"])]:
    record("chebweight", x)

# --- interpolation ------------------------------------------------------------


def failing(x):
    raise ValueError("no value")


# The functions use no routines of the platform's libm. Those in Rust have the same names.
FUNCTIONS = {
    "cubic": lambda x: x * (x - 1) * (x - 2),
    "abs": np.abs,
    "rational": lambda x: 1 / (1 + 25 * x * x),
    "single": lambda x: np.abs(x).astype("f"),
    "complex": lambda x: (x + 1j) * x,
    "integers": lambda x: (4 * x).astype(int),
    "truth": lambda x: x > 0,
    "columns": lambda x: np.stack([x, x * x, 1 - x], 1),
    "constant": lambda x: 2.5,
    "one": lambda x: np.ones(1),
    "short": lambda x: x[1:],
    "infinite": lambda x: 1 / (x * 0),
    "failing": failing,
}


def interpolate(name, deg):
    return chebyshev.chebinterpolate(FUNCTIONS[name], deg)


def power(deg, p):
    def powx(x, p):
        return np.prod([x] * p, axis=0) if p else np.ones_like(x)

    return chebyshev.chebinterpolate(powx, deg, (p,))


def interpolate_class(name, deg, *args, **kwargs):
    return cases.plain(Chebyshev.interpolate(FUNCTIONS[name], deg, *args, **kwargs))


for name in FUNCTIONS:
    for deg in [0, 1, 2, 3, 4, 7, 12, 30]:
        g.case("interpolate", interpolate, name, deg)
        g.case("cls.interpolate", interpolate_class, name, deg)
        g.case("cls.interpolate", interpolate_class, name, deg, [0, 3])
for deg in [-1, 10.0, 2.5, nan, 1j, True, np.int8(3), np.uint8(255), np.uint8(4), np.int64(-2), np.array(3),
            np.array([3]), [3], [], "3", np.bool(True), np.uint64(2), 10**30, 2**62, -(10**30)]:
    g.case("interpolate", interpolate, "cubic", deg)
    g.case("cls.interpolate", interpolate_class, "cubic", deg)
for deg in range(10):
    for p in range(deg + 1):
        g.case("interpolate_power", power, deg, p)
for domain in [None, [0, 1], (0, 2.5), np.float32([1, 2]), [1j, 2], [1, 1], [1], [1, 2, 3], [], [[1, 2]], [2, 0],
               [nan, 1], np.arange(2), np.array([3.0, 3.0])]:
    for name in ["cubic", "columns"]:
        g.case("cls.interpolate", interpolate_class, name, 3, domain=domain)
g.save()
