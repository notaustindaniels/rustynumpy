"""Golden cases for `legendre`, `hermite`, `hermite_e` and `laguerre` of `numpy.polynomial`.

`polynomial_cases.py` has the cases that all bases share. Here are those of the functions that only these
modules have: conversions from and to power series, Gauss quadrature and the weight functions; and the
conversion of series between all pairs of classes.
"""

import contextlib
import fractions
import itertools

import polynomial_cases as cases
from golden import *  # must come before numpy
import numpy as np
from numpy.polynomial import hermite, hermite_e, laguerre, legendre

nan, inf = np.nan, np.inf
MODULES = [legendre, hermite, hermite_e, laguerre]


F = fractions.Fraction


def objects(*values):
    a = np.empty(len(values), object)
    a[:] = values
    return a


def record_own(topic, module, seed):
    g = Golden("polynomial", topic, duplicates="skip")
    m = cases.Module(module)
    rng = np.random.default_rng(seed)

    def call(op, function, *args, **kwargs):
        with contextlib.suppress(Unencodable):
            g.case(op, function, *args, **kwargs)

    g.case("constants", lambda: tuple(m[name] for name in ["domain", "zero", "one", "x"]))

    to_poly, from_poly = getattr(module, m.prefix + "2poly"), getattr(module, "poly2" + m.prefix)
    series = [[0] * i + [1] for i in range(11)]
    # the polynomials that NumPy's tests list
    series += [to_poly(c) for c in series] + [from_poly(c) for c in series]
    series += [cases.some(c, 1, 2, 3, 1) for c in cases.ALL_TYPES]
    series += [cases.some(c, *range(1, n)) for c in "fdFDle" for n in [2, 3, 4]]
    series += [rng.normal(size=n) for n in range(1, 14)]
    series += [rng.normal(size=n).astype("f") for n in range(1, 8)]
    series += [(rng.normal(size=n) + 1j * rng.normal(size=n)).astype(c) for n in range(1, 7) for c in "FD"]
    series += [
        3, 2.5, 1j, [], [0], [0, 0], [1, 2, 0, 0], [[1, 2]], np.array(["a"]), [1, nan, 2], [nan], [1, inf, 1, 2],
        [1e308] * 4, [1e-320] * 4, [2**63, 1, 2], np.arange(8.0)[::-2], np.arange(4, dtype=">f4"),
        [-0.0, 0.0, -0.0, 1.0], [0.0, 0.0, 1.0, 0.0],
    ]
    for c in series:
        call("2poly", to_poly, c)
        call("poly2", from_poly, c)

    x = [2, 0, -3, 2.5, -0.0, nan, inf, -inf, 1e200, 1j, 1 + 2j, 10**6, 30.0, 800, True,
         [], [1, 2], [0.5, nan, inf], [[1, 2], [3, 4]], np.linspace(-5, 5, 11), np.linspace(0, 10, 11),
         np.zeros((2, 0)), np.arange(6.0).reshape(2, 3).T, np.arange(9.0)[::-2], np.arange(4, dtype=">f4"),
         [1e200, 1e-200], np.array(["a"]), rng.normal(size=70), rng.normal(size=70).astype("f")]
    x += [cases.some(c, 1, 0, 2, 3) for c in cases.ALL_TYPES] + [cases.some(c, 3)[0] for c in cases.ALL_TYPES]
    x += [np.int8(100), np.uint8(20), np.int8([100, 20]), np.uint8([1, 20]), np.float32(1e30), np.float64(1e200)]
    for v in x:
        # Python's lists have no arithmetic.
        call("weight", m["weight"], np.array(v) if isinstance(v, list) else v)
    g.save()

    # Numbers that become objects
    g = Golden("polynomial", topic + "_objects", duplicates="skip")
    for v in [-(10**10), 10**400, objects(1, 2.5, 0), objects(10**30, 1), objects()]:
        call("weight", m["weight"], v)
    for c in [objects(1, 2, 3), objects(10**30, 7, 5, 1), objects(1.5, 2, 0.25, 3), objects(1j, 2.0, 1), objects(0, 0),
              objects(1, 2), objects(F(1, 2), F(1, 3)), objects(F(1, 2), F(1, 3), F(2), F(3, 7))]:
        call("2poly", to_poly, c)
        call("poly2", from_poly, c)
    g.save()

    # The points and weights come from eigenvalues, which LAPACK rounds in its own way.
    g = Golden("polynomial", topic.replace("own", "gauss"), duplicates="skip")
    for deg in [*range(1, 21), 25, 32, 50, 64, 100, 150]:
        g.case("gauss", m["gauss"], deg)
    for deg in [np.int8(3), np.uint64(4), True, np.array([2]), 0, -1, -(10**30), 10**30, 2**62, 2.0, 2.5, np.float32(2),
                nan, 1j, np.bool(True), np.array(2.0)]:
        g.case("gauss", m["gauss"], deg)
    g.save()


def record_conversions(topic, seed):
    """Every class converted to every other, but for Chebyshev series: they are not in this package."""
    g = Golden("polynomial", topic, duplicates="skip")
    rng = np.random.default_rng(seed)
    classes = [name for name in cases.CLASS.values() if name != "Chebyshev"]

    def convert(p, **kwargs):
        kwargs["kind"] = getattr(np.polynomial, kwargs["kind"])
        return cases.plain(cases.series(p).convert(**kwargs))

    def cast(p, kind=None, **kwargs):
        return cases.plain(getattr(np.polynomial, kind).cast(cases.series(p), **kwargs))

    for one, two in itertools.product(classes, repeat=2):
        a, b = getattr(np.polynomial, one), getattr(np.polynomial, two)
        coefs = [rng.random(3), rng.normal(size=6), [1, 2, 3], [2.0], [1.0, 2.0], np.float32([1, 0.1, 2]),
                 [1j, 2.0, 1 - 1j, 0.5]]
        for coef in coefs:
            d1, w1 = a.domain + rng.random(2) * 0.25, a.window + rng.random(2) * 0.25
            d2, w2 = b.domain + rng.random(2) * 0.25, b.window + rng.random(2) * 0.25
            for d, w in [(a.domain, a.window), (d1, w1)]:
                p = (one, np.asarray(coef), np.array(d), np.array(w), "x")
                for f in [convert, cast]:
                    g.case(f.__name__, f, p, kind=two)
                g.case("convert", convert, p, kind=two, domain=d2, window=w2)
    g.save()


for seed, module in enumerate(MODULES, 20260201):
    name = module.__name__.rpartition(".")[2]
    cases.record_functions(f"{name}_functions", module)
    cases.record_random(f"{name}_random", module, seed, count=30)
    cases.record_fits(f"{name}_fits", module)
    cases.record_series(f"{name}_series", module, others=["Polynomial"])
    cases.record_series_fits(f"{name}_series_fits", module)
    cases.record_objects(f"{name}_objects", module, others=["Polynomial"])
    record_own(f"{name}_own", module, seed)
record_conversions("orthogonal_conversions", 20260205)
