"""Golden cases for `numpy.polynomial.polyutils`, and for polynomials of dates and time spans."""

import contextlib
import itertools

import polynomial_cases as cases
from golden import *  # must come before numpy
import numpy as np
from numpy.polynomial import Polynomial, polynomial
from numpy.polynomial import polyutils as pu

nan, inf = np.nan, np.inf


def record(g, name, *args, **kwargs):
    # A longdouble is a float64 in the port, so not every result can be stored.
    with contextlib.suppress(Unencodable):
        g.case(name, getattr(pu, name), *args, **kwargs)


def strings(*values):
    return np.array(values)


g = Golden("polynomial", "polynomial_utils", duplicates="skip")
rng = np.random.default_rng(5)

# --- as_series ----------------------------------------------------------------

vectors = [[1, 2, 0], [0.0, 0.0], [1j, 0], [5], 3, 2.5, [], [[1, 2]], np.zeros((2, 0)), strings("a"), [nan, 0],
           [0, nan], [inf, 0, 0], np.arange(6.0)[::-2], np.array([1, 0], ">f4"), [-0.0, -0.0], [2**70 // 2**8]]
vectors += [np.array([1, 2, 0]).astype(c) for c in cases.ALL_TYPES]
for v in vectors:
    for kwargs in [{}, {"trim": False}, {"trim": True}]:
        record(g, "as_series", [v], **kwargs)
for a, b in itertools.product(cases.ALL_TYPES, repeat=2):
    record(g, "as_series", [np.array([1, 0, 0]).astype(a), np.array([0, 1, 0]).astype(b)])
record(g, "as_series", [])
record(g, "as_series", [[1, 2], [], [[1]]])
record(g, "as_series", [[1, 2], [[1]], []])
record(g, "as_series", [[1], strings("a")])
record(g, "as_series", [[1], [2, 0], [0.5, 0, 0], np.float32([1])], trim=False)
record(g, "as_series", np.arange(6).reshape(3, 2))
record(g, "as_series", np.eye(3))

# --- trimseq, trimcoef --------------------------------------------------------

for n in range(5):
    record(g, "trimseq", [1] + [0] * n)
    record(g, "trimseq", np.array([1] + [0] * n))
for v in [[], np.array([], "i4"), [0], [0, 0], [0.0, -0.0], [1, 0j], [nan, nan], [1, 0, 2, 0], [2.5, 0, 0.0],
          np.arange(5)[::-1], np.array([1.0, 0, 0], ">f8"), np.array([True, False]), strings("a", ""),
          np.zeros((0, 2)), np.float32([1, 0]), np.array([1, 0, 0], "e"), np.array(5)]:
    record(g, "trimseq", v)

for tol in [None, 0, 1, 2, 0.5, -1, -0.0, 1e-3, nan, inf, -nan, np.float32(1), 1j, True, np.array(1), np.int8(-1),
            np.complex128(complex(-1, nan)), np.complex64(-1j)]:
    kwargs = {} if tol is None else {"tol": tol}
    for v in [[2, -1, 1, 0], [1, 1e-4, 0], [0.0, 0], [1j, 1, 0.5], np.float32([1, 0.5]), [nan, 0], [], [[1]], 3]:
        record(g, "trimcoef", v, **kwargs)
record(g, "trimcoef", [1, 2, 0.5], 1)
for c in cases.ALL_TYPES:
    record(g, "trimcoef", np.array([1, 2, 0]).astype(c))
    record(g, "trimcoef", np.array([1, 0, 0]).astype(c), 1)
record(g, "trimcoef", strings("a", "b"))

# --- domains ------------------------------------------------------------------

for v in [[1, 10, 3, -1], [1 + 1j, 1 - 1j, 0, 2], [5], 5, [], [[1, 2]], [nan, 1], [1, nan, 1j], [inf, -inf],
          np.arange(5)[::-1], np.float32([1, 3]), np.complex64([1, 1j]), [0.0, -0.0], strings("b", "a"), [True],
          np.array([2, 1], ">i4")]:
    record(g, "getdomain", v)
for c in cases.ALL_TYPES:
    record(g, "getdomain", np.array([3, 1, 2]).astype(c))

intervals = [[0, 4], [1, 3], [-1, 1], (0.0, 2.5), [0 - 1j, 2 + 1j], [-2, 2], np.array([0, 4]), np.array([-1.0, 1.0]),
             np.float32([0.1, 0.7]), np.array([1, 3], "i1"), np.array([0, 3], "u4"), [1, 1], np.array([2.0, 2.0]),
             [1], [], np.array([1.0]), [1, 2, 3], np.array(3), np.array([1j, 2]), [2**62, 2**63], [nan, 1.0],
             np.array([100, -100], "i1"), np.array([[1, 2], [3, 5]]), [np.float32(1), 2], [np.int8(100), 27],
             np.array([True, False]), [0, 1e308], [-1e308, 1e308], np.array([0.0, inf]), strings("a", "b")]
for a, b in itertools.product(intervals, repeat=2):
    if cases.is_text(a) or cases.is_text(b):
        # Python has its own errors for operators of two texts.
        continue
    record(g, "mapparms", a, b)
points = [0, 2, 0.5, 1j, np.float32(0.3), np.int8(3), [0, 4], (1.0, 2.0), np.array([[0, 4], [0, 4]]),
          np.float32([0.1, 0.2]), np.array([1, 2], "i1"), [], np.array([1j, 2]), np.array(2.0), nan, [inf, 1],
          np.array([True, False])]
pairs = [([0, 4], [1, 3]), ([-1j, 2 + 1j], [-2, 2]), (np.array([0, 4]), [1, 3]), ([0.5, 3], np.float32([0, 1])),
         (np.float32([0, 3]), np.float32([0.5, 1])), ([1, 1], [0, 1]), (np.array([1, 1]), [0, 1]), ([0], [1, 2]),
         (np.array([0, 3], "i1"), np.array([0, 1], "i1")), ([0, 1], [0, 1])]
for x, (a, b) in itertools.product(points, pairs):
    record(g, "mapdomain", x, a, b)
for _ in range(60):
    a, b = rng.normal(size=(2, 2)) * 10.0 ** rng.integers(-3, 4)
    char = rng.choice(list("fd"))
    record(g, "mapparms", a.astype(char), b)
    record(g, "mapdomain", rng.normal(size=3).astype(rng.choice(list("fdD"))), a, b.astype(char))
    record(g, "mapdomain", rng.normal(size=3), a.tolist(), b.tolist())
g.save()

# --- the text of numbers ------------------------------------------------------

g = Golden("polynomial", "polynomial_format_float", duplicates="skip")


def text(x, parens=False, **options):
    with np.printoptions(**options):
        return pu.format_float(x, parens)


values = [0.0, -0.0, 1.0, 0.5, -0.1, 1 / 3, 1e8, 99999999.0, 99999999.99999, 1e10, 1e-3, 1e-4, 9.99e-5, 1.5e-5, -1e-5,
          1e300, 5e-324, 123456.789, nan, inf, -inf, 2.0**70, 1e-7, 0.001234567891, 1e22]
numbers = values + [f(v) for f in [np.float16, np.float32, np.float64] for v in values if abs(v) < 6e4 or v != v]
numbers += [np.float32(1e8), np.float32(1.5e10), np.float32(0.1), np.float16(6.5e4), np.float16(inf)]
numbers += [1, -7, 10**30, 1j, 1.5 - 2j, complex(nan, inf), np.int8(5), np.uint64(2**63), np.complex64(0.1 + 1j),
            np.complex128(1 / 3), np.longdouble(0.5), np.array([1.5, 2]), np.array([1, 2]),
            strings("ab", "c"), np.bool(True), np.str_("abc"), np.arange(2000.0)]
for x in numbers:
    for parens in [False, True]:
        g.case("format_float", text, x, parens)
    for options in [{"precision": 3}, {"precision": 0}, {"precision": 1}, {"precision": 20}, {"precision": 60},
                    {"floatmode": "fixed"}, {"floatmode": "fixed", "precision": 2, "sign": "+"}, {"sign": "+"},
                    {"nanstr": "none", "infstr": "endless"}, {"floatmode": "unique", "precision": 2},
                    {"floatmode": "maxprec_equal", "precision": 4}, {"sign": " "}, {"legacy": "1.13"}]:
        g.case("format_float", text, x, True, **options)
for _ in range(100):
    x = float(rng.normal() * 10.0 ** rng.integers(-12, 14))
    for y in [x, np.float32(x)]:
        g.case("format_float", text, y)
        g.case("format_float", text, y, True, precision=int(rng.integers(0, 12)), floatmode="fixed")
g.save()

# --- dates and time spans -----------------------------------------------------

g = Golden("polynomial", "polynomial_times", duplicates="skip")
dates = np.array(["2020-01-01", "2021-01-01"], "M8[D]")
spans = np.array([5, 65], "m8[s]")
times = [dates, spans, np.array([1, 2, 0], "m8"), np.array(["NaT", "2020"], "M8[Y]"), np.array([3, 1], "m8[h]")]
for t in times:
    for name in ["trimseq", "trimcoef", "getdomain"]:
        record(g, name, t)
    record(g, "as_series", [t])
    record(g, "as_series", [t, [1.0]])
    for other in [[0, 1], np.array([0.0, 1.0]), *times]:
        record(g, "mapparms", t, other)
        record(g, "mapparms", other, t)
    for x in [0.5, np.array([0.0, 2.0]), t, t[0]]:
        record(g, "mapdomain", x, t, [0, 1])
        record(g, "mapdomain", x, [0.0, 1.0], t)
        record(g, "mapdomain", x, t, t)
    for c in [[1.0, 2.0], [1, 2, 3], [[1, 2], [3, 4]], t]:
        with contextlib.suppress(Unencodable):
            g.case("val", polynomial.polyval, t, c)
            g.case("val", polynomial.polyval, 2.0, t)
    with contextlib.suppress(Unencodable):
        g.case("der", polynomial.polyder, t)
        g.case("int", polynomial.polyint, t)
        g.case("valfromroots", polynomial.polyvalfromroots, t, t)
        g.case("valfromroots", polynomial.polyvalfromroots, 1.0, t)
        g.case("vander", polynomial.polyvander, t, 2)
        g.case("cls.identity", cases.classmethod_of(Polynomial, "identity"), domain=t)
        g.case("cls.identity", cases.classmethod_of(Polynomial, "identity"), window=t)
        g.case("new", cases.classmethod_of(Polynomial, None), [1, 2], domain=t)
g.save()

# --- objects ------------------------------------------------------------------

g = Golden("polynomial", "polynomial_utils_objects", duplicates="skip")
objects = [np.array(v, "O") for v in [[1, 2, 0], [0, 0], [2**80, 0.5], [1j, 0], [None, 0], [3, 1, 2], [[1, 2]], []]]
for a in objects:
    record(g, "as_series", [a])
    for b in [[1.0, 0], [1, 2], [1j], strings("a", "b"), np.array([True]), *objects]:
        record(g, "as_series", [a, b])
        record(g, "as_series", [b, a], trim=False)
    for name in ["trimseq", "trimcoef", "getdomain"]:
        record(g, name, a)
    record(g, "trimcoef", a, 2)
    for b in [[0, 1], [0.0, 1.0], np.array([0, 1]), *objects]:
        record(g, "mapparms", a, b)
        record(g, "mapparms", b, a)
        record(g, "mapdomain", [1, 2.5], a, b)
    record(g, "mapdomain", a, [0, 2], [1, 7])
g.save()
