"""Golden cases for np.poly, roots, polyfit, polyval, ... and np.poly1d."""

import warnings

from golden import *  # must come before numpy
import numpy as np
from legacy_cases import NUMBERS, OTHERS, SWAPPED, Cases, values

nan, inf = np.nan, np.inf
poly1d = np.poly1d
g = Cases("lib", "poly", duplicates="skip")
rng = g.rng


def parts(p):
    """Results of methods without the class."""
    if isinstance(p, poly1d):
        return p.coeffs
    if isinstance(p, tuple):
        return tuple(map(parts, p))
    return p


METHODS = {
    "add": lambda p, q: p + q,
    "sub": lambda p, q: p - q,
    "rsub": lambda p, q: poly1d.__rsub__(p, q),
    "mul": lambda p, q: p * q,
    "rmul": lambda p, q: poly1d.__rmul__(p, q),
    "div": lambda p, q: p / q,
    "rdiv": lambda p, q: poly1d.__rtruediv__(p, q),
    "divmod": lambda p, q: p / poly1d(q),
    "rdivmod": lambda p, q: poly1d(q) / p,
    "neg": lambda p: -p,
    "pow": lambda p, n: p**n,
    "call": lambda p, x: p(x),
    "compose": lambda p, x: p(poly1d(x)),
    "integ": lambda p, **kw: p.integ(**kw),
    "deriv": lambda p, **kw: p.deriv(**kw),
    "roots": lambda p: p.r,
    "get": lambda p, i: p[i],
    "str": lambda p: str(p),
    "repr": lambda p: repr(p),
    "order": lambda p: (p.order, p.o, len(p)),
    "list": lambda p: list(p),
}


def method(name, c, *args, **kwargs):
    fn = METHODS[name]
    return g.call(f"poly1d.{name}", lambda c, *a, **kw: parts(fn(poly1d(c), *a, **kw)), c, *args, **kwargs)


def make(c, r=False, variable=None):
    p = poly1d(c, r, variable)
    return p.coeffs, p.variable, str(p), repr(p)


def is_noise(name, *args, **kwargs):
    """Is there nothing but rounding errors in the residuals or the covariance?"""
    if name != "polyfit" or not (kwargs.get("full") or kwargs.get("cov")):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            other = np.polyfit(*args, **kwargs)[1]
        except Exception:
            return False
    largest = np.max(np.abs(other), initial=0)
    return 0 < largest < 1e-20 or largest > 1e8


def func(name, *args, **kwargs):
    if is_noise(name, *args, **kwargs):
        return None
    return g.call(name, getattr(np, name), *args, **kwargs)


ALL = NUMBERS + SWAPPED + OTHERS


def is_exact(dtype, u, v):
    """Can a complex `u` be divided by `v` without rounding, which depends on the CPU?"""
    first = np.atleast_1d(v)[0]
    if dtype.kind != "c" and np.asarray(v).dtype.kind != "c":
        return True
    return dtype.kind in "fcbiu" and abs(first) in (1, 2, 4) and (first.real == 0 or first.imag == 0)


# --- every dtype --------------------------------------------------------------------------

for dtype in ALL:
    a, b = values(dtype, 4), values(dtype, 2, 9)
    if dtype.kind == "c":
        b[0] = 4j
    for x in layouts(a):
        func("polyint", x)
        func("polyder", x)
        g.call("poly1d", make, x)
    func("polyint", a, 3, [1, 2, 3])
    func("polyint", a, m=2, k=b[:1].copy())
    func("polyint", a, 0)
    func("polyder", a, 2)
    func("polyder", a, m=0)
    func("polyder", a, 9)
    for other in (b, a, 2, 2.5, 1j, [1, 2.5], values("f4", 3), values("i1", 6), True):
        for name in ("polyadd", "polysub", "polymul"):
            func(name, a, other)
            func(name, other, a)
        for name in ("add", "sub", "rsub", "mul", "rmul"):
            method(name, a, other)
        if is_exact(dtype, a, other):
            func("polydiv", a, other)
            method("divmod", a, other)
        if is_exact(dtype, other, a):
            func("polydiv", other, a)
            method("rdivmod", a, other)
        if np.isscalar(other):
            method("div", a, other)
            method("rdiv", a, other)
    for scalar in (a[1], np.float32(1.5), np.int8(3), np.complex64(1 - 2j), np.bool(True)):
        for name in ("mul", "rmul", "div", "rdiv"):
            method(name, a, scalar)
    for x in (3, 1.5, 1j, b, values(dtype, (2, 2), 5), values("f4", 2), np.int8(3), [1, 2], np.array(2.0), b[0]):
        # NumPy scalars keep the first one of two integer types with the same size.
        if dtype.char not in "qQ" or np.ndim(x) or x == 1.5:
            func("polyval", a, x)
            method("call", a, x)
    method("compose", a, b)
    method("neg", a)
    for n in (0, 1, 2, 3):
        method("pow", a, n)
    for i in (0, 1, 3, 4, 100, -1):
        method("get", a, i)
    for name in ("str", "repr", "order", "list"):
        method(name, a)
    method("integ", a)
    method("integ", a, m=2, k=[1, 2])
    method("integ", a, m=0)
    method("deriv", a)
    method("deriv", a, m=2)
    method("deriv", a, m=4)
    zeros = np.concatenate([np.zeros(2, dtype), a[:2]]) if dtype.kind != "V" else a
    g.call("poly1d", make, zeros)
    g.call("poly1d", make, np.zeros(3, dtype))
    g.call("poly1d", make, np.zeros(0, dtype))
    func("polymul", zeros, b)

# --- constructor and text -----------------------------------------------------------------

LISTS = [
    [], [0], [0, 0], 5, 2.5, 1j, [1], [0, 1], [1, 0], [0, 0, 1], [1, 2, 3], [1.0, 2, 3], [-1, -2, -3],
    [1 + 2j, 0, 3, -4j], [1j, 0], [0, 1j], [1 + 1j], [-1 - 1j, 1 - 1j, -2], [1.5e10, 2.25, -1e-7, 3],
    [1, 0, 0, 0, 2.5], [0.1, 0.2, 0.30000000000000004], [123456, 0.00012345, 1e100, -1e-100],
    [nan, 1], [1, nan, inf, -inf], [1, complex(0, nan), complex(inf, -inf), complex(nan, 0)], [-0.0, 1], [1, -0.0],
    [1.0000, 10000.0, 100000.0], [True, False, True], (1, 2), np.float32(2), np.array(3), np.array([[1, 2]]),
    [[1, 2], [3]], [[1], [2]], ["a", "b"], ["1", "2"], [None, 1], list(range(1, 31)), [1.5] * 25,
    [-12.75] * 40, [1 + 2.5j] * 20, [1e-5 * (i - 7) for i in range(20)], [0.5, 1, -1], [2**70, 1], b"ab", "abc",
    [1, 1, 1], [np.float32(0.1), 1], [1e4, 9999.5, 99999, 0.99995],
]
for c in LISTS:
    g.call("poly1d", make, c)
    g.call("poly1d", make, c, False, "z")
    g.call("poly1d", make, c, r=True)
    g.call("poly1d", make, c, True, variable="lambda")
    for name in ("str", "repr", "neg", "order", "list", "integ", "deriv"):
        method(name, c)
for variable in ("", "x", "x**2", "**", "a**b", "y ", "é", "\N{MATHEMATICAL ITALIC SMALL X}", "long name", "x\n"):
    for c in ([1, 2, 3], [1], [1, 0], list(range(20))):
        g.call("poly1d", make, c, variable=variable)
for dtype in ("e", "f", "d", "F", "D"):
    for base in (0.1, 1 / 3, 1e-3, 12345.678, 999.95, 0.99999):
        with np.errstate(over="ignore"):
            c = np.array([base, -base, base * 7], dtype)
        g.call("poly1d", make, c)
for _ in range(120):
    n = int(rng.integers(1, 40))
    c = rng.standard_normal(n) * 10.0 ** rng.integers(-8, 8, n) * (rng.random(n) < 0.8)
    kind = rng.integers(0, 4)
    if kind == 1:
        c = np.round(c)
    elif kind == 2:
        c = c + 1j * np.round(rng.standard_normal(n), 1) * (rng.random(n) < 0.5)
    elif kind == 3:
        c = rng.integers(-3, 4, n)
    g.call("poly1d", make, c.tolist())


def with_options(c, **options):
    with np.printoptions(**options):
        return str(poly1d(c)), repr(poly1d(c))


for options in ({"precision": 3}, {"threshold": 5, "edgeitems": 2}, {"linewidth": 30}, {"legacy": "1.13"}):
    g.call("poly1d.options", with_options, [1 / 3, 2.5, 1e-7, 4, 5, 6, 7, 8], **options)


# --- attributes, elements -----------------------------------------------------------------


def setitem(c, key, val):
    p = poly1d(c)
    p[key] = val
    return p.coeffs


def shared(c):
    """Copies share the coefficients."""
    p = poly1d(c)
    q = poly1d(p, variable="y")
    q[0] = 77
    return p.coeffs, p.variable, q.coeffs, q.variable


for c in (values("f8", 4), values("i4", 3), np.array([0, 0, 1, 2, 3]), values("c8", 3)[::-1], np.array([5])):
    g.call("poly1d.shared", shared, c, mutates=0)
    for key in (0, 1, 2, 3, 4, 9, -1):
        for val in (5, 2.5, np.float32(1.5), 1j, np.array([7]), np.array(3), [1, 2], "7", None, 10**30):
            g.call("poly1d.set", setitem, c, key, val, mutates=0)
    for i in range(-3, 6):
        method("get", c, i)
g.call("poly1d.set", setitem, [1, 2, 3], 1, 2.5)
g.call("poly1d.set", setitem, [1, 2, 3], 5, 2)

for n in (0, 1, 5, -1, 2.0, 2.5, -2.0, 1j, nan, inf, -inf, True, np.int8(2), np.uint64(3), np.float64(2), np.float32(2.5),
          np.int16(-2), np.float64(nan), np.float64(inf), [2], np.array([2]), np.float64(-1)):
    method("pow", [1.0, 2], n)
for c in ([1, 1], [2.5, 1], [1j, 1], np.array([1, 2], "f4"), np.array([1, 2], "i1"), [0], [7]):
    for n in range(7):
        method("pow", c, n)

EQUAL = [[1, 2], [1.0, 2], [0, 1, 2], [1, 2, 3], [nan, 1], [1 + 0j, 2], [0], np.array([1, 2], "i1")]
for c in EQUAL:
    for d in EQUAL:
        g.call("poly1d.eq", lambda c, d: (poly1d(c) == poly1d(d), poly1d(c) != poly1d(d)), c, d)

# --- functions of coefficients ------------------------------------------------------------

COMPLEX = [1, 2j]
SEQUENCES = [
    [], [0], [0, 0], 3, 2.5, [1, 2, 3], [1.0, 0, 0, 2], [0, 0, 1, 2], COMPLEX, [[1, 2], [3, 4]], [[1, 2]], [[1], [2]],
    [True, False], (1, 2, 3, 4, 5), [nan, 1, inf], [1e200, 1e200], [1, 2, 0, 0], np.zeros((2, 0)), np.zeros((0, 2)),
]
for a in SEQUENCES:
    for m in (0, 1, 2, 5, -1):
        func("polyint", a, m)
        func("polyder", a, m)
    for k in (None, 0, 1, 2.5, 1j, [], [1], [1, 2], [1, 2, 3], [[1, 2]], [[1], [2]], [[1, 2], [3, 4]], "a", np.float32(2), True):
        for m in (0, 1, 2, 3):
            func("polyint", a, m, k)
            if a is SEQUENCES[1] or a is SEQUENCES[5]:
                method("integ", a, m=m, k=k)
    for b in SEQUENCES:
        for name in ("polyadd", "polysub", "polymul", "polydiv", "polyval"):
            # The warnings of a complex division by zero depend on the CPU.
            if not (name == "polydiv" and a is COMPLEX and str(b) in ("[0]", "[0, 0]")):
                func(name, a, b)
func("polyder", [1, 2, 3], 300)
func("polyval", [3, 0, 1], 5)
for x in ([], np.zeros((0, 3)), np.arange(6.0).reshape(2, 3).T, "a", [[1], [2]], [1e300, -1e300], np.int8(100), nan):
    func("polyval", [100, 2, 1], x)
    func("polyval", [1.5, 0, 1e10], x)
    func("polyval", np.array([100, 2], "i1"), x)
for x in layouts(values("f8", (3, 4))):
    func("polyval", [1.5, 2, 3], x)
for p, x in (([1, 2, 3], [1, 1]), ([], [1, 2]), ([5], [1, 2]), ([1, 2j], [1.5, 0, 0]), ([1, 0, 0], [0]), ([1, 1], [0, 0, 7])):
    if p:
        method("compose", p, x)
    g.call("polyval.compose", lambda p, x: parts(np.polyval(p, poly1d(x))), p, x)
for q in range(6):  # test_polydiv_type and TestPolynomial.test_polydiv
    n = int(rng.integers(1, 6))
    for dtype in ("d", "f", "D", "F", "l", "e", "b"):
        u = values(dtype, 6, q)
        v = values(dtype, n, q + 3)
        if v.dtype.kind == "c":
            v[0] = -2j  # so that nothing is rounded
        func("polydiv", u, v)
        method("divmod", u, v)
for u, v in (([1.5, 60.0, 80.0], [3.0, 2.0]), ([2, 0, 0], [2, 1]), ([1, 1], [1, 1, 1]), ([1, 2, 1], [1, 1]),
             ([1, 1j], [1j]), ([1e-20, 1], [1]), ([1, 1e-16], [1, 0]), ([1, 2, 3], [0, 1]), ([1, 2, 3], [0, 0, 1])):
    func("polydiv", u, v)
    method("divmod", u, v)

# Products of any numbers, which BLAS computes with other roundings on other CPUs.
for i in range(60):
    m, n = rng.integers(1, 9, 2)
    a, b = rng.standard_normal(m) * 4, rng.standard_normal(n)
    if i % 3 == 1:
        a, b = a.astype("f4"), b.astype("f4")
    elif i % 3 == 2:
        a, b = a + 1j * rng.standard_normal(m), b - 1j * rng.standard_normal(n)
    g.call("polymul~", np.polymul, a, b)
    g.call("poly1d.mul~", lambda p, q: parts(poly1d(p) * q), a, b)
    g.call("poly1d.pow~", lambda p, n: parts(poly1d(p) ** n), a, 3)
    g.call("poly1d.compose~", lambda p, q: parts(poly1d(p)(poly1d(q))), a[:4], b[:4])
    g.call("polyval~", np.polyval, a, b)

# --- roots --------------------------------------------------------------------------------

for r in ([1, 2, 3], [1.5, -2, 0, 0], [1j, -1j], [1 + 1j, 1 - 1j, 2], [1 + 1j, 2], [nan], [inf, 1], [0], [0.0, 0.0],
          [1j], [complex(nan, 0)], [], 5, np.array(5), 2.5, [[1, 2]], [[3]], [[1, 2], [3, 4]], [[0, 1], [-1, 0]], np.zeros((0, 0)),
          np.zeros((2, 2, 2)), [[1, 2], [2, 1j]], np.float32([[1, 2], [3, 5]]), ["1", "2"], ["a"], [None], "a",
          np.array([[2, 1], [1, 2]], ">f4"), [1e200] * 3, [[nan, 1], [1, 1]], [[1, 2, 3], [3, 1, 2], [2, 3, 1]], [-0.0, 1]):
    func("poly", r)
for dtype in ALL:
    func("poly", values(dtype, 3))
    func("poly", values(dtype, (2, 2)))
    for x in layouts(values(dtype, 4)):
        func("roots", x)
for p in ([], [0], [0, 0], [1], [5, 0, 0], [0, 1, 0], [1, 2], [1, 2, 1], [1, 0, 1], [1, -6, 11, -6], [0, 0, 1, 2, 0, 0],
          [1j, 2], [1, 0, 0, 1], [1, nan], [1, inf, 2], [nan], 5, np.array(5), 2.5, [[1, 2]], [[[1]]], "a", ["1", "3"], [None, 1],
          [1e-300, 1, 1], [1e300, 1, 1e300], [1, 0, 0, 0, 0], [1, -2j, -1], [1.0, 1e-30], [4.0, 4, 1], (1, 5)):
    func("roots", p)
    if p is not None and np.ndim(p) < 2:
        method("roots", p)
for i in range(60):
    n = int(rng.integers(2, 12))
    dtype = ("d", "f", "D", "F", "l")[i % 5]
    x = rng.standard_normal(n) * 4
    if dtype in "DF":
        x = x + 1j * rng.standard_normal(n)
    func("roots", x.astype(dtype))
    if i < 30:
        func("poly", np.round(x, 2).astype(dtype))

# --- polyfit ------------------------------------------------------------------------------

X = np.linspace(-2, 3, 9)
Y = np.array([3.5, -1, 0.25, 4, 2, -7, 1, 1.125, 3])
W = np.array([1, 2, 0.5, 1, 1, 3, 1, 0.25, 1])
Y2 = np.stack([Y, Y[::-1] * 2, X**2], axis=1)
OPTIONS = [
    {}, {"full": True}, {"cov": True}, {"cov": "unscaled"}, {"cov": "other"}, {"cov": ""}, {"full": True, "cov": True},
    {"rcond": 1e-3}, {"rcond": 0.4}, {"rcond": 0.4, "full": True}, {"rcond": 2, "full": True}, {"rcond": np.float32(0.25), "full": True},
    {"rcond": -1, "full": True}, {"cov": 1}, {"cov": 0},
]
for y in (Y, Y2, Y2[:, :1], Y + 1j * Y[::-1]):
    for w in (None, W, W.astype("f4"), np.ones(9, int)):
        for kw in OPTIONS:
            for deg in (0, 1, 2, 5):
                func("polyfit", X, y, deg, w=w, **kw)
for dtype in ALL:
    x, y = values(dtype, 5), values(dtype, 5, 11)[[2, 0, 4, 1, 3]]
    func("polyfit", x, y, 1)
    func("polyfit", x, y, 2, full=True)
    func("polyfit", x, y, 1, cov=True)
    func("polyfit", X[:5], y, 1, w=x)
for x, y, deg in (
    ([1, 2, 3], [1, 2, 3], -1), ([1, 2, 3], [1, 2, 3], -5), ([1, 2, 3], [1, 2, 3], 5), ([[1]], [1], 1), ([], [], 1), ([1], 5, 1), (5, [1], 1),
    ([1], [[[5]]], 1), ([1, 2], [1], 1), ([1, 2], [1, 2], 1), ([1, 1, 1], [1, 2, 4], 1), ([1, 2, 3], [[], [], []], 1),
    ([1, 2, nan], [1, 2, 4], 1), ([1, 2, 3], [1, nan, 4], 1), (["a"], [1], 0), ([1], ["a"], 0), ([1, 2, 3], [1, 2, 4], 0),
    ([0.0], [1.0], 0), ([1, 2, 3j], [1j, 2, 4], 1), ([None], [1], 0),
):
    for kw in ({}, {"full": True}, {"cov": True}, {"cov": "unscaled"}):
        func("polyfit", x, y, deg, **kw)
for w in ([[1]], [1], [1, 1, 1], [1j, 1, 1], [0, 1, 1], ["a", "b", "c"], 5, [nan, 1, 1]):
    for y in ([1, 2, 4], [[1, 2], [2, 3], [4, 4]]):
        func("polyfit", [1, 2, 3], y, 1, w=w)
        func("polyfit", [1, 2, 3], y, 1, w=w, full=True)
for x in layouts(X[:6].copy()):
    func("polyfit", x, Y[:6].copy(), 2)
# TestPolynomial.test_polyfit
c = np.array([3.0, 2.0, 1.0])
x = np.linspace(0, 2, 7)
y = np.polyval(c, x)
err = [1, -1, 1, -1, 1, -1, 1]
weights = np.arange(8, 1, -1) ** 2 / 7.0
for cov in (True, "unscaled"):
    func("polyfit", x, y + err, 2, cov=cov)
    func("polyfit", x, y + err, 2, w=weights, cov=cov)
    func("polyfit", x, np.stack([y + err, y - err], 1), 2, w=weights, cov=cov)
func("polyfit", [0, 1, 2, 3], [0, 0, 0, 0], 1, cov=True)

# --- the rest of NumPy's own tests ---------------------------------------------------------

g.call("poly1d", make, [1.89999 + 2j, -3j, -5.12345678, 2 + 1j])
func("poly", [3, -np.sqrt(2), np.sqrt(2)])
func("poly", [[1, 2, 3], [4, 5, 6], [7, 8, 0]])
for r in ([1.082j, 2.613j, -2.613j, -1.082j], [1j, -1j, 1 + 2j, 1 - 2j, 1.0 + 3.5j, 1 - 3.5j],
          [1j, -1j, 1 + 2j, 1 - 2j, 1 + 3j, 1 - 3.0j], [1j, -1j, 2j, -2j], [1, -1], [1j, -1.0000001j]):
    func("poly", r)
a = rng.standard_normal(12) + 1j * rng.standard_normal(12)
func("poly", np.concatenate((a, np.conjugate(a))))
v = np.arange(1, 21)
func("poly", v)
func("poly", np.diag(v))
for i in np.logspace(10, 25, num=12):
    for t in (1, 1.01):
        func("roots", np.polynomial.polynomial.polyfromroots([-1, t, i])[::-1])
for dtype in (int, "f4", "f8"):
    func("roots", np.asarray([1, 0, -1], dtype))
func("polyfit", [1], [1], 0, cov=True)
func("polyfit", x, np.stack([y, y], 1), 2)
z = rng.standard_normal((4, 100))
func("polyfit", np.zeros(4), z, 0, cov=True)
for w in (np.ones(4), np.full(4, 2.0)):
    for cov in (True, "unscaled"):
        func("polyfit", np.zeros(4), z, 0, w=w, cov=cov)
method("integ", [3, 2, 1], m=3, k=[9, 7, 6])
method("integ", [3j, 2j, 1j])
method("deriv", [3j, 2j, 1j])

g.save()
