"""Golden cases that every basis of `numpy.polynomial` needs, for its generator to record.

A generator calls these with a module like `np.polynomial.chebyshev`:

* `record_functions(topic, module)`: all functions with exact results: arithmetic, values,
  derivatives, integrals and Vandermonde matrices, with all types, options and errors.
* `record_random(topic, module, seed)`: the same functions with random arguments.
* `record_fits(topic, module)`: fits, companion matrices and roots, which use LAPACK. The argument
  `atol_` bounds the difference that rounding errors can make, see `fit_bounds` and `root_bound`.
* `record_series(topic, module)`: the class, with its methods and operators.
* `record_objects(topic, module)`: Python objects as coefficients.

The names of the operations are those of the functions without the prefix, so `add` stands for
`polyadd` or `chebadd`. A series is the tuple of its class name, coefficients, domain, window and
symbol. `crates/polynomial/tests/polynomial/common.rs` replays all of them for any basis.
"""

import contextlib
import fractions
import itertools
import operator
import warnings

from golden import *  # must come before numpy
import numpy as np
from numpy.polynomial import polyutils as pu
from numpy.polynomial._polybase import ABCPolyBase

inf, nan = np.inf, np.nan
REAL = "efdg"
ALL_TYPES = "?bBhHiIlLqQefdgFDG"
PREFIX = {
    "polynomial": "poly",
    "chebyshev": "cheb",
    "legendre": "leg",
    "laguerre": "lag",
    "hermite": "herm",
    "hermite_e": "herme",
}
CLASS = {
    "poly": "Polynomial",
    "cheb": "Chebyshev",
    "leg": "Legendre",
    "lag": "Laguerre",
    "herm": "Hermite",
    "herme": "HermiteE",
}


class Module:
    def __init__(self, module):
        self.module = module
        self.name = module.__name__.rpartition(".")[2]
        self.prefix = PREFIX[self.name]
        self.cls = getattr(module, CLASS[self.prefix])

    def __getitem__(self, name):
        return getattr(self.module, self.prefix + name)


def recorder(g, module):
    """`call(name, *args, **kwargs)` records a call of the function without its prefix."""
    m = Module(module)

    def call(name, *args, **kwargs):
        # Python repeats texts if they are multiplied by an integer, which is no result to port.
        if name in ("val", "der", "int") and any(is_text(a) for a in args[:2]):
            return
        if not same_in_double(m[name], args, kwargs):
            return
        # A longdouble is a float64 in the port, so not every result can be stored.
        with contextlib.suppress(Unencodable):
            g.case(name, m[name], *args, **kwargs)

    return call


def same_in_double(f, args, kwargs):
    """Whether a result for longdoubles does not depend on their precision, which the port does not have."""

    def narrow(a):
        is_long = isinstance(a, np.ndarray) and a.dtype.char in "gG"
        return a.astype({"g": "d", "G": "D"}[a.dtype.char]) if is_long else a

    narrowed = [narrow(a) for a in args]
    if all(a is b for a, b in zip(args, narrowed)):
        return True
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            long, double = f(*args, **kwargs), f(*narrowed, **kwargs)
        except Exception:
            return True
    if not isinstance(long, tuple):
        long, double = (long,), (double,)
    return all(np.array_equal(a, b, equal_nan=True) for a, b in zip(long, double))


def is_text(a):
    return getattr(np.asanyarray(a) if np.ndim(a) < 2 else a, "dtype", np.dtype(int)).kind in "SU"


def as_ported(f):
    """The port's longdouble has 64 bits, and the names that NumPy has for such platforms."""

    def call(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except TypeError as e:
            text = str(e).replace("float128", "float64").replace("complex256", "complex128")
            if text == str(e):
                raise
            raise TypeError(text) from None

    return call


def some(char, *values):
    return np.array(values).astype(char)


# --- functions ----------------------------------------------------------------


def record_functions(topic, module):
    g = Golden("polynomial", topic, duplicates="skip")
    call = recorder(g, module)
    arithmetic(call)
    values(call)
    several_variables(call)
    derivatives(call)
    integrals(call)
    vandermonde(call)
    g.save()


def arithmetic(call):
    for off, scl in [(3, 4), (3, 0), (1.5, 2), (1, 0.0), (2j, 1), (nan, nan), (np.float32(1), 2),
                     (np.float32(1), np.float32(2)), (np.int8(1), np.int8(3)), (0, -1)]:
        call("line", off, scl)

    # test_polyadd and its neighbours of NumPy's tests
    for i, j in itertools.product(range(5), repeat=2):
        a, b = [0] * i + [1], [0] * j + [1]
        for name in ["add", "sub", "mul"]:
            call(name, a, b)
        call("div", [0] * (i + 1) + [1], b)
        call("div", [1, 2, 3, 4, 5][: i + 1], [2, 0, -1, 3, 1][: j + 1])
    for i in range(5):
        call("mulx", [0] * i + [1])
        for power in range(5):
            call("pow", [1, 2, 3, 4][:i + 1], power)
    call("mulx", [0])
    call("mulx", [0, 0])
    call("mulx", [2.0, 0, 3])

    pairs = [("d", "f"), ("f", "f"), ("e", "e"), ("f", "e"), ("F", "f"), ("D", "f"), ("F", "D"),
             ("F", "d"), ("l", "f"), ("?", "d"), ("?", "?"), ("g", "f"), ("G", "e")]
    pairs += [(c, "d") for c in ALL_TYPES] + [(c, c) for c in ALL_TYPES]
    for c1, c2 in pairs:
        a, b = some(c1, 1, 2, 0, 3), some(c2, 1, 0, 2)
        for name in ["add", "sub", "mul", "div"]:
            call(name, a, b)
            call(name, b, a)
    for c in ALL_TYPES:
        a = some(c, 1, 0, 2)
        call("mulx", a)
        call("pow", a, 2)
        call("pow", a, 0)
        call("pow", a, 1)
        call("trim", a)

    series = {
        "scalar": 2, "float": 2.5, "complex": 1 + 2j, "zero": 0, "zeros": [0.0, 0.0, 0],
        "trailing": [1, 2, 0, 0], "nan": [1, nan], "nan_first": [nan, 1.0], "inf": [1.0, inf, 2],
        "negative_zero": [-0.0, 0.0], "empty": [], "matrix": [[1, 2], [3, 4]], "text": np.array(["a", "b"]),
        "bytes": np.array([b"a"]), "big": [2**63, 1], "huge": [1e308, 1e308],
        "tiny": [1e-320, 2e-320], "strided": np.arange(8.0)[::-2], "swapped": np.arange(3, dtype=">f4"),
        "numpy": np.float32(3), "row": np.ones((1, 3)), "column": np.ones((3, 1)),
        "times": np.array(["2020", "NaT"], "M8[Y]"), "nothing": np.zeros((0, 3)),
    }
    for a, b in itertools.product(series.values(), repeat=2):
        for name in ["add", "sub", "mul", "div"]:
            call(name, a, b)
    for a in series.values():
        call("mulx", a)
        call("trim", a)
        for power in [0, 1, 2, 3]:
            call("pow", a, power)

    c = [1, 2, 3]
    powers = [2.0, 2.5, -1, nan, inf, 1j, np.float32(3), np.int8(2), np.uint64(2), 16, 17, True, "2",
              np.array([2]), np.complex128(2), np.bool(True), -(10**30)]
    for power, limit in itertools.product(powers, [None, 4, 0, 16]):
        call("pow", c, power, maxpower=limit)
    for power in powers:
        call("pow", c, power)
    for power, limit in itertools.product([1000, 10**30, 1e30, np.float64(1e30)], [4, 16, 100]):
        call("pow", c, power, maxpower=limit)
    call("pow", [1, 1], 100, maxpower=None)
    call("pow", [1, 1], 101, maxpower=100)

    for c in [[2, -1, 1, 0], [0, 0, 0], [1, 2, 1e-3], [1j, 2, 1e-3j], [nan, 1], [1, nan], [1.5]]:
        for tol in [0, 1, 1e-3, 2, 2.0, 5, -1, nan, inf, 1j, np.float32(1e-3), np.float64(-1)]:
            call("trim", c, tol)
            call("trim", np.array(c), tol=tol)

    call("fromroots", [])
    call("fromroots", np.zeros((0, 2)))
    for i in range(1, 9):
        call("fromroots", np.cos(np.linspace(-np.pi, 0, 2 * i + 1)[1::2]))
        call("fromroots", list(range(i)))
    for c in ALL_TYPES:
        call("fromroots", some(c, 3, 1, 2))
    for roots in [[1j, -1j], [2, 1 + 1j, 1 - 1j], [nan, 1.0, 2.0], [inf, 1.0], [0, 0, 0], [[1, 2]],
                  np.zeros((2, 2)), np.array(["a"]), np.float32([0.1, 0.2, 0.3])]:
        call("fromroots", roots)


def values(call):
    x = np.linspace(-1, 1, 7)
    for i in range(5):
        call("val", x, [0] * i + [1])
    call("val", [], [1.0])
    call("val", np.zeros((0, 3)), [1.0, 2])
    for n in range(3):
        call("val", np.zeros((2,) * n), [1])
        call("val", np.zeros((2,) * n), [1, 0])
        call("val", np.zeros((2,) * n), [1, 0, 0])

    coefs = [[2.0], [1.0, 2.0], [1.0, -2.0, 3.0], [0.5, 0, 0, -1.5, 0.25], np.float32([0.1, 0.2, 0.3]),
             np.float16([0.1, 0.2, 0.3, 0.4]), [1, 2, 3], [1j, 2, 3 - 1j], np.complex64([1j, 0.1, 2]),
             np.array([True, False, True]), np.arange(12.0).reshape(4, 3) / 7,
             np.arange(6).reshape(3, 1, 2), np.zeros((0,)), np.zeros((0, 2)), 3.0, 4, [], [[]],
             np.ones((2, 0)), [1.0, nan, inf], [1e200, 1e200, 1e200]]
    points = [2, 2.5, 1 + 2j, np.float32(0.3), np.float64(0.3), np.int64(3), np.complex64(1j),
              np.float16(0.3), [0.1, 0.2], (1, 2), [[0.5, 1], [-1, 2]], np.float32([0.1, 0.2]),
              np.float16([0.1, 0.2]), np.arange(3), np.arange(3, dtype="i1"), np.array([1j, 2]),
              np.array([True, False]), nan, inf, -inf, [nan, inf, -inf, 0.0, -0.0], 1e200,
              np.arange(6.0).reshape(2, 3).T / 7, np.arange(8.0)[::-3], np.float64(inf), 10**30, True]
    for c, x in itertools.product(coefs, points):
        call("val", x, c)
        call("val", x, c, tensor=False)
    for c in ALL_TYPES:
        for x in [0.3, 2, np.float32(0.3), np.float32([0.3, 2]), np.linspace(0, 1, 3)]:
            call("val", x, some(c, 1, 0, 1))
        for x in ["1", some(c, 1, 0)]:
            call("val", x, [1.0, 2.0, 3.0])
            call("val", x, np.float32([1, 2, 3]))
    c = np.arange(6.0).reshape(3, 2)
    call("val", [1.0, 2.0, 3.0], c, tensor=False)
    call("val", [1.0, 2.0], c, tensor=False)
    call("val", [[1.0], [2.0]], c, tensor=False)
    call("val", np.array(["a"]), [1.0, 2.0])
    call("val", 1.0, np.array(["a", "b"]))


def several_variables(call):
    rng = np.random.default_rng(1234)
    x = rng.random((3, 5)) * 2 - 1
    c1 = np.array([2.0, 1.5, 0.5])
    c2, c3 = np.einsum("i,j->ij", c1, c1), np.einsum("i,j,k->ijk", c1, c1, c1)
    call("val2d", *x[:2], c2)
    call("val3d", *x, c3)
    call("valnd", (x[0],), c1)
    call("valnd", tuple(x[:2]), c2)
    call("valnd", list(x), c3)
    call("valnd", x, c3)
    call("valnd", (*x, x[0]), np.ones((2, 1, 3, 2)))
    call("grid2d", *x[:2], c2)
    call("grid3d", *x, c3)
    z = np.ones((2, 3))
    for name in ["val2d", "grid2d"]:
        call(name, z, z, c2)
        call(name, z, z[:, :2], c2)
        call(name, z[0], z[0], np.arange(24.0).reshape(2, 3, 4))
        call(name, 0.5, 2, c2)
        call(name, [0.5, 1], [2, 3], c2.astype("f"))
        call(name, np.float32([0.5, 1]), np.float32([2, 3]), c2.astype("f"))
        call(name, np.float32([0.5, 1]), 2.0, c2.astype("f"))
        call(name, [1j], [2], c2)
        call(name, z, z, 3.0)
    for name in ["val3d", "grid3d"]:
        call(name, z, z, z, c3)
        call(name, z, z, z[:1], c3)
        call(name, [1, 2], [0, 1], [1, 1], [[[1, 2]]])
        call(name, 1, 2, 3, c3)
    call("valnd", (z, z, z, z[0]), c3)
    call("valnd", (), c1)
    call("valnd", (1.0, 2.0), c2)


def derivatives(call):
    for i in range(5):
        c = [0] * i + [1]
        for m in range(i + 2):
            call("der", c, m=m)
    a = np.arange(1.0, 7.0)
    call("der", a, 0)
    call("der", a, m=2, scl=2)
    call("der", a, m=1, scl=-1)
    c2 = np.random.default_rng(5).random((3, 4))
    for axis in [0, 1, -1, -2, 2, -3, 1.0, 10**30, np.int8(1)]:
        call("der", c2, axis=axis)
        call("der", c2, m=2, scl=3, axis=axis)
        call("der", c2, m=5, axis=axis)
        call("der", c2, m=0, axis=axis)
    for m in [-1, 0.5, 1.0, np.float32(1), np.int8(2), np.array(1), np.array([1]), 10**30, True,
              np.bool(True), nan, 1j]:
        call("der", a, m)
    call("der", a, m=-1, axis=7)
    call("der", a, m=0.5, axis=0.5)
    for scl in [2.5, 1j, np.float32(0.1), np.float64(0.1), np.complex64(2), [2.0], [1, 2, 3, 4, 5, 6],
                [1.0, 2.0], nan, inf, 1e300, 10**400]:
        call("der", a, scl=scl)
        call("der", a.astype("f"), scl=scl)
        call("der", a + 1j, 2, scl)
        call("der", c2, 2, scl)
    for c in ALL_TYPES:
        call("der", some(c, 1, 0, 2, 3, 1))
        call("der", np.array([[1, 2], [3, 4], [5, 6], [1, 1]]).astype(c), 2, 2, 0)
    for c in [2, 2.5, [], np.zeros((3, 0)), np.zeros((0, 3)), np.array(["a", "b"]), [nan, inf, 1, 2],
              [1e308, 1e308, 1e308, 1e308], np.arange(5.0)[::-1], np.arange(24.0).reshape(2, 3, 4).T,
              np.arange(4, dtype=">f4"), [0], [1], np.array([], "f")]:
        call("der", c)
        call("der", c, 2)
        call("der", c, m=0)


def integrals(call):
    for i in range(5):
        c = [0] * i + [1]
        call("int", c)
        for m in range(4):
            call("int", c, m=m, k=list(range(m)))
        call("int", c, m=1, k=[i])
        call("int", c, m=1, k=[i], lbnd=-1)
        call("int", c, m=1, k=[i], scl=2)
        call("int", c, m=2, k=[1, 2], lbnd=1.5, scl=0.5)
    a = np.arange(1.0, 6.0)
    c2 = np.random.default_rng(5).random((3, 4))
    for axis in [0, 1, -1, -2, 2, -3, 1.0, 10**30, np.int8(1)]:
        call("int", c2, axis=axis)
        call("int", c2, m=2, k=3, scl=3, axis=axis)
        call("int", c2, m=0, axis=axis)
    for m in [-1, 0.5, 1.0, np.float32(1), np.int8(2), np.array(1), np.array([1]), True, nan, 0]:
        call("int", a, m)
    for k in [2, 2.5, 1j, [1, 2, 3], [1j], [np.complex64(1j)], [nan], [np.float32(0.1)], np.arange(2),
              np.float64(3), (1.5,), [[1, 2]], [[1, 2, 3, 4]], [1e300], [10**400]]:
        for c in [a, a.astype("f"), a + 1j, c2, c2.astype("f"), [0], [0.0], [[0, 0]], [3]]:
            call("int", c, 2, k)
            call("int", c, 1, k)
    for lbnd in [1, 0.5, 1j, np.float32(0.1), np.float64(0.1), [1], [], np.zeros(1), nan, inf, 1e200]:
        for c in [a, a.astype("f"), a + 1j, c2, c2.astype("f"), [0]]:
            call("int", c, lbnd=lbnd)
            call("int", c, m=2, k=[1], lbnd=lbnd)
    for scl in [2.5, 1j, np.float32(0.1), np.float64(0.1), np.complex64(2), [1], [1, 2, 3], nan, 1e300]:
        for c in [a, a.astype("f"), a + 1j, c2]:
            call("int", c, scl=scl)
    call("int", a, m=-1, k=[1], lbnd=[0], scl=[0], axis=5)
    call("int", a, m=1, k=[1, 2], lbnd=[0], scl=[0], axis=5)
    call("int", a, m=1, k=[1], lbnd=[0], scl=[0], axis=5)
    call("int", a, m=1, k=[1], lbnd=0, scl=[0], axis=5)
    call("int", a, m=1, k=[1], lbnd=0, scl=0, axis=5)
    call("int", a, m=0.5, axis=0.5)
    for c in ALL_TYPES:
        call("int", some(c, 1, 0, 2, 3, 1))
        call("int", some(c, 1, 0, 2, 3, 1), 2, [1, 2], 1)
        call("int", np.array([[1, 2], [3, 4], [5, 6]]).astype(c), 2, 1, 1, 2, 0)
    for c in [2, 2.5, [], np.zeros((3, 0)), np.zeros((0, 3)), np.array(["a", "b"]), [nan, inf, 1, 2],
              [1e308, 1e308, 1e308], np.arange(5.0)[::-1], np.arange(24.0).reshape(2, 3, 4).T,
              np.arange(4, dtype=">f4"), [[0, 0]], [[0.0, 1.0]], np.array([], "f"), [nan]]:
        call("int", c)
        call("int", c, 3)
        call("int", c, 0)


def vandermonde(call):
    rng = np.random.default_rng(77)
    x = np.arange(3)
    for v in [x, np.array([[1, 2], [3, 4], [5, 6]]), 2.5, 3, [], np.zeros((0, 2)), [1j, 2], [nan, inf],
              np.float32(0.3), [1e200, -1e200], np.arange(6.0)[::-2], np.array(["a"]), rng.random(5)]:
        for deg in [0, 1, 3]:
            call("vander", v, deg)
    for c in ALL_TYPES:
        call("vander", some(c, 1, 0, 2, 3), 4)
    for deg in [-1, 2.0, np.int8(2), np.array(2), np.array([2]), nan, True, [2], np.array([1, 2])]:
        call("vander", x, deg)
        call("vander2d", x, x, deg)
        call("vander3d", x, x, x, deg)
    x1, x2, x3 = rng.random((3, 5)) * 2 - 1
    call("vander2d", x1, x2, [1, 2])
    call("vander2d", x1, x2, (3, 0))
    call("vander2d", x1, x2, np.array([2, 1]))
    call("vander2d", x1[None], x2[None], [1, 2])
    call("vander2d", x1.reshape(5, 1), x2.reshape(5, 1), [1, 2])
    call("vander2d", 0.5, 2, [1, 2])
    call("vander2d", np.float32([1, 2]), np.float32([1, 2]), [1, 2])
    call("vander2d", np.float32([1, 2]), [1, 2], [1, 2])
    call("vander2d", [1j], [2], [1, 1])
    call("vander2d", x1, x2, [1.5, 2])
    call("vander2d", x1, x2, [1, 2, 3])
    call("vander2d", x1, x2, [1])
    call("vander2d", x1, x2, [-1, 2])
    call("vander2d", x1, x2[:3], [1, 2])
    call("vander2d", [], [], [1, 2])
    call("vander3d", x1, x2, x3, [1, 2, 3])
    call("vander3d", x1[None], x2[None], x3[None], (0, 1, 2))
    call("vander3d", 1, 2, 3, [1, 2, 3])
    call("vander3d", x1, x2, x3, [1, 2])


def record_random(topic, module, seed, count=60):
    g = Golden("polynomial", topic, duplicates="skip")
    call = recorder(g, module)
    rng = np.random.default_rng(seed)

    def series(low=1, high=9, types="fdFDl"):
        char = rng.choice(list(types))
        n = rng.integers(low, high)
        if char == "l":
            return rng.integers(-9, 10, n)
        c = rng.normal(size=n)
        return (c + 1j * rng.normal(size=n) if char in "FD" else c).astype(char)

    for _ in range(count):
        for name in ["add", "sub", "mul", "div"]:
            call(name, series(), series())
        call("div", series(6, 12), series(1, 6))
        call("mulx", series())
        call("pow", series(1, 5), int(rng.integers(0, 8)))
        call("fromroots", series(1, 14, "fdD"))
        x = rng.normal(size=rng.integers(0, 4, rng.integers(1, 3))).astype(rng.choice(["f", "d"]))
        call("val", x, series())
        call("val", rng.normal(), series())
        k = rng.normal(size=rng.integers(0, 3)).tolist()
        scl, lbnd = rng.normal(size=2).tolist()
        call("der", series(), int(rng.integers(0, 4)), scl)
        call("int", series(), int(rng.integers(2, 4)), k, lbnd, scl)
        shape = tuple(rng.integers(1, 5, 3))
        c, axis = rng.normal(size=shape), int(rng.integers(-3, 3))
        call("der", c, int(rng.integers(0, 4)), scl, axis)
        call("int", c, int(rng.integers(2, 4)), k, lbnd, scl, axis)
        x, y, z = rng.normal(size=(3, 4))
        call("val2d", x, y, c)
        call("grid2d", x, y[:2], c)
        call("val3d", x, y, z, c)
        call("grid3d", x[:2], y[:1], z[:3], c)
        call("vander", x, int(rng.integers(0, 9)))
        call("vander2d", x, y, rng.integers(0, 4, 2).tolist())
        call("vander3d", x, y, z, rng.integers(0, 3, 3).tolist())
    g.save()


# --- fits and roots -----------------------------------------------------------

EPS = np.finfo(float).eps
# Room for the factors that the usual error analysis leaves open, which grow with the size of the
# matrices. Those here have at most 10 columns.
ROOM = 30


def fit_bounds(van, y, w, rcond):
    """Absolute errors of the coefficients, the sums of squared residuals and the singular values.

    This is the perturbation theory of least squares: a relative error of the matrix makes one of
    the solution that is larger by its condition number, and by the square of it for the part that
    comes from the residuals. LAPACK works in double precision for all types.
    """
    a, b = van.astype("D"), np.asarray(y).astype("D")
    if w is not None:
        w = np.reshape(w, -1)
        a, b = (a.T * w).T, (b.T * w).T
    size = np.sqrt((abs(a) ** 2).sum(0))
    size[size == 0] = 1
    a = a / size
    if rcond is None:
        rcond = len(y) * np.finfo(np.asarray(y).dtype if van.dtype.kind == "c" else van.dtype).eps
    c, _, rank, s = np.linalg.lstsq(a, b, rcond if rcond >= 0 else EPS)
    cond, length = s[0] / s[max(rank - 1, 0)], np.linalg.norm(b)
    rest = np.linalg.norm(b - a @ c)
    coef = ROOM * EPS * (cond * np.linalg.norm(c) + cond**2 * rest) / size.min()
    squares = ROOM * EPS * length * (cond * rest + ROOM * EPS * length)
    return float(coef), float(squares), float(ROOM * EPS * s[0])


def root_bound(mat):
    """Absolute error of the eigenvalues, by the theorem of Bauer and Fike."""
    mat = mat.astype("D")
    size = np.linalg.norm(mat)
    cond = np.linalg.cond(np.linalg.eig(mat)[1])
    return float(min(ROOM * EPS * cond, 0.01) * size)


@contextlib.contextmanager
def without_errors():
    """The bounds of a call that fails are of no interest."""
    with contextlib.suppress(Exception), np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def finite(bounds):
    return tuple(b if np.isfinite(b) else 0.0 for b in bounds)


def record_fits(topic, module):
    g = Golden("polynomial", topic, duplicates="skip")
    m = Module(module)
    rng = np.random.default_rng(4321)

    def fit(x, y, deg, *args, **kwargs):
        def run(*args, atol_=None, **kwargs):
            return as_ported(m["fit"])(*args, **kwargs)

        bounds = (0.0, 0.0, 0.0)
        with without_errors():
            van = m["vander"](np.asarray(x) + 0.0, int(np.max(deg)))
            van = van if np.ndim(deg) == 0 else van[:, np.sort(deg)]
            rcond = args[0] if args else kwargs.get("rcond")
            bounds = fit_bounds(van, np.asarray(y) + 0.0, kwargs.get("w"), rcond)
        with contextlib.suppress(Unencodable):
            g.case("fit", run, x, y, deg, *args, atol_=finite(bounds), **kwargs)

    def f(x):
        return x * (x - 1) * (x - 2)

    x = np.linspace(0, 2)
    y = f(x)
    ys = np.stack([y, y], 1)
    for args in [(x, y, 3), (x, y, [0, 1, 2, 3]), (x, y, 4), (x, y, [0, 1, 2, 3, 4]), (x, y, [2, 3, 4, 1, 0]),
                 (x, ys, 3), (x, ys, [0, 1, 2, 3]), (x, y, [1, 3]), (x, ys, (0, 2)), (x, y, 0), (x, y, [3])]:
        fit(*args)
        fit(*args, full=True)
        fit(*args, rcond=1e-10, full=True)
        fit(*args, w=np.linspace(1, 2))
        fit(*args, w=(np.arange(50) % 3).tolist(), full=True)
    # test_polyfit: weights of zero ignore points
    w = np.zeros_like(x)
    yw = y.copy()
    w[1::2] = 1
    yw[0::2] = 0
    fit(x, yw, 3, w=w)
    fit(x, yw, [0, 1, 2, 3], w=w)
    fit(x, np.stack([yw, yw], 1), 3, w=w)
    x4 = np.array([1, 1j, -1, -1j])
    fit(x4, x4, 1)
    fit(x4, x4, [0, 1])
    fit([1, 2, 3], [1j, 2, 3], 1, full=True)
    for cx, cy in itertools.product(ALL_TYPES[1:], "dfDl"):
        # Where longdouble has 64 bits, complex longdoubles divided by reals are complex128.
        if cx == "G":
            continue
        fit(some(cx, 1, 2, 3, 4), some(cy, 1, 3, 2, 4), 2)
        fit(some(cx, 1, 2, 3, 4), some(cy, 1, 3, 2, 4), 1, full=True)
    fit(np.array([True, False]), [1, 2], 1)
    # not enough points
    for full in [False, True]:
        fit([1, 2], [1, 2], 3, full=full)
        fit([1, 1, 1], [1, 2, 3], 1, full=full)
        fit([1.0], [2.0], 0, full=full)
        fit([0, 0], [1, 1], 1, full=full)
        fit([1, 2, 3], [1, 2, 3], 1, rcond=0.9, full=full)
        fit([1, 2, 3], [1, 2, 3], 1, 0.9, full)
        fit([1, 2, 3], [1, 2, 3], 1, rcond=np.float32(0.1), full=full)
        fit([1, 2, 3], [1, 2, 3], 1, rcond=-1, full=full)
    for _ in range(20):
        n = int(rng.integers(3, 12))
        x, y = rng.uniform(-1, 1, n), rng.normal(size=n)
        fit(x, y, int(rng.integers(0, 4)), w=rng.random(n) + 0.5)
        fit(x, y + 1j * x, int(rng.integers(0, 4)), full=True)
        fit(x, np.stack([y, x, y * x], 1), rng.choice(5, 3, replace=False).tolist())
    # errors, in the order of NumPy's checks
    x, y = [1, 2, 3], [1, 2, 3]
    for args in [([1], [1], -1), ([[1]], [1], 0), ([], [1], 0), ([1], [[[1]]], 0), ([1, 2], [1], 0),
                 ([1], [1, 2], 0), (x, y, [-1]), (x, y, [2, -1, 6]), (x, y, []), (x, y, 1.0), (x, y, [1.0]),
                 (x, y, [[1]]), (x, y, True), (1, [1], 0), (x, 1, 0), (x, y, np.uint8(1)),
                 (x, y, np.array([1, 0], "u2")), (x, y, "a"), (np.array(["a"]), y, 1), (x, y, [1, 1])]:
        fit(*args)
    for w in [[[1]], [1, 1], 1, np.array(["a", "b", "c"]), [0, 0, 0], [1j, 1, 1], np.float32([1, 2, 3])]:
        fit(x, y, 1, w=w)
    fit([1.0, nan, 2.0], y, 1)
    fit(x, [1.0, nan, 2.0], 1)

    def roots(name, c):
        bound = 0.0
        if name == "roots":
            with without_errors():
                bound = root_bound(m["companion"](c))

        def run(c, atol_=None):
            return as_ported(m[name])(c)

        with contextlib.suppress(Unencodable):
            g.case(name, run, c, atol_=finite([bound]))

    many = [[], [1], [1, 2], [1, 0], [0, 1], [0, 0, 1], [1, 2, 3], [1, 2, 3, 4], [6, -5, 1], [0, 1, 2],
            [1.5, 2j], [1j, 2, 1], [1, 2, nan], [1, nan, 2], [nan, 1], [inf, 1], [1, inf, 1], [[1, 2]],
            np.array(["a", "b"]), 3, [0], [0, 0, 0], [1, 2, 3, 0, 0], [0.1, 0.2], [1, 0, 0, 0, 1], [0, 0, 0, 1],
            [1e300, 1e-300, 1]]
    many += [some(c, 1, 2, 3, 1) for c in ALL_TYPES] + [some(c, 1, 1) for c in ALL_TYPES]
    many += [rng.normal(size=n) for n in range(2, 14)]
    many += [rng.normal(size=n) + 1j * rng.normal(size=n) for n in range(2, 10)]
    many += [rng.normal(size=n).astype("f") for n in range(2, 8)]
    many += [m["fromroots"](np.linspace(-1, 1, i)) for i in range(2, 6)]
    for c in many:
        roots("companion", c)
        roots("roots", c)
    g.save()


# --- series -------------------------------------------------------------------


def series(p):
    """The series that a recorded tuple stands for. Other values stay as they are."""
    if isinstance(p, tuple) and p and isinstance(p[0], str) and p[0] in CLASS.values():
        name, coef, domain, window, symbol = p
        return getattr(np.polynomial, name)(coef, domain, window, symbol)
    return p


def plain(v):
    """Series in a result as tuples."""
    if isinstance(v, ABCPolyBase):
        return (type(v).__name__, v.coef, v.domain, v.window, v.symbol)
    if type(v) is tuple:
        return tuple(plain(x) for x in v)
    if isinstance(v, list) and any(isinstance(x, np.ndarray) for x in v):
        return tuple(v)
    return v


def method(name):
    def call(p, *args, **kwargs):
        return plain(getattr(series(p), name)(*map(series, args), **kwargs))

    return call


def classmethod_of(cls, name):
    def call(*args, **kwargs):
        return plain((getattr(cls, name) if name else cls)(*map(series, args), **kwargs))

    return call


OPERATORS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
    "//": operator.floordiv, "%": operator.mod, "divmod": divmod, "**": operator.pow,
    "==": operator.eq, "!=": operator.ne,
}


def binary(symbol):
    return lambda a, b: plain(OPERATORS[symbol](series(a), series(b)))


def record_series(topic, module, others):
    """`others`: names of further classes to convert to and to mix up."""
    g = Golden("polynomial", topic, duplicates="skip")
    m = Module(module)
    name = m.cls.__name__
    rng = np.random.default_rng(99)
    domain, window = np.array([-1.0, 1.0]), np.array([-1.0, 1.0])

    def make(coef, domain=domain, window=window, symbol="x", name=name):
        return (name, np.asarray(coef), np.asarray(domain), np.asarray(window), symbol)

    def new(*args, **kwargs):
        g.case("new", classmethod_of(m.cls, None), *args, **kwargs)

    def call(what, p, *args, **kwargs):
        with contextlib.suppress(Unencodable):
            g.case("p." + what, method(what), p, *args, **kwargs)

    def static(what, *args, **kwargs):
        with contextlib.suppress(Unencodable):
            g.case("cls." + what, classmethod_of(m.cls, what), *args, **kwargs)

    def op(symbol, a, b):
        with contextlib.suppress(Unencodable):
            g.case(symbol, binary(symbol), a, b)

    # constructor
    for coef in [[1, 2, 3], [1, 0, 0], 3, [1j], [], [[1, 2]], np.float32([1, 2]), np.array(["a"]), np.arange(6)[::2],
                 np.array([True])]:
        new(coef)
        new(coef, [0, 1], [2, 3], "t")
    for interval in [[0, 1], (0, 2.5), np.float32([1, 2]), [1j, 2], [1, 1], [1], [1, 2, 3], [], [[1, 2]],
                     [2, 0], [nan, 1], [0, 0], np.arange(2)]:
        new([1, 2], domain=interval)
        new([1, 2], window=interval)
        static("identity", domain=interval)
        static("identity", window=interval, symbol="z")
        static("basis", 3, domain=interval)
        static("basis", 2, window=interval)
    for symbol in ["x", "lambda", "x1", "_", "θ", "", "1x", "a b", "x²"]:
        new([1], symbol=symbol)
        static("identity", symbol=symbol)
    static("identity")
    static("identity", [0, 1], [0, 1], "u")
    static("identity", [5, 5], [0, 1])
    static("identity", [0, 1], [5, 5])
    static("identity", np.float64([0, 1]), np.float64([5, 5]))
    for deg in [0, 1, 5, 2.0, 2.5, -1, np.int8(3), nan, 1j, True, np.array([1]), 10**30]:
        static("basis", deg)

    d1, d2, w1 = np.array([0.0, 4.0]), np.array([-3.0, 0.5]), np.array([-0.5, 2.0])
    ps = [
        make([1.0, 2.0, 3.0]),
        make([1, 2, 3], d1),
        make([0.5, -1.0, 0.0, 2.5], d2, w1, "t"),
        make(np.float32([0.1, 0.2, 0.3]), np.float32([0, 3])),
        make(np.float32([0.1, 0.2, 0.3])),
        make([1j, 2.0, 1 - 1j], d1),
        make([2.0], d1, w1),
        make([0.0, 0.0]),
        make([1.0, 2.0, 1e-5, 0.0], d2),
        make(rng.normal(size=7), d2, w1),
        make([1.0, 2.0], [0, 1j], [0, 1]),
        make([1.0, 2.0], [1, 1], [0, 1]),
        make([1.0, 2.0], [0, 1], [1, 1]),
        make(np.float16([1, 0.1, 2]), np.float16([0, 0.3])),
    ]

    # values and maps
    points = [0, 1.5, 1j, np.float32(0.3), np.float64(0.3), np.linspace(-1, 3, 5), [1, 2], (0.5, 1),
              np.float32([0.1, 0.7]), np.arange(4).reshape(2, 2), [], nan, np.array([1j, 2]), True]
    for p in ps:
        for x in points:
            call("__call__", p, x)
        call("mapparms", p)
        call("__len__", p)
        call("degree", p)
        call("copy", p)
        call("__neg__", p)
        call("__pos__", p)
        g.case("list", lambda p: list(series(p)), p)
        call("trim", p)
        call("deriv", p)
        call("integ", p)
        call("linspace", p, 5)
        call("linspace", p, n=3, domain=[1, 2])
    call("linspace", ps[0])
    for n in [0, 1, -1]:
        call("linspace", ps[1], n)
    for d in [np.float32([0, 1]), [1j, 2], [1], (3, 1), np.array([[1, 2], [3, 4]]), [2, 1, 0]]:
        call("linspace", ps[1], 3, d)

    # shortening
    for p in [ps[0], ps[5], ps[7], ps[8]]:
        for size in [0, 1, 2, 3, 4, 5, 2.0, 1.5, -1, np.int8(2), np.float32(2), nan, inf, 1j, 10**30]:
            call("truncate", p, size)
            call("cutdeg", p, size)
        for tol in [0, 1e-5, 1e-6, 1, 5, -1, np.float32(0.5)]:
            call("trim", p, tol)
            call("trim", p, tol=tol)

    # calculus
    for p in ps[:7]:
        for order in [0, 1, 2, 5, -1, 1.5, np.int8(1)]:
            call("deriv", p, order)
        for order, k in [(0, []), (1, [1]), (2, [1, 2]), (2, 3), (3, [0.5, 1.5]), (1, [1, 2]), (-1, []), (1, 1j)]:
            call("integ", p, order, k)
            call("integ", p, order, k, lbnd=1)
            call("integ", p, m=order, k=k, lbnd=np.float32(0.3))
        call("integ", p, lbnd=np.array([0]))
        call("integ", p, lbnd=1j)

    # operators
    q0, q1 = make([3.0, 1.0]), make([1.0, -1.0, 2.0, 1.0], d1)
    different = [
        make([1.0, 2.0], d1, w1), make([1.0, 2.0], d2), make([1.0, 2.0], domain, w1),
        make([1.0, 2.0], symbol="y"), make([1.0, 2.0], d1, symbol="y"),
        *(make([1.0, 2.0], getattr(np.polynomial, n).domain, getattr(np.polynomial, n).window, name=n)
          for n in others),
    ]
    scalars = [2, 0, 2.5, 0.0, 1j, nan, np.float32(2), np.float64(3), np.int8(2), np.complex64(1j)]
    lists = [[1, 2], (3,), [1.5, 0, 0], [0], [0, 0], [], [[1, 2]], np.arange(3), np.float32([1, 2, 3, 4]),
             np.ones((2, 2)), np.zeros(0), np.array(["a"]), [1j, 2], np.arange(1.0, 9.0)[::-3]]
    for p in ps[:9]:
        for symbol in OPERATORS:
            if symbol == "**":
                continue
            for q in [p, q0, q1, make([0.0]), make([1.0, 2.0, 3.0, 4.0])] + different:
                op(symbol, p, q)
            for other in scalars + (lists if symbol not in ("/", "==", "!=") else []):
                op(symbol, p, other)
                if symbol != "/" and not isinstance(other, list | tuple):
                    op(symbol, other, p)
        for power in [0, 1, 2, 5, -1, 1.5, 2.0, np.int8(2), 1j]:
            op("**", p, power)
    for power in [100, 101, 10**30]:
        op("**", q0, power)
    for other in [np.arange(3), np.float32([1, 2]), "a", np.str_("a"), np.bool(True)]:
        op("/", ps[0], other)
    for symbol in ["+", "-", "*", "//", "%", "divmod"]:
        op(symbol, ps[0], np.bool(True))
        op(symbol, ps[0], np.array(["a", "b"]))
        op(symbol, ps[0], np.float64(0))
    for name2 in ["has_samecoef", "has_samedomain", "has_samewindow", "has_sametype"]:
        for p in [ps[0], ps[1], ps[5]]:
            for q in [p, q0, q1, make([1.0, 2.0, 4.0])] + different:
                if name2 != "has_samecoef" or q[0] == name:
                    call(name2, p, q)

    # composition and conversion
    for p, q in itertools.product(ps[:10], [q0, q1, make([2.0]), make(np.float32([1, 2]), d1, symbol="u")]):
        call("__call__", p, q)
    intervals = [None, [0, 1], np.float32([0, 2]), [1, 1], [1j, 2], np.array([2.0, 2.0]), [1], []]
    for p in ps:
        for kind in [name, *others]:
            def convert(p, *args, kind=None, **kwargs):
                return plain(series(p).convert(*args, kind=getattr(np.polynomial, kind), **kwargs))

            def cast(p, *args, kind=None, **kwargs):
                return plain(getattr(np.polynomial, kind).cast(series(p), *args, **kwargs))

            for f in [convert, cast]:
                g.case(f.__name__, f, p, kind=kind)
                g.case(f.__name__, f, p, domain=d1, kind=kind)
                g.case(f.__name__, f, p, window=[0, 1], kind=kind)
        for interval in intervals:
            call("convert", p, interval)
            call("convert", p, window=interval)
            call("convert", p, interval, None, interval)

    # roots
    for r in [[0, 1], [1, 2, 3], [1j, -1j], [2.0, 2.0], [], [5], np.float32([0.1, 0.7]), [nan, 1], [[1, 2]],
              rng.normal(size=5)]:
        static("fromroots", r)
        for interval in intervals:
            static("fromroots", r, domain=interval)
            static("fromroots", r, window=interval)
        static("fromroots", r, None, [0, 1], "z")
        static("fromroots", r, [0, 3], [1, 2])
    static("fromroots", [1, 2], symbol="1")
    # complex powers of Python and of NumPy
    static("fromroots", list(range(9)), [0, 2], [1j, 3])
    static("fromroots", list(range(9)), np.array([0, 2]), [1j, 3])
    g.save()


def record_series_fits(topic, module):
    """Fits and roots of series: `atol_` bounds the error like in `record_fits`."""
    g = Golden("polynomial", topic, duplicates="skip")
    m = Module(module)
    rng = np.random.default_rng(100)

    def fit(x, y, deg, *args, **kwargs):
        def run(*args, atol_=None, **kwargs):
            p = m.cls.fit(*args, **kwargs)
            return (plain(p[0]), tuple(p[1])) if kwargs.get("full") else plain(p)

        bounds = (0.0, 0.0, 0.0)
        with without_errors():
            p = m.cls.fit(x, y, deg, *args, **{**kwargs, "full": False})
            van = m["vander"](pu.mapdomain(np.asarray(x), p.domain, p.window), int(np.max(deg)))
            van = van if np.ndim(deg) == 0 else van[:, np.sort(deg)]
            bounds = fit_bounds(van, np.asarray(y) + 0.0, kwargs.get("w"), kwargs.get("rcond"))
        with contextlib.suppress(Unencodable):
            g.case("fit", run, x, y, deg, *args, atol_=finite(bounds), **kwargs)

    x = np.linspace(0, 3)
    y = x * (x - 1) * (x - 2)
    for deg in [3, [0, 1, 2, 3], 4, [1, 3], 0]:
        fit(x, y, deg)
        fit(x, y, deg, [])
        fit(x, y, deg, [0, 3])
        fit(x, y, deg, domain=np.array([0.0, 4.0]), window=[-1, 2], symbol="t")
        fit(x, y, deg, full=True)
        fit(x, y, deg, w=x + 1, rcond=1e-9, full=True)
    for _ in range(10):
        n = int(rng.integers(4, 9))
        fit(rng.normal(size=n), rng.normal(size=n), int(rng.integers(0, 3)))
    fit([1, 1, 1], [1, 2, 3], 1)
    fit([1], [2], 0)
    fit([1, 2, 3], [1, 2, 3], 1, domain=(0, 1))
    fit([1, 2, 3], [1, 2, 3], 1, symbol="1")
    fit([1, 2, 3], [1, 2, 3], 1, domain=[1, 1])
    fit([1, 2, 3], [1, 2, 3], 1, domain=[1])
    fit([1, 2, 3], [1, 2, 3], -1)
    fit([1j, 2, 3], [1, 2, 3], 1)
    fit(np.float32([1, 2, 3]), np.float32([1, 2, 4]), 1)
    fit(np.float32([1, 2, 3]), np.float32([1, 2, 4]), 1, [0, 1], window=[0, 1])
    fit([], [], 0)
    fit([[1, 2]], [1, 2], 0)
    fit([1, 2, 3], [1, 2], 0)

    domains = [[-1.0, 1.0], [0.0, 4.0], [-3.0, 0.5]]
    coefs = [[2.0], [1.0, 2.0], [1.0, 2.0, 3.0], [1j, 2.0, 1.0], [6, -5.0, 1.0], [0.0, 0.0, 1.0],
             np.float32([1, 2, 3]), rng.normal(size=6), rng.normal(size=9)]
    for d, c in itertools.product(domains, coefs):
        bound = 0.0
        with without_errors():
            bound = root_bound(m["companion"](c)) * max(1.0, d[1] - d[0])

        def run(p, atol_=None):
            return method("roots")(p)

        p = (m.cls.__name__, np.asarray(c), np.array(d), np.array(m.cls.window), "x")
        g.case("p.roots", run, p, atol_=finite([bound]))
    g.save()


# --- objects ------------------------------------------------------------------


def record_objects(topic, module, others):
    g = Golden("polynomial", topic, duplicates="skip")
    call = recorder(g, module)
    m = Module(module)
    F = fractions.Fraction

    def objects(*values):
        a = np.empty(len(values), object)
        a[:] = values
        return a

    ints, big, floats = objects(1, 2, 3), objects(10**30, 7, -(10**20)), objects(1.5, 2, 0.25)
    many = [ints, big, floats, objects(1j, 2.0, 1), objects(1, 2, 0, 0), objects(0, 0), objects(True, False)]
    for a, b in itertools.product(many + [[1, 2], np.float32([1, 2, 3]), np.array([1j, 2])], repeat=2):
        for name in ["add", "sub", "mul", "div"]:
            call(name, a, b)
    for a in many:
        call("mulx", a)
        call("trim", a)
        for power in range(4):
            call("pow", a, power)
        call("fromroots", a)
        call("companion", a)
        for x in [2, 0.5, 1j, np.float64(0.5), np.arange(3), np.arange(3.0), ints, objects(0.5, 1)]:
            call("val", x, a)
            call("val", x, a, tensor=False)
            if isinstance(x, np.ndarray):
                call("val", a, x)
                call("grid2d", x, x, np.outer(a, a))
        for args in [(), (2,), (0,), (5,), (1, 3), (2, 0.5)]:
            call("der", a, *args)
        for args in [(), (2,), (0,), (1, 3), (2, [1, 2], 1), (2, [1, 2], 0.5, 2)]:
            call("int", a, *args)
        call("vander", a, 3)
        call("vander2d", a, a, [1, 2])
        p = (m.cls.__name__, a, np.array([0.0, 4.0]), np.array([-1.0, 1.0]), "x")
        q = (m.cls.__name__, np.array([1.0, 2.0]), np.array([0.0, 4.0]), np.array([-1.0, 1.0]), "x")
        for symbol in ["+", "-", "*", "//", "%", "divmod", "=="]:
            g.case(symbol, binary(symbol), p, p)
            g.case(symbol, binary(symbol), p, q)
            g.case(symbol, binary(symbol), q, p)
            if symbol != "==":
                g.case(symbol, binary(symbol), p, 2)
                g.case(symbol, binary(symbol), 2, p)
        for what, *args in [("__call__", 2), ("__call__", 0.5), ("__call__", np.arange(3)), ("deriv",),
                            ("integ",), ("convert",), ("copy",), ("trim",), ("__neg__",), ("degree",)]:
            g.case("p." + what, method(what), p, *args)
        for kind in others:
            def convert(p, *, kind=None):
                return plain(series(p).convert(kind=getattr(np.polynomial, kind)))

            g.case("convert", convert, p, kind=kind)
    # Fractions show that there is nothing but the arithmetic of the elements.
    half = objects(F(1, 2), F(1, 3), F(2))
    with contextlib.suppress(Unencodable):
        call("mul", half, half)
        call("val", 2, half)
        call("der", half)
    g.save()
