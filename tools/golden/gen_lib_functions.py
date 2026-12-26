"""Golden cases for the numeric functions of numpy.lib: diff, gradient, unwrap, trapezoid,
select, piecewise, angle, sinc, i0, windows, fix, isposinf and isneginf."""

import warnings

import golden
from golden import *  # must come before numpy
import numpy as np
from random_views import random_view

nan, inf = np.nan, np.inf
NUMBERS = [np.dtype(c) for c in "?bBhHiIlLqQefdgFDG"]
SWAPPED = [np.dtype(c) for c in (">i2", ">u4", ">f4", ">f8", ">c8", ">c16")]
OTHERS = [np.dtype(c) for c in ("S3", "U3", "M8[s]", "m8[s]", ">M8[D]", ">m8[h]", "O", "i4,f8")] + [StringDType()]
FLOATS = [np.dtype(c) for c in ("e", "f", "d", "g", ">f4", ">f8")]


def as_doubles(v):
    """The argument as in the port, where long doubles are doubles."""
    if type(v) in (list, tuple):
        return type(v)(map(as_doubles, v))
    if isinstance(v, (np.ndarray, np.generic)) and v.dtype.char in "gG":
        return v.astype({"g": "d", "G": "D"}[v.dtype.char])
    return v


def digits(call):
    """The values of a result with the precision of doubles, or the error."""
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings(action="ignore"):
            result = call()
    except Exception as e:
        return type(e)
    parts = result if isinstance(result, tuple) else (result,)
    return [as_doubles(np.asarray(p)).tolist() for p in parts]


class Cases(Golden):
    def call(self, name, *args, fn=None, **kwargs):
        if name == "gradient" and isinstance(args[0], np.ndarray) and args[0].dtype.kind == "M" and not args[0].dtype.isnative:
            return  # NumPy takes the bytes for native ones. The port gives the right results.
        f = fn or getattr(np, name)
        doubles, options = as_doubles(args), {k: as_doubles(v) for k, v in kwargs.items()}
        if "mutates" not in kwargs and repr((doubles, options)) != repr((args, kwargs)):
            results = digits(lambda: f(*args, **kwargs)), digits(lambda: f(*doubles, **options))
            if repr(results[0]) != repr(results[1]):
                return  # needs the digits of an 80-bit long double
        try:
            return self.case(name, fn or getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


def values(dtype, shape, base=1):
    """Numbers without a pattern."""
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=int))
    x = np.array([(base + 7 * i + i * i) % 100 for i in range(n)], "i8")
    if dtype.names:
        out = np.zeros(n, dtype)
        for name in dtype.names:
            out[name] = x
    elif dtype.kind in "fc":
        out = x * 0.37 - 5
        if dtype.kind == "c":
            out = out + 1j * (x[::-1] * 0.21)
        out = out.astype(dtype)
    elif dtype.char == "?":
        out = x % 3 == 0
    else:
        out = x.astype(dtype)
    return out.reshape(shape)


# --- diff ---------------------------------------------------------------------------------

g = Cases("lib", "functions", duplicates="skip")
rng = g.rng
for dtype in NUMBERS + SWAPPED + OTHERS:
    for a in layouts(values(dtype, (3, 4))):
        g.call("diff", a)
        g.call("diff", a, axis=0)
        g.call("diff", a, n=2)
    x = values(dtype, 5)
    for n in (0, 1, 3, 4, 5, 6, 50):
        g.call("diff", x, n)
    for edge in (0, 7, 2.5, values(dtype, 2, 9), values("f8", 1), np.array(3, "i2")):
        g.call("diff", x, prepend=edge)
        g.call("diff", x, append=edge)
        g.call("diff", x, 2, prepend=edge, append=edge)
for x in ([1, 2, 4], [[1, 3], [2, 9]], 5, np.array(3), [], [1], [True, True, False], (1.5, 2)):
    for n in (0, 1, 2, -1):
        if n or type(x) not in (list, tuple):  # That returns the list.
            g.call("diff", x, n)
    for axis in (0, -1, 1, 2, -3):
        g.call("diff", x, axis=axis)
x = np.arange(24).reshape(2, 3, 4) ** 2
for axis in (0, 1, 2, -1, -2, -3, 3, -4):
    g.call("diff", x, axis=axis)
    for shape in ((), (1,), (4,), (2, 3, 1), (2, 1, 4), (1, 3, 4), (2, 3, 2), (2, 3, 4)):
        g.call("diff", x, axis=axis, prepend=np.zeros(shape, int))
        g.call("diff", x, axis=axis, append=np.zeros(shape, "f4"), n=2)
g.call("diff", np.array(["2000-01", "2001-01", "NaT", "2001-05"], "M8[M]"))
g.call("diff", np.array([5, 1, 3], "u1"))

# --- gradient -----------------------------------------------------------------------------

SPACINGS = [(), (2.0,), (2,), (np.float32(0.1),), (0.3,), (np.array(0.7),), (0,), (np.int8(3),), (1j,)]
for dtype in NUMBERS + SWAPPED + OTHERS:
    for order in (1, 2):
        for a in layouts(values(dtype, (4, 3))):
            g.call("gradient", a, edge_order=order)
        for spacing in SPACINGS:
            g.call("gradient", values(dtype, 6), *spacing, edge_order=order)
        for coordinates in ([0.0, 1.0, 1.5, 3.5, 4.0, 6.0], [0, 1, 3, 4, 6, 9], [0.0, 2, 4, 6, 8, 10], np.array([0, 1, 1.5, 3.5, 4, 6], "f4"), np.array([1, 2, 4, 8, 9, 30], "u1"), np.array([1, 5, 6, 7, 7, 9], "m8[s]"), np.array(["2000-01-01", "2000-01-02", "2000-01-05", "2000-01-06", "2000-02-01", "2000-02-02"], "M8[D]"), [6, 5, 3, 2, 1, 0]):
            g.call("gradient", values(dtype, 6), coordinates, edge_order=order)
x = values("f8", (4, 5, 3))
for axis in (None, 0, 1, 2, -1, -3, 3, -4, (0, 1), (1, 0), (0, 0), (), (0, 2), [0, 1], (0, 5)):
    for order in (1, 2, 0, -1, 3):
        g.call("gradient", x, axis=axis, edge_order=order)
    g.call("gradient", x, 2.0, axis=axis)
    g.call("gradient", x, 2.0, 3, axis=axis)
    g.call("gradient", x, np.arange(4) ** 2.0, 3, axis=axis)
    g.call("gradient", x, [0, 1, 4, 9, 16.0], axis=axis)
g.call("gradient", x, 1, [0, 1, 4, 9, 16], [0.0, 1, 3])
g.call("gradient", x, 1, [0, 1, 4, 9, 16], [0.0, 1, 3], edge_order=2)
g.call("gradient", x, 1, [0, 1, 4, 9], [0.0, 1, 3])
g.call("gradient", x, 1, [[0, 1], [4, 9]], [0.0, 1, 3])
for y in ([1, 2, 4], [1], [1, 2], [], 5, [[1, 2], [3, 5]], [[1], [2]], [1.5, 2, nan, inf], [True, False, True], np.zeros((0, 3)), np.zeros((3, 0))):
    for order in (1, 2):
        g.call("gradient", y, edge_order=order)
        g.call("gradient", y, 0.5, edge_order=order)
g.call("gradient", np.array(["1910-08-16", "1910-08-11", "1910-08-10", "1910-08-12", "1910-10-12", "1910-12-12", "1912-12-12"], "M8[D]"), edge_order=2)
g.call("gradient", np.array([5, 2, 9], "M8[s]"), np.timedelta64(2, "s"))
g.call("gradient", np.array([5, 2, 9], "m8[s]"), np.timedelta64(2, "s"))
for scale in (1e200, 1e-200, 1e308, 5e-324):
    x = np.array([1, 2, 4, 7, 11.0]) * scale
    for order in (1, 2):
        g.call("gradient", x, edge_order=order)
        g.call("gradient", x, 1e-200, edge_order=order)
        g.call("gradient", np.arange(5.0) ** 2, x, edge_order=order)
g.call("gradient", np.array([1, 2, 4], "f4"), np.float32(1e-40), edge_order=2)
g.call("gradient", np.array([1, 2, 4], "f4"), np.float32(3e38), edge_order=2)

# --- trapezoid ----------------------------------------------------------------------------

for dtype in NUMBERS + SWAPPED + OTHERS:
    if dtype.char in "gG":
        continue  # The product with 1.0 is a double where long doubles are doubles.
    y = values(dtype, (3, 4))
    for a in layouts(y):
        g.call("trapezoid", a)
        g.call("trapezoid", a, axis=0)
    g.call("trapezoid", y, x=[0, 1, 3, 4])
    g.call("trapezoid", y, x=np.array([0, 1, 3], "f4"), axis=0)
    g.call("trapezoid", y, x=y)
    g.call("trapezoid", y, dx=2)
    g.call("trapezoid", y, dx=0.3)
    g.call("trapezoid", y, dx=np.float32(0.3))
y = values("f8", (2, 3, 4))
for axis in (0, 1, 2, -1, -2, -3, 3, -4, None):
    g.call("trapezoid", y, axis=axis)
    for x in ([1.0, 2, 4, 8], [1.0, 2, 4], [1.0, 5], [], np.array(2.0), np.arange(24.0).reshape(2, 3, 4) ** 2, np.arange(4.0)[None, :], np.arange(12.0).reshape(3, 4)):
        g.call("trapezoid", y, x, axis=axis)
for y in ([1, 2, 3], [], [5], 5, [[1, 2], [3, 4]], np.zeros((0, 3)), np.zeros((3, 0))):
    g.call("trapezoid", y)
    g.call("trapezoid", y, dx=np.array([1.0, 2.0]))
    g.call("trapezoid", y, [4, 6, 8])
g.call("trapezoid", [1, 2, 3], np.array(["2000", "2001", "2003"], "M8[Y]"))

# --- unwrap -------------------------------------------------------------------------------

for dtype in NUMBERS + SWAPPED + OTHERS:
    x = values(dtype, (3, 5))
    for a in layouts(x):
        g.call("unwrap", a)
        g.call("unwrap", a, period=4)
        g.call("unwrap", a, axis=0, period=7)
    for period in (1, 3, 5, 6, 255, 4.0, 2.5, np.int16(6), np.float32(5), np.uint8(6), -4, 1000):
        g.call("unwrap", x, period=period)
        g.call("unwrap", x, discont=2, period=period)
        g.call("unwrap", x, discont=20.0, period=period)
for period in (360, 360.0, 100):
    x = np.arange(0, 2000, 45) % period
    g.call("unwrap", x, period=period)
    g.call("unwrap", (x + 0.5).astype("f4"), period=period)
    g.call("unwrap", x[::-1], period=period)
    for discont in (0, 10, 50, 180, 300, 1e9):
        g.call("unwrap", x, discont=discont, period=period)
x = np.arange(0, 30, 0.7) % (2 * np.pi)
g.call("unwrap", x)
g.call("unwrap", -x)
g.call("unwrap", np.pi * np.arange(6))
g.call("unwrap", [0.0, np.pi, 0.0, -np.pi, 2 * np.pi, nan, 1, inf, 2])
for x in ([], [1], 5, [[1, 2, 30]], [0, 0 + 2 * np.pi], [0, 1, 2, -1, 0], (1, 9)):
    for axis in (-1, 0, 1, None):
        g.call("unwrap", x, axis=axis, period=4)
g.call("unwrap", [0, 5, 1], period=0)
g.call("unwrap", [0, 5, 1.0], period=0)
g.call("unwrap", [0, 5, 1.0], period=0.0)
g.call("unwrap", np.array([1, 1 + 256 % 256, 255, 2], "u1"), period=255)

# --- angle, sinc, i0, windows -------------------------------------------------------------

for dtype in NUMBERS + SWAPPED + OTHERS:
    for x in (special(dtype) if dtype.names is None else values(dtype, 3), values(dtype, (2, 3))):
        for name in ("angle", "sinc", "i0"):
            g.call(name, x)
        g.call("angle", x, deg=True)
    if dtype.names is None:
        g.call("angle", values(dtype, ()), True)
        g.call("sinc", values(dtype, ()))
        g.call("i0", values(dtype, ()))
    for a in layouts(values(dtype, (2, 3))):
        g.call("sinc", a)
        g.call("i0", a)
        g.call("angle", a)
for x in (0, 1, -1.5, 1j, -1 - 1j, True, [], [[1, 2]], [1 + 1j, -2], 8, 8.0, np.nextafter(8, 9), 0.0, -0.0, 700.0, 720.0, 1e300):
    for name in ("angle", "sinc", "i0"):
        g.call(name, x)
    g.call("angle", x, True)
for dtype in "efd":
    x = np.concatenate([np.linspace(-9, 9, 37), rng.normal(size=60) * 20, rng.random(30) * 1e-3]).astype(dtype)
    g.call("sinc", x)
    g.call("i0", x)
    g.call("angle", x[:60] + 1j * x[60:120])
    g.call("angle", x[:60] + 1j * x[60:120], True)

COUNTS = [0, 1, 2, 3, 4, 5, 10, 11, 32, -1, 0.5, 1.5, 4.5, 5.0, nan, inf, True]
COUNTS += [np.dtype(c).type(n) for c in "?bBhHiIlLefd" for n in (0, 1, 6)] + [np.array(5, "g"), np.float32(6.5), np.array(7), "abc", "3", 1j, [4], [], [3, 4], None]
for name in ("bartlett", "blackman", "hamming", "hanning"):
    for m in COUNTS:
        g.call(name, m)
for m in COUNTS:
    for beta in (0, 14, 8.6, -3.5):
        g.call("kaiser", m, beta)
for beta in (np.float32(5), np.float16(5), nan, inf, 700, 1000, 1j, "a", [1, 2], np.array(3), np.array(2, "g"), True):
    g.call("kaiser", 5, beta)
    g.call("kaiser", 1, beta)

# --- fix, isposinf, isneginf --------------------------------------------------------------

for dtype in NUMBERS + SWAPPED + OTHERS:
    x = special(dtype)[:12] if dtype.names is None else values(dtype, 3)
    for name in ("fix", "isposinf", "isneginf"):
        if dtype.char == "G" and name != "fix":
            continue  # The message names complex256.
        g.call(name, x)
        g.call(name, values(dtype, ()) if dtype.names is None else x[0])
        for out in (np.zeros(x.shape, bool), np.zeros(x.shape), np.zeros(x.shape, "i4"), np.zeros(2)):
            g.call(name, x, out, mutates=1)
            g.call(name, x, out=out, mutates="out")
for x in (0, -1.5, inf, -inf, nan, 1j, [inf, -inf], [[2.1, -2.9]], [], "a", True):
    for name in ("fix", "isposinf", "isneginf"):
        g.call(name, x)
for a in layouts(np.array([[inf, -inf, nan], [2.5, -2.5, -0.0]])):
    for name in ("fix", "isposinf", "isneginf"):
        g.call(name, a)
for period in (2**62 + 1, 2**70, 2**1023, 2**1100, -(2**1100)):
    for x in ([1, 2, 3], [1.5, 2]):
        g.call("unwrap", x, period=period)
if __name__ == "__main__":
    g.save()

# --- select and piecewise -----------------------------------------------------------------

g = Cases("lib", "pieces", duplicates="skip")
rng = g.rng
T, F = True, False
FUNCTIONS = {
    "negative": lambda x: -x,
    "double": lambda x: x * 2,
    "square": lambda x: x * x,
    "sum": lambda x: x.sum(),
    "first": lambda x: x[:1],
    "two": lambda x: np.arange(2),
    "half": lambda x: x / 2,
}


def piecewise(x, condlist, funclist):
    return np.piecewise(x, condlist, [FUNCTIONS[f[1:]] if type(f) is str and f[:1] == "@" else f for f in funclist])


# numpy/lib/tests/test_function_base.py, TestPiecewise
for x, conditions, pieces in (
    ([0, 0], [T, F], [1]),
    ([0, 0], [[T, F]], [1]),
    ([0, 0], np.array([T, F]), [1]),
    ([0, 0], np.array([1, 0]), [1]),
    ([0, 0], [np.array([1, 0])], [1]),
    ([0, 0], [T, F], [3, 4]),
    ([0, 0], [[F, T], [T, F]], [3, 4]),
    ([1, 2], [[T, F], [F, T]], [3, 4]),
    ([1, 2], [[T, F], [F, T]], [3, 4, 5]),
    ([1, 2], [[T, F], [F, T]], ["@negative", "@double"]),
    ([1, 2], [], [1]),
    ([1, 2], [], []),
    ([0, 0], [T, F], ["@negative"]),
    ([0, 0], [T, F], [1, 2, 3]),
    ([0, 0], [T, F], []),
    ([0, 0], [[T, F]], [1, 2, 3]),
    (np.array(3), np.array(3) > 3, [4, 0]),
    (np.array(3), np.array(3) > 1, [4, 0]),
    (np.array(3), [T], ["@double"]),
    (np.array(3), T, [4]),
    (np.array(3), [[T], [F]], [4, 5]),
    (5, [[T], [F]], [1, 0]),
    (5, [T, F], [1, 0]),
    (5, [T, F], [1, 0, 9]),
    (5, [F, F], [1, 0, 9]),
    (5, [F], [1, 9]),
    (3, [F, F], [4, 2]),
    (np.array(2), [np.array(2) <= 3, np.array(2) > 3], [T, F]),
    (np.array(2), [False, [True]], [1, 2]),
    ([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], [[T, T, T, F, F, F], [F, F, F, T, T, T]], ["@negative", "@square"]),
    ([[-1, 2.0, 5]], [[[T, F, T]], [[F, T, F]]], [[-1], ["@sum"][0]]),
    (np.array([[-1.0, -2, -3], [4, 5, 6]]), [np.array([[-1.0, -2, -3], [4, 5, 6]]) < 0, np.array([[-1.0, -2, -3], [4, 5, 6]]) >= 2], [[-1.0, -3, -4], "@sum"]),
    (np.array([[-1.0, -2, -3], [4, 5, 6]]), [np.array([T, F, T])], [7]),
    (np.array([[-1.0, -2, -3], [4, 5, 6]]), [np.array([T, F])], [7]),
    ([1.5, 2.5], [[T, T]], ["@two"]),
    ([1.5, 2.5, 3], [[T, T, T]], ["@two"]),
    ([1.5, 2.5, 3], [[T, T, T]], ["@first"]),
    ([1, 2, 3], [[T, F, T]], ["@half"]),
    ([1, 2, 3], [[T, F, T]], [2.5]),
    ([1, 2, 3], [[T, F, T]], [nan]),
    ([1, 2, 3], [[T, F, T]], [1j]),
    ([1.0, 2, 3], [[T, F, T]], [1j]),
    ([1.0, 2, 3], [[F, F, F]], ["@two"]),
    ([1.0, 2, 3], [[F, F, F]], [[1, 2]]),
    ([], [[]], [1]),
    ([], [], [1]),
    ([1, 2], [["", "a"]], [1]),
    ([1, 2], [["1", "0"]], [1]),
    ([1, 2], [[0.5, 0]], [1]),
    ([1, 2], (np.array([T, F]), np.array([F, T])), [1, 2]),
    ([1, 2], (T, F), [1]),
    ([1, 2], (np.bool_(T), np.bool_(F)), [1]),
    ([1, 2], [np.bool_(T), np.bool_(F)], [1]),
    ([1, 2], T, [1]),
    ([1, 2], [[T, F], [T]], [1, 2]),
    ([1, 2], [np.array(T), np.array(F)], [1]),
    ([1, 2], [np.array(T), np.array(F)], [1, 2]),
    ([1, 2], np.zeros((0, 2), bool), [5]),
    ([1, 2], np.zeros(0, bool), [5]),
    ([1, 2], np.zeros((2, 2), bool), [5, 6, 7]),
    ([1, 2], np.ones((2, 1, 2), bool), [5, 6, 7]),
    ([1, 2], np.ones((2, 3), bool), [5, 6, 7]),
    (np.array([1, 2], "u1"), [[T, F]], [300]),
    (np.array([1, 2], "u1"), [[T, F]], [np.int64(300)]),
    (np.array(["a", "b"]), [[T, F]], ["xyz"]),
    (np.array(["2000", "2001"], "M8[Y]"), [[T, F]], [np.datetime64("1999")]),
    ([1, 2], ["ab"], [1]),
    ([1, 2], [None], [1]),
):
    g.call("piecewise", x, conditions, pieces, fn=piecewise)
for dtype in NUMBERS + SWAPPED:
    x = values(dtype, (3, 4))
    for a in layouts(x):
        m = values("?", (3, 4))
        g.call("piecewise", a, [m, ~m], ["@double", 1], fn=piecewise)
        g.call("piecewise", a, m[None], [0, "@sum"], fn=piecewise)
objects = np.array([1, 2.5, 2**70], object)
for value in (np.float32(0.3), np.int8(2), np.complex64(1 + 2j), np.bool(True), np.float64(0.1), 7):
    g.call("piecewise", objects, [np.array([True, False, True])], [value, "@negative"], fn=piecewise)

A, B = np.array([1, 2, 3]), np.array([4.0, 5, 6])
C = [np.array([F, T, F]), np.array([T, T, F])]
for conditions, choices, default in (
    (C, [A, B], 0),
    (C, [A, B], 7.5),
    (C, [A, A], 0),
    (C, [A, A], 2.5),
    (C, [A, A], nan),
    (C, [A, A], 1j),
    (C, [A, A], 300),
    (C, [A.astype("i1"), A.astype("i1")], 5),
    (C, [A.astype("i1"), A.astype("i1")], 300),
    (C, [A.astype("i1"), A.astype("i1")], -1),
    (C, [A.astype("u1"), A.astype("u1")], -1),
    (C, [A.astype("i1"), A.astype("i1")], np.int16(5)),
    (C, [A.astype("f4"), 2], 0.5),
    (C, [A.astype("f4"), 2.5], np.float64(0.5)),
    (C, [A.astype("u1"), 300], 0),
    (C, [1, 2], 3),
    (C, [1, 2.5], 3),
    (C, [1, 2j], 3),
    (C, [np.array(1), np.array(2)], np.array(3)),
    (C, [np.array([1]), np.array([[2], [3]])], 3),
    (C, [A], 0),
    ([], [], 0),
    ([], [], 3.0),
    (C, [["a", "b", "c"], ["x"]], "none"),
    (C, [["a", "b", "c"], ["x"]], 0),
    (C, [np.array(["a", "b", "c"]), A], 0),
    (C, [A, A], np.array([7, 8, 9])),
    (C, [A, A], np.array([[7], [8]])),
    (C, [A, A], np.array([7, 8])),
    ([C[0], T], [A, B], 0),
    ([T, F], [A, B], 0),
    ([F, F], [A, B], 0),
    ([T, F], [1, 2], 0),
    ([np.array([F, T, F]), np.array([[T], [F]])], [A, B], 0),
    ([np.array([F, T]), np.array([T, F, T])], [A, B], 0),
    (C, [A, np.zeros((2, 3))], 9),
    (C, [A, np.zeros((2, 4))], 9),
    ([C[0].astype(int), C[1]], [A, B], 0),
    ([C[0], C[1].astype("u1")], [A, B], 0),
    ([C[0], 1], [A, B], 0),
    ([C[0], "a"], [A, B], 0),
    ([C[0], C[1].astype(object)], [A, B], 0),
    (np.array(C), np.array([A, A]), 0),
    (np.array(C), [A, B], 0),
    (np.array(T), [A], 0),
    (C, np.array(3), 0),
    (C, [np.array(["2000", "2001", "2002"], "M8[Y]"), np.array(["1999"], "M8[Y]")], np.datetime64("NaT")),
    (C, [np.array(["2000", "2001", "2002"], "M8[Y]"), np.array(["1999"], "M8[Y]")], 0),
    (C, [np.array([1, 2, 3], "m8[s]"), np.array([5], "m8[m]")], np.timedelta64(0, "s")),
    (C, [A.astype(object), B], 0),
    (C, [np.array([(1, 2.0)] * 3, "i4,f8"), np.array([(3, 4.0)] * 3, "i4,f8")], 0),
    ([np.zeros((0, 3), bool)], [A], 0),
    ([np.zeros(0, bool)], [np.zeros(0)], 0),
    ([np.array(T)], [5], 0),
    ([np.array(F)], [5], 7),
    ([T], [A], 0),
):
    g.call("select", conditions, choices, default)
    if type(default) is int and default == 0:
        g.call("select", conditions, choices)
for i in range(120):
    n = int(rng.integers(1, 4))
    shape = [(2, 3), (3,), (2, 1), ()]
    masks = [np.asarray(rng.random(shape[int(rng.integers(0, 4))]) < 0.4) for _ in range(n)]
    choices = [random_view(rng, NUMBERS[int(rng.integers(0, len(NUMBERS)))], 2) if i % 4 == 0 else values(NUMBERS[int(rng.integers(0, len(NUMBERS)))], shape[int(rng.integers(0, 4))], j * 5) for j in range(n)]
    if any(np.asarray(c).dtype.char in "gG" for c in choices):
        continue  # The common dtype is another one where long doubles are doubles.
    g.call("select", masks, choices, [0, 1, 2.5, 1j, -1][int(rng.integers(0, 5))])
for dtype in NUMBERS + SWAPPED:
    for a in layouts(values(dtype, (3, 4))):
        m = values("?", (3, 4))
        g.call("select", [m, a.T.T > 3], [a, a[::-1]], -0.0)
if __name__ == "__main__":
    g.save()
