"""Golden cases for `ufunc.at`. Those of ufuncs whose loops belong to other packages have
the package in front of the name."""

import golden
from golden import *  # must come before numpy
import warnings

import numpy as np
from random_index import VALUES, compatible, pick, random_index, relayout, values

S = np.s_


class Cases(Golden):
    package = ""

    def at(self, ufunc, a, index, *b, errors=None):
        name = self.package + ufunc.__name__
        only = index[0] if isinstance(index, tuple) and len(index) == 1 else index
        if a.ndim == 1 and b and isinstance(only, (list, np.ndarray)) and np.ndim(only) > 1:
            if np.ndim(b[0]) == 1 and np.size(b[0]) > 1:
                return None  # NumPy reads from behind the end of `b`
        with warnings.catch_warnings(action="ignore"), np.errstate(all="ignore"):
            try:
                ufunc.at(a.copy(), index, *b)
            except ValueError as e:
                if "cannot reshape" in str(e):
                    return None  # NumPy reads dimensions that `b` does not have
            except Exception:
                pass
        try:
            if errors is None:
                return self.case(name, ufunc.at, a, index, *b, mutates=0)

            def call(*args):
                with np.errstate(all=errors):
                    return ufunc.at(*args)

            return self.case(f"{name} {errors}", call, a, index, *b, mutates=0)
        except golden.Unencodable as e:
            assert "long" in str(e), e


def operand(rng, dtype, shape, start=1):
    """Values in any layout that may be written to."""
    a = relayout(rng, values(dtype, shape, start))
    if not a.flags.writeable:
        a = a.copy()
    # Several elements at the same place would show the order of the operations.
    return a.copy() if 0 in a.strides else a


def random_cases(g, ufuncs, types, count):
    rng = g.rng
    for _ in range(count):
        shape = tuple(int(n) for n in rng.integers(1, 5, rng.integers(0, 4)))
        if rng.integers(0, 20) == 0:
            shape += (0,)
        ufunc, dtype = pick(rng, ufuncs), pick(rng, types)
        index = random_index(rng, shape, fancy=0.6, errors=0.01)
        try:
            found = np.empty(shape)[index].shape
        except IndexError:
            found = ()
        if np.prod(found, dtype=float) > 100:
            continue
        other = pick(rng, types) if rng.integers(0, 4) == 0 else dtype
        found = compatible(rng, found) if rng.integers(0, 40) or not found else (7,)
        args = [operand(rng, other, found, 3)] if ufunc.nin == 2 else []
        g.at(ufunc, operand(rng, dtype, shape), index, *args)


def plain_cases(g, ufuncs, types):
    """Every dtype with every kind of loop: without and with conversions, a subspace, or
    several index arrays."""
    index = np.array([5, 0, -1, 5, 5, 2])
    for ufunc in ufuncs:
        for dtype in types:
            line, grid = values(dtype, 6), values(dtype, (3, 4))
            b = [values(dtype, 6, 3)] if ufunc.nin == 2 else []
            one = [x[:1] for x in b]
            g.at(ufunc, line.copy(), index, *b)
            g.at(ufunc, line.copy(), index, *[x[0] for x in one])
            g.at(ufunc, line.copy(), index.reshape(2, 3), *[x.reshape(2, 3) for x in b])
            g.at(ufunc, np.repeat(line, 2)[::2], index.astype("i2"), *[x[::-1] for x in b])
            g.at(ufunc, grid.copy(), [2, 0, 2], *[values(dtype, (3, 4), 2) for _ in b])
            g.at(ufunc, grid.copy("F"), S[:, [2, 0, 2]], *[values(dtype, (3, 1), 2) for _ in b])
            g.at(ufunc, grid.copy(), ([2, 0, 2], [1, 1, 1]), *one)
            g.at(ufunc, grid.copy(), S[1:, 2], *one)
            g.at(ufunc, line.copy(), line > line[2] if dtype.kind in "biufcM" else [True] * 6, *one)
            for x in layouts(line, only=["unaligned", "byteswapped"]):
                g.at(ufunc, x, index, *b)
                if b:
                    g.at(ufunc, line.copy(), index, x)


g = Cases("core", "ufunc_at", duplicates="skip")
rng = g.rng
LOOPS = [np.add, np.subtract, np.multiply]
plain_cases(g, LOOPS, VALUES)
random_cases(g, LOOPS, VALUES, 1200)
for dtype in VALUES:
    for other in VALUES + [np.dtype("S1"), np.dtype("i4,i4")]:
        g.at(np.add, values(dtype, 4), np.array([3, 3, -1, 0]), values(other, 4, 5))
        if other == "S1" and dtype.kind in "iu":
            continue  # repeats strings
        g.at(np.multiply, values(dtype, 4), np.array([3, 3, -1, 0]), values(other, 1, 5))
    for number in (1, 2.5, 1j, True, -1, 300, 2**40, 2**63):
        g.at(np.add, values(dtype, 4), [3, 3, 0], number)
        g.at(np.subtract, values(dtype, (2, 2)), ([1, 0, 1], 1), number)
# Floating point errors: which are reported, and under which name.
for dtype in "efdFD":
    huge = np.finfo(dtype).max
    for errors in (None, "raise", "ignore"):
        for b in (huge, -huge, np.inf, np.nan):
            b = np.array([1, b, b], dtype)
            g.at(np.add, np.array([1, huge, np.inf], dtype), [0, 1, 1], b, errors=errors)
            g.at(np.subtract, np.array([1, huge, np.inf], dtype), [0, 1, 2], b, errors=errors)
            g.at(np.multiply, np.array([1, huge, 0], dtype), [0, 1, 2], b, errors=errors)
            g.at(np.multiply, np.array([[1, huge, 0]], dtype), ([0, 0, 0], [0, 1, 2]), b, errors=errors)
            g.at(np.add, np.array([[1, huge, np.inf]], dtype), 0, b, errors=errors)
            g.at(np.add, np.array([1, huge, np.inf], dtype)[::-1], slice(None), b, errors=errors)
            g.at(np.add, np.array([1, 2, 3], "i4"), [0, 1, 1], b, errors=errors)
            g.at(np.add, np.array([1, 2, 3], "f4"), [0, 1, 1], b, errors=errors)
            g.at(np.multiply, np.array([1, 2, 3], ">f8"), [0, 1, 1], b, errors=errors)
# Operands that share memory.
for ufunc in LOOPS:
    a = np.arange(1, 10)
    g.at(ufunc, a, a[2::-1], 2)
    g.at(ufunc, a, a[5:2:-1], a[3:6])
    g.at(ufunc, a, [0, 1, 2, 3], a[:4])
    g.at(ufunc, a, [1, 2, 3, 4], a[:4])
    g.at(ufunc, a, slice(1, None), a[:-1])
    g.at(ufunc, a.reshape(3, 3), S[:, [0, 1, 1]], a.reshape(3, 3).T)
    g.at(ufunc, a, S[...], a)
    g.at(ufunc, a, a > 4, a[:5])
# Forms of the arguments, and what is wrong with them.
for a in (np.arange(6), np.arange(6.0).reshape(2, 3), np.array(5), np.zeros((0, 3))):
    for index in (
        0, -1, 1, 6, [0, 1], [], (), ..., None, slice(None), slice(4, None), True, False, (0, 0), (0, 0, 0), ([0, 1], [1, 1]),
        [[0, 1], [1, 1]], [True, False], np.zeros((0,), int), np.array(0), [0, 7], ([0, 1], [0, 1, 1]), (..., ...),
        [True, False, True, False, False, True], (slice(None), [1, 1]), (None, [1, 1]), np.array([1, 1], "u8"),
    ):
        for b in (1, [1, 2], [[1], [2]], [1, 2, 3], [], np.ones((1, 1, 2)), np.ones((2, 3), "i2")):
            g.at(np.add, a.copy(), index, b)
g.at(np.add, np.arange(6), [2, 5, 3])
g.at(np.add, np.arange(6), [2, 5, 3], [[1, 2], 1])
g.at(np.add, np.array(["a", "b"]), [0, 1], [0, 1])
g.at(np.add, values("i4,i4", 3), [0, 1], values("i4,i4", 2))
g.at(np.multiply, values("i4,i4", 3), [0, 1], 2)
g.at(np.add, np.arange(3.0), [99], values("i4,i4", 2))
a = np.zeros(10000)
g.at(np.add, a, np.arange(30000) % 8191, np.ones(1))
g.at(np.add, a, np.arange(30000) % 8191, np.arange(30000, dtype="i4") % 13)
g.at(np.subtract, a.reshape(100, 100), (np.arange(9000) % 100, np.arange(9000) % 7), np.arange(9000) % 11)
# From NumPy's tests: positions and values that are converted block by block, overlaps.
b = np.zeros(8195)
b[[0, 1]] = 10, 5
b[8192:] = 100
g.at(np.add, np.zeros(1), np.zeros(8195, "i2"), b)
g.at(np.add, np.zeros(3), np.zeros(10000, "u1"), np.ones(10000))
g.at(np.add, np.zeros(3, "i2"), np.arange(9000) % 3 - 1, np.arange(9000, dtype="u1"))
a = np.arange(100, dtype="i2")
g.at(np.add, a, np.arange(0, 100, 2, "i2"), a[25:75])
g.at(np.add, a[::-1], a, a)
g.at(np.subtract, a, a, 1)
a = a.astype("i8")
g.at(np.add, a, a[::-1], a)
g.at(np.add, a, a[:50], a[25:75])
g.at(np.multiply, a, a % 100, a[:1])
g.at(np.add, np.arange(4)[:, None][:, 0:0], [0, 1], 3)
for index in ((S[:], S[:], [1, 2, 1]), (S[:], [1, 2, 1], S[:]), ([1, 2, 1], 0, S[:]), (S[:],) * 3):
    g.at(np.add, np.arange(27).reshape(3, 3, 3), index, np.array([100, 200, 300]))
g.save()

# --- ufuncs of other packages ---------------------------------------------------------------

g = Cases("core", "ufunc_at_late", duplicates="skip")
NUMBERS = [np.dtype(c) for c in "?bBiqQefdFD"]
for package, ufuncs in {
    "W-arith-a": [np.divide, np.floor_divide, np.remainder, np.negative, np.absolute, np.square, np.sign, np.reciprocal],
    "W-arith-b": [np.power, np.float_power, np.bitwise_or, np.bitwise_xor, np.invert, np.left_shift, np.gcd],
    "W-compare": [np.equal, np.less, np.maximum, np.minimum, np.fmax, np.fmin, np.logical_and, np.logical_not],
    "W-math": [np.sqrt, np.exp, np.arctan2, np.isnan, np.ldexp, np.hypot],
}.items():
    g.package = package + " "
    plain_cases(g, ufuncs, NUMBERS)
    random_cases(g, ufuncs, NUMBERS, 200)
g.package = "W-arith-a "
for dtype in "bBiqQefdFD":
    for errors in (None, "raise"):
        for ufunc in (np.divide, np.floor_divide, np.remainder):
            g.at(ufunc, np.array([1, 0, 5], dtype), [0, 1, 2, 2], np.array([0, 0, 2, 1], dtype), errors=errors)
            g.at(ufunc, np.array([[1, 0, 5]], dtype), S[0, [0, 1, 2, 2]], np.array([0, 0, 2, 1], dtype), errors=errors)
            g.at(ufunc, np.array([1, 0, 5], dtype), slice(None), np.array([0], "i1"), errors=errors)
g.at(np.divmod, np.arange(3), [0], 1)
g.at(np.negative, np.arange(6), [2, 5, 3], [1, 2, 3])
g.package = "W-linear "
g.at(np.matmul, np.eye(2), [0], np.ones(2))
g.package = "W-arith-b "
g.at(np.power, np.array([1, 2, 3, 4]), [1, 2, 3, 2], 3.5)
g.at(np.power, np.array([1, 2, 3, 4]), [1, 2, 3, 2], [2, 1, -1, 3])
g.at(np.power, np.array([1, 2, 3, 4], "i1"), [1, 2, 3, 2], np.array([-2, 1, -1, 3], "i1"))
g.at(np.power, np.array([[1, 2], [3, 4]]), [1, 0, 1], [[2, -1], [2, 3], [2, 2]])
g.package = "W-compare "
g.at(np.equal, np.arange(10), [0, 1], [0, 2])
g.at(np.equal, np.array([True, False]), [0, 1], [False, False])
for nan in (np.nan, 1.0):
    for ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
        for dtype in "efdFD":
            a = np.array([1, nan, -0.0, 0.0, 2], dtype)
            g.at(ufunc, a, np.arange(10) % 5, np.array([np.nan, 2, 0.0, -0.0, 3, 4, 1, -1, nan, nan], dtype))
            g.at(ufunc, a[::-1], np.arange(10) % 5, np.array([np.nan, 2, 0.0, -0.0, 3, 4, 1, -1, nan, nan], dtype))
for dtype, bits in ("f", 0x7F800001), ("d", 0x7FF0000000000001):
    a = np.zeros(4, f"u{np.dtype(dtype).itemsize}")
    a[1] = bits
    a = a.view(dtype)
    for ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
        # Signalling NaNs count, first in `a` and then in `b`.
        for index, b in ([1], [1.0]), ([0, 2], a[1::-1]), ([0, 2], a[:2]):
            g.at(ufunc, a, index, np.array(b, dtype))
            g.at(ufunc, a.reshape(2, 2), ([0] * len(b), index[:1]), np.array(b, dtype))
g.package = "W-datetime "
for dtype in VALUES:
    g.at(np.add, values(dtype, 4), np.array([3, 3, -1, 0]), values("M8[s]", 4, 5))
    g.at(np.multiply, values(dtype, 4), np.array([3, 3, -1, 0]), values("m8[s]", 1, 5))
for dtype in ("M8[s]", "m8[ms]", "m8"):
    x = values(dtype, 6)
    for ufunc in (np.add, np.subtract, np.maximum, np.fmin):
        for b in (values("m8[s]", 3), values("m8[us]", 1), values(dtype, 3, 4), np.arange(3), np.array(["NaT"] * 3, dtype)):
            g.at(ufunc, x.copy(), [0, 5, 5], b)
    for ufunc in (np.multiply, np.divide, np.floor_divide):
        for b in (2, 2.5, np.arange(3), values("m8[s]", 3)):
            g.at(ufunc, x.copy(), [0, 5, 5], b)
g.package = "F-object "
OBJECTS = [np.dtype("O"), np.dtype("i4"), np.dtype("f8")]
plain_cases(g, [np.add, np.multiply, np.maximum, np.power, np.negative], OBJECTS[:1])
random_cases(g, [np.add, np.subtract, np.maximum, np.negative], OBJECTS, 150)
mixed = np.array([1, 2.5, "a", None], object)
g.at(np.add, mixed.copy(), [0, 0, 1, 2], 1)
g.at(np.add, mixed.copy(), [0, 2, 2], np.array([1, "b", "c"], object))
g.at(np.add, mixed.copy(), [0, 0, 3, 1], 1)
g.at(np.add, np.zeros(3), [0, 1, 1], np.array([1, 2.5, 3], object))
g.at(np.add, np.zeros(3, "i4"), [0, 1, 1], np.array([1, 2**40, 3], object))
g.at(np.equal, mixed.copy(), [0, 1], 1)
g.at(np.equal, np.array(["a", "b"], "O"), [0], [0])
g.at(np.logical_or, mixed.copy(), [0, 1], 0)
g.package = "W-strings "
for dtype in VALUES:
    g.at(np.multiply, values(dtype, 4), np.array([3, 3, -1, 0]), values("S1", 1, 5))
for dtype in ("S3", "U3"):
    for b in (values(dtype, 3), values("S1", 1), values("U5", 3), "x", 5):
        for ufunc in (np.add, np.maximum, np.multiply, np.equal):
            g.at(ufunc, values(dtype, 5), [0, 4, 4], b)
g.package = "W-vstring "
strings = np.array(["a", "b", "a string that is not a short one", ""], StringDType())
for ufunc in (np.add, np.maximum, np.minimum, np.multiply, np.equal):
    for b in (strings[::-1], strings[1], "x", 2, strings.astype("U40")):
        g.at(ufunc, strings.copy(), [0, 3, 3, 1], b)
g.save()
