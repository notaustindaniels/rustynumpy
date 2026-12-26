"""Golden cases for crates/core/src/raw: np.bincount, np.digitize, _monotonicity, np.base_repr
and np.binary_repr.

  raw_count          everything but
  raw_count_objects  np.digitize of dates and bytes among numbers, and integers that no dtype can
                     hold: these become Python objects
"""

import golden
import numpy as np
from golden import Golden, layouts, special
from numpy._core.multiarray import _monotonicity

g = Golden("core", "raw_count", duplicates="skip")
objects = Golden("core", "raw_count_objects")
rng = g.rng
NUMBERS = golden.ALL_NUMERIC + golden.LONGLONGS + golden.LONGDOUBLES
OTHERS = golden.DATETIMES + golden.TIMEDELTAS + golden.STRINGS + [np.dtype("V6")]
SWAPPED = [np.dtype(c).newbyteorder(">") for c in "hIqd"]


def record(*args, **kw):
    """Record a call, with the names that longdouble dtypes have in the port."""
    before = len(g.lines)
    g.case(*args, **kw)
    if len(g.lines) > before:
        g.lines[-1] = g.lines[-1].replace("float128", "float64").replace("complex256", "complex128")


def count(*args, **kw):
    record("bincount", np.bincount, *args, **kw)


for dtype in NUMBERS + SWAPPED + OTHERS + golden.STRUCTURED:
    a = np.zeros(6, dtype)
    if dtype.kind in "buifc":
        a[:] = [0, 1, 1, 0, 1, 1]
    count(a)
    count(a[:0])
    count(a, a)
    count([1, 1, 0, 2, 0, 3], a)
    count(a.reshape(2, 3))
    count(a[0:1].reshape(()))
    count(a.reshape(2, 3), minlength=-1)
for n in (0, 1, 2, 3, 100, 1000):
    a = rng.integers(0, 40, n)
    w = rng.normal(size=n) * 10.0 ** rng.integers(-10, 10, n)
    for minlength in (0, 1, 17, 60):
        count(a, minlength=minlength)
        count(a, weights=w, minlength=minlength)
a = rng.integers(0, 6, 20)
for x in layouts(a):
    count(x)
    count(x, weights=None)
for w in layouts(rng.normal(size=20)):
    count(a, w)
for w in ([np.nan] * 3, [np.inf, -np.inf, 1.0], [1e308, 1e308, 1e308], [-0.0, -0.0, -0.0]):
    count([1, 1, 1], np.array(w))
    count([0, 1, 1], np.array(w))
count(a, rng.integers(0, 9, 19))
count(a, rng.integers(0, 9, 21))
count(a[:0], rng.integers(0, 9, 3))
count(a[:0], rng.integers(0, 9, 3), minlength=4)
count(a, rng.normal(size=(2, 10)))
count(a, np.array(1.0))
count(a, minlength=-1)
count(np.array([1, -1]))
count(np.array([-(2**63)]))
count(np.array([2**64 - 1, 1], "u8"))
count(np.array([2**63], "u8"))
count(np.array([2**62]))
count(np.array([2**45]))
count(np.array([1]), minlength=2**62)
count(np.array([], "i8"), minlength=2**62)
for x in ([], [1, 2, 2], [True, False], [0.5, 1.5], [1.0], [[1, 2], [3, 4]], [[]], 3, 0.5, "1", ["1"]):
    count(x)
count(["a", "bc"])


# --- digitize and _monotonicity ---


def digitize(*args, **kw):
    record("digitize", np.digitize, *args, **kw)


def monotonic(x):
    record("monotonicity", _monotonicity, x)


UP = np.array([0.0, 1.0, 1.0, 2.5, 4.0, 10.0])
x = np.array([-1, 0, 0.5, 1, 2.5, 3, 10, 11, np.nan, np.inf, -np.inf])
for right in (False, True):
    for bins in (UP, UP[::-1], UP[:1], UP[1:3], UP[:0], np.append(UP, np.nan), np.array([np.nan])):
        digitize(x, bins, right=right)
        digitize(x.reshape(11, 1), bins, right)
    for b in [*layouts(UP), *layouts(UP[::-1])]:
        digitize(x, b, right)
    for v in layouts(x[:10].reshape(2, 5)):
        digitize(v, UP, right)
        digitize(v, UP[::-1], right)
    for n, m in ((0, 5), (5, 0), (30, 30), (5, 100), (100, 5)):
        bins = np.sort(rng.integers(0, 50, m))
        v = rng.integers(-3, 54, n)
        digitize(v, bins, right)
        digitize(v, bins[::-1], right)
        digitize(v.astype("f4"), bins, right)
    digitize(3, [1, 2, 3], right)
    digitize(2.5, UP, right)
    # Numbers that are equal as float64, but not as int64.
    digitize(np.array([2**53 + 1, 2**53 + 2]), np.array([2**53, 2**53 + 1, 2**53 + 2]), right)
    digitize(np.array([2**53 + 1]), np.array([2**53 + 2, 2**53 + 1, 2**53]), right)
for dtype in NUMBERS + SWAPPED + OTHERS + [np.dtype("O")]:
    small = np.array([0, 1, 1], dtype) if dtype.kind in "buifcO" else np.zeros(3, dtype)
    if dtype.kind != "O":
        # Dates and numbers are compared as objects.
        if dtype.kind in "MmV":
            objects.case("digitize", np.digitize, small, UP)
        else:
            digitize(small, UP)
        monotonic(small)
        monotonic(small[::-1])
    if dtype.kind not in "OcSU":
        digitize(UP, small)
digitize(np.ones((2, 2), complex), [3, 1, 2])
for bins in ([1, 3, 2], [3, 1, 2], [1, 1, 3, 2], [2, 2, 1, 3], [0, 1j]):
    digitize([1.0], bins)
digitize([1.0], np.ones((2, 2)))
digitize([1.0], np.array(1.0))
digitize([1.0], 1.0)

nan, inf = np.nan, np.inf
for v in (
    [], [1], [nan], [1, 1], [1, 1, 1], [1, 2], [2, 1], [1, 1, 2], [2, 2, 1], [1, 2, 2, 3],
    [3, 2, 2, 1], [1, 2, 1], [2, 1, 2], [1, 1, 2, 1], [2, 2, 1, 2], [nan, 1], [1, nan], [1, nan, 0],
    [1, nan, 2], [nan, nan], [nan, 1, 2], [nan, 2, 1], [0, 1, nan, 0], [1, 0, nan, 1], [1, 2, nan, 1, 0],
    [-inf, 0, inf], [inf, 0, -inf], [inf, inf], [0.0, -0.0], [-0.0, 0.0, 1], [[1, 2]], [[1], [2]], 1, [[]],
    ["1"], ["2", "1"], ["x"], [1j], [2, 1.0, True],
):  # fmt: skip
    monotonic(v)
for a in layouts(np.arange(7.0)):
    monotonic(a)
monotonic(np.ones((2, 2)))
monotonic(np.ones((2, 2), complex))
monotonic(np.array(1.0))
monotonic(np.array([2**53, 2**53 + 1, 2**53]))

# --- base_repr and binary_repr ---


def base(*args, **kw):
    g.case("base_repr", np.base_repr, *args, **kw)


def binary(*args, **kw):
    g.case("binary_repr", np.binary_repr, *args, **kw)


VALUES = [0, 1, 2, 3, 5, 7, 8, 10, 12, 35, 36, 37, 127, 128, 255, 256, 12345, 2**31 - 1, 2**31]
VALUES += [2**63 - 1, 2**63, 2**64 - 1, 2**64, 10**30, 2**200 + 1]
VALUES += [-v for v in VALUES if v]
for v in VALUES:
    base(v)
    for b in (2, 3, 7, 10, 16, 35, 36):
        base(v, b)
    base(v, base=16, padding=3)
    base(v, padding=1)
    base(v, 5, padding=-2)
    binary(v)
    bits = v.bit_length()
    for width in (None, 0, -5, 1, bits - 1, bits, bits + 1, bits + 9, 64):
        binary(v, width)
for b in (-1, 0, 1, 37, 100, 2**40):
    base(5, b)
for v in (np.int8(-128), np.uint8(200), np.int16(-7), np.uint64(2**64 - 1), np.int64(-(2**63)), True):
    base(v, 16)
    binary(v)
    binary(v, 70)
for width in range(1, 12):
    for v in (-1, -2, -4, -5, -8, -127, -128, -129, 11):
        binary(v, width=width)
for v in special("i8"):
    base(int(v), 13)
g.save()

for v in ([2**64], [1, -(2**70)]):
    for minlength in (0, -1):
        objects.case("bincount", np.bincount, v, minlength=minlength)
    objects.case("digitize", np.digitize, v, UP)
    objects.case("digitize", np.digitize, v, UP[::-1])
    objects.case("digitize", np.digitize, UP, v)
    objects.case("monotonicity", _monotonicity, v)
    objects.case("packbits", np.packbits, v)
    objects.case("unpackbits", np.unpackbits, v)
objects.save()
