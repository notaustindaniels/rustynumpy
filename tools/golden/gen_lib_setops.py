"""Golden cases for the set operations of numpy.lib: unique, isin, union1d, ..."""

import golden
from golden import *  # must come before numpy
import numpy as np
from random_views import random_view

nan, inf = np.nan, np.inf
NUMBERS = "?bBhHiIlLqQefdgFDG"
TYPES = [np.dtype(c) for c in NUMBERS] + [np.dtype(c) for c in (">i2", ">u4", ">i8", ">f4", ">f8", ">c8", ">c16")]
TEXTS = [np.dtype(c) for c in ("S3", "U3", ">U2", "S1", "M8[s]", "m8[s]", ">M8[D]", "M8", "V3")]
RECORDS = [np.dtype("i4,f8"), np.dtype([("a", "u1"), ("b", "S2")]), np.dtype([("a", "f4"), ("b", "i2", (2,))])]


def hashes_swapped_complex(name, args, kwargs):
    """NumPy takes the bytes of swapped complex numbers for native ones when it looks for equal
    ones in its hash table, and loses numbers or finds them twice."""
    if all(x.dtype.kind != "c" or x.dtype.isnative for x in args if isinstance(x, np.ndarray)):
        return False
    if name == "unique":
        return kwargs.get("axis") is None and not any(v for k, v in kwargs.items() if k.startswith("return"))
    return name in ("unique_values", "union1d") or name != "isin" and not kwargs.get("assume_unique")


class Cases(Golden):
    def call(self, name, *args, fn=None, **kwargs):
        if hashes_swapped_complex(name, args, kwargs):
            return
        if kwargs.get("kind") == "table" and isinstance(args[1], np.ndarray) and args[1].dtype.kind in "iu" and args[1].size:
            y = args[1]
            if 2**20 < int(y.max()) - int(y.min()) <= np.iinfo(y.dtype).max and int(y.max()) - int(y.min()) < 2**40:
                return  # needs too much memory
        try:
            return self.case(name, fn or getattr(np, name), *args, **kwargs)
        except golden.Unencodable as e:
            assert "long" in str(e) or "cannot record" in str(e), e


def draw(rng, dtype, shape, high=6):
    """Random elements with many repetitions, special values among them."""
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=int))
    if dtype.names or dtype.char == "V":
        raw = rng.integers(0, 2, n * dtype.itemsize).astype("u1")
        if dtype.names:
            out = np.zeros(n, dtype)
            for name in dtype.names:
                field = dtype[name]
                out[name] = rng.integers(0, 2, (n, *field.shape)).astype(field.base)
            return out.reshape(shape)
        return raw.view(dtype).reshape(shape)
    if isinstance(dtype, StringDType):
        pool = ["", "a", "b", "ab", "x" * 20, "x" * 300, "é"]
        if hasattr(dtype, "na_object"):
            pool += [dtype.na_object]
        out = np.empty(n, dtype)
        for i, k in enumerate(rng.integers(0, len(pool), n)):
            out[i] = pool[k]
        return out.reshape(shape)
    if dtype.char == "O":
        out = np.empty(n, "O")
        for i, k in enumerate(rng.integers(0, high, n)):
            out[i] = [int(k), float(k)][int(rng.integers(0, 2))]
        return out.reshape(shape)
    pool = special(dtype)
    small = rng.integers(0, high, n)
    with np.errstate(all="ignore"):
        out = small.astype("i8").astype(dtype) if dtype.kind != "M" or np.datetime_data(dtype)[0] != "generic" else small.astype("m8").view("M8")
    pick = rng.random(n) < 0.3
    out[pick] = rng.choice(pool, int(pick.sum()))
    return out.reshape(shape)


# --- unique -------------------------------------------------------------------------------

g = Cases("lib", "unique", duplicates="skip")
rng = g.rng
FLAGS = [
    {},
    {"return_index": True},
    {"return_inverse": True},
    {"return_counts": True},
    {"return_index": True, "return_inverse": True},
    {"return_index": True, "return_counts": True},
    {"return_inverse": True, "return_counts": True},
    {"return_index": True, "return_inverse": True, "return_counts": True},
]


def all_flags(x, **kwargs):
    for flags in FLAGS:
        # Without return_index the inverse is well defined, although the sort is not stable.
        g.call("unique", x, **flags, **kwargs)


for dtype in TYPES + TEXTS + RECORDS + [np.dtype("O"), StringDType()]:
    for shape in ((0,), (1,), (9,), (30,), (3, 4), (2, 0)):
        x = draw(rng, dtype, shape)
        all_flags(x)
        all_flags(x, equal_nan=False)
        g.call("unique", x, sorted=False)
        g.call("unique", x, sorted=False, equal_nan=False)
    x = draw(rng, dtype, (6, 2), 2)
    x[3] = x[0]
    for axis in (0, 1, -1):
        for flags in (FLAGS[0], FLAGS[-1]):
            g.call("unique", x, axis=axis, **flags)
    for a in layouts(x, skip=("broadcast",)):
        g.call("unique", a, **FLAGS[-1])
        g.call("unique", a, sorted=False)
        g.call("unique", a, axis=0, **FLAGS[-1])
    for name in ("unique_all", "unique_counts", "unique_inverse", "unique_values"):
        for shape in ((), (0,), (7,), (3, 2)):
            g.call(name, draw(rng, dtype, shape))

# Missing strings, whose order without sorting depends on addresses.
for na in (nan, None, "missing"):
    dtype = StringDType(na_object=na)
    for shape in ((5,), (12,), (2, 3)):
        x = draw(rng, dtype, shape)
        all_flags(x)
        g.call("unique", x, sorted=False)

# The order of the hash table, around the numbers of elements where it grows.
for n in (1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 17, 18, 23, 24, 31, 60, 97, 100, 503, 505, 1000, 1023, 1024, 1025, 1031, 1032, 1033, 1100, 2179, 2180, 2200, 4703, 4704, 6000):
    g.call("unique_values", np.arange(n, dtype="i4" if n > 1031 else "i8"))
    if n < 1050:
        g.call("unique_values", rng.integers(-(2**31), 2**31, n).astype("i4"))
        g.call("unique_values", rng.integers(0, 256, n).astype("u1"))
    if n < 120:
        g.call("unique_values", rng.normal(size=n) + 1j * rng.integers(0, 2, n))
        g.call("unique_values", np.arange(n).astype("U"))
        g.call("unique_values", np.arange(n).astype("S"))
        g.call("unique_values", np.arange(n).astype("T"))
        g.call("unique_values", np.arange(n).astype("M8[h]"))
        g.call("unique_values", np.arange(n).astype(">i4"))
x = np.concatenate([np.arange(3000), np.arange(3000)[::-1]]).astype("i2")
g.call("unique_values", x)
g.call("unique_values", np.repeat(np.arange(700, dtype="u2"), 3))

# Many kinds of NaN and zero.
bits = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF8000000000001, 0x7FF0000000000001, 0x8000000000000000, 0], "u8")
for x in (bits.view("f8"), np.concatenate([bits.view("f8"), [1.0, inf, -inf, nan]]), np.array([nan, 1, 0.0, -0.0, nan, 1])):
    all_flags(x)
    all_flags(x, equal_nan=False)
    y = (x[:, None] + 1j * x[None, :5]).ravel() if False else np.empty((len(x), len(x)), "c16")
    if y.size:
        y.real, y.imag = x[:, None], x[None, :]
        for z in (y, y.astype("c8")):
            z = z[np.arange(len(x)) != 3][:, np.arange(len(x)) != 3]  # signals in comparisons
            all_flags(z)
            all_flags(z, equal_nan=False)
            g.call("unique", z, sorted=False)
            g.call("unique", z, sorted=False, equal_nan=False)
x = np.array([complex(nan, 1), complex(1, nan), complex(nan, nan), 0, complex(-0.0, 0.0), complex(0.0, -0.0), 1])
for flags in FLAGS:
    g.call("unique", x, **flags)
    g.call("unique", x, axis=0, **flags)
for x in (np.array(["NaT", "2000", "NaT", "1999"], "M8[D]"), np.array(["NaT", 1, "NaT", 1], "m8[D]"), np.array(["NaT"] * 3, "M8[D]")):
    all_flags(x)
    all_flags(x, equal_nan=False)
for x in (np.array([nan] * 3), np.array([[nan, 1], [nan, 1]]), np.full((2, 2), nan)):
    all_flags(x)
    for axis in (0, 1):
        for equal_nan in (True, False):
            g.call("unique", x, axis=axis, equal_nan=equal_nan, **FLAGS[-1])
            g.call("unique", x, axis=axis, equal_nan=equal_nan)

# Other arguments, axes and errors.
for x in (3, 2.5, True, "abc", b"ab", [3, 1, 3], [[1, 2], [1, 2]], [], [[]], ["b", "a", "b"], np.int8(3), np.array(5), (1, 2.5), [1j, 1j]):
    g.call("unique", x)
    g.call("unique", x, **FLAGS[-1])
    for axis in (0, 1, -1, -2):
        g.call("unique", x, axis=axis, **FLAGS[-1])
cube = rng.integers(0, 2, (3, 2, 4)).astype("i2")
cube[2] = cube[0]
for axis in (0, 1, 2, -1, -2, -3, 3, -4, None):
    for flags in FLAGS:
        g.call("unique", cube, axis=axis, **flags)
for shape in ((0, 3), (3, 0), (0, 0), (2, 0, 3), (0, 2, 2), (4, 1, 0)):
    for axis in (None, 0, 1, -1):
        for dtype in ("f8", "i2"):
            g.call("unique", np.zeros(shape, dtype), axis=axis, **FLAGS[-1])
            g.call("unique", np.zeros(shape, dtype), axis=axis)
g.call("unique", np.array([[1, 2], [1, 2]], object), axis=0)
g.call("unique", np.array([["a"], ["a"]], StringDType()), axis=0)
g.call("unique", np.array([[1, 0, 1], [0, 0, 0]], bool), axis=1)
g.call("unique", np.array([["a", "b"], ["a", "b"], ["b", "a"]]), axis=0)
for _ in range(120):
    dtype = TYPES[int(rng.integers(0, len(TYPES)))]
    x = random_view(rng, dtype, 3)
    flags = FLAGS[int(rng.integers(0, 8))]
    g.call("unique", x, axis=[None, None, 0, -1, 1][int(rng.integers(0, 5))], sorted=bool(rng.integers(0, 2)), **flags)
if __name__ == "__main__":
    g.save()

# --- the other operations -----------------------------------------------------------------

g = Cases("lib", "setops", duplicates="skip")
rng = g.rng
ALL = TYPES + TEXTS[:-1] + RECORDS[:1] + [np.dtype("O"), StringDType()]


def pairs():
    for dtype in ALL:
        for n1, n2 in ((0, 0), (0, 4), (4, 0), (1, 1), (7, 5), (9, 40), (40, 6)):
            yield draw(rng, dtype, n1), draw(rng, dtype, n2)
        yield draw(rng, dtype, (2, 3)), draw(rng, dtype, (4, 2))
    for a in "?bBhHlLfdD":
        for b in "?bBhHlLfdD":
            if a != b:
                yield draw(rng, a, 8, 4), draw(rng, b, 12, 4)


for x, y in pairs():
    g.call("union1d", x, y)
    g.call("intersect1d", x, y)
    g.call("intersect1d", x, y, return_indices=True)
    g.call("setdiff1d", x, y)
    g.call("setxor1d", x, y)
    g.call("isin", x, y)
    g.call("isin", x, y, invert=True)
    for kind in ("sort", "table"):
        g.call("isin", x, y, kind=kind)
    g.call("isin", x, y, invert=True, kind="sort")
    if x.dtype.kind in "biu" and y.dtype.kind in "biu":
        g.call("isin", x, y, invert=True, kind="table")
    if x.dtype.kind != "O":
        u, v = np.unique(x), np.unique(y)
        u, v = u[::-1], v[::-1]
        g.call("intersect1d", u, v, assume_unique=True)
        g.call("intersect1d", u, v, assume_unique=True, return_indices=True)
        g.call("setdiff1d", u, v, assume_unique=True)
        g.call("setxor1d", u, v, assume_unique=True)
        g.call("isin", u, v, assume_unique=True)
        g.call("isin", u, v, assume_unique=True, invert=True, kind="sort")
for a in layouts(np.array([[5, 7, 1], [1, 2, 8]])):
    for b in layouts(np.array([[2, 4], [3, 1], [1, 5]])):
        for name in ("union1d", "intersect1d", "setdiff1d", "setxor1d", "isin"):
            g.call(name, a, b)

# The choice between table and sorting.
for dtype in "bBhHiIlL":
    info = np.iinfo(dtype)
    low, high = info.min, info.max
    for y in ([low, high], [low], [high], [low, low + 1], [high - 1, high], [low + 5, low + 12], [0, 100], [low, 0]):
        x = np.array([low, low + 1, 0, 1, 50, 100, high - 1, high], dtype)
        y = np.array(y, dtype)
        for kind in (None, "sort", "table"):
            for invert in (False, True):
                g.call("isin", x, y, kind=kind, invert=invert)
    for other in "bBhHiIlL":
        o = np.iinfo(other)
        x = np.array([o.min, o.min + 1, 0, 1, 2, o.max - 1, o.max], other)
        for y in ([low, low + 1], [high - 1, high], [0, 2], [max(low, -1), 1]):
            y = np.array(y, dtype)
            for kind in (None, "sort", "table"):
                g.call("isin", x, y, kind=kind)
g.call("isin", np.array([1]), np.array([0, 2**62]), kind="table")
g.call("isin", np.array([1]), np.array([-(2**62), 2**62]), kind="table")
g.call("isin", np.array([0, 1], "u8"), np.array([0, 2**64 - 1], "u8"), kind="table")
for kind in ("quick", "", "Sort", "it's", None):
    g.call("isin", [1, 2], [2, 3], kind=kind)
    g.call("isin", [1.0, 2], [2, 3], kind=kind)
for x, y in ((3, [1, 3]), ([1, 3], 3), (3, 3), (2.5, [2.5, nan]), ([nan, 1], [nan]), ("a", ["a", "b"]), (["a", "bcd"], ["bcd"]), ([[1, 2], [3, 4]], [1, 4]), ([], []), ([], [1]), ([1], []), ([1 + 1j], [1j]), (True, [True, False]), ([b"a"], ["a"]), (["a"], [1])):
    for kind in (None, "sort"):
        for invert in (False, True):
            g.call("isin", x, y, kind=kind, invert=invert)
    for name in ("union1d", "intersect1d", "setdiff1d", "setxor1d"):
        g.call(name, x, y)
wide = np.arange(10) * 1000
for n in (1, 10, 11, 12, 13, 14, 15, 40):
    g.call("isin", wide.astype(float), np.arange(n) * 500.0)
    g.call("isin", wide, np.arange(n) * 500)
x = np.array([nan, 1, nan, 2])
for name in ("union1d", "intersect1d", "setdiff1d", "setxor1d", "isin"):
    g.call(name, x, x)
    g.call(name, x, np.array([nan] * 20))
objects = np.empty(4, object)
objects[:] = [1, "a", None, (1, 2)]
other = np.empty(3, object)
other[:] = [(1, 2), 1.0, "b"]
g.call("isin", objects, other)
g.call("isin", objects, other, invert=True)
g.call("isin", objects, np.arange(3))
g.call("isin", objects, other, kind="table")

for x in ([], [1], [1, 2, 4, 7, 0], [[1, 2, 4], [1, 6, 24]], 5, [True, False], [1.5, 2.5, nan], ["a", "b"], np.array([1, 5], "u1"), np.array([5, 1, 3], "u1"), np.array(["2000", "2001"], "M8[Y]"), np.array([1, 5, 2], "m8[s]"), np.array([1, 5, 2], object)):
    g.call("ediff1d", x)
    for edge in (0, 9, [], [7, 8], [[1, 2], [3, 4]], 2.5, 300, -1, np.array([1, 2], "i2"), np.array([1.5], "f4"), "a", nan, np.array(["2000"], "M8[Y]"), np.array([7], "m8[m]"), np.int64(3), True):
        g.call("ediff1d", x, to_end=edge)
        g.call("ediff1d", x, to_begin=edge)
    g.call("ediff1d", x, to_end=[1, 2], to_begin=[3])
    g.call("ediff1d", x, [1.5], 2)
for dtype in NUMBERS:
    for a in layouts(draw(rng, dtype, (2, 4), 100)):
        g.call("ediff1d", a)
        g.call("ediff1d", a, to_end=draw(rng, dtype, 2), to_begin=draw(rng, dtype, (1, 2)))
if __name__ == "__main__":
    g.save()
