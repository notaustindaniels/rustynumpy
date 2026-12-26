"""Random golden cases for crates/core/src/sorting. They combine what gen_sorting.py tries one
by one: any memory layout, dtypes with overlapping or titled fields, keys of mixed types, bytes
that are no proper booleans, comparisons that fail in the middle of a lane.

  sorting_random          everything that is compared without running foreign code
  sorting_random_objects  objects, structures with objects, StringDType

`gen_sorting_random.py <seed> <cases>` writes a larger set of other cases.
"""

import sys

import golden
import numpy as np
from golden import Golden
from numpy.dtypes import StringDType

d = np.dtype
NUMBERS = [d(c) for c in "?bBhHiIlLqQefdFD"]
SWAPPED = [t.newbyteorder("S") for t in NUMBERS if t.itemsize > 1]
SWAPPED_TIMES = [d(">M8[ms]"), d(">m8[s]")]
TIMES = [d("M8[D]"), d("M8[us]"), d("m8[3h]"), d("m8"), *SWAPPED_TIMES]
STRINGS = [d(s) for s in ("S1", "S2", "S7", "S9", "S33", "U1", "U4", "U9", ">U3", ">U1", "S0", "U0")]
NESTED = d([("k", [("p", ">i2"), ("q", "M8[D]")], (2,)), ("z", "u1")])
VOIDS = [d(s) for s in ("V1", "V5", "V8", "V16", "V17")] + [
    d([("a", "?"), ("b", ">f2"), ("c", "U2")]),
    d({"names": ["a", "b"], "formats": ["<i4", "<i2"], "offsets": [0, 2], "itemsize": 6}),
    d([("k", "e"), ("v", "F")]),
    NESTED,
    d([(("ti", "n1"), "f4"), (("tj", "n2"), "i1")]),
    d({"names": ["y", "x"], "formats": ["S3", "f8"], "offsets": [8, 0], "itemsize": 16}),
    d([("a", "i1"), ("b", "f8"), ("c", "m8[s]")], align=True),
    d([("v", "V3"), ("i", ">u8")]),
]
PLAIN = NUMBERS * 3 + SWAPPED + TIMES * 2 + STRINGS * 2 + VOIDS * 2
VSTRINGS = [StringDType(), *(StringDType(na_object=na) for na in (np.nan, "b", None))]
WITH_OBJECTS = [
    d([("o", "O"), ("i", "i1")]),
    d([("i", "i1"), ("n", [("o", "O"), ("f", ">f2")])]),
    d([("p", "O"), ("s", "S1"), ("q", "O")]),
    d([("h", "f2"), ("o", "O"), ("b", "?")]),
    d([("i", "i1"), ("o", "O")], align=True),
]


def inplace(a, *args, **kw):
    a.sort(*args, **kw)


def inplace_partition(a, *args, **kw):
    a.partition(*args, **kw)


def lexsort(*keys, **kw):
    return np.lexsort(keys, **kw)


class Random:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def below(self, n):
        return int(self.r.integers(n))

    def chance(self, p):
        return self.r.random() < p

    def pick(self, items):
        return items[self.below(len(items))]

    # Elements

    def booleans(self, n):
        return self.r.choice([0, 1, 2, 128, 255], n).astype("u1").view("?")

    def integers(self, dtype, n, few):
        i = np.iinfo(dtype)
        edges = [i.min, i.min + 1, 0, 1, i.max - 1, i.max, i.max // 2, i.max // 2 + 1]
        return self.pick([
            few.astype(dtype),
            self.r.integers(i.min, i.max, n, dtype, endpoint=True),
            self.r.choice(np.array(edges, dtype), n),
        ])

    def floats(self, dtype, n, few):
        f = np.finfo(dtype)
        tiny = f.smallest_subnormal
        edges = [0.0, -0.0, np.inf, -np.inf, np.nan, f.max, f.min, tiny, -tiny, 1]
        bits = f"u{dtype.itemsize}"
        some_nans = few.astype(dtype)
        some_nans[self.r.random(n) < 0.2] = np.nan
        some_nans[self.r.random(n) < 0.05] = -np.nan
        return self.pick([
            few.astype(dtype) / dtype.type(4),
            self.r.integers(0, np.iinfo(bits).max, n, bits, endpoint=True).view(dtype),
            self.r.choice(np.array(edges, dtype), n),
            self.r.standard_normal(n).astype(dtype),
            some_nans,
        ])

    def numbers(self, dtype, n):
        most = 1 + self.below(self.pick([2, 3, 6, n + 2, 4 * n + 4]))
        few = self.r.integers(0, most, n) - self.pick([0, most // 2])
        if dtype.kind == "b":
            return self.booleans(n) if self.chance(0.3) else few % 2 == 0
        if dtype.kind in "iu":
            return self.integers(dtype, n, few)
        if dtype.kind == "f":
            return self.floats(dtype, n, few)
        if dtype.kind == "c":
            x = np.empty(n, dtype)
            x.real, x.imag = (self.numbers(x.real.dtype, n) for _ in range(2))
            return x
        x = self.numbers(d("i8"), n).copy()
        x[self.r.random(n) < self.pick([0, 0.1, 0.5])] = np.iinfo("i8").min  # NaT
        return x.view(dtype)

    def with_runs(self, x):
        """Give the algorithms some order to find."""
        how, at = self.below(6), self.below(len(x) + 1)
        if how == 0:
            return np.sort(x)
        if how == 1:
            return np.sort(x)[::-1]
        if how == 2:
            return np.concatenate([np.sort(x[:at]), np.sort(x[at:])[::-1]])
        return x

    def text(self, dtype, n):
        width = dtype.itemsize // (4 if dtype.kind == "U" else 1)
        if width == 0:
            return np.zeros(n, [("a", dtype)])["a"]  # the only way to get them
        letters = [0, 1, 97, 98, 255] if dtype.kind == "S" else [0, 97, 255, 256, 0xFFFF, 0x10FFFF]
        chars = self.r.choice(letters, (n, width))
        if self.chance(0.5):
            chars[:, :-2] = 97
        chars = chars.astype("u1" if dtype.kind == "S" else "u4")
        return np.ascontiguousarray(chars).view(dtype.newbyteorder("="))[:, 0].astype(dtype)

    def objects(self, n):
        small = self.r.integers(-n - 1, n + 2, n).tolist()
        values = self.pick([
            small,
            [x / 2 if self.chance(0.5) else x for x in small],
            [self.pick(["", "a", "ab", "b", "\u00e9"]) for _ in small],
            [self.pick([float("nan"), x > 0, x, x * 10**25]) for x in small],
            [(x % 3, x % 2) for x in small],
        ])
        if n and self.chance(0.35):  # not comparable with the others
            values[self.below(n)] = self.pick([None, "x", 1j, 5, (1,)])
        return golden._objects(values)

    def variable_text(self, dtype, n):
        lengths = self.r.choice([0, 1, 2, 3, 15, 16, 40], n)
        values = ["".join(self.pick("ab\0\u00e9\U0001f600") for _ in range(k)) for k in lengths]
        if hasattr(dtype, "na_object"):
            values = [dtype.na_object if self.chance(0.1) else v for v in values]
        return np.array(values, dtype) if n else np.zeros(0, dtype)

    def fill(self, dtype, n):
        if dtype.names:
            x = np.zeros(n, dtype)
            for name in dtype.names:
                field = x[name]
                field[...] = self.fill(field.dtype, field.size).reshape(field.shape)
            return x
        if isinstance(dtype, StringDType):
            return self.variable_text(dtype, n)
        if dtype.kind == "O":
            return self.objects(n)
        if dtype.kind in "SU":
            return self.text(dtype, n)
        if dtype.kind == "V":
            x = self.r.choice([0, 1, 127, 128, 255], (n, dtype.itemsize)).astype("u1")
            if self.chance(0.5):
                x[:, :-1] = 3
            return np.ascontiguousarray(x).view(dtype)[:, 0]
        return self.with_runs(self.numbers(dtype.newbyteorder("="), n)).astype(dtype)

    # Arrays

    def shape(self):
        ndim = self.pick([1, 1, 1, 2, 2, 3])
        if ndim == 1:
            return (self.pick([self.below(24), 16 + self.below(10), self.below(150)]),)
        low = 0 if self.chance(0.1) else 1
        return tuple(self.r.integers(low, [0, 0, 12, 5][ndim], ndim).tolist())

    def array(self, dtype, shape):
        """Elements in memory with gaps, any order of the axes, unaligned."""
        steps = [self.pick([1, 1, 1, 2]) for _ in shape]
        room = [(n - 1) * step + 1 if n else 0 for n, step in zip(shape, steps)]
        axes = self.r.permutation(len(shape))
        a = self.fill(dtype, int(np.prod(room))).reshape([room[i] for i in axes])
        if not dtype.hasobject and dtype.itemsize and self.chance(0.2):
            unaligned = np.ndarray(a.shape, dtype, np.zeros(a.nbytes + 1, "u1"), 1)
            unaligned[...] = a
            a = unaligned
        a = a.transpose(np.argsort(axes))
        return a[tuple(slice(None, None, step * self.pick([1, 1, -1])) for step in steps)]

    # Calls

    def order(self, dtype):
        if not dtype.names or self.chance(0.5):
            return {}
        names = self.r.permutation(dtype.names)[: 1 + self.below(len(dtype.names))].tolist()
        return {"order": names if self.chance(0.8) else names[0]}

    def options(self, dtype):
        kinds = [{}, {"kind": self.pick(["q", "h", "m", "stable"])}, {"stable": True}]
        if not dtype.hasobject:
            kinds += [{"descending": True}, {"stable": True, "descending": True}]
        return self.pick(kinds) | self.order(dtype)

    def search(self, g, dtype, shape):
        others = [t for t in PLAIN if t.kind not in "mMV" and (t.kind in "SU") == (dtype.kind in "SU")]
        mixed = dtype.kind not in "mMVOT" and self.chance(0.4)
        n = self.pick([0, 1, 2, 7, 30, 100])
        a, keys = self.array(dtype, (n,)), self.array(self.pick(others) if mixed else dtype, shape)
        kw = {"side": self.pick(["left", "right"])}
        if self.chance(0.5):
            try:
                sorter = np.argsort(a)
            except (TypeError, ValueError):
                sorter = np.arange(n)
            kw["sorter"] = sorter.astype(self.pick(["i8", "i2", "u4", ">i4"]))
        elif self.chance(0.1):
            kw["sorter"] = self.r.integers(-1, n + 1, n)
        g.case("searchsorted", np.searchsorted, a, keys, **kw)

    def call(self, g, dtype, key_dtypes):
        shape = self.shape()
        a = self.array(dtype, shape)
        axis = self.below(2 * a.ndim) - a.ndim
        n = shape[axis]
        some = None if self.chance(0.1) else axis  # an axis or all elements
        kth = [self.below(2 * n) - n if n else 0 for _ in range(self.pick([1, 1, 2, 3, 9]))]
        kth = kth[0] if len(kth) == 1 else kth
        what = self.below(9)
        if what == 0:
            g.case("sort", np.sort, a, axis=some, **self.options(dtype))
        elif what == 1:
            g.case("a.sort", inplace, a, axis=axis, mutates=0, **self.options(dtype))
        elif what in (2, 3):
            if isinstance(dtype, StringDType):
                some = axis  # NumPy reads the text of the flattened copy from the memory of `a`
            g.case("argsort", np.argsort, a, axis=some, **self.options(dtype))
        elif what == 4:
            g.case("partition", np.partition, a, kth, axis=axis, **self.order(dtype))
        elif what == 5:
            g.case("argpartition", np.argpartition, a, kth, axis=axis, **self.order(dtype))
        elif what == 6:
            g.case("a.partition", inplace_partition, a, kth, axis=axis, mutates=0, **self.order(dtype))
        elif what == 7:
            # Dates in another byte order need a cast between units.
            if dtype not in SWAPPED_TIMES and dtype != NESTED and not (dtype.names and dtype.hasobject):
                self.search(g, dtype, shape)
        elif not isinstance(dtype, StringDType):  # NumPy crashes if it has to copy them
            keys = [self.array(self.pick(key_dtypes), shape) for _ in range(self.below(3))]
            g.case("lexsort", lexsort, a, *keys, axis=axis)


def generate(topic, dtypes, key_dtypes, seed, cases):
    g, random = Golden("core", topic, duplicates="skip"), Random(seed)
    for _ in range(cases):
        random.call(g, random.pick(dtypes), key_dtypes)
    g.save()


seed, cases = 1, 1200
if sys.argv[1:]:
    seed, cases = map(int, sys.argv[1:])
    golden.MAX_SIZE = 1 << 30  # not to be committed
generate("sorting_random", PLAIN, PLAIN, seed, cases)
OBJECTS = [d("O")] * 5 + VSTRINGS + WITH_OBJECTS
generate("sorting_random_objects", OBJECTS, [d("O"), d("i1")], seed, cases // 2)
