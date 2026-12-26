"""Golden cases for crates/core/src/sorting: np.sort, argsort, partition, argpartition,
searchsorted, lexsort, sort_complex and the methods of arrays.

  sorting          numbers of all types, options, axes, layouts
  sorting_items    strings, dates, void and structured dtypes
  sorting_errors   what is refused, and with which message
  sorting_object   objects, also inside of structures
  sorting_vstring  StringDType
  sorting_large    arrays that reach every branch of the algorithms, compared by position
  sorting_casts    searches that convert dates, objects or StringDType first
"""

import itertools

import golden
import numpy as np
from golden import Golden, layouts, sample, special
from numpy.dtypes import StringDType

d = np.dtype
CASTS = Golden("core", "sorting_casts", duplicates="skip")
NUMBERS = golden.ALL_NUMERIC + golden.LONGLONGS + golden.LONGDOUBLES
TIMES = [d("M8[D]"), d("M8[ns]"), d("M8[25s]"), d("m8[ms]"), d("m8[7h]"), d("m8")]
PLAIN = [d("S5"), d("U3"), d("S1"), d("U1"), d("S0"), d("U0"), d("S12"), d("V3"), d("V8"), d("V0")]
STRUCTURES = [
    d([("a", "i2"), ("b", "f4")]),
    d([("x", "u1"), ("y", ">i4"), ("z", "S3")]),
    d({"names": ["p", "q"], "formats": ["f8", "?"], "offsets": [8, 1], "itemsize": 20}),
    d([("n", [("k", "u1"), ("h", "f4")]), ("s", "i1", (2,))]),
    d([(("title", "t"), "i1"), ("u", "U2"), ("w", "M8[s]")]),
    d([("c", ">c8"), ("e", "f8")], align=True),
    d([]),
]
KINDS = [
    {},
    {"kind": "quicksort"},
    {"kind": "heapsort"},
    {"kind": "mergesort"},
    {"kind": "stable"},
    {"stable": True},
    {"stable": False},
    {"descending": True},
    {"descending": False},
    {"stable": True, "descending": True},
    {"stable": False, "descending": True},
]
ASCENDING = KINDS[:7]


def cast_case(what, *args, **kw):
    """`np.searchsorted` for a common dtype that one of the arrays does not have."""
    CASTS.case(f"searchsorted ({what})", np.searchsorted, *args, **kw)


def few(dtype, shape, rng):
    """Random array with many equal elements and most of the special ones."""
    # A longdouble has to hold a value that fits in the float64 of the port.
    small = {"g": "f8", "G": "c16"}.get(dtype.char, dtype)
    if dtype.itemsize == 0:
        return np.zeros(shape, [("a", dtype)])["a"]  # the only way to get strings without room
    pool = special(small).astype(dtype)
    if pool.size > 2 and dtype.names is None:
        pool = np.concatenate([pool, sample(small, 3, rng).astype(dtype)])
    if dtype.names is not None and len(dtype.names) > 1:
        pool = pool.copy()
        for name in dtype.names:  # otherwise no two elements differ only in one field
            pool[name] = pool[name][rng.integers(0, min(3, len(pool)), len(pool))]
    n = int(np.prod(shape))
    return pool[rng.integers(0, len(pool), n)].reshape(shape)


def inplace(a, *args, **kw):
    a.sort(*args, **kw)


def inplace_partition(a, *args, **kw):
    a.partition(*args, **kw)


def add(g, dtypes, kinds, sizes=(0, 1, 2, 3, 17, 40), swapped=True):
    """One-dimensional lanes of every dtype with every algorithm."""
    rng = g.rng
    for dtype in dtypes:
        variants = [dtype]
        if swapped and dtype.names is None and dtype.char not in "gG" and dtype.newbyteorder("S") != dtype:
            variants.append(dtype.newbyteorder("S"))
        for variant, n in itertools.product(variants, sizes):
            if variant is not dtype and n not in (3, 17):
                continue
            a = few(variant, n, rng)
            for i, kw in enumerate(kinds):
                # The short names of the algorithms are tested once per dtype.
                if n != 17 and i % 3 != n % 3 and not (n == 40 and i in (0, 5)):
                    continue
                g.case("sort", np.sort, a, **kw)
                g.case("argsort", np.argsort, a, **kw)
            if n == 0:
                continue
            for kth in {0, n // 2, n - 1, -1}:
                g.case("partition", np.partition, a, kth)
                g.case("argpartition", np.argpartition, a, kth)
            many = rng.integers(-n, n, 3)
            g.case("partition", np.partition, a, many)
            g.case("argpartition", np.argpartition, a, many)
            g.case("partition", np.partition, a, np.array([], int))
            g.case("argpartition", np.argpartition, a, np.array([], int))


def add_layouts(g, dtypes, options, shape=(3, 4), skip=()):
    """Lanes along every axis of every memory layout, in place."""
    rng = g.rng
    options = itertools.cycle(options)
    for dtype in dtypes:
        base = few(dtype, shape, rng)
        for a in layouts(base, skip=skip):
            if dtype.char in "gG" and a.dtype.byteorder == ">":
                continue
            for axis, kw in zip([*range(-1, a.ndim)] * 2, options):
                write = {"mutates": 0} if a.flags.writeable else {}
                b = copy_layout(a)
                g.case("a.sort", inplace, b, axis=axis, **write, **kw)
                g.case("argsort", np.argsort, a, axis=axis, **kw)
                g.case("sort", np.sort, a, axis=axis, **kw)
                b = copy_layout(a)
                g.case("a.partition", inplace_partition, b, 1, axis=axis, **write)
                g.case("argpartition", np.argpartition, a, 1, axis=axis)
            g.case("sort", np.sort, a, axis=None)
            g.case("argsort", np.argsort, a, axis=None, kind="stable")
            g.case("partition", np.partition, a, 5, axis=None)
            g.case("argpartition", np.argpartition, a, [2, 5], axis=None)


def copy_layout(a):
    """An independent array with the memory layout of `a`."""
    root = golden._root(a)
    out = np.ndarray(a.shape, a.dtype, root.copy(), golden._address(a) - golden._extent(root)[0], a.strides)
    out.flags.writeable = a.flags.writeable
    return out


def search_case(g, a, v, **kw):
    swapped = not (a.dtype.isnative and v.dtype.isnative) and a.dtype.names is None
    if swapped and a.dtype.char in "gG":
        return
    if a.dtype != v.dtype and (a.dtype.kind in "mM" or "M8" in str(a.dtype)):
        cast_case("dates", a, v, **kw)
    else:
        g.case("searchsorted", np.searchsorted, a, v, **kw)


def add_search(g, dtypes, shape=(2, 7)):
    rng = g.rng
    for dtype in dtypes:
        a = np.sort(few(dtype, 23, rng))
        v = few(dtype, shape, rng)
        unsorted = few(dtype, 9, rng)
        sorter = np.argsort(unsorted, kind="stable")
        for side in ("left", "right"):
            g.case("searchsorted", np.searchsorted, a, v, side=side)
            g.case("searchsorted", np.searchsorted, unsorted, v, side=side, sorter=sorter)
            g.case("searchsorted", np.searchsorted, unsorted, v[0], side=side)
            g.case("searchsorted", np.searchsorted, a[:0], v, side=side)
            g.case("searchsorted", np.searchsorted, a, v[:0], side=side)
            g.case("searchsorted", np.searchsorted, a, v[0, 0], side=side)
        for x in layouts(v, only=("F", "strided", "reversed", "unaligned", "byteswapped")):
            search_case(g, a, x)
        for x in layouts(a, only=("strided", "reversed", "unaligned", "byteswapped", "readonly")):
            search_case(g, x, v)
            search_case(g, x, v[:, :1], side="right")
        for x in layouts(sorter, only=("strided", "reversed", "unaligned", "byteswapped")):
            g.case("searchsorted", np.searchsorted, unsorted, v[1], sorter=x)


def lexsort(*keys, **kw):
    return np.lexsort(keys, **kw)


def add_lexsort(g, dtypes, swap=True):
    rng = g.rng
    for dtype, other in zip(dtypes, dtypes[1:] + dtypes[:1]):
        a, b = few(dtype, 30, rng), few(other, 30, rng)
        g.case("lexsort", lexsort, a)
        g.case("lexsort", lexsort, a, b)
        g.case("lexsort", lexsort, a[:12], b[:12], a[12:24][::-1])
        c = few(dtype, (3, 5), rng)
        for x in layouts(c):
            if dtype.char in "gG" and x.dtype.byteorder == ">":
                continue
            for axis in (-1, 0):
                g.case("lexsort", lexsort, x, axis=axis)
        x, y = few(dtype, (2, 3, 4), rng), few(other, (2, 3, 4), rng)
        for axis in range(3):
            g.case("lexsort", lexsort, x, y, axis=axis)


def gen_numbers():
    g = Golden("core", "sorting", duplicates="skip")
    rng = g.rng
    add(g, NUMBERS, KINDS)
    add_layouts(g, [d("i1"), d("f8"), d("c8")], KINDS)
    add_layouts(g, NUMBERS, KINDS[:1], shape=(2, 3), skip=("F", "strided", "reversed", "transposed"))
    cube = rng.integers(0, 6, (2, 3, 4)).astype("i2")
    for a in layouts(cube, skip=("byteswapped", "unaligned", "readonly")):
        for axis in (*range(-3, 3), None):
            g.case("sort", np.sort, a, axis=axis)
            g.case("argsort", np.argsort, a, axis=axis, kind="stable")
            g.case("partition", np.partition, a, [0, 1], axis=axis)
            g.case("argpartition", np.argpartition, a, -1, axis=axis)
    # Lanes without elements, or without anything to sort.
    for shape in [(0,), (3, 0), (0, 3), (1, 4), (4, 1), (3, 2, 1, 0), (1,), (1, 1)]:
        a = np.zeros(shape, "f4")
        for axis in (*range(-len(shape), len(shape)), None):
            for op, f in [("sort", np.sort), ("argsort", np.argsort)]:
                g.case(op, f, a, axis=axis)
            for op, f in [("partition", np.partition), ("argpartition", np.argpartition)]:
                g.case(op, f, a, 0, axis=axis)
                g.case(op, f, a, np.uint8(7), axis=axis)
    for a in [np.array(3), np.array(3.5, ">f8")]:
        for axis in (None, 0, -1, 1):
            for kw in ({}, {"kind": "stable"}):
                g.case("sort", np.sort, a, axis=axis, **kw)
                g.case("argsort", np.argsort, a, axis=axis, **kw)
            g.case("partition", np.partition, a, 0, axis=axis)
            g.case("argpartition", np.argpartition, a, 0, axis=axis)
    # Positions of every integer type, repeated, negative, in any order.
    a = rng.permutation(30).astype("i4")
    for t in golden.INTEGERS + golden.LONGLONGS:
        for kth in ([5], [7, 3, 7, 29], [0, 1, 2, 3]):
            for x in (np.array(kth, t), np.array(kth, t.newbyteorder("S"))):
                g.case("partition", np.partition, a, x)
                g.case("argpartition", np.argpartition, a, x)
    for kth in ([-1, 0], [-30, -1], range(30), [5] * 4 + [6, 13], (3, 19, 20)):
        g.case("partition", np.partition, a, list(kth))
        g.case("argpartition", np.argpartition, a, list(kth))
    b = np.array([0, 1, 2, 3, 4, 5] + [7] * 16 + [9])
    g.case("partition", np.partition, b, [0, 3, 19, 20])
    g.case("argpartition", np.argpartition, b, [0, 3, 19, 20])
    for n in range(10, 22):
        x = rng.permutation(n) % rng.integers(2, 12)
        for i in range(1, n - 2, 3):
            g.case("partition", np.partition, x, [0, int(rng.integers(n)), i, i + 1])
            g.case("argpartition", np.argpartition, x, [0, int(rng.integers(n)), i, i + 1])
    # Median of three killers.
    x = np.roll(np.arange(301), 151).astype("i2")
    g.case("partition", np.partition, x, 151)
    g.case("argpartition", np.argpartition, x, 151)

    add_search(g, NUMBERS)
    # Common dtypes of array and keys.
    pairs = [
        ("i1", "u1"),
        ("i8", "u8"),
        ("f4", "i4"),
        ("f8", "c8"),
        ("?", "f2"),
        ("i2", "f4"),
        (">i2", ">f4"),
        ("u8", "i1"),
        ("l", "q"),
        ("Q", "L"),
        ("f4", ">f4"),
    ]
    for x, y in pairs + [p[::-1] for p in pairs]:
        a, v = np.sort(sample(x, 11, rng)), sample(y, (3, 3), rng)
        for side in ("left", "right"):
            g.case("searchsorted", np.searchsorted, a, v, side=side)
    a = np.array([-8, -5, -1, 3, 6, 10])
    for x in (a, a.astype("i1"), a.astype("f4")):
        cast_case("objects", x, 2**70)
    for v in (0, -5, 3.0, 2.5, True, 1 + 1j, float("nan"), [0, 5], [[1.5], [7.0]], (3, 6)):
        g.case("searchsorted", np.searchsorted, a, v)
        g.case("searchsorted", np.searchsorted, a, v, side="right")
        g.case("searchsorted", np.searchsorted, a.astype("i1"), v)
        g.case("searchsorted", np.searchsorted, a.astype("f4"), v)
    # A sorter of another type, and one with bad values that nobody looks at.
    u = np.array([5, 2, 1, 3, 4])
    for t in golden.INTEGERS + golden.LONGLONGS:
        g.case("searchsorted", np.searchsorted, u, [0, 2, 3, 9], sorter=np.array([2, 1, 3, 4, 0], t))
        g.case("searchsorted", np.searchsorted, u, 3, sorter=np.array([2, 1, 3, 4, 0], t.newbyteorder("S")))
    for bad in ([0, 1, 2, 3, 5], [-1, 0, 1, 2, 3], [4, 0, -1, 2, 3], [9, 9, 0, 9, 9]):
        for v in (0, 1, 4, 9, [0, 4]):
            g.case("searchsorted", np.searchsorted, u, v, sorter=np.array(bad))

    add_lexsort(g, NUMBERS)
    for keys in [
        (np.array(3),),
        (np.array(3), np.array(4.5)),
        (np.zeros(0),),
        (np.zeros((0, 2)),),
        (np.zeros((2, 0)),),
        (np.zeros(1),),
        (np.zeros((1, 1)),),
        (np.array([3.0, 1.0]), np.array([1, 1], "i1")),
    ]:
        for axis in (0, -1):
            g.case("lexsort", lexsort, *keys, axis=axis)
    g.case("lexsort", lexsort, np.ones(100, "i1")[::-1], np.ones(100, "i4"))

    for dtype in NUMBERS:
        g.case("sort_complex", np.sort_complex, few(dtype, 12, rng))
        g.case("sort_complex", np.sort_complex, np.asfortranarray(few(dtype, (3, 4), rng)))
        if dtype.char not in "gG" and dtype.newbyteorder("S") != dtype:
            g.case("sort_complex", np.sort_complex, few(dtype.newbyteorder("S"), 6, rng))
    g.case("sort_complex", np.sort_complex, np.array(["1.5", "-2"]))
    g.case("sort_complex", np.sort_complex, np.array(3))
    g.case("sort_complex", np.sort_complex, np.zeros((2, 0), "u1"))
    g.save()


def median_of_three_killer(n):
    """Order for which quicksort always picks the second largest element as pivot."""
    x = np.arange(n)
    part = x
    while part.size > 3:
        mid = part.size // 2
        part[mid], part[-2] = part[-2], part[mid]
        part = part[:-2]
    return x


def gen_large():
    g = Golden("core", "sorting_large", duplicates="skip")
    rng = g.rng
    n = 600
    dtypes = [d(t) for t in ("?", "u1", "i2", "i4", "u8", "f2", "f4", "f8", "c8", "M8[s]", "S2", "U1", "V2", "i1,i1")]
    for dtype in dtypes:
        if dtype.kind in "biu":
            a = rng.integers(0, 2 if dtype.kind == "b" else 90, n).astype(dtype)
        elif dtype.kind in "fcM":
            a = (rng.integers(-40, 40, n) / (1 if dtype.kind == "M" else 8)).astype(dtype)
            a[rng.integers(0, n, 20)] = "NaT" if dtype.kind == "M" else np.nan
            if dtype.kind == "c":
                a += 1j * rng.integers(0, 3, n)
                a.imag[rng.integers(0, n, 20)] = np.nan
        elif dtype.names or dtype.kind == "V":
            a = rng.integers(0, 6, (n, 2)).astype("i1").view(dtype)[:, 0]
        else:
            a = np.array(["", "a", "b", "ab", "zz", "z", "ba"], dtype)[rng.integers(0, 7, n)]
        runs = np.sort(a.reshape(6, -1), axis=1)
        runs[1::2] = runs[1::2, ::-1]
        for x in (a, runs.ravel()):
            for kind in ("quicksort", "heapsort", "stable"):
                g.case("argsort", np.argsort, x, kind=kind)
            g.case("argsort", np.argsort, x[:200], kind="stable")
            for kth in (0, 2, n // 2, n - 3, n - 1, [10, 300, 301, 590]):
                g.case("argpartition", np.argpartition, x, kth)
            g.case("partition", np.partition, x, n // 3)
            g.case("lexsort", lexsort, x)
    # Quicksort has to give up, and partition has to look for better pivots.
    for m in (100, 901):
        killer = median_of_three_killer(m)
        for dtype in ("i2", "f4", "U4"):
            x = killer.astype(dtype)
            for y in (x, (killer // 3).astype(dtype)):
                g.case("argsort", np.argsort, y)
                g.case("sort", np.sort, y)
                g.case("argpartition", np.argpartition, y, m - 9)
        for shift in (m // 2, m // 2 + 1):
            rolled = np.roll(np.arange(m) // 2, shift)
            for dtype in ("i2", "f8", "S4", "V4"):
                x = rolled.astype("i4").view("V4") if dtype == "V4" else rolled.astype(dtype)
                for kth in (m // 2 + 1, m // 2, 5, 40):
                    g.case("argpartition", np.argpartition, x, kth)
                    g.case("partition", np.partition, x, kth)
    # Many positions on the way to each other.
    x = rng.integers(0, 500, 700).astype("i2")
    for count in (5, 30, 90):  # more than NumPy remembers pivots
        kth = rng.integers(-700, 700, count)
        g.case("argpartition", np.argpartition, x, kth)
        g.case("partition", np.partition, x, kth)
    g.case("argpartition", np.argpartition, x, np.arange(700))
    # Searches with keys in no, rising and falling order.
    x = np.sort(rng.integers(0, 300, 800).astype("i4"))
    keys = rng.integers(-5, 305, 200).astype("i4")
    for v in (keys, np.sort(keys), np.sort(keys)[::-1]):
        for side in ("left", "right"):
            g.case("searchsorted", np.searchsorted, x, v, side=side)
            g.case("searchsorted", np.searchsorted, x[::-1], v, side=side, sorter=np.arange(800)[::-1])
    g.save()


def orders(dtype):
    names = dtype.names
    yield names[0]
    yield [names[-1]]
    yield list(names[::-1])
    yield []


def gen_items():
    g = Golden("core", "sorting_items", duplicates="skip")
    rng = g.rng
    add(g, TIMES + PLAIN[:4] + [d("S12")], KINDS)
    add(g, PLAIN[4:6] + PLAIN[7:] + STRUCTURES, ASCENDING, sizes=(0, 2, 17, 25), swapped=False)
    add_layouts(g, [TIMES[2], d("S3"), d("U2")], KINDS)
    add_layouts(g, [d("V3"), STRUCTURES[0], STRUCTURES[1], STRUCTURES[4]], ASCENDING)
    for dtype in STRUCTURES:
        if not dtype.names:
            continue
        for n in (3, 24):
            a = few(dtype, n, rng)
            for order in orders(dtype):
                for kw in ({}, {"kind": "stable"}, {"stable": False}):
                    g.case("sort", np.sort, a, order=order, **kw)
                    g.case("argsort", np.argsort, a, order=order, **kw)
                g.case("partition", np.partition, a, [1, -1], order=order)
                g.case("argpartition", np.argpartition, a, 2, order=order)
                b = golden.LAYOUTS["strided"](a)
                g.case("a.sort", inplace, b, order=order, mutates=0)
                b = golden.LAYOUTS["reversed"](a)
                g.case("a.partition", inplace_partition, b, 1, order=order, mutates=0)
    # The examples of NumPy's tests.
    knights = [("Galahad", 1.7, 38), ("Arthur", 1.8, 41), ("Lancelot", 1.9, 38)]
    a = np.array(knights, [("name", "S10"), ("height", "<f8"), ("age", "<i4")])
    for order in ("height", ["age", "height"], ["age", "height", "name"]):
        g.case("sort", np.sort, a, order=order)
        for kth in (0, 1, 2, [0, 1, 2]):
            g.case("partition", np.partition, a, kth, order=order)
            g.case("argpartition", np.argpartition, a, kth, order=order)
    a = np.array([("a", 1), ("b", 255), ("c", 3), ("d", 258)], [("name", "U5"), ("col2", ">i2")])
    g.case("a.sort", inplace, a, order="col2", mutates=0)
    for x in (b"\x00\x02\x00\x01", b"b\0a\0", b"a\0\0a"):
        for kind in "mq":
            g.case("argsort", np.argsort, np.frombuffer(x, "S2"), kind=kind)
            g.case("sort", np.sort, np.frombuffer(x, "S2"), kind=kind)
    g.case("argsort", np.argsort, np.array(["a"] * 32), kind="m")
    for n in (3, 21, 217):
        for t in ("M8[D]", "m8[s]"):
            g.case("argsort", np.argsort, np.full(n, "NaT", t), kind="mergesort")

    # Empty dates and structures have no order of their own to search by.
    add_search(g, TIMES[:5] + PLAIN[:4] + PLAIN[4:5] + PLAIN[7:9] + STRUCTURES[:3] + STRUCTURES[4:6])
    words = np.array(["a", "aa", "b"])
    for v in ("aa", b"aa", np.array(["d", "e"]), np.array(["b", "", "abcdef"]), np.array([b"b"]), 3, [1.5, 0.0]):
        g.case("searchsorted", np.searchsorted, words, v)
        g.case("searchsorted", np.searchsorted, words.astype("S"), v)
        g.case("searchsorted", np.searchsorted, words.astype(">U3"), v, side="right")
    days = np.arange(0, 9, 2).astype("M8[D]")
    for v in (np.datetime64("1970-01-04"), np.datetime64("1970-01-02T12"), np.array(["NaT", "1970-01-02"], "M8[s]")):
        cast_case("dates", days, v)
    for v in (np.timedelta64(1, "h"), np.array([60, -1], "m8[m]"), 5):
        cast_case("dates", np.arange(5).astype("m8[h]"), v)
    x, y = np.array([(0, 1.0), (3, 1.0)], "i8,f8"), np.array((0, 0.0), "i8,f8")
    g.case("searchsorted", np.searchsorted, x, y)
    g.case("searchsorted", np.searchsorted, x, y.astype("i4,f4"))

    add_lexsort(g, TIMES + PLAIN[:4] + PLAIN[7:9] + STRUCTURES[:2] + STRUCTURES[4:5])
    for dtype in (d([]), d("S0"), d("V0")):
        g.case("lexsort", lexsort, np.zeros(4, dtype))
        g.case("lexsort", lexsort, np.zeros(4, dtype), np.array([3, 1, 2, 0]))
    first, last = ["Heinrich", "Galileo", "Gustav"], ["Hertz", "Galilei", "Hertz"]
    g.case("lexsort", lexsort, np.array(first), np.array(last))
    g.case("lexsort", lexsort, np.array(first, "S9"), np.array(last))
    # NumPy reverses the bytes of whole elements, which puts imaginary parts first and
    # reads strings backwards.
    for a in (np.array([1 + 2j, 2 + 1j], ">c16"), np.array(["az", "ba", "ab", ""], ">U2")):
        g.case("lexsort", lexsort, a)
        g.case("argsort", np.argsort, a)
    g.save()


def gen_errors():
    g = Golden("core", "sorting_errors", duplicates="skip")
    a = np.array([3, 1, 2])
    grid = np.array([[3, 1], [1, 2]], "f4")
    ops = [("sort", np.sort), ("argsort", np.argsort)]
    parts = [("partition", np.partition), ("argpartition", np.argpartition)]

    def record(op, f, a, *args, **kw):
        if op.startswith("a."):
            g.case(op, f, a.copy(), *args, mutates=0, **kw)
        else:
            g.case(op, f, a, *args, **kw)

    clash = [
        {"kind": k, **x}
        for k in ("q", "stable")
        for x in (
            {"stable": True},
            {"stable": False},
            {"descending": True},
            {"descending": False},
            {"stable": True, "descending": False},
        )
    ]
    for op, f in [*ops, ("a.sort", inplace)]:
        for kw in clash:
            record(op, f, a, **kw)
        record(op, f, a, kind="q", stable=True, order="x")
        for x in (a, grid, np.array(1)):
            for axis in (2, -3, 1, 0, (0, 1), (0,), ()):
                record(op, f, x, axis=axis)
        record(op, f, grid, axis=None)
        record(op, f, grid, axis=None, kind="q", stable=True)
        record(op, f, a, order="x")
        record(op, f, a, order=[])
        record(op, f, a, order=[], axis=7)
        s = np.zeros(3, "i4,f4")
        for order in ("x", ["f0", "f0"], ["f1", "f0", "f1"], ["f0", "x"], ["x", "x"], "", "f\u00e9"):
            record(op, f, s, order=order)
            record(op, f, s, order=order, axis=3)
        for x in (s, np.zeros(3, "V4"), np.zeros(0, "V4"), np.zeros(3, "V0")):
            for kw in ({}, {"stable": True}, {"descending": False}):
                record(op, f, x, **kw)
            record(op, f, x, descending=True)
            record(op, f, x, descending=True, axis=5)
            record(op, f, x, descending=True, stable=True)
    for op, f in [*parts, ("a.partition", inplace_partition)]:
        for kth in (
            3,
            -4,
            100,
            2**62,
            [0, 5],
            [-9, 5],
            True,
            [True, False],
            1.0,
            [0.5],
            "a",
            1j,
            np.array([[1]]),
            np.zeros((0, 2), int),
            np.uint64(2**63),
            np.uint64(2**64 - 1),
            np.uint64(2**64 - 4),
            np.datetime64(1, "D"),
            np.timedelta64(1, "D"),
        ):
            record(op, f, a, kth)
            record(op, f, np.zeros((2, 0)), kth)
            record(op, f, np.array(["b", "a", "c"]), kth)
            record(op, f, np.zeros(3, "V2"), kth)
        record(op, f, a, np.array([], float))
        for x in (a, grid, np.array(1)):
            for axis in (2, -3, 1, 0, (0, 1), (0,), ()):
                record(op, f, x, 0, axis=axis)
                record(op, f, x, 9, axis=axis)
                record(op, f, x, 0.5, axis=axis)
        record(op, f, grid, 0, axis=None)
        record(op, f, grid, 9, axis=None)
        for order in ("x", [], ["f0"]):
            record(op, f, a, 1, order=order)
            record(op, f, a, 1.5, order=order)
            record(op, f, np.zeros(3, "i4,f4"), 1, order=order, axis=1)
    # Which check comes first with read-only arrays.
    for dtype in ("i4", "V3", "i4,f4", "S2"):
        fixed = golden.LAYOUTS["readonly"](np.zeros(3, dtype))
        for kw in ({}, {"axis": 1}, {"descending": True}, {"order": "x"}, {"kind": "q", "stable": True}):
            g.case("a.sort", inplace, fixed, **kw)
        g.case("a.partition", inplace_partition, fixed, 1)
        g.case("a.partition", inplace_partition, fixed, 9)
        g.case("a.partition", inplace_partition, fixed, 0.5)
        g.case("a.partition", inplace_partition, fixed, 1, axis=1)
        g.case("a.sort", inplace, fixed[:1])
        g.case("a.sort", inplace, fixed[:0])

    for x in (np.array(3), np.zeros((2, 2)), np.zeros((0, 2)), np.array("a")):
        for v in (1, [1], "a"):
            g.case("searchsorted", np.searchsorted, x, v)
    for sorter in (
        np.array(1),
        np.zeros((3, 1), int),
        np.zeros((1, 3), int),
        [1.5, 2, 3],
        [True, False, True],
        np.array([0, 1, 2], "u8"),
        [0, 1],
        [0, 1, 2, 3],
        [],
        np.array([0, 1, 2], object),
        np.array(["0", "1", "2"]),
        np.array([0, 1, 2], "m8[s]"),
    ):
        g.case("searchsorted", np.searchsorted, a, 1, sorter=np.asarray(sorter))
    s = np.array([("a", 1)], "S1,i8")
    g.case("searchsorted", np.searchsorted, s, np.array([("b", 2)], "S2,i4"))
    # Without a common dtype all elements become objects.
    for v in (1.2, np.zeros(1, "V9"), np.array([(1,)], "i4,")):
        cast_case("objects", s, v)
    cast_case("objects", np.zeros(2, "V3"), np.zeros(2, "V5"))
    cast_case("objects", np.zeros(2, "V3"), np.zeros(2, "S3"))
    cast_case("objects", np.arange(4).astype("M8[D]"), 1)

    g.case("lexsort", lexsort)
    for axis in (None, (0, 1)):  # even without keys
        g.case("lexsort", lexsort, axis=axis)
        g.case("lexsort", lexsort, a, a[:2], axis=axis)
    g.case("lexsort", lexsort, a, a[:2])
    g.case("lexsort", lexsort, a, a.reshape(1, 3))
    g.case("lexsort", lexsort, a, a[:2], axis=7)
    for x in (a, grid, np.array(1), np.zeros(0), np.zeros((0, 3))):
        for axis in (2, -3, 1, 10, -2):
            g.case("lexsort", lexsort, x, axis=axis)

    # Names of the algorithms and sides.
    for kind in (
        "q",
        "Q",
        "quick",
        "qzzz",
        "h",
        "HEAP",
        "m",
        "Merge",
        "s",
        "S",
        "stable",
        "",
        "x",
        "1",
        " q",
        "\u00e4",
        "a'b",
        'a"b\n',
        "\U0001f600",
    ):
        g.case("sort kind", lambda k: np.sort(a, kind=k), kind)
    for kind in ("introselect", "Introselect", "i", "", "nonsense", "\u00e4", "'"):
        g.case("select kind", lambda k: np.partition(a, 1, kind=k), kind)
    for side in ("left", "right", "l", "L", "r", "R", "Left", "RIGHT", "lefty", "", "x", "\u00e4", "a'b"):
        g.case("search side", lambda s: np.searchsorted(a[1:], 1, side=s), side)
    g.save()


def objects(values):
    return golden._objects(values)


def gen_object():
    g = Golden("core", "sorting_object", duplicates="skip")
    rng = g.rng
    mixed = d([("o", "O"), ("i", "i4")])
    inner = d([("i", "i1"), ("n", [("o", "O"), ("f", "f4")])])
    lists = [
        [3, 1, 2],
        [2, 1.5, True, 2**70, -(2**70), 0, 1, 1.0],
        [int(x) for x in rng.integers(0, 9, 30)],
        [float(x) for x in rng.integers(0, 99, 22)],
        ["b", "a", "ab", "", "a"],
        [(1, 2), (1,), (0, 5), ()],
        [float("nan"), 1.0, float("nan"), 0.0, 2.0],
        [],
        [7],
    ]
    # Where a comparison fails in the middle, NumPy goes on without comparing objects.
    broken = [
        [3, "a", 1, 2],
        [5, 4, 3, "a", 1, 2],
        [1, 2, 3, 4, "a", 9, 1, 0],
        [*range(20, 0, -1), "a", 5],
        [*range(12), "a", *range(12, 0, -1)],
        [None, 1],
        [1, 2j],
        ["a", *[int(x) for x in rng.permutation(40)]],
        [*[int(x) for x in rng.permutation(40)], "a"],
    ]
    for values in lists + broken:
        a = objects(values)
        for kw in ASCENDING:
            g.case("sort", np.sort, a, **kw)
            g.case("argsort", np.argsort, a, **kw)
            g.case("a.sort", inplace, a.copy(), **kw, mutates=0)
            for layout in ("strided", "reversed"):
                g.case("a.sort", inplace, golden.LAYOUTS[layout](a), **kw, mutates=0)
        g.case("lexsort", lexsort, a)
        g.case("lexsort", lexsort, a, np.zeros(len(a)))
        if values:
            for kth in (0, -1, [0, len(a) // 2], np.array([], int)):
                g.case("a.partition", inplace_partition, a.copy(), kth, mutates=0)
                g.case("argpartition", np.argpartition, a, kth)
            for side in ("left", "right"):
                for v in (values[0], values[-1], 2, "a"):
                    g.case("searchsorted", np.searchsorted, a, objects([v]), side=side)
                    order = np.arange(len(a))[::-1]
                    g.case("searchsorted", np.searchsorted, a, objects([v, 1]), side=side, sorter=order)
    for t in (mixed, inner):
        for keys in ([3, 1, 2, 1, 3, 1], [3, "a", 1, 2, 1, "a"], [*range(18), "b", 4, 3], ["c", 1, "c", 1, 2, 2]):
            for step in (1, 2):
                rows = np.zeros((2, len(keys) * step), t)
                a = rows[:, ::step]
                o, i = (a["o"], a["i"]) if t is mixed else (a["n"]["o"], a["i"])
                o[:] = objects(keys)
                i[:] = rng.integers(0, 3, i.shape)
                if t is inner:
                    a["n"]["f"] = rng.integers(0, 3, i.shape)
                for kw in ({}, {"kind": "stable"}):
                    copy = rows.copy()[:, ::step]
                    g.case("a.sort", inplace, copy, **kw, mutates=0)
                    g.case("argsort", np.argsort, a, **kw)
                    if t is mixed:
                        copy = rows.copy()[:, ::step]
                        g.case("a.sort", inplace, copy, order="i", **kw, mutates=0)
                copy = rows.copy()[:, ::step]
                g.case("a.partition", inplace_partition, copy, 1, mutates=0)
                g.case("argpartition", np.argpartition, a, 1)
                g.case("lexsort", lexsort, a)
    # A comparison fails before the bad index is reached, and the index is what is reported.
    for side in ("left", "right"):
        for keys in (["a"], ["a", 5], [5]):
            for order in np.array([[0, 0, 9], [9, 0, 0], [0, 9, 0], [0, 1, 2]]):
                g.case("searchsorted", np.searchsorted, objects([1, 2, 3]), objects(keys), side=side, sorter=order)
    # Several lanes: those before the error are sorted.
    grid = [[3, 2, 1], [3, "a", 0], [2, 1, 0]]
    for axis in (0, 1):
        for layout in ("C", "F", "strided"):
            a = np.empty((3, 3), object)
            for i, row in enumerate(grid):
                a[i, :] = objects(row)
            for kind in "qs":
                g.case("a.sort", inplace, golden.LAYOUTS[layout](a), axis=axis, kind=kind, mutates=0)
            g.case("a.partition", inplace_partition, golden.LAYOUTS[layout](a), 1, axis=axis, mutates=0)
            g.case("argsort", np.argsort, a[::2], axis=axis)
            g.case("sort", np.sort, a[::2], axis=axis)
            g.case("lexsort", lexsort, a[::2], a[:2], axis=axis)
    a = objects([1, 2, 3])
    for op, f in (("sort", np.sort), ("argsort", np.argsort)):
        g.case(op, f, a, descending=True)
        g.case(op, f, a, descending=True, axis=4)
        g.case(op, f, a, order="x")
    # No common dtype but object.
    for x, v in (
        (np.array([1, 2]), "a"),
        (np.array(["a", "b"]), objects([1])),
        (np.array([1.5, 2.5]), objects([2])),
        (objects([1, 5]), 3),
        (objects([1, 5]), [4.5, 9.5]),
        (np.array([1, 2]), np.zeros(2, "V3")),
    ):
        cast_case("objects", x, v)
    for values in lists[:4]:
        CASTS.case("sort_complex (objects)", np.sort_complex, objects(values))
    g.save()


def gen_vstring():
    g = Golden("core", "sorting_vstring", duplicates="skip")
    rng = g.rng
    nan, none, text = StringDType(na_object=np.nan), StringDType(na_object=None), StringDType(na_object="m")
    words = ["b", "a", "abc", "", "\u00e9\u4e2d\U0001f600", "a\0b", "a", "f" * 15, "f" * 16, "z" * 300, "b", "ab"]
    for dtype in (StringDType(), StringDType(coerce=False), nan, none, text):
        pool = words + ([dtype.na_object] if hasattr(dtype, "na_object") else [])
        for n in (0, 1, 2, 5, 17, 30):
            values = [pool[i] for i in rng.integers(0, len(pool), n)]
            a = np.array(values, dtype)
            for kw in KINDS:
                g.case("sort", np.sort, a, **kw)
                g.case("argsort", np.argsort, a, **kw)
            g.case("lexsort", lexsort, a)
            g.case("lexsort", lexsort, a, np.zeros(n))
            for kth in (0, -1, [0, n // 2]) if n else ():
                g.case("partition", np.partition, a, kth)
                g.case("argpartition", np.argpartition, a, kth)
            clean = np.array(sorted(v for v in values if isinstance(v, str)), dtype)
            keys = np.array(pool[:7] + pool[-1:], dtype)
            for side in ("left", "right"):
                g.case("searchsorted", np.searchsorted, clean, keys, side=side)
                g.case(
                    "searchsorted", np.searchsorted, clean[::-1], keys, side=side, sorter=np.arange(len(clean))[::-1]
                )
                g.case("searchsorted", np.searchsorted, a, keys[:2], side=side)
    for dtype in (StringDType(), nan, none):
        for step in (1, 2):
            rows = np.full((3, 4 * step), "z", dtype)
            a = rows[:, ::step]
            a[:] = [["b", "a", "c" * 30, "0"], ["d", "c", "b", "a"], ["y", "x", "b", "a"]]
            if dtype is not nan and hasattr(dtype, "na_object") or dtype is nan:
                a[0, 2] = a[2, 0] = dtype.na_object
            for axis in (0, 1):
                for kind in "qs":
                    g.case("a.sort", inplace, rows.copy()[:, ::step], axis=axis, kind=kind, mutates=0)
                g.case("a.partition", inplace_partition, rows.copy()[:, ::step], 1, axis=axis, mutates=0)
                g.case("argsort", np.argsort, a, axis=axis)
                if dtype is not none and step == 1 and axis == 1:
                    # NumPy crashes if it has to copy the strings to sort them.
                    g.case("lexsort", lexsort, a, a[::-1], axis=axis)
    a = np.array(["b", "a"], StringDType())
    for op, f in (("sort", np.sort), ("argsort", np.argsort)):
        g.case(op, f, a, axis=4, descending=True)
        g.case(op, f, a, axis=4)
    for x, v in (
        (a, np.array(["a"], StringDType())),
        (a, np.array(["a"])),
        (np.array(["a", "b"]), a),
        (a, np.array(["a", None], none)),
        (a, np.array(["a"], nan)),
        (np.array(["a"], nan), a),
    ):
        cast_case("strings", x, v)
    for v in (np.array([b"a"]), 3):
        cast_case("objects", a, v)
    CASTS.case("sort_complex (strings)", np.sort_complex, np.array(["2", "1"], StringDType()))
    g.save()


gen_numbers()
gen_large()
gen_items()
gen_errors()
gen_object()
gen_vstring()
CASTS.save()
